#!/usr/bin/env python3
"""Run the Wave 3 batch inside Halo hopper-1.3.0 on one already-reserved H200.

Mount the PolicyForge checkout separately from the Halo checkout in the image.
Set the provider hard timeout to leave at least 120 seconds after the soft budget.
Use --skip-existing to resume a batch using its private bucket receipts.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_w3_h200_smpo_mix import (
    ROW_FIELDS, check_path, decode_rows, normalize, reject_quarantine,
    sha256, sidecars, verify_firewall,
)
from scripts.rsi_readiness import positive
from policyforge.eval.wave1_common import strict_json

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET = "shreku/policyforge-runs"
BUCKET_PREFIX = "runs/20261213-w3-h200-halo-batch"
TRAIN_RECEIPT_NAME = "train_receipt.json"
RECIPE_STEMS = {"ft-gemma": "gemma4-31b", "ft-mistral": "ministral3-14b",
                "ft-hf": "qwen3.5-9b", "ft-meta": "muse-glimmer-30b"}
SEEDS = (303, 101)
SMOKE_STEPS = 3
DRAIN_SEC = 120
HALO_ENTRY = "scripts/training/preference/smpo.py"
# Subsets of the two external dataclasses used by this kit, checked against Halo's
# locked transformers 5.24.1 TrainingArguments and TRL 1.14.2 ModelConfig.
TRAINING_FIELDS = frozenset("""
    bf16 output_dir max_steps per_device_train_batch_size gradient_accumulation_steps
    num_train_epochs learning_rate lr_scheduler_type warmup_steps optim max_grad_norm
    seed data_seed save_strategy save_steps save_total_limit save_only_model eval_strategy
    logging_steps logging_first_step logging_nan_inf_filter report_to remove_unused_columns
    gradient_checkpointing gradient_checkpointing_kwargs use_liger_kernel
""".split())
MODEL_FIELDS = frozenset("""
    model_name_or_path model_revision attn_implementation use_peft lora_r lora_alpha
    lora_target_modules lora_dropout
""".split())
PARSED_CLASSES = ("SMPOScriptArguments", "SMPOConfig", "ModelArguments", "ParallelismArguments")
ASSET_PREFIX = "competition/policyforge/"
SMPO_METRICS = {"loss", "grad_norm", "learning_rate", "rewards/margins", "sft_loss/chosen", "sft_loss/rejected"}
REVISION = re.compile(r"[0-9a-f]{40}")


def class_fields(node: ast.ClassDef) -> set[str]:
    return {
        item.target.id for item in node.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        and not (isinstance(item.annotation, ast.Subscript) and isinstance(item.annotation.value, ast.Name)
                 and item.annotation.value.id == "ClassVar")
    }


def allowed_recipe_keys(halo_root: Path) -> set[str]:
    with (halo_root / "pyproject.toml").open("rb") as file:
        if tomllib.load(file)["project"]["version"] != "1.3.0":
            raise ValueError("Wave 3 recipes require Halo 1.3.0")
    entry = ast.parse((halo_root / HALO_ENTRY).read_text())
    if not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "parse_script_args"
               and tuple(ast.unparse(arg) for arg in node.args) == PARSED_CLASSES for node in ast.walk(entry)):
        raise ValueError("expected the stock Halo 1.3.0 SMPO entry point")
    files = ("configs/preference.py", "configs/script_arguments.py",
             "configs/parallelism_arguments.py", "config_validation.py")
    classes = {node.name: node for filename in files
               for node in ast.parse((halo_root / "halo" / filename).read_text()).body
               if isinstance(node, ast.ClassDef)}
    external = {"TrainingArguments": TRAINING_FIELDS, "ModelConfig": MODEL_FIELDS}

    def inherited(name: str) -> set[str]:
        if name in external:
            return set(external[name])
        node = classes[name]
        return class_fields(node).union(*(inherited(base.id) for base in node.bases if isinstance(base, ast.Name)))

    return set.union(*(inherited(name) for name in PARSED_CLASSES))


class RecipeLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("duplicate field in SMPO recipe")
        return result


def load_recipes(halo_root: Path, arms) -> dict[str, dict]:
    allowed = allowed_recipe_keys(halo_root)
    configs = {}
    for arm in arms:
        path = ROOT / "recipes" / f"{RECIPE_STEMS[arm]}-w3-smpo-lora.yaml"
        config = yaml.load(path.read_text(), Loader=RecipeLoader)
        if not isinstance(config, dict) or any(not isinstance(key, str) for key in config):
            raise ValueError(f"invalid SMPO recipe {path.name}")
        if unknown := config.keys() - allowed:
            raise ValueError(f"{path.name} has undeclared Halo YAML keys: {sorted(unknown)}")
        if (config.get("tools_field") != "tools_json" or config.get("save_strategy") != "steps"
                or config.get("logging_nan_inf_filter") is not False or config.get("report_to") != "none"
                or config.get("save_only_model") is not True or config.get("bf16") is not True
                or config.get("use_peft") is not True or config.get("push_to_hub") is True
                or "max_steps" in config or config.get("padding_free") is not False):
            raise ValueError(f"{path.name} violates the offline SMPO recipe requirements")
        chosen_sft_ratio = config.get("chosen_sft_ratio")
        if chosen_sft_ratio != 1.0 or isinstance(chosen_sft_ratio, bool):
            raise ValueError(f"{path.name} requires chosen_sft_ratio: 1.0")
        lengths = [config.get(key) for key in ("max_length", "max_prompt_length", "max_completion_length")]
        if not all(type(item) is int and item > 0 for item in lengths) or sum(lengths[1:]) > lengths[0]:
            raise ValueError(f"{path.name} has an invalid length budget")
        template = config.get("chat_template")
        if template:
            if (not template.startswith(ASSET_PREFIX + "recipes/") or ".." in Path(template).parts
                    or config.get("force_chat_template") is not True
                    or not (ROOT / template.removeprefix(ASSET_PREFIX)).is_file()):
                raise ValueError(f"{path.name} has a missing or invalid pinned chat template")
        configs[arm] = config
    return configs


def validate_dataset(dataset: Path, firewall_path: Path | None = None) -> tuple[bytes, list[dict], dict]:
    check_path(dataset)
    if dataset.suffix != ".jsonl":
        raise ValueError("--dataset must end with .jsonl")
    default_receipt, manifest_path = sidecars(dataset)
    firewall_path = firewall_path or default_receipt
    for path in (firewall_path, manifest_path):
        check_path(path)
    raw = dataset.read_bytes()
    rows = decode_rows(raw)
    receipt_raw = firewall_path.read_bytes()
    receipt = strict_json(receipt_raw.decode())
    reject_quarantine(json.dumps(receipt, ensure_ascii=False))
    verify_firewall(raw, rows, receipt)
    manifest = strict_json(manifest_path.read_text())
    reject_quarantine(json.dumps(manifest, ensure_ascii=False))
    if (not isinstance(manifest, dict) or manifest.get("schema") != "policyforge-w3-h200-mix/v1"
            or manifest.get("dataset_sha256") != receipt["dataset_sha256"]
            or manifest.get("firewall_sha256") != sha256(receipt_raw)
            or manifest.get("rows") != len(rows) or manifest.get("split") != "train"):
        raise ValueError("firewall receipt or dataset SHA-256 does not match the mix manifest")
    ids = set()
    for row in rows:
        if (set(row) != ROW_FIELDS or row != normalize(row, row["mix_source"], row["opposite_pair_group_id"])
                or row["id"] in ids):
            raise ValueError("dataset rows must use the canonical train-only Halo SMPO schema with unique IDs")
        ids.add(row["id"])
    if len(rows) < 6 or {row["tools_json"] is None for row in rows} != {True, False}:
        raise ValueError("training mix needs both null-tools policies and native tool rows for smoke")
    return raw, rows, receipt


def validate_smoke_steps(steps: int) -> None:
    if type(steps) is not int or not 1 <= steps <= 5:
        raise ValueError("smoke max_steps must be between 1 and 5")


def stage_environments(parent: dict[str, str], model_cache: Path, *, token_home: Path | None = None,
                       halo_root: Path | None = None) -> tuple[dict, dict]:
    online = {key: value for key, value in parent.items()
              if key not in {"HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DEBUG"}}
    online.update(HF_HOME=str(model_cache), HF_HUB_CACHE=str(model_cache / "hub"),
                  HUGGINGFACE_HUB_CACHE=str(model_cache / "hub"),
                  HF_ASSETS_CACHE=str(model_cache / "assets"), HF_XET_CACHE=str(model_cache / "xet"),
                  HF_DATASETS_CACHE=str(model_cache / "datasets"), HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_VERBOSITY="warning",
                  HF_ENDPOINT="https://huggingface.co")
    if halo_root is not None:
        online["PYTHONPATH"] = os.pathsep.join(filter(None, (str(halo_root), parent.get("PYTHONPATH"))))
    if token_home is not None:
        online.setdefault("HF_TOKEN_PATH", str(token_home / "token"))
    offline = {key: value for key, value in online.items()
               if key not in {"HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN"}}
    offline.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")
    return online, offline


def validate_bucket_prefix(prefix: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*(/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*", prefix):
        raise ValueError("bucket prefix must be a relative path with safe components")
    return prefix


def plan(configs: dict, receipt: dict, *, skip_existing: bool = False,
         bucket_prefix: str = BUCKET_PREFIX) -> dict:
    validate_smoke_steps(SMOKE_STEPS)
    return {
        "image": IMAGE, "gpu": "1x H200", "dataset_sha256": receipt["dataset_sha256"],
        "suite_count": receipt["suite_count"], "bucket": BUCKET, "bucket_prefix": validate_bucket_prefix(bucket_prefix),
        "skip_existing": skip_existing,
        "arms": [
            {"arm": arm, "model": cfg["model_name_or_path"], "revision": cfg.get("model_revision", "main"),
             "stages": [
                 {"name": stage, "seed": seed, "max_steps": steps,
                  "entrypoint": HALO_ENTRY, "env": {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}}
                 for stage, seed, steps in (("smoke", SEEDS[0], SMOKE_STEPS),
                                            *((f"s{seed}", seed, None) for seed in SEEDS))
             ]}
            for arm, cfg in configs.items()
        ],
    }


def check_gpu(min_gib: float) -> None:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines()
    if len(output) != 1:
        raise ValueError("expected exactly one visible H200")
    name, mib = output[0].rsplit(",", 1)
    if not any(tag in name for tag in ("H200", "H100")) or not positive(float(mib)) or float(mib) / 1024 < min_gib:
        raise ValueError(f"expected one H200 or H100 with at least {min_gib} GiB VRAM")


def check_hopper_kernel(halo_root: Path, configs: dict) -> None:
    # The live hardware preflight admits Hopper (H100/H200) only.
    gated_delta = any(
        arm == "ft-hf" or re.search(r"qwen3[._-]5[._-]9b|gated[._ -]?delta|\bfla\b",
                                    json.dumps({arm: config}), re.IGNORECASE)
        for arm, config in configs.items()
    )
    if gated_delta and not (halo_root / "halo/kernels/gated_delta_backward.py").is_file():
        raise ValueError(
            "Missing Hopper halo/kernels/gated_delta_backward.py. Stage halo-private @ d1828363 "
            "as HALO_ROOT and prepend it to PYTHONPATH before launching; the frozen /workspace "
            "image may lack the patched kernel."
        )


def check_disk(work_root: Path, hf_home: Path) -> None:
    work_root.mkdir(parents=True, exist_ok=True)
    hf_home.mkdir(parents=True, exist_ok=True)
    shared = work_root.stat().st_dev == hf_home.stat().st_dev
    for path, addition in ((work_root, 12), (hf_home, 90)):
        subprocess.run([sys.executable, str(ROOT / "scripts/rsi_readiness.py"), "disk",
                        "--path", str(path), "--add-gib", str(102 if shared else addition),
                        "--margin-gib", "10"], check=True, timeout=15)


def _read_log_tail(log: Path, *, max_lines: int = 120, max_bytes: int = 16384) -> str:
    try:
        size = log.stat().st_size
        with log.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            chunk = fh.read()
        lines = chunk.decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError as exc:
        return f"<could not read {log}: {exc}>"


def _normalize_row_for_arrow(raw: dict) -> dict:
    """Homogenize mixed tool/non-tool preference rows so HF datasets never falls back to List(Json)."""
    def _norm_msg(msg: dict, *, include_tool_calls: bool) -> dict:
        recipient = msg.get("recipient")
        end_turn = msg.get("end_turn")
        out = {
            "role": str(msg["role"]),
            "content": "" if msg.get("content") is None else str(msg["content"]),
            "recipient": None if recipient is None else str(recipient),
            "end_turn": None if end_turn is None else bool(end_turn),
        }
        if include_tool_calls:
            norm_calls = []
            for tc in msg.get("tool_calls") or ():
                fn = tc.get("function") or {}
                args = fn.get("arguments", "")
                if not isinstance(args, str):
                    args = json.dumps(args, sort_keys=True)
                norm_calls.append({
                    "type": str(tc.get("type") or "function"),
                    "function": {"name": str(fn.get("name") or ""), "arguments": args},
                })
            out["tool_calls"] = norm_calls
        return out

    tools_val = raw.get("tools_json")
    if tools_val is not None and not isinstance(tools_val, str):
        tools_val = json.dumps(tools_val)
    return {
        "prompt": [_norm_msg(m, include_tool_calls=False) for m in raw["prompt"]],
        "chosen": [_norm_msg(m, include_tool_calls=True) for m in raw["chosen"]],
        "rejected": [_norm_msg(m, include_tool_calls=True) for m in raw["rejected"]],
        "tools_json": tools_val,
    }


def materialize_arrow_worker(jsonl_path: str, dst_dir: str) -> None:
    """Write a typed HF Arrow dataset (zero List(Json) columns) from a bound Wave 3 JSONL."""
    from datasets import Dataset, Features, Value

    src, dst = Path(jsonl_path), Path(dst_dir)
    rows = [
        _normalize_row_for_arrow(json.loads(line))
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"cannot materialize empty preference JSONL {src}")
    prompt_msg = {
        "role": Value("string"),
        "content": Value("string"),
        "recipient": Value("string"),
        "end_turn": Value("bool"),
    }
    reply_msg = {
        **prompt_msg,
        "tool_calls": [{
            "type": Value("string"),
            "function": {"name": Value("string"), "arguments": Value("string")},
        }],
    }
    feature_map = {
        "prompt": [prompt_msg],
        "chosen": [reply_msg],
        "rejected": [reply_msg],
        "tools_json": Value("string"),
    }
    ds = Dataset.from_list(rows, features=Features(feature_map))
    if "Json" in str(ds.features):
        raise ValueError(f"Typed Arrow dataset unexpectedly contains Json feature: {ds.features}")
    if len(ds) != len(rows):
        raise ValueError(f"Typed Arrow dataset row count mismatch: {len(ds)} != {len(rows)}")
    if dst.exists():
        shutil.rmtree(dst)
    ds.save_to_disk(str(dst))


class BatchStop(RuntimeError):
    pass


class Deadline:
    """Supervise subprocess groups and bound post-signal drain and upload time."""

    def __init__(self, seconds: float):
        self.soft = time.monotonic() + seconds
        self.signalled_at = None

    def stop(self, signum, frame):
        if self.signalled_at is None:
            self.signalled_at = time.monotonic()

    @property
    def cutoff(self):
        return min(self.soft, self.signalled_at) if self.signalled_at is not None else self.soft

    def run(self, argv: list[str], *, cwd: Path, env: dict, log: Path, publish: bool = False) -> None:
        end = self.cutoff + (DRAIN_SEC if publish else 0)
        if time.monotonic() >= end:
            raise BatchStop("Wave 3 soft budget elapsed or SIGTERM received")
        with log.open("xb") as output:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                while True:
                    remaining = self.cutoff + (DRAIN_SEC if publish else 0) - time.monotonic()
                    if remaining <= 0:
                        raise BatchStop("Wave 3 soft budget elapsed or SIGTERM received")
                    try:
                        code = proc.wait(timeout=min(remaining, 0.5))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    # torchrun forwards SIGTERM to its rank.
                    proc.terminate()
                    try:
                        proc.wait(timeout=max(0, self.cutoff + DRAIN_SEC - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        pass
                    # A dying launcher can exit before its rank. Reap any surviving process group.
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5)
            if code:
                tail = _read_log_tail(log)
                if tail:
                    print(f"--- tail of {log} (rc={code}) ---\n{tail}\n--- end tail ---", file=sys.stderr, flush=True)
                raise RuntimeError(f"Wave 3 subprocess exited {code}; see {log}\n{tail}")


def write_json(path: Path, value: dict) -> None:
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def check_stage1_convergence(
    out: Path, *, log_dir: Path | None = None, require_convergence: bool = False,
    min_loss_drop: float = 0.0,
) -> dict:
    """Measure the absolute loss drop and reject unsafe optimizer histories."""
    if not math.isfinite(min_loss_drop) or min_loss_drop < 0:
        raise ValueError("convergence min_loss_drop must be finite and nonnegative")
    log_dir = log_dir or out
    states = [path for path in out.glob("checkpoint-*/trainer_state.json")
              if re.fullmatch(r"checkpoint-[0-9]+", path.parent.name)]
    state_path = out / "trainer_state.json"
    if not state_path.is_file() and states:
        state_path = max(states, key=lambda path: int(path.parent.name.split("-")[-1]))
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        history = state.get("log_history", [])
        step_count = state.get("global_step")
    else:
        candidates = (out / "events.jsonl", log_dir / "events.jsonl", log_dir / "train.log")
        history = []
        for source in dict.fromkeys(candidates):
            if source.is_file():
                history = list(_loss_log_records(source))
                if history:
                    break
        step_count = max((record["step"] for record in history), default=0)
    losses = [record["loss"] for record in history
              if "loss" in record and type(record.get("step")) is int and record["step"] > 0]
    if (type(step_count) is not int or step_count <= 0 or not losses
            or any(type(loss) not in (int, float) or not math.isfinite(loss) for loss in losses)
            or any(record.get("nonfinite_steps_skipped") for record in history)):
        raise ValueError("Stage-1 convergence check needs positive steps and finite optimizer losses")
    first, last = losses[0], losses[-1]
    if any(loss > 1.5 * first for loss in losses[1:]):
        raise ValueError("Stage-1 convergence check found a loss explosion above 1.5x the initial loss")
    converged = last <= first - min_loss_drop
    report = {"first_loss": first, "last_loss": last, "step_count": step_count, "converged": converged}
    if require_convergence and not converged:
        raise ValueError(f"Stage-1 convergence check failed (minimum absolute drop {min_loss_drop}): {report}")
    return report


def _loss_log_records(source: Path):
    # Transformers prints Python dicts to train.log and emits JSON objects in events.jsonl.
    implicit_step = 0
    with source.open(errors="replace") as stream:
        for line in stream:
            start, end = line.find("{"), line.rfind("}")
            if start < 0 or end < start:
                continue
            payload = line[start:end + 1]
            try:
                record = json.loads(payload)
            except ValueError:
                # literal_eval cannot decode the bare nan/inf tokens in Trainer log dicts.
                payload = re.sub(r"(:\s*)([-+]?(?:nan|inf(?:inity)?))(?=\s*[,}])",
                                 r"\1'\2'", payload, flags=re.IGNORECASE)
                try:
                    record = ast.literal_eval(payload)
                except (ValueError, SyntaxError):
                    continue
            if isinstance(record, dict) and "loss" in record:
                if source.name == "train.log":
                    implicit_step += 1  # The Wave 3 recipes log each optimizer step.
                    if isinstance(record["loss"], str):
                        try:
                            record["loss"] = float(record["loss"])
                        except ValueError:
                            pass  # The convergence gate rejects malformed loss values.
                step = record.setdefault("step", record.get("global_step", implicit_step))
                if type(step) is int and step > 0:
                    yield record


def check_checkpoint(out: Path, requested_steps: int | None) -> tuple[Path, dict]:
    states = []
    for checkpoint in out.glob("checkpoint-*"):
        state_path = checkpoint / "trainer_state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text())  # Non-finite training logs are rejected below.
            step = state.get("global_step")
            if type(step) is int and checkpoint.name == f"checkpoint-{step}":
                states.append((step, checkpoint, state))
    if not states:
        raise ValueError("missing completed Halo SMPO checkpoint")
    step, checkpoint, state = max(states, key=lambda item: item[0])
    if step <= 0 or step != state.get("max_steps") or (requested_steps is not None and step != requested_steps):
        raise ValueError("Halo SMPO checkpoint did not reach the requested final step")
    history = state.get("log_history", [])
    seen = set()
    for item in history:
        if (item.get("nonfinite_steps_skipped", 0)
                or any(type(value) in (int, float) and not math.isfinite(value) for value in item.values())):
            raise ValueError("non-finite or skipped optimizer update in Halo SMPO logs")
        if SMPO_METRICS <= item.keys() and all(type(item[key]) in (int, float) for key in SMPO_METRICS):
            seen.add(item.get("step"))
    if seen != set(range(1, step + 1)):
        raise ValueError("missing finite per-step SMPO loss, gradient, or preference logs")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        file = checkpoint / name
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"missing Halo PEFT checkpoint file {name}")
    return checkpoint, {"optimizer_steps": step, "finite_smpo_log_steps": len(seen)}


def smoke_readback(output: Path, trainer) -> dict:
    import torch
    from halo.checkpoint.parallel.adapters import live_adapter_tensors
    from halo.models.introspection.unwrapping import find_peft_model
    from safetensors.torch import load_file

    checkpoint, _ = check_checkpoint(output, trainer.args.max_steps)
    peft_model = find_peft_model(trainer.model)
    if peft_model is None:
        raise ValueError("Halo smoke did not train a PEFT model")
    trained = live_adapter_tensors(peft_model)
    loaded = load_file(checkpoint / "adapter_model.safetensors", device="cpu")
    if not trained or trained.keys() != loaded.keys():
        raise ValueError("saved smoke adapter keys differ from live PEFT keys")
    max_abs_diff = 0.0
    for name, tensor in trained.items():
        observed = loaded[name]
        expected = tensor.detach().cpu()
        if observed.dtype != expected.dtype or observed.shape != expected.shape or not torch.isfinite(expected).all():
            raise ValueError("saved smoke adapter dtype, shape or finiteness differs from live PEFT tensors")
        diff = (observed.float() - expected.float()).abs().max().item()
        if not math.isfinite(diff):
            raise ValueError("non-finite tensor in smoke adapter readback")
        if not torch.equal(observed, expected):
            raise ValueError(f"Halo smoke save/reload max_abs_diff={diff}; checkpoint tensor differs from live")
        max_abs_diff = max(max_abs_diff, diff)
    if max_abs_diff != 0.0:
        raise ValueError(f"Halo smoke save/reload max_abs_diff={max_abs_diff}, expected 0.0")
    return {"max_abs_diff": max_abs_diff, "adapter_tensors": len(loaded)}


def smoke_worker(entry: str, recipe: str, override: str) -> None:
    from halo.entrypoints import script

    flag, _, steps = override.partition("=")
    if flag != "--max_steps" or not steps.isdecimal():
        raise ValueError("smoke requires explicit --max_steps=N")
    limit = int(steps)
    validate_smoke_steps(limit)
    run_trainer = script.run_trainer

    def train_and_verify(trainer, *args, **kwargs):
        if trainer.args.max_steps != limit:
            raise ValueError("resolved Halo smoke max_steps differs from its validated limit")
        run_trainer(trainer, *args, **kwargs)
        output = Path(trainer.args.output_dir)
        write_json(output / "smoke_readback.json", smoke_readback(output, trainer))

    # Keep the stock training entry point and add only an in-process readback of its final checkpoint.
    script.run_trainer = train_and_verify
    sys.argv = [entry, recipe, override]
    runpy.run_path(entry, run_name="__main__")


def train_worker(entry: str, recipe: str) -> None:
    from halo.entrypoints import script

    run_trainer = script.run_trainer

    def train_and_save(trainer, *args, **kwargs):
        run_trainer(trainer, *args, **kwargs)
        state = trainer.state
        checkpoint = Path(trainer.args.output_dir) / f"checkpoint-{state.global_step}"
        # Save before the stock entry point tears down the distributed process group.
        if state.global_step == state.max_steps and not checkpoint.exists():
            trainer._save_checkpoint(trainer.model, trial=None)

    script.run_trainer = train_and_save
    sys.argv = [entry, recipe]
    runpy.run_path(entry, run_name="__main__")


def private_bucket(api) -> None:
    if getattr(api.bucket_info(BUCKET), "private", None) is not True:
        raise ValueError("refusing W3 artifact transfer to a bucket without private=True")


def file_sha(path: Path) -> str:
    import hashlib

    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def hub_worker(action: str, *args: str) -> None:
    from huggingface_hub import HfApi, get_token, snapshot_download

    token = get_token()

    if action == "snapshot":
        model, revision, output = args
        path = Path(snapshot_download(
            model, revision=revision, token=token, ignore_patterns=["*.gguf", "*.pt", "*.bin"],
        ))
        if (not REVISION.fullmatch(path.name) or (REVISION.fullmatch(revision) and revision != path.name)
                or not (path / "config.json").is_file() or not any(path.glob("*.safetensors"))):
            raise ValueError("Hub snapshot must resolve to the requested safetensors revision")
        write_json(Path(output), {"revision": path.name})
        return

    if not token:
        raise ValueError("private W3 artifact transfer requires a Hub token")
    api = HfApi(token=token)
    private_bucket(api)
    if action == "private":
        return
    bucket_prefix = validate_bucket_prefix(os.environ.get("POLICYFORGE_W3_BUCKET_PREFIX", BUCKET_PREFIX))
    if action == "completed":
        arm, output = args
        if arm not in RECIPE_STEMS:
            raise ValueError("invalid Wave 3 receipt lookup arm")
        paths = {f"{bucket_prefix}/{arm}/s{seed}/{TRAIN_RECEIPT_NAME}": seed for seed in SEEDS}
        found = {entry.path for entry in api.get_bucket_paths_info(BUCKET, paths)}
        receipt = {"seeds": [seed for path, seed in paths.items() if path in found]}
        expected_sha = os.environ.get("POLICYFORGE_W3_DATASET_SHA256")
        if bucket_prefix != BUCKET_PREFIX and expected_sha and found:
            with TemporaryDirectory(prefix=".w3-completed-", dir=Path(output).parent) as tmp:
                items = [(path, Path(tmp) / f"s{seed}.json") for path, seed in paths.items() if path in found]
                api.download_bucket_files(BUCKET, items, raise_on_missing_files=True)
                receipt["dataset_mismatch"] = any(
                    strict_json(local.read_text()).get("dataset_sha256") != expected_sha for _, local in items
                )
        write_json(Path(output), receipt)
        return
    if action != "publish":
        raise ValueError("unknown Wave 3 Hub action")
    arm, seed, checkpoint_name, receipt_name = args
    if arm not in RECIPE_STEMS or seed not in {str(seed) for seed in SEEDS}:
        raise ValueError("invalid Wave 3 upload target")
    checkpoint, receipt = Path(checkpoint_name), Path(receipt_name)
    prefix = f"{bucket_prefix}/{arm}/s{seed}"
    files = {
        f"{prefix}/{path.relative_to(checkpoint).as_posix()}": path for path in checkpoint.rglob("*")
        if path.is_file() and not path.is_symlink() and (
            path.name in {"adapter_model.safetensors", "adapter_config.json", "chat_template.jinja",
                          "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                          "added_tokens.json", "tokenizer.model", "vocab.json", "merges.txt",
                          "tekken.json", "preprocessor_config.json", "processor_config.json"}
            or (path.parent.name == "chat_templates" and path.suffix == ".jinja")
        )
    }
    if not {f"{prefix}/adapter_model.safetensors", f"{prefix}/adapter_config.json"} <= files.keys():
        raise ValueError("Wave 3 adapter files are missing")
    expected = {remote: file_sha(local) for remote, local in files.items()}
    api.batch_bucket_files(BUCKET, add=[(local, remote) for remote, local in files.items()])
    with TemporaryDirectory(prefix=".hf-readback-", dir=receipt.parent) as tmp:
        dest = [(remote, Path(tmp) / str(i)) for i, remote in enumerate(files)]
        api.download_bucket_files(BUCKET, dest, raise_on_missing_files=True)
        if any(file_sha(local) != expected[remote] for remote, local in dest):
            raise ValueError("private bucket adapter readback SHA-256 mismatch")
        # The receipt is published last so a partial upload cannot advertise a completed seed.
        artifact_receipt = strict_json(receipt.read_text())
        artifact_receipt["private_bucket_sha256"] = expected
        publishable = Path(tmp) / receipt.name
        write_json(publishable, artifact_receipt)
        api.batch_bucket_files(BUCKET, add=[(publishable, f"{prefix}/{receipt.name}")])
        fetched = Path(tmp) / "fetched_receipt.json"
        api.download_bucket_files(BUCKET, [(f"{prefix}/{receipt.name}", fetched)], raise_on_missing_files=True)
        if file_sha(publishable) != file_sha(fetched):
            raise ValueError("private bucket receipt readback SHA-256 mismatch")
        os.replace(publishable, receipt)


def runtime_schema_worker(halo_root: str, *arms: str) -> None:
    from dataclasses import fields
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.preference import SMPOConfig, SMPOScriptArguments
    from halo.configs.script_arguments import ModelArguments

    allowed = {field.name for cls in (SMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments)
               for field in fields(cls) if field.init}
    for config in load_recipes(Path(halo_root), arms or RECIPE_STEMS).values():
        if config.keys() - allowed:
            raise ValueError("a recipe declares fields absent from the installed Halo dataclasses")


def live_batch(args, configs: dict, raw: bytes, rows: list[dict], receipt: dict, deadline: Deadline) -> None:
    script = str(Path(__file__).resolve())
    worker = [sys.executable, script]
    work_root = args.work_root.resolve()
    halo_root = args.halo_root.resolve()
    hf_home = args.hf_home.resolve()
    bucket_prefix = validate_bucket_prefix(getattr(args, "bucket_prefix", BUCKET_PREFIX))
    check_hopper_kernel(halo_root, configs)
    check_disk(work_root, hf_home)
    # A unique local run prevents accidental reuse of an interrupted training directory.
    work = work_root / bucket_prefix.split("/")[-1]
    try:
        work.mkdir(mode=0o700)
    except FileExistsError:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        work = Path(mkdtemp(dir=work_root, prefix=f"{work.name}-{timestamp}-"))
    bound_data = work / "train.jsonl"
    bound_data.write_bytes(raw)
    bound_data.chmod(0o400)
    smoke_data = work / "smoke.jsonl"
    no_tools = [r for r in rows if r["tools_json"] is None][:3]
    with_tools = [r for r in rows if r["tools_json"] is not None][:3]
    if not no_tools or not with_tools:
        raise ValueError("the Wave 3 smoke requires both policy rows and rows with tools")
    smoke_rows = [no_tools[i % len(no_tools)] for i in range(3)] + [with_tools[i % len(with_tools)] for i in range(3)]
    smoke_data.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in smoke_rows))
    smoke_data.chmod(0o400)
    smoke_data_sha256 = file_sha(smoke_data)
    hub_env, offline = stage_environments(dict(os.environ), hf_home, token_home=hf_home, halo_root=halo_root)
    hub_env.update(POLICYFORGE_W3_BUCKET_PREFIX=bucket_prefix,
                   POLICYFORGE_W3_DATASET_SHA256=receipt["dataset_sha256"])
    deadline.run([*worker, "--internal-hub", "private"], cwd=halo_root, env=hub_env, log=work / "bucket.log")
    deadline.run([*worker, "--internal-schema", str(halo_root), *configs],
                 cwd=halo_root, env=offline, log=work / "schema.log")
    smoke_arrow = work / "smoke_arrow"
    train_arrow = work / "train_arrow"
    deadline.run([*worker, "--internal-materialize", str(smoke_data), str(smoke_arrow)],
                 cwd=halo_root, env=offline, log=work / "materialize_smoke.log")
    deadline.run([*worker, "--internal-materialize", str(bound_data), str(train_arrow)],
                 cwd=halo_root, env=offline, log=work / "materialize_train.log")
    entry = str(halo_root / HALO_ENTRY)
    for arm, config in configs.items():
        arm_root = work / arm
        arm_root.mkdir()
        pending_seeds = SEEDS
        if args.skip_existing or bucket_prefix != BUCKET_PREFIX:
            lookup = arm_root / "completed_seeds.json"
            deadline.run([*worker, "--internal-hub", "completed", arm, str(lookup)],
                         cwd=halo_root, env=hub_env, log=arm_root / "completed_seeds.log")
            lookup_receipt = strict_json(lookup.read_text())
            completed = lookup_receipt["seeds"]
            if lookup_receipt.get("dataset_mismatch"):
                raise ValueError("bucket prefix already contains a completed run for a different dataset")
            if completed and not args.skip_existing:
                raise ValueError("bucket prefix already has completed seeds. Use --skip-existing or a new prefix.")
            pending_seeds = tuple(seed for seed in SEEDS if seed not in completed)
            for seed in completed:
                print(json.dumps({"arm": arm, "seed": seed, "skipped_existing": True}), flush=True)
            if not pending_seeds:
                continue
        with TemporaryDirectory(dir=hf_home, prefix=f"w3-{arm}-") as model_cache:
            online, offline = stage_environments(dict(os.environ), Path(model_cache), token_home=hf_home, halo_root=halo_root)
            online["POLICYFORGE_W3_BUCKET_PREFIX"] = bucket_prefix
            snapshot = arm_root / "snapshot.json"
            deadline.run([*worker, "--internal-hub", "snapshot", config["model_name_or_path"],
                          config.get("model_revision", "main"), str(snapshot)], cwd=halo_root,
                         env=online, log=arm_root / "snapshot.log")
            revision = strict_json(snapshot.read_text())["revision"]
            template = config.get("chat_template")
            if template:
                template = ROOT / template.removeprefix(ASSET_PREFIX)
            smoke_proof = None
            for stage, seed in (("smoke", SEEDS[0]), *((f"s{seed}", seed) for seed in pending_seeds)):
                stage_root = arm_root / stage
                stage_root.mkdir()
                out = stage_root / "checkpoints"
                data, data_sha = ((smoke_data, smoke_data_sha256) if stage == "smoke"
                                  else (bound_data, receipt["dataset_sha256"]))
                if file_sha(data) != data_sha:
                    raise ValueError("staged training dataset SHA-256 has changed")
                dataset_dir = smoke_arrow if stage == "smoke" else train_arrow
                resolved = dict(config, dataset=str(dataset_dir), output_dir=str(out), model_revision=revision,
                                seed=seed, data_seed=seed)
                if template:
                    resolved["chat_template"] = str(template)
                recipe = stage_root / "resolved.yaml"
                torchrun = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1"]
                if stage == "smoke":
                    validate_smoke_steps(SMOKE_STEPS)
                    resolved.update(save_steps=SMOKE_STEPS, gradient_accumulation_steps=2)
                    command = [*torchrun, script, "--internal-smoke", entry, str(recipe), f"--max_steps={SMOKE_STEPS}"]
                else:
                    if not smoke_proof:
                        raise ValueError("missing verified smoke receipt")
                    command = [*torchrun, script, "--internal-train", entry, str(recipe)]
                recipe.write_text(yaml.safe_dump(resolved))
                print(json.dumps({"arm": arm, "stage": stage, "seed": seed, "status": "starting"}), flush=True)
                deadline.run(command, cwd=halo_root, env=offline, log=stage_root / "train.log")
                if stage != "smoke":
                    convergence = check_stage1_convergence(
                        out, log_dir=stage_root,
                        require_convergence=getattr(args, "require_convergence", False),
                        min_loss_drop=getattr(args, "min_loss_drop", 0.0),
                    )
                checkpoint, metrics = check_checkpoint(out, SMOKE_STEPS if stage == "smoke" else None)
                if stage == "smoke":
                    smoke_proof = strict_json((out / "smoke_readback.json").read_text())
                    if (type(smoke_proof.get("max_abs_diff")) not in (float, int)
                            or smoke_proof["max_abs_diff"] != 0.0 or not positive(smoke_proof.get("adapter_tensors"))):
                        raise ValueError("invalid Halo smoke safetensors readback receipt")
                    smoke_proof.update(metrics, dataset_sha256=smoke_data_sha256)
                    print(json.dumps({"arm": arm, "stage": stage, "status": "passed", **smoke_proof}), flush=True)
                    continue
                seed_receipt = stage_root / TRAIN_RECEIPT_NAME
                write_json(seed_receipt, {
                    "schema": "policyforge-w3-h200-train/v1", "arm": arm, "seed": seed, "image": IMAGE,
                    "model": config["model_name_or_path"], "revision": revision,
                    "dataset_sha256": data_sha, "suite_count": receipt["suite_count"],
                    "firewall_suites_sha256": {name: suite["sha256"] for name, suite in receipt["suites"].items()},
                    "resolved_recipe_sha256": file_sha(recipe), "halo_smpo_sha256": file_sha(Path(entry)),
                    "template_sha256": file_sha(template) if template else None,
                    "smoke": smoke_proof, "stage1_convergence": convergence, **metrics,
                })
                deadline.run([*worker, "--internal-hub", "publish", arm, str(seed), str(checkpoint),
                              str(seed_receipt)], cwd=halo_root, env=online, log=stage_root / "publish.log", publish=True)
                print(json.dumps({"arm": arm, "seed": seed, "private_upload_verified": True}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--firewall", type=Path, help="Override the default dataset .firewall.json path")
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--halo-root", type=Path, default=Path(os.getenv("HALO_ROOT", ROOT / "halo-private")))
    parser.add_argument("--hf-home", type=Path, default=Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser())
    parser.add_argument("--min-vram-gib", type=float, default=120.0)
    parser.add_argument("--soft-budget-sec", type=float, help="Required live. Allow 120s extra before the provider timeout.")
    parser.add_argument("--arm", choices=RECIPE_STEMS, action="append", help="Select an arm. Default is all four.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip seeds with a completed receipt in the private batch bucket.")
    parser.add_argument("--bucket-prefix", default=BUCKET_PREFIX,
                        help="Private bucket path for this batch. Use a unique content-addressed prefix for new inputs.")
    parser.add_argument("--require-convergence", action="store_true",
                        help="Reject a completed Stage-1 run unless it meets the loss-drop threshold.")
    parser.add_argument("--min-loss-drop", type=float, default=0.0, help="Minimum absolute Stage-1 loss drop.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        validate_bucket_prefix(args.bucket_prefix)
        if not math.isfinite(args.min_loss_drop) or args.min_loss_drop < 0:
            raise ValueError("--min-loss-drop must be finite and nonnegative")
        selected_arms = tuple(dict.fromkeys(args.arm)) if args.arm else tuple(RECIPE_STEMS)
        min_required_vram = 120.0 if any(a in ("ft-gemma", "ft-meta") for a in selected_arms) else 75.0
        if not positive(args.min_vram_gib) or args.min_vram_gib < min_required_vram:
            raise ValueError(f"--min-vram-gib must be at least {min_required_vram}")
        if not args.dry_run:
            if not positive(args.soft_budget_sec):
                raise ValueError("live batch requires a positive --soft-budget-sec")
            check_gpu(args.min_vram_gib)
            deadline = Deadline(args.soft_budget_sec)
            for handler in (signal.SIGTERM, signal.SIGINT):
                signal.signal(handler, deadline.stop)
        raw, rows, receipt = validate_dataset(args.dataset, args.firewall)
        configs = load_recipes(args.halo_root, dict.fromkeys(args.arm or RECIPE_STEMS))
        if args.dry_run:
            report = plan(configs, receipt, skip_existing=args.skip_existing, bucket_prefix=args.bucket_prefix)
            report.update(require_convergence=args.require_convergence, min_loss_drop=args.min_loss_drop)
            print(json.dumps(report, indent=2))
        else:
            live_batch(args, configs, raw, rows, receipt, deadline)
    except BatchStop as exc:
        parser.exit(124, f"{exc}\n")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["--internal-smoke", *argv]:
            smoke_worker(*argv)
        case ["--internal-train", *argv]:
            train_worker(*argv)
        case ["--internal-hub", *argv]:
            try:
                hub_worker(*argv)
            except Exception as exc:
                # Hub error text can carry signed download URLs.
                status = getattr(getattr(exc, "response", None), "status_code", None)
                http = f" HTTP {status}" if isinstance(status, int) else ""
                action = argv[0] if argv and argv[0] in {"private", "snapshot", "completed", "publish"} else "request"
                sys.exit(f"Wave 3 Hub {action} failed ({type(exc).__name__}{http})")
        case ["--internal-schema", halo_root, *arms]:
            runtime_schema_worker(halo_root, *arms)
        case ["--internal-materialize", jsonl_path, dst_dir]:
            materialize_arrow_worker(jsonl_path, dst_dir)
        case _:
            main()
