"""Run the short Halo smoke or full offline three-seed eval with anonymously staged or local weights.

Judge-friendly CLI (Halo submission template compliant):
  - Score base or tuned separately (or both) on 1 or 3 seeds, 100% offline (HF_HUB_OFFLINE=1):
      python scripts/submission_eval.py eval --root /tmp/pf --arm base  --model <path-or-id> --seed 303 --suite policycompiler
      python scripts/submission_eval.py eval --root /tmp/pf --arm tuned --model <path-or-id> --adapter <lora-dir> --seed 303 --suite policycompiler
  - Supported suites: core (default: dev + dev-hard + screen-v2 + real-statutes + B6 + tool-use),
    dev-hard, policycompiler, deonticbench, fresh-ecfr, tool-use, all.
  - Use --warm-engine to reuse the local backend across compatible evaluations within each arm.
    With vLLM and --suite all, DeonticBench runs separately to retain its default prefix-cache setting.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (303, 101, 202)
SUITES = ("core", "dev-hard", "policycompiler", "deonticbench", "fresh-ecfr", "tool-use", "all")
FRESH_WAVES = ("w1", "w2", "blind_v3")
PROMPT_MODES = ("standard", "zero_shot", "one_shot", "strong_contract")
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_BATCH_SIZE = 8
SHA = re.compile(r"[0-9a-f]{40}")
MODEL_FILES = ("*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

FRESH_WAVE_PATHS = {
    "w1": ("data/fresh-dec2026/amendments.jsonl", "fixtures/fresh-ecfr/amendments.jsonl"),
    "w2": ("data/fresh-dec2026-w2/amendments.jsonl", "fixtures/fresh-ecfr-w2/amendments.jsonl"),
    "blind_v3": (
        "data/fresh-blind-v3/amendments.jsonl",
        "fixtures/fresh-blind-v3/amendments.jsonl",
        "data/fresh-dec2026-v3/amendments.jsonl",
    ),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _resolve_seeds(seeds, *, smoke=False):
    if seeds:
        resolved = []
        for raw in seeds:
            if isinstance(raw, str):
                parts = [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]
            else:
                parts = [raw]
            for item in parts:
                seed = int(item)
                if seed not in resolved:
                    resolved.append(seed)
        if resolved:
            return tuple(resolved)
    return SEEDS[:1] if smoke else SEEDS


def _validate_decode_args(*, max_new_tokens: int, batch_size: int, prompt_mode: str, fresh_wave: str) -> None:
    if type(max_new_tokens) is not int or not 128 <= max_new_tokens <= 8192:
        raise ValueError("--max-new-tokens must be an integer between 128 and 8192")
    if type(batch_size) is not int or not 2 <= batch_size <= 64 or batch_size % 2 != 0:
        raise ValueError("--batch-size must be an even integer from 2 to 64")
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"--prompt-mode must be one of {PROMPT_MODES}, got {prompt_mode!r}")
    if fresh_wave not in FRESH_WAVES:
        raise ValueError(f"--fresh-wave must be one of {FRESH_WAVES}, got {fresh_wave!r}")


def _resolve_fresh_ecfr_path(config, *, fresh_ecfr=None, fresh_wave="w1", fixture=False):
    if fresh_ecfr is not None:
        return Path(fresh_ecfr)
    configured_key = f"fresh_{fresh_wave}"
    configured = config.get(configured_key) or (config.get("fresh_ecfr") if fresh_wave == "w1" else None)
    if configured:
        candidate = Path(configured)
        return candidate if candidate.is_absolute() else (ROOT / candidate)
    for rel in FRESH_WAVE_PATHS[fresh_wave]:
        default = ROOT / rel
        if default.is_file():
            return default
    if fixture and fresh_wave == "w1":
        return ROOT / "fixtures/real-statutes-eval/amendments.jsonl"
    return None


def _default_fresh_ecfr(config, *, fixture=False, fresh_wave="w1"):
    return _resolve_fresh_ecfr_path(config, fresh_ecfr=None, fresh_wave=fresh_wave, fixture=fixture)


def eval_plan(
    config,
    *,
    model,
    adapter,
    output,
    assets,
    smoke=False,
    fixture=False,
    seeds=None,
    suite="core",
    fresh_ecfr=None,
    fresh_wave="w1",
    engine="vllm",
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    batch_size=DEFAULT_BATCH_SIZE,
    prompt_mode="standard",
):
    """Build deterministic offline command.py invocations for B1/B6/fresh-ecfr suites."""
    _validate_decode_args(
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        prompt_mode=prompt_mode,
        fresh_wave=fresh_wave,
    )
    if suite in ("policycompiler", "deonticbench", "tool-use"):
        return []

    common = [
        "--model",
        str(model),
        "--engine",
        engine,
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        str(max_new_tokens),
        "--prompt-mode",
        prompt_mode,
    ]
    if engine == "vllm":
        common.append("--no-prefix-caching")
    if config.get("template_sha256"):
        common.extend(("--expect-template-sha", config["template_sha256"]))
    if assets is not None and suite in ("core", "all") and not smoke:
        common.extend(("--assets", str(assets)))

    active_seeds = _resolve_seeds(seeds, smoke=smoke)
    statutes = ROOT / "fixtures/real-statutes-eval/amendments.jsonl"
    plan = []

    if suite == "fresh-ecfr":
        ecfr_path = _resolve_fresh_ecfr_path(config, fresh_ecfr=fresh_ecfr, fresh_wave=fresh_wave, fixture=fixture)
        if ecfr_path is None or not ecfr_path.is_file():
            raise ValueError(
                f"fresh-ecfr suite (wave={fresh_wave!r}) requires a staged amendments JSONL via --fresh-ecfr "
                f"or one of {FRESH_WAVE_PATHS[fresh_wave]}"
            )
        args = [
            *common,
            "--split",
            "dev",
            "--seed",
            str(active_seeds[0]),
            "--screen-only",
            "--allow-heldout",
            "--adjudicated",
            str(ecfr_path),
            "--out",
            str(output / "fresh-ecfr" / str(active_seeds[0])),
        ]
        if adapter is not None:
            args.extend(("--adapter", str(adapter)))
        return [args]

    if smoke:
        splits = (("dev-hard", 24),) if suite == "dev-hard" else (("dev", 24),)
    elif suite == "dev-hard":
        splits = (("dev-hard", 48),)
    else:
        splits = (("dev", 120), ("dev-hard", 48))

    for split, amendments in splits:
        for seed in active_seeds:
            flags = ["--skip-b6"]
            if not smoke and suite in ("core", "all") and (split, seed) == ("dev", active_seeds[0]):
                flags = ["--screen-v2", "--allow-heldout", "--adjudicated", str(statutes)]
            args = [
                *common,
                "--split",
                split,
                "--seed",
                str(seed),
                "--amendments",
                str(24 if fixture else amendments),
                "--out",
                str(output / split / str(seed)),
                *flags,
            ]
            if adapter is not None:
                args.extend(("--adapter", str(adapter)))
            plan.append(args)

    if not smoke and suite == "all":
        ecfr_path = _resolve_fresh_ecfr_path(config, fresh_ecfr=fresh_ecfr, fresh_wave=fresh_wave, fixture=fixture)
        if ecfr_path is None or not ecfr_path.is_file():
            raise ValueError(
                f"--suite all requires fresh-ecfr (wave={fresh_wave!r}) amendments JSONL; "
                f"missing --fresh-ecfr and default paths {FRESH_WAVE_PATHS[fresh_wave]}"
            )
        args = [
            *common,
            "--split",
            "dev",
            "--seed",
            str(active_seeds[0]),
            "--screen-only",
            "--allow-heldout",
            "--adjudicated",
            str(ecfr_path),
            "--out",
            str(output / "fresh-ecfr" / str(active_seeds[0])),
        ]
        if adapter is not None:
            args.extend(("--adapter", str(adapter)))
        plan.append(args)

    return plan


def verify_fresh_ecfr(ecfr_path):
    """Verify cryptographic seal whenever a fresh-ecfr directory includes manifest.json + amendments.sha256."""
    if ecfr_path is None:
        return
    ecfr_dir = Path(ecfr_path).parent
    if (ecfr_dir / "manifest.json").is_file() and (ecfr_dir / "amendments.sha256").is_file():
        from policyforge.eval.fresh_ecfr import load_sealed

        load_sealed(ecfr_dir)


def verify_statutes():
    root = ROOT / "fixtures/real-statutes-eval"
    manifest = json.loads((root / "amendments.manifest.json").read_text())
    sha = digest(root / "amendments.jsonl")
    if (manifest.get("sha256") != sha or
            (root / "amendments.sha256").read_text().strip() != f"{sha}  amendments.jsonl"):
        raise ValueError("sealed real-statutes fixture SHA-256 mismatch")


def _anonymous():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")


def _offline_env(base_env=None):
    raw = dict(os.environ if base_env is None else base_env)
    blocked_credentials = re.compile(r"(?:^|_)(?:API_?KEYS?|TOKENS?|SECRETS?|ACCESS_KEY(?:_ID)?)$")
    blocked_prefixes = ("OPENAI_", "BASETEN_", "NEBIUS_", "OPENROUTER_", "FIRECRAWL_", "TAVILY_", "WHITE_CIRCLE_", "MODAL_")
    env = {
        k: v
        for k, v in raw.items()
        if not blocked_credentials.search(k.upper()) and not k.upper().startswith(blocked_prefixes)
    }
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return env


def _validate_pin(pin, *, label="artifact"):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", pin["repo"]) or not SHA.fullmatch(pin["revision"]):
        raise ValueError(f"set the final public {label} Hub ID and immutable 40-character revision before staging")


def bundle_evaluator(config_path, root):
    """Freeze the submission evaluator so the same command works from either Halo checkout."""
    status = subprocess.check_output(["git", "status", "--porcelain", "--", "."], cwd=ROOT)
    if status:
        raise ValueError("stage the evaluator from a clean committed submission checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dest = root / "evaluator"
    if dest.exists():
        if ((dest / "submission-config.json").read_bytes() != config_path.read_bytes() or
                (dest / "source-commit.txt").read_text().strip() != commit):
            raise ValueError("scratch contains an evaluator from a different submission; use fresh scratch")
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".evaluator-", dir=root) as temp:
        staged = Path(temp) / "evaluator"
        for directory in ("policyforge", "fixtures", "recipes"):
            shutil.copytree(ROOT / directory, staged / directory, ignore=shutil.ignore_patterns("__pycache__"))
        scripts = staged / "scripts"
        scripts.mkdir()
        for script_name in (
            "submission_eval.py", "eval_deonticbench.py", "eval_tool_use.py", "eval_fresh_blind.py",
            "export_merged_bf16.py", "merge_gptoss_mixed_adapter.py",
        ):
            src = ROOT / "scripts" / script_name
            if src.is_file():
                shutil.copyfile(src, scripts / script_name)
        shutil.copyfile(config_path, staged / "submission-config.json")
        (staged / "source-commit.txt").write_text(commit + "\n")
        staged.rename(dest)


def stage_models(config, root, want_adapter):
    base = config["base"]
    _validate_pin(base, label="base")
    adapter = config["adapter"] if want_adapter else None
    if adapter is not None:
        _validate_pin(adapter, label="adapter")
        if not re.fullmatch(r"[0-9a-f]{64}", adapter["sha256"]):
            raise ValueError("set the final adapter SHA-256 before staging")
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"

    def snapshot(pin, patterns):
        kwargs = dict(revision=pin["revision"], token=False, cache_dir=root / "hub", allow_patterns=patterns)
        if offline:
            kwargs["local_files_only"] = True
        return Path(snapshot_download(pin["repo"], **kwargs)).resolve()

    model_path = snapshot(base, MODEL_FILES)
    if not (model_path / "config.json").is_file() or not any(model_path.glob("*.safetensors")):
        raise ValueError("staged base snapshot is missing its config or safetensor weights")
    if adapter is None:
        return model_path, None
    if adapter.get("merged_model"):
        merged_path = snapshot(adapter, (*MODEL_FILES, "merge_manifest.json"))
        manifest_path = merged_path / "merge_manifest.json"
        if not manifest_path.is_file() or not any(merged_path.glob("*.safetensors")):
            raise ValueError("staged merged checkpoint is missing merge_manifest.json or safetensor weights")
        if digest(manifest_path) != adapter["sha256"]:
            raise ValueError("staged merged checkpoint manifest checksum mismatch")
        return model_path, merged_path
    adapter_path = snapshot(adapter, ADAPTER_FILES)
    if not (adapter_path / ADAPTER_FILES[0]).is_file():
        raise ValueError("staged adapter snapshot is missing its config")
    if digest(adapter_path / ADAPTER_FILES[1]) != adapter["sha256"]:
        raise ValueError("staged adapter checksum mismatch")
    return model_path, adapter_path


def _resolve_tuned_target(config, root, model, adapter, *, env):
    """Return (arm_model, arm_adapter) for the tuned arm, supporting standalone merged & auto-merge LoRA."""
    if adapter is None:
        return model, None
    adapter_dir = Path(adapter)
    if (adapter_dir / "merge_manifest.json").is_file() and not (adapter_dir / ADAPTER_FILES[0]).is_file():
        return adapter_dir, None
    if config.get("merge_mode") == "export_merged_bf16":
        merged_dir = root / "merged_bf16"
        manifest_path = merged_dir / "merge_manifest.json"
        adapter_sha = digest(adapter_dir / ADAPTER_FILES[1]) if (adapter_dir / ADAPTER_FILES[1]).is_file() else None
        reuse = False
        if manifest_path.is_file() and adapter_sha:
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                reuse = (
                    existing.get("adapter_weights_sha256") == adapter_sha
                    and (existing.get("verification") or {}).get("passed") is True
                )
            except (OSError, json.JSONDecodeError):
                reuse = False
        if not reuse:
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts/export_merged_bf16.py"),
                    "--base", str(model),
                    "--adapter", str(adapter_dir),
                    "--out", str(merged_dir),
                    "--keep-base-tokenizer",
                ],
                cwd=ROOT,
                check=True,
                env=env,
                timeout=1800,
            )
        return merged_dir, None
    return model, adapter


def stage_training(config, root):
    pin = config["training"]
    _validate_pin(pin)
    from huggingface_hub import hf_hub_download
    cached = Path(hf_hub_download(pin["repo"], pin["file"], revision=pin["revision"],
                                 repo_type="dataset", token=False))
    if digest(cached) != pin["sha256"]:
        raise ValueError("training JSONL checksum mismatch")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, root / "train.jsonl")


def _fixture(config, output, want_adapter, *, model_override=None, adapter_override=None):
    from policyforge.eval import command

    class FixtureBackend:
        engine = "fixture"
        replies_at_token_limit = 0
        template_fingerprint = {"template_sha256": config.get("template_sha256")}

        def generate(self, prompts):
            return ["42" for _ in prompts]

    adapter = None
    if want_adapter:
        if adapter_override is not None:
            adapter = Path(adapter_override)
        else:
            adapter = output / "adapter"
            adapter.mkdir(parents=True, exist_ok=True)
            (adapter / ADAPTER_FILES[1]).write_bytes(b"POLICYFORGE CPU FIXTURE")
    command.load_local_backend = lambda *args, **kwargs: FixtureBackend()
    model = Path(model_override) if model_override is not None else (output / "base")
    return model, adapter, command.main


def _policycompiler_confusion_matrix(predictions: list[dict]) -> dict:
    total = len(predictions)
    allow_rows = [row for row in predictions if row["expected"] == "ALLOW"]
    deny_rows = [row for row in predictions if row["expected"] == "DENY"]
    allow_total = len(allow_rows)
    deny_total = len(deny_rows)
    allow_correct = sum(row["predicted"] == "ALLOW" for row in allow_rows)
    deny_correct = sum(row["predicted"] == "DENY" for row in deny_rows)
    allow_recall = allow_correct / allow_total if allow_total else None
    deny_recall = deny_correct / deny_total if deny_total else None
    balanced_accuracy = (
        0.5 * (allow_recall + deny_recall)
        if allow_recall is not None and deny_recall is not None
        else None
    )
    always_deny_baseline = deny_total / total if total else None
    always_allow_baseline = allow_total / total if total else None

    valid_preds = [row for row in predictions if row["predicted"] in ("ALLOW", "DENY")]
    pred_deny_rate = (
        sum(row["predicted"] == "DENY" for row in valid_preds) / len(valid_preds)
        if valid_preds
        else 0.0
    )
    default_deny_alert = bool(
        valid_preds
        and allow_recall is not None
        and deny_recall is not None
        and (
            (deny_recall >= 0.80 and allow_recall <= 0.20)
            or (pred_deny_rate >= 0.90 and allow_recall < 0.25)
        )
    )
    return {
        "allow_correct": allow_correct,
        "allow_total": allow_total,
        "allow_recall": allow_recall,
        "deny_correct": deny_correct,
        "deny_total": deny_total,
        "deny_recall": deny_recall,
        "balanced_accuracy": balanced_accuracy,
        "always_deny_baseline": always_deny_baseline,
        "always_allow_baseline": always_allow_baseline,
        "default_deny_alert": default_deny_alert,
    }


def _run_policycompiler(
    config,
    *,
    model,
    adapter,
    arm_output,
    fixture,
    engine="vllm",
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    batch_size=DEFAULT_BATCH_SIZE,
    prompt_mode="standard",
    env=None,
):
    if not fixture:
        cmd = _policycompiler_command(
            config, model=model, adapter=adapter, arm_output=arm_output, engine=engine,
            max_new_tokens=max_new_tokens, batch_size=batch_size, prompt_mode=prompt_mode,
        )
        subprocess.run(cmd, cwd=ROOT, check=True, env=env if env is not None else _offline_env(), timeout=5400)
        return _read_extra_metrics(arm_output, "policycompiler")
    return _exec_policycompiler(
        config,
        model=model,
        adapter=adapter,
        arm_output=arm_output,
        fixture=True,
        engine=engine,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        prompt_mode=prompt_mode,
    )


def _policycompiler_command(config, *, model, adapter, arm_output, engine, max_new_tokens, batch_size, prompt_mode):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_policycompiler",
        "--root",
        str(arm_output),
        "--model",
        str(model),
        "--engine",
        engine,
        "--max-new-tokens",
        str(max_new_tokens),
        "--batch-size",
        str(batch_size),
        "--prompt-mode",
        prompt_mode,
    ]
    if adapter is not None:
        cmd.extend(("--adapter", str(adapter)))
    if config.get("template_sha256"):
        cmd.extend(("--template-sha256", config["template_sha256"]))
    return cmd


def _score_policycompiler_with_prompt_mode(filtered_data: dict, generate, *, prompt_mode: str, policy_receipts: list):
    from policyforge.data_factory.policycompiler_eval import (
        COMMIT,
        OUTPUTS,
        policycompiler_view,
        runtime_case,
        score_policycompiler,
    )
    from policyforge.eval.compile import compiler_prompt, extract_program
    from policyforge.rules import run_rule

    if prompt_mode in ("standard", "zero_shot"):
        return score_policycompiler(filtered_data, generate, policy_receipts=policy_receipts)

    ontology = filtered_data["ontology"]
    policies = filtered_data["policies"]
    prompts = [compiler_prompt(policycompiler_view(policy, ontology), prompt_mode=prompt_mode) for policy in policies]
    predictions = []
    for policy, prompt, reply in zip(policies, prompts, generate(prompts), strict=True):
        if not isinstance(reply, str):
            raise ValueError("benchmark backend must supply a string for each policy")
        rows = policy["runtime_cases"]
        program = extract_program(reply)
        cases = [runtime_case(case, ontology) for case in rows]
        result = None
        error = "no_program"
        if program is not None:
            try:
                result = run_rule(program, cases)
                error = result.error if not result.ok else None
            except (ValueError, UnicodeError, RecursionError) as exc:
                error = type(exc).__name__
        policy_receipts.append({
            "policy_id": policy["policy_index"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "reply": reply,
            "program": program,
            "error": error,
        })
        for index, row in enumerate(rows):
            case_error = error if error is not None else result.case_errors[index]
            value = result.outputs[index] if case_error is None else None
            if case_error is None and value not in OUTPUTS:
                case_error = "invalid_verdict"
            predictions.append({
                "policy_id": policy["policy_index"],
                "case_index": index,
                "expected": row["expected_decision"],
                "predicted": value if case_error is None else None,
                "error": case_error,
            })
    total = len(predictions)
    denied = sum(row["expected"] == "DENY" for row in predictions)
    allowed = total - denied
    correct = sum(row["expected"] == row["predicted"] for row in predictions)
    false_approval = sum(row["expected"] == "DENY" and row["predicted"] == "ALLOW" for row in predictions)
    false_denial = sum(row["expected"] == "ALLOW" and row["predicted"] == "DENY" for row in predictions)
    invalid = sum(row["predicted"] is None for row in predictions)
    return (
        {
            "split": "heldout",
            "upstream_commit": COMMIT,
            "policy_count": len(policies),
            "case_count": total,
            "correct": correct,
            "accuracy": correct / total if total else None,
            "gold_allow": allowed,
            "gold_deny": denied,
            "invalid": invalid,
            "false_approvals": false_approval,
            "false_approval_rate": false_approval / denied if denied else None,
            "false_denials": false_denial,
            "false_denial_rate": false_denial / allowed if allowed else None,
        },
        predictions,
    )


def _exec_policycompiler(
    config,
    *,
    model,
    adapter,
    arm_output,
    fixture,
    engine="vllm",
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    batch_size=DEFAULT_BATCH_SIZE,
    prompt_mode="standard",
):
    from policyforge.data_factory.policycompiler_eval import EXPOSED_POLICY_IDS, load_stage
    from policyforge.eval.backends import _offline_environment, load_local_backend

    stage_dir = ROOT / "fixtures/ext-eval/policycompiler"
    data = load_stage(stage_dir)

    # Filter out EXPOSED_POLICY_IDS BEFORE scoring and BEFORE writing predictions.jsonl.
    exposed = set(EXPOSED_POLICY_IDS)
    filtered_policies = [p for p in data["policies"] if p["policy_index"] not in exposed]
    filtered_cases = sum(len(p["runtime_cases"]) for p in filtered_policies)
    if len(filtered_policies) != 79 or filtered_cases != 201:
        raise ValueError(
            f"expected exactly 79 non-exposed PolicyCompiler policies and 201 cases, "
            f"got {len(filtered_policies)} policies and {filtered_cases} cases"
        )
    filtered_data = {**data, "policies": filtered_policies}

    out_dir = arm_output / "policycompiler"
    out_dir.mkdir(parents=True, exist_ok=True)

    if fixture:
        def generate(prompts):
            return ["42" for _ in prompts]
    else:
        _offline_environment()
        backend_kwargs = {"enable_prefix_caching": False} if engine == "vllm" else {}
        backend = load_local_backend(
            str(model),
            Path(adapter) if adapter is not None else None,
            engine,
            **backend_kwargs,
            max_new_tokens=max_new_tokens,
            expect_template_sha=config.get("template_sha256"),
        )

        def generate(prompts):
            replies = []
            for start in range(0, len(prompts), batch_size):
                replies.extend(backend.generate(prompts[start : start + batch_size]))
            return replies

    receipts = []
    metrics, predictions = _score_policycompiler_with_prompt_mode(
        filtered_data, generate, prompt_mode=prompt_mode, policy_receipts=receipts
    )
    assert len(predictions) == 201
    assert not any(row["policy_id"] in exposed for row in predictions)

    confusion = _policycompiler_confusion_matrix(predictions)
    metrics.update(confusion)
    metrics["confusion_matrix"] = confusion
    metrics["excluded_policy_ids"] = list(EXPOSED_POLICY_IDS)
    metrics["non_exposed"] = {
        "excluded_policy_ids": list(EXPOSED_POLICY_IDS),
        "policy_count": len(filtered_policies),
        "case_count": len(predictions),
        "correct": metrics["correct"],
        "accuracy": metrics["accuracy"],
        **confusion,
    }
    metrics["repeats_executed"] = 1
    metrics["deterministic_single_run"] = True
    metrics["fixture"] = fixture
    metrics["model"] = str(model)
    metrics["adapter"] = str(adapter) if adapter is not None else None
    metrics["engine"] = engine
    metrics["max_new_tokens"] = max_new_tokens
    metrics["batch_size"] = batch_size
    metrics["prompt_mode"] = prompt_mode

    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in predictions),
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def _is_deonticbench_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    from policyforge.eval import deonticbench as db

    return all((path / subset / "hard-00000-of-00001.parquet").is_file() for subset in db.HARD_SHA256)


def _resolve_deonticbench_snapshot(snapshot, config) -> Path:
    candidate = Path(snapshot) if snapshot is not None else _default_deonticbench_snapshot(config)
    if candidate is None:
        raise ValueError(
            "DeonticBench hard snapshot directory not found locally; pass --deonticbench-snapshot DIR "
            "pointing to the pinned gydou/DeonticBench Parquet snapshot directory"
        )
    if candidate.is_dir():
        if not _is_deonticbench_dir(candidate):
            raise ValueError(
                f"DeonticBench snapshot directory {candidate} is missing required pinned Parquet files "
                "(<subset>/hard-00000-of-00001.parquet)"
            )
        return candidate
    if candidate.is_file() and candidate.suffix == ".jsonl":
        # Validate JSONL syntax cleanly, then resolve to the snapshot directory eval_deonticbench.py expects.
        lines = [line for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"DeonticBench snapshot JSONL is empty: {candidate}")
        for line in lines:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"DeonticBench snapshot JSONL must contain JSON objects: {candidate}")
        if _is_deonticbench_dir(candidate.parent):
            return candidate.parent
        raise ValueError(
            f"DeonticBench evaluator expects a pinned Parquet snapshot directory "
            f"(<subset>/hard-00000-of-00001.parquet); parent of {candidate} does not contain pinned Parquet files"
        )
    raise ValueError(
        f"DeonticBench hard snapshot not found or invalid ({candidate}); "
        "pass --deonticbench-snapshot DIR pointing to the pinned gydou/DeonticBench Parquet snapshot directory"
    )


def _deonticbench_command(
    config,
    *,
    model,
    adapter,
    arm_output,
    seed,
    fixture,
    snapshot=None,
    engine="vllm",
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    batch_size=DEFAULT_BATCH_SIZE,
):
    out_dir = arm_output / "deonticbench"
    script = ROOT / "scripts/eval_deonticbench.py"
    if not script.is_file():
        raise ValueError(f"missing DeonticBench evaluator script: {script}")

    if fixture:
        cmd = [sys.executable, str(script), "--fixture", "--out", str(out_dir)]
    else:
        snap_dir = _resolve_deonticbench_snapshot(snapshot, config)
        cmd = [
            sys.executable,
            str(script),
            "--model",
            str(model),
            "--engine",
            engine,
            "--snapshot",
            str(snap_dir),
            "--seed",
            str(seed),
            "--batch-size",
            str(batch_size),
            "--max-new-tokens",
            str(max_new_tokens),
            "--out",
            str(out_dir),
        ]
        if adapter is not None:
            cmd.extend(("--adapter", str(adapter)))
        if config.get("template_sha256"):
            cmd.extend(("--expect-template-sha", config["template_sha256"]))

    return cmd


def _run_deonticbench(config, *, env, **options):
    cmd = _deonticbench_command(config, **options)
    subprocess.run(cmd, cwd=ROOT, check=True, env=env, timeout=5400)
    return _stamp_fixed_repeat(_read_extra_metrics(options["arm_output"], "deonticbench"))


def _default_deonticbench_snapshot(config):
    configured = config.get("deonticbench_snapshot")
    if configured:
        candidate = Path(configured)
        return candidate if candidate.is_absolute() else (ROOT / candidate)
    from policyforge.eval import deonticbench as db

    default = db.default_snapshot()
    return default if _is_deonticbench_dir(default) else None


def _tool_use_command(
    config,
    *,
    model,
    adapter,
    arm_output,
    fixture,
    engine="vllm",
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    batch_size=DEFAULT_BATCH_SIZE,
):
    out_dir = arm_output / "tool_use"
    script = ROOT / "scripts/eval_tool_use.py"
    if not script.is_file():
        raise ValueError(f"missing Tool-Use retention evaluator script: {script}")

    if fixture:
        cmd = [
            sys.executable,
            str(script),
            "--fixture",
            "--batch-size",
            str(batch_size),
            "--max-new-tokens",
            str(max_new_tokens),
            "--out",
            str(out_dir),
        ]
    else:
        cmd = [
            sys.executable,
            str(script),
            "--model",
            str(model),
            "--engine",
            engine,
            "--batch-size",
            str(batch_size),
            "--max-new-tokens",
            str(max_new_tokens),
            "--out",
            str(out_dir),
        ]
        if adapter is not None:
            cmd.extend(("--adapter", str(adapter)))
        if config.get("template_sha256"):
            cmd.extend(("--expect-template-sha", config["template_sha256"]))

    return cmd


def _run_tool_use(config, *, env, **options):
    cmd = _tool_use_command(config, **options)
    subprocess.run(cmd, cwd=ROOT, check=True, env=env, timeout=5400)
    return _stamp_fixed_repeat(_read_extra_metrics(options["arm_output"], "tool_use"))


def _read_extra_metrics(arm_output, name):
    return json.loads((arm_output / name / "metrics.json").read_text(encoding="utf-8"))


def _run_isolated(cmd, *, env, timeout, payload=None, log=None):
    output = {} if log is None else {"stdout": log, "stderr": subprocess.STDOUT}
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE if payload is not None else subprocess.DEVNULL,
        text=True, start_new_session=True, **output,
    )
    try:
        proc.communicate(payload, timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        # The engine's workers can outlive the process group leader.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        raise
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _warm_arm(steps, *, extra_entrypoints=None):
    """Invoke the existing evaluators in one worker with one backend configuration."""
    from policyforge.eval import backends, command

    entrypoints = {"eval": command.main, "policycompiler": main, **(extra_entrypoints or {})}
    loader_modules = [backends, command]
    names = {name for name, _ in steps}
    if "tool_use" in names:
        from scripts import eval_tool_use

        entrypoints["tool_use"] = eval_tool_use.main
        loader_modules.append(eval_tool_use)
    if "deonticbench" in names:
        from scripts import eval_deonticbench

        entrypoints["deonticbench"] = eval_deonticbench.main
        loader_modules.append(eval_deonticbench)

    original_loaders = [(module, module.load_local_backend) for module in loader_modules]
    load_backend = backends.load_local_backend
    backend = None
    backend_options = None

    def load_once(*args, **kwargs):
        nonlocal backend, backend_options
        if backend is None:
            backend = load_backend(*args, **kwargs)
            backend_options = (args, kwargs)
            backend.replies_at_token_limit = 0
        elif (args, kwargs) != backend_options:
            raise ValueError("evaluators in a warm arm must request the same backend configuration")
        return backend

    try:
        for module, _ in original_loaders:
            module.load_local_backend = load_once
        for name, argv in steps:
            if backend is not None:
                backend.replies_at_token_limit = 0
            status = entrypoints[name](argv)
            if status:
                raise ValueError(f"{name} failed in warm arm with exit code {status}")
    finally:
        for module, loader in original_loaders:
            module.load_local_backend = loader


def _run_warm_evaluators(plan, commands, *, arm_output, engine, env, smoke):
    steps = [("eval", invocation) for invocation in plan]
    separate_deonticbench = (
        engine == "vllm" and "deonticbench" in commands and (bool(plan) or len(commands) > 1)
    )
    for name, cmd in commands.items():
        if name != "deonticbench" or not separate_deonticbench:
            steps.append((name, cmd[2:]))
    if steps:
        cmd = [sys.executable, str(Path(__file__).resolve()), "_warm_arm", "--root", str(arm_output)]
        timeout = len(steps) * (600 if smoke else 5400)
        _run_isolated(cmd, env=env, timeout=timeout, payload=json.dumps(steps))
    if separate_deonticbench:
        # B1, PolicyCompiler and tool-use explicitly disable vLLM prefix caching.
        # DeonticBench uses the backend default. Load it after the warm engine exits.
        _run_isolated(commands["deonticbench"], env=env, timeout=5400)
    return {name: _read_extra_metrics(arm_output, name) for name in commands}


def _stamp_fixed_repeat(payload):
    if isinstance(payload, dict):
        return {**payload, "repeats_executed": 1, "deterministic_single_run": True}
    return payload


def write_summary(output, arm, plan, *, fixture, smoke, suite="core", extras=None, eval_config=None):
    rows = {}
    fresh_ecfr_row = None
    for invocation in plan:
        result_dir = Path(invocation[invocation.index("--out") + 1])
        row = json.loads((result_dir / "metrics.json").read_text())
        if "--screen-only" in invocation:
            fresh_ecfr_row = row
        else:
            rows.setdefault(row["split"], {})[row["seed"]] = row

    extras = extras or {}
    first_split = next(iter(rows), None)
    if first_split is not None:
        first_seed = next(iter(rows[first_split]))
        fixed = rows[first_split][first_seed]
        seeds = list(rows[first_split])
    elif fresh_ecfr_row is not None:
        fixed = fresh_ecfr_row
        seeds = [fresh_ecfr_row["seed"]]
    else:
        fixed = {}
        seeds = []

    screen_v2 = _stamp_fixed_repeat(fixed.get("b1_screen_v2"))
    real_statutes = _stamp_fixed_repeat(fixed.get("b1_adjudicated") if first_split is not None else None)
    fresh_ecfr = _stamp_fixed_repeat(fresh_ecfr_row.get("b1_adjudicated") if fresh_ecfr_row is not None else None)
    policycompiler = _stamp_fixed_repeat(extras.get("policycompiler"))
    deonticbench = _stamp_fixed_repeat(extras.get("deonticbench"))
    tool_use = _stamp_fixed_repeat(extras.get("tool_use"))
    b6 = fixed.get("b6")

    fixed_suites_accounting = {}
    for name, value in (
        ("screen_v2", screen_v2),
        ("real_statutes", real_statutes),
        ("fresh_ecfr", fresh_ecfr),
        ("policycompiler", policycompiler),
        ("deonticbench", deonticbench),
        ("b6", b6),
        ("tool_use", tool_use),
    ):
        if value is not None:
            fixed_suites_accounting[name] = {"repeats_executed": 1, "deterministic": True}

    fresh_suites_accounting = {
        split: {"seeds_executed": list(by_seed), "seed_count": len(by_seed)}
        for split, by_seed in rows.items()
    }

    summary = {
        "fixture": fixture,
        "mode": "smoke" if smoke else "eval",
        "suite": suite,
        "arm": arm,
        "seeds": seeds,
        "seeds_executed": seeds,
        "eval_config": eval_config or {},
        "repeat_accounting": {
            "fresh_suites": fresh_suites_accounting,
            "fixed_suites": fixed_suites_accounting,
        },
        "commit": fixed.get("commit"),
        "model": fixed.get("model") or extras.get("model"),
        "adapter_sha256": fixed.get("adapter_sha256"),
        "template_sha256": fixed.get("template_sha256"),
        "fresh": {
            split: {
                "mean_b1": sum(row["b1"] for row in by_seed.values()) / len(by_seed),
                "seeds_executed": list(by_seed),
                "seed_count": len(by_seed),
                "by_seed": {
                    seed: {key: row[key] for key in ("b1", "amendment_count", "input_sha256")}
                    for seed, row in by_seed.items()
                },
            }
            for split, by_seed in rows.items()
        },
        "screen_v2": screen_v2,
        "real_statutes": real_statutes,
        "fresh_ecfr": fresh_ecfr,
        "policycompiler": policycompiler,
        "deonticbench": deonticbench,
        "tool_use": tool_use,
        "b6": b6,
        "total_eval_seconds": (
            sum(row["wall_seconds"] for by_seed in rows.values() for row in by_seed.values())
            + (fresh_ecfr_row["wall_seconds"] if fresh_ecfr_row is not None else 0.0)
            + (tool_use.get("wall_seconds", 0.0) if isinstance(tool_use, dict) else 0.0)
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.json").open("x") as target:
        json.dump(summary, target, indent=2, allow_nan=False)
        target.write("\n")


def evaluate(
    config,
    root,
    arms,
    *,
    smoke,
    fixture,
    model_override=None,
    adapter_override=None,
    merged_model=False,
    seeds=None,
    suite="core",
    fresh_ecfr=None,
    fresh_wave="w1",
    deonticbench_snapshot=None,
    engine="vllm",
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    batch_size=DEFAULT_BATCH_SIZE,
    prompt_mode="standard",
    skip_tool_use=False,
    warm_engine=False,
):
    _validate_decode_args(
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        prompt_mode=prompt_mode,
        fresh_wave=fresh_wave,
    )
    if adapter_override is not None and arms == ("base",):
        raise ValueError("--adapter cannot be combined with --arm base")
    if merged_model:
        if fixture or arms != ("tuned",) or not model_override or adapter_override is not None:
            raise ValueError("--merged-model requires a standalone local --model for --arm tuned")
        manifest = json.loads((Path(model_override) / "merge_manifest.json").read_text())
        verification = manifest.get("verification", {})
        if (manifest.get("schema_version") != "policyforge-bf16-merge-v1"
                or verification.get("passed") is not True
                or verification.get("standalone_checkpoint") is not True
                or (Path(model_override) / "adapter_config.json").exists()):
            raise ValueError("--merged-model requires a verified standalone BF16 export")

    assets = None
    if not smoke and suite in ("core", "all"):
        from policyforge.eval.b6 import load_slices

        verify_statutes()
        assets = ROOT / "fixtures/b6-dev"
        load_slices(assets, "dev")
    resolved_ecfr = None
    if not smoke and suite in ("fresh-ecfr", "all"):
        resolved_ecfr = _resolve_fresh_ecfr_path(config, fresh_ecfr=fresh_ecfr, fresh_wave=fresh_wave, fixture=fixture)
        if resolved_ecfr is None or not resolved_ecfr.is_file():
            raise ValueError(
                f"suite {suite!r} requires fresh-ecfr (wave={fresh_wave!r}) amendments JSONL; "
                f"missing --fresh-ecfr and default paths {FRESH_WAVE_PATHS[fresh_wave]}"
            )
        verify_fresh_ecfr(resolved_ecfr)
    if not smoke and not fixture and suite in ("deonticbench", "all"):
        # Fail fast before loading weights if DeonticBench is missing under deonticbench or all.
        _resolve_deonticbench_snapshot(deonticbench_snapshot, config)

    stamp = ROOT / "source-commit.txt"
    env = _offline_env()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    if stamp.is_file():
        env["POLICYFORGE_EVAL_COMMIT"] = stamp.read_text().strip()

    want_adapter = "tuned" in arms and not merged_model
    if not fixture:
        if model_override is not None:
            model = model_override
            if want_adapter:
                if adapter_override is not None:
                    adapter = Path(adapter_override).resolve()
                elif "adapter" in config:
                    _, adapter = stage_models(config, root, True)
                else:
                    raise ValueError("--arm tuned with --model requires --adapter or config['adapter']")
            else:
                adapter = None
        else:
            model, adapter = stage_models(config, root, want_adapter and adapter_override is None)
            if want_adapter and adapter_override is not None:
                adapter = Path(adapter_override).resolve()

    # Allocate output atomically even if two judges run in the same UTC second.
    results = (root / "fixture" if fixture else root) / "results"
    results.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    output = Path(tempfile.mkdtemp(prefix=timestamp, dir=results))
    if fixture:
        if stamp.is_file():
            os.environ["POLICYFORGE_EVAL_COMMIT"] = env["POLICYFORGE_EVAL_COMMIT"]
        model, adapter, run = _fixture(
            config,
            output,
            want_adapter,
            model_override=model_override,
            adapter_override=adapter_override,
        )
    else:
        def run(invocation):
            subprocess.run(
                [sys.executable, "-m", "policyforge.eval.command", *invocation],
                cwd=ROOT,
                check=True,
                env=env,
                timeout=600 if smoke else 5400,
            )

    active_seeds = _resolve_seeds(seeds, smoke=smoke)
    resolved_eval_config = {
        "suite": suite,
        "fresh_wave": fresh_wave,
        "fresh_ecfr": str(resolved_ecfr) if resolved_ecfr is not None else None,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "engine": engine,
        "prompt_mode": prompt_mode,
        "seeds": list(active_seeds),
        "skip_tool_use": bool(skip_tool_use and suite != "tool-use"),
        "warm_engine": bool(warm_engine),
    }

    run_policycompiler = not smoke and suite in ("policycompiler", "all")
    run_deonticbench = not smoke and suite in ("deonticbench", "all")
    run_tool_use = not smoke and (suite == "tool-use" or (suite in ("core", "all") and not skip_tool_use))
    for arm in arms:
        arm_output = output / arm
        if arm == "tuned" and not fixture and not merged_model:
            arm_model, arm_adapter = _resolve_tuned_target(config, root, model, adapter, env=env)
        else:
            arm_model = model
            arm_adapter = adapter if arm == "tuned" else None
        plan = eval_plan(
            config,
            model=arm_model,
            adapter=arm_adapter,
            output=arm_output,
            assets=assets,
            smoke=smoke,
            fixture=fixture,
            seeds=active_seeds,
            suite=suite,
            fresh_ecfr=resolved_ecfr,
            fresh_wave=fresh_wave,
            engine=engine,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            prompt_mode=prompt_mode,
        )
        extras = {"model": str(arm_model)}
        arm_options = dict(
            model=arm_model, adapter=arm_adapter, arm_output=arm_output, engine=engine,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        deonticbench_options = dict(seed=active_seeds[0], snapshot=deonticbench_snapshot)
        if warm_engine and not fixture:
            commands = {}
            if run_policycompiler:
                commands["policycompiler"] = _policycompiler_command(config, prompt_mode=prompt_mode, **arm_options)
            if run_deonticbench:
                commands["deonticbench"] = _deonticbench_command(
                    config, fixture=False, **arm_options, **deonticbench_options,
                )
            if run_tool_use:
                commands["tool_use"] = _tool_use_command(config, fixture=False, **arm_options)
            extras.update(
                _run_warm_evaluators(plan, commands, arm_output=arm_output, engine=engine, env=env, smoke=smoke)
            )
        else:
            for invocation in plan:
                run(invocation)
            if run_policycompiler:
                extras["policycompiler"] = _run_policycompiler(
                    config, fixture=fixture, prompt_mode=prompt_mode, env=env, **arm_options,
                )
            if run_deonticbench:
                extras["deonticbench"] = _run_deonticbench(
                    config, env=env, fixture=fixture, **arm_options, **deonticbench_options,
                )
            if run_tool_use:
                extras["tool_use"] = _run_tool_use(config, env=env, fixture=fixture, **arm_options)

        write_summary(
            arm_output,
            arm,
            plan,
            fixture=fixture,
            smoke=smoke,
            suite=suite,
            extras=extras,
            eval_config=resolved_eval_config,
        )
    print(output)


def _load_config(config_path, *, model_override=None):
    if config_path.is_file():
        return json.loads(config_path.read_text())
    if model_override is not None:
        return {}
    raise FileNotFoundError(f"submission config not found: {config_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bundle", "stage-training", "smoke", "eval", "_policycompiler", "_warm_arm"))
    parser.add_argument("--config", type=Path, default=ROOT / "submission-config.json")
    parser.add_argument("--root", type=Path, required=True,
                        help="scratch directory for cached weights and separate invocation results")
    parser.add_argument("--arm", choices=("base", "tuned", "both"), default="both")
    parser.add_argument("--model", help="local model directory or cached HF model ID (runs offline without staging)")
    parser.add_argument("--adapter", type=Path, help="local LoRA adapter directory (for --arm tuned)")
    parser.add_argument("--merged-model", action="store_true",
                        help="evaluate a standalone BF16 export as --arm tuned")
    parser.add_argument("--template-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", action="append", dest="seeds",
                        help="evaluation seed (repeatable; defaults to 303 101 202 for eval, 303 for smoke)")
    parser.add_argument("--seeds", nargs="+", dest="seeds_multi", default=None,
                        help="comma- or space-separated evaluation seeds (e.g. --seeds 303,101,202)")
    parser.add_argument("--suite", choices=SUITES, default="core",
                        help="benchmark suite to run (default: core)")
    parser.add_argument("--fresh-wave", choices=FRESH_WAVES, default="w1",
                        help="fresh eCFR benchmark wave to run (default: w1)")
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm",
                        help="local inference backend (default: vllm; use transformers inside hopper-1.3.0)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="maximum generated tokens per reply (128..8192, default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="local prompts per batch (even integer 2..64, default: %(default)s)")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="standard",
                        help="compiler prompt mode (default: standard)")
    parser.add_argument("--fresh-ecfr", type=Path, default=None,
                        help="staged fresh eCFR amendments JSONL override for --suite fresh-ecfr or all")
    parser.add_argument("--deonticbench-snapshot", type=Path, default=None,
                        help="local DeonticBench hard snapshot directory (or companion JSONL) for --suite deonticbench or all")
    parser.add_argument("--skip-tool-use", action="store_true",
                        help="skip the offline 80-item Tool-Use Retention Suite on --suite core/all")
    parser.add_argument("--warm-engine", action="store_true",
                        help="reuse the local backend across compatible evaluations in one process per arm")
    parser.add_argument("--fixture", action="store_true", help="CPU-only rehearsal with synthetic replies")
    args = parser.parse_args(argv)
    if args.fixture and args.mode not in ("eval", "smoke"):
        parser.error("--fixture is for evaluation or smoke only")
    if args.adapter is not None and args.arm == "base":
        parser.error("--adapter cannot be combined with --arm base")

    combined_seeds = []
    if args.seeds:
        combined_seeds.extend(args.seeds)
    if args.seeds_multi:
        combined_seeds.extend(args.seeds_multi)

    arms = ("base", "tuned") if args.arm == "both" else (args.arm,)
    root = args.root.resolve()
    sys.path.insert(0, str(ROOT))
    _anonymous()
    try:
        if args.mode == "_warm_arm":
            _warm_arm(json.load(sys.stdin))
            return 0
        if args.mode == "_policycompiler":
            _exec_policycompiler(
                {"template_sha256": args.template_sha256},
                model=args.model,
                adapter=args.adapter,
                arm_output=root,
                fixture=args.fixture,
                engine=args.engine,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                prompt_mode=args.prompt_mode,
            )
            return 0
        config = _load_config(args.config, model_override=args.model)
        if args.template_sha256:
            config["template_sha256"] = args.template_sha256
        if args.mode == "bundle":
            bundle_evaluator(args.config, root)
        elif args.mode == "stage-training":
            stage_training(config, root)
        else:
            evaluate(
                config,
                root,
                arms,
                smoke=args.mode == "smoke",
                fixture=args.fixture,
                model_override=args.model,
                adapter_override=args.adapter,
                merged_model=args.merged_model,
                seeds=combined_seeds or None,
                suite=args.suite,
                fresh_ecfr=args.fresh_ecfr,
                fresh_wave=args.fresh_wave,
                deonticbench_snapshot=args.deonticbench_snapshot,
                engine=args.engine,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                prompt_mode=args.prompt_mode,
                skip_tool_use=args.skip_tool_use,
                warm_engine=args.warm_engine,
            )
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
