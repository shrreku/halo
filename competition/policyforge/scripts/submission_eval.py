"""Run the short Halo smoke or full offline three-seed eval with anonymously staged or local weights.

Judge-friendly CLI (Halo submission template compliant):
  - Score base or tuned separately (or both) on 1 or 3 seeds, 100% offline (HF_HUB_OFFLINE=1):
      python scripts/submission_eval.py eval --root /tmp/pf --arm base  --model <path-or-id> --seed 303 --suite policycompiler
      python scripts/submission_eval.py eval --root /tmp/pf --arm tuned --model <path-or-id> --adapter <lora-dir> --seed 303 --suite policycompiler
  - Supported suites: core (default: dev + dev-hard + screen-v2 + real-statutes + B6),
    dev-hard, policycompiler, deonticbench, fresh-ecfr, all.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (303, 101, 202)
SUITES = ("core", "dev-hard", "policycompiler", "deonticbench", "fresh-ecfr", "all")
SHA = re.compile(r"[0-9a-f]{40}")
MODEL_FILES = ("*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _resolve_seeds(seeds, *, smoke=False):
    if seeds:
        resolved = []
        for raw in seeds:
            seed = int(raw)
            if seed not in resolved:
                resolved.append(seed)
        return tuple(resolved)
    return SEEDS[:1] if smoke else SEEDS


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
    engine="vllm",
):
    """Build deterministic offline command.py invocations for B1/B6/fresh-ecfr suites."""
    if suite in ("policycompiler", "deonticbench"):
        return []

    common = ["--model", str(model), "--engine", engine]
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
        ecfr_path = Path(fresh_ecfr) if fresh_ecfr is not None else _default_fresh_ecfr(config, fixture=fixture)
        if ecfr_path is None or not ecfr_path.is_file():
            raise ValueError(
                "fresh-ecfr suite requires a staged amendments JSONL via --fresh-ecfr, "
                "config['fresh_ecfr'], or fixtures/fresh-ecfr/amendments.jsonl"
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
        ecfr_path = Path(fresh_ecfr) if fresh_ecfr is not None else _default_fresh_ecfr(config, fixture=False)
        if ecfr_path is not None and ecfr_path.is_file():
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


def _default_fresh_ecfr(config, *, fixture=False):
    configured = config.get("fresh_ecfr")
    if configured:
        candidate = Path(configured)
        return candidate if candidate.is_absolute() else (ROOT / candidate)
    for rel in ("data/fresh-dec2026/amendments.jsonl", "fixtures/fresh-ecfr/amendments.jsonl"):
        default = ROOT / rel
        if default.is_file():
            return default
    if fixture:
        return ROOT / "fixtures/real-statutes-eval/amendments.jsonl"
    return None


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
    blocked_suffixes = ("_API_KEY", "_TOKEN", "_SECRET")
    blocked_prefixes = ("OPENAI_", "BASETEN_", "NEBIUS_", "OPENROUTER_", "FIRECRAWL_", "TAVILY_", "WHITE_CIRCLE_", "MODAL_")
    env = {
        k: v
        for k, v in raw.items()
        if not k.upper().endswith(blocked_suffixes) and not k.upper().startswith(blocked_prefixes)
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
        for script_name in ("submission_eval.py", "eval_deonticbench.py"):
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
    adapter_path = snapshot(adapter, ADAPTER_FILES)
    if not (adapter_path / ADAPTER_FILES[0]).is_file():
        raise ValueError("staged adapter snapshot is missing its config")
    if digest(adapter_path / ADAPTER_FILES[1]) != adapter["sha256"]:
        raise ValueError("staged adapter checksum mismatch")
    return model_path, adapter_path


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


def _run_policycompiler(config, *, model, adapter, arm_output, fixture, engine="vllm", env=None):
    if not fixture:
        out_dir = arm_output / "policycompiler"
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
        ]
        if adapter is not None:
            cmd.extend(("--adapter", str(adapter)))
        if config.get("template_sha256"):
            cmd.extend(("--template-sha256", config["template_sha256"]))
        subprocess.run(cmd, cwd=ROOT, check=True, env=env if env is not None else _offline_env(), timeout=5400)
        return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    return _exec_policycompiler(config, model=model, adapter=adapter, arm_output=arm_output, fixture=True, engine=engine)


def _exec_policycompiler(config, *, model, adapter, arm_output, fixture, engine="vllm"):
    from policyforge.data_factory.policycompiler_eval import (
        EXPOSED_POLICY_IDS,
        load_stage,
        score_policycompiler,
    )
    from policyforge.eval.backends import LOCAL_BATCH_SIZE, _offline_environment, load_local_backend

    stage_dir = ROOT / "fixtures/ext-eval/policycompiler"
    data = load_stage(stage_dir)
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
            expect_template_sha=config.get("template_sha256"),
        )

        def generate(prompts):
            replies = []
            for start in range(0, len(prompts), LOCAL_BATCH_SIZE):
                replies.extend(backend.generate(prompts[start:start + LOCAL_BATCH_SIZE]))
            return replies

    receipts = []
    metrics, predictions = score_policycompiler(data, generate, policy_receipts=receipts)
    clean_preds = [row for row in predictions if row["policy_id"] not in EXPOSED_POLICY_IDS]
    clean_correct = sum(row["expected"] == row["predicted"] for row in clean_preds)
    metrics["non_exposed"] = {
        "excluded_policy_ids": list(EXPOSED_POLICY_IDS),
        "policy_count": len({row["policy_id"] for row in clean_preds}),
        "case_count": len(clean_preds),
        "correct": clean_correct,
        "accuracy": clean_correct / len(clean_preds) if clean_preds else None,
    }
    metrics["fixture"] = fixture
    metrics["model"] = str(model)
    metrics["adapter"] = str(adapter) if adapter is not None else None

    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in predictions),
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def _run_deonticbench(config, *, model, adapter, arm_output, seed, env, fixture, snapshot=None, engine="vllm"):
    out_dir = arm_output / "deonticbench"
    script = ROOT / "scripts/eval_deonticbench.py"
    if not script.is_file():
        raise ValueError(f"missing DeonticBench evaluator script: {script}")

    if fixture:
        cmd = [sys.executable, str(script), "--fixture", "--out", str(out_dir)]
    else:
        snap = Path(snapshot) if snapshot is not None else _default_deonticbench_snapshot(config)
        if snap is None or not snap.is_file():
            raise ValueError(
                "DeonticBench hard snapshot not found locally; pass --deonticbench-snapshot PATH "
                "or stage data/heldout/deonticbench/hard.jsonl"
            )
        cmd = [
            sys.executable,
            str(script),
            "--model",
            str(model),
            "--engine",
            engine,
            "--snapshot",
            str(snap),
            "--seed",
            str(seed),
            "--out",
            str(out_dir),
        ]
        if adapter is not None:
            cmd.extend(("--adapter", str(adapter)))
        if config.get("template_sha256"):
            cmd.extend(("--expect-template-sha", config["template_sha256"]))

    subprocess.run(cmd, cwd=ROOT, check=True, env=env, timeout=5400)
    return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))


def _default_deonticbench_snapshot(config):
    configured = config.get("deonticbench_snapshot")
    if configured:
        candidate = Path(configured)
        return candidate if candidate.is_absolute() else (ROOT / candidate)
    from policyforge.eval import deonticbench as db

    default = db.default_snapshot()
    return default if default.is_file() else None


def write_summary(output, arm, plan, *, fixture, smoke, suite="core", extras=None):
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

    summary = {
        "fixture": fixture,
        "mode": "smoke" if smoke else "eval",
        "suite": suite,
        "arm": arm,
        "seeds": seeds,
        "commit": fixed.get("commit"),
        "model": fixed.get("model") or extras.get("model"),
        "adapter_sha256": fixed.get("adapter_sha256"),
        "template_sha256": fixed.get("template_sha256"),
        "fresh": {
            split: {
                "mean_b1": sum(row["b1"] for row in by_seed.values()) / len(by_seed),
                "by_seed": {
                    seed: {key: row[key] for key in ("b1", "amendment_count", "input_sha256")}
                    for seed, row in by_seed.items()
                },
            }
            for split, by_seed in rows.items()
        },
        "screen_v2": fixed.get("b1_screen_v2"),
        "real_statutes": fixed.get("b1_adjudicated") if first_split is not None else None,
        "fresh_ecfr": fresh_ecfr_row.get("b1_adjudicated") if fresh_ecfr_row is not None else None,
        "policycompiler": extras.get("policycompiler"),
        "deonticbench": extras.get("deonticbench"),
        "b6": fixed.get("b6"),
        "total_eval_seconds": sum(
            row["wall_seconds"] for by_seed in rows.values() for row in by_seed.values()
        ) + (fresh_ecfr_row["wall_seconds"] if fresh_ecfr_row is not None else 0.0),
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
    seeds=None,
    suite="core",
    fresh_ecfr=None,
    deonticbench_snapshot=None,
    engine="vllm",
):
    if adapter_override is not None and arms == ("base",):
        raise ValueError("--adapter cannot be combined with --arm base")

    assets = None
    if not smoke and suite in ("core", "all"):
        from policyforge.eval.b6 import load_slices

        verify_statutes()
        assets = ROOT / "fixtures/b6-dev"
        load_slices(assets, "dev")
    if not smoke and suite in ("fresh-ecfr", "all"):
        ecfr_path = Path(fresh_ecfr) if fresh_ecfr is not None else _default_fresh_ecfr(config, fixture=fixture)
        verify_fresh_ecfr(ecfr_path)

    stamp = ROOT / "source-commit.txt"
    env = _offline_env()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    if stamp.is_file():
        env["POLICYFORGE_EVAL_COMMIT"] = stamp.read_text().strip()

    want_adapter = "tuned" in arms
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
    for arm in arms:
        arm_output = output / arm
        arm_adapter = adapter if arm == "tuned" else None
        plan = eval_plan(
            config,
            model=model,
            adapter=arm_adapter,
            output=arm_output,
            assets=assets,
            smoke=smoke,
            fixture=fixture,
            seeds=active_seeds,
            suite=suite,
            fresh_ecfr=fresh_ecfr,
            engine=engine,
        )
        for invocation in plan:
            run(invocation)

        extras = {"model": str(model)}
        if not smoke and suite in ("policycompiler", "all"):
            extras["policycompiler"] = _run_policycompiler(
                config,
                model=model,
                adapter=arm_adapter,
                arm_output=arm_output,
                fixture=fixture,
                engine=engine,
                env=env,
            )
        if not smoke and suite in ("deonticbench", "all"):
            can_run_db = fixture or (
                deonticbench_snapshot is not None
                or _default_deonticbench_snapshot(config) is not None
            )
            if suite == "deonticbench" or can_run_db:
                extras["deonticbench"] = _run_deonticbench(
                    config,
                    model=model,
                    adapter=arm_adapter,
                    arm_output=arm_output,
                    seed=active_seeds[0],
                    env=env,
                    fixture=fixture,
                    snapshot=deonticbench_snapshot,
                    engine=engine,
                )

        write_summary(arm_output, arm, plan, fixture=fixture, smoke=smoke, suite=suite, extras=extras)
    print(output)


def _load_config(config_path, *, model_override=None):
    if config_path.is_file():
        return json.loads(config_path.read_text())
    if model_override is not None:
        return {}
    raise FileNotFoundError(f"submission config not found: {config_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bundle", "stage-training", "smoke", "eval", "_policycompiler"))
    parser.add_argument("--config", type=Path, default=ROOT / "submission-config.json")
    parser.add_argument("--root", type=Path, required=True,
                        help="scratch directory for cached weights and separate invocation results")
    parser.add_argument("--arm", choices=("base", "tuned", "both"), default="both")
    parser.add_argument("--model", help="local model directory or cached HF model ID (runs offline without staging)")
    parser.add_argument("--adapter", type=Path, help="local LoRA adapter directory (for --arm tuned)")
    parser.add_argument("--template-sha256", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, action="append", dest="seeds",
                        help="evaluation seed (repeatable; defaults to 303 101 202 for eval, 303 for smoke)")
    parser.add_argument("--suite", choices=SUITES, default="core",
                        help="benchmark suite to run (default: core)")
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm",
                        help="local inference backend (default: vllm; use transformers inside hopper-1.3.0)")
    parser.add_argument("--fresh-ecfr", type=Path, default=None,
                        help="staged fresh eCFR amendments JSONL for --suite fresh-ecfr or all")
    parser.add_argument("--deonticbench-snapshot", type=Path, default=None,
                        help="local DeonticBench hard snapshot path for --suite deonticbench or all")
    parser.add_argument("--fixture", action="store_true", help="CPU-only rehearsal with synthetic replies")
    args = parser.parse_args(argv)
    if args.fixture and args.mode not in ("eval", "smoke"):
        parser.error("--fixture is for evaluation or smoke only")
    if args.adapter is not None and args.arm == "base":
        parser.error("--adapter cannot be combined with --arm base")
    arms = ("base", "tuned") if args.arm == "both" else (args.arm,)
    root = args.root.resolve()
    sys.path.insert(0, str(ROOT))
    _anonymous()
    try:
        if args.mode == "_policycompiler":
            _exec_policycompiler(
                {"template_sha256": args.template_sha256},
                model=args.model,
                adapter=args.adapter,
                arm_output=root,
                fixture=args.fixture,
                engine=args.engine,
            )
            return 0
        config = _load_config(args.config, model_override=args.model)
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
                seeds=args.seeds,
                suite=args.suite,
                fresh_ecfr=args.fresh_ecfr,
                deonticbench_snapshot=args.deonticbench_snapshot,
                engine=args.engine,
            )
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
