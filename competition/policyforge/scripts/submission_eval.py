"""Run the short Halo smoke or full three-seed eval with anonymously staged weights."""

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
SHA = re.compile(r"[0-9a-f]{40}")
MODEL_FILES = ("*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def eval_plan(config, *, model, adapter, output, assets, smoke=False, fixture=False):
    common = ["--model", str(model), "--engine", "vllm", "--expect-template-sha", config["template_sha256"]]
    if assets is not None:
        common.extend(("--assets", str(assets)))
    statutes = ROOT / "fixtures/real-statutes-eval/amendments.jsonl"
    splits = (("dev", 24),) if smoke else (("dev", 120), ("dev-hard", 48))
    plan = []
    for split, amendments in splits:
        for seed in (SEEDS[:1] if smoke else SEEDS):
            flags = ["--skip-b6"]
            if not smoke and (split, seed) == ("dev", SEEDS[0]):
                flags = ["--screen-v2", "--allow-heldout", "--adjudicated", str(statutes)]
            args = [*common, "--split", split, "--seed", str(seed),
                    "--amendments", str(24 if fixture else amendments),
                    "--out", str(output / split / str(seed)), *flags]
            if adapter is not None:
                args.extend(("--adapter", str(adapter)))
            plan.append(args)
    return plan


def verify_statutes():
    root = ROOT / "fixtures/real-statutes-eval"
    manifest = json.loads((root / "amendments.manifest.json").read_text())
    sha = digest(root / "amendments.jsonl")
    if (manifest.get("sha256") != sha or
            (root / "amendments.sha256").read_text().strip() != f"{sha}  amendments.jsonl"):
        raise ValueError("sealed real-statutes fixture SHA-256 mismatch")


def _anonymous():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")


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
        shutil.copyfile(ROOT / "scripts/submission_eval.py", scripts / "submission_eval.py")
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

    def snapshot(pin, patterns):
        return Path(snapshot_download(pin["repo"], revision=pin["revision"], token=False,
                                      cache_dir=root / "hub", allow_patterns=patterns)).resolve()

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


def _fixture(config, output, want_adapter):
    from policyforge.eval import command

    class FixtureBackend:
        engine = "fixture"
        replies_at_token_limit = 0
        template_fingerprint = {"template_sha256": config["template_sha256"]}

        def generate(self, prompts):
            return ["42" for _ in prompts]

    adapter = None
    if want_adapter:
        adapter = output / "adapter"
        adapter.mkdir()
        (adapter / ADAPTER_FILES[1]).write_bytes(b"POLICYFORGE CPU FIXTURE")
    command.load_local_backend = lambda *args, **kwargs: FixtureBackend()
    return output / "base", adapter, command.main


def write_summary(output, arm, plan, *, fixture, smoke):
    rows = {}
    for invocation in plan:
        result_dir = Path(invocation[invocation.index("--out") + 1])
        row = json.loads((result_dir / "metrics.json").read_text())
        rows.setdefault(row["split"], {})[row["seed"]] = row
    fixed = rows["dev"][SEEDS[0]]
    summary = {
        "fixture": fixture,
        "mode": "smoke" if smoke else "eval",
        "arm": arm,
        "seeds": list(rows["dev"]),
        "commit": fixed["commit"],
        "model": fixed["model"],
        "adapter_sha256": fixed["adapter_sha256"],
        "template_sha256": fixed["template_sha256"],
        "fresh": {
            split: {
                "mean_b1": sum(row["b1"] for row in by_seed.values()) / len(by_seed),
                "by_seed": {seed: {key: row[key] for key in ("b1", "amendment_count", "input_sha256")}
                            for seed, row in by_seed.items()},
            }
            for split, by_seed in rows.items()
        },
        "screen_v2": fixed.get("b1_screen_v2"),
        "real_statutes": fixed.get("b1_adjudicated"),
        "b6": fixed["b6"],
        "total_eval_seconds": sum(row["wall_seconds"] for by_seed in rows.values() for row in by_seed.values()),
    }
    with (output / "summary.json").open("x") as target:
        json.dump(summary, target, indent=2, allow_nan=False)
        target.write("\n")


def evaluate(config, root, arms, *, smoke, fixture):
    assets = None
    if not smoke:
        from policyforge.eval.b6 import load_slices

        verify_statutes()
        assets = ROOT / "fixtures/b6-dev"
        load_slices(assets, "dev")
    stamp = ROOT / "source-commit.txt"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    if stamp.is_file():
        env["POLICYFORGE_EVAL_COMMIT"] = stamp.read_text().strip()

    want_adapter = "tuned" in arms
    if not fixture:
        model, adapter = stage_models(config, root, want_adapter)

    # Allocate output atomically even if two judges run in the same UTC second.
    results = (root / "fixture" if fixture else root) / "results"
    results.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    output = Path(tempfile.mkdtemp(prefix=timestamp, dir=results))
    if fixture:
        if stamp.is_file():
            os.environ["POLICYFORGE_EVAL_COMMIT"] = env["POLICYFORGE_EVAL_COMMIT"]
        model, adapter, run = _fixture(config, output, want_adapter)
    else:
        def run(invocation):
            subprocess.run([sys.executable, "-m", "policyforge.eval.command", *invocation],
                           cwd=ROOT, check=True, env=env, timeout=600 if smoke else 5400)

    for arm in arms:
        arm_output = output / arm
        plan = eval_plan(config, model=model, adapter=adapter if arm == "tuned" else None, output=arm_output,
                         assets=assets, smoke=smoke, fixture=fixture)
        for invocation in plan:
            run(invocation)
        write_summary(arm_output, arm, plan, fixture=fixture, smoke=smoke)
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bundle", "stage-training", "smoke", "eval"))
    parser.add_argument("--config", type=Path, default=ROOT / "submission-config.json")
    parser.add_argument("--root", type=Path, required=True,
                        help="scratch directory for cached weights and separate invocation results")
    parser.add_argument("--arm", choices=("base", "tuned", "both"), default="both")
    parser.add_argument("--fixture", action="store_true", help="CPU-only rehearsal with synthetic replies")
    args = parser.parse_args(argv)
    if args.fixture and args.mode not in ("eval", "smoke"):
        parser.error("--fixture is for evaluation or smoke only")
    arms = ("base", "tuned") if args.arm == "both" else (args.arm,)
    root = args.root.resolve()
    sys.path.insert(0, str(ROOT))
    _anonymous()
    try:
        config = json.loads(args.config.read_text())
        if args.mode == "bundle":
            bundle_evaluator(args.config, root)
        elif args.mode == "stage-training":
            stage_training(config, root)
        else:
            evaluate(config, root, arms, smoke=args.mode == "smoke", fixture=args.fixture)
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
