"""Stage pinned public assets, or evaluate the same PolicyForge suites for either model arm."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (303, 101, 202)
SHA = re.compile(r"[0-9a-f]{40}")
MODEL_FILES = ("*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def eval_plan(config, root, arm):
    common = [
        "--model", str(root / "base"), "--assets", str(root / "b6"),
        "--engine", "vllm", "--expect-template-sha", config["template_sha256"],
    ]
    statutes = ROOT / "fixtures/real-statutes-eval"
    plan = []
    for split, amendments in (("dev", 120), ("dev-hard", 48)):
        for seed in SEEDS:
            flags = ["--skip-b6"]
            if (split, seed) == ("dev", SEEDS[0]):
                flags = ["--screen-v2", "--allow-heldout", "--adjudicated", str(statutes / "amendments.jsonl")]
            output = root / "results" / arm / split / str(seed)
            args = [*common, "--split", split, "--seed", str(seed), "--amendments", str(amendments),
                    "--out", str(output), *flags]
            if arm == "tuned":
                args.extend(("--adapter", str(root / "adapter")))
            plan.append(args)
    return plan


def verify_stage(config, root, *, want_adapter):
    path = root / "stage.json"
    if not path.is_file():
        raise ValueError("stage assets before evaluation")
    staged = json.loads(path.read_text())
    for key in ("track", "base", *(("adapter",) if want_adapter else ())):
        if staged.get(key) != config[key]:
            raise ValueError(f"staged {key} does not match the pinned configuration")
    if want_adapter and digest(root / "adapter" / ADAPTER_FILES[1]) != config["adapter"]["sha256"]:
        raise ValueError("staged adapter checksum mismatch")


def verify_statutes():
    root = ROOT / "fixtures/real-statutes-eval"
    manifest = json.loads((root / "amendments.manifest.json").read_text())
    sha = digest(root / "amendments.jsonl")
    if (manifest.get("sha256") != sha or
            (root / "amendments.sha256").read_text().strip() != f"{sha}  amendments.jsonl"):
        raise ValueError("sealed real-statutes fixture SHA-256 mismatch")


def _anonymous():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")


def _validate_pin(pin):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", pin["repo"]) or not SHA.fullmatch(pin["revision"]):
        raise ValueError("set the final public Hub ID and immutable 40-character revision before staging")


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
        for file in ("submission_eval.py", "stage_eval_assets.py"):
            shutil.copyfile(ROOT / "scripts" / file, scripts / file)
        shutil.copyfile(config_path, staged / "submission-config.json")
        (staged / "source-commit.txt").write_text(commit + "\n")
        staged.rename(dest)


def stage_eval(config, root, want_adapter):
    _validate_pin(config["base"])
    if want_adapter:
        _validate_pin(config["adapter"])
    if (root / "stage.json").exists():
        verify_stage(config, root, want_adapter=want_adapter)
        return
    from huggingface_hub import snapshot_download

    for name, patterns in (("base", MODEL_FILES), ("adapter", ADAPTER_FILES)):
        if name == "adapter" and not want_adapter:
            continue
        pin = config[name]
        snapshot_download(pin["repo"], revision=pin["revision"], token=False,
                          local_dir=root / name, allow_patterns=patterns)
    if want_adapter and digest(root / "adapter" / ADAPTER_FILES[1]) != config["adapter"]["sha256"]:
        raise ValueError("downloaded adapter checksum mismatch")
    stage_b6(root)
    receipt = {"track": config["track"], "base": config["base"],
               "adapter": config["adapter"] if want_adapter else None}
    (root / "stage.json").write_text(json.dumps(receipt, indent=2) + "\n")


def stage_b6(root):
    from scripts.stage_eval_assets import _fetch_sources
    from policyforge.eval.b6 import load_slices, stage_slices

    if not (root / "b6").exists():
        rows, hashes = _fetch_sources()
        stage_slices(root / "b6", "dev", rows, source_hashes=hashes)
    load_slices(root / "b6", "dev")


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


def _fixture(config, root, arms):
    from policyforge.eval import command
    from policyforge.eval.b6 import stage_slices

    rows = {
        "ifeval": [{"key": index, "prompt": f"Use no commas. Task {index}.",
                    "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]} for index in range(24)],
        "gsm8k": [{"question": f"How much is six times seven? Task {index}.", "answer": "Multiply.\n#### 42"}
                  for index in range(24)],
        "mmlu_pro": [{"question_id": index, "question": f"Select the prime. Task {index}.",
                      "options": ["4", "5"], "answer": "B"} for index in range(24)],
    }

    class FixtureBackend:
        engine = "fixture"
        replies_at_token_limit = 0
        template_fingerprint = {"template_sha256": config["template_sha256"]}

        def generate(self, prompts):
            return ["42" for _ in prompts]

    # Fixture results use a distinct root and a stamped backend so they cannot pass as model evidence.
    root = root / "fixture"
    stage_slices(root / "b6", "dev", rows, counts=dict.fromkeys(rows, 1))
    if "tuned" in arms:
        (root / "adapter").mkdir()
        (root / "adapter" / ADAPTER_FILES[1]).write_bytes(b"POLICYFORGE CPU FIXTURE")
    command.load_local_backend = lambda *args, **kwargs: FixtureBackend()
    for arm in arms:
        for args in eval_plan(config, root, arm):
            args[args.index("--amendments") + 1] = "24"
            command.main(args)


def write_summary(root, arm, fixture):
    rows = {}
    for split in ("dev", "dev-hard"):
        rows[split] = {seed: json.loads(
            (root / "results" / arm / split / str(seed) / "metrics.json").read_text()
        ) for seed in SEEDS}
    fixed = rows["dev"][SEEDS[0]]
    summary = {
        "fixture": fixture,
        "arm": arm,
        "seeds": list(SEEDS),
        "commit": fixed["commit"],
        "model": fixed["model"],
        "adapter_sha256": fixed["adapter_sha256"],
        "template_sha256": fixed["template_sha256"],
        "fresh": {
            split: {
                "mean_b1": sum(row["b1"] for row in by_seed.values()) / len(SEEDS),
                "by_seed": {seed: {key: row[key] for key in ("b1", "amendment_count", "input_sha256")}
                            for seed, row in by_seed.items()},
            }
            for split, by_seed in rows.items()
        },
        "screen_v2": fixed["b1_screen_v2"],
        "real_statutes": fixed["b1_adjudicated"],
        "b6": fixed["b6"],
        "total_eval_seconds": sum(row["wall_seconds"] for by_seed in rows.values() for row in by_seed.values()),
    }
    with (root / "results" / arm / "summary.json").open("x") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bundle", "stage", "stage-b6", "stage-training", "eval"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True,
                        help="scratch directory visible to both staging and evaluation")
    parser.add_argument("--arm", choices=("base", "tuned", "both"), default="both")
    parser.add_argument("--fixture", action="store_true", help="CPU-only rehearsal with synthetic replies")
    args = parser.parse_args(argv)
    if args.fixture and args.mode != "eval":
        parser.error("--fixture is for eval only")
    arms = ("base", "tuned") if args.arm == "both" else (args.arm,)
    root = args.root.resolve()
    sys.path.insert(0, str(ROOT))
    _anonymous()
    try:
        config = json.loads(args.config.read_text())
        if args.mode == "bundle":
            bundle_evaluator(args.config, root)
        elif args.mode == "stage":
            bundle_evaluator(args.config, root)
            stage_eval(config, root, "tuned" in arms)
        elif args.mode == "stage-b6":
            stage_b6(root)
        elif args.mode == "stage-training":
            stage_training(config, root)
        else:
            stamp = ROOT / "source-commit.txt"
            if stamp.is_file():
                os.environ["POLICYFORGE_EVAL_COMMIT"] = stamp.read_text().strip()
            verify_statutes()
            if args.fixture:
                _fixture(config, root, arms)
                for arm in arms:
                    write_summary(root / "fixture", arm, fixture=True)
            else:
                verify_stage(config, root, want_adapter="tuned" in arms)
                env = dict(os.environ)
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
                for arm in arms:
                    for invocation in eval_plan(config, root, arm):
                        subprocess.run([sys.executable, "-m", "policyforge.eval.command", *invocation],
                                       cwd=ROOT, check=True, env=env, timeout=5400)
                    write_summary(root, arm, fixture=False)
            print(root / ("fixture/results" if args.fixture else "results"))
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
