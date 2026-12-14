#!/usr/bin/env python
"""Score a local Base or Tuned model on the selected sealed fresh blind suite, fully offline.

Examples:
  # Judged run (3 seeds, staged weights, no network, no API keys)
  python scripts/eval_fresh_blind.py --model /models/base --adapter /adapters/tuned \\
      --engine vllm --seeds 101,202,303 --expect-template-sha <sha> --out runs/fbv3-tuned
  # Paired comparison against a saved Base run
  python scripts/eval_fresh_blind.py --model /models/base --seeds 101,202,303 --out runs/fbv3-base
  python scripts/eval_fresh_blind.py --model /models/base --adapter A --out runs/fbv3-tuned \\
      --compare-base runs/fbv3-base
  # CPU smoke with a deterministic fixture backend (no weights)
  python scripts/eval_fresh_blind.py --fixture gold --seeds 101 --max-families 4 --out /tmp/fbv3

Writes `predictions.jsonl` (one row per amendment version: prompt hash, reply, extracted program,
decisions, truth) and `metrics.json` (per-seed and pooled B1 by stratum and family, family-clustered
bootstrap 95% CI, reopening recall, false-alert rate, invalid-program rate, conditional B1 on shared
executable items, exact paired family sign test with --compare-base, and the suite seal).
"""

from __future__ import annotations

import os

for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
              "HF_HUB_DISABLE_IMPLICIT_TOKEN", "VLLM_NO_USAGE_STATS"):
    os.environ[_name] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval import fresh_blind_v3 as fb  # noqa: E402
from policyforge.eval.b1 import score_prepared, summarize  # noqa: E402
from policyforge.eval.backends import LOCAL_BATCH_SIZE, LOCAL_MAX_NEW_TOKENS, add_max_new_tokens_argument  # noqa: E402
from policyforge.eval.compile import extract_program  # noqa: E402

PROMPT_MODES = {
    "standard": "zero_shot",
    "zero_shot": "zero_shot",
    "one_shot": "one_shot",
    "strong_contract": "strong_contract",
}
STANDARD_COMPILER_PROMPT_MODE = "zero_shot"
STANDARD_MAX_NEW_TOKENS = LOCAL_MAX_NEW_TOKENS
FIXTURES = ("gold", "old_only", "invalid", "mixed")


class FixtureBackend:
    """Deterministic offline replies for CPU tests: no weights, no network."""

    engine = "fixture"
    replies_at_token_limit = 0

    def __init__(self, kind: str, replies: dict[str, str]):
        self.kind = kind
        self.replies = replies
        self.template_fingerprint = {"template_sha256": None, "fixture": kind}
        self.model_path = f"fixture:{kind}"

    def generate(self, prompts: list[str], *, temperature: float = 0, seed: int = 0) -> list[str]:
        return [self.replies[prompt] for prompt in prompts]


def _fixture_reply(kind: str, item: dict, version: str, family_index: int) -> str:
    if "old_reference_code" in item:
        gold = item[f"{version}_reference_code"]
        stale = item["old_reference_code"]
    else:
        gold = item[version]["reference"]
        stale = item["old"]["reference"]
    code = {"gold": gold, "old_only": stale, "invalid": None,
            "mixed": gold if family_index % 2 == 0 else stale}[kind]
    if code is None:
        return "I cannot compile this policy."
    return f"Clauses: see policy.\n```python\n{code}```\n"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _weights_sha256(model_ref: str | None) -> str | None:
    if not model_ref:
        return None
    p = Path(model_ref)
    if not p.is_dir():
        return None
    for candidate in ("merge_manifest.json", "model.safetensors.index.json"):
        fp = p / candidate
        if fp.is_file():
            return _file_sha256(fp)
    shards = sorted(p.glob("*.safetensors"))
    if len(shards) == 1:
        return _file_sha256(shards[0])
    if shards:
        # Hash shard filenames + sizes + safetensors header bytes (fast, deterministic for multi-GB models).
        h = hashlib.sha256()
        for shard in shards:
            size = shard.stat().st_size
            with shard.open("rb") as fh:
                prefix = fh.read(65536)
            h.update(f"{shard.name}:{size}:".encode("utf-8"))
            h.update(hashlib.sha256(prefix).digest())
        return h.hexdigest()
    return None


def _base_weights_sha256(model_ref: str | None, *, adapter: Path | None = None) -> str | None:
    """Return the underlying Base model weight fingerprint for pairing checks.

    - With `--adapter`, `--model` IS the Base checkpoint, so this equals `_weights_sha256(model_ref)`.
    - Without `--adapter` on a merged checkpoint directory containing `merge_manifest.json`, returns
      `base_weights_sha256` from the manifest when present (never conflating merged weights with Base).
    - Without `--adapter` on a Base checkpoint directory, equals `_weights_sha256(model_ref)`.
    """
    if not model_ref:
        return None
    p = Path(model_ref)
    if not p.is_dir():
        return None
    if adapter is not None:
        return _weights_sha256(model_ref)
    merge_manifest = p / "merge_manifest.json"
    if merge_manifest.is_file():
        try:
            data = json.loads(merge_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        val = data.get("base_weights_sha256")
        return val if isinstance(val, str) and val.strip() else None
    return _weights_sha256(model_ref)


def primary_endpoint_invalid_reasons(
    *,
    fixture: str | None,
    max_families: int | None,
    seed_list: list[int],
    prompt_mode: str,
    max_new_tokens: int,
    enable_prefix_caching: bool = False,
) -> list[str]:
    """Return every protocol deviation that invalidates `primary_endpoint_valid`."""
    reasons: list[str] = []
    if fixture:
        reasons.append(f"fixture={fixture!r}")
    if max_families:
        reasons.append(f"max_families={max_families}")
    if sorted(seed_list) != list(fb.DEFAULT_SEEDS):
        reasons.append(f"seeds={seed_list!r} != {list(fb.DEFAULT_SEEDS)!r}")
    compiler_mode = PROMPT_MODES.get(prompt_mode, prompt_mode)
    if compiler_mode != STANDARD_COMPILER_PROMPT_MODE:
        reasons.append(
            f"nonstandard prompt_mode={prompt_mode!r} "
            f"(compiler_prompt_mode={compiler_mode!r} != {STANDARD_COMPILER_PROMPT_MODE!r})"
        )
    if max_new_tokens != STANDARD_MAX_NEW_TOKENS:
        reasons.append(f"nonstandard max_new_tokens={max_new_tokens} != {STANDARD_MAX_NEW_TOKENS}")
    if enable_prefix_caching:
        reasons.append("enable_prefix_caching=True")
    return reasons


def is_primary_endpoint_valid(
    *,
    fixture: str | None,
    max_families: int | None,
    seed_list: list[int],
    prompt_mode: str,
    max_new_tokens: int,
    enable_prefix_caching: bool = False,
) -> bool:
    return not primary_endpoint_invalid_reasons(
        fixture=fixture,
        max_families=max_families,
        seed_list=seed_list,
        prompt_mode=prompt_mode,
        max_new_tokens=max_new_tokens,
        enable_prefix_caching=enable_prefix_caching,
    )


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=("fresh_blind_v3", "fresh_blind_hard_v4", "fresh_blind_v5"),
                        default="fresh_blind_v3")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--model", help="Staged full checkpoint directory or cached HF id (local files only)")
    backend.add_argument("--fixture", choices=FIXTURES, help="CPU test backend; never a reportable result")
    parser.add_argument("--adapter", type=Path, help="Staged LoRA adapter (Tuned); omit for Base")
    parser.add_argument("--engine", choices=("transformers", "vllm"), default="transformers")
    parser.add_argument("--no-prefix-caching", dest="no_prefix_caching", action="store_true", default=True,
                        help="Disable vLLM prefix caching (default: True, matching submission_eval.py)")
    parser.add_argument("--enable-prefix-caching", dest="no_prefix_caching", action="store_false",
                        help="Explicitly allow vLLM prefix caching (not recommended for judged runs)")
    parser.add_argument("--expect-template-sha", help="Required chat-template SHA-256 (exact or rendered)")
    add_max_new_tokens_argument(parser)
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE)
    parser.add_argument("--seeds", default=",".join(map(str, fb.DEFAULT_SEEDS)),
                        help="Comma-separated generator seeds (default: %(default)s); v5 uses registered seeds only")
    parser.add_argument("--prompt-mode", choices=sorted(PROMPT_MODES), default="standard",
                        help="standard = zero-shot compiler prompt (default)")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--compare-base", type=Path, help="A Base run directory written by this script")
    parser.add_argument("--expect-suite-sha", help="Refuse to run unless the suite seal matches")
    parser.add_argument("--max-families", type=int, help="Smoke only: first N families; invalidates the endpoint")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8, help="Parallel C1 sandbox workers")
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        args.seed_list = [int(part) for part in args.seeds.split(",") if part.strip()]
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if not args.seed_list or len(set(args.seed_list)) != len(args.seed_list):
        parser.error("--seeds must list distinct integers")
    if args.fixture and (args.adapter or args.expect_template_sha):
        parser.error("--fixture takes no adapter or template SHA")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"--out {args.out} must be new or empty")
    return args


def _module(args):
    if args.suite == "fresh_blind_hard_v4":
        from policyforge.eval import fresh_blind_hard_v4
        return fresh_blind_hard_v4
    if args.suite == "fresh_blind_v5":
        from policyforge.eval import fresh_blind_v5
        return fresh_blind_v5
    return fb


def _suite(args) -> tuple[dict[int, list[dict]], dict]:
    module = _module(args)
    if args.suite == "fresh_blind_v5":
        if set(args.seed_list) - set(module.DEFAULT_SEEDS):
            raise SystemExit(f"{args.suite} requires registered seeds from {module.DEFAULT_SEEDS}")
        try:
            registered = module.load_sealed_suite()
        except (OSError, ValueError) as error:
            raise SystemExit(f"{args.suite}: {error}") from error
        suites = {seed: registered[seed] for seed in args.seed_list}
    else:
        suites = module.generate_fresh_blind_seeds(args.seed_list)
    if args.max_families:
        keep = {fam.key for fam in module.FAMILIES[:args.max_families]}
        suites = {seed: [item for item in items if item["family"] in keep] for seed, items in suites.items()}
    seal = module.seal_suite(suites)
    if args.expect_suite_sha and args.expect_suite_sha != seal["suite_sha256"]:
        raise SystemExit(f"suite seal mismatch: expected {args.expect_suite_sha}, got {seal['suite_sha256']}")
    return suites, seal


def _backend(args, suites):
    if args.fixture:
        family_index = {fam.key: index for index, fam in enumerate(_module(args).FAMILIES)}
        mode = PROMPT_MODES[args.prompt_mode]
        replies = {}
        for items in suites.values():
            for item in items:
                prompts = _module(args).prompt_texts(item, mode)
                for version, prompt in prompts.items():
                    replies[prompt] = _fixture_reply(args.fixture, item, version, family_index[item["family"]])
        return FixtureBackend(args.fixture, replies)
    from policyforge.eval.backends import load_local_backend

    kwargs = {"enable_prefix_caching": not args.no_prefix_caching} if args.engine == "vllm" else {}
    return load_local_backend(args.model, args.adapter, args.engine, expect_template_sha=args.expect_template_sha,
                              max_new_tokens=args.max_new_tokens, **kwargs)


def _generate(backend, prompts: list[str], batch_size: int, seed: int) -> list[str]:
    replies = []
    for start in range(0, len(prompts), batch_size):
        replies.extend(backend.generate(prompts[start:start + batch_size], temperature=0, seed=seed))
    return replies


def evaluate_seed(backend, items: list[dict], seed: int, args, predictions) -> list[dict]:
    """Prepare references in C1, compile both versions with the model, score B1; return per-amendment rows."""
    checked = _module(args).prepare_suite(items, args.workers)
    bad = [item["id"] for item, (ready, problems) in zip(items, checked, strict=True) if ready is None or problems]
    if bad:
        raise SystemExit(f"suite self-verification failed for {len(bad)} amendments, e.g. {bad[:3]}")
    if not args.max_families:
        baselines = _module(args)._score_baselines(items, [ready for ready, _ in checked])
        for bname, binfo in baselines.items():
            if bname == "gold":
                if binfo["b1"] != 1.0:
                    raise SystemExit(f"suite self-verification failed: gold baseline b1={binfo['b1']} != 1.0")
            elif binfo["b1"] >= 0.55 or binfo["macro_b1_by_stratum"] >= 0.55:
                raise SystemExit(
                    f"suite self-verification failed: shortcut baseline {bname!r} exceeded 0.55 "
                    f"(b1={binfo['b1']}, macro={binfo['macro_b1_by_stratum']})"
                )
        cb = _module(args)._counterbalance_report(items)
        if not cb["ok"]:
            raise SystemExit(f"suite self-verification failed: optional-field counterbalance broken ({cb})")
    mode = PROMPT_MODES[args.prompt_mode]
    prompts = [_module(args).prompt_texts(item, mode) for item in items]
    flat = [p[version] for p in prompts for version in ("old", "new")]
    replies = _generate(backend, flat, args.batch_size, seed)
    programs = [extract_program(reply) for reply in replies]

    def score(index):
        ready = checked[index][0]
        submissions = {"old": programs[2 * index], "new": programs[2 * index + 1]}
        return score_prepared(ready, None, seed, submissions=submissions)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score, range(len(items))))

    out = []
    for index, (item, row) in enumerate(zip(items, rows, strict=True)):
        executable = {}
        for offset, version in enumerate(("old", "new")):
            result = row["versions"][version]
            executable[version] = result["executable"] is True
            predictions.write(json.dumps({
                "seed": seed, "id": item["id"], "family": item["family"], "stratum": item["stratum"],
                "variant": item["variant"], "version": version,
                "prompt_sha256": _sha(flat[2 * index + offset]), "reply": replies[2 * index + offset],
                "program": programs[2 * index + offset], "executable": result["executable"],
                "error": result["error"], "decisions": result["decisions"], "truth": result["truth"],
                "matches": result["matches"],
            }, allow_nan=False) + "\n")
        out.append({"row": row, "id": item["id"], "seed": seed, "family": item["family"],
                    "stratum": item["stratum"], "executable_both": executable["old"] and executable["new"],
                    "executable": executable})
    return out


def _pairs(results: list[dict]) -> list[dict]:
    return [{"id": r["id"], "seed": r["seed"], "family": r["family"], "stratum": r["stratum"],
             "passed": pair["passed"]} for r in results for pair in r["row"]["pairs"]]


def _block(results: list[dict], draws: int) -> dict:
    """Metrics over a set of scored amendments (one seed or pooled)."""
    records = _pairs(results)
    summary = summarize([r["row"] for r in results])
    attempts = [flag for r in results for flag in r["executable"].values()]
    return {
        "amendments": len(results),
        "pairs": len(records),
        "macro_b1_by_stratum": fb.macro_b1_by_stratum(records),
        "macro_b1_by_family": fb.macro_b1_by_family(records),
        "by_stratum": fb.breakdown(records, "stratum"),
        "by_family": fb.breakdown(records, "family"),
        "stratum_bootstrap_ci95": fb.family_bootstrap_ci(records, fb.macro_b1_by_stratum, draws=draws),
        "family_bootstrap_ci95": fb.family_bootstrap_ci(records, fb.macro_b1_by_family, draws=draws),
        "reopening_recall": summary["reopening_recall"],
        "false_alert_rate": summary["false_alert_rate"],
        "missed_reopenings": summary["missed_reopenings"],
        "unnecessary_reopenings": summary["unnecessary_reopenings"],
        "invalid_program_rate": 1 - sum(attempts) / len(attempts) if attempts else None,
        "order_violations": summary["order_violations"],
        "changed_case_success": summary["changed_case_success"],
        "unconditional_agreement": summary["unconditional_agreement"],
        "conditional_b1_own_executable": fb.macro_b1_by_stratum(
            [record for record, r in _with_owner(results) if r["executable_both"]]),
    }


def _with_owner(results):
    for r in results:
        for pair in r["row"]["pairs"]:
            yield {"family": r["family"], "stratum": r["stratum"], "passed": pair["passed"]}, r


def _per_amendment(results: list[dict]) -> list[dict]:
    return [{"seed": r["seed"], "id": r["id"], "family": r["family"], "stratum": r["stratum"],
             "executable_both": r["executable_both"],
             "pairs": [bool(pair["passed"]) for pair in r["row"]["pairs"]]} for r in results]


def _template_sha(config: dict) -> str | None:
    fp = config.get("template_fingerprint")
    if isinstance(fp, dict):
        return fp.get("template_sha256")
    return None


def _rendered_sha(config: dict) -> str | None:
    fp = config.get("template_fingerprint")
    if isinstance(fp, dict):
        return fp.get("rendered_sha256")
    return None


def compare(
    tuned: list[dict],
    base: list[dict],
    seal: dict,
    base_metrics: dict,
    draws: int,
    *,
    tuned_config: dict | None = None,
) -> dict:
    if base_metrics["suite_seal"]["suite_sha256"] != seal["suite_sha256"]:
        raise SystemExit("--compare-base run used a different sealed suite")
    if tuned_config is not None:
        base_cfg = base_metrics.get("config") or {}
        for field in ("engine", "compiler_prompt_mode", "max_new_tokens", "batch_size", "enable_prefix_caching"):
            if tuned_config.get(field) != base_cfg.get(field):
                raise SystemExit(
                    f"--compare-base config mismatch on {field!r}: "
                    f"tuned={tuned_config.get(field)!r} vs base={base_cfg.get(field)!r}"
                )
        t_sha, b_sha = _template_sha(tuned_config), _template_sha(base_cfg)
        if t_sha != b_sha:
            raise SystemExit(
                f"--compare-base config mismatch on template_sha256: tuned={t_sha!r} vs base={b_sha!r}"
            )
        t_rsha, b_rsha = _rendered_sha(tuned_config), _rendered_sha(base_cfg)
        if t_rsha != b_rsha:
            raise SystemExit(
                f"--compare-base config mismatch on rendered_sha256: tuned={t_rsha!r} vs base={b_rsha!r}"
            )
        if base_cfg.get("adapter") is not None:
            raise SystemExit(
                f"--compare-base run must be a Base run without an adapter, got adapter={base_cfg.get('adapter')!r}"
            )
        is_fixture = bool(
            tuned_config.get("fixture")
            or base_cfg.get("fixture")
            or tuned_config.get("engine") == "fixture"
            or base_cfg.get("engine") == "fixture"
        )
        base_w = (
            base_cfg.get("base_weights_sha256")
            if "base_weights_sha256" in base_cfg
            else base_cfg.get("weights_sha256")
        )
        tuned_base_w = (
            tuned_config.get("base_weights_sha256")
            if "base_weights_sha256" in tuned_config
            else tuned_config.get("weights_sha256")
        )
        if not is_fixture:
            if not isinstance(base_w, str) or not base_w.strip():
                raise SystemExit("--compare-base missing base weights_sha256 in base run config")
            if not isinstance(tuned_base_w, str) or not tuned_base_w.strip():
                raise SystemExit("--compare-base missing base weights_sha256 in tuned run config")
        if base_w != tuned_base_w:
            raise SystemExit(
                f"--compare-base config mismatch on base weights_sha256: "
                f"tuned={tuned_base_w!r} vs base={base_w!r}"
            )
    base_by = {(row["seed"], row["id"]): row for row in base}
    tuned_by = {(row["seed"], row["id"]): row for row in tuned}
    if base_by.keys() != tuned_by.keys():
        raise SystemExit("--compare-base covers different amendments")

    def records(rows, keys):
        return [{"family": rows[key]["family"], "stratum": rows[key]["stratum"], "passed": passed}
                for key in keys for passed in rows[key]["pairs"]]

    keys = sorted(tuned_by)
    shared = [key for key in keys if tuned_by[key]["executable_both"] and base_by[key]["executable_both"]]
    tuned_family = fb.breakdown(records(tuned_by, keys), "family")
    base_family = fb.breakdown(records(base_by, keys), "family")
    deltas = {family: tuned_family[family]["b1"] - base_family[family]["b1"] for family in tuned_family}

    # Paired family-clustered bootstrap of the primary endpoint difference.
    families = sorted(deltas)
    suite_name = seal.get("manifest", seal).get("suite", seal["suite_sha256"])
    rng = random.Random(f"{suite_name}|paired-bootstrap")
    by_family = defaultdict(list)
    for key in keys:
        by_family[tuned_by[key]["family"]].append(key)
    diffs = []
    for _ in range(draws):
        sampled_t, sampled_b = [], []
        for position in range(len(families)):
            family = rng.choice(families)
            for record in records(tuned_by, by_family[family]):
                sampled_t.append({**record, "family": f"{family}#{position}"})
            for record in records(base_by, by_family[family]):
                sampled_b.append({**record, "family": f"{family}#{position}"})
        diffs.append(fb.macro_b1_by_stratum(sampled_t) - fb.macro_b1_by_stratum(sampled_b))
    diffs.sort()
    tuned_primary = fb.macro_b1_by_stratum(records(tuned_by, keys))
    base_primary = fb.macro_b1_by_stratum(records(base_by, keys))
    return {
        "base_run": str(base_metrics.get("out")),
        "primary_delta": tuned_primary - base_primary,
        "primary_delta_ci95": [diffs[math.floor(0.025 * (len(diffs) - 1))],
                               diffs[math.ceil(0.975 * (len(diffs) - 1))]] if diffs else None,
        "family_deltas": deltas,
        "sign_test": fb.exact_sign_test(deltas.values()),
        "conditional_b1_shared_executable": {
            "amendments": len(shared),
            "tuned": fb.macro_b1_by_stratum(records(tuned_by, shared)) if shared else None,
            "base": fb.macro_b1_by_stratum(records(base_by, shared)) if shared else None,
        },
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.time()
    suites, seal = _suite(args)
    backend = _backend(args, suites)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as predictions:
        for seed in args.seed_list:
            results.extend(evaluate_seed(backend, suites[seed], seed, args, predictions))

    per_seed = {str(seed): _block([r for r in results if r["seed"] == seed], args.bootstrap_draws)
                for seed in args.seed_list}
    pooled = _block(results, args.bootstrap_draws)
    seed_primary = [per_seed[str(seed)]["macro_b1_by_stratum"] for seed in args.seed_list]
    pooled["seed_mean_macro_b1_by_stratum"] = sum(seed_primary) / len(seed_primary)
    adapter_sha = None
    if args.adapter:
        adapter_weights = args.adapter / "adapter_model.safetensors"
        if adapter_weights.is_file():
            adapter_sha = _file_sha256(adapter_weights)
    model_ref = getattr(backend, "model_path", None)
    model_ref_str = model_ref if isinstance(model_ref, str) else None
    invalid_reasons = primary_endpoint_invalid_reasons(
        fixture=args.fixture,
        max_families=args.max_families,
        seed_list=args.seed_list,
        prompt_mode=args.prompt_mode,
        max_new_tokens=args.max_new_tokens,
        enable_prefix_caching=not args.no_prefix_caching,
    )
    metrics = {
        "suite": _module(args).SUITE, "generator_version": _module(args).GENERATOR_VERSION, "suite_seal": seal,
        "primary_endpoint": "pooled macro_b1_by_stratum over the listed seeds (equal stratum weights)",
        "primary_endpoint_valid": len(invalid_reasons) == 0,
        "primary_endpoint_invalid_reasons": invalid_reasons,
        "config": {
            "model": model_ref, "adapter": str(args.adapter) if args.adapter else None,
            "adapter_sha256": adapter_sha,
            "weights_sha256": _weights_sha256(model_ref_str),
            "base_weights_sha256": _base_weights_sha256(model_ref_str, adapter=args.adapter),
            "engine": getattr(backend, "engine", args.engine), "fixture": args.fixture,
            "enable_prefix_caching": not args.no_prefix_caching,
            "template_fingerprint": getattr(backend, "template_fingerprint", None),
            "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size, "seeds": args.seed_list,
            "prompt_mode": args.prompt_mode, "compiler_prompt_mode": PROMPT_MODES[args.prompt_mode],
            "max_families": args.max_families, "temperature": 0, "label": args.label,
            "commit": _commit(), "offline": True,
        },
        "out": str(args.out),
        "replies_at_token_limit": getattr(backend, "replies_at_token_limit", None),
        "per_seed": per_seed,
        "pooled": pooled,
        "per_amendment": _per_amendment(results),
        "wall_seconds": round(time.time() - started, 2),
    }
    if args.compare_base:
        base_metrics = json.loads((args.compare_base / "metrics.json").read_text())
        metrics["comparison"] = compare(metrics["per_amendment"], base_metrics["per_amendment"], seal,
                                        base_metrics, args.bootstrap_draws, tuned_config=metrics["config"])
    with (args.out / "metrics.json").open("x", encoding="utf-8") as output:
        output.write(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": str(args.out), "suite_sha256": seal["suite_sha256"],
                      "macro_b1_by_stratum": pooled["macro_b1_by_stratum"],
                      "macro_b1_by_family": pooled["macro_b1_by_family"],
                      "ci95": pooled["stratum_bootstrap_ci95"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
