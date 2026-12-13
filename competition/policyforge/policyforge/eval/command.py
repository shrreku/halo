"""Score staged base or tuned checkpoints on one seed of B1 and fixed B6 slices.

Stage B6 with scripts/stage_eval_assets.py and place the model in a local
directory or the HF cache. For base, omit --adapter. For a tuned checkpoint,
use its full model directory or pass the staged LoRA directory with --adapter.
Use the same three distinct seeds, split, engine and assets for both
candidates, each with its own --out. A seed changes the C2 sample only. For a tuned checkpoint, pass the base
run's template_sha256 to --expect-template-sha. Compare saved outputs with
policyforge.eval.comparison.

Development and dev-hard use data/dev/b6. Final uses data/heldout/b6 and requires
--split final --allow-heldout, which enables C2's heldout generator. Keep
final predictions with the heldout material. Predictions include raw replies
and B1 case results. A run is complete when metrics.json has been written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from random import Random

from policyforge.world.generator import VERSION, generate_scenarios
from policyforge.world.hard import VERSION as HARD_VERSION
from policyforge.world.types import Amendment

from .b1 import prepare_amendment, score_prepared, summarize
from .b6 import DEFAULT_COUNTS, assess_reply, asset_dir, load_slices
from .backends import (
    LOCAL_BATCH_SIZE, _offline_environment, add_max_new_tokens_argument, load_local_backend,
)
from .comparison import wilson_ci
from .compile import PROMPT_MODES, compiler_prompt, extract_program
from .screen_v2 import SCREEN_V2_ROOT, load_screen_v2

AMENDMENTS_PER_SEED = 120
AMENDMENT_BLOCK_SIZE = 24
STABILITY_CASES = 17
VERSIONS = ("old", "new")


def _fresh_items(split: str, seed: int, allow_heldout: bool, count: int):
    world_split = "heldout" if split == "final" else split
    for scenario in generate_scenarios(world_split, count, seed,
                                       allow_heldout=allow_heldout):
        stability_cases = []
        if scenario.edit_kind == "rewrite":
            cases = list(scenario.family.cases())
            stability_cases = Random(scenario.id).sample(cases, min(len(cases), STABILITY_CASES))
        yield prepare_amendment(scenario.amendment(), stability_cases)


def _replies(backend, prompts: list[str], batch_size: int = LOCAL_BATCH_SIZE):
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        generated = backend.generate(batch)
        if len(generated) != len(batch) or any(not isinstance(reply, str) for reply in generated):
            raise ValueError("local backend returned an invalid batch")
        yield from generated


def _adjudicated_items(path: Path, *, allow_heldout: bool = False):
    allowed_splits = (
        ("dev", "screen", "train_dev_probe", "heldout")
        if allow_heldout
        else ("dev", "screen", "train_dev_probe")
    )
    seen = set()
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                amendment = Amendment.from_dict(raw)
                if amendment.split not in allowed_splits or amendment.id in seen:
                    raise ValueError(f"expected a unique {' or '.join(allowed_splits)} amendment")
                item = prepare_amendment(amendment, raw.get("stability_cases", []))
                if not item.cases:
                    raise ValueError("adjudicated rewrites require stability_cases")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{index}: {error}") from error
            seen.add(amendment.id)
            yield item
    if not seen:
        raise ValueError(f"{path}: no adjudicated amendments")


def _score_amendments(backend, prepared: list, seed: int, benchmark: str, output, prompt_mode: str,
                      batch_size: int = LOCAL_BATCH_SIZE) -> dict:
    rows = []
    amendments_per_batch = batch_size // len(VERSIONS)
    for start in range(0, len(prepared), amendments_per_batch):
        batch = prepared[start:start + amendments_per_batch]
        prompts = [compiler_prompt(getattr(item.amendment, version).compiler_view(), prompt_mode)
                   for item in batch for version in VERSIONS]
        replies = iter(_replies(backend, prompts, batch_size))
        for item in batch:
            versions = {version: next(replies) for version in VERSIONS}
            programs = {version: extract_program(reply) for version, reply in versions.items()}
            row = score_prepared(item, None, seed, submissions=programs)
            for version, reply in versions.items():
                row["versions"][version]["reply"] = reply
            row.update(benchmark=benchmark, cases=item.cases)
            rows.append(row)
            output.write(json.dumps(row, allow_nan=False) + "\n")

    inputs = [{"amendment": item.amendment.to_dict(), "cases": item.cases} for item in prepared]
    encoded = json.dumps(inputs, sort_keys=True, allow_nan=False).encode()
    return {**summarize(rows), "amendment_count": len(prepared),
            "input_sha256": hashlib.sha256(encoded).hexdigest()}


def _commit() -> str | None:
    if commit := os.environ.get("POLICYFORGE_EVAL_COMMIT"):
        return commit
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return revision.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="staged checkpoint directory or cached HF model ID")
    parser.add_argument("--adapter", type=Path, help="staged LoRA directory")
    parser.add_argument("--seed", type=int, required=True, help="fresh C2 item seed")
    parser.add_argument("--out", type=Path, required=True, help="directory for evaluation artifacts")
    parser.add_argument("--split", choices=("dev", "dev-hard", "final"), default="dev")
    parser.add_argument("--allow-heldout", action="store_true", help="explicitly enable final-split generation")
    parser.add_argument("--assets", type=Path, help="staged B6 directory for this split")
    parser.add_argument("--engine", choices=("transformers", "vllm"), default="transformers")
    parser.add_argument("--no-prefix-caching", action="store_true", help="disable prefix caching in vLLM")
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE, help="local prompts per batch")
    add_max_new_tokens_argument(parser)
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="zero_shot",
                        help="B1 compiler prompt with or without a synthetic worked example")
    parser.add_argument("--amendments", type=int, default=AMENDMENTS_PER_SEED,
                        help="fresh amendments per seed (default: %(default)s, a multiple of 24)")
    parser.add_argument("--adjudicated", type=Path, help="optional dev-only JSONL of adjudicated amendments")
    parser.add_argument("--rewritten-dev", type=Path,
                        help="optional frozen rewritten-dev slice (adjudicated format), scored as b1_rewritten_dev")
    parser.add_argument("--rewritten-dev-only", action="store_true",
                        help="score only the frozen rewritten-dev slice")
    parser.add_argument("--screen-only", action="store_true",
                        help="score only --adjudicated (no fresh dev items, no B6); for early-stop gates")
    screen_flags = parser.add_mutually_exclusive_group()
    screen_flags.add_argument("--screen-v2", action="store_true", help="also score the sealed dev-only b1_screen_v2 slice")
    screen_flags.add_argument("--screen-v2-only", action="store_true", help="score only the sealed b1_screen_v2 slice")
    parser.add_argument("--expect-template-sha", help="template_sha256 from the base metrics.json")
    parser.add_argument("--skip-b6", action="store_true",
                        help="score B1 only; load a B6 manifest only when --assets is supplied")
    parser.add_argument("--b6-only", action="store_true", help="score only the frozen B6 slices")
    parser.add_argument("--b6-slice", choices=DEFAULT_COUNTS, help="score only this slice in B6-only mode")
    parser.add_argument("--b6-offset", type=int, default=0, help="resume the selected B6 slice at a complete batch")
    args = parser.parse_args(argv)
    if args.amendments <= 0 or args.amendments % AMENDMENT_BLOCK_SIZE:
        parser.error("--amendments must be a positive multiple of 24")
    if not len(VERSIONS) <= args.batch_size <= 64 or args.batch_size % len(VERSIONS):
        parser.error("--batch-size must be an even number from 2 to 64")
    if args.adjudicated and args.split != "dev":
        parser.error("--adjudicated is dev only")
    if args.rewritten_dev and args.split != "dev":
        parser.error("--rewritten-dev is dev only")
    if args.rewritten_dev_only and (not args.rewritten_dev or args.adjudicated):
        parser.error("--rewritten-dev-only requires --rewritten-dev and excludes --adjudicated")
    if args.screen_only and (not args.adjudicated or args.rewritten_dev or args.split != "dev"):
        parser.error("--screen-only requires dev --adjudicated and excludes --rewritten-dev")
    if args.no_prefix_caching and args.engine != "vllm":
        parser.error("--no-prefix-caching requires vLLM")
    if (args.screen_v2 and args.split == "final") or (args.screen_v2_only and args.split != "dev"):
        parser.error("--screen-v2 is dev only")
    if args.screen_v2_only and (args.adjudicated or args.rewritten_dev):
        parser.error("--screen-v2-only excludes --adjudicated and --rewritten-dev")
    if args.screen_v2 and args.rewritten_dev_only:
        parser.error("--screen-v2 excludes --rewritten-dev-only")
    if args.b6_only and (args.skip_b6 or args.adjudicated or args.rewritten_dev or args.screen_v2 or args.screen_v2_only):
        parser.error("--b6-only excludes B1 slice flags and --skip-b6")
    if args.b6_slice and not args.b6_only:
        parser.error("--b6-slice requires --b6-only")
    if args.b6_offset and (not args.b6_slice or args.b6_offset < 0 or args.b6_offset % args.batch_size):
        parser.error("--b6-offset requires a complete batch in the selected slice")
    if args.expect_template_sha and not re.fullmatch(r"[0-9a-fA-F]{64}", args.expect_template_sha):
        parser.error("--expect-template-sha must be a SHA-256 hex digest")
    if args.split == "final" and not args.allow_heldout:
        parser.error("--split final requires --allow-heldout")
    if any((args.out / name).exists() for name in ("predictions.jsonl", "metrics.json")):
        parser.error("--out already contains evaluation artifacts")

    only_slice = args.rewritten_dev_only or args.screen_v2_only or args.screen_only
    started = time.monotonic()
    _offline_environment()
    try:
        slices, manifest, prepared = {}, None, []
        if not only_slice:
            b6_split = "dev" if args.split == "dev-hard" else args.split
            if args.assets or not args.skip_b6:
                slices, manifest = load_slices(args.assets or asset_dir(Path("data"), b6_split), b6_split)
            if args.b6_slice:
                items = slices[args.b6_slice]
                if args.b6_offset >= len(items):
                    parser.error("--b6-offset is past the end of the selected slice")
                slices = {args.b6_slice: items[args.b6_offset:]}
            if not args.b6_only:
                prepared = list(_fresh_items(args.split, args.seed, args.allow_heldout, args.amendments))
        adjudicated = (list(_adjudicated_items(args.adjudicated, allow_heldout=args.allow_heldout))
                       if args.adjudicated else [])
        rewritten_dev = list(_adjudicated_items(args.rewritten_dev)) if args.rewritten_dev else []
        screen_v2, screen_sha = (load_screen_v2(SCREEN_V2_ROOT)
                                 if args.screen_v2 or args.screen_v2_only else ([], None))
        backend_options = {"enable_prefix_caching": False} if args.no_prefix_caching else {}
        backend = load_local_backend(args.model, args.adapter, args.engine, **backend_options,
                                     max_new_tokens=args.max_new_tokens,
                                     expect_template_sha=args.expect_template_sha and args.expect_template_sha.lower())
        adapter = args.adapter.resolve() if args.adapter else None
        adapter_sha = None
        if adapter is not None:
            with (adapter / "adapter_model.safetensors").open("rb") as weights:
                adapter_sha = hashlib.file_digest(weights, "sha256").hexdigest()
            print(f"loaded adapter {adapter} sha256={adapter_sha}", flush=True)
    except (OSError, ValueError, ImportError, KeyError) as error:
        parser.error(str(error))

    thinking_enabled = bool(getattr(backend, "nemotron_thinking_enabled", False))
    if thinking_enabled and hasattr(backend, "reset_thinking_telemetry"):
        backend.reset_thinking_telemetry()
    args.out.mkdir(parents=True, exist_ok=True)
    b1, b6, capped = {}, {}, {}
    policy_slices = {"b1": prepared, "b1_adjudicated": adjudicated, "b1_rewritten_dev": rewritten_dev,
                     "b1_screen_v2": screen_v2}
    with (args.out / "predictions.jsonl").open("x", encoding="utf-8", buffering=1) as output:
        for name, items in policy_slices.items():
            if items:
                before = backend.replies_at_token_limit
                b1[name] = _score_amendments(backend, items, args.seed, name, output, args.prompt_mode, args.batch_size)
                capped[name] = backend.replies_at_token_limit - before
                print(f"{name}: {len(items)} amendments, {capped[name]} capped replies", flush=True)
        for name, items in ({} if args.skip_b6 else slices).items():
            before = backend.replies_at_token_limit
            replies = _replies(backend, [item["prompt"] for item in items], args.batch_size)
            correct = parse_failures = 0
            for item, reply in zip(items, replies, strict=True):
                passed, parsed = assess_reply(name, item, reply)
                correct += passed
                parse_failures += not parsed
                output.write(json.dumps({"benchmark": "b6", "slice": name, "id": item["id"],
                                         "seed": args.seed, "reply": reply, "correct": passed,
                                         "parsed": parsed}) + "\n")
            count = len(items)
            b6[name] = {"count": count, "correct": correct, "accuracy": correct / count,
                        "parse_failures": parse_failures, "wilson_ci95": wilson_ci(correct, count)}
            capped[name] = backend.replies_at_token_limit - before
            print(f"{name}: {count} items, {capped[name]} capped replies", flush=True)

    if screen_v2:
        b1["b1_screen_v2"]["fixture_sha256"] = screen_sha
    metrics = {
        "status": "complete",
        "seed": args.seed,
        "seed_use": "C2 fresh-item sampling only; greedy decoding and frozen B6 slices do not use the seed",
        "split": args.split,
        "model": args.model,
        "resolved_model_path": getattr(backend, "model_path", None),
        "adapter": str(adapter) if adapter else None,
        "adapter_sha256": adapter_sha,
        **backend.template_fingerprint,
        "generation": {"engine": backend.engine, "do_sample": False, "max_new_tokens": args.max_new_tokens,
                       "batch_size": args.batch_size, "enable_thinking": thinking_enabled, "prompt_mode": args.prompt_mode,
                       "replies_at_token_limit": backend.replies_at_token_limit},
        "replies_at_token_limit_by_slice": capped,
        "commit": _commit(),
        "generator_version": HARD_VERSION if args.split == "dev-hard" else VERSION,
        "b6_manifest": manifest,
        **b1.pop("b1", {}),
        **b1,
        "b6": None if args.skip_b6 or only_slice else b6,
        "wall_seconds": time.monotonic() - started,
    }
    if args.b6_slice:
        metrics.update(b6_slice=args.b6_slice, b6_offset=args.b6_offset)
    if args.no_prefix_caching:
        metrics["generation"]["enable_prefix_caching"] = False
    if thinking_enabled and hasattr(backend, "thinking_telemetry"):
        metrics["thinking_telemetry"] = backend.thinking_telemetry()
    with (args.out / "metrics.json").open("x", encoding="utf-8") as output:
        json.dump(metrics, output, indent=2, allow_nan=False)
        output.write("\n")
    regression = " ".join(f"{name}={result['correct']}/{result['count']}" for name, result in b6.items()) or "b6=skipped"
    metric = "b1"
    if only_slice:
        metric = ("b1_screen_v2" if args.screen_v2_only else
                  "b1_adjudicated" if args.screen_only else "b1_rewritten_dev")
    if args.b6_only:
        print(f"seed={args.seed} split={args.split} {regression}")
    else:
        score = metrics[metric]["b1"] if only_slice else metrics["b1"]
        print(f"seed={args.seed} split={args.split} {metric}={score} {regression}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
