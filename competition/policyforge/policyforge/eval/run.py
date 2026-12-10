"""Run B1 from amendment JSONL or a JSON array.

Rewrite rows can include a top-level stability_cases list alongside the shared
Amendment fields. Predictions are at amendment/seed granularity, with case
outputs aligned to the input pairs (changed, unchanged) or stability_cases.

Run one evaluation at a time per cache directory. A reservation without a
published reply fails closed, including when the wall-clock limit interrupts
a cache write. If the atomic publish finished, the completed reply is reusable.
Backend failures produce degraded metrics and exit 1. Wall-clock expiry takes
precedence and exits 124.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from policyforge.world.types import Amendment

from ._deadline import deadline
from .b1 import prepare_amendment, score_prepared, summarize
from .backends import OllamaBackend, OpenAICompatibleBackend
from .compile import CompileMethod
from .direct import DirectMethod
from .parser_baseline import parser_method


class WallClockExceeded(Exception):
    pass


def _positive_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive duration in seconds")
    return seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amendments", type=Path, required=True)
    parser.add_argument("--method", choices=("compile", "direct", "direct-reasoning", "parser", "gold"), required=True)
    parser.add_argument("--backend", choices=("ollama", "openai-compatible"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("runs/.eval-cache"))
    parser.add_argument("--call-timeout", type=_positive_seconds, default=120)
    parser.add_argument("--wall-clock-seconds", type=_positive_seconds, default=7200)
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="generation limit per call (Ollama num_predict counts thinking tokens)")
    parser.add_argument("--context-tokens", type=int, help="override the Ollama context window")
    parser.add_argument("--think", choices=("true", "false", "low", "medium", "high"),
                        help="Ollama think switch; omitted leaves the model default and the request unchanged")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")

    method = None
    model = None
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if args.context_tokens is not None and (
        args.backend != "ollama" or args.method not in {"compile", "direct", "direct-reasoning"}
        or args.context_tokens <= 0
    ):
        parser.error("--context-tokens requires a positive Ollama context size")
    think = {"true": True, "false": False}.get(args.think, args.think)
    if args.method in {"compile", "direct", "direct-reasoning"}:
        if args.backend == "openai-compatible":
            if not args.model:
                parser.error("--model is required for the OpenAI-compatible backend")
            if think is not None:
                parser.error("--think applies to the Ollama backend only")
            backend = OpenAICompatibleBackend(args.cache, args.model, args.call_timeout)
            backend.max_tokens = args.max_tokens
        else:
            backend = OllamaBackend(args.cache, args.model or "qwen3:4b-instruct", args.call_timeout,
                                    think=think, max_tokens=args.max_tokens, context_tokens=args.context_tokens)
        model = backend.model
        method = (CompileMethod(backend) if args.method == "compile"
                  else DirectMethod(backend, reasoning=args.method == "direct-reasoning"))
    elif args.method == "parser":
        method = parser_method

    predictions_path = args.out / "predictions.jsonl"
    metrics_path = args.out / "metrics.json"
    if predictions_path.exists() or metrics_path.exists():
        parser.error("--out already contains evaluation artifacts")

    rows_by_seed = {seed: [] for seed in args.seeds}
    started = time.monotonic()
    status = "complete"
    digest = None
    count = None
    commit = None
    prepared = []
    try:
        with deadline(args.wall_clock_seconds, WallClockExceeded()):
            raw = args.amendments.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            source = raw.decode("utf-8").strip()
            records = json.loads(source) if source.startswith("[") else [
                json.loads(line) for line in source.splitlines() if line.strip()
            ]
            amendments = [(Amendment.from_dict(record), record.get("stability_cases", []))
                          for record in records]
            if not amendments:
                raise ValueError("amendments file is empty")
            ids = [amendment.id for amendment, _ in amendments]
            if len(ids) != len(set(ids)):
                raise ValueError("amendment IDs must be unique")
            prepared = [prepare_amendment(amendment, stability_cases)
                        for amendment, stability_cases in amendments]
            count = len(prepared)
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                capture_output=True, text=True, timeout=5, check=False,
            )
            commit = revision.stdout.strip() or None
    except WallClockExceeded:
        status = "timed_out"

    args.out.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("x") as predictions:
        if status == "complete":
            remaining = args.wall_clock_seconds - (time.monotonic() - started)
            try:
                if remaining <= 0:
                    raise WallClockExceeded()
                with deadline(remaining, WallClockExceeded()):
                    for seed, rows in rows_by_seed.items():
                        for amendment in prepared:
                            rows.append(score_prepared(amendment, method, seed))
            except WallClockExceeded:
                status = "timed_out"
        for rows in rows_by_seed.values():
            for row in rows:
                predictions.write(json.dumps(row, allow_nan=False) + "\n")

    aggregate = summarize([row for rows in rows_by_seed.values() for row in rows])
    if status == "complete" and aggregate["backend_errors"]:
        status = "degraded"
    metrics = {
        **aggregate,
        "per_seed": {seed: {"amendments_scored": len(rows), **summarize(rows)}
                     for seed, rows in rows_by_seed.items()},
        "status": status,
        "method": args.method,
        "backend": args.backend if model else None,
        "model": model,
        "seeds": args.seeds,
        "amendments_per_seed": count,
        "input_sha256": digest,
        "commit": commit,
        "call_timeout_seconds": args.call_timeout,
        "max_tokens": args.max_tokens,
        "think": think,
        "context_tokens": args.context_tokens,
        "wall_clock_cap_seconds": args.wall_clock_seconds,
        "wall_seconds": time.monotonic() - started,
    }
    with metrics_path.open("x") as output:
        json.dump(metrics, output, indent=2, allow_nan=False)
        output.write("\n")
    return {"complete": 0, "degraded": 1, "timed_out": 124}[status]


if __name__ == "__main__":
    raise SystemExit(main())
