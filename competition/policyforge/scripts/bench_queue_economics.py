#!/usr/bin/env python3
"""Pure-CPU Operational Review-Queue Economics & C1 Sandbox Benchmarker CLI.

Runs a real local C1 CPU sandbox timing pass (`N in (1, 10, 100, 1000)` by default)
and evaluates the same-stack operational queue economics model across realistic
decision-change base rates (`p_change in (0.01, 0.05, 0.10, 0.20)`), writing:
  - `<out>/queue_economics.json` (strict JSON with measured vs parametric tags)
  - `<out>/queue_economics.md`   (publication-ready Markdown tables)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval import queue_economics as qe  # noqa: E402


def _write_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for queue_economics.json and queue_economics.md",
    )
    parser.add_argument(
        "--queue-sizes",
        type=int,
        nargs="+",
        default=list(qe.DEFAULT_QUEUE_SIZES),
        help="Queue sizes N to benchmark and model (default: 1 10 100 1000)",
    )
    parser.add_argument(
        "--base-rates",
        type=float,
        nargs="+",
        default=list(qe.DEFAULT_CHANGE_BASE_RATES),
        help="Decision-change base rates p_change (default: 0.01 0.05 0.10 0.20)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of measured repeats per queue size in C1 CPU sandbox (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=101,
        help="Deterministic seed for benchmark case generation (default: 101)",
    )
    parser.add_argument(
        "--human-review-usd",
        type=float,
        default=10.0,
        help="Unit USD cost per human-reviewed case (default: 10.0)",
    )
    parser.add_argument(
        "--missed-reopening-usd",
        type=float,
        default=100.0,
        help="Unit USD liability C_FN per silent missed reopening (default: 100.0)",
    )
    args = parser.parse_args(argv)

    costs = qe.OperationalCostSpec(
        human_review_usd_per_case=args.human_review_usd,
        missed_reopening_usd=args.missed_reopening_usd,
    )
    report = qe.build_full_queue_economics_report(
        queue_sizes=args.queue_sizes,
        base_rates=args.base_rates,
        repeats=args.repeats,
        seed=args.seed,
        costs=costs,
    )

    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = qe.render_markdown_report(report)

    out_dir: Path = args.out
    json_path = _write_atomic(out_dir / "queue_economics.json", json_text)
    md_path = _write_atomic(out_dir / "queue_economics.md", md_text)

    primary = report["same_stack_model"]["compute_comparisons"][0]
    c1 = report["measured_cpu_sandbox"]
    print(
        json.dumps(
            {
                "json_path": str(json_path),
                "md_path": str(md_path),
                "platform": c1["platform"],
                "c1_validation_p50_ms": c1["validation_p50_ms"],
                "c1_spawn_pair_ms": c1["spawn_pair_ms"],
                "c1_marginal_us_per_case": c1["marginal_us_per_case"],
                "primary_stack_id": primary["stack_id"],
                "primary_compute_break_even_usd_n": primary["break_even_compute"]["usd"]["min_cases_to_break_even"],
                "primary_compute_break_even_latency_n": primary["break_even_compute"]["latency"]["min_cases_to_break_even"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
