"""Measure reward-worker throughput on fake candidate groups (no model, no GPU).

    python -m policyforge.rl.bench --groups 24 --k 8 --n-cases 16 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import time

from policyforge.world.generator import generate_scenarios

from .analysis import analyse, format_table
from .fakes import THRESHOLD_EDITS, fake_group
from .rewards import ARMS, compute_rewards


def fake_groups(count: int, k: int, seed: int = 0):
    groups, scenarios, index = [], {}, 0
    for scenario in generate_scenarios("train", 10 * count + 50, seed):
        if scenario.edit_kind not in THRESHOLD_EDITS:
            continue
        kinds = ["correct", "overgeneraliser", "wrong_threshold", "invalid_import", "no_code"]
        kinds = (kinds * k)[:k]
        groups.append(fake_group(scenario, "new", kinds))
        scenarios[scenario.id] = scenario
        index += 1
        if index == count:
            break
    return groups, scenarios


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=24)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--n-cases", type=int, default=16)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    groups, scenarios = fake_groups(args.groups, args.k, args.seed)
    start = time.perf_counter()
    results = compute_rewards(groups, args.n_cases, args.seed, workers=args.workers, scenarios=scenarios)
    elapsed = time.perf_counter() - start
    report = analyse(results)
    calls = sum(row["sandbox_calls"] for row in report["arms"].values())
    executions = sum(row["candidate_executions"] for row in report["arms"].values())
    print(json.dumps({"groups": len(groups), "k": args.k, "arms": len(ARMS), "workers": args.workers,
                      "seconds": round(elapsed, 2), "sandbox_calls": calls,
                      "sandbox_calls_per_s": round(calls / elapsed, 1),
                      "candidate_executions_per_s": round(executions / elapsed, 1)}))
    print(format_table(report))


if __name__ == "__main__":
    main()
