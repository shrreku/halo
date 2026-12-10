"""Do two reward arms give different offline-GRPO updates on the same groups?

Per arm: executable rate, non-tied groups, mean reward and search cost. Per arm pair: Kendall tau-b, candidate pairs
whose order changes (including broken and created ties) and how often Halo's rank-based advantage differs.

`halo_advantages` mirrors halo/trainers/grpo/objective/advantages.py (`compute_group_advantages`) for the
`quantile_norm` default, `z_norm` and `minmax`, with best-completion emphasis off and the [-10, 10] clip. Halo uses
scipy's average-rank `rankdata` and `norm.ppf`; this uses the same average ranks and `statistics.NormalDist`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from statistics import NormalDist, fmean

from .rewards import ARMS, GroupRewards

ADVANTAGE_TOLERANCE = 1e-9


def average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def halo_advantages(rewards: Sequence[float], method: str = "quantile_norm") -> list[float]:
    values = [float(r) for r in rewards]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("non-finite reward")
    n = len(values)
    if method == "quantile_norm":
        normal = NormalDist()
        advantages = [normal.inv_cdf((rank - 0.5) / n) for rank in average_ranks(values)]
    elif method == "z_norm":
        mean = fmean(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 1.0
        advantages = [(v - mean) / (std + 1e-4) for v in values]
    elif method == "minmax":
        low, high = min(values), max(values)
        advantages = [0.0] * n if high == low else [2 * (v - low) / (high - low) - 1 for v in values]
    else:
        raise ValueError(f"unsupported advantage method {method!r}")
    return [min(10.0, max(-10.0, a)) for a in advantages]


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def kendall_tau_b(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Tau-b with ties; None when either side is constant."""
    concordant = discordant = ties_a = ties_b = 0
    for i, j in combinations(range(len(a)), 2):
        sa, sb = _sign(a[i] - a[j]), _sign(b[i] - b[j])
        if sa == 0 and sb == 0:
            continue
        if sa == 0:
            ties_a += 1
        elif sb == 0:
            ties_b += 1
        elif sa == sb:
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    return None if denominator == 0 else (concordant - discordant) / denominator


def ranking_changes(a: Sequence[float], b: Sequence[float]) -> dict:
    """Count candidate pairs whose order relation (<, =, >) differs between arms."""
    out = {"pairs": 0, "changed": 0, "flipped": 0, "ties_broken": 0, "ties_created": 0}
    for i, j in combinations(range(len(a)), 2):
        sa, sb = _sign(a[i] - a[j]), _sign(b[i] - b[j])
        out["pairs"] += 1
        if sa != sb:
            out["changed"] += 1
            if sa == 0:
                out["ties_broken"] += 1
            elif sb == 0:
                out["ties_created"] += 1
            else:
                out["flipped"] += 1
    return out


def _tied(rewards: Sequence[float]) -> bool:
    return len(set(rewards)) <= 1


def analyse(results: Sequence[GroupRewards], arms: Sequence[str] | None = None,
            method: str = "quantile_norm") -> dict:
    arms = list(arms or [a for a in ARMS if all(a in r.arms for r in results)])
    per_arm = {}
    for arm in arms:
        rows = [r.arms[arm] for r in results]
        executable = [e for row in rows for e in row.executable]
        per_arm[arm] = {
            "groups": len(rows),
            "executable_rate": fmean(executable) if executable else None,
            "non_tied_groups": sum(not _tied(row.rewards) for row in rows),
            "mean_reward": fmean(r for row in rows for r in row.rewards) if rows else None,
            "candidate_executions": sum(row.candidate_executions for row in rows),
            "sandbox_calls": sum(row.sandbox_calls for row in rows),
            "draws": sum(row.cost.draws for row in rows),
            "oracle_evals": sum(row.cost.oracle_evals for row in rows),
            "search_cpu_seconds": sum(row.cost.cpu_seconds for row in rows),
        }
    comparisons = {}
    for a, b in combinations(arms, 2):
        totals = {"pairs": 0, "changed": 0, "flipped": 0, "ties_broken": 0, "ties_created": 0}
        taus, groups_changed, groups_adv_differ, adv_l1 = [], 0, 0, []
        for r in results:
            ra, rb = r.arms[a].rewards, r.arms[b].rewards
            counts = ranking_changes(ra, rb)
            for key in totals:
                totals[key] += counts[key]
            groups_changed += counts["changed"] > 0
            tau = kendall_tau_b(ra, rb)
            if tau is not None:
                taus.append(tau)
            va, vb = halo_advantages(ra, method), halo_advantages(rb, method)
            diff = sum(abs(x - y) for x, y in zip(va, vb)) / len(va)
            adv_l1.append(diff)
            groups_adv_differ += diff > ADVANTAGE_TOLERANCE
        comparisons[f"{a} vs {b}"] = {
            **totals,
            "groups_with_ranking_change": groups_changed,
            "mean_kendall_tau_b": fmean(taus) if taus else None,
            "tau_defined_groups": len(taus),
            "groups_with_different_advantages": groups_adv_differ,
            "mean_abs_advantage_diff": fmean(adv_l1) if adv_l1 else None,
        }
    return {"groups": len(results), "advantage_method": method, "arms": per_arm, "comparisons": comparisons}


def format_table(report: dict) -> str:
    def fmt(value) -> str:
        if value is None:
            return "–"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    arm_cols = ["executable_rate", "non_tied_groups", "mean_reward", "candidate_executions", "sandbox_calls",
                "draws", "oracle_evals", "search_cpu_seconds"]
    lines = ["| arm | " + " | ".join(arm_cols) + " |", "|---" * (len(arm_cols) + 1) + "|"]
    for arm, row in report["arms"].items():
        lines.append(f"| {arm} | " + " | ".join(fmt(row[c]) for c in arm_cols) + " |")
    cmp_cols = ["groups_with_ranking_change", "changed", "flipped", "ties_broken", "ties_created",
                "mean_kendall_tau_b", "groups_with_different_advantages", "mean_abs_advantage_diff"]
    lines += ["", "| comparison | " + " | ".join(cmp_cols) + " |", "|---" * (len(cmp_cols) + 1) + "|"]
    for name, row in report["comparisons"].items():
        lines.append(f"| {name} | " + " | ".join(fmt(row[c]) for c in cmp_cols) + " |")
    return "\n".join(lines)
