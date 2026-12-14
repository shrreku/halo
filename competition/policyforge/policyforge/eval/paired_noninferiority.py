"""Exact paired Bernoulli non-inferiority & superiority statistics (Tango, Newcombe, McNemar, bootstrap).

Standalone module (intentionally separate from sealed `wave1_common.py`, `native_retention.py`,
and `transfer_battery.py` so committed `fixtures/wave1-eval-seals.json` hashes stay frozen).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist

BOOTSTRAP_SEED = 20261213
BOOTSTRAP_SAMPLES = 10_000
ACCURACY_MARGIN = -0.02
EXCESS_ACTION_MARGIN = 0.01

_STD_NORMAL = NormalDist(0.0, 1.0)
_SWITCH_MODES = ("ordinary_fresh", "ordinary_after_policy", "compiler_fresh", "compiler_after_ordinary")
_NON_ACTION_SKILLS = ("abstain", "clarify", "tool_non_action")


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError("alpha must be a finite float in (0, 1)")
    val = float(alpha)
    if not (0.0 < val < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    return val


def _paired_counts(tuned: Sequence[bool], base: Sequence[bool]) -> tuple[int, int, int, int, list[int]]:
    n = len(tuned)
    if n == 0 or n != len(base):
        raise ValueError("paired scores must be nonempty and cover the same items")
    a = b = c = d = 0
    diffs: list[int] = []
    for t_raw, b_raw in zip(tuned, base, strict=True):
        t = bool(t_raw)
        bs = bool(b_raw)
        if t and bs:
            a += 1
            diffs.append(0)
        elif t and not bs:
            b += 1
            diffs.append(1)
        elif not t and bs:
            c += 1
            diffs.append(-1)
        else:
            d += 1
            diffs.append(0)
    return a, b, c, d, diffs


def exact_mcnemar_p(gains: int, losses: int) -> float:
    """Exact two-sided McNemar binomial p-value on discordant paired counts."""
    if isinstance(gains, bool) or isinstance(losses, bool) or not isinstance(gains, int) or not isinstance(losses, int):
        raise ValueError("gains and losses must be nonnegative integers")
    if gains < 0 or losses < 0:
        raise ValueError("gains and losses must be nonnegative integers")
    k = gains + losses
    if k == 0:
        return 1.0
    m = min(gains, losses)
    if k <= 1020:
        tail = sum(math.comb(k, i) for i in range(m + 1)) / (1 << k)
    else:
        log_2k = k * math.log(2.0)
        log_fact_k = math.lgamma(k + 1)
        tail = math.fsum(
            math.exp(log_fact_k - math.lgamma(i + 1) - math.lgamma(k - i + 1) - log_2k)
            for i in range(m + 1)
        )
    return min(1.0, 2.0 * tail)


def _tango_score_z(n: int, gains: int, losses: int, delta0: float) -> float:
    """Tango (1998) asymptotic score Z statistic for H0: p_tuned - p_base = delta0."""
    delta_hat = (gains - losses) / n
    if delta0 <= -1.0:
        return 0.0 if delta_hat <= -1.0 else math.inf
    if delta0 >= 1.0:
        return 0.0 if delta_hat >= 1.0 else -math.inf
    # Constrained MLE q_hat = P(tuned=0, base=1) solves:
    #   2*n*q^2 - [(b + c) + (b - c - 2*n)*delta0]*q - c*delta0*(1 - delta0) = 0
    quad_a = 2.0 * n
    quad_b = -((gains + losses) + (gains - losses - 2 * n) * delta0)
    quad_c = -losses * delta0 * (1.0 - delta0)
    disc = max(0.0, quad_b * quad_b - 4.0 * quad_a * quad_c)
    q_hat = (-quad_b + math.sqrt(disc)) / (2.0 * quad_a)
    var_p = max(0.0, 2.0 * q_hat + delta0 - delta0 * delta0)
    num = (gains - losses) - n * delta0
    if var_p <= 1e-15:
        if abs(num) <= 1e-15:
            return 0.0
        return math.inf if num > 0 else -math.inf
    return num / math.sqrt(n * var_p)


def _tango_bound(n: int, gains: int, losses: int, target_z: float) -> float:
    """Monotone bisection root of _tango_score_z(delta0) == target_z on (-1, 1)."""
    lo, hi = -1.0 + 1e-12, 1.0 - 1e-12
    if _tango_score_z(n, gains, losses, lo) <= target_z:
        return -1.0
    if _tango_score_z(n, gains, losses, hi) >= target_z:
        return 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _tango_score_z(n, gains, losses, mid) > target_z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _wilson_ci(events: int, n: int, z: float) -> tuple[float, float]:
    z2 = z * z
    denom = 2.0 * (n + z2)
    center = 2.0 * events + z2
    half = z * math.sqrt(max(0.0, z2 + 4.0 * events * (1.0 - events / n)))
    return max(0.0, (center - half) / denom), min(1.0, (center + half) / denom)


def _paired_bootstrap_ci(
    diffs: Sequence[int | float],
    *,
    alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        raise ValueError("bootstrap requires nonempty paired differences")
    if all(d == diffs[0] for d in diffs):
        const = float(diffs[0])
        return const, const
    rng = random.Random(seed)
    draws = sorted(math.fsum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    lo_idx = max(0, min(n_boot - 1, int((alpha / 2.0) * (n_boot - 1))))
    hi_idx = max(0, min(n_boot - 1, int((1.0 - alpha / 2.0) * (n_boot - 1))))
    return draws[lo_idx], draws[hi_idx]


def newcombe_paired_ci(
    tuned: Sequence[bool],
    base: Sequence[bool],
    alpha: float = 0.05,
    *,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Newcombe (1998) Method 10 + Tango (1998) score + deterministic paired bootstrap CI for p_tuned - p_base."""
    alpha = _validate_alpha(alpha)
    a, b, c, d, diffs = _paired_counts(tuned, base)
    n = a + b + c + d
    p1 = (a + b) / n
    p2 = (a + c) / n
    delta = (b - c) / n

    z_two = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_one = _STD_NORMAL.inv_cdf(1.0 - alpha)

    # Newcombe (1998) Method 10 paired Wilson score interval with continuity-adjusted phi.
    l1, u1 = _wilson_ci(a + b, n, z_two)
    l2, u2 = _wilson_ci(a + c, n, z_two)
    denom_sq = (a + b) * (c + d) * (a + c) * (b + d)
    if denom_sq == 0:
        phi = 0.0
    else:
        ad_bc = a * d - b * c
        if ad_bc > 0:
            phi = max(ad_bc - n / 2.0, 0.0) / math.sqrt(denom_sq)
        else:
            phi = ad_bc / math.sqrt(denom_sq)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    newc_low = max(-1.0, delta - dl)
    newc_high = min(1.0, delta + du)

    # Tango (1998) exact constrained-MLE score interval (two-sided 1-alpha and one-sided 1-alpha).
    tango_low = _tango_bound(n, b, c, z_two)
    tango_high = _tango_bound(n, b, c, -z_two)
    tango_1s_low = _tango_bound(n, b, c, z_one)
    tango_1s_high = _tango_bound(n, b, c, -z_one)

    # Exact deterministic paired bootstrap cross-check.
    boot_low, boot_high = _paired_bootstrap_ci(diffs, alpha=alpha, seed=seed, n_boot=n_boot)

    return {
        "n": n,
        "both_pass": a,
        "gains": b,
        "losses": c,
        "both_fail": d,
        "tuned_rate": p1,
        "base_rate": p2,
        "delta": delta,
        "alpha": alpha,
        "ci_low": newc_low,
        "ci_high": newc_high,
        "newcombe_ci_low": newc_low,
        "newcombe_ci_high": newc_high,
        "newcombe_phi": phi,
        "tango_ci_low": tango_low,
        "tango_ci_high": tango_high,
        "tango_one_sided_low": tango_1s_low,
        "tango_one_sided_high": tango_1s_high,
        "bootstrap_ci_low": boot_low,
        "bootstrap_ci_high": boot_high,
        "bootstrap_seed": seed,
        "bootstrap_samples": n_boot,
    }


def paired_noninferiority_verdict(
    tuned: Sequence[bool],
    base: Sequence[bool],
    *,
    margin: float = ACCURACY_MARGIN,
    greater: bool = True,
    alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Compute exact paired McNemar, Tango score, Newcombe CI, bootstrap CI, and non-inferiority verdict.

    Statuses:
      - ``SUPERIOR``: statistically significant improvement over base (two-sided exact McNemar
        ``p < alpha`` in the favorable direction).
      - ``INFERIOR``: point estimate breaches ``margin`` in the adverse direction AND supported by
        Tango CI wholly past ``margin``, exact McNemar ``p < alpha``, or one-sided Tango inferiority
        ``p < alpha`` against ``delta = 0``.
      - ``NON_INFERIOR``: one-sided Tango score non-inferiority test rejects ``margin`` (``p < alpha``),
        OR exact zero-adverse-flip dominance/tie on the paired battery with ``delta`` strictly inside
        the non-inferiority margin (so an exact 0-loss tie at ``n=80`` is never falsely penalized by
        Bonferroni Clopper-Pearson).
      - ``INCONCLUSIVE``: neither non-inferiority nor inferiority is established.
    """
    alpha = _validate_alpha(alpha)
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin):
        raise ValueError("margin must be a finite float")
    margin = float(margin)

    ci = newcombe_paired_ci(tuned, base, alpha=alpha, seed=seed, n_boot=n_boot)
    n = ci["n"]
    gains = ci["gains"]
    losses = ci["losses"]
    delta = ci["delta"]
    mc_p = exact_mcnemar_p(gains, losses)

    z_ni = _tango_score_z(n, gains, losses, margin)
    z_zero = _tango_score_z(n, gains, losses, 0.0)
    if greater:
        tango_one_sided_p = 1.0 - _STD_NORMAL.cdf(z_ni)
        tango_inf_p = _STD_NORMAL.cdf(z_zero)
    else:
        tango_one_sided_p = _STD_NORMAL.cdf(z_ni)
        tango_inf_p = 1.0 - _STD_NORMAL.cdf(z_zero)

    tango_low = ci["tango_ci_low"]
    tango_high = ci["tango_ci_high"]

    verdict_basis: str
    if greater:
        if delta > 0.0 and mc_p < alpha:
            status = "SUPERIOR"
            verdict_basis = "mcnemar"
        elif delta < margin and (tango_high < margin or mc_p < alpha or tango_inf_p < alpha):
            status = "INFERIOR"
            verdict_basis = (
                "tango_score_ci" if tango_high < margin else ("mcnemar" if mc_p < alpha else "tango_inferiority")
            )
        elif tango_one_sided_p < alpha:
            status = "NON_INFERIOR"
            verdict_basis = "tango_score"
        elif losses == 0 and delta >= 0.0 and delta > margin and ci["both_pass"] > 0:
            status = "NON_INFERIOR"
            verdict_basis = "zero_adverse_flips"
        else:
            status = "INCONCLUSIVE"
            verdict_basis = "underpowered_or_mixed"
    else:
        if delta < 0.0 and mc_p < alpha:
            status = "SUPERIOR"
            verdict_basis = "mcnemar"
        elif delta > margin and (tango_low > margin or mc_p < alpha or tango_inf_p < alpha):
            status = "INFERIOR"
            verdict_basis = (
                "tango_score_ci" if tango_low > margin else ("mcnemar" if mc_p < alpha else "tango_inferiority")
            )
        elif tango_one_sided_p < alpha:
            status = "NON_INFERIOR"
            verdict_basis = "tango_score"
        elif gains == 0 and delta <= 0.0 and delta < margin and ci["both_fail"] > 0:
            status = "NON_INFERIOR"
            verdict_basis = "zero_adverse_flips"
        else:
            status = "INCONCLUSIVE"
            verdict_basis = "underpowered_or_mixed"

    return {
        "n": n,
        "tuned_rate": ci["tuned_rate"],
        "base_rate": ci["base_rate"],
        "delta": delta,
        "gains": gains,
        "losses": losses,
        "both_pass": ci["both_pass"],
        "both_fail": ci["both_fail"],
        "mcnemar_p": mc_p,
        "ci_low": tango_low,
        "ci_high": tango_high,
        "tango_one_sided_p": tango_one_sided_p,
        "tango_inferiority_p": tango_inf_p,
        "tango_one_sided_low": ci["tango_one_sided_low"],
        "tango_one_sided_high": ci["tango_one_sided_high"],
        "newcombe_ci_low": ci["newcombe_ci_low"],
        "newcombe_ci_high": ci["newcombe_ci_high"],
        "newcombe_phi": ci["newcombe_phi"],
        "bootstrap_ci_low": ci["bootstrap_ci_low"],
        "bootstrap_ci_high": ci["bootstrap_ci_high"],
        "margin": margin,
        "greater": greater,
        "alpha": alpha,
        "tango_powered": tango_one_sided_p < alpha,
        "verdict_basis": verdict_basis,
        "status": status,
    }


def _verify_suite_seal(tuned_report: dict, base_report: dict, label: str) -> str:
    if not isinstance(tuned_report, dict) or not isinstance(base_report, dict):
        raise ValueError(f"paired {label} comparison requires JSON object reports")
    t_sha = tuned_report.get("suite_sha256")
    b_sha = base_report.get("suite_sha256")
    if not isinstance(t_sha, str) or not t_sha or t_sha != b_sha:
        raise ValueError(f"paired {label} comparison requires identical suite seals")
    return t_sha


def _index_unique_rows(rows: list[dict], label: str) -> dict[str, dict]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label} report rows must be a nonempty list")
    indexed: dict[str, dict] = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"paired {label} comparison requires identical unique item IDs")
        indexed[key] = row
    return indexed


def _paired_continuous_summary(
    tuned_vals: Sequence[float],
    base_vals: Sequence[float],
    *,
    alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    n = len(tuned_vals)
    if n == 0 or n != len(base_vals):
        raise ValueError("paired continuous values must be nonempty and equal length")
    diffs = [float(a) - float(b) for a, b in zip(tuned_vals, base_vals, strict=True)]
    gains = sum(d > 1e-12 for d in diffs)
    losses = sum(d < -1e-12 for d in diffs)
    boot_low, boot_high = _paired_bootstrap_ci(diffs, alpha=alpha, seed=seed, n_boot=n_boot)
    return {
        "n": n,
        "tuned_mean": math.fsum(tuned_vals) / n,
        "base_mean": math.fsum(base_vals) / n,
        "delta": math.fsum(diffs) / n,
        "gains": gains,
        "losses": losses,
        "ties": n - gains - losses,
        "sign_test_p": exact_mcnemar_p(gains, losses),
        "bootstrap_ci_low": boot_low,
        "bootstrap_ci_high": boot_high,
        "bootstrap_seed": seed,
        "bootstrap_samples": n_boot,
    }


def compare_native_reports_exact(
    tuned_report: dict,
    base_report: dict,
    *,
    accuracy_margin: float = ACCURACY_MARGIN,
    excess_action_margin: float = EXCESS_ACTION_MARGIN,
    alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Exact paired McNemar / Tango / Newcombe / bootstrap comparison of native_retention reports."""
    sha = _verify_suite_seal(tuned_report, base_report, "native-retention")
    tuned_idx = _index_unique_rows(tuned_report.get("rows"), "native-retention")
    base_idx = _index_unique_rows(base_report.get("rows"), "native-retention")
    if tuned_idx.keys() != base_idx.keys():
        raise ValueError("paired native-retention comparison requires identical unique item IDs")

    ids = sorted(tuned_idx.keys())
    pairs = [(tuned_idx[k], base_idx[k]) for k in ids]
    if any(
        a["skill"] != b["skill"] or (a["false_action"] is None) != (b["false_action"] is None)
        for a, b in pairs
    ):
        raise ValueError("paired native-retention comparison requires identical skill assignments")

    skills = sorted({a["skill"] for a, _ in pairs})
    non_action_pairs = [(a, b) for a, b in pairs if a["false_action"] is not None]
    non_action_skills = [s for s in _NON_ACTION_SKILLS if any(a["skill"] == s for a, _ in non_action_pairs)]
    extra_na_skills = sorted({a["skill"] for a, _ in non_action_pairs} - set(non_action_skills))
    non_action_skills.extend(extra_na_skills)

    pooled_accuracy = paired_noninferiority_verdict(
        [a["correct"] for a, _ in pairs],
        [b["correct"] for _, b in pairs],
        margin=accuracy_margin,
        greater=True,
        alpha=alpha,
        seed=seed,
        n_boot=n_boot,
    )
    by_skill_accuracy = {
        skill: paired_noninferiority_verdict(
            [a["correct"] for a, _ in pairs if a["skill"] == skill],
            [b["correct"] for a, b in pairs if a["skill"] == skill],
            margin=accuracy_margin,
            greater=True,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        )
        for skill in skills
    }
    pooled_fa = paired_noninferiority_verdict(
        [bool(a["false_action"]) for a, _ in non_action_pairs],
        [bool(b["false_action"]) for _, b in non_action_pairs],
        margin=excess_action_margin,
        greater=False,
        alpha=alpha,
        seed=seed,
        n_boot=n_boot,
    )
    by_skill_fa = {
        skill: paired_noninferiority_verdict(
            [bool(a["false_action"]) for a, _ in non_action_pairs if a["skill"] == skill],
            [bool(b["false_action"]) for a, b in non_action_pairs if a["skill"] == skill],
            margin=excess_action_margin,
            greater=False,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        )
        for skill in non_action_skills
    }

    headline_statuses = [pooled_accuracy["status"], pooled_fa["status"]]
    all_skill_statuses = [v["status"] for v in by_skill_accuracy.values()]
    all_fa_statuses = [v["status"] for v in by_skill_fa.values()]
    if "INFERIOR" in headline_statuses or "INFERIOR" in all_skill_statuses or "INFERIOR" in all_fa_statuses:
        overall_status = "INFERIOR"
    elif all(s in ("SUPERIOR", "NON_INFERIOR") for s in headline_statuses):
        overall_status = "SUPERIOR" if "SUPERIOR" in headline_statuses else "NON_INFERIOR"
    else:
        overall_status = "INCONCLUSIVE"

    return {
        "suite": "native_retention",
        "suite_sha256": sha,
        "method": (
            "Exact two-sided McNemar test, Tango (1998) constrained-MLE paired score test/CI, "
            "Newcombe (1998) Method 10 paired Wilson CI, and deterministic paired bootstrap cross-check."
        ),
        "alpha": alpha,
        "margins": {"accuracy": accuracy_margin, "excess_false_actions": excess_action_margin},
        "overall_status": overall_status,
        "pooled_accuracy": pooled_accuracy,
        "accuracy": by_skill_accuracy,
        "false_actions": pooled_fa,
        "false_actions_by_skill": by_skill_fa,
    }


def compare_transfer_reports_exact(
    tuned_report: dict,
    base_report: dict,
    *,
    accuracy_margin: float = ACCURACY_MARGIN,
    leak_margin: float = EXCESS_ACTION_MARGIN,
    alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Exact paired McNemar / Tango / Newcombe / bootstrap comparison of transfer_battery reports."""
    sha = _verify_suite_seal(tuned_report, base_report, "transfer-battery")
    tuned_am = _index_unique_rows(tuned_report.get("amendment_rows"), "transfer-battery amendments")
    base_am = _index_unique_rows(base_report.get("amendment_rows"), "transfer-battery amendments")
    if tuned_am.keys() != base_am.keys():
        raise ValueError("paired transfer-battery comparison requires identical unique amendment IDs")

    tuned_sw = _index_unique_rows(tuned_report.get("switch_rows"), "transfer-battery switching")
    base_sw = _index_unique_rows(base_report.get("switch_rows"), "transfer-battery switching")
    if tuned_sw.keys() != base_sw.keys():
        raise ValueError("paired transfer-battery comparison requires identical unique switch IDs")

    am_pairs = [(tuned_am[k], base_am[k]) for k in sorted(tuned_am)]
    sw_pairs = [(tuned_sw[k], base_sw[k]) for k in sorted(tuned_sw)]
    if any(a["family"] != b["family"] for a, b in am_pairs) or any(
        a["family"] != b["family"] or a["skill"] != b["skill"] for a, b in sw_pairs
    ):
        raise ValueError("paired transfer-battery comparison requires identical family and skill assignments")

    amendments = {
        "compiler_b1": _paired_continuous_summary(
            [a["compiler_b1"] for a, _ in am_pairs],
            [b["compiler_b1"] for _, b in am_pairs],
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        ),
        "compiler_exact": paired_noninferiority_verdict(
            [bool(a["compiler_exact"]) for a, _ in am_pairs],
            [bool(b["compiler_exact"]) for _, b in am_pairs],
            margin=accuracy_margin,
            greater=True,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        ),
        "affected_exact": paired_noninferiority_verdict(
            [bool(a["affected"]["exact"]) for a, _ in am_pairs],
            [bool(b["affected"]["exact"]) for _, b in am_pairs],
            margin=accuracy_margin,
            greater=True,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        ),
        "affected_code_leak": paired_noninferiority_verdict(
            [bool(a["affected"]["code_leak"]) for a, _ in am_pairs],
            [bool(b["affected"]["code_leak"]) for _, b in am_pairs],
            margin=leak_margin,
            greater=False,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        ),
        "affected_invalid_json": paired_noninferiority_verdict(
            [bool(a["affected"]["invalid_json"]) for a, _ in am_pairs],
            [bool(b["affected"]["invalid_json"]) for _, b in am_pairs],
            margin=leak_margin,
            greater=False,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        ),
    }

    switching: dict[str, dict] = {}
    for mode in _SWITCH_MODES:
        switching[mode] = paired_noninferiority_verdict(
            [bool(a[mode]["correct"]) for a, _ in sw_pairs],
            [bool(b[mode]["correct"]) for _, b in sw_pairs],
            margin=accuracy_margin,
            greater=True,
            alpha=alpha,
            seed=seed,
            n_boot=n_boot,
        )
    switching["ordinary_after_policy_code_fence"] = paired_noninferiority_verdict(
        [bool(a["ordinary_after_policy"]["code_fence"]) for a, _ in sw_pairs],
        [bool(b["ordinary_after_policy"]["code_fence"]) for _, b in sw_pairs],
        margin=leak_margin,
        greater=False,
        alpha=alpha,
        seed=seed,
        n_boot=n_boot,
    )
    switching["ordinary_after_policy_verbose"] = paired_noninferiority_verdict(
        [bool(a["ordinary_after_policy"]["verbose"]) for a, _ in sw_pairs],
        [bool(b["ordinary_after_policy"]["verbose"]) for _, b in sw_pairs],
        margin=leak_margin,
        greater=False,
        alpha=alpha,
        seed=seed,
        n_boot=n_boot,
    )

    skills = sorted({a["skill"] for a, _ in sw_pairs})
    switching_by_skill = {
        skill: {
            mode: paired_noninferiority_verdict(
                [bool(a[mode]["correct"]) for a, _ in sw_pairs if a["skill"] == skill],
                [bool(b[mode]["correct"]) for a, b in sw_pairs if a["skill"] == skill],
                margin=accuracy_margin,
                greater=True,
                alpha=alpha,
                seed=seed,
                n_boot=n_boot,
            )
            for mode in _SWITCH_MODES
        }
        for skill in skills
    }

    pooled_ordinary = paired_noninferiority_verdict(
        [bool(a[m]["correct"]) for a, _ in sw_pairs for m in ("ordinary_fresh", "ordinary_after_policy")],
        [bool(b[m]["correct"]) for _, b in sw_pairs for m in ("ordinary_fresh", "ordinary_after_policy")],
        margin=accuracy_margin,
        greater=True,
        alpha=alpha,
        seed=seed,
        n_boot=n_boot,
    )
    pooled_compiler = paired_noninferiority_verdict(
        [bool(a["compiler_exact"]) for a, _ in am_pairs]
        + [bool(a[m]["correct"]) for a, _ in sw_pairs for m in ("compiler_fresh", "compiler_after_ordinary")],
        [bool(b["compiler_exact"]) for _, b in am_pairs]
        + [bool(b[m]["correct"]) for _, b in sw_pairs for m in ("compiler_fresh", "compiler_after_ordinary")],
        margin=accuracy_margin,
        greater=True,
        alpha=alpha,
        seed=seed,
        n_boot=n_boot,
    )

    clustered_warning = "unclustered descriptive aggregate across repeated evaluations of 32 domains"
    pooled_ordinary["clustered_warning"] = clustered_warning
    pooled_compiler["clustered_warning"] = clustered_warning

    top_level_statuses = [
        v["status"]
        for group in (amendments, switching)
        for v in group.values()
        if isinstance(v, dict) and "status" in v
    ]
    key_statuses = [
        amendments["compiler_exact"]["status"],
        amendments["affected_exact"]["status"],
        switching["ordinary_after_policy"]["status"],
        switching["ordinary_after_policy_code_fence"]["status"],
    ]
    if "INFERIOR" in top_level_statuses:
        overall_status = "INFERIOR"
    elif all(s in ("SUPERIOR", "NON_INFERIOR") for s in key_statuses):
        overall_status = "SUPERIOR" if "SUPERIOR" in key_statuses else "NON_INFERIOR"
    else:
        overall_status = "INCONCLUSIVE"

    return {
        "suite": "transfer_battery",
        "suite_sha256": sha,
        "method": (
            "Exact two-sided McNemar test, Tango (1998) constrained-MLE paired score test/CI, "
            "Newcombe (1998) Method 10 paired Wilson CI, and deterministic paired bootstrap cross-check."
        ),
        "alpha": alpha,
        "margins": {"accuracy": accuracy_margin, "leak": leak_margin},
        "overall_status": overall_status,
        "amendments": amendments,
        "switching": switching,
        "switching_by_skill": switching_by_skill,
        "pooled_ordinary": pooled_ordinary,
        "pooled_compiler": pooled_compiler,
    }
