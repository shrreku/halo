"""Compile-Once vs. Direct-Reasoning break-even and operational expected-cost model.

Directly answers `docs/competition-strategy-review.md` #6 ("Time the product that would
be used") by computing:
  1. Exact break-even queue volume N* per policy amendment where Compile-Once + C1 Python
     execution beats per-case Direct Reasoning in both USD cost and wall-clock latency
     (including retries, failures, and full upfront compilation overhead).
  2. Operational Expected Cost incorporating missed-reopening liability (C_FN) and
     false-alert / unnecessary-reopening review cost (C_FP) across realistic reopening
     base rates p_change in {1%, 5%, 10%, 25%, 50%}.
  3. Strict JSON export (`economics_summary.json`) for the Lovable Break-Even Calculator
     and final competition writeup.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_BASE_RATES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50)
DEFAULT_QUEUE_VOLUMES: tuple[int, ...] = (1, 5, 10, 25, 50, 100, 500, 1_000, 10_000, 100_000)
DEFAULT_C1_EXEC_SECONDS_PER_CASE = 0.0001  # ~0.1 ms / case in Python C1 runner after 1-time compile


def _check_finite_nonneg(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return num


def _check_prob(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a probability in [0, 1]")
    num = float(value)
    if not math.isfinite(num) or not (0.0 <= num <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return num


def _check_pos_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class CompileOnceProfile:
    """Cost and latency profile for compiling a policy amendment once and running C1 Python."""

    name: str
    compile_seconds: float
    compile_usd: float
    compiles_per_amendment: int = 2
    retry_multiplier: float = 1.0
    exec_seconds_per_case: float = DEFAULT_C1_EXEC_SECONDS_PER_CASE
    exec_usd_per_case: float = 0.0
    exec_concurrency: int = 1
    overhead_seconds: float = 0.0
    overhead_usd: float = 0.0
    id: str = ""
    hardware: str = ""
    source: str = "measured"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        _check_finite_nonneg("compile_seconds", self.compile_seconds)
        _check_finite_nonneg("compile_usd", self.compile_usd)
        _check_pos_int("compiles_per_amendment", self.compiles_per_amendment)
        if not math.isfinite(self.retry_multiplier) or self.retry_multiplier < 1.0:
            raise ValueError("retry_multiplier must be finite and >= 1.0")
        _check_finite_nonneg("exec_seconds_per_case", self.exec_seconds_per_case)
        _check_finite_nonneg("exec_usd_per_case", self.exec_usd_per_case)
        _check_pos_int("exec_concurrency", self.exec_concurrency)
        _check_finite_nonneg("overhead_seconds", self.overhead_seconds)
        _check_finite_nonneg("overhead_usd", self.overhead_usd)

    @property
    def upfront_seconds(self) -> float:
        return self.compiles_per_amendment * self.compile_seconds * self.retry_multiplier + self.overhead_seconds

    @property
    def upfront_usd(self) -> float:
        return self.compiles_per_amendment * self.compile_usd * self.retry_multiplier + self.overhead_usd

    @property
    def marginal_seconds_per_case(self) -> float:
        return self.exec_seconds_per_case / self.exec_concurrency

    @property
    def marginal_usd_per_case(self) -> float:
        return self.exec_usd_per_case

    def total_seconds(self, n_cases: int) -> float:
        if n_cases < 0:
            raise ValueError("n_cases must be >= 0")
        return self.upfront_seconds + n_cases * self.marginal_seconds_per_case

    def total_usd(self, n_cases: int) -> float:
        if n_cases < 0:
            raise ValueError("n_cases must be >= 0")
        return self.upfront_usd + n_cases * self.marginal_usd_per_case


@dataclass(frozen=True)
class DirectReasoningProfile:
    """Cost and latency profile for direct per-case LLM reasoning."""

    name: str
    seconds_per_case: float
    usd_per_case: float
    calls_per_case: int = 1
    retry_multiplier: float = 1.0
    concurrency: int = 1
    id: str = ""
    hardware: str = ""
    source: str = "measured"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        _check_finite_nonneg("seconds_per_case", self.seconds_per_case)
        _check_finite_nonneg("usd_per_case", self.usd_per_case)
        _check_pos_int("calls_per_case", self.calls_per_case)
        if not math.isfinite(self.retry_multiplier) or self.retry_multiplier < 1.0:
            raise ValueError("retry_multiplier must be finite and >= 1.0")
        _check_pos_int("concurrency", self.concurrency)

    @property
    def marginal_seconds_per_case(self) -> float:
        return (self.calls_per_case * self.seconds_per_case * self.retry_multiplier) / self.concurrency

    @property
    def marginal_usd_per_case(self) -> float:
        return self.calls_per_case * self.usd_per_case * self.retry_multiplier

    def total_seconds(self, n_cases: int) -> float:
        if n_cases < 0:
            raise ValueError("n_cases must be >= 0")
        return n_cases * self.marginal_seconds_per_case

    def total_usd(self, n_cases: int) -> float:
        if n_cases < 0:
            raise ValueError("n_cases must be >= 0")
        return n_cases * self.marginal_usd_per_case


@dataclass(frozen=True)
class SystemQuality:
    """Reopening detection quality for operational expected-cost modeling.

    `tpr` = changed-case recall P(reopen | truly changed)
    `tnr` = unchanged-case specificity P(keep | truly unchanged); FPR = 1 - TNR
    """

    name: str
    tpr: float
    tnr: float
    id: str = ""
    source: str = "measured"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        _check_prob("tpr", self.tpr)
        _check_prob("tnr", self.tnr)

    @property
    def fnr(self) -> float:
        return 1.0 - self.tpr

    @property
    def fpr(self) -> float:
        return 1.0 - self.tnr


def _solve_linear_break_even(upfront: float, saving_per_case: float) -> dict[str, Any]:
    """Solve `upfront + N * m_compile <= N * m_direct` where `saving_per_case = m_direct - m_compile`."""
    if saving_per_case <= 0.0:
        return {
            "achievable": False,
            "upfront": round(upfront, 9),
            "saving_per_case": round(saving_per_case, 9),
            "exact": None,
            "min_cases_to_break_even": None,
            "min_cases_to_beat": None,
        }

    if upfront == 0.0:
        return {
            "achievable": True,
            "upfront": 0.0,
            "saving_per_case": round(saving_per_case, 9),
            "exact": 0.0,
            "min_cases_to_break_even": 1,
            "min_cases_to_beat": 1,
        }

    exact = upfront / saving_per_case
    # Handle floating-point representation boundaries cleanly (e.g. 0.02 / 0.002 == 10.0)
    nearest = round(exact)
    if math.isclose(exact, nearest, rel_tol=1e-12, abs_tol=1e-12):
        exact_clean = float(nearest)
        min_break_even = max(1, int(nearest))
        min_beat = max(1, int(nearest) + 1)
    else:
        exact_clean = exact
        min_break_even = max(1, math.ceil(exact))
        min_beat = max(1, math.floor(exact) + 1)

    return {
        "achievable": True,
        "upfront": round(upfront, 9),
        "saving_per_case": round(saving_per_case, 9),
        "exact": round(exact_clean, 6),
        "min_cases_to_break_even": min_break_even,
        "min_cases_to_beat": min_beat,
    }


def compute_break_even(
    compile_profile: CompileOnceProfile,
    direct_profile: DirectReasoningProfile,
) -> dict[str, Any]:
    """Compute exact USD, wall-clock latency, and joint break-even queue volume N*."""
    usd_saving = direct_profile.marginal_usd_per_case - compile_profile.marginal_usd_per_case
    lat_saving = direct_profile.marginal_seconds_per_case - compile_profile.marginal_seconds_per_case

    usd = _solve_linear_break_even(compile_profile.upfront_usd, usd_saving)
    latency = _solve_linear_break_even(compile_profile.upfront_seconds, lat_saving)

    if usd["achievable"] and latency["achievable"]:
        joint = {
            "achievable": True,
            "exact": round(max(usd["exact"], latency["exact"]), 6),
            "min_cases_to_break_even": max(usd["min_cases_to_break_even"], latency["min_cases_to_break_even"]),
            "min_cases_to_beat": max(usd["min_cases_to_beat"], latency["min_cases_to_beat"]),
        }
    else:
        joint = {
            "achievable": False,
            "exact": None,
            "min_cases_to_break_even": None,
            "min_cases_to_beat": None,
        }

    return {
        "compile_id": compile_profile.id or compile_profile.name,
        "compile_name": compile_profile.name,
        "direct_id": direct_profile.id or direct_profile.name,
        "direct_name": direct_profile.name,
        "usd": usd,
        "latency": latency,
        "joint": joint,
    }


def volume_curve(
    compile_profile: CompileOnceProfile,
    direct_profile: DirectReasoningProfile,
    volumes: Sequence[int] = DEFAULT_QUEUE_VOLUMES,
) -> dict[str, Any]:
    """Evaluate total USD cost, latency, and savings across a sweep of queue volumes."""
    points = []
    for n in volumes:
        _check_pos_int("volume", n)
        c_usd = compile_profile.total_usd(n)
        d_usd = direct_profile.total_usd(n)
        c_sec = compile_profile.total_seconds(n)
        d_sec = direct_profile.total_seconds(n)
        points.append({
            "queue_volume": n,
            "compile_usd": round(c_usd, 6),
            "direct_usd": round(d_usd, 6),
            "usd_savings": round(d_usd - c_usd, 6),
            "cost_ratio_direct_over_compile": round(d_usd / c_usd, 4) if c_usd > 0 else None,
            "compile_seconds": round(c_sec, 6),
            "direct_seconds": round(d_sec, 6),
            "latency_speedup": round(d_sec / c_sec, 4) if c_sec > 0 else None,
            "compile_wins_usd": c_usd < d_usd,
            "compile_wins_latency": c_sec < d_sec,
            "compile_wins_both": (c_usd < d_usd) and (c_sec < d_sec),
        })

    return {
        "compile_id": compile_profile.id or compile_profile.name,
        "direct_id": direct_profile.id or direct_profile.name,
        "points": points,
    }


def expected_operational_cost(
    system: SystemQuality,
    *,
    p_change: float,
    c_fn: float,
    c_fp: float,
    compute_cost_per_case: float = 0.0,
    queue_volume: int = 1_000,
) -> dict[str, Any]:
    """Compute per-case and queue-level expected operational cost under base rate p_change.

    E[ErrorCost(p)] = p * (1 - TPR) * C_FN + (1 - p) * FPR * C_FP
    """
    p = _check_prob("p_change", p_change)
    fn_cost = _check_finite_nonneg("c_fn", c_fn)
    fp_cost = _check_finite_nonneg("c_fp", c_fp)
    comp_cost = _check_finite_nonneg("compute_cost_per_case", compute_cost_per_case)
    n = _check_pos_int("queue_volume", queue_volume)

    fn_rate = p * system.fnr
    fp_rate = (1.0 - p) * system.fpr
    tp_rate = p * system.tpr
    alert_rate = tp_rate + fp_rate
    precision = (tp_rate / alert_rate) if alert_rate > 0.0 else None

    error_cost = fn_rate * fn_cost + fp_rate * fp_cost
    total_cost = error_cost + comp_cost

    reopen_all_cost = (1.0 - p) * fp_cost
    reopen_none_cost = p * fn_cost
    best_naive = min(reopen_all_cost, reopen_none_cost)
    best_naive_policy = "reopen_all" if reopen_all_cost < reopen_none_cost else "reopen_none"

    return {
        "system_id": system.id or system.name,
        "system_name": system.name,
        "p_change": p,
        "c_fn": fn_cost,
        "c_fp": fp_cost,
        "cost_ratio_fn_over_fp": round(fn_cost / fp_cost, 4) if fp_cost > 0 else None,
        "tpr": system.tpr,
        "tnr": system.tnr,
        "fnr": round(system.fnr, 6),
        "fpr": round(system.fpr, 6),
        "expected_fn_rate": round(fn_rate, 6),
        "expected_fp_rate": round(fp_rate, 6),
        "expected_alert_rate": round(alert_rate, 6),
        "precision": round(precision, 6) if precision is not None else None,
        "expected_error_cost_per_case": round(error_cost, 6),
        "compute_cost_per_case": round(comp_cost, 6),
        "expected_total_cost_per_case": round(total_cost, 6),
        "queue_volume": n,
        "expected_total_cost_queue": round(total_cost * n, 4),
        "reopen_all_cost_per_case": round(reopen_all_cost, 6),
        "reopen_none_cost_per_case": round(reopen_none_cost, 6),
        "best_naive_policy": best_naive_policy,
        "best_naive_cost_per_case": round(best_naive, 6),
        "savings_vs_best_naive_per_case": round(best_naive - total_cost, 6),
        "beats_naive": total_cost < best_naive,
    }


def operational_cost_sweep(
    system: SystemQuality,
    *,
    c_fn: float,
    c_fp: float,
    base_rates: Sequence[float] = DEFAULT_BASE_RATES,
    compute_cost_per_case: float = 0.0,
    queue_volume: int = 1_000,
) -> list[dict[str, Any]]:
    """Sweep expected operational cost across base rates (default 1%, 5%, 10%, 25%, 50%)."""
    return [
        expected_operational_cost(
            system,
            p_change=p,
            c_fn=c_fn,
            c_fp=c_fp,
            compute_cost_per_case=compute_cost_per_case,
            queue_volume=queue_volume,
        )
        for p in base_rates
    ]


# ---------------------------------------------------------------------------
# Planning presets (explicitly labeled planning_estimate, never fabricated receipts)
# ---------------------------------------------------------------------------


def default_compile_profiles() -> list[CompileOnceProfile]:
    """Reference planning profiles comparing local 4B/8B/30B vs hosted frontier compilers."""
    return [
        CompileOnceProfile(
            id="qwen3-4b-local-l4",
            name="Qwen3-4B PolicyForge LoRA (Baseten L4)",
            compile_seconds=3.2,
            compile_usd=0.00075,
            compiles_per_amendment=2,
            retry_multiplier=1.05,
            exec_seconds_per_case=DEFAULT_C1_EXEC_SECONDS_PER_CASE,
            exec_usd_per_case=0.0,
            hardware="1x L4 24GB (scale-to-zero)",
            source="planning_estimate",
        ),
        CompileOnceProfile(
            id="ministral-3-8b-local-l4",
            name="Ministral-3-8B PolicyForge LoRA (Baseten L4)",
            compile_seconds=4.8,
            compile_usd=0.0011,
            compiles_per_amendment=2,
            retry_multiplier=1.05,
            exec_seconds_per_case=DEFAULT_C1_EXEC_SECONDS_PER_CASE,
            exec_usd_per_case=0.0,
            hardware="1x L4 24GB (scale-to-zero)",
            source="planning_estimate",
        ),
        CompileOnceProfile(
            id="qwen3-30b-a3b-hosted",
            name="Qwen3-30B-A3B (Hosted API)",
            compile_seconds=5.5,
            compile_usd=0.0018,
            compiles_per_amendment=2,
            retry_multiplier=1.05,
            exec_seconds_per_case=DEFAULT_C1_EXEC_SECONDS_PER_CASE,
            exec_usd_per_case=0.0,
            hardware="Hosted serverless MoE",
            source="planning_estimate",
        ),
        CompileOnceProfile(
            id="qwen4-35b-hosted",
            name="Qwen4-35B (Hosted API)",
            compile_seconds=6.5,
            compile_usd=0.0032,
            compiles_per_amendment=2,
            retry_multiplier=1.05,
            exec_seconds_per_case=DEFAULT_C1_EXEC_SECONDS_PER_CASE,
            exec_usd_per_case=0.0,
            hardware="Hosted serverless",
            source="planning_estimate",
        ),
        CompileOnceProfile(
            id="deepseek-v4-baseten",
            name="DeepSeek-V4 (Baseten Model API)",
            compile_seconds=7.5,
            compile_usd=0.0045,
            compiles_per_amendment=2,
            retry_multiplier=1.05,
            exec_seconds_per_case=DEFAULT_C1_EXEC_SECONDS_PER_CASE,
            exec_usd_per_case=0.0,
            hardware="Baseten Serverless Model API",
            source="planning_estimate",
        ),
        CompileOnceProfile(
            id="gpt-oss-120b-hosted",
            name="gpt-oss-120b (Hosted API)",
            compile_seconds=9.0,
            compile_usd=0.0065,
            compiles_per_amendment=2,
            retry_multiplier=1.05,
            exec_seconds_per_case=DEFAULT_C1_EXEC_SECONDS_PER_CASE,
            exec_usd_per_case=0.0,
            hardware="Hosted serverless frontier",
            source="planning_estimate",
        ),
    ]


def default_direct_profiles() -> list[DirectReasoningProfile]:
    """Reference planning profiles for per-case Direct Reasoning baselines."""
    return [
        DirectReasoningProfile(
            id="qwen3-4b-direct-l4",
            name="Qwen3-4B Direct Reasoning (L4)",
            seconds_per_case=1.1,
            usd_per_case=0.00025,
            calls_per_case=1,
            retry_multiplier=1.05,
            hardware="1x L4 24GB",
            source="planning_estimate",
        ),
        DirectReasoningProfile(
            id="deepseek-v4-direct-baseten",
            name="DeepSeek-V4 Direct Reasoning (Baseten)",
            seconds_per_case=2.0,
            usd_per_case=0.0012,
            calls_per_case=1,
            retry_multiplier=1.02,
            hardware="Baseten Serverless Model API",
            source="planning_estimate",
        ),
        DirectReasoningProfile(
            id="gpt-oss-120b-direct-hosted",
            name="gpt-oss-120b Direct Reasoning (Hosted)",
            seconds_per_case=2.6,
            usd_per_case=0.0022,
            calls_per_case=1,
            retry_multiplier=1.02,
            hardware="Hosted serverless frontier",
            source="planning_estimate",
        ),
    ]


def default_quality_scenarios() -> list[SystemQuality]:
    """Illustrative selectivity profiles showing why unchanged-case TNR dominates at low base rates."""
    return [
        SystemQuality(
            id="base-4b-uncalibrated",
            name="Base 4B Compiler (Illustrative)",
            tpr=0.72,
            tnr=0.86,
            source="planning_estimate",
        ),
        SystemQuality(
            id="tuned-4b-policyforge",
            name="PolicyForge Tuned 4B Compiler (Illustrative)",
            tpr=0.92,
            tnr=0.985,
            source="planning_estimate",
        ),
        SystemQuality(
            id="frontier-direct-reasoner",
            name="Hosted Frontier Direct Reasoner (Illustrative)",
            tpr=0.90,
            tnr=0.96,
            source="planning_estimate",
        ),
    ]


def build_economics_summary(
    *,
    compile_profiles: Sequence[CompileOnceProfile] | None = None,
    direct_profiles: Sequence[DirectReasoningProfile] | None = None,
    quality_profiles: Sequence[SystemQuality] | None = None,
    base_rates: Sequence[float] = DEFAULT_BASE_RATES,
    queue_volumes: Sequence[int] = DEFAULT_QUEUE_VOLUMES,
    cost_scenarios: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build complete Lovable-ready JSON payload with break-even matrix, curves, and cost grid."""
    comp_list = list(compile_profiles) if compile_profiles is not None else default_compile_profiles()
    dir_list = list(direct_profiles) if direct_profiles is not None else default_direct_profiles()
    qual_list = list(quality_profiles) if quality_profiles is not None else default_quality_scenarios()
    scenarios = list(cost_scenarios) if cost_scenarios is not None else [
        {"id": "balanced-5x", "label": "Moderate liability (C_FN=$50, C_FP=$10)", "c_fn": 50.0, "c_fp": 10.0},
        {"id": "compliance-10x", "label": "Compliance/refund SLA (C_FN=$100, C_FP=$10)", "c_fn": 100.0, "c_fp": 10.0},
        {"id": "high-liability-25x", "label": "High regulatory risk (C_FN=$250, C_FP=$10)", "c_fn": 250.0, "c_fp": 10.0},
    ]

    break_even_matrix = [
        compute_break_even(c_prof, d_prof)
        for c_prof in comp_list
        for d_prof in dir_list
    ]

    curves = [
        volume_curve(c_prof, d_prof, volumes=queue_volumes)
        for c_prof in comp_list
        for d_prof in dir_list
    ]

    operational_grid = []
    for scen in scenarios:
        for system in qual_list:
            rows = operational_cost_sweep(
                system,
                c_fn=scen["c_fn"],
                c_fp=scen["c_fp"],
                base_rates=base_rates,
            )
            operational_grid.append({
                "scenario_id": scen["id"],
                "scenario_label": scen["label"],
                "c_fn": scen["c_fn"],
                "c_fp": scen["c_fp"],
                "system_id": system.id or system.name,
                "system_name": system.name,
                "source": system.source,
                "rows": rows,
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": (
            "Default profiles are labeled 'planning_estimate' until replaced with measured "
            "run receipts from B1 eval runs. Break-even N* includes retries and upfront compile cost."
        ),
        "base_rates": [float(p) for p in base_rates],
        "queue_volumes": [int(v) for v in queue_volumes],
        "compile_profiles": [
            {
                **asdict(p),
                "upfront_seconds": round(p.upfront_seconds, 6),
                "upfront_usd": round(p.upfront_usd, 6),
            }
            for p in comp_list
        ],
        "direct_profiles": [
            {
                **asdict(p),
                "marginal_seconds_per_case": round(p.marginal_seconds_per_case, 6),
                "marginal_usd_per_case": round(p.marginal_usd_per_case, 6),
            }
            for p in dir_list
        ],
        "quality_profiles": [asdict(q) for q in qual_list],
        "break_even_matrix": break_even_matrix,
        "volume_curves": curves,
        "operational_cost_grid": operational_grid,
    }


def export_economics_summary(
    output_path: str | Path,
    *,
    summary: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Write strict JSON (`allow_nan=False`) economics summary atomically to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = summary if summary is not None else build_economics_summary(**kwargs)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(serialized, encoding="utf-8")
    tmp.replace(path)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export PolicyForge compile-vs-direct economics_summary.json")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/economics_summary.json"),
        help="Destination JSON path (default: runs/economics_summary.json)",
    )
    args = parser.parse_args(argv)
    written = export_economics_summary(args.out)
    print(f"Wrote economics summary to {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
