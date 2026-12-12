"""Honest same-stack operational review-queue economics & C1 CPU sandbox benchmarker.

Extends `policyforge.eval.economics` without duplicating or contradicting it:
  1. Empirically times real C1 AST validation + isolated subprocess execution (`run_rule`)
     for old+new policy amendment pairs across queue sizes N in (1, 10, 100, 1000), plus
     prohibited-AST rejection (e.g., `while` loops) verifying zero silent-DENY conversion.
     Every measured field is explicitly tagged `"source": "measured_cpu_sandbox"`.
  2. Models Compile-Once vs Direct Per-Case LLM (1xN or 2xN calls) on the EXACT SAME
     serving stack (identical model, GPU, prefill/decode tok/s, hourly rate, warmup,
     syntax retries, C1 validation, and batching), reusing `CompileOnceProfile`,
     `DirectReasoningProfile`, and `compute_break_even` from `policyforge.eval.economics`.
     Every modeled field is tagged `"source": "parametric_same_stack_model"`.
  3. Charges every operational cost honestly across realistic decision-change base rates
     `p_change in (0.01, 0.05, 0.10, 0.20)`:
       - human review of caught changes (true reopenings),
       - human review of valid-program false alerts,
       - human-review fallback escalation of the ENTIRE affected queue whenever EITHER
         old or new program fails to compile/execute (never silently converting invalid
         programs into DENY or KEEP),
       - liability for silent missed reopenings (`C_FN`).
"""

from __future__ import annotations

import math
import platform
import random
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from policyforge.eval.economics import (
    CompileOnceProfile,
    DirectReasoningProfile,
    _solve_linear_break_even,
    compute_break_even,
)
from policyforge.rules import run_rule, same_output, validate

SCHEMA_ID = "policyforge.queue_economics/v1"
SCHEMA_VERSION = 1

SOURCE_MEASURED_CPU_SANDBOX = "measured_cpu_sandbox"
SOURCE_PARAMETRIC_SAME_STACK = "parametric_same_stack_model"

DEFAULT_QUEUE_SIZES: tuple[int, ...] = (1, 10, 100, 1000)
DEFAULT_CHANGE_BASE_RATES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)

# Canonical illustrative amendment (30 -> 45 day member refund window)
REFUND_OLD_RULE_SOURCE = """def decide(case):
    cond = case["item_condition"]
    days = case["days_since_purchase"]
    if case["is_member"]:
        if cond in ("unopened", "defective") and days <= 30:
            return "ALLOW"
        return "DENY"
    if cond == "unopened" and days <= 14:
        return "ALLOW"
    return "DENY"
"""

REFUND_NEW_RULE_SOURCE = """def decide(case):
    cond = case["item_condition"]
    days = case["days_since_purchase"]
    if case["is_member"]:
        if cond in ("unopened", "defective") and days <= 45:
            return "ALLOW"
        return "DENY"
    if cond == "unopened" and days <= 14:
        return "ALLOW"
    return "DENY"
"""

# Prohibited `while` loop rule used to verify C1 AST rejection -> human triage escalation
INVALID_WHILE_RULE_SOURCE = """def decide(case):
    remaining = case["active_days"]
    credits = 0
    while remaining >= 21:
        credits += 10
        remaining -= 21
    return min(credits, 80)
"""


def _check_finite_nonneg(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return num


def _check_finite_pos(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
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


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile in [0, 100] over non-empty finite values."""
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"percentile must be in [0, 100], got {p}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


# ---------------------------------------------------------------------------
# Specifications (Same-Stack Serving, Quality, and Operational Costs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServingStackSpec:
    """Single serving stack used symmetrically by Compile-Once and Direct Per-Case LLM."""

    stack_id: str
    model_name: str
    hardware: str
    decode_toks_per_sec: float
    prefill_toks_per_sec: float
    gpu_hourly_usd: float
    cpu_hourly_usd: float = 0.08
    warmup_seconds: float = 0.25
    compile_input_tokens: int = 1200
    compile_output_tokens: int = 420
    direct_input_tokens: int = 1100
    direct_output_tokens: int = 160
    direct_prefill_cache_hit_ratio: float = 0.0
    direct_calls_per_case: int = 1
    direct_batch_concurrency: int = 64
    batch_efficiency: float = 0.70
    p95_latency_multiplier: float = 1.35
    source: str = SOURCE_PARAMETRIC_SAME_STACK

    def __post_init__(self) -> None:
        if not self.stack_id or not self.model_name:
            raise ValueError("stack_id and model_name must be non-empty")
        _check_finite_pos("decode_toks_per_sec", self.decode_toks_per_sec)
        _check_finite_pos("prefill_toks_per_sec", self.prefill_toks_per_sec)
        _check_finite_nonneg("gpu_hourly_usd", self.gpu_hourly_usd)
        _check_finite_nonneg("cpu_hourly_usd", self.cpu_hourly_usd)
        _check_finite_nonneg("warmup_seconds", self.warmup_seconds)
        _check_pos_int("compile_input_tokens", self.compile_input_tokens)
        _check_pos_int("compile_output_tokens", self.compile_output_tokens)
        _check_pos_int("direct_input_tokens", self.direct_input_tokens)
        _check_pos_int("direct_output_tokens", self.direct_output_tokens)
        _check_prob("direct_prefill_cache_hit_ratio", self.direct_prefill_cache_hit_ratio)
        _check_pos_int("direct_calls_per_case", self.direct_calls_per_case)
        _check_pos_int("direct_batch_concurrency", self.direct_batch_concurrency)
        _check_prob("batch_efficiency", self.batch_efficiency)
        if not math.isfinite(self.p95_latency_multiplier) or self.p95_latency_multiplier < 1.0:
            raise ValueError("p95_latency_multiplier must be finite and >= 1.0")

    @property
    def gpu_usd_per_sec(self) -> float:
        return self.gpu_hourly_usd / 3600.0

    @property
    def cpu_usd_per_sec(self) -> float:
        return self.cpu_hourly_usd / 3600.0

    @property
    def compile_call_p50_s(self) -> float:
        return (self.compile_input_tokens / self.prefill_toks_per_sec) + (
            self.compile_output_tokens / self.decode_toks_per_sec
        )

    @property
    def compile_call_p95_s(self) -> float:
        return self.compile_call_p50_s * self.p95_latency_multiplier

    @property
    def direct_call_p50_s(self) -> float:
        effective_prefill = self.direct_input_tokens * (1.0 - self.direct_prefill_cache_hit_ratio)
        return (effective_prefill / self.prefill_toks_per_sec) + (
            self.direct_output_tokens / self.decode_toks_per_sec
        )

    @property
    def direct_call_p95_s(self) -> float:
        return self.direct_call_p50_s * self.p95_latency_multiplier

    @property
    def steady_batch_multiplier(self) -> float:
        return 1.0 + (self.direct_batch_concurrency - 1) * self.batch_efficiency

    def effective_batch_multiplier(self, total_calls: float) -> float:
        if total_calls <= 1.0 or self.direct_batch_concurrency <= 1:
            return 1.0
        eff_conc = min(float(self.direct_batch_concurrency), float(total_calls))
        return 1.0 + (eff_conc - 1.0) * self.batch_efficiency


@dataclass(frozen=True)
class CompilerQualitySpec:
    """Compile-once reliability & conditional accuracy parameters.

    Separates:
      - `pair_executable_rate`: P(both old and new programs pass C1 validation & execute)
      - `cond_recall`: P(auto-reopen | truly changed, both executable)
      - `cond_false_alert_rate`: P(auto-reopen | truly stable, both executable)
    Whenever either program fails (`1 - pair_executable_rate`), the entire affected queue
    is escalated to human review (never silently converted into DENY or KEEP).
    """

    profile_id: str
    name: str
    pair_executable_rate: float
    cond_recall: float
    cond_false_alert_rate: float
    compiles_per_amendment: int = 2
    syntax_retry_rate: float = 0.0
    notes: str = ""
    source: str = SOURCE_PARAMETRIC_SAME_STACK

    def __post_init__(self) -> None:
        if not self.profile_id or not self.name:
            raise ValueError("profile_id and name must be non-empty")
        _check_prob("pair_executable_rate", self.pair_executable_rate)
        _check_prob("cond_recall", self.cond_recall)
        _check_prob("cond_false_alert_rate", self.cond_false_alert_rate)
        _check_pos_int("compiles_per_amendment", self.compiles_per_amendment)
        _check_prob("syntax_retry_rate", self.syntax_retry_rate)

    @property
    def invalid_program_rate(self) -> float:
        return 1.0 - self.pair_executable_rate

    @property
    def unconditional_auto_recall(self) -> float:
        return self.pair_executable_rate * self.cond_recall

    @property
    def unconditional_stable_flag_rate(self) -> float:
        return self.invalid_program_rate + self.pair_executable_rate * self.cond_false_alert_rate


@dataclass(frozen=True)
class DirectQualitySpec:
    """Direct per-case LLM reliability & conditional accuracy parameters."""

    profile_id: str
    name: str
    valid_output_rate: float = 0.98
    cond_recall: float = 0.90
    cond_false_alert_rate: float = 0.05
    retry_rate: float = 0.02
    notes: str = ""
    source: str = SOURCE_PARAMETRIC_SAME_STACK

    def __post_init__(self) -> None:
        if not self.profile_id or not self.name:
            raise ValueError("profile_id and name must be non-empty")
        _check_prob("valid_output_rate", self.valid_output_rate)
        _check_prob("cond_recall", self.cond_recall)
        _check_prob("cond_false_alert_rate", self.cond_false_alert_rate)
        _check_prob("retry_rate", self.retry_rate)


@dataclass(frozen=True)
class OperationalCostSpec:
    """Unit human-review and missed-reopening liability costs."""

    human_review_usd_per_case: float = 10.0
    missed_reopening_usd: float = 100.0

    def __post_init__(self) -> None:
        _check_finite_nonneg("human_review_usd_per_case", self.human_review_usd_per_case)
        _check_finite_nonneg("missed_reopening_usd", self.missed_reopening_usd)


# ---------------------------------------------------------------------------
# Empirical Local C1 CPU Sandbox Microbenchmark
# ---------------------------------------------------------------------------


def generate_refund_benchmark_cases(n_cases: int, *, seed: int = 101) -> list[dict[str, Any]]:
    """Deterministically generate realistic refund-amendment queue cases."""
    n = _check_pos_int("n_cases", n_cases)
    rng = random.Random(seed)
    canonical = [
        {"is_member": True, "days_since_purchase": 35, "item_condition": "unopened", "order_amount_usd": 120},
        {"is_member": False, "days_since_purchase": 35, "item_condition": "unopened", "order_amount_usd": 120},
        {"is_member": True, "days_since_purchase": 15, "item_condition": "unopened", "order_amount_usd": 85},
    ]
    cases: list[dict[str, Any]] = []
    for idx in range(n):
        if idx < len(canonical):
            cases.append(dict(canonical[idx]))
        else:
            cases.append(
                {
                    "is_member": rng.random() < 0.65,
                    "days_since_purchase": rng.randint(1, 60),
                    "item_condition": rng.choice(("unopened", "defective", "opened_used")),
                    "order_amount_usd": rng.randint(15, 500),
                }
            )
    return cases


def benchmark_c1_sandbox(
    queue_sizes: Sequence[int] = DEFAULT_QUEUE_SIZES,
    *,
    repeats: int = 5,
    seed: int = 101,
) -> dict[str, Any]:
    """Run a genuine local C1 AST validation & isolated execution CPU microbenchmark.

    Times BOTH static AST validation (`validate`) and full isolated subprocess execution
    (`run_rule`) for old + new policy programs across `queue_sizes`, plus an explicit
    prohibited-`while` AST rejection check verifying zero silent-DENY fallback.
    """
    _check_pos_int("repeats", repeats)
    sizes = sorted({_check_pos_int("queue_size", int(n)) for n in queue_sizes})
    if not sizes:
        raise ValueError("queue_sizes must be non-empty")

    # 1 uncounted warmup pass so OS/Python binary pages are hot
    warmup_cases = generate_refund_benchmark_cases(1, seed=seed)
    validate(REFUND_OLD_RULE_SOURCE)
    validate(REFUND_NEW_RULE_SOURCE)
    run_rule(REFUND_OLD_RULE_SOURCE, warmup_cases)
    run_rule(REFUND_NEW_RULE_SOURCE, warmup_cases)

    # Measure static AST validation time for old + new
    val_samples_ms: list[float] = []
    for _ in range(max(repeats, 5)):
        t0 = time.perf_counter()
        validate(REFUND_OLD_RULE_SOURCE)
        validate(REFUND_NEW_RULE_SOURCE)
        val_samples_ms.append((time.perf_counter() - t0) * 1000.0)

    validation_p50_ms = percentile(val_samples_ms, 50.0)
    validation_p95_ms = percentile(val_samples_ms, 95.0)

    # Measure full old + new isolated C1 execution + diff for each queue size
    by_queue_size: dict[int, dict[str, Any]] = {}
    for n in sizes:
        cases = generate_refund_benchmark_cases(n, seed=seed)
        pair_samples_ms: list[float] = []
        changed_count = 0
        unchanged_count = 0
        all_ok = True
        for _ in range(repeats):
            t0 = time.perf_counter()
            old_res = run_rule(REFUND_OLD_RULE_SOURCE, cases)
            new_res = run_rule(REFUND_NEW_RULE_SOURCE, cases)
            if old_res.ok and new_res.ok and not any(old_res.case_errors) and not any(new_res.case_errors):
                changed = sum(
                    not same_output(a, b)
                    for a, b in zip(old_res.outputs, new_res.outputs, strict=True)
                )
                changed_count = changed
                unchanged_count = n - changed
            else:
                all_ok = False
            pair_samples_ms.append((time.perf_counter() - t0) * 1000.0)

        p50_ms = percentile(pair_samples_ms, 50.0)
        p95_ms = percentile(pair_samples_ms, 95.0)
        mean_ms = statistics.mean(pair_samples_ms)
        by_queue_size[n] = {
            "source": SOURCE_MEASURED_CPU_SANDBOX,
            "queue_size": n,
            "repeats": repeats,
            "pair_total_p50_ms": round(p50_ms, 4),
            "pair_total_p95_ms": round(p95_ms, 4),
            "pair_total_mean_ms": round(mean_ms, 4),
            "per_case_amortized_ms": round(p50_ms / n, 6),
            "all_ok": all_ok,
            "changed_count": changed_count,
            "unchanged_count": unchanged_count,
        }

    # Estimate fixed pair-subprocess overhead and marginal per-case execution time
    min_n, max_n = sizes[0], sizes[-1]
    t_min_ms = by_queue_size[min_n]["pair_total_p50_ms"]
    t_max_ms = by_queue_size[max_n]["pair_total_p50_ms"]
    if max_n > min_n:
        marginal_us_per_case = max(0.0, ((t_max_ms - t_min_ms) * 1000.0) / (max_n - min_n))
    else:
        marginal_us_per_case = 0.0
    spawn_pair_ms = max(0.0, t_min_ms - (min_n * marginal_us_per_case / 1000.0))

    # Empirical prohibited-AST rejection check (`while` loop -> route to human review, NEVER silent DENY)
    rej_samples_ms: list[float] = []
    inv_res = None
    inv_cases = [{"active_days": 50}]
    for _ in range(max(repeats, 5)):
        t0 = time.perf_counter()
        inv_res = run_rule(INVALID_WHILE_RULE_SOURCE, inv_cases)
        rej_samples_ms.append((time.perf_counter() - t0) * 1000.0)

    assert inv_res is not None
    invalid_check = {
        "source": SOURCE_MEASURED_CPU_SANDBOX,
        "rule_kind": "prohibited_while_loop",
        "rejected": not inv_res.ok,
        "error": inv_res.error,
        "outputs": inv_res.outputs,
        "silent_deny_fallback": any(out == "DENY" for out in inv_res.outputs),
        "routing_action": "route_affected_queue_to_human_review" if not inv_res.ok else "unexpected_accept",
        "rejection_p50_ms": round(percentile(rej_samples_ms, 50.0), 4),
        "rejection_p95_ms": round(percentile(rej_samples_ms, 95.0), 4),
    }

    return {
        "source": SOURCE_MEASURED_CPU_SANDBOX,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "seed": seed,
        "repeats": repeats,
        "validation_p50_ms": round(validation_p50_ms, 4),
        "validation_p95_ms": round(validation_p95_ms, 4),
        "validation_mean_ms": round(statistics.mean(val_samples_ms), 4),
        "spawn_pair_ms": round(spawn_pair_ms, 4),
        "marginal_us_per_case": round(marginal_us_per_case, 4),
        "by_queue_size": by_queue_size,
        "invalid_program_check": invalid_check,
    }


# ---------------------------------------------------------------------------
# Human-Workload & Invalid-Program Fallback Accounting
# ---------------------------------------------------------------------------


def compute_human_workload(
    quality: CompilerQualitySpec,
    *,
    queue_size: int,
    p_change: float,
) -> dict[str, Any]:
    """Decompose expected review-queue outcomes into 6 exact disjoint buckets.

    Guarantees:
      1. Whenever EITHER old or new program fails (`1 - pair_executable_rate`), ALL
         cases in that amendment queue are escalated to human triage (NEVER silently
         converted to DENY or KEEP).
      2. Reproduces the audited 3-seed R4 dev-hard transport illustration at N=1,000,
         p_change=5% (from `runs/20261211-glimmer-r4-s303e2-full/eval-hard-s{101,202,303}`,
         replayed in `runs/reviews/halo-dec12/evidence.json` and `REPORT.md` §4.1 & §8):
         ~30 caught changes, ~20 auto-missed changes (2.0 silent on valid + 17.7
         escalated due to invalid program), and ~351 flagged stable cases (14.5
         valid-program false alerts + 336.5 invalid-program escalations).
    """
    n = _check_pos_int("queue_size", queue_size)
    p = _check_prob("p_change", p_change)

    p_exec = quality.pair_executable_rate
    p_invalid = quality.invalid_program_rate

    exp_changed = n * p
    exp_stable = n * (1.0 - p)

    # Disjoint partition of changed cases
    tp_auto = exp_changed * p_exec * quality.cond_recall
    fn_valid = exp_changed * p_exec * (1.0 - quality.cond_recall)
    inv_changed = exp_changed * p_invalid

    # Disjoint partition of stable (unchanged) cases
    fp_valid = exp_stable * p_exec * quality.cond_false_alert_rate
    tn_auto = exp_stable * p_exec * (1.0 - quality.cond_false_alert_rate)
    inv_stable = exp_stable * p_invalid

    # Aggregates
    invalid_escalations_total = inv_changed + inv_stable  # == n * p_invalid
    auto_missed_changes = fn_valid + inv_changed          # matches B1 automated-screening missed_reopenings
    total_stable_flagged = fp_valid + inv_stable          # matches B1 unnecessary_reopenings (flagged stable)
    total_human_reviews = tp_auto + fp_valid + invalid_escalations_total
    caught_with_fallback = tp_auto + inv_changed          # humans catch changed cases in escalated invalid queues

    alert_precision_auto = (tp_auto / (tp_auto + fp_valid)) if (tp_auto + fp_valid) > 0.0 else None
    overall_review_yield = (caught_with_fallback / total_human_reviews) if total_human_reviews > 0.0 else None

    return {
        "source": SOURCE_PARAMETRIC_SAME_STACK,
        "profile_id": quality.profile_id,
        "profile_name": quality.name,
        "queue_size": n,
        "p_change": p,
        "expected_changed_cases": round(exp_changed, 4),
        "expected_unchanged_cases": round(exp_stable, 4),
        "pair_executable_rate": round(p_exec, 6),
        "invalid_program_rate": round(p_invalid, 6),
        # 6 exact disjoint buckets summing to queue_size:
        "auto_caught_changes": round(tp_auto, 4),
        "silent_missed_changes_with_fallback": round(fn_valid, 4),
        "valid_program_false_alerts": round(fp_valid, 4),
        "auto_kept_unchanged": round(tn_auto, 4),
        "invalid_program_escalated_changed": round(inv_changed, 4),
        "invalid_program_escalated_stable": round(inv_stable, 4),
        # Headline operational totals:
        "auto_missed_changes": round(auto_missed_changes, 4),
        "silent_missed_changes_without_fallback": round(auto_missed_changes, 4),
        "total_stable_cases_flagged": round(total_stable_flagged, 4),
        "invalid_program_escalations_total": round(invalid_escalations_total, 4),
        "total_human_review_cases": round(total_human_reviews, 4),
        "human_review_fraction": round(total_human_reviews / n, 6),
        "total_caught_changes_with_fallback": round(caught_with_fallback, 4),
        "auto_alert_precision_valid_programs": round(alert_precision_auto, 6) if alert_precision_auto is not None else None,
        "overall_human_review_yield": round(overall_review_yield, 6) if overall_review_yield is not None else None,
    }


# ---------------------------------------------------------------------------
# Same-Stack Compute & Latency Model (reusing policyforge.eval.economics)
# ---------------------------------------------------------------------------


def _c1_timings_for_n(c1_bench: Mapping[str, Any], n: int) -> tuple[float, float, str]:
    """Return (pair_exec_p50_s, pair_exec_p95_s, c1_timing_source) for queue size n."""
    by_n = c1_bench.get("by_queue_size", {})
    row = by_n.get(n) if isinstance(by_n, Mapping) else None
    if row is None and isinstance(by_n, Mapping):
        row = by_n.get(str(n))
    if isinstance(row, Mapping):
        return (
            float(row["pair_total_p50_ms"]) / 1000.0,
            float(row["pair_total_p95_ms"]) / 1000.0,
            SOURCE_MEASURED_CPU_SANDBOX,
        )
    spawn_s = float(c1_bench["spawn_pair_ms"]) / 1000.0
    marg_s = float(c1_bench["marginal_us_per_case"]) / 1_000_000.0
    p50_s = spawn_s + n * marg_s
    return p50_s, p50_s * 1.15, SOURCE_PARAMETRIC_SAME_STACK


def _solve_piecewise_batch_break_even(
    *,
    upfront: float,
    compile_marginal: float,
    direct_calls_per_case_eff: float,
    direct_unit_cost: float,
    stack: ServingStackSpec,
    direct_non_compute_marginal: float = 0.0,
) -> dict[str, Any]:
    """Exact break-even N* using the same `effective_batch_multiplier(calls)` as table rows.

    Solves for the smallest queue size N* >= 0 such that compile cost
    `K(N) = upfront + compile_marginal * N` is <= direct cost
    `D(N) = (k*N / stack.effective_batch_multiplier(k*N)) * direct_unit_cost + direct_non_compute_marginal * N`
    for all N >= N*, where `k = direct_calls_per_case_eff`.
    """
    k = direct_calls_per_case_eff
    steady_direct_marginal = (k * direct_unit_cost) / stack.steady_batch_multiplier + direct_non_compute_marginal
    steady_saving = steady_direct_marginal - compile_marginal

    if steady_saving <= 0.0:
        return {
            "achievable": False,
            "upfront": round(upfront, 9),
            "saving_per_case": round(steady_saving, 9),
            "exact": None,
            "min_cases_to_break_even": None,
            "min_cases_to_beat": None,
        }

    if upfront == 0.0:
        return {
            "achievable": True,
            "upfront": 0.0,
            "saving_per_case": round(steady_saving, 9),
            "exact": 0.0,
            "min_cases_to_break_even": 1,
            "min_cases_to_beat": 1,
        }

    def gap(n_val: float) -> float:
        calls = k * n_val
        direct_cost = (calls / stack.effective_batch_multiplier(calls)) * direct_unit_cost + direct_non_compute_marginal * n_val
        compile_cost = upfront + compile_marginal * n_val
        return direct_cost - compile_cost

    n_knee = float(stack.direct_batch_concurrency) / k
    if gap(n_knee) < 0.0:
        # Asymptotic crossing lies strictly in the steady-state batched region N > n_knee.
        exact = upfront / steady_saving
    else:
        n_unit = 1.0 / k
        if gap(n_unit) >= 0.0:
            # Crossing lies in the unbatched N <= 1/k region where effMult == 1.
            unbatched_saving = (k * direct_unit_cost + direct_non_compute_marginal) - compile_marginal
            exact = upfront / unbatched_saving
        else:
            # Concave strictly-crossed bracket (n_unit, n_knee]; bisect to float64 precision.
            lo, hi = n_unit, n_knee
            for _ in range(96):
                mid = 0.5 * (lo + hi)
                if gap(mid) >= 0.0:
                    hi = mid
                else:
                    lo = mid
            exact = hi

    nearest = round(exact)
    if math.isclose(exact, nearest, rel_tol=1e-12, abs_tol=1e-12):
        exact_clean = float(nearest)
        min_break_even = max(1, int(nearest))
        min_beat = max(1, int(nearest) + 1)
    else:
        exact_clean = exact
        min_break_even = max(1, int(math.ceil(exact)))
        min_beat = min_break_even

    return {
        "achievable": True,
        "upfront": round(upfront, 9),
        "saving_per_case": round(steady_saving, 9),
        "exact": round(exact_clean, 6),
        "min_cases_to_break_even": min_break_even,
        "min_cases_to_beat": min_beat,
    }


def evaluate_same_stack_compute(
    stack: ServingStackSpec,
    quality: CompilerQualitySpec,
    c1_bench: Mapping[str, Any],
    *,
    queue_sizes: Sequence[int] = DEFAULT_QUEUE_SIZES,
    direct_retry_rate: float = 0.0,
) -> dict[str, Any]:
    """Evaluate same-stack latency (p50/p95), GPU-seconds, compute USD, and compute N*."""
    _check_prob("direct_retry_rate", direct_retry_rate)

    val_p50_s = float(c1_bench["validation_p50_ms"]) / 1000.0
    val_p95_s = float(c1_bench["validation_p95_ms"]) / 1000.0
    spawn_pair_s = float(c1_bench["spawn_pair_ms"]) / 1000.0
    c1_marg_s = float(c1_bench["marginal_us_per_case"]) / 1_000_000.0

    # Upfront compile LLM work: 2 policy compiles * (1 + syntax_retry_rate) + warmup
    compile_retry_mult = 1.0 + quality.syntax_retry_rate
    compile_llm_p50_s = quality.compiles_per_amendment * compile_retry_mult * stack.compile_call_p50_s
    compile_llm_p95_s = quality.compiles_per_amendment * compile_retry_mult * stack.compile_call_p95_s
    compile_gpu_seconds = stack.warmup_seconds + compile_llm_p50_s
    compile_gpu_usd = compile_gpu_seconds * stack.gpu_usd_per_sec

    # Reuse policyforge.eval.economics profiles & pair with piecewise batch break-even
    # matching the exact effective_batch_multiplier(total_calls) used in the rows.
    steady_mult = stack.steady_batch_multiplier
    compile_profile = CompileOnceProfile(
        id=f"compile:{stack.stack_id}:{quality.profile_id}",
        name=f"{stack.model_name} Compile-Once ({quality.profile_id})",
        compile_seconds=stack.compile_call_p50_s,
        compile_usd=stack.compile_call_p50_s * stack.gpu_usd_per_sec,
        compiles_per_amendment=quality.compiles_per_amendment,
        retry_multiplier=compile_retry_mult,
        exec_seconds_per_case=c1_marg_s,
        exec_usd_per_case=c1_marg_s * stack.cpu_usd_per_sec,
        exec_concurrency=1,
        overhead_seconds=stack.warmup_seconds + val_p50_s + spawn_pair_s,
        overhead_usd=(stack.warmup_seconds * stack.gpu_usd_per_sec)
        + ((val_p50_s + spawn_pair_s) * stack.cpu_usd_per_sec),
        hardware=stack.hardware,
        source=SOURCE_PARAMETRIC_SAME_STACK,
    )
    direct_profile = DirectReasoningProfile(
        id=f"direct:{stack.stack_id}",
        name=f"{stack.model_name} Direct ({stack.direct_calls_per_case}x/case, batch={stack.direct_batch_concurrency})",
        seconds_per_case=stack.direct_call_p50_s / steady_mult,
        usd_per_case=(stack.direct_call_p50_s / steady_mult) * stack.gpu_usd_per_sec,
        calls_per_case=stack.direct_calls_per_case,
        retry_multiplier=1.0 + direct_retry_rate,
        concurrency=1,
        hardware=stack.hardware,
        source=SOURCE_PARAMETRIC_SAME_STACK,
    )
    be = compute_break_even(compile_profile, direct_profile)
    direct_calls_eff = stack.direct_calls_per_case * (1.0 + direct_retry_rate)
    be["usd"] = _solve_piecewise_batch_break_even(
        upfront=compile_profile.upfront_usd,
        compile_marginal=compile_profile.marginal_usd_per_case,
        direct_calls_per_case_eff=direct_calls_eff,
        direct_unit_cost=stack.direct_call_p50_s * stack.gpu_usd_per_sec,
        stack=stack,
    )
    be["latency"] = _solve_piecewise_batch_break_even(
        upfront=compile_profile.upfront_seconds,
        compile_marginal=compile_profile.marginal_seconds_per_case,
        direct_calls_per_case_eff=direct_calls_eff,
        direct_unit_cost=stack.direct_call_p50_s,
        stack=stack,
    )

    rows: list[dict[str, Any]] = []
    for raw_n in queue_sizes:
        n = _check_pos_int("queue_size", int(raw_n))
        c1_exec_p50_s, c1_exec_p95_s, c1_row_source = _c1_timings_for_n(c1_bench, n)

        compile_cpu_s = val_p50_s + c1_exec_p50_s
        compile_lat_p50_s = compile_gpu_seconds + compile_cpu_s
        compile_lat_p95_s = stack.warmup_seconds + compile_llm_p95_s + val_p95_s + c1_exec_p95_s
        compile_compute_usd = compile_gpu_usd + compile_cpu_s * stack.cpu_usd_per_sec

        # Direct per-case LLM on the EXACT SAME serving stack (conservative: 0 warmup penalty on direct)
        total_direct_calls = n * stack.direct_calls_per_case * (1.0 + direct_retry_rate)
        eff_mult = stack.effective_batch_multiplier(total_direct_calls)
        direct_gpu_s = (total_direct_calls / eff_mult) * stack.direct_call_p50_s
        direct_lat_p50_s = direct_gpu_s
        direct_lat_p95_s = (total_direct_calls / eff_mult) * stack.direct_call_p95_s
        direct_compute_usd = direct_gpu_s * stack.gpu_usd_per_sec

        rows.append(
            {
                "source": SOURCE_PARAMETRIC_SAME_STACK,
                "c1_exec_timing_source": c1_row_source,
                "queue_size": n,
                "compile_latency_p50_s": round(compile_lat_p50_s, 6),
                "compile_latency_p95_s": round(compile_lat_p95_s, 6),
                "compile_gpu_seconds": round(compile_gpu_seconds, 6),
                "compile_cpu_seconds": round(compile_cpu_s, 6),
                "compile_compute_usd": round(compile_compute_usd, 8),
                "direct_calls_total": round(total_direct_calls, 4),
                "direct_latency_p50_s": round(direct_lat_p50_s, 6),
                "direct_latency_p95_s": round(direct_lat_p95_s, 6),
                "direct_gpu_seconds": round(direct_gpu_s, 6),
                "direct_compute_usd": round(direct_compute_usd, 8),
                "latency_speedup_p50": round(direct_lat_p50_s / compile_lat_p50_s, 4) if compile_lat_p50_s > 0 else None,
                "gpu_seconds_ratio": round(direct_gpu_s / compile_gpu_seconds, 4) if compile_gpu_seconds > 0 else None,
                "compile_wins_latency": compile_lat_p50_s < direct_lat_p50_s,
                "compile_wins_compute_usd": compile_compute_usd < direct_compute_usd,
            }
        )

    return {
        "source": SOURCE_PARAMETRIC_SAME_STACK,
        "measured_c1_source": str(c1_bench.get("source", SOURCE_MEASURED_CPU_SANDBOX)),
        "measured_components": ["validation_p50_ms", "validation_p95_ms", "c1_exec_p50_s", "c1_exec_p95_s"],
        "extrapolated_components": [
            "compile_call_p50_s",
            "direct_call_p50_s",
            "p95_latency_multiplier",
            "gpu_seconds",
            "compute_usd",
        ],
        "stack_id": stack.stack_id,
        "model_name": stack.model_name,
        "hardware": stack.hardware,
        "direct_calls_per_case": stack.direct_calls_per_case,
        "direct_batch_concurrency": stack.direct_batch_concurrency,
        "batch_efficiency": stack.batch_efficiency,
        "compile_profile_id": quality.profile_id,
        "compile_gpu_seconds": round(compile_gpu_seconds, 6),
        "compile_upfront_usd": round(compile_profile.upfront_usd, 8),
        "direct_marginal_usd_per_case": round(direct_profile.marginal_usd_per_case, 8),
        "break_even_compute": be,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Full Operational Cost Model (Compute + Human Triage + Fallback + FN Risk)
# ---------------------------------------------------------------------------


def evaluate_operational_economics(
    stack: ServingStackSpec,
    compiler_quality: CompilerQualitySpec,
    direct_quality: DirectQualitySpec,
    c1_bench: Mapping[str, Any],
    costs: OperationalCostSpec,
    *,
    p_change: float,
    queue_sizes: Sequence[int] = DEFAULT_QUEUE_SIZES,
) -> dict[str, Any]:
    """Combine same-stack compute with honest human-review, fallback, and FN costs."""
    p = _check_prob("p_change", p_change)
    compute = evaluate_same_stack_compute(
        stack,
        compiler_quality,
        c1_bench,
        queue_sizes=queue_sizes,
        direct_retry_rate=direct_quality.retry_rate,
    )

    # Per-case non-compute operational cost for Compile-Once (with safe human fallback)
    c_exec = compiler_quality.pair_executable_rate
    c_inv = compiler_quality.invalid_program_rate
    compile_review_rate = (
        c_exec * (p * compiler_quality.cond_recall + (1.0 - p) * compiler_quality.cond_false_alert_rate)
        + c_inv
    )
    compile_silent_fn_rate = c_exec * p * (1.0 - compiler_quality.cond_recall)
    compile_cpu_marginal_usd = (float(c1_bench["marginal_us_per_case"]) / 1_000_000.0) * stack.cpu_usd_per_sec
    compile_marginal_ops_usd = (
        compile_cpu_marginal_usd
        + compile_review_rate * costs.human_review_usd_per_case
        + compile_silent_fn_rate * costs.missed_reopening_usd
    )

    # Per-case operational cost for Direct Per-Case LLM (malformed outputs also escalate to human review)
    d_valid = direct_quality.valid_output_rate
    d_inv = 1.0 - d_valid
    direct_review_rate = (
        d_valid * (p * direct_quality.cond_recall + (1.0 - p) * direct_quality.cond_false_alert_rate)
        + d_inv
    )
    direct_silent_fn_rate = d_valid * p * (1.0 - direct_quality.cond_recall)
    direct_non_compute_ops_usd = (
        direct_review_rate * costs.human_review_usd_per_case
        + direct_silent_fn_rate * costs.missed_reopening_usd
    )
    direct_compute_marginal_usd = float(compute["direct_marginal_usd_per_case"])
    direct_marginal_ops_usd = direct_compute_marginal_usd + direct_non_compute_ops_usd

    ops_break_even = _solve_piecewise_batch_break_even(
        upfront=float(compute["compile_upfront_usd"]),
        compile_marginal=compile_marginal_ops_usd,
        direct_calls_per_case_eff=stack.direct_calls_per_case * (1.0 + direct_quality.retry_rate),
        direct_unit_cost=stack.direct_call_p50_s * stack.gpu_usd_per_sec,
        stack=stack,
        direct_non_compute_marginal=direct_non_compute_ops_usd,
    )

    rows: list[dict[str, Any]] = []
    for comp_row in compute["rows"]:
        n = int(comp_row["queue_size"])
        wl = compute_human_workload(compiler_quality, queue_size=n, p_change=p)

        comp_human_usd = wl["total_human_review_cases"] * costs.human_review_usd_per_case
        comp_fn_usd = wl["silent_missed_changes_with_fallback"] * costs.missed_reopening_usd
        comp_total_usd = float(comp_row["compile_compute_usd"]) + comp_human_usd + comp_fn_usd

        dir_human_cases = n * direct_review_rate
        dir_silent_fn_cases = n * direct_silent_fn_rate
        dir_human_usd = dir_human_cases * costs.human_review_usd_per_case
        dir_fn_usd = dir_silent_fn_cases * costs.missed_reopening_usd
        dir_total_usd = float(comp_row["direct_compute_usd"]) + dir_human_usd + dir_fn_usd

        comp_resolved_cases = max(0.0, n - wl["silent_missed_changes_with_fallback"])
        dir_resolved_cases = max(0.0, n - dir_silent_fn_cases)
        comp_caught = wl["total_caught_changes_with_fallback"]
        dir_caught = n * p * (d_valid * direct_quality.cond_recall + d_inv)

        rows.append(
            {
                "source": SOURCE_PARAMETRIC_SAME_STACK,
                "queue_size": n,
                "p_change": p,
                "compile_compute_usd": comp_row["compile_compute_usd"],
                "compile_human_review_usd": round(comp_human_usd, 4),
                "compile_missed_reopening_usd": round(comp_fn_usd, 4),
                "compile_total_operational_usd": round(comp_total_usd, 4),
                "compile_human_review_cases": wl["total_human_review_cases"],
                "compile_invalid_escalations": wl["invalid_program_escalations_total"],
                "compile_silent_missed_changes": wl["silent_missed_changes_with_fallback"],
                "compile_cost_per_correctly_resolved_case_usd": (
                    round(comp_total_usd / comp_resolved_cases, 6) if comp_resolved_cases > 0 else None
                ),
                "compile_cost_per_caught_change_usd": (
                    round(comp_total_usd / comp_caught, 4) if comp_caught > 0 else None
                ),
                "direct_compute_usd": comp_row["direct_compute_usd"],
                "direct_human_review_usd": round(dir_human_usd, 4),
                "direct_missed_reopening_usd": round(dir_fn_usd, 4),
                "direct_total_operational_usd": round(dir_total_usd, 4),
                "direct_human_review_cases": round(dir_human_cases, 4),
                "direct_silent_missed_changes": round(dir_silent_fn_cases, 4),
                "direct_cost_per_correctly_resolved_case_usd": (
                    round(dir_total_usd / dir_resolved_cases, 6) if dir_resolved_cases > 0 else None
                ),
                "direct_cost_per_caught_change_usd": (
                    round(dir_total_usd / dir_caught, 4) if dir_caught > 0 else None
                ),
                "operational_usd_savings": round(dir_total_usd - comp_total_usd, 4),
                "compile_wins_operational_usd": comp_total_usd < dir_total_usd,
            }
        )

    return {
        "source": SOURCE_PARAMETRIC_SAME_STACK,
        "stack_id": stack.stack_id,
        "compiler_profile_id": compiler_quality.profile_id,
        "direct_profile_id": direct_quality.profile_id,
        "p_change": p,
        "costs": asdict(costs),
        "compile_marginal_operational_usd_per_case": round(compile_marginal_ops_usd, 6),
        "direct_marginal_operational_usd_per_case": round(direct_marginal_ops_usd, 6),
        "compute_break_even": compute["break_even_compute"],
        "operational_break_even": ops_break_even,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Default Reference Stacks & Audited Quality Profiles
# ---------------------------------------------------------------------------


def default_serving_stacks() -> dict[str, ServingStackSpec]:
    """Reference same-stack serving profiles (explicitly parametric_same_stack_model).

    Primary stacks default to `direct_batch_concurrency=64` (70% batch efficiency), matching
    the vLLM `batch_size=64` used in PolicyForge evaluation receipts. A single serial
    `direct_batch_concurrency=1` stack is included strictly as a labeled worst-case sensitivity.
    """
    return {
        "muse-glimmer-30b-h100": ServingStackSpec(
            stack_id="muse-glimmer-30b-h100",
            model_name="Muse Glimmer 30B (MoE)",
            hardware="1x H100 80GB (vLLM, batch=64)",
            decode_toks_per_sec=110.0,
            prefill_toks_per_sec=3500.0,
            gpu_hourly_usd=3.50,
            warmup_seconds=0.25,
            compile_input_tokens=1200,
            compile_output_tokens=420,
            direct_input_tokens=1100,
            direct_output_tokens=160,
            direct_calls_per_case=1,
            direct_batch_concurrency=64,
        ),
        "muse-glimmer-30b-h100-2x-calls": ServingStackSpec(
            stack_id="muse-glimmer-30b-h100-2x-calls",
            model_name="Muse Glimmer 30B (MoE, 2x Direct Calls/Case)",
            hardware="1x H100 80GB (vLLM, batch=64)",
            decode_toks_per_sec=110.0,
            prefill_toks_per_sec=3500.0,
            gpu_hourly_usd=3.50,
            warmup_seconds=0.25,
            compile_input_tokens=1200,
            compile_output_tokens=420,
            direct_input_tokens=1100,
            direct_output_tokens=160,
            direct_calls_per_case=2,
            direct_batch_concurrency=64,
        ),
        "qwen3-4b-l4": ServingStackSpec(
            stack_id="qwen3-4b-l4",
            model_name="Qwen3-4B PolicyForge LoRA",
            hardware="1x L4 24GB (vLLM, batch=64)",
            decode_toks_per_sec=75.0,
            prefill_toks_per_sec=1800.0,
            gpu_hourly_usd=0.80,
            warmup_seconds=0.20,
            compile_input_tokens=1200,
            compile_output_tokens=420,
            direct_input_tokens=1100,
            direct_output_tokens=160,
            direct_calls_per_case=1,
            direct_batch_concurrency=64,
        ),
        "ministral-8b-h100": ServingStackSpec(
            stack_id="ministral-8b-h100",
            model_name="Ministral 3 8B",
            hardware="1x H100 80GB (vLLM, batch=64)",
            decode_toks_per_sec=150.0,
            prefill_toks_per_sec=5000.0,
            gpu_hourly_usd=3.50,
            warmup_seconds=0.20,
            compile_input_tokens=1200,
            compile_output_tokens=420,
            direct_input_tokens=1100,
            direct_output_tokens=160,
            direct_calls_per_case=1,
            direct_batch_concurrency=64,
        ),
        "muse-glimmer-30b-h100-serial-b1": ServingStackSpec(
            stack_id="muse-glimmer-30b-h100-serial-b1",
            model_name="Muse Glimmer 30B (Worst-Case Serial Batch=1 Sensitivity)",
            hardware="1x H100 80GB (vLLM, serial batch=1 worst case)",
            decode_toks_per_sec=110.0,
            prefill_toks_per_sec=3500.0,
            gpu_hourly_usd=3.50,
            warmup_seconds=0.25,
            compile_input_tokens=1200,
            compile_output_tokens=420,
            direct_input_tokens=1100,
            direct_output_tokens=160,
            direct_calls_per_case=1,
            direct_batch_concurrency=1,
        ),
    }


# Audited 3-seed dev-hard source counts (144 amendments = 48 x 3 seeds: 101, 202, 303).
# Underlying per-item receipts:
#   - R4:   runs/20261211-glimmer-r4-s303e2-full/eval-hard-s{101,202,303}
#           (summarized in runs/20261211-glimmer-r4/EVAL_REPORT.md)
#   - Base: runs/20261210-glimmer-base-ext/eval-hard-s{101,202}
#           & runs/20261208-glimmer-base-hard-b6-r2/eval
# Independent replay & decomposition: runs/reviews/halo-dec12/{evidence.json,REPORT.md} (§4.1 & §8).
AUDITED_DEV_HARD_SOURCE_COUNTS: dict[str, dict[str, Any]] = {
    "glimmer-r4-dev-hard-audit": {
        "amendments_total": 144,
        "pair_executable_count": 93,
        "pair_invalid_count": 51,
        "seed_recalls": (0.6213541666666667, 0.6494791666666667, 0.5453125),
        "seed_false_alerts": (0.35572916666666665, 0.32760416666666664, 0.425),
        "recurring_while_rejects": 71,
        "recurring_missing_programs": 4,
        "total_non_executable_programs": 86,
        "source_receipts": (
            "runs/20261211-glimmer-r4-s303e2-full/eval-hard-s101",
            "runs/20261211-glimmer-r4-s303e2-full/eval-hard-s202",
            "runs/20261211-glimmer-r4-s303e2-full/eval-hard-s303",
        ),
    },
    "glimmer-base-dev-hard-audit": {
        "amendments_total": 144,
        "pair_executable_count": 66,
        "pair_invalid_count": 78,
        "seed_recalls": (0.4161458333333333, 0.3932291666666667, 0.46979166666666666),
        "seed_false_alerts": (0.5854166666666667, 0.5911458333333334, 0.5166666666666667),
        "source_receipts": (
            "runs/20261210-glimmer-base-ext/eval-hard-s101",
            "runs/20261210-glimmer-base-ext/eval-hard-s202",
            "runs/20261208-glimmer-base-hard-b6-r2/eval",
        ),
    },
}


def default_compiler_profiles() -> dict[str, CompilerQualitySpec]:
    """Audited retrospective 3-seed dev-hard profiles plus high-validity target."""
    r4_src = AUDITED_DEV_HARD_SOURCE_COUNTS["glimmer-r4-dev-hard-audit"]
    r4_exec = r4_src["pair_executable_count"] / r4_src["amendments_total"]
    r4_inv = r4_src["pair_invalid_count"] / r4_src["amendments_total"]
    r4_recall = sum(r4_src["seed_recalls"]) / len(r4_src["seed_recalls"])
    r4_stable_flag = sum(r4_src["seed_false_alerts"]) / len(r4_src["seed_false_alerts"])

    base_src = AUDITED_DEV_HARD_SOURCE_COUNTS["glimmer-base-dev-hard-audit"]
    base_exec = base_src["pair_executable_count"] / base_src["amendments_total"]
    base_inv = base_src["pair_invalid_count"] / base_src["amendments_total"]
    base_recall = sum(base_src["seed_recalls"]) / len(base_src["seed_recalls"])
    base_stable_flag = sum(base_src["seed_false_alerts"]) / len(base_src["seed_false_alerts"])

    return {
        "glimmer-r4-dev-hard-audit": CompilerQualitySpec(
            profile_id="glimmer-r4-dev-hard-audit",
            name="Muse Glimmer R4 (Audited Dev-Hard Rates, 93/144 Valid)",
            pair_executable_rate=r4_exec,
            cond_recall=r4_recall / r4_exec,
            cond_false_alert_rate=(r4_stable_flag - r4_inv) / r4_exec,
            compiles_per_amendment=2,
            syntax_retry_rate=0.0,
            notes=(
                "Derived from 3-seed dev-hard per-item receipts "
                "(runs/20261211-glimmer-r4-s303e2-full/eval-hard-s{101,202,303}, replayed in "
                "runs/reviews/halo-dec12/evidence.json): 93/144 pairs executable, 60.54% auto recall, "
                "36.94% stable flag rate (35.42% invalid-program fallback + 1.53% valid-program FP). "
                "Screening aid requiring human review, not a deployment readiness claim."
            ),
        ),
        "glimmer-base-dev-hard-audit": CompilerQualitySpec(
            profile_id="glimmer-base-dev-hard-audit",
            name="Muse Glimmer Base (Audited Dev-Hard Rates, 66/144 Valid)",
            pair_executable_rate=base_exec,
            cond_recall=base_recall / base_exec,
            cond_false_alert_rate=(base_stable_flag - base_inv) / base_exec,
            compiles_per_amendment=2,
            syntax_retry_rate=0.0,
            notes=(
                "Derived from 3-seed base dev-hard per-item receipts "
                "(runs/20261210-glimmer-base-ext/eval-hard-s{101,202} & "
                "runs/20261208-glimmer-base-hard-b6-r2/eval, replayed in "
                "runs/reviews/halo-dec12/evidence.json): 66/144 pairs executable, 42.64% auto recall, "
                "56.44% stable flag rate."
            ),
        ),
        "high-validity-target": CompilerQualitySpec(
            profile_id="high-validity-target",
            name="High-Reliability Compiler (98% Pair Valid + 15% Syntax Retry)",
            pair_executable_rate=0.98,
            cond_recall=0.94,
            cond_false_alert_rate=0.02,
            compiles_per_amendment=2,
            syntax_retry_rate=0.15,
            notes=(
                "Parametric target regime illustrating statutes-like compile validity (98%) with "
                "one optional syntax-feedback retry; demonstrates when operational ROI turns positive."
            ),
        ),
    }


def default_direct_quality() -> DirectQualitySpec:
    return DirectQualitySpec(
        profile_id="same-stack-direct-reference",
        name="Same-Stack Direct Per-Case LLM (Reference Parametric)",
        valid_output_rate=0.98,
        cond_recall=0.90,
        cond_false_alert_rate=0.05,
        retry_rate=0.02,
        notes="Parametric same-stack direct baseline for operational cost comparison.",
    )


# ---------------------------------------------------------------------------
# Full Report Builder & Markdown Renderer
# ---------------------------------------------------------------------------


def build_full_queue_economics_report(
    *,
    queue_sizes: Sequence[int] = DEFAULT_QUEUE_SIZES,
    base_rates: Sequence[float] = DEFAULT_CHANGE_BASE_RATES,
    repeats: int = 5,
    seed: int = 101,
    costs: OperationalCostSpec | None = None,
) -> dict[str, Any]:
    """Run real C1 CPU sandbox timings and generate the full same-stack economics report."""
    cost_spec = costs or OperationalCostSpec()
    c1_bench = benchmark_c1_sandbox(queue_sizes=queue_sizes, repeats=repeats, seed=seed)

    stacks = default_serving_stacks()
    compilers = default_compiler_profiles()
    direct_q = default_direct_quality()

    # Same-stack compute comparisons across all reference stacks (using R4 & high-validity retry)
    same_stack_compute: list[dict[str, Any]] = []
    for stack in stacks.values():
        same_stack_compute.append(
            evaluate_same_stack_compute(
                stack,
                compilers["glimmer-r4-dev-hard-audit"],
                c1_bench,
                queue_sizes=queue_sizes,
                direct_retry_rate=direct_q.retry_rate,
            )
        )
        same_stack_compute.append(
            evaluate_same_stack_compute(
                stack,
                compilers["high-validity-target"],
                c1_bench,
                queue_sizes=queue_sizes,
                direct_retry_rate=direct_q.retry_rate,
            )
        )

    # Human workload per 1,000 decisions across all base rates & compiler profiles
    human_workload_per_1k: list[dict[str, Any]] = []
    for prof in compilers.values():
        for p in base_rates:
            human_workload_per_1k.append(compute_human_workload(prof, queue_size=1000, p_change=p))

    # Full operational economics (compute + human triage + fallback + FN risk) on primary stack
    primary_stack = stacks["muse-glimmer-30b-h100"]
    operational_comparisons: list[dict[str, Any]] = []
    for prof in compilers.values():
        for p in base_rates:
            operational_comparisons.append(
                evaluate_operational_economics(
                    primary_stack,
                    prof,
                    direct_q,
                    c1_bench,
                    cost_spec,
                    p_change=p,
                    queue_sizes=queue_sizes,
                )
            )

    return {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance_contract": {
            "measured_cpu_sandbox": (
                "Empirically timed on local CPU via policyforge.rules.validate and isolated "
                "policyforge.rules.run_rule subprocesses."
            ),
            "parametric_same_stack_model": (
                "Analytical model charging compile-once and direct per-case LLM on the EXACT SAME "
                "serving stack (tok/s, GPU $/hr, warmup, syntax retries, invalid-program human fallback)."
            ),
        },
        "queue_sizes": [int(n) for n in queue_sizes],
        "base_rates": [float(p) for p in base_rates],
        "operational_cost_assumptions": asdict(cost_spec),
        "measured_cpu_sandbox": c1_bench,
        "same_stack_model": {
            "source": SOURCE_PARAMETRIC_SAME_STACK,
            "serving_stacks": [asdict(s) for s in stacks.values()],
            "compiler_profiles": [asdict(c) for c in compilers.values()],
            "direct_quality_reference": asdict(direct_q),
            "compute_comparisons": same_stack_compute,
            "human_workload_per_1000": human_workload_per_1k,
            "operational_comparisons": operational_comparisons,
        },
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render clean, publication-grade Markdown tables with explicit provenance tags."""
    c1 = report["measured_cpu_sandbox"]
    model = report["same_stack_model"]
    costs = report["operational_cost_assumptions"]

    lines: list[str] = [
        "# PolicyForge Operational Review-Queue Economics Benchmark",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Schema:** `{report['schema']}`",
        f"- **Platform:** `{c1['platform']}` · Python `{c1['python']}` · Seed `{c1['seed']}` · Repeats `{c1['repeats']}`",
        "",
        "> **Provenance Boundary:**",
        "> - `measured_cpu_sandbox`: Real local CPU timings of `policyforge.rules.validate` + isolated `run_rule` subprocesses.",
        "> - `parametric_same_stack_model`: Same-stack LLM latency/GPU-second/human-workload calculations (never comparing remote API latency to amortized local instructions).",
        "",
        "## 1. Measured Local C1 CPU Sandbox Timings (`source: measured_cpu_sandbox`)",
        "",
        f"- Static AST validation (old + new): **p50 = {c1['validation_p50_ms']:.3f} ms**, p95 = {c1['validation_p95_ms']:.3f} ms",
        f"- Estimated pair subprocess spawn overhead: **{c1['spawn_pair_ms']:.2f} ms** · marginal execution: **{c1['marginal_us_per_case']:.2f} µs/case**",
        f"- Invalid-program AST check (`while` loop): rejected=`{c1['invalid_program_check']['rejected']}`, "
        f"silent_deny_fallback=`{c1['invalid_program_check']['silent_deny_fallback']}`, "
        f"error=`{c1['invalid_program_check']['error']}` (p50 = {c1['invalid_program_check']['rejection_p50_ms']:.3f} ms)",
        "",
        "| Queue Size N | Old+New C1 p50 (ms) | Old+New C1 p95 (ms) | Amortized ms/case | Changed / Unchanged | Source |",
        "|---:|---:|---:|---:|---:|---|",
    ]

    for n in report["queue_sizes"]:
        row = c1["by_queue_size"].get(n) or c1["by_queue_size"].get(str(n))
        if row:
            lines.append(
                f"| {n:,} | {row['pair_total_p50_ms']:.3f} | {row['pair_total_p95_ms']:.3f} | "
                f"{row['per_case_amortized_ms']:.5f} | {row['changed_count']} / {row['unchanged_count']} | "
                f"`{row['source']}` |"
            )

    lines.extend(
        [
            "",
            "## 2. Same-Stack Compute & Break-Even Queue Size `N*` (`source: parametric_same_stack_model`)",
            "",
            "Primary stacks model realistic batched vLLM direct serving (`direct_batch_concurrency=64`, 70% efficiency, matching our eval `batch_size=64`); `*-serial-b1` is included strictly as a worst-case unbatched sensitivity row.",
            "",
            "| Serving Stack | Compiler Profile | Direct Calls/Case | Direct Batch | Compile GPU-s | Compute USD N* | Latency N* | Speedup @ N=100 | Speedup @ N=1,000 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for comp in model["compute_comparisons"]:
        by_n = {r["queue_size"]: r for r in comp["rows"]}
        sp100 = f"{by_n[100]['latency_speedup_p50']:.1f}×" if 100 in by_n and by_n[100]["latency_speedup_p50"] else "—"
        sp1k = f"{by_n[1000]['latency_speedup_p50']:.1f}×" if 1000 in by_n and by_n[1000]["latency_speedup_p50"] else "—"
        be_usd = comp["break_even_compute"]["usd"]["min_cases_to_break_even"]
        be_lat = comp["break_even_compute"]["latency"]["min_cases_to_break_even"]
        b_conc = comp.get("direct_batch_concurrency", 1)
        lines.append(
            f"| {comp['stack_id']} | {comp['compile_profile_id']} | {comp['direct_calls_per_case']}× | "
            f"{b_conc} | {comp['compile_gpu_seconds']:.2f}s | {be_usd} | {be_lat} | {sp100} | {sp1k} |"
        )

    lines.extend(
        [
            "",
            "## 3. Human-Review Workload & Invalid-Program Escalations per 1,000 Decisions (`source: parametric_same_stack_model`)",
            "",
            "Whenever either old or new program fails C1 validation/execution, the **entire affected queue is routed to human triage** (never silently converted to `DENY`).",
            "",
            "| Profile | Base Rate `p_change` | Auto-Caught Changes | Silent Misses (Valid) | Invalid Escalations (Changed + Stable) | Valid False Alerts | Total Stable Flagged | Total Human Reviews / 1k |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for wl in model["human_workload_per_1000"]:
        inv_str = (
            f"{wl['invalid_program_escalations_total']:.1f} "
            f"({wl['invalid_program_escalated_changed']:.1f} + {wl['invalid_program_escalated_stable']:.1f})"
        )
        lines.append(
            f"| {wl['profile_id']} | {wl['p_change'] * 100:.0f}% | {wl['auto_caught_changes']:.1f} / {wl['expected_changed_cases']:.0f} | "
            f"{wl['silent_missed_changes_with_fallback']:.1f} | {inv_str} | {wl['valid_program_false_alerts']:.1f} | "
            f"{wl['total_stable_cases_flagged']:.1f} | {wl['total_human_review_cases']:.1f} |"
        )

    lines.extend(
        [
            "",
            f"## 4. Full Operational Cost & Operational Break-Even `N*_ops` (Human Review = `${costs['human_review_usd_per_case']:.2f}`/case, Missed Reopening `C_FN` = `${costs['missed_reopening_usd']:.2f}`)",
            "",
            "_Note: Direct per-case quality (`98%` valid / `90%` recall / `5%` FPR) is a parametric reference assumption (`parametric_same_stack_model`); the `Unachievable` verdict for R4 depends on that baseline assumption._",
            "",
            "| Profile | Base Rate | Compute N* | Operational N*_ops | Compile Total @ 1k | Direct Total @ 1k | Cost / Caught Change (Compile) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for ops in model["operational_comparisons"]:
        by_n = {r["queue_size"]: r for r in ops["rows"]}
        row_ref = by_n.get(1000) or ops["rows"][-1]
        be_c = ops["compute_break_even"]["usd"]["min_cases_to_break_even"]
        be_o = (
            str(ops["operational_break_even"]["min_cases_to_break_even"])
            if ops["operational_break_even"]["achievable"]
            else "Unachievable (human fallback dominates)"
        )
        c_caught = (
            f"${row_ref['compile_cost_per_caught_change_usd']:.2f}"
            if row_ref["compile_cost_per_caught_change_usd"] is not None
            else "—"
        )
        lines.append(
            f"| {ops['compiler_profile_id']} | {ops['p_change'] * 100:.0f}% | {be_c} | {be_o} | "
            f"${row_ref['compile_total_operational_usd']:,.2f} | ${row_ref['direct_total_operational_usd']:,.2f} | {c_caught} |"
        )

    lines.append("")
    return "\n".join(lines)
