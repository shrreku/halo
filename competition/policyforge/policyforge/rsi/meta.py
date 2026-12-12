"""Meta-RSI Engine: the loop that improves the RSI loop itself.

Three stdlib-only pieces (no torch / numpy):

- **RSI cycle telemetry ledger** (``rsi_cycles.jsonl``): one validated record per Wake -> Dream -> Promote
  cycle with Wake bucket fractions, Dream rescue / surgical-pair / NLL telemetry, the Dream-to-Wake
  conversion rate, train vs OOD deltas, guardrail deltas and eval seeds. Derived Meta-KPIs
  (``ood_generalization_ratio``, ``cu_per_ood_pp``, ``usd_per_ood_pp``, ``promoted``, ``promotion_blockers``)
  are computed here, never trusted from input, and must be finite.
  Hygiene (secret tokens, personal paths, credential keys, finite numbers) reuses ``policyforge.rsi.sim`` and
  runs before any check whose message could name a field; messages never echo raw values or unsafe keys.
- **Meta-controller** (``diagnose_rsi_loop``): reads the cycle trajectory plus SIM memory and emits alarms
  with concrete changes to the loop (halt and soup, retire mastered prompts, route budget to native-voice
  Dream, structural-repair fast path, replay anchors) and the next operator to run. Thresholds compare raw,
  unrounded metrics.
- **2-turn execution-guided Dream repair** helpers: a firewall-checked Turn-2 repair prompt built from
  Turn-1's C1 counterexamples and sandbox AST faults (a real all-suite ``Firewall`` and explicit train
  provenance are mandatory), a candidate selector that re-executes C1 and re-checks bare-code hygiene on the
  exact reply, and a train-only ``while_loop`` target filter with exact AST line annotations.

Selection vs report-only (``docs/writeup/preregistered-gates.md``): ``ood_delta`` holds ONLY the internal
selection suites (``dev``, ``screen_v2``, ``real_statutes``). Locked report-only suites (``dev_hard``,
``fresh_ecfr``, ``policycompiler``, ``deonticbench``) go in ``report_only_delta``, are displayed tagged
``[report-only]``, and never enter any KPI, promotion or controller decision.

Deltas are fractions (``0.01`` = +1.0pp).
"""

from __future__ import annotations

import ast
import difflib
import fcntl
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Iterable

from policyforge.data_factory.partner_pipeline import validate_strict_20_firewall
from policyforge.data_factory.sources import Firewall, FirewallError, check_firewall
from policyforge.eval.b1 import admissible, exact_value
from policyforge.eval.compile import extract_program
from policyforge.rsi.harvester import classify_failure_reply
from policyforge.rsi.sim import (
    SIM_SCHEMA_VERSION,
    VALID_SCOPES,
    VALID_TRACKS,
    SIMValidationError,
    _check_finite_numbers,
    _check_secret_strings,
    _check_structured_credentials,
    _safe_key,
    append_sim,
    load_sim,
    next_sim_id,
    utc_now_iso,
    validate_entry as validate_sim_entry,
)
from policyforge.rules import run_rule
from policyforge.rules.sandbox import RuleError, validate as validate_sandbox_ast

META_SCHEMA_VERSION = "policyforge-rsi-meta-v1"
# Pre-registered internal selection suites: the only splits that may steer promotion or the controller.
SELECTION_OOD_SPLITS: tuple[str, ...] = ("dev", "screen_v2", "real_statutes")
# Locked report-only headline suites: logged for honest reporting, never used for selection.
REPORT_ONLY_SPLITS: tuple[str, ...] = ("dev_hard", "fresh_ecfr", "policycompiler", "deonticbench")
# Splits strictly barred from selection/gating decisions (eval-boundary firewall).
FORBIDDEN_SELECTION_SPLITS: frozenset[str] = frozenset({
    "deonticbench",
    "deonticbench_hard",
    "policycompiler",
    "heldout",
})
_FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = ("deonticbench", "policycompiler", "heldout", "held_out")

# Promotion gate (all must hold).
PROMOTE_MIN_B6_DELTA = -0.02
PROMOTE_MIN_REAL_STATUTES_DELTA = -0.015
PROMOTE_MAX_CAP_REGRESSION = 0.01
PROMOTE_MIN_DISTINCT_SEEDS = 2
PROMOTE_MIN_TRAIN_SEEDS = 2
B6_COMPLETE_ITEM_COUNT = 442

VALID_ARM_TYPES: frozenset[str] = frozenset({"adaptive_rsi", "fixed_control", "ablation"})
VALID_OUTCOME_CLASSES: frozenset[str] = frozenset({
    "incomplete",
    "inconclusive",
    "harmful",
    "promising_1seed",
    "replicated_promoted",
})
_COMPUTE_BUDGET_KEYS: tuple[str, ...] = ("fresh_generations", "verifier_calls", "tokens", "optimizer_steps")
_INCOMPLETE_BLOCKERS: frozenset[str] = frozenset({
    "missing_run_dir",
    "engine_mismatch",
    "missing_paired_stats",
    "b6_unmeasured",
    "parent_b6_incomplete",
    "candidate_b6_incomplete",
    "missing_per_seed_ood",
    "per_seed_ood_disagrees_with_ood_macro",
    "eval_boundary_violation",
})
_RENORMALIZABLE_BLOCKERS: frozenset[str] = frozenset({
    "missing_run_dir",
    "engine_mismatch",
    "missing_paired_stats",
    "statistical_noise",
    "b6_unmeasured",
    "parent_b6_incomplete",
    "candidate_b6_incomplete",
    "significant_split_loss",
    "single_train_seed",
    "confounded_ablation",
    "eval_boundary_violation",
})

# Meta-controller thresholds.
OVERFIT_MIN_TRAIN_DELTA = 0.05
OVERFIT_MAX_OOD_DELTA = 0.005
OVERFIT_MIN_RATIO = 0.20
RATIO_MIN_TRAIN_DELTA = 0.01
WAKE_SATURATION_FRAC = 0.50
WAKE_STARVATION_FRAC = 0.35
DREAM_MIN_SURGICAL_YIELD = 0.25
DREAM_MIN_RESCUE_RATE = 0.50
B6_FORGETTING_DELTA = -0.015
STRUCTURAL_TRAP_THRESHOLDS: dict[str, float] = {"while_loop": 0.15, "unclosed_fence": 0.15, "no_program": 0.10}

# Surgical pair gate, matching scripts/smpo_gates.py audit defaults.
SURGICAL_MIN_CHAR_SIM = 0.70
SURGICAL_MAX_CHANGED_LINES = 20

_TOL = 1e-6

_REQUIRED_STR = ("cycle_id", "track", "parent_checkpoint", "candidate_checkpoint", "operator_used")
_REQUIRED_WAKE = ("wake_mastered_frac", "wake_frontier_frac", "wake_zero_frac")
_REQUIRED_DELTA = ("train_delta", "b6_min_delta", "cap_regression")
_OPTIONAL_UNIT = (
    "dream_surgical_pair_yield",
    "dream_to_wake_conversion_rate",
    "pass_at_1",
    "any_pass_at_k",
    "selectable_pass_at_k",
)
_OPTIONAL_NUM = ("dream_nll_before", "dream_nll_after", "dream_mean_tokens")
_DERIVED = (
    "dream_rescue_rate",
    "dream_nll_delta",
    "ood_macro_delta",
    "ood_generalization_ratio",
    "cu_per_ood_pp",
    "usd_per_ood_pp",
    "promoted",
    "promotion_blockers",
    "outcome_class",
)
_OPTIONAL_OTHER = (
    "schema_version",
    "recorded_at",
    "real_statutes_delta",
    "report_only_delta",
    "per_seed_ood",
    "paired_stats",
    "eval_engine",
    "baseline_engine",
    "changed_axes",
    "baseline_reset",
    "parent_b6_complete",
    "parent_b6_items",
    "b6_items_evaluated",
    "selection_splits",
    "gate_splits",
    "train_seeds",
    "parent_id",
    "experiment_question",
    "arm_type",
    "compute_budget",
    "newly_solved_count",
    "lost_solved_count",
    "retained_solved_count",
    "dream_attempted",
    "dream_rescued",
    "notes",
    "failure_taxonomy",
    "dream_task_keys",
    "sim_refs",
    "run_dir",
    "scope",
    "guard_ref",
)
_REQUIRED_ALL = (*_REQUIRED_STR, "cost", "wake_total", *_REQUIRED_WAKE, *_REQUIRED_DELTA, "ood_delta", "eval_seeds")
_ALLOWED_FIELDS = frozenset((*_REQUIRED_ALL, *_OPTIONAL_UNIT, *_OPTIONAL_NUM, *_DERIVED, *_OPTIONAL_OTHER))

# Keys that carry data provenance. Any of them, at any depth, must say exactly "train".
_PROVENANCE_KEYS = frozenset({"split", "amendment_split", "source_split", "eval_split", "task_split",
                              "data_split", "dataset_split"})


class MetaValidationError(SIMValidationError):
    """Raised when an RSI cycle record fails schema, numerical, hygiene, or uniqueness checks."""


# ---------------------------------------------------------------- generic helpers


def _is_sequence(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def _to_plain(obj: Any) -> Any:
    """Mapping -> dict and non-string Sequence -> list, recursively (UserDict/tuple become JSON-safe)."""
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if _is_sequence(obj):
        return [_to_plain(v) for v in obj]
    return obj


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _kind(value: Any) -> str:
    """Describe a rejected value without echoing it (it may carry a secret)."""
    return type(value).__name__


def _require_train_tree(obj: Any, context: str) -> None:
    """Every provenance key at any depth of nested Mappings/Sequences must be exactly ``"train"``."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, str) and key.strip().lower() in _PROVENANCE_KEYS and value != "train":
                shown = _safe_key(value.replace("-", "_")) if isinstance(value, str) else _kind(value)
                raise ValueError(f"eval-boundary violation: {context} declares non-train {_safe_key(key)}={shown}")
            _require_train_tree(value, context)
    elif _is_sequence(obj):
        for item in obj:
            _require_train_tree(item, context)


def _require_train(row: Any, context: str) -> None:
    """A row must be a Mapping with explicit ``split == "train"`` and train-only nested provenance."""
    if not isinstance(row, Mapping):
        raise ValueError(f"eval-boundary violation: {context} is not a provenance-bearing row")
    if row.get("split") is None:
        raise ValueError(f"eval-boundary violation: {context} has no split; train-only rows are accepted")
    _require_train_tree(row, context)


def _int_field(row: Mapping[str, Any], name: str, context: str) -> int:
    value = row.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context}: {name} must be a non-negative integer, got {_kind(value)}")
    return value


# ---------------------------------------------------------------- validation helpers


def _num(rec: Mapping[str, Any], name: str) -> float:
    value = rec.get(name)
    if not _is_number(value) or not math.isfinite(value):
        raise MetaValidationError(f"{name} must be a finite number, got {_kind(value)}")
    return float(value)


def _delta(value: Any, name: str) -> float:
    if not _is_number(value) or not math.isfinite(value):
        raise MetaValidationError(f"{name} must be a finite number, got {_kind(value)}")
    if not -1.0 <= value <= 1.0:
        raise MetaValidationError(f"{name} must be a fraction in [-1, 1] (0.01 = +1pp)")
    return float(value)


def _unit(rec: Mapping[str, Any], name: str, *, optional: bool = False) -> float | None:
    if optional and rec.get(name) is None:
        return None
    value = _num(rec, name)
    if not 0.0 <= value <= 1.0:
        raise MetaValidationError(f"{name} must lie in [0, 1], got {value!r}")
    return value


def _count(rec: Mapping[str, Any], name: str, default: int | None = None) -> int:
    value = rec.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MetaValidationError(f"{name} must be a non-negative integer, got {_kind(value)}")
    return value


def _hygiene(rec: Mapping[str, Any]) -> None:
    """Secrets and personal paths first, then credential keys, then finiteness (redacted paths, no values)."""
    try:
        _check_secret_strings(rec, "RSI cycle")
        _check_structured_credentials(rec)
        _check_finite_numbers(rec)
    except MetaValidationError:
        raise
    except SIMValidationError as exc:
        raise MetaValidationError(str(exc).replace("SIM entry", "RSI cycle")) from None


def _seeds(rec: Mapping[str, Any], name: str = "eval_seeds") -> list[int]:
    seeds = rec.get(name)
    if not isinstance(seeds, list) or not seeds:
        raise MetaValidationError(f"{name} must be a non-empty list of integer seeds, got {_kind(seeds)}")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise MetaValidationError(f"{name} entries must be integer seeds, got {_kind(seed)}")
    if len(set(seeds)) != len(seeds):
        raise MetaValidationError(f"{name} must be distinct (Rule 7)")
    return list(seeds)


def _is_forbidden_selection_split(split: Any) -> bool:
    if not isinstance(split, str):
        return False
    norm = split.strip().lower().replace("-", "_")
    if norm in FORBIDDEN_SELECTION_SPLITS:
        return True
    return any(tok in norm for tok in _FORBIDDEN_SPLIT_TOKENS)


def _has_eval_boundary_violation(rec: Mapping[str, Any]) -> bool:
    for mapping_key in ("ood_delta", "paired_stats"):
        mapping = rec.get(mapping_key)
        if isinstance(mapping, Mapping):
            if any(_is_forbidden_selection_split(k) for k in mapping):
                return True
    for list_key in ("selection_splits", "gate_splits"):
        items = rec.get(list_key)
        if isinstance(items, str):
            if _is_forbidden_selection_split(items):
                return True
        elif _is_sequence(items):
            if any(_is_forbidden_selection_split(item) for item in items):
                return True
    return False


def _validate_compute_budget(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) - set(_COMPUTE_BUDGET_KEYS):
        raise MetaValidationError(f"compute_budget must be a dict with only {list(_COMPUTE_BUDGET_KEYS)}")
    clean: dict[str, int] = {}
    for key in _COMPUTE_BUDGET_KEYS:
        raw = value.get(key, 0)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise MetaValidationError(f"compute_budget.{key} must be a non-negative integer, got {_kind(raw)}")
        clean[key] = raw
    return clean


def _split_deltas(value: Any, name: str, allowed: tuple[str, ...], *, required: bool) -> dict[str, float]:
    if not isinstance(value, Mapping) or (required and not value):
        raise MetaValidationError(f"{name} must be a{' non-empty' if required else ''} dict over {allowed}")
    report_only = sorted(k for k in value if k in REPORT_ONLY_SPLITS and k not in allowed)
    if report_only:
        raise MetaValidationError(f"{name} must not contain report-only split(s) {report_only}; "
                                  "record them in report_only_delta (never used for selection)")
    if any(k not in allowed for k in value):
        raise MetaValidationError(f"{name} accepts only the splits {allowed}")
    return {split: _delta(value[split], f"{name}.{split}") for split in allowed if split in value}


def _per_seed(value: Any, seeds: list[int]) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise MetaValidationError("per_seed_ood must be a dict of eval seed -> selection OOD macro delta")
    out: dict[str, float] = {}
    for key, val in value.items():
        if isinstance(key, bool):
            raise MetaValidationError("per_seed_ood keys must be integer eval seeds")
        if isinstance(key, int):
            canon = str(key)
        elif isinstance(key, str) and re.fullmatch(r"-?(?:0|[1-9]\d*)", key):
            canon = key
        else:
            raise MetaValidationError("per_seed_ood keys must be canonical integer eval seeds (no leading zeros)")
        if canon in out:
            raise MetaValidationError("duplicate eval seed key in per_seed_ood")
        out[canon] = _delta(val, "per_seed_ood value")
    if set(out) != {str(s) for s in seeds}:
        raise MetaValidationError("per_seed_ood keys must cover exactly the eval_seeds (one entry per seed)")
    return {str(s): out[str(s)] for s in seeds}


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _same(a: Any, b: Any) -> bool:
    """Input-vs-computed agreement: exact type for bools/None/containers, tolerance only between numbers."""
    if _is_number(a) and _is_number(b):
        return math.isclose(float(a), float(b), abs_tol=_TOL)
    return type(a) is type(b) and a == b


def _raw_kpis(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Unrounded KPIs from a shape-checked record. Controller thresholds compare these, not the stored values."""
    ood = rec["ood_delta"]
    ood_macro = math.fsum(float(v) for v in ood.values()) / len(ood)
    train = float(rec["train_delta"])
    ratio = ood_macro / train if train > RATIO_MIN_TRAIN_DELTA else None
    attempted = int(rec.get("dream_attempted") or 0)
    rescue_rate = int(rec.get("dream_rescued") or 0) / attempted if attempted else None
    before, after = rec.get("dream_nll_before"), rec.get("dream_nll_after")
    nll_delta = float(after) - float(before) if before is not None and after is not None else None
    return {
        "ood_macro_delta": ood_macro,
        "ood_generalization_ratio": ratio,
        "dream_rescue_rate": rescue_rate,
        "dream_nll_delta": nll_delta,
    }


def exact_paired_sign_test(wins: int, losses: int, ties: int = 0) -> dict[str, Any]:
    """Exact two-sided binomial sign test over discordant pairs (pure stdlib, overflow-safe)."""
    for label, val in (("wins", wins), ("losses", losses), ("ties", ties)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise MetaValidationError(f"paired_stats.{label} must be a non-negative integer, got {_kind(val)}")
    n = wins + losses
    if n == 0:
        p_val = 1.0
    else:
        k = min(wins, losses)
        if n <= 1000:
            tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
        else:
            log2 = math.log(2.0)
            log_terms = [
                math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * log2
                for i in range(k + 1)
            ]
            m = max(log_terms)
            tail = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
        p_val = min(1.0, 2.0 * tail)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n_discordant": n,
        "p_value": round(p_val, 12),
        "significant": bool(wins > losses and p_val < 0.05),
    }


def _validate_paired_stats(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise MetaValidationError("paired_stats must be a dict mapping selection split -> {wins, losses, ties}")
    out: dict[str, dict[str, Any]] = {}
    for split, stats in value.items():
        if split not in SELECTION_OOD_SPLITS:
            raise MetaValidationError(f"paired_stats accepts only selection splits {SELECTION_OOD_SPLITS}")
        if not isinstance(stats, Mapping):
            raise MetaValidationError(f"paired_stats.{split} must be a mapping")
        computed = exact_paired_sign_test(
            stats.get("wins"),  # type: ignore[arg-type]
            stats.get("losses"),  # type: ignore[arg-type]
            stats.get("ties", 0),  # type: ignore[arg-type]
        )
        if "p_value" in stats and stats["p_value"] is not None:
            given_p = _num(stats, "p_value")
            if not math.isclose(given_p, computed["p_value"], abs_tol=1e-4):
                raise MetaValidationError(
                    f"paired_stats.{split}.p_value disagrees with exact binomial sign test ({computed['p_value']})"
                )
        out[split] = computed
    return out


def _git_common_repo_root(repo_root: Path) -> Path | None:
    """Resolve the shared main repository root when running inside a git worktree."""
    dot_git = repo_root / ".git"
    if not dot_git.is_file():
        return None
    try:
        raw = dot_git.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw.startswith("gitdir:"):
        return None
    gitdir = Path(raw.split(":", 1)[1].strip())
    if not gitdir.is_absolute():
        gitdir = (repo_root / gitdir).resolve()
    # Standard worktree gitdir is <main_repo>/.git/worktrees/<name>.
    if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        return gitdir.parent.parent.parent
    return None


def _run_dir_exists(run_dir: str) -> bool:
    p = Path(run_dir)
    if p.is_dir():
        return True
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / p).is_dir():
        return True
    common_root = _git_common_repo_root(repo_root)
    return common_root is not None and (common_root / p).is_dir()


def compute_meta_kpis(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Derived Meta-KPIs and single authoritative promotion gate for one cycle record.

    Raises when any derived numeric KPI is not finite. Missing evidence, engine mismatch,
    missing/non-significant paired stats, incomplete parent B6, confounded multi-axis ablations,
    or eval-boundary violations ALWAYS block promotion (``promoted=False``).
    """
    raw = _raw_kpis(rec)
    ood_macro = raw["ood_macro_delta"]
    ratio = raw["ood_generalization_ratio"]
    rescue_rate = raw["dream_rescue_rate"]
    nll_delta = raw["dream_nll_delta"]
    cu, usd = float(rec["cost"]["cu"]), float(rec["cost"]["usd"])
    if ood_macro > 0:
        # A paid run with no CU logged has no honest CU/pp: report USD/pp instead of a fake 0.
        cu_per_pp = None if (cu == 0 and usd > 0) else cu / (ood_macro * 100.0)
        usd_per_pp = usd / (ood_macro * 100.0)
    else:
        cu_per_pp = usd_per_pp = None

    blockers: list[str] = []
    if not ood_macro > 0:
        blockers.append("ood_macro_not_positive")

    parent_b6_complete = rec.get("parent_b6_complete")
    parent_b6_items = rec.get("parent_b6_items")
    cand_b6_items = rec.get("b6_items_evaluated")
    parent_b6_bad = (
        parent_b6_complete is False
        or (parent_b6_items is not None and not isinstance(parent_b6_items, bool) and int(parent_b6_items) < B6_COMPLETE_ITEM_COUNT)
    )
    cand_b6_bad = (
        cand_b6_items is not None
        and not isinstance(cand_b6_items, bool)
        and int(cand_b6_items) < B6_COMPLETE_ITEM_COUNT
    )
    parent_b6_verified = (
        (parent_b6_items is not None and not isinstance(parent_b6_items, bool) and int(parent_b6_items) >= B6_COMPLETE_ITEM_COUNT)
        or parent_b6_complete is True
    )
    cand_b6_verified = (
        cand_b6_items is not None
        and not isinstance(cand_b6_items, bool)
        and int(cand_b6_items) >= B6_COMPLETE_ITEM_COUNT
    )
    if parent_b6_bad:
        blockers.append("parent_b6_incomplete")
    elif cand_b6_bad:
        blockers.append("candidate_b6_incomplete")
    elif rec["b6_min_delta"] is None or not (parent_b6_verified and cand_b6_verified):
        blockers.append("b6_unmeasured")
    elif float(rec["b6_min_delta"]) < PROMOTE_MIN_B6_DELTA:
        blockers.append("b6_retention")

    if float(rec["real_statutes_delta"]) < PROMOTE_MIN_REAL_STATUTES_DELTA:
        blockers.append("real_statutes_regression")
    if float(rec["cap_regression"]) > PROMOTE_MAX_CAP_REGRESSION:
        blockers.append("cap_regression")
    if len(set(rec["eval_seeds"])) < PROMOTE_MIN_DISTINCT_SEEDS:
        blockers.append("single_eval_seed")
    train_seeds = rec.get("train_seeds")
    if not train_seeds or len(set(train_seeds)) < PROMOTE_MIN_TRAIN_SEEDS:
        blockers.append("single_train_seed")
    per_seed = rec.get("per_seed_ood")
    if per_seed is None:
        blockers.append("missing_per_seed_ood")
    else:
        per_seed_mean = math.fsum(per_seed.values()) / len(per_seed)
        if not per_seed_mean > 0:
            blockers.append("per_seed_ood_not_positive")
        if not math.isclose(per_seed_mean, ood_macro, abs_tol=1e-3):
            blockers.append("per_seed_ood_disagrees_with_ood_macro")

    # Missing or blank run_dir (including None) is always a hold.
    run_dir = rec.get("run_dir")
    if not isinstance(run_dir, str) or not run_dir.strip() or not _run_dir_exists(run_dir):
        blockers.append("missing_run_dir")

    # Matched inference engine is required for promotion.
    eval_eng = rec.get("eval_engine")
    base_eng = rec.get("baseline_engine")
    if (
        not isinstance(eval_eng, str)
        or not eval_eng.strip()
        or not isinstance(base_eng, str)
        or not base_eng.strip()
        or eval_eng.strip().lower() != base_eng.strip().lower()
    ):
        blockers.append("engine_mismatch")

    # Complete and significant paired binomial statistics are required for promotion.
    pstats = rec.get("paired_stats")
    any_sig_win = False
    any_sig_loss = False
    if not isinstance(pstats, Mapping) or not pstats:
        blockers.append("missing_paired_stats")
    else:
        expected_splits = {k for k in rec["ood_delta"] if k in SELECTION_OOD_SPLITS}
        if not expected_splits.issubset(set(pstats)):
            blockers.append("missing_paired_stats")
        for s in pstats.values():
            if not isinstance(s, Mapping):
                continue
            if "significant" in s and "p_value" in s and "wins" in s and "losses" in s:
                wins, losses, p_val = int(s["wins"]), int(s["losses"]), float(s["p_value"])
                sig_win = bool(s["significant"])
            elif "wins" in s and "losses" in s:
                computed = exact_paired_sign_test(int(s["wins"]), int(s["losses"]), int(s.get("ties", 0)))
                wins, losses, p_val = computed["wins"], computed["losses"], computed["p_value"]
                sig_win = computed["significant"]
            else:
                continue
            if sig_win:
                any_sig_win = True
            if losses > wins and p_val < 0.05:
                any_sig_loss = True
        if any_sig_loss:
            blockers.append("significant_split_loss")
        if ood_macro > 0 and not any_sig_win:
            blockers.append("statistical_noise")

    changed_axes = rec.get("changed_axes") or []
    if len(changed_axes) > 1 and not bool(rec.get("baseline_reset")):
        blockers.append("confounded_ablation")

    if _has_eval_boundary_violation(rec):
        blockers.append("eval_boundary_violation")

    blocker_set = set(blockers)
    if not blockers:
        outcome_class = "replicated_promoted"
    elif blocker_set & _INCOMPLETE_BLOCKERS:
        outcome_class = "incomplete"
    elif (
        bool(blocker_set & {"b6_retention", "real_statutes_regression", "cap_regression", "significant_split_loss"})
        or ood_macro <= -0.005
        or any_sig_loss
    ):
        outcome_class = "harmful"
    elif ood_macro > 0 and blocker_set <= {"single_eval_seed", "single_train_seed"}:
        outcome_class = "promising_1seed"
    else:
        outcome_class = "inconclusive"

    kpis = {
        "dream_rescue_rate": rescue_rate,
        "dream_nll_delta": nll_delta,
        "ood_macro_delta": ood_macro,
        "ood_generalization_ratio": ratio,
        "cu_per_ood_pp": cu_per_pp,
        "usd_per_ood_pp": usd_per_pp,
    }
    for name, value in kpis.items():
        if value is not None and not math.isfinite(value):
            raise MetaValidationError(f"derived KPI {name} is not finite; check the cost and delta inputs")
    out: dict[str, Any] = {name: _round(value) for name, value in kpis.items()}
    out["promoted"] = not blockers
    out["promotion_blockers"] = blockers
    out["outcome_class"] = outcome_class
    return out


def validate_cycle(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one RSI cycle record and return a normalized copy with derived Meta-KPIs."""
    if not isinstance(record, Mapping):
        raise MetaValidationError("RSI cycle must be a JSON object")
    _hygiene(record)
    rec = _to_plain(record)

    missing = [f for f in _REQUIRED_ALL if f not in rec]
    if missing:
        raise MetaValidationError(f"RSI cycle missing required fields: {', '.join(missing)}")
    unknown = sorted(_safe_key(k) for k in set(rec) - _ALLOWED_FIELDS)
    if unknown:
        raise MetaValidationError(f"RSI cycle has unknown fields: {', '.join(unknown)}")
    if rec.get("schema_version", META_SCHEMA_VERSION) != META_SCHEMA_VERSION:
        raise MetaValidationError(f"unsupported schema_version; expected {META_SCHEMA_VERSION!r}")

    for name in _REQUIRED_STR:
        if not isinstance(rec[name], str) or not rec[name].strip():
            raise MetaValidationError(f"{name} must be a non-empty string")
    if rec["track"] not in VALID_TRACKS:
        raise MetaValidationError(f"invalid track; expected one of {sorted(VALID_TRACKS)}")

    cost = rec["cost"]
    if not isinstance(cost, Mapping) or set(cost) - {"cu", "usd", "credits"}:
        raise MetaValidationError("cost must be a dict with only cu/usd/credits")
    clean_cost = {}
    for key in ("cu", "usd", "credits"):
        value = cost.get(key, 0.0)
        if not _is_number(value) or not math.isfinite(value) or value < 0:
            raise MetaValidationError(f"cost.{key} must be a finite non-negative number")
        clean_cost[key] = float(value)

    _count(rec, "wake_total")
    fracs = [_unit(rec, name) for name in _REQUIRED_WAKE]
    if math.fsum(fracs) > 1.0 + _TOL:  # type: ignore[arg-type]
        raise MetaValidationError(f"wake mastered + frontier + zero fractions sum to {math.fsum(fracs):.4f} > 1")  # type: ignore[arg-type]

    attempted = _count(rec, "dream_attempted", 0)
    rescued = _count(rec, "dream_rescued", 0)
    if rescued > attempted:
        raise MetaValidationError(f"dream_rescued ({rescued}) exceeds dream_attempted ({attempted})")
    for name in _OPTIONAL_UNIT:
        _unit(rec, name, optional=True)
    if (
        rec.get("selectable_pass_at_k") is not None
        and rec.get("any_pass_at_k") is not None
        and float(rec["selectable_pass_at_k"]) > float(rec["any_pass_at_k"]) + _TOL
    ):
        raise MetaValidationError("selectable_pass_at_k cannot exceed any_pass_at_k")
    for name in _OPTIONAL_NUM:
        if rec.get(name) is not None:
            _num(rec, name)
    if rec.get("dream_mean_tokens") is not None and rec["dream_mean_tokens"] < 0:
        raise MetaValidationError("dream_mean_tokens must be non-negative")

    for name in _REQUIRED_DELTA:
        if name == "b6_min_delta" and rec[name] is None:
            continue
        _delta(rec[name], name)

    clean_ood = _split_deltas(rec["ood_delta"], "ood_delta", SELECTION_OOD_SPLITS, required=True)
    # One source of truth for real_statutes: it always sits inside the selection macro.
    if rec.get("real_statutes_delta") is not None:
        rs = _delta(rec["real_statutes_delta"], "real_statutes_delta")
        if "real_statutes" in clean_ood and clean_ood["real_statutes"] != rs:
            raise MetaValidationError("real_statutes_delta disagrees with ood_delta.real_statutes; give one value")
        clean_ood["real_statutes"] = rs
    elif "real_statutes" in clean_ood:
        rs = clean_ood["real_statutes"]
    else:
        raise MetaValidationError("real_statutes_delta (or ood_delta.real_statutes) is required")
    clean_ood = {split: clean_ood[split] for split in SELECTION_OOD_SPLITS if split in clean_ood}
    report_only = rec.get("report_only_delta")
    clean_report = (None if report_only is None else
                    _split_deltas(report_only, "report_only_delta", REPORT_ONLY_SPLITS, required=False))
    seeds = _seeds(rec, "eval_seeds")
    train_seeds = None if rec.get("train_seeds") is None else _seeds(rec, "train_seeds")
    per_seed = None if rec.get("per_seed_ood") is None else _per_seed(rec["per_seed_ood"], seeds)

    taxonomy = rec.get("failure_taxonomy")
    if taxonomy is not None:
        normalize_failure_taxonomy(taxonomy)
    keys = rec.get("dream_task_keys")
    if keys is not None and (not isinstance(keys, list) or any(not isinstance(k, str) or not k for k in keys)):
        raise MetaValidationError("dream_task_keys must be a list of non-empty strings")
    for name in ("notes", "run_dir", "eval_engine", "baseline_engine", "guard_ref", "parent_id", "experiment_question"):
        if rec.get(name) is not None and (
            not isinstance(rec[name], str)
            or (name in ("eval_engine", "baseline_engine", "guard_ref", "parent_id", "experiment_question")
                and not rec[name].strip())
        ):
            raise MetaValidationError(f"{name} must be a non-empty string")
    if rec.get("scope") is not None:
        if not isinstance(rec["scope"], str) or rec["scope"] not in VALID_SCOPES:
            raise MetaValidationError(f"scope must be one of {sorted(VALID_SCOPES)}")
    if rec.get("arm_type") is not None:
        if not isinstance(rec["arm_type"], str) or rec["arm_type"] not in VALID_ARM_TYPES:
            raise MetaValidationError(f"arm_type must be one of {sorted(VALID_ARM_TYPES)}")
    for bool_field in ("parent_b6_complete", "baseline_reset"):
        if rec.get(bool_field) is not None and not isinstance(rec[bool_field], bool):
            raise MetaValidationError(f"{bool_field} must be a boolean")
    for count_field in ("parent_b6_items", "b6_items_evaluated", "newly_solved_count", "lost_solved_count", "retained_solved_count"):
        if rec.get(count_field) is not None:
            _count(rec, count_field)
    if (
        rec.get("parent_b6_complete") is True
        and rec.get("parent_b6_items") is not None
        and int(rec["parent_b6_items"]) < B6_COMPLETE_ITEM_COUNT
    ):
        raise MetaValidationError(
            f"parent_b6_complete=True contradicts parent_b6_items < {B6_COMPLETE_ITEM_COUNT}"
        )
    for list_field in ("changed_axes", "selection_splits", "gate_splits"):
        vals = rec.get(list_field)
        if vals is not None and (not isinstance(vals, list) or any(not isinstance(a, str) or not a.strip() for a in vals)):
            raise MetaValidationError(f"{list_field} must be a list of non-empty strings")
    compute_budget = None if rec.get("compute_budget") is None else _validate_compute_budget(rec["compute_budget"])
    paired_stats = None if rec.get("paired_stats") is None else _validate_paired_stats(rec["paired_stats"])

    clean = dict(rec)
    clean.update(schema_version=META_SCHEMA_VERSION, cost=clean_cost, ood_delta=clean_ood, real_statutes_delta=rs,
                 eval_seeds=seeds, dream_attempted=attempted, dream_rescued=rescued)
    if train_seeds is not None:
        clean["train_seeds"] = train_seeds
    if compute_budget is not None:
        clean["compute_budget"] = compute_budget
    if clean_report is not None:
        clean["report_only_delta"] = clean_report
    if per_seed is not None:
        clean["per_seed_ood"] = per_seed
    if paired_stats is not None:
        clean["paired_stats"] = paired_stats
    # Incomplete parent B6 makes B6 delta unmeasured (never silent 0.0).
    if (
        clean.get("parent_b6_complete") is False
        or (clean.get("parent_b6_items") is not None and int(clean["parent_b6_items"]) < B6_COMPLETE_ITEM_COUNT)
    ):
        clean["b6_min_delta"] = None
    clean.setdefault("recorded_at", utc_now_iso())
    kpis = compute_meta_kpis(clean)
    for name, value in kpis.items():
        if name in rec and not _same(rec[name], value):
            # Allow re-normalizing newly added/environment-dependent blockers on historical unpromoted ledger rows
            # as long as `promoted` and all legacy core mathematical blockers agree and no fabricated blockers appear.
            if (
                name == "promotion_blockers"
                and isinstance(rec[name], list)
                and all(isinstance(b, str) for b in rec[name])
                and not kpis["promoted"]
                and [b for b in rec[name] if b not in _RENORMALIZABLE_BLOCKERS]
                == [b for b in value if b not in _RENORMALIZABLE_BLOCKERS]
                and set(rec[name]) - set(value) <= {"missing_run_dir"}
            ):
                continue
            raise MetaValidationError(f"{name} disagrees with the computed value {value!r}; derived fields are computed")
    clean.update(kpis)
    return clean


# ---------------------------------------------------------------- ledger


def load_cycles(path: Path) -> list[dict[str, Any]]:
    """Load and re-validate every cycle in an RSI ledger, enforcing unique (track, cycle_id)."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MetaValidationError(f"{path.name}:{lineno}: invalid JSON: {exc.msg}") from None
        try:
            clean = validate_cycle(obj)
        except MetaValidationError as exc:
            raise MetaValidationError(f"{path.name}:{lineno}: {exc}") from None
        key = (clean["track"], clean["cycle_id"])
        if key in seen:
            raise MetaValidationError(f"{path.name}:{lineno}: duplicate cycle {key!r}")
        seen.add(key)
        rows.append(clean)
    return rows


def append_cycle(path: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and append one cycle under an exclusive lock; refuses a duplicate (track, cycle_id).

    The row is serialized with ``allow_nan=False`` before the file is touched, and a missing trailing newline
    in an existing ledger is repaired so records never concatenate.
    """
    clean = validate_cycle(record)
    line = json.dumps(clean, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if any((r["track"], r["cycle_id"]) == (clean["track"], clean["cycle_id"]) for r in load_cycles(path)):
                raise MetaValidationError(f"duplicate cycle {(clean['track'], clean['cycle_id'])!r}")
            if path.is_file() and path.stat().st_size > 0:
                with path.open("rb") as handle:
                    handle.seek(-1, 2)
                    if handle.read(1) != b"\n":
                        line = "\n" + line
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return clean


# ---------------------------------------------------------------- Dream-to-Wake conversion

_WAKE_BUCKETS = ("mastered", "frontier", "dream_queue")


def _harvest_rows(obj: Any, context: str, buckets: tuple[str, ...]) -> list[Any]:
    """Rows from a harvest wrapper (explicit split='train' required) or a plain row list."""
    if isinstance(obj, Mapping):
        if not any(b in obj for b in buckets):
            raise ValueError(f"eval-boundary violation: {context} must be a harvest dict with {buckets} rows that "
                             "declare split == 'train'; bare task_key -> n_pass mappings are refused")
        meta_part = {k: v for k, v in obj.items() if k not in buckets}
        _require_train_tree(meta_part, f"{context} wrapper")
        summary = obj.get("summary") if isinstance(obj.get("summary"), Mapping) else {}
        if obj.get("split") != "train" and summary.get("split") != "train":
            raise ValueError(f"eval-boundary violation: {context} wrapper must declare split == 'train'")
        return [row for b in buckets for row in (obj.get(b) or [])]
    if isinstance(obj, (str, bytes)) or not isinstance(obj, Iterable):
        raise ValueError(f"eval-boundary violation: {context} must be a harvest dict or a list of rows")
    return list(obj)


def _task_key(row: Mapping[str, Any], context: str) -> str:
    key = row.get("task_key")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"{context}: task_key must be a non-empty string")
    return key


def compute_dream_to_wake_conversion(prior_dream: Any, next_wake: Any) -> dict[str, Any]:
    """Fraction of prior-cycle ``0/k`` Dream tasks that reach ``>= 1/k`` on the next cycle's Wake."""
    keys: list[str] = []
    for item in _harvest_rows(prior_dream, "prior Dream", ("dream_queue",)):
        ctx = "prior Dream row"
        _require_train(item, ctx)
        key = _task_key(item, ctx)
        n_pass = _int_field(item, "n_pass", ctx)
        if "n_samples" in item:
            n_samples = _int_field(item, "n_samples", ctx)
            if n_pass > n_samples:
                raise ValueError(f"{ctx}: n_pass exceeds n_samples")
        if n_pass == 0:
            keys.append(key)
    keys = list(dict.fromkeys(keys))
    counts: dict[str, int] = {}
    for row in _harvest_rows(next_wake, "next-cycle Wake", _WAKE_BUCKETS):
        ctx = "next-cycle Wake row"
        _require_train(row, ctx)
        key = _task_key(row, ctx)
        if key in counts:
            raise ValueError(f"{ctx}: duplicate task_key {key!r} in next-cycle Wake")
        n_pass, n_samples = _int_field(row, "n_pass", ctx), _int_field(row, "n_samples", ctx)
        if n_pass > n_samples:
            raise ValueError(f"{ctx}: n_pass exceeds n_samples")
        counts[key] = n_pass
    observed = [k for k in keys if k in counts]
    converted = [k for k in observed if counts[k] >= 1]
    return {
        "rate": _round(len(converted) / len(observed)) if observed else None,
        "observed": len(observed),
        "converted": len(converted),
        "converted_keys": sorted(converted),
        "unobserved": sorted(k for k in keys if k not in counts),
    }


# ---------------------------------------------------------------- meta-controller


def normalize_failure_taxonomy(taxonomy: Mapping[str, Any]) -> dict[str, float]:
    """Return tag -> fraction.

    All-``int`` values are counts, normalized by their sum (``{"while_loop": 1}`` is 100%). All-``float`` values
    are fractions: each in ``[0, 1]`` and summing to at most 1. Mixed int/float, bools, negatives and
    non-finite values are ambiguous and refused. Messages never echo tags or values.
    """
    if not isinstance(taxonomy, Mapping):
        raise MetaValidationError("failure taxonomy must be a dict of tag -> count or fraction")
    values = list(taxonomy.values())
    if any(not _is_number(v) or not math.isfinite(v) or v < 0 for v in values):
        raise MetaValidationError("failure taxonomy values must be finite non-negative numbers (not bools)")
    if all(isinstance(v, int) for v in values):
        total = sum(values)
        return {str(k): (v / total if total else 0.0) for k, v in taxonomy.items()}
    if not all(isinstance(v, float) for v in values):
        raise MetaValidationError("failure taxonomy mixes integer counts and float fractions; use one kind")
    if any(v > 1.0 + _TOL for v in values) or math.fsum(values) > 1.0 + _TOL:
        raise MetaValidationError("fractional failure taxonomy values must lie in [0, 1] and sum to at most 1")
    return {str(k): float(v) for k, v in taxonomy.items()}


def _alarm(code: str, severity: str, cycle: Mapping[str, Any], evidence: dict, actions: list[str], *,
           sim_refs: Iterable[str] = (), next_operator: str, blocks: Iterable[str] = ()) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "cycle_id": cycle["cycle_id"],
        "evidence": evidence,
        "actions": actions,
        "sim_refs": sorted(set(sim_refs)),
        "next_operator": next_operator,
        "blocks": sorted(set(blocks)),
    }


_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2}
_HALT_CODES = frozenset({"OVERFITTING_ALARM", "PROMOTION_STALL"})


def _lineage_key(rec: Mapping[str, Any]) -> tuple[str, str, str | None]:
    """Scope PROMOTION_STALL to (track, parent_id_or_checkpoint, experiment_question)."""
    parent = rec.get("parent_id") or rec["parent_checkpoint"]
    return (str(rec["track"]), str(parent), rec.get("experiment_question"))


def diagnose_rsi_loop(
    cycles: list[Mapping[str, Any]],
    sim_entries: list[Mapping[str, Any]],
    *,
    current_failure_taxonomy: Mapping[str, Any] | None = None,
    track: str | None = None,
) -> dict[str, Any]:
    """Analyze one track's RSI cycle trajectory plus SIM memory; emit meta-improvements to the loop itself."""
    rows = [validate_cycle(c) for c in cycles]
    tracks = sorted({r["track"] for r in rows})
    if track is None and len(tracks) > 1:
        raise ValueError(f"ledger spans several tracks {tracks}; pass track=")
    if track is not None:
        rows = [r for r in rows if r["track"] == track]
    elif tracks:
        track = tracks[0]

    sim_ids = {str(e.get("id")) for e in sim_entries}
    base: dict[str, Any] = {
        "schema_version": META_SCHEMA_VERSION,
        "track": track,
        "n_cycles": len(rows),
        "latest_cycle_id": rows[-1]["cycle_id"] if rows else None,
        "alarms": [],
        "blocked_operators": [],
        "trajectory": [
            {**{k: r.get(k) for k in ("cycle_id", "operator_used", "train_delta", "ood_macro_delta",
                                      "ood_generalization_ratio", "cu_per_ood_pp", "usd_per_ood_pp",
                                      "b6_min_delta", "dream_to_wake_conversion_rate", "promoted",
                                      "promotion_blockers", "outcome_class", "parent_id",
                                      "experiment_question", "arm_type", "train_seeds",
                                      "ood_delta", "report_only_delta")},
             "cost_usd": r["cost"]["usd"], "cost_cu": r["cost"]["cu"]}
            for r in rows
        ],
    }
    if not rows:
        return {**base, "overfitting_status": "INSUFFICIENT_DATA", "decision": "RECORD_A_CYCLE_FIRST",
                "next_operator": None}

    cur = rows[-1]
    alarms: list[dict[str, Any]] = []
    # Thresholds compare raw metrics: a stored ratio of 0.2 may be 0.199999975, which must still alarm.
    raw = _raw_kpis(cur)
    train, ood, ratio = cur["train_delta"], raw["ood_macro_delta"], raw["ood_generalization_ratio"]
    halt_actions = [
        "HALT Wake RL on this lineage; keep the last promoted checkpoint as parent.",
        "Pareto-soup the candidate with the last promoted checkpoint (policyforge.rsi.pareto_soup) or pivot operator.",
        "Tighten Challenger diversity: new families and mutation operators, retire near-duplicate train prompts.",
        "Mix replay anchors (Pack D MC + CC0 strict-JSON) into the next Wake batch.",
    ]

    if (train >= OVERFIT_MIN_TRAIN_DELTA and ood <= OVERFIT_MAX_OOD_DELTA) or (
        ratio is not None and ratio < OVERFIT_MIN_RATIO
    ):
        alarms.append(_alarm(
            "OVERFITTING_ALARM", "critical", cur,
            {"train_delta": train, "ood_macro_delta": cur["ood_macro_delta"],
             "ood_generalization_ratio": cur["ood_generalization_ratio"]},
            halt_actions, sim_refs=("SIM-006",), next_operator="HALT_AND_SOUP_OR_PIVOT",
        ))
    cur_lineage = _lineage_key(cur)
    lineage_rows = [r for r in rows if _lineage_key(r) == cur_lineage]
    if len(lineage_rows) >= 2 and not lineage_rows[-1]["promoted"] and not lineage_rows[-2]["promoted"]:
        alarms.append(_alarm(
            "PROMOTION_STALL", "critical", cur,
            {
                "failed_cycles": [lineage_rows[-2]["cycle_id"], lineage_rows[-1]["cycle_id"]],
                "lineage": {
                    "track": cur_lineage[0],
                    "parent_id": cur_lineage[1],
                    "experiment_question": cur_lineage[2],
                },
            },
            halt_actions, next_operator="HALT_AND_SOUP_OR_PIVOT",
        ))

    if cur["b6_min_delta"] is not None and cur["b6_min_delta"] < B6_FORGETTING_DELTA:
        alarms.append(_alarm(
            "B6_FORGETTING", "critical", cur, {"b6_min_delta": cur["b6_min_delta"]},
            [
                "Mandate Pack D MC + CC0 strict-JSON replay anchors in the next training mix (SIM-012).",
                "Do NOT apply post-hoc OPLoRA orthogonal projection (SIM-007).",
            ],
            sim_refs=("SIM-012", "SIM-007"), next_operator="replay_anchors_pack_d", blocks=("oplora_ortho_proj",),
        ))

    eval_eng, base_eng = cur.get("eval_engine"), cur.get("baseline_engine")
    if eval_eng and base_eng and eval_eng.strip().lower() != base_eng.strip().lower():
        alarms.append(_alarm(
            "ENGINE_MISMATCH_ALARM", "high", cur,
            {"eval_engine": eval_eng, "baseline_engine": base_eng},
            [
                "Re-baseline parent checkpoint on the exact same inference engine before claiming OOD deltas.",
                "Never compare transformers baselines against vLLM candidate scores.",
            ],
            next_operator="rebaseline_matched_engine",
        ))

    changed_axes = cur.get("changed_axes") or []
    if len(changed_axes) > 1 and not bool(cur.get("baseline_reset")):
        alarms.append(_alarm(
            "CONFOUNDED_ABLATION", "medium", cur,
            {"changed_axes": changed_axes},
            [
                "Isolate 1 experimental axis at a time from the same parent lora_A init and dataset SHA.",
                "Do not attribute outcomes to a single knob when multiple axes changed simultaneously.",
            ],
            next_operator="isolate_single_axis_ablation",
        ))

    pstats = cur.get("paired_stats")
    if isinstance(pstats, Mapping) and pstats:
        any_pos_split = any(float(v) > 0.0 for v in cur["ood_delta"].values()) or ood > 0.0
        any_sig = any(bool(s.get("significant")) for s in pstats.values())
        if any_pos_split and not any_sig:
            alarms.append(_alarm(
                "STATISTICAL_NOISE_CLAIM", "medium", cur,
                {
                    "ood_macro_delta": cur["ood_macro_delta"],
                    "p_values": {k: v["p_value"] for k, v in sorted(pstats.items())},
                },
                [
                    "No selection split passed exact two-sided paired binomial p < 0.05; treat gains as noise.",
                    "Do not promote or claim records on non-significant 2-3 item flips; increase effect size or replicate.",
                ],
                next_operator="replicate_or_increase_effect_size",
            ))

    taxonomy_src = current_failure_taxonomy if current_failure_taxonomy is not None else cur.get("failure_taxonomy")
    if taxonomy_src:
        fractions = normalize_failure_taxonomy(taxonomy_src)
        traps = {tag: round(fractions[tag], 6) for tag, thresh in STRUCTURAL_TRAP_THRESHOLDS.items()
                 if fractions.get(tag, 0.0) >= thresh - _TOL}
        if traps:
            actions = []
            if "while_loop" in traps:
                actions.append("Build while_loop -> bounded_for_loop Dream pairs from filter_while_loop_targets "
                               "and add the WC no-truncation-or-loop policy.")
            if "unclosed_fence" in traps:
                actions.append("Raise generation cap to @2048 and train with DAPO soft-overlong penalty.")
            if "no_program" in traps:
                actions.append("Add format-repair pairs that end in exactly one ```python block defining decide(case).")
            actions.append("Run structural repair BEFORE spending compute on generic semantic RL.")
            alarms.append(_alarm("STRUCTURAL_TRAP", "high", cur, {"traps": traps}, actions,
                                 next_operator="structural_repair_pairs"))

    raw_nll_delta = raw["dream_nll_delta"]
    if raw_nll_delta is not None and raw_nll_delta > 0.0:
        alarms.append(_alarm(
            "STYLE_SHOCK_ALARM", "high", cur,
            {"dream_nll_before": cur.get("dream_nll_before"), "dream_nll_after": cur.get("dream_nll_after"),
             "dream_nll_delta": cur.get("dream_nll_delta")},
            [
                "Dream rewrites raise student NLL: re-run privileged_self_rewrite with --style bare_code / auto "
                "(native voice) and re-check NLL before training (SIM-008).",
                "Never force a Clauses: preface onto a bare-code student.",
            ],
            sim_refs=("SIM-008",), next_operator="native_voice_style_check", blocks=("smpo_forced_clauses_preface",),
        ))

    yield_, raw_rescue = cur.get("dream_surgical_pair_yield"), raw["dream_rescue_rate"]
    if yield_ is not None and raw_rescue is not None and yield_ < DREAM_MIN_SURGICAL_YIELD and raw_rescue >= DREAM_MIN_RESCUE_RATE:
        alarms.append(_alarm(
            "DREAM_OPERATOR_ROUTING", "medium", cur,
            {"dream_surgical_pair_yield": yield_, "dream_rescue_rate": cur.get("dream_rescue_rate")},
            [
                "Route rescued Dream rewrites to sdpo_self_distill_native (self_distill.py JSD) instead of SMPO-only.",
                "Run 2-Turn Execution-Guided Iterative Dream Repair (build_turn2_repair_prompt) to raise surgical yield.",
            ],
            sim_refs=("SIM-009",), next_operator="sdpo_self_distill_native",
        ))

    if cur["wake_zero_frac"] > WAKE_STARVATION_FRAC:
        alarms.append(_alarm(
            "WAKE_STARVATION", "medium", cur, {"wake_zero_frac": cur["wake_zero_frac"]},
            ["Route budget from Wake RL to Native-Voice Dream (self_distill.py JSD): RL gets zero gradient on 0/k."],
            sim_refs=("SIM-006", "SIM-009"), next_operator="sdpo_self_distill_native",
        ))
    if cur["wake_mastered_frac"] > WAKE_SATURATION_FRAC:
        alarms.append(_alarm(
            "WAKE_SATURATION", "medium", cur, {"wake_mastered_frac": cur["wake_mastered_frac"]},
            [
                "Tighten Challenger difficulty and retire mastered prompts to low-weight replay anchors before any RL.",
                "Do not run unscreened online RL on easy prompts (SIM-006).",
            ],
            sim_refs=("SIM-006",), next_operator="challenger_tighten_difficulty", blocks=("online_grpo_unscreened",),
        ))

    for alarm in alarms:
        alarm["sim_refs_found"] = sorted(r for r in alarm["sim_refs"] if r in sim_ids)
        alarm["sim_refs_unresolved"] = sorted(r for r in alarm["sim_refs"] if r not in sim_ids)
    ordered = sorted(enumerate(alarms), key=lambda ia: (_SEVERITY_RANK[ia[1]["severity"]], ia[0]))
    alarms = [a for _, a in ordered]
    codes = {a["code"] for a in alarms}

    if "OVERFITTING_ALARM" in codes:
        status = "OVERFITTING"
    elif "PROMOTION_STALL" in codes:
        status = "STALLED"
    elif ratio is None:
        status = "INSUFFICIENT_SIGNAL" if not cur["promoted"] else "GENERALIZING"
    else:
        status = "GENERALIZING"

    if codes & _HALT_CODES:
        decision, next_op = "HALT_AND_SOUP_OR_PIVOT", "HALT_AND_SOUP_OR_PIVOT"
    elif alarms:
        decision, next_op = "REROUTE", alarms[0]["next_operator"]
    else:
        decision, next_op = "CONTINUE", cur["operator_used"]

    return {
        **base,
        "alarms": alarms,
        "blocked_operators": sorted({b for a in alarms for b in a["blocks"]}),
        "overfitting_status": status,
        "decision": decision,
        "next_operator": next_op,
    }


def _fmt_splits(deltas: Mapping[str, Any] | None) -> str:
    return ", ".join(f"{k} {float(v):+.4f}" for k, v in sorted((deltas or {}).items())) or "—"


def render_meta_report(diag: Mapping[str, Any]) -> str:
    """Concise Markdown report for one track's diagnosis.

    SIM citations found in the loaded SIM ledger are listed as evidence; cited IDs missing from it are listed
    separately as unresolved and never presented as verified. Costs show CU and USD; per-split deltas show
    losses next to gains, with report-only suites tagged ``[report-only]``.
    """
    lines = [
        f"# META RSI REPORT — {diag.get('track') or 'no track'}",
        "",
        f"- Cycles: {diag['n_cycles']} (latest `{diag.get('latest_cycle_id')}`)",
        f"- Overfitting status: **{diag['overfitting_status']}**",
        f"- Decision: **{diag['decision']}**",
        f"- Next operator: `{diag['next_operator']}`",
    ]
    if diag.get("blocked_operators"):
        lines.append(f"- Blocked operators: {', '.join(f'`{b}`' for b in diag['blocked_operators'])}")
    lines += ["", "## Alarms"]
    if not diag["alarms"]:
        lines.append("None.")
    for alarm in diag["alarms"]:
        found = alarm.get("sim_refs_found") or []
        unresolved = alarm.get("sim_refs_unresolved")
        if unresolved is None:
            unresolved = [r for r in alarm.get("sim_refs") or [] if r not in found]
        refs = f" [SIM evidence: {', '.join(found)}]" if found else ""
        if unresolved:
            refs += f" [unresolved SIM refs, not in the loaded SIM ledger: {', '.join(unresolved)}]"
        lines.append(f"- **{alarm['code']}** ({alarm['severity']}, cycle `{alarm['cycle_id']}`){refs}: "
                     f"`{json.dumps(alarm['evidence'], sort_keys=True)}`")
        lines.extend(f"  - {act}" for act in alarm["actions"])
    if diag.get("trajectory"):
        lines += ["", "## Trajectory (selection splits only)", "",
                  "| cycle | operator | train Δ | OOD Δ | ratio | CU/pp | USD | $/pp | B6 Δ | D→W | promoted |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]

        def fmt(v: Any) -> str:
            return "—" if v is None else (f"{v:+.4f}" if isinstance(v, float) else str(v))

        def money(v: Any) -> str:
            return "—" if v is None else f"${float(v):.2f}"

        for t in diag["trajectory"]:
            cu_pp = t.get("cu_per_ood_pp")
            lines.append("| " + " | ".join([
                fmt(t["cycle_id"]), fmt(t["operator_used"]), fmt(t["train_delta"]), fmt(t["ood_macro_delta"]),
                fmt(t["ood_generalization_ratio"]), "—" if cu_pp is None else f"{cu_pp:.2f}",
                money(t.get("cost_usd")), money(t.get("usd_per_ood_pp")), fmt(t["b6_min_delta"]),
                fmt(t["dream_to_wake_conversion_rate"]), fmt(t["promoted"]),
            ]) + " |")
        lines += ["", "## Per-split deltas"]
        for t in diag["trajectory"]:
            blockers = t.get("promotion_blockers")
            lines.append(f"- `{t['cycle_id']}` selection: {_fmt_splits(t.get('ood_delta'))}"
                         + (f"; promotion blockers: {', '.join(blockers)}" if blockers else ""))
            if t.get("report_only_delta"):
                lines.append(f"  - [report-only] {_fmt_splits(t['report_only_delta'])} (never used for selection)")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 2-turn Dream repair


def pair_similarity(chosen: str, rejected: str) -> tuple[float, int]:
    """(character similarity ratio, changed line count); same as ``scripts/smpo_gates.pair_similarity``."""
    sim = difflib.SequenceMatcher(None, chosen, rejected).ratio()
    changed = sum(
        1
        for ln in difflib.unified_diff(rejected.splitlines(), chosen.splitlines(), n=0)
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
    )
    return sim, changed


def ast_fault_annotations(program: str) -> list[dict[str, Any]]:
    """Sandbox-trap AST faults with exact program line numbers: while loops, ``.insert``, ``_`` names."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return []
    src = program.splitlines()
    faults: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        kind = None
        if isinstance(node, ast.While):
            kind = "while_loop"
        elif isinstance(node, ast.Attribute) and node.attr == "insert":
            kind = "insert_call"
        elif isinstance(node, ast.Name) and node.id.startswith("_"):
            kind = "underscore_name"
        elif isinstance(node, ast.arg) and node.arg.startswith("_"):
            kind = "underscore_name"
        if kind:
            faults.append({"kind": kind, "line": node.lineno, "source": src[node.lineno - 1].strip()})
    faults.sort(key=lambda f: (f["line"], f["kind"]))
    return list({(f["kind"], f["line"]): f for f in faults}.values())


def _format_counterexamples(examples: list[Mapping[str, Any]], limit: int = 3) -> str:
    lines = []
    for ex in examples[:limit]:
        observed = (f"raised {ex['error']}" if ex.get("error")
                    else f"returned {json.dumps(ex.get('observed'), sort_keys=True)}")
        role = f" ({ex['role']} by the amendment)" if ex.get("role") else ""
        lines.append(f"- case {json.dumps(ex.get('case'), sort_keys=True)}: expected "
                     f"{json.dumps(ex.get('expected'), sort_keys=True)}, your rule {observed}{role}")
    return "\n".join(lines)


def render_turn2_repair_prompt(turn1_reply: str, turn1_counterexamples: list[Mapping[str, Any]],
                               reference_program: str | None, *, style: str = "bare_code") -> str:
    """The Turn-2 user message only (no firewall). Use ``build_turn2_repair_prompt`` for training data."""
    if style not in ("bare_code", "clauses"):
        raise ValueError(f"style must be 'bare_code' or 'clauses', got {style!r}")
    program = extract_program(turn1_reply or "") or ""
    faults = ast_fault_annotations(program)
    parts = ["Your rule fails C1 execution. Repair it surgically: keep what is right, change only what is wrong."]
    if faults:
        parts.append("Sandbox faults in your program:")
        parts += [f"- line {f['line']}: {f['kind']} `{f['source']}`" for f in faults]
        if any(f["kind"] == "while_loop" for f in faults):
            parts.append("Replace each `while` loop with a bounded `for` loop over the data.")
    ce_text = _format_counterexamples(turn1_counterexamples)
    if ce_text:
        parts += ["Failing witness cases:", ce_text]
    if reference_program:
        parts += ["A verified rule (do not copy it verbatim):", f"```python\n{reference_program.strip()}\n```"]
    if style == "bare_code":
        parts.append("Reply with ONLY one ```python block defining `decide(case)`, no prose, no `while`, "
                     "no `.insert(...)`, no imports, no `_` names.")
    else:
        parts.append("Reply with a concise `Clauses:` line, then exactly one ```python block defining `decide(case)`; "
                     "no `while`, no `.insert(...)`, no imports, no `_` names.")
    return "\n".join(parts)


def _scalar_leaf_texts(obj: Any) -> list[str]:
    """Every scalar leaf (keys and values) of nested Mappings/Sequences, as text in each rendering it can take."""
    out: list[str] = []
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            out += _scalar_leaf_texts(key)
            out += _scalar_leaf_texts(value)
    elif _is_sequence(obj):
        for item in obj:
            out += _scalar_leaf_texts(item)
    elif isinstance(obj, str):
        out.append(obj)
    elif obj is not None:
        out += [str(obj), repr(obj), json.dumps(obj) if _is_number(obj) and math.isfinite(obj) else str(obj)]
    return out


def _require_firewall(firewall: Any) -> Firewall:
    if not isinstance(firewall, Firewall):
        raise MetaValidationError("build_turn2_repair_prompt requires a strict 20-suite firewall (policyforge Firewall); "
                                  "refusing to build training text without one")
    try:
        validate_strict_20_firewall(firewall)
    except FirewallError as exc:
        raise MetaValidationError(str(exc)) from None
    return firewall


def build_turn2_repair_prompt(
    task_prompt: str,
    turn1_reply: str,
    turn1_counterexamples: list[Mapping[str, Any]],
    reference_program: str | None,
    *,
    style: str = "bare_code",
    firewall: Firewall | None = None,
    split: str | None = None,
    amendment: Any = None,
) -> dict[str, Any]:
    """Turn-2 surgical repair conversation built from Turn-1's C1 counterexamples and AST faults. Fails closed."""
    if style not in ("bare_code", "clauses"):
        raise ValueError(f"style must be 'bare_code' or 'clauses', got {style!r}")
    if not isinstance(task_prompt, str) or not task_prompt.strip():
        raise ValueError("task_prompt must be a non-empty string")
    if not isinstance(turn1_reply, str):
        raise ValueError("turn1_reply must be a string")
    if reference_program is not None and not isinstance(reference_program, str):
        raise ValueError("reference_program must be a string or None")
    fw = _require_firewall(firewall)
    if split != "train":
        shown = _safe_key(split.replace("-", "_")) if isinstance(split, str) else _kind(split)
        raise ValueError(f"eval-boundary violation: Turn-2 repair needs split='train', got {shown}")
    if amendment is not None and getattr(amendment, "split", None) != "train":
        raise ValueError("eval-boundary violation: amendment split is not 'train'")
    if not _is_sequence(turn1_counterexamples) or any(not isinstance(ex, Mapping) for ex in turn1_counterexamples):
        raise ValueError("turn1_counterexamples must be a list of dicts")
    _require_train_tree(turn1_counterexamples, "Turn-1 counterexamples")
    examples = _to_plain(turn1_counterexamples)

    turn2 = render_turn2_repair_prompt(turn1_reply, examples, reference_program, style=style)
    texts = [task_prompt, turn1_reply, reference_program or "", turn2, *_scalar_leaf_texts(examples)]
    for ex in examples:
        texts += [json.dumps(ex.get(k), sort_keys=True) for k in ("case", "expected", "observed")]
    check_firewall(fw, *dict.fromkeys(t for t in texts if isinstance(t, str) and t.strip()), amendment=amendment)
    program = extract_program(turn1_reply or "") or ""
    return {
        "messages": [
            {"role": "user", "content": task_prompt},
            {"role": "assistant", "content": turn1_reply},
            {"role": "user", "content": turn2},
        ],
        "turn2_prompt": turn2,
        "ast_faults": ast_fault_annotations(program),
        "failure_tag": classify_failure_reply(turn1_reply),
        "style": style,
    }


def bare_code_faults(reply: str) -> list[str]:
    """Bare-code hygiene recomputed on the exact reply (``privileged_self_rewrite.hygiene_failures`` bare_code).

    Exactly one fenced python block with no prose before or after it, ``decide(case)`` defined, no ``while``,
    no ``.insert``, no ``_`` names, and the C1 sandbox AST validator accepts the program.
    """
    if not isinstance(reply, str) or not reply.strip():
        return ["empty_reply"]
    faults = []
    if "``````" in reply:
        faults.append("six_backtick")
    if reply.count("```") != 2:
        faults.append("fence_count")
    program = extract_program(reply)
    if program is None:
        return faults + ["no_program"]
    first, last = reply.find("```"), reply.rfind("```")
    if reply[:first].strip():
        faults.append("unexpected_preface")
    if last > first and reply[last + 3:].strip():
        faults.append("trailing_prose")
    faults += sorted({f["kind"] for f in ast_fault_annotations(program)})
    try:
        tree = ast.parse(program)
        if not any(isinstance(n, ast.FunctionDef) and n.name == "decide" and len(n.args.args) == 1 for n in tree.body):
            faults.append("no_decide")
        validate_sandbox_ast(program)
    except (RuleError, SyntaxError, ValueError, RecursionError):
        faults.append("sandbox_ast")
    return faults


def c1_receipt_sha256(reply: str, *, task_key: str | None = None) -> str:
    """Receipt binding a C1 pass to the exact reply text (and task, when ``task_key`` is given).

    Write it only from the C1 checker's own verdict on this exact ``(task_key, reply)``; the selector accepts a
    caller-claimed pass only when this receipt matches.
    """
    payload = reply if task_key is None else f"{task_key}\x00{reply}"
    return hashlib.sha256(payload.encode("utf-8", errors="surrogatepass")).hexdigest()


def _load_answer(answer: Any) -> tuple[list, list, list]:
    obj = json.loads(answer) if isinstance(answer, str) else answer
    if not isinstance(obj, Mapping):
        raise ValueError("answer must be a dict or JSON object with cases, truth (or expected) and outputs")
    cases, outputs = obj.get("cases"), obj.get("outputs")
    truth = obj.get("truth", obj.get("expected"))
    if (not isinstance(cases, list) or not cases or not isinstance(truth, list) or len(truth) != len(cases)
            or not isinstance(outputs, list) or not outputs):
        raise ValueError("answer must carry non-empty aligned cases/truth lists and an outputs list")
    return cases, truth, outputs


def c1_executes(reply: str, answer: Any) -> bool:
    """Exact C1 on the reply's program: sandboxed forward + reverse run, no case errors, admissible exact values."""
    cases, truth, outputs = _load_answer(answer)
    program = extract_program(reply or "")
    if program is None:
        return False
    try:
        forward = run_rule(program, cases)
        if not forward.ok:
            return False
        backward = run_rule(program, cases[::-1])
    except (RecursionError, UnicodeError, ValueError):
        return False
    if not backward.ok or any(not exact_value(a, b) for a, b in zip(forward.outputs, reversed(backward.outputs))):
        return False
    return all(not err and admissible(got, outputs) and exact_value(got, want)
               for got, want, err in zip(forward.outputs, truth, forward.case_errors, strict=True))


def _candidate_verdict(cand: Mapping[str, Any], *, answer: Any, verify_fn: Callable[[str], Any] | None,
                       task_key: str | None) -> tuple[str, str] | None:
    """``(reply, how_verified)`` for a passing candidate, else ``None``. Execution is always required (Rule 2)."""
    if not isinstance(cand, Mapping):
        return None
    reply = cand.get("reply") if cand.get("reply") is not None else cand.get("text")
    if not isinstance(reply, str) or not reply.strip():
        return None
    if cand.get("c1_passed") is False or cand.get("hygiene") or cand.get("passed") is False:
        return None
    if bare_code_faults(reply):
        return None
    # Optional receipt integrity check if caller supplied one (never replaces execution!)
    if "c1_verified_sha256" in cand and cand["c1_verified_sha256"] != c1_receipt_sha256(reply, task_key=task_key):
        return None
    how = []
    if verify_fn is not None:
        if verify_fn(reply) is not True:
            return None
        how.append("verify_fn")
    if answer is not None:
        if not c1_executes(reply, answer):
            return None
        how.append("c1_executed")
    if not how:
        return None
    return reply, "+".join(how)


def select_best_multiturn_candidate(
    turn1_candidates: list[Mapping[str, Any]],
    turn2_candidates: list[Mapping[str, Any]],
    failed_reply: str,
    *,
    answer: Any = None,
    verify_fn: Callable[[str], Any] | None = None,
    task_key: str | None = None,
) -> dict[str, Any]:
    """Pick the C1 + hygiene passing candidate closest to ``failed_reply``, preferring surgical repairs.

    Execution is the label (Rule 2): at least one of ``answer`` or ``verify_fn`` MUST be supplied.
    Bare-code hygiene is always recomputed on the exact reply.
    """
    if not isinstance(failed_reply, str) or not failed_reply.strip():
        raise ValueError("failed_reply must be a non-empty string")
    if answer is None and verify_fn is None:
        raise ValueError("Rule 2 violation: select_best_multiturn_candidate requires answer= or verify_fn= for C1 execution")
    if answer is not None:
        _load_answer(answer)
    scored: list[dict[str, Any]] = []
    for turn, cands in ((1, turn1_candidates), (2, turn2_candidates)):
        for idx, cand in enumerate(cands):
            verdict = _candidate_verdict(cand, answer=answer, verify_fn=verify_fn, task_key=task_key)
            if verdict is None:
                continue
            reply, how = verdict
            sim, changed = pair_similarity(reply, failed_reply)
            surgical = sim >= SURGICAL_MIN_CHAR_SIM and changed <= SURGICAL_MAX_CHANGED_LINES
            scored.append({"turn": turn, "index": idx, "reply": reply, "char_sim": round(sim, 6),
                           "changed_lines": changed, "surgical": surgical, "c1_verified_by": how})
    by_turn = {t: [s for s in scored if s["turn"] == t] for t in (1, 2)}
    best_sim = {t: max((s["char_sim"] for s in by_turn[t]), default=None) for t in (1, 2)}
    selected = min(scored, key=lambda s: (not s["surgical"], -s["char_sim"], s["changed_lines"], s["turn"], s["index"]),
                   default=None)
    return {
        "selected": selected,
        "n_passing": {"turn1": len(by_turn[1]), "turn2": len(by_turn[2])},
        "turn1_best_char_sim": best_sim[1],
        "turn2_best_char_sim": best_sim[2],
        "turn2_rescued": not by_turn[1] and bool(by_turn[2]),
        "turn2_improved_char_sim": bool(by_turn[1] and by_turn[2] and best_sim[2] > best_sim[1]),
    }


def filter_while_loop_targets(dream_queue: Any) -> list[dict[str, Any]]:
    """Train-only Dream items whose closest failed reply contains a ``while`` loop, with AST line spans.

    Accepts a ``harvest_wake_rollouts`` output (wrapper-level provenance is checked) or its ``dream_queue``
    list. Every row must declare ``split == "train"`` and every provenance key nested in it (counterexamples
    included) must be ``"train"``; anything else raises. Line numbers index the extracted program.
    """
    rows = _harvest_rows(dream_queue, "Dream queue", ("dream_queue",))
    out: list[dict[str, Any]] = []
    for row in rows:
        _require_train(row, "Dream row")
        if "n_pass" in row:
            _int_field(row, "n_pass", "Dream row")
        if "n_samples" in row:
            _int_field(row, "n_samples", "Dream row")
        reply = row.get("closest_failed_reply") or row.get("failed_reply") or ""
        program = extract_program(reply) if isinstance(reply, str) else None
        if not program:
            continue
        try:
            tree = ast.parse(program)
        except SyntaxError:
            continue
        src = program.splitlines()
        spans = sorted(
            ({"line": n.lineno, "end_line": n.end_lineno, "source": src[n.lineno - 1].strip(), "test": ast.unparse(n.test)}
             for n in ast.walk(tree) if isinstance(n, ast.While)),
            key=lambda s: s["line"],
        )
        if spans:
            out.append({**dict(row), "while_loop_lines": spans, "repair_target": "bounded_for_loop"})
    return out


# ---------------------------------------------------------------- Cycle -> SIM auto-sync


def cycle_to_sim_entry(
    cycle: Mapping[str, Any],
    *,
    sim_id: str,
    scope: str | None = None,
    guard_ref: str | None = None,
) -> dict[str, Any]:
    """Convert one validated RSI cycle record into a Rule-7-compliant SIM trajectory entry."""
    clean = validate_cycle(cycle)
    raw = _raw_kpis(clean)
    ood_macro = raw["ood_macro_delta"]
    blockers = set(clean["promotion_blockers"])
    ood_splits = clean["ood_delta"]
    has_pos_split = any(float(v) >= 0.01 for v in ood_splits.values())
    has_neg_split = any(float(v) <= -0.01 for v in ood_splits.values())

    params: dict[str, Any] = {
        "cycle_id": clean["cycle_id"],
        "parent_checkpoint": clean["parent_checkpoint"],
        "eval_seeds": list(clean["eval_seeds"]),
        "promoted": bool(clean["promoted"]),
        "wake_total": clean["wake_total"],
    }
    if clean.get("eval_engine"):
        params["eval_engine"] = clean["eval_engine"]
    if clean.get("changed_axes"):
        params["changed_axes"] = list(clean["changed_axes"])

    if clean["promoted"]:
        verdict = "win"
    elif ood_macro < -0.005 or bool(blockers & {"real_statutes_regression", "cap_regression", "b6_retention"}):
        verdict = "mixed" if (has_pos_split and ood_macro >= -0.015) else "loss"
    elif has_pos_split and has_neg_split:
        verdict = "mixed"
    else:
        verdict = "inconclusive"
        if len(set(clean["eval_seeds"])) < PROMOTE_MIN_DISTINCT_SEEDS:
            params["evidence_tier"] = "single_seed_screen"

    tags: list[str] = ["rsi_cycle"]
    if isinstance(clean.get("failure_taxonomy"), Mapping):
        tags.extend(str(k) for k in sorted(clean["failure_taxonomy"]))
    for b in sorted(blockers):
        tags.append(b)
    failure_tags = list(dict.fromkeys(t for t in tags if t))[:8]

    metrics_before = {k: 0.0 for k in sorted(ood_splits)}
    metrics_after = {k: round(float(v), 6) for k, v in sorted(ood_splits.items())}
    metrics_before["ood_macro_delta"] = 0.0
    metrics_after["ood_macro_delta"] = round(float(clean["ood_macro_delta"]), 6)

    notes = (clean.get("notes") or "").strip()
    lesson = notes if notes else (
        f"RSI cycle {clean['cycle_id']} ({clean['operator_used']}): "
        f"OOD macro delta {clean['ood_macro_delta']:+.4f}, promoted={clean['promoted']}."
    )
    if clean["promoted"]:
        guardrail = (
            f"Verified multi-seed win ({clean['operator_used']}); preserve eval engine and 20-suite firewall on follow-up cycles."
        )
    else:
        blocker_txt = ", ".join(clean["promotion_blockers"]) or "unpromoted"
        guardrail = (
            f"Do not promote {clean['operator_used']} without clearing blockers ({blocker_txt}); "
            "run 0-CU preflight, matched-engine eval, and paired sign tests first."
        )

    resolved_scope = scope if scope is not None else clean.get("scope")
    resolved_guard_ref = guard_ref if guard_ref is not None else clean.get("guard_ref")

    entry: dict[str, Any] = {
        "schema_version": SIM_SCHEMA_VERSION,
        "id": sim_id,
        "recorded_at": clean.get("recorded_at") or utc_now_iso(),
        "track": clean["track"],
        "run_id": clean["cycle_id"],
        "source_ref": f"RSI/{clean['cycle_id']}",
        "failure_tags": failure_tags,
        "operator_type": clean["operator_used"],
        "hypothesis": f"RSI cycle {clean['cycle_id']} applying {clean['operator_used']} from {clean['parent_checkpoint']}.",
        "params": params,
        "cost": dict(clean["cost"]),
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "verdict": verdict,
        "lesson": lesson,
        "guardrail": guardrail,
    }
    if resolved_scope is not None:
        entry["scope"] = resolved_scope
    if resolved_guard_ref is not None:
        entry["guard_ref"] = resolved_guard_ref
    return validate_sim_entry(entry)


def sync_cycles_to_sim(
    ledger_path: Path,
    sim_path: Path,
    *,
    default_scope: str | None = None,
    default_guard_ref: str | None = None,
) -> dict[str, Any]:
    """Idempotently sync all unsynced RSI cycles from ``ledger_path`` into ``sim_path``."""
    cycles = load_cycles(ledger_path)
    existing = load_sim(sim_path)
    known = {str(e.get("run_id") or "") for e in existing} | {str(e.get("source_ref") or "") for e in existing}

    written_ids: list[str] = []
    skipped = 0
    for cyc in cycles:
        cid = cyc["cycle_id"]
        if cid in known or f"RSI/{cid}" in known:
            skipped += 1
            continue
        sid = next_sim_id(existing)
        entry = cycle_to_sim_entry(
            cyc,
            sim_id=sid,
            scope=cyc.get("scope") or default_scope,
            guard_ref=cyc.get("guard_ref") or default_guard_ref,
        )
        clean_written = append_sim(sim_path, entry)
        existing.append(clean_written)
        known.add(cid)
        known.add(f"RSI/{cid}")
        written_ids.append(sid)

    return {
        "written": len(written_ids),
        "skipped": skipped,
        "written_ids": written_ids,
        "total_sim_entries": len(existing),
    }


# ---------------------------------------------------------------- Adaptive vs Fixed-Control comparison


def _summarize_control_arm(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    promoted_rows = [r for r in rows if r["promoted"]]
    chain_by_ckpt: dict[str, int] = {}
    chain_by_id: dict[str, int] = {}
    max_chain = 0
    for r in promoted_rows:
        parent_depth = max(
            chain_by_ckpt.get(r["parent_checkpoint"], 0),
            chain_by_id.get(r.get("parent_id") or "", 0),
            chain_by_ckpt.get(r.get("parent_id") or "", 0),
        )
        depth = parent_depth + 1
        chain_by_ckpt[r["candidate_checkpoint"]] = max(chain_by_ckpt.get(r["candidate_checkpoint"], 0), depth)
        chain_by_id[r["cycle_id"]] = max(chain_by_id.get(r["cycle_id"], 0), depth)
        if depth > max_chain:
            max_chain = depth

    promoted_cum_ood = math.fsum(float(r["ood_macro_delta"]) for r in promoted_rows)
    best_ood = max((float(r["ood_macro_delta"]) for r in rows), default=None)
    latest_ood = float(rows[-1]["ood_macro_delta"]) if rows else None

    cum_cost = {
        key: round(math.fsum(float(r["cost"][key]) for r in rows), 6)
        for key in ("cu", "usd", "credits")
    }
    has_compute_budget = any(r.get("compute_budget") is not None for r in rows)
    cum_budget = {
        key: sum(int((r.get("compute_budget") or {}).get(key, 0)) for r in rows)
        for key in _COMPUTE_BUDGET_KEYS
    }

    has_churn = any(
        r.get("newly_solved_count") is not None
        or r.get("lost_solved_count") is not None
        or r.get("retained_solved_count") is not None
        for r in rows
    )
    newly = sum(int(r.get("newly_solved_count") or 0) for r in rows)
    lost = sum(int(r.get("lost_solved_count") or 0) for r in rows)
    retained = sum(int(r.get("retained_solved_count") or 0) for r in rows)
    denom = lost + retained
    churn_rate = (round(lost / denom, 6) if denom > 0 else (0.0 if has_churn else None))

    outcome_counts: dict[str, int] = {}
    for r in rows:
        oc = str(r["outcome_class"])
        outcome_counts[oc] = outcome_counts.get(oc, 0) + 1

    return {
        "n_cycles": len(rows),
        "n_promoted": len(promoted_rows),
        "promoted_cycle_ids": [r["cycle_id"] for r in promoted_rows],
        "promoted_cumulative_ood_delta": round(promoted_cum_ood, 6),
        "best_ood_macro_delta": _round(best_ood),
        "latest_ood_macro_delta": _round(latest_ood),
        "cumulative_cost": cum_cost,
        "has_compute_budget": has_compute_budget,
        "cumulative_compute_budget": cum_budget,
        "churn": {
            "has_churn_telemetry": has_churn,
            "newly_solved_total": newly,
            "lost_solved_total": lost,
            "retained_solved_total": retained,
            "net_solved_gain": newly - lost,
            "churn_rate": churn_rate,
        },
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "max_chained_promotions": max_chain,
        "genuine_recursive_chaining": max_chain >= 2,
    }


def compare_adaptive_vs_fixed_control(
    adaptive_rows: Sequence[Mapping[str, Any]],
    control_rows: Sequence[Mapping[str, Any]],
    *,
    budget_tolerance: float = 0.15,
) -> dict[str, Any]:
    """Compare adaptive RSI cycles against equal-compute fixed-control cycles.

    Validates all records through ``validate_cycle`` (never trusting caller-supplied ``promoted``),
    checks budget parity across ``compute_budget`` (or cost CU/USD fallback), summarizes solution
    churn, and verifies whether genuine recursive chaining occurred (``>= 2`` chained promotions).
    """
    if budget_tolerance < 0 or not math.isfinite(budget_tolerance):
        raise ValueError("budget_tolerance must be a finite non-negative float")

    clean_adaptive = [validate_cycle(r) for r in adaptive_rows]
    clean_control = [validate_cycle(r) for r in control_rows]
    a_sum = _summarize_control_arm(clean_adaptive)
    c_sum = _summarize_control_arm(clean_control)

    budget_ratios: dict[str, float | None] = {}
    budget_matched = True
    if a_sum["has_compute_budget"] or c_sum["has_compute_budget"]:
        axes = [
            (k, a_sum["cumulative_compute_budget"][k], c_sum["cumulative_compute_budget"][k])
            for k in _COMPUTE_BUDGET_KEYS
        ]
    else:
        axes = [
            (k, a_sum["cumulative_cost"][k], c_sum["cumulative_cost"][k])
            for k in ("cu", "usd")
        ]

    compared_any = False
    for name, a_val, c_val in axes:
        if a_val == 0 and c_val == 0:
            continue
        compared_any = True
        if a_val == 0 or c_val == 0:
            budget_ratios[name] = None
            budget_matched = False
        else:
            ratio = a_val / c_val
            budget_ratios[name] = round(ratio, 6)
            if abs(ratio - 1.0) > budget_tolerance + _TOL:
                budget_matched = False
    if not compared_any:
        budget_matched = bool(clean_adaptive and clean_control)

    ood_diff = round(a_sum["promoted_cumulative_ood_delta"] - c_sum["promoted_cumulative_ood_delta"], 6)
    net_solved_diff = a_sum["churn"]["net_solved_gain"] - c_sum["churn"]["net_solved_gain"]
    a_cr, c_cr = a_sum["churn"]["churn_rate"], c_sum["churn"]["churn_rate"]
    churn_rate_diff = round(a_cr - c_cr, 6) if (a_cr is not None and c_cr is not None) else None

    if not budget_matched:
        verdict = "unmatched_budget"
    elif a_sum["n_promoted"] == 0 and c_sum["n_promoted"] == 0:
        verdict = "inconclusive"
    elif ood_diff > _TOL:
        verdict = "adaptive_win"
    elif ood_diff < -_TOL:
        verdict = "control_win"
    else:
        verdict = "tie"

    return {
        "schema_version": META_SCHEMA_VERSION,
        "adaptive": a_sum,
        "control": c_sum,
        "budget_tolerance": budget_tolerance,
        "budget_matched": budget_matched,
        "budget_ratios": budget_ratios,
        "ood_delta_diff": ood_diff,
        "net_solved_diff": net_solved_diff,
        "churn_rate_diff": churn_rate_diff,
        "max_chained_promotions": a_sum["max_chained_promotions"],
        "genuine_recursive_chaining": a_sum["genuine_recursive_chaining"],
        "verdict": verdict,
    }
