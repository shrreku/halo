"""Verifiable Train-Only Challenger Engine & Exact C1 Mutant-Kill Referee (R-Zero / Absolute Zero).

Converts zero-text diagnostic failure signatures (from train rollouts or eval-only
`repair_targets.jsonl` aggregate tags — NEVER raw eval prompts/replies) into targeted,
train-only policy amendments verified by:
1. Strict `split == "train"` enforcement
2. C1 sandbox AST validation (blocks `while`, `.insert`, `_` names, `import`, etc.)
3. Deterministic C1 execution & case-order invariance
4. AST Mutant-Kill verification (rejects trivial/constant-stub Challenger proposals)
5. Optional ALLOW/DENY polarity balance bounds on binary policies
6. Full overlap firewall check against all sealed evaluation splits
"""

from __future__ import annotations

import ast
import copy
import math
from collections import Counter
from typing import Any, Iterable

from policyforge.data_factory.consensus import Rejected, verified_outputs
from policyforge.data_factory.sources import Firewall, FirewallError, check_firewall, json_text
from policyforge.eval.b1 import exact_value, prepare_amendment
from policyforge.rules import run_rule, same_output
from policyforge.rules.sandbox import RuleError, validate as validate_sandbox_ast
from policyforge.world.generator import generate
from policyforge.world.types import EDIT_KINDS, Amendment

CHALLENGER_SCHEMA_VERSION = "policyforge-challenger-v1"

# Map zero-text failure tags (from diagnose_run.py / harvester.py) to target edit-kind boosts.
_TAG_TO_EDIT_KINDS: dict[str, tuple[str, ...]] = {
    "surgical_repair_logic": ("override", "exception", "boundary"),
    "allow_deny_skew": ("relax", "exception", "boundary"),
    "boundary": ("boundary",),
    "exception": ("exception",),
    "override": ("override",),
    "relax": ("relax",),
    "tighten": ("tighten",),
    "soft_overlong_or_2048_cap": ("override", "exception"),
    "hygiene_filter_ast_fence": ("boundary", "tighten"),
}

_CMP_FLIP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}


def challenger_frontier_reward(
    solver_pass_rate: float,
    *,
    mutant_kill_rate: float = 1.0,
    novelty: float = 1.0,
) -> float:
    """R-Zero competence-boundary Challenger reward: peaks at p=0.5, zero at p=0 or p=1."""
    if not (math.isfinite(solver_pass_rate) and math.isfinite(mutant_kill_rate) and math.isfinite(novelty)):
        raise ValueError("challenger reward inputs must be finite")
    p = max(0.0, min(1.0, float(solver_pass_rate)))
    mk = max(0.0, min(1.0, float(mutant_kill_rate)))
    nov = max(0.0, min(1.0, float(novelty)))
    return round(4.0 * p * (1.0 - p) * mk * nov, 6)


def generate_ast_mutants(source: str, outputs: list[Any], *, max_mutants: int = 8) -> list[tuple[str, str]]:
    """Produce structural AST mutants (boundary flips, branch swaps, constant stubs) of a reference rule."""
    tree = ast.parse(source)
    mutants: list[tuple[str, str]] = []
    seen: set[str] = {source.strip()}

    def _add(label: str, mod_tree: ast.AST) -> None:
        if len(mutants) >= max_mutants:
            return
        ast.fix_missing_locations(mod_tree)
        code = ast.unparse(mod_tree).strip()
        if code not in seen:
            try:
                validate_sandbox_ast(code)
            except RuleError:
                return
            seen.add(code)
            mutants.append((label, code))

    # 1. Constant-stub mutants (catches policies whose witnesses fail to span outcomes)
    for out in outputs[:2]:
        stub = f"def decide(case):\n    return {out!r}"
        if stub.strip() not in seen:
            seen.add(stub.strip())
            mutants.append((f"const_stub_{out}", stub))

    # 2. Comparison-operator boundary flips (< <-> <=, > <-> >=, == <-> !=)
    cmp_positions = [
        idx for idx, node in enumerate(ast.walk(tree)) if isinstance(node, ast.Compare) and len(node.ops) == 1
    ]
    for pos in cmp_positions:
        if len(mutants) >= max_mutants:
            break
        cloned = copy.deepcopy(tree)
        for idx, node in enumerate(ast.walk(cloned)):
            if idx == pos and isinstance(node, ast.Compare):
                op_cls = type(node.ops[0])
                if op_cls in _CMP_FLIP:
                    node.ops[0] = _CMP_FLIP[op_cls]()
                    _add(f"flip_cmp_{pos}", cloned)
                break

    # 3. Numeric constant perturbations (+1 / -1 on thresholds)
    const_positions = [
        idx
        for idx, node in enumerate(ast.walk(tree))
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value != 0
    ]
    for pos in const_positions:
        if len(mutants) >= max_mutants:
            break
        cloned = copy.deepcopy(tree)
        for idx, node in enumerate(ast.walk(cloned)):
            if idx == pos and isinstance(node, ast.Constant):
                node.value = node.value + 1
                _add(f"shift_const_{pos}", cloned)
                break

    return mutants[:max_mutants]


def evaluate_mutant_kill(
    source: str,
    cases: list[dict[str, Any]],
    expected: list[Any],
    outputs: list[Any],
    *,
    max_mutants: int = 8,
) -> tuple[float, int, int]:
    """Return `(kill_rate, killed, total)` for AST mutants executed against `(cases, expected)`."""
    mutants = generate_ast_mutants(source, outputs, max_mutants=max_mutants)
    if not mutants:
        return 0.0, 0, 0
    killed = 0
    for _label, code in mutants:
        res = run_rule(code, cases)
        if not res.ok or any(res.case_errors):
            killed += 1
            continue
        if any(not exact_value(got, want) for got, want in zip(res.outputs, expected, strict=True)):
            killed += 1
    return round(killed / len(mutants), 6), killed, len(mutants)


def verify_challenger_amendment(
    amendment: Amendment,
    *,
    firewall: Firewall,
    min_mutant_kill: float = 0.75,
    enforce_binary_balance: bool = False,
    allow_min: float = 0.35,
    allow_max: float = 0.65,
    max_mutants: int = 6,
) -> dict[str, Any]:
    """Exact C1 + Mutant-Kill + Firewall Referee for a Challenger-proposed amendment."""
    if amendment.split != "train":
        return {"accepted": False, "reason": f"split must be 'train', got {amendment.split!r}", "mutant_kill_rate": 0.0}
    if not amendment.pairs:
        return {"accepted": False, "reason": "amendment has no witness pairs", "mutant_kill_rate": 0.0}

    # 1. Firewall gate before execution
    try:
        check_firewall(firewall, amendment=amendment)
    except FirewallError as err:
        return {"accepted": False, "reason": f"firewall rejected: {err}", "mutant_kill_rate": 0.0}

    # 2. Sandbox AST validation on both versions
    for ver_name in ("old", "new"):
        ver = getattr(amendment, ver_name)
        try:
            validate_sandbox_ast(ver.reference)
        except RuleError as err:
            return {"accepted": False, "reason": f"{ver_name} sandbox AST invalid: {err}", "mutant_kill_rate": 0.0}

    # 3. Exact B1 pair-role contract validation + witness execution
    try:
        prepare_amendment(amendment)
    except ValueError as err:
        return {"accepted": False, "reason": f"B1 pair-role validation failed: {err}", "mutant_kill_rate": 0.0}

    case_map = {json_text(c): c for pair in amendment.pairs for c in (pair.changed, pair.unchanged)}
    cases = [case_map[k] for k in sorted(case_map)]
    try:
        old_truth = verified_outputs(amendment.old.reference, cases, amendment.old.outputs)
        new_truth = verified_outputs(amendment.new.reference, cases, amendment.new.outputs)
    except Rejected as err:
        return {"accepted": False, "reason": f"C1 verification rejected: {err}", "mutant_kill_rate": 0.0}

    if amendment.edit_kind != "rewrite":
        changed_count = sum(1 for o, n in zip(old_truth, new_truth, strict=True) if not exact_value(o, n))
        unchanged_count = len(cases) - changed_count
        if changed_count == 0 or unchanged_count == 0:
            return {
                "accepted": False,
                "reason": f"degenerate amendment: changed={changed_count}, unchanged={unchanged_count}",
                "mutant_kill_rate": 0.0,
            }

    # 4. Optional binary ALLOW/DENY polarity balance check
    binary_balance: float | None = None
    if len(amendment.new.outputs) == 2:
        pos_label = amendment.new.outputs[0]
        pos_count = sum(1 for val in new_truth if same_output(val, pos_label))
        binary_balance = round(pos_count / len(new_truth), 4)
        if enforce_binary_balance and not (allow_min <= binary_balance <= allow_max):
            return {
                "accepted": False,
                "reason": f"binary polarity {binary_balance:.3f} outside [{allow_min}, {allow_max}]",
                "mutant_kill_rate": 0.0,
                "binary_balance": binary_balance,
            }

    # 5. Mutant-kill gate across old & new rules
    old_mk, old_k, old_n = evaluate_mutant_kill(
        amendment.old.reference, cases, old_truth, amendment.old.outputs, max_mutants=max_mutants
    )
    new_mk, new_k, new_n = evaluate_mutant_kill(
        amendment.new.reference, cases, new_truth, amendment.new.outputs, max_mutants=max_mutants
    )
    total_m = old_n + new_n
    kill_rate = round((old_k + new_k) / total_m, 6) if total_m > 0 else 0.0
    if kill_rate < min_mutant_kill:
        return {
            "accepted": False,
            "reason": f"mutant_kill_rate {kill_rate:.3f} < {min_mutant_kill:.3f}",
            "mutant_kill_rate": kill_rate,
            "killed": old_k + new_k,
            "total_mutants": total_m,
        }

    return {
        "accepted": True,
        "reason": "ok",
        "mutant_kill_rate": kill_rate,
        "killed": old_k + new_k,
        "total_mutants": total_m,
        "binary_balance": binary_balance,
        "n_cases": len(cases),
    }


def plan_edit_kind_weights(failure_tag_counts: dict[str, int]) -> dict[str, float]:
    """Convert zero-text failure tag counts into normalized edit-kind sampling weights."""
    non_rewrite = [k for k in EDIT_KINDS if k != "rewrite"]
    scores: Counter[str] = Counter({k: 1.0 for k in non_rewrite})
    for tag, count in (failure_tag_counts or {}).items():
        if count <= 0:
            continue
        targets = _TAG_TO_EDIT_KINDS.get(tag, ())
        for kind in targets:
            if kind in scores:
                scores[kind] += float(count) / len(targets)
    total = sum(scores.values())
    return {k: round(scores[k] / total, 4) for k in non_rewrite}


def _allocate_weighted_quotas(weights: dict[str, float], available_kinds: list[str], count: int) -> dict[str, int]:
    """Allocate integer quotas summing to ``count`` via Hamilton largest-remainder method."""
    if count <= 0 or not available_kinds:
        return {k: 0 for k in available_kinds}
    positive = {k: max(0.0, float(weights.get(k, 0.0))) for k in available_kinds}
    total_w = sum(positive.values())
    if total_w <= 0.0:
        positive = {k: 1.0 for k in available_kinds}
        total_w = float(len(available_kinds))
    exact = {k: (count * positive[k] / total_w) for k in available_kinds}
    quotas = {k: int(math.floor(exact[k])) for k in available_kinds}
    remainder = count - sum(quotas.values())
    if remainder > 0:
        ranked = sorted(
            available_kinds,
            key=lambda k: (-(exact[k] - quotas[k]), -positive[k], k),
        )
        for k in ranked[:remainder]:
            quotas[k] += 1
    return quotas


def mine_targeted_train_amendments(
    *,
    failure_tag_counts: dict[str, int],
    count: int,
    seed: int,
    firewall: Firewall,
    min_mutant_kill: float = 0.75,
    enforce_binary_balance: bool = False,
    seed_amendments: Iterable[Amendment] | None = None,
) -> dict[str, Any]:
    """Synthesize or filter C1+mutant-kill verified train-only amendments using proportional tag quotas.

    When ``seed_amendments`` is provided, mines directly from those hard train-only amendments
    (enforcing ``split == "train"`` on every candidate before filtering) instead of the default
    synthetic ``world.generator`` pool.
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    weights = plan_edit_kind_weights(failure_tag_counts)

    if seed_amendments is not None:
        raw_pool = list(seed_amendments)
        for idx, cand in enumerate(raw_pool):
            if cand.split != "train":
                raise ValueError(
                    f"eval-boundary violation: seed_amendments[{idx}] ({cand.id!r}) has split={cand.split!r}; "
                    "only split == 'train' amendments are allowed"
                )
        candidates = [a for a in raw_pool if a.edit_kind != "rewrite"]
        source_mode = "seed_amendments"
    else:
        # Oversample enough candidates so heavily weighted edit kinds can fulfill their proportional quotas.
        pool_size = max(count * 12, 60)
        candidates = [a for a in generate("train", pool_size, seed=seed) if a.edit_kind != "rewrite"]
        source_mode = "world_generator"

    # Sort candidates by targeted edit-kind weight descending (stable deterministic tie-break by id).
    candidates.sort(key=lambda a: (-weights.get(a.edit_kind, 0.0), a.id))

    accepted: list[Amendment] = []
    verdicts: list[dict[str, Any]] = []
    rejections: Counter[str] = Counter()
    fw_rejected = 0

    by_kind: dict[str, list[Amendment]] = {}
    for cand in candidates:
        by_kind.setdefault(cand.edit_kind, []).append(cand)
    ordered_kinds = sorted(by_kind, key=lambda k: (-weights.get(k, 0.0), k))
    quotas = _allocate_weighted_quotas(weights, ordered_kinds, count)

    cursor = {k: 0 for k in ordered_kinds}
    accepted_by_kind: Counter[str] = Counter()

    def _draw_one(kind: str) -> bool:
        nonlocal fw_rejected
        bucket = by_kind[kind]
        while cursor[kind] < len(bucket):
            cand = bucket[cursor[kind]]
            cursor[kind] += 1
            verdict = verify_challenger_amendment(
                cand,
                firewall=firewall,
                min_mutant_kill=min_mutant_kill,
                enforce_binary_balance=enforce_binary_balance,
            )
            if verdict["accepted"]:
                accepted.append(cand)
                accepted_by_kind[kind] += 1
                verdicts.append({"id": cand.id, "family": cand.family, "edit_kind": cand.edit_kind, **verdict})
                return True
            reason = verdict["reason"]
            if "firewall" in reason.lower():
                fw_rejected += 1
            rejections[reason.split(":")[0]] += 1
        return False

    # Pass 1: fulfill exact proportional weighted quotas per edit kind (interleaved across active kinds).
    while len(accepted) < count:
        progressed = False
        for kind in ordered_kinds:
            if len(accepted) >= count:
                break
            if accepted_by_kind[kind] >= quotas[kind]:
                continue
            if _draw_one(kind):
                progressed = True
        if not progressed:
            break

    # Pass 2: deterministic backfill in priority order if a high-weight kind exhausted its candidates.
    while len(accepted) < count:
        progressed = False
        for kind in ordered_kinds:
            if len(accepted) >= count:
                break
            if _draw_one(kind):
                progressed = True
        if not progressed:
            break

    return {
        "schema_version": CHALLENGER_SCHEMA_VERSION,
        "amendments": accepted,
        "verdicts": verdicts,
        "receipt": {
            "requested": count,
            "accepted": len(accepted),
            "seed": seed,
            "source_mode": source_mode,
            "edit_kind_weights": weights,
            "target_edit_kind_quotas": quotas,
            "accepted_edit_kinds": dict(Counter(a.edit_kind for a in accepted)),
            "mean_mutant_kill_rate": round(
                sum(v["mutant_kill_rate"] for v in verdicts) / len(verdicts), 6
            ) if verdicts else 0.0,
            "firewall_rejected": fw_rejected,
            "rejections": dict(rejections),
        },
    }
