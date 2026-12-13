"""Wake rollout partitioner and 0/8 Dream Queue harvester.

Splits train-only rollout groups into three operational buckets:
- ``mastered`` (``pass_rate >= high_thresh``): retire to low-weight replay anchors.
- ``frontier`` (``low_thresh <= pass_rate < high_thresh``): active Online DAPO / MaxRL fuel,
  ranked by R-Zero frontier utility ``4 * p * (1 - p)``.
- ``dream_queue`` (``pass_rate < low_thresh``, e.g., ``0/8`` zero-spread hard prompts):
  harvested with exact C1 counterexamples, sandbox error taxonomy, and closest near-miss
  attempt for native-voice privileged self-rewrite and offline ``self_distill.py``.

Strictly enforces ``split == "train"`` and the overlap firewall on every row.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Any, Iterable

from policyforge.data_factory.consensus import Rejected, verified_outputs
from policyforge.data_factory.sources import Firewall, check_firewall, json_text
from policyforge.eval.b1 import admissible, exact_value, prepare_amendment
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rl.online_grpo import (
    MAX_PAIRS,
    TRACKS as ONLINE_GRPO_TRACKS,
    _payload as online_grpo_payload,
    fresh_pairs as online_fresh_pairs,
    training_prompt as online_training_prompt,
)
from policyforge.rules import run_rule
from policyforge.rules.sandbox import RuleError, validate as validate_sandbox_ast
from policyforge.world.types import Amendment
from dataclasses import replace

HARVESTER_SCHEMA_VERSION = "policyforge-wake-harvest-v1"


def classify_failure_reply(reply: str) -> str:
    """Deterministically tag why a single rollout reply failed static/sandbox checks."""
    text = (reply or "").strip()
    if not text:
        return "empty_reply"
    if "``````" in text:
        return "six_backticks"
    if text.count("```") == 1:
        return "unclosed_fence"
    program = extract_program(text)
    if program is None:
        return "no_program"
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return "syntax_error"
    if any(isinstance(node, ast.While) for node in ast.walk(tree)):
        return "while_loop"
    try:
        validate_sandbox_ast(program)
    except RuleError as err:
        msg = str(err).lower()
        if ".insert" in msg:
            return "disallowed_attribute_insert"
        if "private and dunder" in msg:
            return "private_dunder_name"
        if "import" in msg:
            return "disallowed_import"
        if "attribute" in msg:
            return "disallowed_attribute"
        return "sandbox_ast_other"
    return "logic_or_runtime_error"


def _sample_counterexamples(
    reply: str,
    amendment: Amendment,
    version_name: str,
    *,
    limit: int = 4,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Run C1 on amendment witnesses for one reply; returns (counterexamples, n_failures, executable)."""
    version = getattr(amendment, version_name)
    case_map: dict[str, tuple[dict[str, Any], str]] = {}
    for pair in amendment.pairs:
        case_map.setdefault(json_text(pair.changed), (pair.changed, "changed"))
        case_map.setdefault(json_text(pair.unchanged), (pair.unchanged, "unchanged"))
    ordered = [case_map[k] for k in sorted(case_map)]
    cases = [c for c, _ in ordered]
    roles = [r for _, r in ordered]
    if not cases:
        return [], 0, False
    expected = verified_outputs(version.reference, cases, version.outputs)
    program = extract_program(reply)
    if not program:
        ex = [
            {"case": cases[i], "expected": expected[i], "observed": None, "error": "no_program", "role": roles[i]}
            for i in range(min(limit, len(cases)))
        ]
        return ex, len(cases), False
    try:
        result = run_rule(program, cases)
    except (ValueError, UnicodeError, RecursionError):
        ex = [
            {"case": cases[i], "expected": expected[i], "observed": None, "error": "sandbox_exception", "role": roles[i]}
            for i in range(min(limit, len(cases)))
        ]
        return ex, len(cases), False
    if not result.ok:
        ex = [
            {"case": cases[i], "expected": expected[i], "observed": None, "error": result.error or "invalid_rule", "role": roles[i]}
            for i in range(min(limit, len(cases)))
        ]
        return ex, len(cases), False
    failures: list[dict[str, Any]] = []
    any_error = False
    for case, role, want, got, err in zip(cases, roles, expected, result.outputs, result.case_errors, strict=True):
        if err or not admissible(got, version.outputs):
            any_error = True
            failures.append({"case": case, "expected": want, "observed": None, "error": err or "inadmissible", "role": role})
        elif not exact_value(got, want):
            failures.append({"case": case, "expected": want, "observed": got, "error": None, "role": role})
    return failures[:limit], len(failures), not any_error


def _parse_group_key(group: dict[str, Any]) -> tuple[str, str]:
    aid = group.get("amendment_id")
    ver = group.get("version")
    if aid and ver:
        return str(aid), str(ver)
    gid = str(group.get("group_id") or "")
    if "#" in gid:
        left, right = gid.rsplit("#", 1)
        return left, right
    if "/" in gid and gid.rsplit("/", 1)[1] in ("old", "new"):
        left, right = gid.rsplit("/", 1)
        return left, right
    raise ValueError(f"cannot determine (amendment_id, version) from group {gid!r}")


def _assert_train_split(obj: dict[str, Any], context: str) -> None:
    for field_name in ("split", "amendment_split"):
        val = obj.get(field_name)
        if val is not None and str(val) != "train":
            raise ValueError(
                f"eval-boundary violation: {context} declares non-train {field_name}={val!r}"
            )


def _sample_c1_outcome(sample: dict[str, Any], *, pass_cutoff: float) -> tuple[bool, float, float]:
    """Return (c1_passed, c1_rate, shaped_reward) without confusing shaped rewards for C1 pass/fail."""
    raw_shaped = sample.get("shaped_reward")
    if raw_shaped is None:
        raw_shaped = sample.get("reward")
    exec_flag = sample.get("executable")

    explicit_c1 = sample.get("c1_rate")
    if explicit_c1 is None:
        explicit_c1 = sample.get("own_pass_rate")
    if explicit_c1 is None:
        explicit_c1 = sample.get("pairs")

    explicit_passed = sample.get("passed")
    if explicit_passed is None:
        explicit_passed = sample.get("c1_passed")

    if explicit_c1 is not None:
        c1_rate = float(explicit_c1)
        if explicit_passed is not None:
            passed = bool(explicit_passed) and (exec_flag is not False)
        else:
            passed = (exec_flag is not False) and (c1_rate >= pass_cutoff)
    elif explicit_passed is not None:
        passed = bool(explicit_passed) and (exec_flag is not False)
        c1_rate = 1.0 if passed else 0.0
    elif raw_shaped is not None:
        c1_rate = float(raw_shaped)
        passed = (exec_flag is not False) and (c1_rate >= pass_cutoff)
    else:
        c1_rate = 0.0
        passed = False

    shaped_reward = float(raw_shaped) if raw_shaped is not None else c1_rate
    return passed, c1_rate, shaped_reward


def _build_frontier_grpo_fields(amendment: Amendment, version_name: str, *, track: str) -> tuple[list[dict[str, str]], str | None]:
    """Build Halo online GRPO/DAPO `prompt` chat messages and C1 `answer` payload for a train frontier row."""
    version = getattr(amendment, version_name)
    prompt_msgs = [{"role": "user", "content": online_training_prompt(version.compiler_view(), track)}]
    if amendment.edit_kind == "rewrite" or not amendment.pairs:
        return prompt_msgs, None
    for candidate_pairs in (amendment.pairs[:MAX_PAIRS],):
        try:
            checked = prepare_amendment(replace(amendment, pairs=candidate_pairs))
            answer = online_grpo_payload(amendment, version_name, checked.cases, checked.references[version_name].decisions)
            return prompt_msgs, answer
        except (Rejected, ValueError):
            pass
    try:
        fpairs = online_fresh_pairs(amendment, seed=303)
        checked = prepare_amendment(replace(amendment, pairs=fpairs))
        answer = online_grpo_payload(amendment, version_name, checked.cases, checked.references[version_name].decisions)
        return prompt_msgs, answer
    except (Rejected, ValueError):
        return prompt_msgs, None


def harvest_wake_rollouts(
    groups: Iterable[dict[str, Any]],
    amendments_by_id: dict[str, Amendment],
    *,
    firewall: Firewall,
    low_thresh: float = 0.125,
    high_thresh: float = 0.875,
    pass_reward_cutoff: float = 0.999,
    max_counterexamples: int = 4,
    track: str = "qwen",
) -> dict[str, Any]:
    """Partition train rollout groups into mastered, frontier, and 0/8 dream_queue."""
    if track not in ONLINE_GRPO_TRACKS:
        raise ValueError(
            f"unknown PolicyForge GRPO track {track!r}; expected one of {ONLINE_GRPO_TRACKS}"
        )
    if not (0.0 < low_thresh < high_thresh <= 1.0):
        raise ValueError(f"require 0 < low_thresh < high_thresh <= 1, got ({low_thresh}, {high_thresh})")

    mastered: list[dict[str, Any]] = []
    frontier: list[dict[str, Any]] = []
    dream_queue: list[dict[str, Any]] = []
    global_errors: Counter[str] = Counter()
    skipped: Counter[str] = Counter()

    for group in groups:
        aid, version_name = _parse_group_key(group)
        _assert_train_split(group, f"rollout group {aid!r}/{version_name!r}")
        if version_name not in ("old", "new"):
            skipped["invalid_version"] += 1
            continue
        amendment = amendments_by_id.get(aid)
        if amendment is None:
            skipped["missing_amendment"] += 1
            continue
        if amendment.split != "train":
            raise ValueError(
                f"eval-boundary violation: Wake harvester accepts split=='train' only, "
                f"got split={amendment.split!r} for {aid!r}"
            )
        samples = group.get("samples") or group.get("completions") or []
        if not samples:
            skipped["empty_group"] += 1
            continue

        texts: list[str] = []
        passed_flags: list[bool] = []
        c1_rates: list[float] = []
        shaped_rewards: list[float] = []
        for s in samples:
            if isinstance(s, str):
                texts.append(s)
                passed_flags.append(False)
                c1_rates.append(0.0)
                shaped_rewards.append(0.0)
            else:
                _assert_train_split(s, f"rollout sample in {aid!r}/{version_name!r}")
                texts.append(str(s.get("text") or s.get("content") or ""))
                passed, c1_r, shaped_r = _sample_c1_outcome(s, pass_cutoff=pass_reward_cutoff)
                passed_flags.append(passed)
                c1_rates.append(c1_r)
                shaped_rewards.append(shaped_r)

        # Strictly firewall amendment and all rollout completions against eval anchors.
        check_firewall(firewall, *texts, amendment=amendment)

        n = len(texts)
        n_pass = sum(1 for p in passed_flags if p)
        pass_rate = n_pass / n
        frontier_util = round(4.0 * pass_rate * (1.0 - pass_rate), 6)
        mean_c1 = round(sum(c1_rates) / n, 6)
        mean_rew = round(sum(shaped_rewards) / n, 6)

        base_record = {
            "schema_version": HARVESTER_SCHEMA_VERSION,
            "task_key": f"{aid}/{version_name}",
            "key": f"{aid}/{version_name}",
            "amendment_id": aid,
            "version": version_name,
            "split": "train",
            "family": amendment.family,
            "edit_kind": amendment.edit_kind,
            "n_samples": n,
            "n_pass": n_pass,
            "pass_rate": round(pass_rate, 6),
            "mean_c1_rate": mean_c1,
            "mean_reward": mean_rew,
            "frontier_utility": frontier_util,
        }

        if pass_rate >= high_thresh:
            mastered.append(base_record)
        elif pass_rate >= low_thresh:
            prompt_msgs, answer_payload = _build_frontier_grpo_fields(amendment, version_name, track=track)
            if answer_payload is None:
                skipped["frontier_unbuildable_grpo_payload"] += 1
                continue
            frontier_row = {
                **base_record,
                "track": track,
                "prompt": prompt_msgs,
                "answer": answer_payload,
            }
            check_firewall(firewall, prompt_msgs[0]["content"], amendment=amendment)
            frontier.append(frontier_row)
        else:
            # 0/8 (or < low_thresh) zero-spread hard failure -> harvest for Dream!
            err_counts: Counter[str] = Counter()
            best_idx = max(range(n), key=lambda idx: (c1_rates[idx], shaped_rewards[idx], -len(texts[idx])))
            for txt, is_pass in zip(texts, passed_flags, strict=True):
                if not is_pass:
                    tag = classify_failure_reply(txt)
                    err_counts[tag] += 1
                    global_errors[tag] += 1
            best_reply = texts[best_idx]
            try:
                counterexamples, n_fail, is_exec = _sample_counterexamples(
                    best_reply, amendment, version_name, limit=max_counterexamples
                )
            except Rejected:
                counterexamples, n_fail, is_exec = [], 0, False
            version = getattr(amendment, version_name)
            prompt_text = compiler_prompt(version.compiler_view())
            check_firewall(firewall, prompt_text, version.reference, amendment=amendment)
            dream_queue.append(
                {
                    **base_record,
                    "prompt": prompt_text,
                    "reference_program": version.reference,
                    "closest_failed_reply": best_reply,
                    "closest_executable": is_exec,
                    "closest_n_failures": n_fail,
                    "counterexamples": counterexamples,
                    "error_taxonomy": dict(sorted(err_counts.items())),
                }
            )

    frontier.sort(key=lambda r: (-r["frontier_utility"], r["task_key"]))
    dream_queue.sort(key=lambda r: (r["closest_n_failures"], -r["mean_c1_rate"], -r["mean_reward"], r["task_key"]))

    return {
        "schema_version": HARVESTER_SCHEMA_VERSION,
        "split": "train",
        "summary": {
            "split": "train",
            "total_groups": len(mastered) + len(frontier) + len(dream_queue),
            "mastered_count": len(mastered),
            "frontier_count": len(frontier),
            "dream_queue_count": len(dream_queue),
            "skipped": dict(sorted(skipped.items())),
            "dream_error_taxonomy": dict(global_errors.most_common()),
        },
        "mastered": mastered,
        "frontier": frontier,
        "dream_queue": dream_queue,
    }


def join_e4_samples_and_rewards(
    sample_rows: Iterable[dict[str, Any]],
    reward_rows: Iterable[dict[str, Any]],
    *,
    arm: str = "edit_targeted",
) -> list[dict[str, Any]]:
    """Join saved E4 `samples.jsonl` and `rewards.jsonl` into canonical Wake rollout groups.

    Uses ``own_pass_rate`` and ``executable`` for C1 accuracy (never substituting opposite-version-discounted
    pair ``rewards`` for C1 correctness) while preserving ``shaped_reward`` separately.
    """
    by_gid = {str(row["group_id"]): row for row in sample_rows}
    joined: list[dict[str, Any]] = []
    for rrow in reward_rows:
        gid = str(rrow["group_id"])
        srow = by_gid.get(gid)
        if srow is None:
            continue
        _assert_train_split(rrow, f"E4 reward row {gid!r}")
        _assert_train_split(srow, f"E4 sample row {gid!r}")
        arm_payload = (rrow.get("arms") or {}).get(arm)
        if not arm_payload:
            continue
        shaped_rewards = arm_payload.get("rewards") or []
        own_pass_rates = arm_payload.get("own_pass_rate")
        if own_pass_rates is None:
            raise ValueError(
                f"E4 arm {arm!r} on group {gid!r} is missing 'own_pass_rate'; "
                "refusing to confuse pair-discounted 'rewards' with C1 accuracy"
            )
        samples = srow.get("samples") or []
        if len(own_pass_rates) != len(samples) or (shaped_rewards and len(shaped_rewards) != len(samples)):
            continue
        for idx, s in enumerate(samples):
            if isinstance(s, dict):
                _assert_train_split(s, f"E4 sample {gid!r}[{idx}]")
        exec_flags = arm_payload.get("executable")
        if exec_flags is None or len(exec_flags) != len(samples):
            exec_flags = [float(r) > 0.0 for r in own_pass_rates]
        if not shaped_rewards:
            shaped_rewards = list(own_pass_rates)

        split = rrow.get("split") or srow.get("split")
        group_entry: dict[str, Any] = {
            "group_id": gid,
            "edit_kind": rrow.get("edit_kind"),
            "version": rrow.get("version"),
            "samples": [
                {
                    "text": s.get("text", ""),
                    "c1_rate": float(c1_r),
                    "own_pass_rate": float(c1_r),
                    "executable": bool(is_exec),
                    "passed": bool(is_exec) and float(c1_r) >= 0.999,
                    "shaped_reward": float(sh_r),
                    "reward": float(sh_r),
                }
                for s, c1_r, sh_r, is_exec in zip(samples, own_pass_rates, shaped_rewards, exec_flags, strict=True)
            ],
        }
        if split is not None:
            group_entry["split"] = split
        joined.append(group_entry)
    return joined
