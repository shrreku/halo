"""Method 2: Cross-Version Amendment Hard-Negative Preference Pair Builder.

Constructs bidirectional verified preference pairs from training-split policy amendments:
- ``(prompt=new, chosen=code_new, rejected=code_old)``
- ``(prompt=old, chosen=code_old, rejected=code_new)``

Strictly enforces ``split == "train"`` (Rule 1 eval boundary) and non-identical executable
C1 programs (skipping no-op rewrites and unverified pairs).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules.sandbox import RuleError, run_rule, validate
from policyforge.rules.scoring import same_output
from policyforge.world.types import Amendment, check_training_split


def _as_prompt_messages(prompt: Any) -> list[dict[str, str]]:
    if isinstance(prompt, list):
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in prompt]
    return [{"role": "user", "content": str(prompt)}]


def _format_completion(code_or_reply: str) -> str:
    text = str(code_or_reply).strip()
    if extract_program(text) is not None:
        return text
    return f"```python\n{text}\n```"


def _extract_source(code_or_reply: str) -> str:
    extracted = extract_program(str(code_or_reply))
    return extracted.strip() if extracted is not None else str(code_or_reply).strip()


def _canonical_code(source: str) -> str:
    lines = [line.rstrip() for line in source.strip().splitlines()]
    return "\n".join(lines).strip()


def _unpack_record(
    record: Amendment | Mapping[str, Any],
    *,
    prompt_mode: str,
) -> dict[str, Any]:
    """Normalize an ``Amendment``, serialized amendment dict, or flat train record."""
    if isinstance(record, Amendment):
        amend = record
        return {
            "id": amend.id,
            "split": amend.split,
            "family": amend.family,
            "edit_kind": amend.edit_kind,
            "prompt_old": compiler_prompt(amend.old.compiler_view(), prompt_mode=prompt_mode),
            "prompt_new": compiler_prompt(amend.new.compiler_view(), prompt_mode=prompt_mode),
            "code_old": amend.old.reference,
            "code_new": amend.new.reference,
            "reference_old": amend.old.reference,
            "reference_new": amend.new.reference,
            "changed_cases": [p.changed for p in amend.pairs],
            "unchanged_cases": [p.unchanged for p in amend.pairs],
            "expected_changed_old": None,
            "expected_changed_new": None,
            "expected_unchanged": None,
            "is_reference_amendment": True,
        }

    if not isinstance(record, Mapping):
        raise TypeError(f"Unsupported train record type {type(record).__name__}")

    split = record.get("split")
    if not isinstance(split, str):
        raise ValueError(f"Record {record.get('id', '<unknown>')!r} is missing string 'split' (must be 'train')")

    if "old" in record and "new" in record and isinstance(record["old"], Mapping) and isinstance(record["new"], Mapping):
        amend = Amendment.from_dict(dict(record))
        return _unpack_record(amend, prompt_mode=prompt_mode)

    prompt_old = record.get("prompt_old", record.get("old_prompt"))
    prompt_new = record.get("prompt_new", record.get("new_prompt"))
    code_old = record.get(
        "code_old",
        record.get("old_code", record.get("old_completion", record.get("old_response"))),
    )
    code_new = record.get(
        "code_new",
        record.get("new_code", record.get("new_completion", record.get("new_response"))),
    )
    if not all(v is not None for v in (prompt_old, prompt_new, code_old, code_new)):
        raise ValueError(
            f"Record {record.get('id', '<unknown>')!r} must provide prompt_old/prompt_new/code_old/code_new "
            "or an Amendment structure"
        )

    pairs = record.get("pairs") or []
    changed_cases = list(record.get("changed_cases") or [p["changed"] for p in pairs if isinstance(p, Mapping) and "changed" in p])
    unchanged_cases = list(record.get("unchanged_cases") or [p["unchanged"] for p in pairs if isinstance(p, Mapping) and "unchanged" in p])
    reference_old = record.get("reference_old")
    reference_new = record.get("reference_new")
    expected_changed_old = record.get("expected_changed_old")
    expected_changed_new = record.get("expected_changed_new")
    expected_unchanged = record.get("expected_unchanged")
    if expected_changed_old is None and pairs and all(isinstance(p, Mapping) and "expected_old" in p for p in pairs):
        expected_changed_old = [p["expected_old"] for p in pairs]
    if expected_changed_new is None and pairs and all(isinstance(p, Mapping) and "expected_new" in p for p in pairs):
        expected_changed_new = [p["expected_new"] for p in pairs]
    if expected_unchanged is None and pairs and all(isinstance(p, Mapping) and "expected_unchanged" in p for p in pairs):
        expected_unchanged = [p["expected_unchanged"] for p in pairs]
    return {
        "id": str(record.get("id", "")),
        "split": split,
        "family": str(record.get("family", "")),
        "edit_kind": str(record.get("edit_kind", "")),
        "prompt_old": prompt_old,
        "prompt_new": prompt_new,
        "code_old": str(code_old),
        "code_new": str(code_new),
        "reference_old": None if reference_old is None else str(reference_old),
        "reference_new": None if reference_new is None else str(reference_new),
        "changed_cases": changed_cases,
        "unchanged_cases": unchanged_cases,
        "expected_changed_old": expected_changed_old,
        "expected_changed_new": expected_changed_new,
        "expected_unchanged": expected_unchanged,
        "is_reference_amendment": False,
    }


def _verify_cross_version_programs(
    source_old: str,
    source_new: str,
    *,
    changed_cases: list[dict[str, Any]],
    unchanged_cases: list[dict[str, Any]],
    reference_old: str | None = None,
    reference_new: str | None = None,
    expected_changed_old: list[Any] | None = None,
    expected_changed_new: list[Any] | None = None,
    expected_unchanged: list[Any] | None = None,
    is_reference_amendment: bool = False,
) -> bool:
    """Confirm both programs pass C1 static validation AND match ground truth (Rule 2: execution is the label)."""
    try:
        validate(source_old)
        validate(source_new)
    except RuleError:
        return False

    if not changed_cases:
        if not is_reference_amendment:
            raise ValueError(
                "Flat cross-version records must provide witness 'changed_cases' (or 'pairs') and ground-truth "
                "reference programs or expected outputs so C1 execution can verify every label (AGENTS Rule 2)."
            )
        return True

    # Resolve ground-truth expected outputs on changed + unchanged cases.
    if reference_old is not None and reference_new is not None:
        try:
            validate(reference_old)
            validate(reference_new)
        except RuleError:
            return False
        ref_old_ch = run_rule(reference_old, changed_cases)
        ref_new_ch = run_rule(reference_new, changed_cases)
        if not (ref_old_ch.ok and ref_new_ch.ok):
            return False
        if any(e is not None for e in ref_old_ch.case_errors) or any(e is not None for e in ref_new_ch.case_errors):
            return False
        expected_changed_old = list(ref_old_ch.outputs)
        expected_changed_new = list(ref_new_ch.outputs)
        if unchanged_cases:
            ref_old_un = run_rule(reference_old, unchanged_cases)
            ref_new_un = run_rule(reference_new, unchanged_cases)
            if not (ref_old_un.ok and ref_new_un.ok):
                return False
            if any(e is not None for e in ref_old_un.case_errors) or any(e is not None for e in ref_new_un.case_errors):
                return False
            if not all(same_output(a, b) for a, b in zip(ref_old_un.outputs, ref_new_un.outputs, strict=True)):
                return False
            expected_unchanged = list(ref_old_un.outputs)
    elif expected_changed_old is None or expected_changed_new is None:
        raise ValueError(
            "Flat cross-version records must provide ground-truth 'reference_old'/'reference_new' or "
            "'expected_changed_old'/'expected_changed_new' outputs (AGENTS Rule 2: execution is the label)."
        )

    if len(expected_changed_old) != len(changed_cases) or len(expected_changed_new) != len(changed_cases):
        return False

    res_old = run_rule(source_old, changed_cases)
    res_new = run_rule(source_new, changed_cases)
    if not (res_old.ok and res_new.ok):
        return False
    if any(err is not None for err in res_old.case_errors) or any(err is not None for err in res_new.case_errors):
        return False

    # Rule 2: each candidate MUST match its own ground truth 100% on changed cases.
    if not all(same_output(got, exp) for got, exp in zip(res_old.outputs, expected_changed_old, strict=True)):
        return False
    if not all(same_output(got, exp) for got, exp in zip(res_new.outputs, expected_changed_new, strict=True)):
        return False

    # Verify unchanged cases when present.
    if unchanged_cases:
        if expected_unchanged is None or len(expected_unchanged) != len(unchanged_cases):
            return False
        res_old_u = run_rule(source_old, unchanged_cases)
        res_new_u = run_rule(source_new, unchanged_cases)
        if not (res_old_u.ok and res_new_u.ok):
            return False
        if any(e is not None for e in res_old_u.case_errors) or any(e is not None for e in res_new_u.case_errors):
            return False
        if not all(same_output(got, exp) for got, exp in zip(res_old_u.outputs, expected_unchanged, strict=True)):
            return False
        if not all(same_output(got, exp) for got, exp in zip(res_new_u.outputs, expected_unchanged, strict=True)):
            return False

    # At least one changed witness must actually separate old vs new so the pair is non-degenerate.
    return any(
        not same_output(o_val, n_val)
        for o_val, n_val in zip(res_old.outputs, res_new.outputs, strict=True)
    )


def build_cross_version_pairs(
    train_records: Iterable[Amendment | Mapping[str, Any]],
    *,
    prompt_mode: str = "zero_shot",
    verify_c1: bool = True,
) -> list[dict[str, Any]]:
    """Build bidirectional verified Cross-Version Amendment hard-negative SMPO pairs.

    Strictly enforces ``split == "train"`` on every record (raising ``ValueError`` on any
    eval/dev/screen/heldout split) and skips records whose old and new programs are identical
    or fail C1 verification.
    """
    pairs_out: list[dict[str, Any]] = []
    for idx, raw_record in enumerate(train_records):
        rec = _unpack_record(raw_record, prompt_mode=prompt_mode)
        split = rec["split"]
        if split != "train":
            # Enforce PolicyForge Rule 1 loudly — never silently accept non-train splits.
            check_training_split(split)

        src_old = _extract_source(rec["code_old"])
        src_new = _extract_source(rec["code_new"])
        if not src_old or not src_new:
            continue
        if _canonical_code(src_old) == _canonical_code(src_new):
            continue

        if verify_c1 and not _verify_cross_version_programs(
            src_old,
            src_new,
            changed_cases=rec["changed_cases"],
            unchanged_cases=rec["unchanged_cases"],
            reference_old=rec["reference_old"],
            reference_new=rec["reference_new"],
            expected_changed_old=rec["expected_changed_old"],
            expected_changed_new=rec["expected_changed_new"],
            expected_unchanged=rec["expected_unchanged"],
            is_reference_amendment=rec["is_reference_amendment"],
        ):
            continue

        reply_old = _format_completion(rec["code_old"])
        reply_new = _format_completion(rec["code_new"])
        amend_id = rec["id"] or f"record-{idx}"

        pairs_out.append({
            "pair_id": f"{amend_id}::new_vs_old",
            "amendment_id": amend_id,
            "direction": "new_vs_old",
            "split": "train",
            "family": rec["family"],
            "edit_kind": rec["edit_kind"],
            "prompt": _as_prompt_messages(rec["prompt_new"]),
            "chosen": [{"role": "assistant", "content": reply_new}],
            "rejected": [{"role": "assistant", "content": reply_old}],
        })
        pairs_out.append({
            "pair_id": f"{amend_id}::old_vs_new",
            "amendment_id": amend_id,
            "direction": "old_vs_new",
            "split": "train",
            "family": rec["family"],
            "edit_kind": rec["edit_kind"],
            "prompt": _as_prompt_messages(rec["prompt_old"]),
            "chosen": [{"role": "assistant", "content": reply_old}],
            "rejected": [{"role": "assistant", "content": reply_new}],
        })
    return pairs_out
