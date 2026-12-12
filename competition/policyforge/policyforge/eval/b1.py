"""Execute an amendment against its oracles and aggregate B1 scores.

A method sees a public compiler view and the cases in pair order (changed,
unchanged). It returns source or an aligned decision sequence. Gold scoring
is the separate path where the references themselves are the submissions.
Rewrites take explicit, independently authored stability cases.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from policyforge.rules import run_rule, same_output
from policyforge.world.types import Amendment

from .backends import BackendError

Decision = str | int | float | bool | None


@dataclass
class DirectDecisions:
    decisions: list[Decision]
    case_errors: list[str | None]


Submission = str | Sequence[Decision] | DirectDecisions | None
Method = Callable[[dict, list[dict], int], Submission]


def exact_value(left: Decision, right: Decision) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return left == right


def admissible(value: Decision, outputs: list) -> bool:
    if type(value) not in (str, bool, int, float):
        return False
    if type(value) is float and not math.isfinite(value):
        return False
    if outputs == ["number"]:
        return type(value) in (int, float)
    return any(exact_value(value, output) for output in outputs)


@dataclass
class Evaluation:
    decisions: list[Decision]
    case_errors: list[str | None]
    program_hash: str | None = None
    executable: bool | None = None
    order_violation: bool = False
    error: str | None = None
    backend_errors: int = 0


def _program(source: str, cases: list[dict]) -> Evaluation:
    digest = hashlib.sha256(source.encode("utf-8", errors="surrogatepass")).hexdigest()
    try:
        forward = run_rule(source, cases)
    except (RecursionError, UnicodeError) as error:
        reason = f"invalid program: {type(error).__name__}"
        return Evaluation([None] * len(cases), [reason] * len(cases), digest,
                          executable=False, error=reason)
    result = Evaluation(forward.outputs, forward.case_errors, digest,
                        executable=forward.ok, error=forward.error)
    if forward.ok:
        backward = run_rule(source, cases[::-1])
        if not backward.ok:
            result.error = f"reverse run failed: {backward.error}"
        else:
            result.order_violation = any(
                not exact_value(a, b)
                for a, b in zip(forward.outputs, reversed(backward.outputs), strict=True)
            )
            if result.order_violation:
                result.error = "case-order violation"
    if result.error:
        result.decisions = [None] * len(cases)
        result.case_errors = [result.error] * len(cases)
    return result


def _evaluate(submission: Submission, cases: list[dict], outputs: list) -> Evaluation:
    if isinstance(submission, str):
        result = _program(submission, cases)
    elif submission is None:
        result = Evaluation([None] * len(cases), ["missing program"] * len(cases),
                            executable=False, error="missing program")
    elif isinstance(submission, DirectDecisions):
        result = Evaluation(submission.decisions, submission.case_errors,
                            backend_errors=sum(error is not None for error in submission.case_errors))
    else:
        if len(submission) != len(cases):
            raise ValueError("direct decisions must align with the supplied cases")
        result = Evaluation(list(submission), [None] * len(cases))
    for index, value in enumerate(result.decisions):
        if not result.case_errors[index] and not admissible(value, outputs):
            result.decisions[index] = None
            result.case_errors[index] = "missing or inadmissible decision"
    return result


@dataclass
class PreparedAmendment:
    amendment: Amendment
    cases: list[dict]
    references: dict[str, Evaluation]


def prepare_amendment(amendment: Amendment, stability_cases: Sequence[dict] = ()) -> PreparedAmendment:
    """Validate references and pair roles independently of seed and method."""
    rewrite = amendment.edit_kind == "rewrite"
    if rewrite and amendment.pairs:
        raise ValueError(f"{amendment.id}: rewrite must not contain changed pairs")
    if stability_cases and not rewrite:
        raise ValueError(f"{amendment.id}: stability cases require a rewrite")
    cases = list(stability_cases) if rewrite else [
        case for pair in amendment.pairs for case in (pair.changed, pair.unchanged)
    ]
    if not cases and not rewrite:
        raise ValueError(f"{amendment.id}: amendment must contain evaluation pairs")

    versions = {"old": amendment.old, "new": amendment.new}
    references = {}
    for name, version in versions.items():
        reference = _evaluate(version.reference, cases, version.outputs)
        if reference.error or any(reference.case_errors):
            raise ValueError(f"{amendment.id}: invalid {name} reference on evaluation cases")
        references[name] = reference

    for index in range(len(cases)):
        same = same_output(references["old"].decisions[index], references["new"].decisions[index])
        if same != (rewrite or index % 2 == 1):
            raise ValueError(f"{amendment.id}: reference decisions disagree with case role at index {index}")

    return PreparedAmendment(amendment, cases, references)


def score_amendment(
    amendment: Amendment,
    method: Method | None = None,
    seed: int = 0,
    *,
    stability_cases: Sequence[dict] = (),
    submissions: Mapping[str, Submission] | None = None,
) -> dict:
    """Score a method or precomputed old/new submissions. With neither, score gold."""
    if submissions is not None and (method is not None or submissions.keys() != {"old", "new"}):
        raise ValueError("supply a method or both old and new submissions")
    return score_prepared(prepare_amendment(amendment, stability_cases), method, seed,
                          submissions=submissions)


def score_prepared(
    prepared: PreparedAmendment,
    method: Method | None,
    seed: int,
    *,
    submissions: Mapping[str, Submission] | None = None,
) -> dict:
    amendment, cases, references = prepared.amendment, prepared.cases, prepared.references
    rewrite = amendment.edit_kind == "rewrite"
    row = {"id": amendment.id, "family": amendment.family, "seed": seed,
           "edit_kind": amendment.edit_kind, "split": amendment.split,
           "versions": {}, "pairs": [], "stability": []}
    if not cases:
        return row

    versions = {"old": amendment.old, "new": amendment.new}
    for name, version in versions.items():
        reference = references[name]
        if submissions is not None:
            candidate = _evaluate(submissions[name], cases, version.outputs)
        elif method is None:
            candidate = reference
        else:
            try:
                submission = method(version.compiler_view(), cases, seed)
            except BackendError as error:
                candidate = Evaluation([None] * len(cases), [str(error)] * len(cases),
                                       error=str(error), backend_errors=1)
            else:
                candidate = _evaluate(submission, cases, version.outputs)
        row["versions"][name] = {
            **vars(candidate),
            "truth": reference.decisions,
            "outputs": version.outputs,
            "matches": [same_output(predicted, truth)
                        for predicted, truth in zip(candidate.decisions, reference.decisions)],
        }

    old, new = (row["versions"][name] for name in versions)
    if rewrite:
        row["stability"] = [
            old["matches"][i] and new["matches"][i]
            and same_output(old["decisions"][i], new["decisions"][i])
            for i in range(len(cases))
        ]
        return row

    for i, pair in enumerate(amendment.pairs):
        changed, unchanged = 2 * i, 2 * i + 1
        changed_success = old["matches"][changed] and new["matches"][changed]
        changed_error = any(v["case_errors"][changed] is not None for v in (old, new))
        unchanged_error = any(v["case_errors"][unchanged] is not None for v in (old, new))
        row["pairs"].append({
            "stratum": pair.stratum,
            "passed": all(old["matches"][changed:unchanged + 1] + new["matches"][changed:unchanged + 1]),
            "changed_success": changed_success,
            "changed_new_success": new["matches"][changed],
            "old_answer_error": same_output(new["decisions"][changed], old["truth"][changed]),
            "missed_reopenings": changed_error or not (changed_success and _reopens(old, new, changed)),
            "unnecessary_reopenings": unchanged_error or _reopens(old, new, unchanged),
        })
    return row


def _reopens(old: dict, new: dict, i: int) -> bool:
    a, b = old["decisions"][i], new["decisions"][i]
    return a is not None and b is not None and not same_output(a, b)


def _rate(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def summarize(rows: Sequence[dict]) -> dict:
    """Macro-average B1 by family. Diagnostics use their observed case denominators."""
    pairs_by_family = defaultdict(list)
    stability_by_family = defaultdict(list)
    versions = []
    paired_versions = []
    for row in rows:
        if row["pairs"]:
            pairs_by_family[row["family"]].extend(row["pairs"])
            paired_versions.extend(row["versions"].values())
        if row["stability"]:
            stability_by_family[row["family"]].extend(row["stability"])
        versions.extend(row["versions"].values())

    families = {
        family: {"pairs": len(pairs), "b1": _rate(pair["passed"] for pair in pairs)}
        for family, pairs in sorted(pairs_by_family.items())
    }
    pairs = [pair for group in pairs_by_family.values() for pair in group]
    pair_count = len(pairs)
    missed = sum(p["missed_reopenings"] for p in pairs)
    unnecessary = sum(p["unnecessary_reopenings"] for p in pairs)
    decisions = [(pred, truth) for v in paired_versions for pred, truth in zip(v["decisions"], v["truth"])]
    executable = [v["executable"] for v in versions if v["executable"] is not None]
    def false_decisions(output: str) -> int | None:
        declared = [v for v in paired_versions if output in v["outputs"]]
        if not declared:
            return None
        return sum(pred == output and truth != output
                   for v in declared for pred, truth in zip(v["decisions"], v["truth"]))

    return {
        "b1": _rate(v["b1"] for v in families.values()),
        "families": families,
        "pair_count": pair_count,
        "stability": _rate(_rate(values) for values in stability_by_family.values()),
        "stability_case_count": sum(map(len, stability_by_family.values())),
        "unscored_rewrites": sum(r["edit_kind"] == "rewrite" and not r["stability"] for r in rows),
        "changed_case_success": _rate(p["changed_success"] for p in pairs),
        "changed_new_success": _rate(p["changed_new_success"] for p in pairs),
        "old_answer_error_rate": _rate(p["old_answer_error"] for p in pairs),
        "false_allow": false_decisions("allow"),
        "false_deny": false_decisions("deny"),
        "case_decisions": len(decisions),
        "decision_coverage": _rate(pred is not None for pred, _ in decisions),
        "unconditional_agreement": _rate(match for v in paired_versions for match in v["matches"]),
        "executable_rate": _rate(executable),
        "program_attempts": len(executable),
        "backend_errors": sum(v["backend_errors"] for v in versions),
        "order_violations": sum(v["order_violation"] for v in versions),
        "changed_total": pair_count,
        "missed_reopenings": missed,
        "reopening_recall": (pair_count - missed) / pair_count if pair_count else None,
        "unchanged_total": pair_count,
        "unnecessary_reopenings": unnecessary,
        "false_alert_rate": unnecessary / pair_count if pair_count else None,
    }
