"""Weak, generic baseline for single-comparison clauses over numeric fields.

Reads explicit output words and conditions of the form '<field> <comparator>
<number>'. Recognizes unconditional defaults, exceptions and overrides in that
subset. Unsupported clauses abstain rather than fabricating a default.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass

from .b1 import Decision

COMPARATORS = {
    "<=": operator.le, "at most": operator.le, "no more than": operator.le,
    ">=": operator.ge, "at least": operator.ge, "no less than": operator.ge,
    "<": operator.lt, "less than": operator.lt, "below": operator.lt, "under": operator.lt,
    ">": operator.gt, "greater than": operator.gt, "more than": operator.gt, "exceeds": operator.gt,
    "over": operator.gt, "above": operator.gt,
    "==": operator.eq, "=": operator.eq, "equals": operator.eq, "exactly": operator.eq,
}
COMPARISON = "|".join(re.escape(word) for word in COMPARATORS)


@dataclass
class Clause:
    outcome: str
    field: str | None = None
    comparison: str | None = None
    threshold: float = 0.0
    invert: bool = False
    override: bool = False
    exception: Clause | None = None

    def matches(self, case: dict) -> bool:
        if self.field is None:
            return True
        value = case.get(self.field)
        if type(value) not in (float, int):
            raise ValueError("missing or nonnumeric case field")
        matched = self.invert != COMPARATORS[self.comparison](value, self.threshold)
        return matched and (self.exception is None or not self.exception.matches(case))


def _parse(view: dict) -> list[Clause]:
    outcomes = {value.lower(): value for value in view["outputs"]
                if isinstance(value, str) and value.strip()}
    if not outcomes:
        return []
    decisions = re.compile(r"\b(?:" + "|".join(map(re.escape, outcomes)) + r")\b")
    fields = {field["name"].lower().replace("_", " "): field["name"]
              for field in view["fields"] if field["type"] in {"int", "float"}}
    if not fields:
        return []
    field_pattern = "|".join(map(re.escape, sorted(fields, key=len, reverse=True)))
    condition = re.compile(
        rf"\b({field_pattern})\s*(?:is\s+)?({COMPARISON})\s*([+-]?\d+(?:\.\d+)?)(?![\w.])"
    )

    def comparison_clause(outcome: str, match: re.Match, **kwargs) -> Clause:
        field, comparator, threshold = match.groups()
        return Clause(outcome, fields[field], comparator, float(threshold), **kwargs)

    clauses = []
    for line in re.split(r"[;\n]|(?<!\d)\.|\.(?!\d)", view["policy"].lower().replace("_", " ")):
        line = line.strip()
        if not line:
            continue
        actions = decisions.findall(line)
        conditions = list(condition.finditer(line))
        if len(actions) != 1 or len(conditions) > 2 or re.search(r"\b(?:and|or|not|never)\b", line):
            return []
        outcome = outcomes[actions[0]]
        if not conditions:
            if not re.fullmatch(r"(?:otherwise[, ]+|default(?: to)?[: ]+)?"
                                + re.escape(actions[0]), line):
                return []
            clauses.append(Clause(outcome))
            continue
        exception_marker = re.search(r"\b(?:unless|except)\b", line)
        first = conditions[0]
        invert = exception_marker is not None and exception_marker.start() < first.start()
        exception = None
        if len(conditions) == 2:
            second = conditions[1]
            if exception_marker is None or not first.end() <= exception_marker.start() < second.start():
                return []
            exception = comparison_clause(outcome, second)
        clauses.append(comparison_clause(outcome, first, invert=invert, exception=exception,
                                         override=bool(re.search(r"\boverrides?\b", line))))
    return sorted(clauses, key=lambda clause: (clause.field is None, not clause.override))


def parser_method(view: dict, cases: list[dict], seed: int) -> list[Decision]:
    clauses = _parse(view)
    decisions = []
    for case in cases:
        try:
            decision = next((clause.outcome for clause in clauses if clause.matches(case)), None)
        except ValueError:
            decision = None
        decisions.append(decision)
    return decisions
