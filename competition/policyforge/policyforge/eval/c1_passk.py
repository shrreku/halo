"""Select the first C1-valid reply using only a public input/output contract.

Pass@1 always executes the first reply. The secondary score executes the
selected reply once selection is fixed. Neither scorer retries on eval errors.
"""

from dataclasses import dataclass
from math import isfinite

from policyforge.rules import run_rule
from policyforge.rules.sandbox import RuleError, validate

from .compile import extract_program


SMOKE_VALUES = {
    "bool": (False, True),
    "int": (0, 1, -1),
    "float": (0.0, 1.5, -1.5),
    "str": ("", "sample"),
}
SMOKE_VERSION = 1


def smoke_probes(fields: list[dict]) -> list[dict]:
    """Build a baseline and one-field variations, including each enum value."""
    values = {}
    for field in fields:
        name, kind = field["name"], field["type"]
        options = field.get("values") if kind == "enum" else SMOKE_VALUES.get(kind)
        if not options or name in values:
            raise ValueError(f"invalid public smoke schema for field {name!r}")
        values[name] = options
    baseline = {name: options[0] for name, options in values.items()}
    return [baseline, *({**baseline, name: option}
                        for name, options in values.items() for option in options[1:])]


def valid_output(value, outputs: list) -> bool:
    if outputs == ["number"]:
        return type(value) is int or (type(value) is float and isfinite(value))
    return any(type(value) is type(output) and value == output for output in outputs)


@dataclass(frozen=True)
class Outcome:
    value: object = None
    error: str | None = None


def _execute(program: str, cases: list[dict], outputs: list) -> list[Outcome]:
    try:
        result = run_rule(program, cases)
    except (ValueError, UnicodeError, RecursionError) as exc:
        return [Outcome(error=type(exc).__name__)] * len(cases)
    if not result.ok:
        return [Outcome(error=result.error)] * len(cases)
    return [
        Outcome(error=error) if error else (
            Outcome(value) if valid_output(value, outputs) else Outcome(error="invalid_output")
        )
        for value, error in zip(result.outputs, result.case_errors, strict=True)
    ]


def score_reply(reply: str, outputs: list, cases: list[dict]) -> list[Outcome]:
    program = extract_program(reply)
    if program is None:
        return [Outcome(error="no_program")] * len(cases)
    return _execute(program, cases, outputs)


@dataclass(frozen=True)
class Selection:
    selected_index: int | None
    program: str | None
    checks: list[dict]


def select_candidate(replies: list[str], fields: list[dict], outputs: list, *,
                     probes: list[dict] | None = None) -> Selection:
    """Fix the selected index before any actual case is executed."""
    if not replies or any(not isinstance(reply, str) for reply in replies):
        raise ValueError("expected a nonempty sequence of candidate strings")
    if probes is None:
        probes = smoke_probes(fields)
    elif not probes:
        raise ValueError("expected public smoke probes")
    checks = []
    for index, reply in enumerate(replies):
        program = extract_program(reply)
        if program is None:
            checks.append({"status": "no_program"})
            continue
        try:
            validate(program)
        except (RuleError, RecursionError, UnicodeError) as exc:
            checks.append({"status": "ast", "error": str(exc)})
            continue
        failures = [outcome.error for outcome in _execute(program, probes, outputs) if outcome.error]
        if not failures:
            checks.append({"status": "accepted"})
            return Selection(index, program, checks)
        status = "output" if all(error == "invalid_output" for error in failures) else "runtime"
        checks.append({"status": status, "error": failures[0]})
    return Selection(None, None, checks)


@dataclass(frozen=True)
class Assessment:
    selection: Selection
    primary: list[Outcome]
    checked: list[Outcome]


def assess_candidates(replies: list[str], fields: list[dict], outputs: list, cases: list[dict], *,
                      probes: list[dict] | None = None) -> Assessment:
    selection = select_candidate(replies, fields, outputs, probes=probes)
    primary = score_reply(replies[0], outputs, cases)
    if selection.selected_index is None:
        checked = [Outcome(error="no_c1_candidate")] * len(cases)
    elif selection.selected_index == 0:
        checked = primary
    else:
        checked = _execute(selection.program, cases, outputs)
    return Assessment(selection, primary, checked)
