"""Static format and sandbox checks for training completions."""

from __future__ import annotations

import re
from collections import Counter
from statistics import mean
from textwrap import dedent

from policyforge.eval.deonticbench import strict_json
from policyforge.rules import sandbox

_LONG_TICKS = re.compile(r"`{4,}")
_FENCE_LINE = re.compile(r"(?m)^[ \t]*```(?!`)([^\r\n]*)\r?$")
_PYTHON_LABELS = {"", "py", "python"}


def _code_fences(text: str) -> tuple[list[tuple[int, int, str]], str | None]:
    blocks = []
    opening = None
    for line in _FENCE_LINE.finditer(text):
        label = line[1].rstrip(" \t").lower()
        if opening is None:
            if label not in _PYTHON_LABELS:
                return blocks, "malformed_fence_opening"
            opening = line
        elif not label:
            blocks.append((opening.start(), line.end(), text[opening.end():line.start()]))
            opening = None
        else:
            return blocks, "malformed_fence_opening"
    return blocks, "unclosed_fence" if opening else None


def validate_chosen_code_reply(text: str, *, allow_reasoning: bool = True) -> list[str]:
    """Require one complete Python fence and a C1-valid top-level decide function."""
    if _LONG_TICKS.search(text):
        return ["six_backtick_fence"]
    blocks, error = _code_fences(text)
    if error:
        return [error]
    if not blocks:
        return ["unclosed_fence"]
    if len(blocks) != 1:
        return ["malformed_fence_opening"]

    start, end, body = blocks[0]
    source = dedent(body).strip()
    violations = []
    if not allow_reasoning and (text[:start].strip() or text[end:].strip()):
        violations.append("unexpected_reasoning")
    try:
        sandbox.validate(source)
    except sandbox.RuleError as error:
        # The sandbox checks for the top-level entry point before applying its AST allowlist.
        violations.append("unclosed_fence" if str(error) == "rule must define decide(case)" else "forbidden_ast")
    return violations


def validate_strict_json_reply(text: str) -> list[str]:
    """Require exactly one JSON object, with unique keys and no non-JSON constants."""
    try:
        value = strict_json(text.strip())
    except (ValueError, RecursionError):
        return ["invalid_strict_json"]
    return [] if isinstance(value, dict) else ["invalid_strict_json"]


def _completion_text(value: str | list[dict[str, str]]) -> str:
    if isinstance(value, str):
        return value
    return "\n".join(turn["content"] for turn in value if turn["role"] == "assistant")


def _clean_fence_count(text: str) -> int:
    if _LONG_TICKS.search(text):
        return 0
    blocks, _ = _code_fences(text)
    return sum(bool(body.strip()) for _, _, body in blocks)


def audit_pair_dataset(rows) -> dict:
    """Summarize chosen code violations, pairwise fence warnings, and reply sizes in characters."""
    violations = Counter()
    asymmetry = []
    lengths = {"chosen": [], "rejected": []}
    for index, row in enumerate(rows):
        chosen, rejected = (_completion_text(row[key]) for key in lengths)
        violations.update(validate_chosen_code_reply(chosen))
        if _clean_fence_count(rejected) > _clean_fence_count(chosen):
            asymmetry.append(index)
        lengths["chosen"].append(len(chosen))
        lengths["rejected"].append(len(rejected))
    return {
        "rows": len(lengths["chosen"]),
        "chosen_violations": dict(sorted(violations.items())),
        "fence_asymmetry_rows": asymmetry,
        "length_chars": {
            key: {"min": min(values), "max": max(values), "mean": mean(values)} if values else None
            for key, values in lengths.items()
        },
    }
