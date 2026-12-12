"""Compile one public policy view to a candidate program."""

import json
import re
from textwrap import dedent

from .backends import ChatBackend

FENCE = re.compile(r"^[ \t]*```([\w+-]*)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$",
                   re.MULTILINE | re.DOTALL)
PROMPT_MODES = ("zero_shot", "standard", "one_shot", "strong_contract")
STRONG_CONTRACT_VERSION = "strong_contract_v1"
WORKED_EXAMPLE = """\
Worked example (synthetic xylophone tuning jig)
Fields: vibration_ticks (int), calibration_slug (bool). Outputs: leave_bar, retune_bar.
The retuning threshold changed from 17 to 11 ticks, inclusive. Calibration slugs remain exempt.
Clauses: Leave calibration slugs alone first. Otherwise retune at 11 ticks or more. Leave all other bars alone.
```python
def decide(case):
    if case["calibration_slug"]:
        return "leave_bar"
    return "retune_bar" if case["vibration_ticks"] >= 11 else "leave_bar"
```

"""
STRONG_CONTRACT_PREAMBLE = """\
C1 Sandbox Contract (frozen strong_contract_v1):
- Emit a brief clause list (exceptions and precedence), then EXACTLY ONE ```python code block defining def decide(case):.
- case is a dict keyed by the declared field names (use case["field"] or case.get("field", default) for optional fields).
- Allowed: pure expressions, if/elif/else, bounded for ... in range(...) loops, comprehensions, helper defs, and safe builtins (abs, all, any, bool, dict, float, int, len, list, max, min, range, round, set, sorted, str, sum, tuple, enumerate, zip, isinstance) plus safe str/dict/list/set methods.
- Forbidden: imports, while loops, try/except, class, with, decorators, I/O (open/print), and private/dunder names starting with "_".
- Output contract: return a finite int/float when outputs is ["number"], otherwise return one exact declared output string.

Toy counter example (unrelated domino tile counter):
Fields: tile_steps (int), bonus_step (bool). Outputs: number.
Clauses: Clamp tile_steps to 0..20. Count 1 point for each of the first 3 steps and 2 points for each remaining step. Add 5 when bonus_step is true.
```python
def decide(case):
    total = 0
    limit = min(max(0, int(case["tile_steps"])), 20)
    for idx in range(limit):
        total += 2 if idx >= 3 else 1
    if case["bonus_step"]:
        total += 5
    return total
```

"""


def compiler_prompt(view: dict, prompt_mode: str = "zero_shot") -> str:
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"unknown compiler prompt mode: {prompt_mode}")
    instruction = ("Return a finite number in the unit stated in the policy. "
                   if view["outputs"] == ["number"] else "Return only a declared output. ")
    base = (
        "Compile the following policy into a restricted Python rule. Briefly list the clauses, "
        "including exceptions and precedence, then emit exactly one ```python code block defining "
        "decide(case). case is a dict with the declared fields. "
        + instruction
        + "Use simple expressions and control flow, no imports, I/O, while loops, or mutable state.\n"
        + json.dumps(view, sort_keys=True, allow_nan=False)
    )
    if prompt_mode in ("zero_shot", "standard"):
        return base
    if prompt_mode == "one_shot":
        return WORKED_EXAMPLE + base
    return STRONG_CONTRACT_PREAMBLE + base


def syntax_retry_prompt(original_prompt: str, previous_reply: str, ast_error: str) -> str:
    """Build a 1-shot syntax/AST repair prompt using ONLY the public C1 static error message."""
    clean_error = str(ast_error).strip() or "invalid or missing ```python block defining decide(case)"
    return (
        f"{original_prompt}\n\n"
        "Your previous reply failed the public C1 static syntax/sandbox check with this error:\n"
        f"{clean_error}\n\n"
        "Previous reply:\n"
        f"{previous_reply}\n\n"
        "Fix ONLY the syntax/sandbox issue and return exactly one valid ```python code block defining decide(case)."
    )


def extract_program(reply: str) -> str | None:
    blocks = [body for label, body in FENCE.findall(reply.replace("\r\n", "\n"))
              if label.lower() in {"python", "py", ""}]
    if len(blocks) != 1:
        return None
    return dedent(blocks[0]).strip() or None


class CompileMethod:
    def __init__(self, backend: ChatBackend):
        self.backend = backend

    def __call__(self, view: dict, cases: list[dict], seed: int) -> str | None:
        return extract_program(self.backend.chat(compiler_prompt(view), seed))
