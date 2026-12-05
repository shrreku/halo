"""Compile one public policy view to a candidate program."""

import json
import re
from textwrap import dedent

from .backends import ChatBackend

FENCE = re.compile(r"^[ \t]*```([\w+-]*)[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$",
                   re.MULTILINE | re.DOTALL)


def compiler_prompt(view: dict) -> str:
    instruction = ("Return a finite number in the unit stated in the policy. "
                   if view["outputs"] == ["number"] else "Return only a declared output. ")
    return (
        "Compile the following policy into a restricted Python rule. Briefly list the clauses, "
        "including exceptions and precedence, then emit exactly one ```python code block defining "
        "decide(case). case is a dict with the declared fields. "
        + instruction
        + "Use simple expressions and control flow, no imports, I/O, while loops, or mutable state.\n"
        + json.dumps(view, sort_keys=True, allow_nan=False)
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
