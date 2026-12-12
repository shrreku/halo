"""Ask for one decision on one case and accept only a declared scalar."""

import json
import re

from .b1 import Decision, DirectDecisions, admissible
from .backends import BackendError, ChatBackend

# Models often append the answer to the last reasoning sentence, so the marker need not start a line,
# but it must be the only marker and nothing may follow its line: a tentative answer is never scored.
ANSWER_MARKER = re.compile(r"\bANSWER[ \t*_]*:", re.IGNORECASE)


def _scalar(raw: str, outputs: list) -> Decision:
    if admissible(raw, outputs):
        return raw
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return value if admissible(value, outputs) else None


def parse_decision(reply: str, outputs: list) -> Decision:
    raw = reply.strip()
    if admissible(raw, outputs):
        return raw
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if isinstance(value, dict) and len(value) == 1:
        # A one-key object such as {"decision": "deny"} is an unambiguous answer; models often wrap scalars.
        value = next(iter(value.values()))
    return value if admissible(value, outputs) else None


def parse_final_answer(reply: str, outputs: list) -> Decision:
    """Score exactly one terminal ANSWER marker as a bare scalar; reasoning text is never mined."""
    markers = list(ANSWER_MARKER.finditer(reply))
    if len(markers) != 1:
        return None
    line, _, rest = reply[markers[0].end():].partition("\n")
    if rest.strip():
        return None
    value = line.strip(" \t*_").rstrip(".").strip(" \t*_`")
    return _scalar(value, outputs)


class DirectMethod:
    def __init__(self, backend: ChatBackend, *, reasoning: bool = False):
        self.backend = backend
        self.reasoning = reasoning

    def _prompt(self, instruction: str, payload: str) -> str:
        if self.reasoning:
            return (
                "Apply the policy to this one case. Reason step by step in at most 120 words: name the "
                "clauses that could apply, check each condition against the case fields, apply exceptions "
                "and precedence, and compute any amount in the unit stated in the policy. Then end your "
                "reply with one "
                f"final line of the form ANSWER: <value>, where <value> is {instruction} written as a bare "
                "JSON string or number (for example ANSWER: \"approve\" or ANSWER: 12.5), never an object "
                "or list. A declared decision must be copied exactly from outputs.\n"
                + payload
            )
        return (f"Apply the policy to this one case. Respond with only {instruction} "
                "as a JSON scalar, without any explanation.\n" + payload)

    def __call__(self, view: dict, cases: list[dict], seed: int) -> DirectDecisions:
        outputs = view["outputs"]
        parse = parse_final_answer if self.reasoning else parse_decision
        decisions = []
        case_errors = []
        instruction = ("a finite number in the unit stated in the policy" if outputs == ["number"]
                       else "one declared decision")
        for case in cases:
            prompt = self._prompt(instruction, json.dumps(
                {"policy": view["policy"], "case": case, "outputs": outputs},
                sort_keys=True, allow_nan=False))
            try:
                reply = self.backend.chat(prompt, seed)
            except BackendError as error:
                decisions.append(None)
                case_errors.append(str(error))
            else:
                decisions.append(parse(reply, outputs))
                case_errors.append(None)
        return DirectDecisions(decisions, case_errors)
