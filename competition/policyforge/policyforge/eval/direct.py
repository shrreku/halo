"""Ask for one decision on one case and accept only a declared scalar."""

import json

from .b1 import Decision, DirectDecisions, admissible
from .backends import BackendError, ChatBackend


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


class DirectMethod:
    def __init__(self, backend: ChatBackend):
        self.backend = backend

    def __call__(self, view: dict, cases: list[dict], seed: int) -> DirectDecisions:
        outputs = view["outputs"]
        decisions = []
        case_errors = []
        instruction = ("a finite number in the unit stated in the policy" if outputs == ["number"]
                       else "one declared decision")
        for case in cases:
            prompt = (
                f"Apply the policy to this one case. Respond with only {instruction} "
                "as a JSON scalar, without any explanation.\n"
                + json.dumps({"policy": view["policy"], "case": case, "outputs": outputs},
                             sort_keys=True, allow_nan=False)
            )
            try:
                reply = self.backend.chat(prompt, seed)
            except BackendError as error:
                decisions.append(None)
                case_errors.append(str(error))
            else:
                decisions.append(parse_decision(reply, outputs))
                case_errors.append(None)
        return DirectDecisions(decisions, case_errors)
