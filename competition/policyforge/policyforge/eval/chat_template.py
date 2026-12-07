"""One fixed clock for chat templates that put today's date in the prompt.

Ministral-3's shipped template renders a default system prompt containing
strftime_now("%Y-%m-%d"). Training and eval must render that prompt with the
same date, so both use pin_clock: eval applies it at render time, and the
Ministral SFT recipe trains with recipes/ministral3-chat-template-pinned.jinja,
which is pin_clock applied to the shipped template.

A full checkpoint saved by that SFT run carries the pinned template, which has
no clock call left. eval_template accepts it by SHA-256 and rejects any other
template without exactly one clock call.
"""

from __future__ import annotations

import hashlib

PINNED_DATE = "2026-12-05"
CLOCK_CALL = 'strftime_now("%Y-%m-%d")'
# sha256 of recipes/ministral3-chat-template-pinned.jinja; tests check the two agree.
PINNED_TEMPLATE_SHA256 = "1c48364ea8a88e63ef1646dce9489966bae88cc03f1958212af90c27d225b3bc"


def pin_clock(template: str) -> str:
    """Replace the template's single date call with PINNED_DATE as a string literal."""
    if template.count(CLOCK_CALL) != 1 or "strftime_now(" in template.replace(CLOCK_CALL, ""):
        raise ValueError(f"expected exactly one {CLOCK_CALL} call in the chat template")
    return template.replace(CLOCK_CALL, f'"{PINNED_DATE}"')


def eval_template(template: str) -> str:
    """Return the template eval renders with: the verified pinned template as is, else pin_clock(template)."""
    if hashlib.sha256(template.encode()).hexdigest() == PINNED_TEMPLATE_SHA256:
        return template
    try:
        return pin_clock(template)
    except ValueError:
        raise ValueError(f"expected exactly one {CLOCK_CALL} call in the chat template, "
                         f"or the verified pinned template (sha256 {PINNED_TEMPLATE_SHA256[:12]})") from None
