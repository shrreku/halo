"""Shared deterministic chat templates for Ministral-3 and Muse Glimmer.

Ministral-3's shipped template renders a default system prompt containing
strftime_now("%Y-%m-%d"). Training and eval must render that prompt with the
same date, so both use pin_clock: eval applies it at render time, and the
Ministral SFT recipe trains with recipes/ministral3-chat-template-pinned.jinja,
which is pin_clock applied to the shipped template.

A full checkpoint saved by that SFT run carries the pinned template, which has
no clock call left. eval_template accepts it by SHA-256 and rejects any other
template without exactly one clock call.

Muse Glimmer uses Halo's template, which omits the date unless current_date is supplied.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

PINNED_DATE = "2026-12-05"
CLOCK_CALL = 'strftime_now("%Y-%m-%d")'
# sha256 of recipes/ministral3-chat-template-pinned.jinja; tests check the two agree.
PINNED_TEMPLATE_SHA256 = "1c48364ea8a88e63ef1646dce9489966bae88cc03f1958212af90c27d225b3bc"
MUSE_GLIMMER_TEMPLATE = "recipes/muse-glimmer-chat-template-pinned.jinja"


@lru_cache(maxsize=1)
def muse_glimmer_template() -> str:
    return (Path(__file__).resolve().parents[2] / MUSE_GLIMMER_TEMPLATE).read_text(encoding="utf-8")


def pin_clock(template: str) -> str:
    """Replace the template's single date call with PINNED_DATE as a string literal."""
    if template.count(CLOCK_CALL) != 1 or "strftime_now(" in template.replace(CLOCK_CALL, ""):
        raise ValueError(f"expected exactly one {CLOCK_CALL} call in the chat template")
    return template.replace(CLOCK_CALL, f'"{PINNED_DATE}"')


def eval_template(template: str | None) -> str:
    """Return the template eval renders with: the verified pinned template as is, else pin_clock(template)."""
    if not isinstance(template, str) or not template:
        raise ValueError("missing chat template")
    if hashlib.sha256(template.encode()).hexdigest() == PINNED_TEMPLATE_SHA256:
        return template
    try:
        return pin_clock(template)
    except ValueError:
        raise ValueError(f"expected exactly one {CLOCK_CALL} call in the chat template, "
                         f"or the verified pinned template (sha256 {PINNED_TEMPLATE_SHA256[:12]})") from None
