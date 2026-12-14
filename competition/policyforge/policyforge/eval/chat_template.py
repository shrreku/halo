"""Shared deterministic chat templates for Ministral-3, Muse Glimmer, and GPT-OSS.

Ministral-3 and GPT-OSS ship templates that render a default system prompt containing
strftime_now("%Y-%m-%d"). Training and eval must render that prompt with the
same date, so both use pin_clock: eval applies it at render time, and the
recipes train with the pinned .jinja templates, which are pin_clock applied to
the shipped templates.

A full checkpoint saved by that run carries the pinned template, which has
no clock call left. eval_template accepts it by SHA-256 and rejects any other
template without exactly one clock call.

Muse Glimmer uses Halo's template, which omits the date unless current_date is supplied.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

HARMONY_INITIAL_HEADER = re.compile(
    r"(?:<\|start\|>(?P<role>[^<\s]+)(?:\s+to=[^<\s]+)?"
    r"(?:<\|channel\|>(?P<channel>[A-Za-z0-9_.-]+)(?:[ \t]+[^<\r\n]*)?)?"
    r"|<\|channel\|>(?P<bare_channel>[A-Za-z0-9_.-]+)(?:[ \t]+[^<\r\n]*)?)"
    r"<\|message\|>"
)
HARMONY_NEXT_HEADER = re.compile(
    r"<\|start\|>(?P<role>[^<\s]+)(?:\s+to=[^<\s]+)?"
    r"(?:<\|channel\|>(?P<channel>[A-Za-z0-9_.-]+)(?:[ \t]+[^<\r\n]*)?)?"
    r"<\|message\|>"
)
HARMONY_TERMINATOR = re.compile(r"<\|(?:end|return|call|endoftext)\|>")


def _parse_harmony_messages(reply: str, pos: int, *, first: bool, final_body: str | None) -> str | None:
    while pos < len(reply):
        pattern = HARMONY_INITIAL_HEADER if first else HARMONY_NEXT_HEADER
        header = pattern.match(reply, pos)
        if header is None:
            break
        first = False
        groups = header.groupdict()
        role = groups.get("role") or "assistant"
        channel = groups.get("channel") or groups.get("bare_channel")
        body_start = header.end()
        term = HARMONY_TERMINATOR.search(reply, body_start)
        if term is None:
            body = reply[body_start:]
            pos = len(reply)
            term_token = None
        else:
            body = reply[body_start:term.start()]
            pos = term.end()
            term_token = term.group(0)
        if role == "assistant" and channel == "final":
            final_body = body
        if term_token in (None, "<|return|>", "<|endoftext|>"):
            break
    return final_body


def strip_harmony_channels(reply: str) -> str:
    """Extract only the final channel from OpenAI Harmony formatted replies.

    Parses Harmony message boundaries strictly:
    - If `reply` begins with `<|start|>` or `<|channel|>`, walks sequential Harmony messages
      and requires explicit `<|end|><|start|>assistant<|channel|>final<|message|>` transitions
      between messages so bare `<|channel|>final<|message|>` text inside an unclosed `analysis`
      turn never leaks draft content. Returns "" if no valid assistant `final` channel is opened.
    - Otherwise (when the generation prompt already opened `<|start|>assistant<|channel|>final<|message|>`),
      treats `reply` as starting inside an open assistant `final` message, strips from the first
      Harmony terminator, and follows any valid subsequent `<|start|>...` Harmony messages.
    """
    if not isinstance(reply, str) or not reply:
        return ""
    if reply.startswith(("<|start|>", "<|channel|>")):
        final_body = _parse_harmony_messages(reply, 0, first=True, final_body=None)
        return "" if final_body is None else final_body
    term = HARMONY_TERMINATOR.search(reply)
    if term is None:
        return reply
    final_body = reply[:term.start()]
    if term.group(0) in ("<|end|>", "<|call|>"):
        parsed = _parse_harmony_messages(reply, term.end(), first=False, final_body=final_body)
        return final_body if parsed is None else parsed
    return final_body

PINNED_DATE = "2026-12-05"
CLOCK_CALL = 'strftime_now("%Y-%m-%d")'
# sha256 of recipes/ministral3-chat-template-pinned.jinja; tests check the two agree.
PINNED_TEMPLATE_SHA256 = "1c48364ea8a88e63ef1646dce9489966bae88cc03f1958212af90c27d225b3bc"
MINISTRAL14B_PINNED_TEMPLATE_SHA256 = "24f5e328057396ac28c3302fd030ddc830490da7f63573edf6aedb371be62ae6"
MUSE_GLIMMER_TEMPLATE = "recipes/muse-glimmer-chat-template-pinned.jinja"
GPT_OSS_TEMPLATE = "recipes/gpt-oss-chat-template-pinned.jinja"
# sha256 of recipes/gpt-oss-chat-template-pinned.jinja; tests check the two agree.
GPT_OSS_PINNED_TEMPLATE_SHA256 = "cab74f751780de0e2379bfdd9b1f993cd1d3e24690afcef6ae913d5b75c46dd6"
GPT_OSS_LOW_PINNED_TEMPLATE_SHA256 = "e1c5c09de0ad606ae1dbb7dd39b8857753d675860cdb1942f88c4dc9848bb91e"
VERIFIED_PINNED_TEMPLATE_SHA256S = frozenset({
    PINNED_TEMPLATE_SHA256,
    MINISTRAL14B_PINNED_TEMPLATE_SHA256,
    GPT_OSS_PINNED_TEMPLATE_SHA256,
    GPT_OSS_LOW_PINNED_TEMPLATE_SHA256,
})


@lru_cache(maxsize=1)
def muse_glimmer_template() -> str:
    return (Path(__file__).resolve().parents[2] / MUSE_GLIMMER_TEMPLATE).read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def gpt_oss_template() -> str:
    return (Path(__file__).resolve().parents[2] / GPT_OSS_TEMPLATE).read_text(encoding="utf-8")


def pin_clock(template: str) -> str:
    """Replace the template's single date call with PINNED_DATE as a string literal."""
    if template.count(CLOCK_CALL) != 1 or "strftime_now(" in template.replace(CLOCK_CALL, ""):
        raise ValueError(f"expected exactly one {CLOCK_CALL} call in the chat template")
    return template.replace(CLOCK_CALL, f'"{PINNED_DATE}"')


def eval_template(template: str | None) -> str:
    """Return the template eval renders with: the verified pinned template as is, else pin_clock(template)."""
    if not isinstance(template, str) or not template:
        raise ValueError("missing chat template")
    if hashlib.sha256(template.encode()).hexdigest() in VERIFIED_PINNED_TEMPLATE_SHA256S:
        return template
    try:
        return pin_clock(template)
    except ValueError:
        raise ValueError(f"expected exactly one {CLOCK_CALL} call in the chat template, "
                         f"or a verified pinned template (sha256 {PINNED_TEMPLATE_SHA256[:12]} / "
                         f"{MINISTRAL14B_PINNED_TEMPLATE_SHA256[:12]} / "
                         f"{GPT_OSS_PINNED_TEMPLATE_SHA256[:12]})") from None
