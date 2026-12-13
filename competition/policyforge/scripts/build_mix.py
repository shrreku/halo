#!/usr/bin/env python3
"""Declarative JSON/YAML dataset mixer with hygiene, 20-suite firewall, and open-weight allowlist.

Reads named sources + weights/caps from a JSON or YAML mix spec and enforces:
  1. Explicit per-role hygiene across all supported roles (code, json_anchor, mc_anchor, general)
     plus secret/machine-path scrubbing and single-shape row validation
  2. Full 20-suite canonical evaluation firewall over EVERY retained training text field
     (6 EVAL_SPLITS + 2 Fresh eCFR + 6 STRICT_SUITES + real-statutes-eval + 3 B6 slices
     + 2 DeonticBench splits), rejecting synthetic/placeholder firewalls in production
  3. Exact canonical provider:model_id open-weight allowlist + explicit deterministic descriptors
  4. ALLOW/DENY polarity balance report + deterministic SHA-256 manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.data_factory.hygiene import (  # noqa: E402
    validate_chosen_code_reply,
    validate_strict_json_reply,
)
from policyforge.data_factory.sources import (  # noqa: E402
    EVAL_SPLITS,
    Firewall,
    FirewallError,
    check_firewall,
    json_text,
    read_jsonl,
)
from policyforge.data_factory.anti_comment_loop import GENERATOR_ID as ANTI_COMMENT_LOOP_GENERATOR  # noqa: E402
from policyforge.data_factory.clarify_anchors_v3 import (  # noqa: E402
    GENERATOR_ID as CLARIFY_V3_GENERATOR,
    halo_pair as clarify_v3_halo_pair,
)
from policyforge.data_factory.phase_aligned_iter import GENERATOR_ID as PHASE_ALIGNED_GENERATOR  # noqa: E402
from policyforge.data_factory.tool_retention_anchors import GENERATOR_ID as TOOL_GENERATOR, halo_pair  # noqa: E402
from policyforge.eval.report_benchmarks import STRICT_SUITES  # noqa: E402

SCHEMA_VERSION = "policyforge-dataset-mix-v2"

ALL_20_FIREWALL_SUITES: tuple[str, ...] = (
    *EVAL_SPLITS,
    "fresh-dec2026",
    "fresh-dec2026-w2",
    *STRICT_SUITES,
    "real-statutes-eval",
    "b6-ifeval",
    "b6-gsm8k",
    "b6-mmlu_pro",
    "deonticbench-whole",
    "deonticbench-hard",
)
assert len(ALL_20_FIREWALL_SUITES) == 20

# Minimum anchor text counts expected from a genuine canonical 20-suite firewall
# (rejects single-placeholder / stubbed firewalls at production entry points).
MIN_CANONICAL_ANCHORS_PER_SUITE: dict[str, int] = {
    "dev": 50,
    "dev-hard": 50,
    "heldout": 50,
    "screen": 10,
    "screen-v2": 20,
    "policycompiler": 40,
    "fresh-dec2026": 20,
    "fresh-dec2026-w2": 20,
    "real-statutes-eval": 15,
    "b6-ifeval": 20,
    "b6-gsm8k": 50,
    "b6-mmlu_pro": 50,
    "deonticbench-whole": 50,
    "deonticbench-hard": 50,
    **{suite: 10 for suite in STRICT_SUITES},
}

SUPPORTED_ROLES: frozenset[str] = frozenset({"code", "json_anchor", "mc_anchor", "general"})

# Explicitly registered deterministic / public-domain / authored source descriptors (lowercased, normalized).
ALLOWED_DETERMINISTIC_GENERATORS: frozenset[str] = frozenset({
    "deterministic: policyforge strict-json format anchors v1",
    "deterministic:policyforge strict-json format anchors v1",
    "deterministic: wave m2 arithmetic anchors v1",
    "deterministic:wave m2 arithmetic anchors v1",
    "deterministic:cc0_json_anchors",
    "deterministic:c2_world",
    "deterministic:pack_d_mc",
    "authored-policyforge-exercises-v1",
    "procedural:policyforge-bounded-iter-v1",
    PHASE_ALIGNED_GENERATOR,
    ANTI_COMMENT_LOOP_GENERATOR,
    TOOL_GENERATOR,
    CLARIFY_V3_GENERATOR,
    "procedural:policyforge-harmony-tool-calls-v3",
    "procedural:policyforge-muse-atem-tool-calls-v3",
    "procedural:policyforge-counterfactual-overrides-v4",
    "procedural:policyforge-native-clean-format-v1",
})

# Exact canonical provider:model_id allowlist of verified open-weight models.
# Every entry is lowercased; optional @no-thinking, @thinking, or @<40-hex-sha> variants are stripped before lookup.
ALLOWED_OPEN_WEIGHT_MODELS: frozenset[str] = frozenset({
    # Baseten verified open-weight serverless models
    "baseten:zai-org/glm-5.4",
    "baseten:zai-org/glm-5.3-flash",
    "baseten:deepseek-ai/deepseek-v4.1-flash-1017",
    "baseten:deepseek-ai/deepseek-v4.1-flash",
    "baseten:deepseek-ai/deepseek-v4.1-flash-fast",
    "baseten:deepseek-ai/deepseek-v4.1-flash-1017-fast",
    "baseten:deepseek-ai/deepseek-v4-flash-0731",
    "baseten:deepseek-ai/deepseek-v4-pro-0813",
    "baseten:nvidia/nvidia-nemotron-3-ultra-550b-a55b",
    "baseten:nvidia/nvidia-nemotron-3.5-super-vl-120b-a12b",
    "baseten:openai/gpt-oss-120b",
    "baseten:moonshotai/kimi-k3",
    "baseten:moonshotai/kimi-k3.1-pro",
    "baseten:meta-models/muse-spark-open",
    "baseten:reflection/beam-1.0",
    # Nebius verified open-weight models
    "nebius:meta-models/muse-spark-open",
    "nebius:moonshotai/kimi-k3.1-pro",
    "nebius:deepseek-ai/deepseek-v4-pro-0813",
    "nebius:deepseek-ai/deepseek-v4.1-flash-1017-fast",
    "nebius:zai-org/glm-5.4",
    "nebius:nvidia/nemotron-3-ultra-550b-a55b",
    "nebius:reflection/beam",
    "nebius:minimaxai/minimax-m3.1-flash",
    "nebius:qwen/qwen3.8-27b",
    "nebius:qwen/qwen3-30b-a3b-instruct-2507",
    "nebius:qwen/qwen3-235b-a22b",
    "nebius:qwen/qwen3-235b-a22b-instruct-2507",
    "nebius:openai/gpt-oss-120b",
    "nebius:openai/gpt-oss-20b",
    # OpenRouter verified open-weight models (withholding closed Claude/Gemini/Qwen-Max/MiniMax-M4/MiMo-Pro/Mistral-Large)
    "openrouter:deepseek/deepseek-v4-flash-0731",
    "openrouter:deepseek/deepseek-v4-pro-0813",
    "openrouter:deepseek/deepseek-v4.1-flash",
    "openrouter:deepseek/deepseek-v4.1-flash-1017",
    "openrouter:minimax/minimax-m3.1-flash",
    "openrouter:mistralai/ministral-3b-2512",
    "openrouter:mistralai/ministral-8b-2512",
    "openrouter:nvidia/nemotron-3-nano-30b-a3b",
    "openrouter:nvidia/nemotron-3-ultra-550b-a55b",
    "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter:nvidia/nemotron-3.5-super-vl",
    "openrouter:nvidia/nemotron-3.5-super-vl:free",
    "openrouter:qwen/qwen3-14b",
    "openrouter:qwen/qwen4-35b-a3b",
    "openrouter:xiaomi/mimo-v2.6-flash",
    "openrouter:qwen/qwen3-32b",
    "openrouter:qwen/qwen3-235b-a22b",
    "openrouter:openai/gpt-oss-120b",
    "openrouter:openai/gpt-oss-20b",
    "openrouter:z-ai/glm-5.3-flash",
    # Mistral API strictly Apache-2.0 open-weight models ONLY (excludes ministral-3b-latest, mistral-medium-*, mistral-large-*)
    "mistral:mistral-small-2603",
    "mistral:magistral-small-latest",
    "mistral:ministral-14b-2512",
    # Local open-weight Hugging Face model IDs (including verified Dec 2026 SOTA 96 GB local teachers)
    "local:qwen/qwen3.8-27b-fp8",
    "local:nvidia/nvidia-nemotron-3.5-super-vl-120b-a12b-nvfp4",
    "local:google/gemma-4-31b-it",
    "local:qwen/qwen4-35b-a3b-fp8",
    "local:openai/gpt-oss-120b",
    "local:qwen/qwen3-4b-instruct-2507",
    "local:qwen/qwen3-32b",
    "local:qwen/qwen2.5-coder-32b-instruct",
    "local:mistralai/ministral-3-8b-instruct-2512-bf16",
    "local:mistralai/ministral-3-14b-instruct-2512",
    "local:meta-models/muse-glimmer-30b",
    "local:arcee-ai/muse-glimmer-30b",
    "local:whitecircle/muse-glimmer-30b",
    "local:openai/gpt-oss-20b",
    "local:unsloth/gpt-oss-20b-bf16",
    "local:google/gemma-4-26b-a4b-it",
    "local:google/gemma-4-12b-it",
    "local:google/gemma-4-e4b-it",
    "local:thinkingmachines/inkling-2-mini",
})

_ALLOWED_VARIANTS: frozenset[str] = frozenset({"no-thinking", "thinking", "low", "draft"})
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_ALLOW_RET_RE = re.compile(r"return\s+['\"](?:ALLOW|allow|approve|approved)['\"]|return\s+True\b")
_DENY_RET_RE = re.compile(r"return\s+['\"](?:DENY|deny|reject|rejected)['\"]|return\s+False\b")

_LONG_TICKS_RE = re.compile(r"`{4,}")
_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*```(?!`)([^\r\n]*)\r?$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TODO_MARKER = "TODO" + "-FINAL"
_MACHINE_PATH_RE = re.compile(r"(?:(?<![\w/])|(?<=file://))/(?:mnt/pf|Users|home|root)(?=/|[^\w.-]|$)")
_SECRET_RE = re.compile(
    r"\bhf_[A-Za-z0-9]{16,}\b|"
    r"\bsk-[A-Za-z0-9_-]{16,}\b|"
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\b(?:wc_|tvly-|fc-|dtn_)[A-Za-z0-9_-]{12,}\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_MC_FINAL_LINE_RE = re.compile(
    r"^(?:(?:the\s+answer\s+is|final\s+answer|answer)\s*[:\-]?\s*)?\(?([A-J])\)?\.?$",
    re.IGNORECASE,
)

# All keys that can hold retained training text and must be firewall-checked.
_TRAINING_TEXT_KEYS: tuple[str, ...] = (
    "prompt",
    "tools",
    "tools_json",
    "chosen",
    "rejected",
    "messages",
    "text",
    "answer",
    "solution",
    "program",
    "reference_program",
    "system",
    "instruction",
    "input",
    "output",
)


def parse_generator_spec(spec: str) -> str | None:
    """Parse and canonicalize a generator spec into exact lowercase form, or None if malformed."""
    text = str(spec or "").strip()
    if not text:
        return None
    norm_full = re.sub(r"\s+", " ", text).lower()
    if norm_full in ALLOWED_DETERMINISTIC_GENERATORS:
        return norm_full
    if ":" not in text:
        return None
    provider_raw, rest = text.split(":", 1)
    provider = provider_raw.strip().lower()
    model_raw = rest.strip()
    if not provider or not model_raw:
        return None
    compact_det = f"{provider}:{re.sub(r'\s+', ' ', model_raw).lower()}"
    if compact_det in ALLOWED_DETERMINISTIC_GENERATORS:
        return compact_det
    if "@" in model_raw:
        model_part, variant = model_raw.rsplit("@", 1)
        variant_low = variant.strip().lower()
        if variant_low not in _ALLOWED_VARIANTS and not _HEX40_RE.fullmatch(variant_low):
            return None
        model_id = model_part.strip().lower()
    else:
        model_id = model_raw.lower()
    if not model_id or any(ch.isspace() for ch in model_id):
        return None
    return f"{provider}:{model_id}"


def is_allowed_open_weight_generator(spec: str) -> bool:
    """Strictly allow only exact canonical open-weight models or registered deterministic descriptors."""
    canonical = parse_generator_spec(spec)
    if canonical is None:
        return False
    if canonical in ALLOWED_DETERMINISTIC_GENERATORS:
        return True
    return canonical in ALLOWED_OPEN_WEIGHT_MODELS


def _portable_path(path: Path, base_dir: Path) -> str:
    """Render a path cleanly without leaking machine-specific /Users/ or /home/ prefixes into manifests."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        parts = path.resolve().parts
        for anchor in ("runs", "configs", "data", "fixtures", "recipes"):
            if anchor in parts:
                idx = parts.index(anchor)
                return Path(*parts[idx:]).as_posix()
        return path.name


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_unclosed_fence(text: str) -> bool:
    return len(list(_FENCE_LINE_RE.finditer(text))) % 2 == 1


def _has_secret_or_machine_path(text: str) -> bool:
    return bool(_SECRET_RE.search(text) or _MACHINE_PATH_RE.search(text))


def validate_general_reply(text: str, *, max_chars: int = 32768) -> list[str]:
    """Explicit hygiene validator for general-role training completions."""
    violations: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return ["empty_completion"]
    if _CONTROL_CHAR_RE.search(text):
        violations.append("control_characters")
    if _LONG_TICKS_RE.search(text):
        violations.append("six_backtick_fence")
    if _has_unclosed_fence(text):
        violations.append("unclosed_fence")
    if _TODO_MARKER in text:
        violations.append("unresolved_placeholder")
    if _has_secret_or_machine_path(text):
        violations.append("secret_or_path_leak")
    if len(text) > max_chars:
        violations.append("excessive_length")
    return violations


def validate_mc_anchor_reply(text: str, *, max_chars: int = 8192) -> list[str]:
    """Explicit hygiene validator for multiple-choice anchor completions (requires clean final-line option)."""
    violations = validate_general_reply(text, max_chars=max_chars)
    if "empty_completion" in violations:
        return violations
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not non_empty_lines or not _MC_FINAL_LINE_RE.fullmatch(non_empty_lines[-1]):
        violations.append("invalid_mc_final_line")
    return violations


def _collect_strings(val: Any) -> list[str]:
    out: list[str] = []
    if isinstance(val, str):
        if val.strip():
            out.append(val)
    elif isinstance(val, list):
        for item in val:
            out.extend(_collect_strings(item))
    elif isinstance(val, dict):
        for k, v in val.items():
            if k == "role":
                continue
            out.extend(_collect_strings(v))
    return out


_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)"[^>]*>(.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAM_OPEN_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"[^>]*>')
_ATEM_PARAM_PAIR_RE = re.compile(r'<atem:parameter\s+name="([^"]+)"[^>]*>.*?</atem:parameter>', re.DOTALL)


def row_identity(row: dict[str, Any]) -> str:
    """Canonical SHA-256 identity for a training row.

    For preference rows, hashes `prompt`, `chosen`, `rejected` (preserving all turn fields such as
    `role`, `recipient`, `end_turn`, and `tool_calls`) plus `tools_json` / `tools` whenever present
    so two prompts with different available tool schemas never collide. For non-tool preference rows
    without `tools_json`/`tools`, matches the legacy `prompt`/`chosen`/`rejected` hash byte-for-byte.
    """
    if all(key in row for key in ("prompt", "chosen", "rejected")):
        core: dict[str, Any] = {key: row[key] for key in ("prompt", "chosen", "rejected")}
        for extra_key in ("tools_json", "tools"):
            if row.get(extra_key) is not None:
                core[extra_key] = row[extra_key]
    else:
        core = row
    return hashlib.sha256(json_text(core).encode("utf-8")).hexdigest()


def _parse_tools_schema(row: dict[str, Any]) -> tuple[set[str] | None, list[str]]:
    """Extract declared tool names from `tools_json` or `tools`, returning (names_or_None, errors)."""
    raw_tools = row.get("tools_json")
    has_tools_json = raw_tools is not None
    if not has_tools_json:
        raw_tools = row.get("tools")
    if raw_tools is None:
        return None, []
    parsed: Any = raw_tools
    if isinstance(raw_tools, str):
        if not raw_tools.strip():
            return None, ["tool_call_invalid_tools_json"]
        try:
            parsed = json.loads(raw_tools)
        except json.JSONDecodeError:
            return None, ["tool_call_invalid_tools_json"]
    if not isinstance(parsed, list) or not parsed:
        return None, ["tool_call_invalid_tools_json"]
    names: set[str] = set()
    for item in parsed:
        if not isinstance(item, dict):
            return None, ["tool_call_invalid_tools_json"]
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return None, ["tool_call_invalid_tools_json"]
        names.add(name.strip())
    return names, []


def validate_structured_tool_turn(
    turn: dict[str, Any],
    *,
    tool_names: set[str] | None,
    tools_errors: list[str],
) -> tuple[bool, list[str]]:
    """Validate one assistant turn for native `tool_calls` or Muse ATEM structured tool invocation.

    Returns `(is_structured_tool_turn, errors)`. Non-tool prose turns return `(False, [])` so
    callers still enforce non-empty prose `content` strictly.
    """
    errors: list[str] = []
    raw_tool_calls = turn.get("tool_calls")
    if raw_tool_calls is not None:
        if not isinstance(raw_tool_calls, list):
            return True, ["malformed_tool_calls"]
        if len(raw_tool_calls) > 0:
            errors.extend(tools_errors)
            if tool_names is None and not tools_errors:
                errors.append("tool_call_missing_tools_json")
            for call in raw_tool_calls:
                if not isinstance(call, dict):
                    errors.append("malformed_tool_call")
                    continue
                fn = call.get("function")
                if not isinstance(fn, dict):
                    errors.append("malformed_tool_call")
                    continue
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    errors.append("tool_call_missing_name")
                elif tool_names is not None and name.strip() not in tool_names:
                    errors.append("tool_call_unknown_tool")
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed_args = json.loads(args)
                    except json.JSONDecodeError:
                        errors.append("tool_call_invalid_arguments")
                    else:
                        if not isinstance(parsed_args, dict):
                            errors.append("tool_call_invalid_arguments")
                elif not isinstance(args, dict):
                    errors.append("tool_call_invalid_arguments")
            return True, list(dict.fromkeys(errors))

    recipient = turn.get("recipient")
    if isinstance(recipient, str) and recipient.strip() and recipient.strip() != "user":
        target = recipient.strip()
        errors.extend(tools_errors)
        if tool_names is None and not tools_errors:
            errors.append("tool_call_missing_tools_json")
        elif tool_names is not None and target not in tool_names:
            errors.append("tool_call_unknown_tool")
        content = turn.get("content")
        if not isinstance(content, str) or "<atem:function_calls>" not in content or "</atem:function_calls>" not in content:
            errors.append("tool_call_invalid_atem_block")
        else:
            invokes = _ATEM_INVOKE_RE.findall(content)
            if not invokes:
                errors.append("tool_call_invalid_atem_block")
            elif not any(inv_name.strip() == target for inv_name, _ in invokes):
                errors.append("tool_call_recipient_mismatch")
            for _inv_name, inv_body in invokes:
                if "<atem:parameter" in inv_body:
                    opens = _ATEM_PARAM_OPEN_RE.findall(inv_body)
                    pairs = _ATEM_PARAM_PAIR_RE.findall(inv_body)
                    if not opens or len(opens) != len(pairs) or any(not p.strip() for p in opens):
                        errors.append("tool_call_invalid_arguments")
        return True, list(dict.fromkeys(errors))

    return False, []


def _join_turns(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "\n".join(
            str(turn.get("content", "")) for turn in val if isinstance(turn, dict) and turn.get("content")
        )
    return ""


def _inspect_row(row: dict[str, Any]) -> tuple[str, list[str], list[str], list[str]]:
    """Validate single supported row shape and extract (row_shape, completions, all_retained_texts, shape_errors).

    Supported shapes:
      - 'preference': has `chosen` (with optional `prompt`, `rejected`), and NO `messages` or `text`
      - 'chat_messages': has `messages` (list of role/content dicts with >=1 assistant turn), and NO `chosen`/`rejected`/`text`
      - 'plain_text': has `text` (str), and NO `chosen`/`rejected`/`prompt`/`messages`

    Structured native tool-call turns (`tool_calls` array or Muse ATEM `recipient != "user"` with
    `<atem:function_calls>`) are validated against `tools_json`/`tools` and argument structure so
    valid tool calls with empty prose `content` pass cleanly while broken tool calls and truly
    empty prose turns still fail loud.

    Regardless of shape, `all_retained_texts` collects EVERY retained text field so nothing can escape firewall checks.
    """
    all_texts: list[str] = []
    for key in _TRAINING_TEXT_KEYS:
        if key in row and row[key] is not None:
            all_texts.extend(_collect_strings(row[key]))

    has_pref = any(row.get(k) is not None for k in ("chosen", "rejected"))
    has_prompt = row.get("prompt") is not None
    has_messages = row.get("messages") is not None
    has_text = row.get("text") is not None

    active_shapes = sum([
        bool(has_pref or (has_prompt and not has_messages and not has_text)),
        bool(has_messages),
        bool(has_text),
    ])
    if active_shapes > 1 or (has_prompt and (has_messages or has_text)):
        return "mixed", [], all_texts, ["mixed_row_format"]

    if has_pref:
        chosen_raw = row.get("chosen")
        chosen = _join_turns(chosen_raw)
        tool_names, tools_errors = _parse_tools_schema(row)
        has_structured_tool = False
        tool_errors: list[str] = []
        if isinstance(chosen_raw, list):
            for turn in chosen_raw:
                if isinstance(turn, dict):
                    is_tool, t_errs = validate_structured_tool_turn(
                        turn, tool_names=tool_names, tools_errors=tools_errors
                    )
                    if is_tool:
                        has_structured_tool = True
                        tool_errors.extend(t_errs)
        if tool_errors:
            dedup_errs = list(dict.fromkeys(tool_errors))
            return "preference", ([chosen] if chosen.strip() else []), all_texts, dedup_errs
        if not chosen.strip():
            if has_structured_tool:
                return "preference", [], all_texts, []
            return "preference", [], all_texts, ["empty_chosen"]
        return "preference", [chosen], all_texts, []

    if has_messages:
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return "chat_messages", [], all_texts, ["malformed_messages"]
        tool_names, tools_errors = _parse_tools_schema(row)
        completions: list[str] = []
        assistant_turns = 0
        for turn in msgs:
            if not isinstance(turn, dict) or not isinstance(turn.get("role"), str):
                return "chat_messages", [], all_texts, ["malformed_messages"]
            if turn["role"] == "assistant":
                assistant_turns += 1
                is_tool, t_errs = validate_structured_tool_turn(
                    turn, tool_names=tool_names, tools_errors=tools_errors
                )
                if t_errs:
                    return "chat_messages", [], all_texts, list(dict.fromkeys(t_errs))
                content = turn.get("content")
                if is_tool:
                    if isinstance(content, str) and content.strip():
                        completions.append(content)
                else:
                    if not isinstance(content, str) or not content.strip():
                        return "chat_messages", [], all_texts, ["empty_chosen"]
                    completions.append(content)
        if assistant_turns == 0:
            return "chat_messages", [], all_texts, ["empty_chosen"]
        return "chat_messages", completions, all_texts, []

    if has_text:
        txt = row.get("text")
        if not isinstance(txt, str) or not txt.strip():
            return "plain_text", [], all_texts, ["empty_chosen"]
        return "plain_text", [txt], all_texts, []

    return "empty", [], all_texts, ["empty_chosen"]


def _detect_polarity(chosen: str) -> str:
    has_allow = bool(_ALLOW_RET_RE.search(chosen))
    has_deny = bool(_DENY_RET_RE.search(chosen))
    if has_allow and has_deny:
        return "both_allow_and_deny"
    if has_allow:
        return "allow_only"
    if has_deny:
        return "deny_only"
    return "other"


def load_full_20_suite_firewall(
    project_root: Path,
    *,
    hf_cache: Path | None = None,
) -> tuple[Firewall, dict[str, Any]]:
    """Load and verify the canonical 20-suite evaluation firewall via stage_dataset_release."""
    from scripts.stage_dataset_release import _load_release_firewall

    firewall, meta = _load_release_firewall(project_root, hf_cache, full_release=True)
    _verify_firewall_coverage(firewall, require_canonical=True)
    return firewall, meta


def _verify_firewall_coverage(firewall: Firewall, *, require_canonical: bool = True) -> None:
    missing = set(ALL_20_FIREWALL_SUITES).difference(firewall.receipt)
    if missing:
        raise ValueError("firewall does not cover all 20 required eval suites; missing: " + ", ".join(sorted(missing)))
    if require_canonical:
        underpopulated: list[str] = []
        for suite in ALL_20_FIREWALL_SUITES:
            info = firewall.receipt.get(suite) or {}
            count = int(info.get("texts") or 0)
            min_expected = MIN_CANONICAL_ANCHORS_PER_SUITE.get(suite, 10)
            if count < min_expected:
                underpopulated.append(f"{suite}({count}<{min_expected})")
        if underpopulated:
            raise ValueError(
                "firewall appears synthetic/underpopulated (placeholder anchors rejected in production): "
                + ", ".join(underpopulated[:6])
            )
        if not getattr(firewall, "_blocked_families", None):
            raise ValueError("canonical firewall requires non-empty blocked_families set")


def _load_spec(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        obj = json.loads(raw)
    else:
        obj = yaml.safe_load(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: mix spec must be a mapping")
    return obj


def build_mix(
    spec: dict[str, Any],
    *,
    out_dir: Path,
    base_dir: Path = ROOT,
    firewall: Firewall | None = None,
    hf_cache: Path | None = None,
    allow_synthetic_firewall: bool = False,
) -> dict[str, Any]:
    """Mix declarative sources with strict hygiene, 20-suite firewall, and exact open-weight checks."""
    sources = spec.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("mix spec requires a non-empty 'sources' list")

    seed = int(spec.get("seed", 303))
    rng = random.Random(seed)
    total_rows_cap = spec.get("total_rows")
    if total_rows_cap is not None:
        total_rows_cap = int(total_rows_cap)
        if total_rows_cap <= 0:
            raise ValueError("total_rows must be positive")

    drop_hygiene_violations = bool(spec.get("drop_hygiene_violations", True))
    fail_on_firewall = bool(spec.get("fail_on_firewall", True))
    fail_on_closed_generator = bool(spec.get("fail_on_closed_generator", True))

    if firewall is None:
        firewall, _meta = load_full_20_suite_firewall(base_dir, hf_cache=hf_cache)
        _verify_firewall_coverage(firewall, require_canonical=True)
    else:
        _verify_firewall_coverage(firewall, require_canonical=not allow_synthetic_firewall)

    selected_rows: list[dict[str, Any]] = []
    source_reports: list[dict[str, Any]] = []
    generator_counts: Counter[str] = Counter()
    polarity_counts: Counter[str] = Counter()
    hygiene_drops: Counter[str] = Counter()
    firewall_drops = 0
    closed_gen_drops = 0

    weights = [float(src.get("weight", 1.0)) for src in sources]
    if any(w <= 0 for w in weights):
        raise ValueError("all source weights must be positive")
    weight_sum = sum(weights)

    for src, w in zip(sources, weights, strict=True):
        name = str(src.get("name") or Path(src["path"]).stem)
        src_path = Path(src["path"])
        if not src_path.is_absolute():
            src_path = (base_dir / src_path).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"source {name!r} missing file: {src_path}")

        role = str(src.get("role", "code")).strip().lower()
        if role not in SUPPORTED_ROLES:
            raise ValueError(f"source {name!r}: unsupported role {role!r}; expected one of {sorted(SUPPORTED_ROLES)}")
        allow_reasoning = bool(src.get("allow_reasoning", True))
        max_chars = int(src.get("max_chars", 32768))
        src_cap = src.get("cap")
        if src_cap is None and total_rows_cap is not None:
            src_cap = max(1, round(total_rows_cap * (w / weight_sum)))
        elif src_cap is not None:
            src_cap = int(src_cap)

        raw_rows = read_jsonl(src_path)
        clean_rows: list[dict[str, Any]] = []
        src_hygiene_dropped = 0
        src_fw_dropped = 0
        src_gen_dropped = 0

        for idx, row in enumerate(raw_rows):
            # 1. Exact canonical open-weight generator allowlist check
            gens = row.get("generated_with")
            if isinstance(gens, str):
                gens_list = [gens]
            elif isinstance(gens, list) and gens:
                gens_list = [str(g) for g in gens]
            else:
                default_gen = src.get("generated_with")
                if isinstance(default_gen, list):
                    gens_list = [str(g) for g in default_gen]
                elif default_gen:
                    gens_list = [str(default_gen)]
                else:
                    gens_list = []

            if not gens_list or any(not is_allowed_open_weight_generator(g) for g in gens_list):
                bad = [g for g in gens_list if not is_allowed_open_weight_generator(g)] or ["<missing generated_with>"]
                if fail_on_closed_generator:
                    raise ValueError(f"{name}:{idx}: disallowed or missing open-weight generator {bad}")
                src_gen_dropped += 1
                closed_gen_drops += 1
                continue

            # 2. Row-shape validation + full text extraction
            _shape, completions, all_retained_texts, shape_errors = _inspect_row(row)

            # 3. Full 20-suite strict evaluation firewall check over EVERY retained text field
            # (checked BEFORE hygiene drop so leaks in malformed/mixed rows still fail closed when fail_on_firewall=True)
            if all_retained_texts:
                try:
                    check_firewall(firewall, *all_retained_texts)
                except FirewallError as err:
                    if fail_on_firewall:
                        raise FirewallError(f"{name}:{idx}: {err}") from err
                    src_fw_dropped += 1
                    firewall_drops += 1
                    continue

            # 4. Explicit per-role hygiene check + cross-field secret/machine-path hygiene
            violations: list[str] = list(shape_errors)
            if any(_has_secret_or_machine_path(t) for t in all_retained_texts):
                violations.append("secret_or_path_leak")

            if not shape_errors:
                for comp in completions:
                    if role == "code":
                        violations.extend(validate_chosen_code_reply(comp, allow_reasoning=allow_reasoning))
                    elif role == "json_anchor":
                        violations.extend(validate_strict_json_reply(comp))
                    elif role == "mc_anchor":
                        violations.extend(validate_mc_anchor_reply(comp, max_chars=max_chars))
                    elif role == "general":
                        violations.extend(validate_general_reply(comp, max_chars=max_chars))

            violations = list(dict.fromkeys(violations))
            if violations:
                if not drop_hygiene_violations:
                    raise ValueError(f"{name}:{idx}: hygiene violations {violations}")
                hygiene_drops.update(violations)
                src_hygiene_dropped += 1
                continue

            enriched = dict(row)
            enriched["mix_source"] = name
            enriched["generated_with"] = gens_list
            clean_rows.append(enriched)

        if src_cap is not None and len(clean_rows) > src_cap:
            clean_rows = rng.sample(clean_rows, src_cap)

        for row in clean_rows:
            generator_counts.update(row["generated_with"])
            _s, comps, _all, _errs = _inspect_row(row)
            joined_comp = "\n".join(comps)
            polarity_counts[_detect_polarity(joined_comp)] += 1

        selected_rows.extend(clean_rows)
        source_reports.append({
            "name": name,
            "path": _portable_path(src_path, base_dir),
            "sha256": _sha256_file(src_path),
            "role": role,
            "raw_rows": len(raw_rows),
            "kept_rows": len(clean_rows),
            "hygiene_dropped": src_hygiene_dropped,
            "firewall_dropped": src_fw_dropped,
            "closed_generator_dropped": src_gen_dropped,
        })

    rng.shuffle(selected_rows)

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = str(spec.get("output_filename") or "mix.jsonl")
    out_jsonl = out_dir / out_name
    strip_meta = bool(spec.get("strip_metadata_for_halo", False))
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in selected_rows:
            if strip_meta and TOOL_GENERATOR in row["generated_with"]:
                emitted = halo_pair(row)
            elif strip_meta and CLARIFY_V3_GENERATOR in row["generated_with"]:
                emitted = clarify_v3_halo_pair(row)
            elif strip_meta and all(k in row for k in ("prompt", "chosen", "rejected")):
                emitted = {"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]}
                if row.get("tools_json") is not None:
                    emitted["tools_json"] = row["tools_json"]
            else:
                emitted = row
            fh.write(json_text(emitted) + "\n")

    allow_only = polarity_counts.get("allow_only", 0)
    deny_only = polarity_counts.get("deny_only", 0)
    both_pol = polarity_counts.get("both_allow_and_deny", 0)
    single_pol_total = allow_only + deny_only
    allow_ratio = round(allow_only / single_pol_total, 4) if single_pol_total else None
    deny_ratio = round(deny_only / single_pol_total, 4) if single_pol_total else None
    skew_warning = bool(single_pol_total >= 10 and (deny_ratio is not None and (deny_ratio >= 0.75 or deny_ratio <= 0.25)))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "total_rows": len(selected_rows),
        "output_jsonl": _portable_path(out_jsonl, base_dir),
        "output_sha256": _sha256_file(out_jsonl),
        "firewall_suite_count": len(firewall.receipt),
        "firewall_suites": sorted(firewall.receipt),
        "sources": source_reports,
        "hygiene_drops": dict(sorted(hygiene_drops.items())),
        "firewall_drops": firewall_drops,
        "closed_generator_drops": closed_gen_drops,
        "generators": dict(sorted(generator_counts.items())),
        "polarity_balance": {
            "allow_only": allow_only,
            "deny_only": deny_only,
            "both_allow_and_deny": both_pol,
            "other": polarity_counts.get("other", 0),
            "single_polarity_allow_ratio": allow_ratio,
            "single_polarity_deny_ratio": deny_ratio,
            "skew_warning": skew_warning,
        },
    }
    (out_dir / "mix_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Declarative JSON or YAML mix spec.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for mix.jsonl & mix_manifest.json.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root for firewall & relative paths.")
    parser.add_argument("--hf-cache", type=Path, help="Optional HF cache root for DeonticBench/B6 firewall anchors.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = _load_spec(args.config)
    manifest = build_mix(
        spec,
        out_dir=args.out,
        base_dir=args.root,
        hf_cache=args.hf_cache,
        allow_synthetic_firewall=False,
    )
    print(json.dumps({
        "out": str(args.out),
        "total_rows": manifest["total_rows"],
        "output_sha256": manifest["output_sha256"],
        "firewall_suite_count": manifest["firewall_suite_count"],
        "polarity_balance": manifest["polarity_balance"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
