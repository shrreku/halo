"""Cached remote chat requests and offline batched inference from staged weights."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import tempfile
import threading
import time
from contextlib import nullcontext
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import (HTTPHandler, HTTPRedirectHandler, HTTPSHandler, ProxyHandler,
                            Request, build_opener)

from ._deadline import deadline
from .chat_template import eval_template, gpt_oss_template, muse_glimmer_template, strip_harmony_channels


class BackendError(RuntimeError):
    """A failed or uncertain request, safe to include in run artifacts."""


REQUEST_SCHEMA_VERSION = 1


class _RetryableRequestError(BackendError):
    """The connection failed before send, or the server rejected the request."""


class _ConnectPhase:
    def connect(self):
        try:
            super().connect()
        except TimeoutError:
            raise
        except OSError as error:
            raise _RetryableRequestError(
                f"chat request failed during connect ({type(error).__name__})"
            ) from None


class _HTTPConnection(_ConnectPhase, HTTPConnection):
    pass


class _HTTPSConnection(_ConnectPhase, HTTPSConnection):
    pass


class _HTTPHandler(HTTPHandler):
    def http_open(self, req):
        return self.do_open(_HTTPConnection, req)


class _HTTPSHandler(HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_HTTPSConnection, req, context=self._context)


class ChatBackend(Protocol):
    def chat(self, prompt: str, seed: int) -> str: ...


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class CachedChat:
    """Reserve each key before sending and release it only on a known retryable failure."""

    def __init__(self, url: str, model: str, cache_dir: Path, timeout: float,
                 *, api_style: str, key: str | None = None, cpu_only: bool = False,
                 think: bool | str | None = None, max_tokens: int = 2048, context_tokens: int | None = None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("chat timeout must be finite and positive")
        self.url = url
        self.model = model
        self.timeout = timeout
        self.api_style = api_style
        self.key = key
        self.cpu_only = cpu_only
        # Ollama's think switch (bool or low/medium/high); None leaves the model default and the request unchanged.
        self.think = think
        self.max_tokens = max_tokens
        self.context_tokens = context_tokens
        endpoint = hashlib.sha256(f"{api_style}:{url}:{cpu_only}".encode()).hexdigest()
        self.cache_dir = Path(cache_dir) / endpoint
        self.opener = build_opener(ProxyHandler({}), _NoRedirect(), _HTTPHandler(), _HTTPSHandler())

    def _identity(self, prompt: str, seed: int) -> tuple[bytes, dict, dict, str]:
        body = json.dumps(self._body(prompt, seed), sort_keys=True).encode()
        legacy_identity = {"model": self.model, "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
                           "seed": seed}
        identity = {**legacy_identity, "request_schema_version": REQUEST_SCHEMA_VERSION,
                    "request_hash": hashlib.sha256(body).hexdigest()}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return body, legacy_identity, identity, key

    def cached_reply(self, prompt: str, seed: int) -> str | None:
        """Read-only lookup: return the completed reply or None; never reserves, creates or sends."""
        path = self.cache_dir / f"{self._identity(prompt, seed)[3]}.json"
        return self._read_cached(path) if path.exists() else None

    def chat(self, prompt: str, seed: int) -> str:
        body, legacy_identity, identity, key = self._identity(prompt, seed)
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            response_path = self.cache_dir / f"{key}.json"
            reservation_path = self.cache_dir / f"{key}.reserved"
            if response_path.exists():
                return self._read_cached(response_path)

            legacy_key = hashlib.sha256(json.dumps(legacy_identity, sort_keys=True).encode()).hexdigest()
            if ((self.cache_dir / f"{legacy_key}.reserved").exists()
                    and not (self.cache_dir / f"{legacy_key}.json").exists()):
                raise BackendError("legacy request already reserved; no completed response")

            try:
                with reservation_path.open("x") as reservation:
                    json.dump(identity, reservation)
                    reservation.flush()
                    os.fsync(reservation.fileno())
            except FileExistsError:
                if response_path.exists():
                    return self._read_cached(response_path)
                raise BackendError("request already reserved; no completed response") from None

            started = time.monotonic()
            try:
                reply, usage, thinking = self._request(body)
            except _RetryableRequestError:
                reservation_path.unlink()
                raise

            result = {**identity, "reply": reply, "usage": usage,
                      "latency_seconds": time.monotonic() - started}
            if thinking:
                result["thinking"] = thinking
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.cache_dir, delete=False) as temp:
                    temp_path = Path(temp.name)
                    json.dump(result, temp)
                    temp.flush()
                    os.fsync(temp.fileno())
                os.replace(temp_path, response_path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        except OSError as error:
            raise BackendError(f"chat cache failed ({type(error).__name__})") from None
        return reply

    @staticmethod
    def _read_cached(path: Path) -> str:
        try:
            reply = json.loads(path.read_text())["reply"]
        except (OSError, ValueError, KeyError, TypeError):
            raise BackendError("cached response unreadable") from None
        if not isinstance(reply, str):
            raise BackendError("cached response invalid")
        return reply

    def _body(self, prompt: str, seed: int) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "stream": False}
        options = {"temperature": 0, "seed": seed}
        if self.api_style == "ollama":
            body["options"] = {**options, "num_predict": self.max_tokens}
            if self.context_tokens is not None:
                body["options"]["num_ctx"] = self.context_tokens
            if self.cpu_only:
                body["options"]["num_gpu"] = 0
            if self.think is not None:
                body["think"] = self.think
        else:
            body.update(options, max_tokens=self.max_tokens)
        return body

    def _request(self, body: bytes) -> tuple[str, dict, str | None]:
        headers = {"Content-Type": "application/json"}
        if self.api_style != "ollama":
            headers["Authorization"] = f"Bearer {self.key}"
        try:
            request = Request(self.url, data=body, headers=headers)
            limit = nullcontext()
            if threading.current_thread() is threading.main_thread():
                limit = deadline(self.timeout, BackendError("chat request timed out"))
            with limit:
                try:
                    response = self.opener.open(request, timeout=self.timeout)
                except HTTPError as error:
                    error.close()
                    if error.code == 429 or 500 <= error.code < 600:
                        raise _RetryableRequestError(f"chat request rejected (HTTP {error.code})") from None
                    raise
                except ConnectionRefusedError:
                    raise _RetryableRequestError("chat request failed (ConnectionRefusedError)") from None
                except URLError as error:
                    if isinstance(error.reason, ConnectionRefusedError):
                        raise _RetryableRequestError("chat request failed (ConnectionRefusedError)") from None
                    raise
                with response:
                    raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ValueError("chat response too large")
            payload = json.loads(raw)
            thinking = None
            if self.api_style == "ollama":
                reply = payload["message"]["content"]
                thinking = payload["message"].get("thinking")
                tokens = {"prompt_tokens": payload.get("prompt_eval_count"),
                          "completion_tokens": payload.get("eval_count")}
            else:
                reply = payload["choices"][0]["message"]["content"]
                usage = payload.get("usage") or {}
                tokens = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")}
            if not isinstance(reply, str):
                raise ValueError("expected message text")
        except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError,
                AttributeError, RecursionError) as error:
            raise BackendError(f"chat request failed ({type(error).__name__})") from None
        if not isinstance(thinking, str):
            thinking = None
        return reply, {k: v for k, v in tokens.items() if type(v) is int and v >= 0}, thinking


class OllamaBackend(CachedChat):
    def __init__(self, cache_dir: Path, model: str = "qwen3:4b-instruct", timeout: float = 120,
                 *, cpu_only: bool = False, think: bool | str | None = None, max_tokens: int = 2048, context_tokens: int | None = None):
        super().__init__("http://localhost:11434/api/chat", model, cache_dir, timeout,
                         api_style="ollama", cpu_only=cpu_only, think=think, max_tokens=max_tokens,
                         context_tokens=context_tokens)


class OpenAICompatibleBackend(CachedChat):
    """Read OPENAI_BASE_URL and the secret named by OPENAI_API_KEY_ENV."""

    def __init__(self, cache_dir: Path, model: str, timeout: float = 120):
        key_name = os.environ.get("OPENAI_API_KEY_ENV", "OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        key = os.environ.get(key_name)
        if not base_url or not key:
            raise ValueError("OpenAI-compatible endpoint or API key is missing")
        super().__init__(base_url.rstrip("/") + "/chat/completions", model, cache_dir, timeout,
                         api_style="openai", key=key)


# Longest c2-v6 target is 771 Qwen tokens; at 512, ~13% of dev targets were cut and scored as missing programs.
LOCAL_MAX_NEW_TOKENS = 1024
LOCAL_BATCH_SIZE = 8


def _validate_max_new_tokens(value: int) -> int:
    if type(value) is not int or not 128 <= value <= 8192:
        raise ValueError("--max-new-tokens must be an integer between 128 and 8192")
    return value


def add_max_new_tokens_argument(parser: argparse.ArgumentParser) -> None:
    def parse_limit(value: str) -> int:
        try:
            return _validate_max_new_tokens(int(value))
        except ValueError:
            raise argparse.ArgumentTypeError("expected an integer between 128 and 8192") from None

    parser.add_argument("--max-new-tokens", type=parse_limit, default=LOCAL_MAX_NEW_TOKENS,
                        help="Maximum generated tokens per local reply (128..8192, default: %(default)s)")


def _offline_environment() -> None:
    # Set these before importing any HF integrations, which read flags at import time.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
                 "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "VLLM_NO_USAGE_STATS"):
        os.environ[name] = "1"


def _local_model_path(model: str) -> Path:
    path = Path(model).expanduser()
    if path.is_dir():
        path = path.absolute()
    elif path.is_absolute() or model.startswith(("./", "../", "~")):
        raise ValueError(f"model directory is missing: {model}")
    else:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(model, local_files_only=True, token=False))
    if not (path / "config.json").is_file() or (path / "adapter_config.json").is_file():
        raise ValueError("model must contain a full checkpoint; pass LoRA separately with --adapter")
    return path


def _model_family(model: Path) -> str | None:
    config = json.loads((model / "config.json").read_text())
    model_type = config.get("model_type")
    if model_type == "mistral3" and config.get("text_config", {}).get("model_type") == "ministral3":
        return "ministral3_composite"
    return model_type


MUSE_GLIMMER_GENERATION_PROMPT = "<|start|>assistant"
MUSE_GLIMMER_FINAL_CHANNEL = " to=user<|message|>"
# gpt-oss opens an `analysis` message after a bare `<|start|>assistant` and spends the fixed decode cap there. Eval
# opens its `final` channel instead, spelled exactly as the hub template renders every assistant turn in training.
GPT_OSS_GENERATION_PROMPT = "<|start|>assistant"
GPT_OSS_FINAL_CHANNEL = "<|channel|>final<|message|>"
GPT_OSS_MAX_LORA_RANK = 64
GPT_OSS_MAX_MODEL_LEN = 8192
VLLM_DEFAULT_MAX_MODEL_LEN_CAP = 16384
INKLING2_LOOP_PAD_TOKEN = "<|endoftext|>"
INKLING2_LOOP_EOS_TOKEN = "<|content_model_end_sampling|>"
INKLING2_LOOP_FINAL_PREFILL = "<|message_model|><|content_text|>"
INKLING2_LOOP_STOP_TOKENS = (INKLING2_LOOP_EOS_TOKEN, INKLING2_LOOP_PAD_TOKEN)
INKLING2_LOOP_FAMILIES = frozenset({"inkling2_loop", "inkling2_loop_text"})
NEMOTRON_H_PAD_TOKEN = "<unk>"
NEMOTRON_H_FAMILIES = frozenset({"nemotron_h", "nemotron_h_omni"})
GEMMA4_FAMILIES = frozenset({"gemma4", "gemma4_text"})
QWEN4_MOE_FAMILIES = frozenset({"qwen4_moe", "qwen4_moe_text"})
_NEMOTRON_EXPERT_TARGETS = frozenset({"up_proj", "down_proj"})
_THINK_TAG_RE = re.compile(r"</?think>")


def prompt_opens_think(rendered_prompt: str) -> bool:
    """Return True when a rendered chat prompt leaves a `<think>` tag open for generation."""
    if not isinstance(rendered_prompt, str) or "<think>" not in rendered_prompt:
        return False
    last_open = rendered_prompt.rfind("<think>")
    last_close = rendered_prompt.rfind("</think>")
    return last_open > last_close


def strip_thinking_blocks(text: str, *, starts_in_think: bool = False) -> tuple[str, dict[str, Any]]:
    """Separate `<think>...</think>` blocks from final text and return `(final_text, telemetry)`.

    Handles both explicit `<think>...</think>` spans and prompt-opened thinking
    (where the rendered prompt ends with `<think>\\n` so the completion begins inside
    thinking and emits only `</think>`). If a reply leaves `<think>` unclosed at EOF
    (truncated inside thinking), returns `""` with `unclosed_think=True` so downstream
    scorers never false-trigger `<tool_call>` or stray answers inside incomplete reasoning.
    """
    if not isinstance(text, str) or not text:
        return "", {
            "think_chars": 0,
            "final_chars": 0,
            "had_think_block": bool(starts_in_think),
            "unclosed_think": bool(starts_in_think),
            "think_block_count": 1 if starts_in_think else 0,
        }

    in_think = bool(starts_in_think)
    had_think = bool(starts_in_think)
    think_chars = 0
    think_blocks = 1 if starts_in_think else 0
    final_parts: list[str] = []
    pos = 0

    for match in _THINK_TAG_RE.finditer(text):
        chunk = text[pos : match.start()]
        tag = match.group(0)
        if tag == "<think>":
            if in_think:
                think_chars += len(chunk) + len(tag)
            else:
                if chunk:
                    final_parts.append(chunk)
                in_think = True
                had_think = True
                think_blocks += 1
        else:
            if in_think:
                think_chars += len(chunk)
                in_think = False
            elif not had_think:
                prefix = "".join(final_parts) + chunk
                final_parts.clear()
                think_chars += len(prefix)
                had_think = True
                think_blocks += 1
            else:
                final_parts.append(chunk + tag)
        pos = match.end()

    tail = text[pos:]
    if in_think:
        think_chars += len(tail)
        return "", {
            "think_chars": think_chars,
            "final_chars": 0,
            "had_think_block": True,
            "unclosed_think": True,
            "think_block_count": think_blocks,
        }

    if tail:
        final_parts.append(tail)

    if not had_think:
        return text, {
            "think_chars": 0,
            "final_chars": len(text),
            "had_think_block": False,
            "unclosed_think": False,
            "think_block_count": 0,
        }

    final_text = "".join(final_parts).strip()
    return final_text, {
        "think_chars": think_chars,
        "final_chars": len(final_text),
        "had_think_block": True,
        "unclosed_think": False,
        "think_block_count": think_blocks,
    }


def strip_inkling_markers(text: str) -> str:
    """Strip Inkling-2-Mini special channel/stop markers without clobbering tool calls or post-thinking text."""
    out = text
    for marker in (INKLING2_LOOP_EOS_TOKEN, INKLING2_LOOP_PAD_TOKEN):
        if marker in out:
            out = out.split(marker, 1)[0]
    if "<|content_invoke_tool_json|>" in out:
        return out.strip()
    if "<|content_text|>" in out:
        parts: list[str] = []
        for seg in out.split("<|end_message|>"):
            if "<|content_text|>" in seg:
                body = seg.split("<|content_text|>", 1)[1]
                if "<|end_content|>" in body:
                    body = body.split("<|end_content|>", 1)[0]
                parts.append(body.strip())
        if parts:
            return "\n".join(p for p in parts if p).strip()
    for marker in ("<|end_content|>", "<|end_message|>"):
        if marker in out:
            out = out.split(marker, 1)[0]
    return out.strip()


def _maybe_apply_nemotron_h_peft_patches() -> bool:
    """Register Halo's Nemotron-H Mamba2 out_proj LoRA patch before PeftModel.from_pretrained."""
    try:
        from halo.models.nemotron_h import apply_nemotron_h_patches
    except ImportError:
        return False
    apply_nemotron_h_patches()
    return True


def _inkling_fallback_stop_token_ids(tokenizer) -> list[int]:
    ids: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for token in INKLING2_LOOP_STOP_TOKENS:
            token_id = convert(token)
            if isinstance(token_id, int) and token_id >= 0 and token_id != unk_id and token_id not in ids:
                ids.append(token_id)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not ids and isinstance(pad_id, int):
        ids.append(pad_id)
    return ids


def _vllm_accepts_kwarg(vllm_module, name: str) -> bool:
    parameters = inspect.signature(vllm_module.LLM).parameters
    if name in parameters:
        return True
    return (
        any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        and hasattr(vllm_module, "EngineArgs")
        and name in inspect.signature(vllm_module.EngineArgs).parameters
    )


def _is_mistral_common_tokenizer(tokenizer: Any) -> bool:
    """Detect transformers >=5.x MistralCommonBackend which ignores special tokens in .encode(str)."""
    return "mistralcommon" in type(tokenizer).__name__.lower()


def _maybe_replace_mistral_common_tokenizer(tokenizer: Any, model: Path) -> tuple[Any, bool]:
    """Swap MistralCommonBackend for PreTrainedTokenizerFast when tokenizer.json is present.

    In transformers 5.x + vLLM 0.32+, Tekken-equipped Ministral-3 checkpoints auto-load
    MistralCommonBackend, whose apply_chat_template(tokenize=False) + encode(str) emits literal
    ASCII for [INST], [/INST], [AVAILABLE_TOOLS] and drops [TOOL_CALLS] on decode.
    """
    if not _is_mistral_common_tokenizer(tokenizer) or not (model / "tokenizer.json").is_file():
        return tokenizer, False
    from transformers import PreTrainedTokenizerFast

    fast = PreTrainedTokenizerFast.from_pretrained(str(model), local_files_only=True, token=False)
    if _is_mistral_common_tokenizer(fast):
        return tokenizer, False
    return fast, True


def _configure_nemotron_pad_token(tokenizer) -> None:
    """Prefer `<unk>` (config.json pad_token_id=0) over EOS `<|im_end|>` for Nemotron-H tokenizers."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None and pad_id != eos_id:
        return
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk_id = convert(NEMOTRON_H_PAD_TOKEN) if callable(convert) else None
    if isinstance(unk_id, int) and unk_id >= 0:
        tokenizer.pad_token = NEMOTRON_H_PAD_TOKEN
    elif pad_id is None:
        tokenizer.pad_token = NEMOTRON_H_PAD_TOKEN


class _UnverifiedMinistralTemplate(ValueError):
    pass


def _nemotron_thinking_enabled(obj: Any) -> bool:
    return bool(getattr(obj, "nemotron_h", False) and os.environ.get("PF_NEMOTRON_ENABLE_THINKING") == "1")


class _LocalChat:
    max_new_tokens = LOCAL_MAX_NEW_TOKENS
    replies_at_token_limit = 0
    ministral_composite = False
    muse_glimmer = False
    gpt_oss = False
    inkling2_loop = False
    gemma4 = False
    nemotron_h = False
    qwen4_moe = False
    _ministral_template_override: str | None = None

    @property
    def nemotron_thinking_enabled(self) -> bool:
        return _nemotron_thinking_enabled(self)

    def reset_thinking_telemetry(self) -> None:
        self._thinking_records: list[dict[str, Any]] = []
        self.last_thinking_stats: list[dict[str, Any]] = []

    def thinking_telemetry(self) -> dict[str, Any]:
        records = list(getattr(self, "_thinking_records", ()))
        raw_tokens = [r["raw_tokens"] for r in records if isinstance(r.get("raw_tokens"), int)]
        return {
            "replies": len(records),
            "had_think_block_count": sum(1 for r in records if r.get("had_think_block")),
            "unclosed_think_count": sum(1 for r in records if r.get("unclosed_think")),
            "think_chars_total": sum(int(r.get("think_chars", 0)) for r in records),
            "final_chars_total": sum(int(r.get("final_chars", 0)) for r in records),
            "raw_tokens_total": sum(raw_tokens) if raw_tokens else 0,
        }

    def _postprocess_nemotron_thinking(
        self,
        raw_texts: list[str],
        rendered_prompts: list[str],
        *,
        raw_token_counts: list[int] | None = None,
    ) -> list[str]:
        records = getattr(self, "_thinking_records", None)
        if records is None:
            records = []
            self._thinking_records = records
        batch_stats: list[dict[str, Any]] = []
        cleaned: list[str] = []
        for idx, (raw, rendered) in enumerate(zip(raw_texts, rendered_prompts, strict=True)):
            final_text, meta = strip_thinking_blocks(raw, starts_in_think=prompt_opens_think(rendered))
            if raw_token_counts is not None and idx < len(raw_token_counts):
                meta["raw_tokens"] = int(raw_token_counts[idx])
            batch_stats.append(meta)
            records.append(meta)
            cleaned.append(final_text)
        self.last_thinking_stats = batch_stats
        return cleaned

    def _render(self, prompt: str) -> str:
        return _LocalChat.render_messages(self, [{"role": "user", "content": prompt}])

    def render_messages(self, messages: list[dict], *, tools: list[dict] | None = None) -> str:
        template_options = {}
        final_channel = False
        if getattr(self, "ministral_composite", False):
            # The native template uses today's date in its default system prompt.
            # Fix the clock so base, adapter and training prompts match across reruns.
            # Full SFT checkpoints already carry the verified pinned template.
            template = getattr(self, "_ministral_template_override", None)
            if template is None:
                try:
                    template = eval_template(self.tokenizer.chat_template)
                except ValueError as error:
                    raise _UnverifiedMinistralTemplate(str(error)) from None
            template_options["chat_template"] = template
        elif getattr(self, "muse_glimmer", False):
            template_options["chat_template"] = muse_glimmer_template()
            final_channel = True
        elif getattr(self, "gpt_oss", False):
            # The hub template stamps today's date into the system block; pin it like Ministral's.
            raw_tpl = getattr(self.tokenizer, "chat_template", None)
            template_options["chat_template"] = eval_template(raw_tpl) if raw_tpl else gpt_oss_template()
            effort_env = (os.environ.get("PF_GPTOSS_REASONING_EFFORT") or "").strip().lower()
            if effort_env:
                template_options["reasoning_effort"] = effort_env
                final_channel = False
            else:
                final_channel = True
        elif getattr(self, "inkling2_loop", False):
            # Inkling-2-Mini ignores enable_thinking=False and defaults to reasoning_effort=0.9.
            # Pass reasoning_effort="none" so eval emits "Thinking effort level: 0" matching training.
            template_options["reasoning_effort"] = "none"
        if tools:
            template_options["tools"] = tools
            final_channel = False
        enable_thinking = _nemotron_thinking_enabled(self)
        # Qwen3 supports this switch. Templates without a thinking mode ignore it.
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking, **template_options,
        )
        if not tools and getattr(self, "inkling2_loop", False) and not rendered.endswith(INKLING2_LOOP_FINAL_PREFILL):
            rendered += INKLING2_LOOP_FINAL_PREFILL
            return rendered
        if getattr(self, "gpt_oss", False) and final_channel:
            # Native low-effort Harmony templates (e.g. harmony_template_v3_low.jinja) let the model
            # open its own concise analysis + final channel without forcing final-channel bypass.
            if "Reasoning: low" in rendered:
                return rendered
            if not rendered.endswith(GPT_OSS_GENERATION_PROMPT):
                raise ValueError("gpt-oss prompt must end with the bare assistant header")
            return rendered + GPT_OSS_FINAL_CHANNEL
        if final_channel:
            # Muse Glimmer has no thinking switch: after a bare `<|start|>assistant` it opens a `to=self` reasoning
            # message and spends the fixed decode cap there. Open the final message to the user instead, spelled as
            # the template renders every training reply.
            if not rendered.endswith(MUSE_GLIMMER_GENERATION_PROMPT):
                raise ValueError("Muse Glimmer prompt must end with the bare assistant header")
            rendered += MUSE_GLIMMER_FINAL_CHANNEL
        return rendered

    def _encode(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(self._render(prompt), add_special_tokens=False)

    def _template_fingerprint(self, model: Path) -> dict:
        """Record the exact assets and a separate fingerprint for format-equivalent templates."""
        rendered = self._render("PolicyForge tokenizer fingerprint v1.")
        rendered_sha = hashlib.sha256(rendered.encode()).hexdigest()
        files = set()
        for pattern in ("tokenizer*", "chat_template*", "chat_templates/*.jinja", "vocab.*",
                        "merges.*", "special_tokens_map.json", "added_tokens.json", "*.model",
                        "*.tiktoken", "tekken.json", "spiece.*", "sentencepiece*"):
            files.update(path for path in model.glob(pattern) if path.is_file())
        file_hashes = {}
        for path in sorted(files):
            with path.open("rb") as source:
                file_hashes[path.relative_to(model).as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
        parts = {"rendered_sha256": rendered_sha, "tokenizer_file_sha256": file_hashes}
        compatible_files = {name: digest for name, digest in file_hashes.items()
                            if name != "chat_template.jinja" and not name.startswith("chat_templates/")}
        if "tokenizer_config.json" in compatible_files:
            config = json.loads((model / "tokenizer_config.json").read_text(encoding="utf-8"))
            config.pop("chat_template", None)
            compatible_files["tokenizer_config.json"] = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()).hexdigest()
        probes = [rendered, self._render('Compile this policy.\n{"case": "signed-day window", "amount": -3}')]
        compatible = {
            "version": 1,
            "probes": [(hashlib.sha256(probe.encode()).hexdigest(),
                        self.tokenizer.encode(probe, add_special_tokens=False)) for probe in probes],
            "tokenizer_file_sha256": compatible_files,
        }
        return {"template_sha256": hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(),
                "template_compat_sha256": hashlib.sha256(json.dumps(compatible, sort_keys=True).encode()).hexdigest(),
                **parts}


def _hits_token_limit(tokens: list[int], eos_ids: set[int], max_new_tokens: int | None = None) -> bool:
    # Transformers pads rows that finish before other rows in a batch.
    limit = LOCAL_MAX_NEW_TOKENS if max_new_tokens is None else max_new_tokens
    return len(tokens) == limit and eos_ids.isdisjoint(tokens[:-1])


def _ensure_chat_template(tokenizer, model: Path) -> None:
    if getattr(tokenizer, "chat_template", None):
        return
    template_file = model / "chat_template.jinja"
    if template_file.is_file():
        tokenizer.chat_template = template_file.read_text(encoding="utf-8")


class TransformersBackend(_LocalChat):
    engine = "transformers"

    def __init__(self, model: Path, adapter: Path | None, *, max_new_tokens: int = LOCAL_MAX_NEW_TOKENS):
        self.max_new_tokens = _validate_max_new_tokens(max_new_tokens)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        family = _model_family(model)
        self.ministral_composite = family == "ministral3_composite"
        self.muse_glimmer = family == "muse_glimmer"
        self.gpt_oss = family == "gpt_oss"
        self.inkling2_loop = family in INKLING2_LOOP_FAMILIES
        self.gemma4 = family in GEMMA4_FAMILIES
        self.nemotron_h = family in NEMOTRON_H_FAMILIES
        self.qwen4_moe = family in QWEN4_MOE_FAMILIES
        model_class = AutoModelForCausalLM
        if (self.ministral_composite or self.muse_glimmer
                or family in ("inkling2_loop", "gemma4", "nemotron_h_omni", "qwen4_moe")):
            from transformers import AutoModelForImageTextToText

            model_class = AutoModelForImageTextToText

        self.torch = torch
        tok_kwargs: dict = {"local_files_only": True, "token": False}
        if self.qwen4_moe:
            tok_kwargs["trust_remote_code"] = True
        self.tokenizer = AutoTokenizer.from_pretrained(model, **tok_kwargs)
        if self.ministral_composite:
            self.tokenizer, _ = _maybe_replace_mistral_common_tokenizer(self.tokenizer, model)
        _ensure_chat_template(self.tokenizer, model)
        self.tokenizer.padding_side = "left"
        if self.nemotron_h:
            _configure_nemotron_pad_token(self.tokenizer)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            elif self.inkling2_loop:
                self.tokenizer.pad_token = INKLING2_LOOP_PAD_TOKEN
        if self.tokenizer.pad_token_id is None:
            raise ValueError("tokenizer has neither a padding nor an EOS token")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        load_kwargs = {"torch_dtype": dtype, "local_files_only": True, "token": False}
        if self.nemotron_h:
            load_kwargs["trust_remote_code"] = False
        elif self.qwen4_moe:
            load_kwargs["trust_remote_code"] = True
        if self.gemma4:
            # Gemma 4 full-attention layers have global_head_dim=512, rejected by FA2/FA4.
            load_kwargs["attn_implementation"] = "sdpa"
        weights = model_class.from_pretrained(model, **load_kwargs)
        if adapter is not None:
            if self.nemotron_h:
                _maybe_apply_nemotron_h_peft_patches()
            from peft import PeftModel

            weights = PeftModel.from_pretrained(weights, str(adapter), local_files_only=True, token=False)
        self.weights = weights.to(self.device).eval()

    def _fallback_eos_token_ids(self) -> list[int]:
        if not self.inkling2_loop:
            return []
        return _inkling_fallback_stop_token_ids(self.tokenizer)

    def generate(self, prompts: list[str], *, temperature: float = 0, seed: int = 0) -> list[str]:
        strip_think = self.nemotron_thinking_enabled
        if strip_think:
            rendered_prompts = [self._render(prompt) for prompt in prompts]
            encoded = [{"input_ids": self.tokenizer.encode(r, add_special_tokens=False)} for r in rendered_prompts]
        else:
            rendered_prompts = []
            encoded = [{"input_ids": self._encode(prompt)} for prompt in prompts]
        batch = self.tokenizer.pad(
            encoded,
            padding=True, return_attention_mask=True, return_tensors="pt",
        ).to(self.device)
        sampling = {"temperature": temperature, "top_k": 0, "top_p": 1.0} if temperature else {}
        if sampling:
            self.torch.manual_seed(seed)
        eos = getattr(getattr(self.weights, "generation_config", None), "eos_token_id", None)
        stop_kwargs = {}
        if eos is None:
            fallback_eos = self._fallback_eos_token_ids()
            if fallback_eos:
                eos = fallback_eos if len(fallback_eos) > 1 else fallback_eos[0]
                stop_kwargs["eos_token_id"] = eos
        with self.torch.inference_mode():
            generated = self.weights.generate(
                **batch, do_sample=bool(sampling), num_beams=1, max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id, **stop_kwargs, **sampling,
            )
        new_tokens = generated[:, batch["input_ids"].shape[1]:]
        token_lists = new_tokens.tolist()
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
        self.replies_at_token_limit += sum(
            _hits_token_limit(tokens, eos_ids, self.max_new_tokens) for tokens in token_lists
        )
        if self.gpt_oss or self.inkling2_loop:
            raw_decoded = self.tokenizer.batch_decode(
                new_tokens, skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            pad_tok = getattr(self.tokenizer, "pad_token", None)
            cleaned = []
            for text in raw_decoded:
                if pad_tok:
                    text = text.replace(pad_tok, "")
                cleaned.append(strip_harmony_channels(text) if self.gpt_oss else strip_inkling_markers(text))
            return cleaned
        decoded = self.tokenizer.batch_decode(
            new_tokens, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if strip_think:
            return self._postprocess_nemotron_thinking(
                decoded, rendered_prompts, raw_token_counts=[len(t) for t in token_lists]
            )
        return decoded


def _load_generation_stop_token_ids(model: Path) -> list[int]:
    """Read multi-EOS stop_token_ids from checkpoint generation_config.json.

    When VLLMBackend passes `generation_config="vllm"`, vLLM ignores checkpoint
    `generation_config.json` and drops secondary EOS tokens (such as Gemma-4's
    `<turn|>` id 106 in `[1, 106, 50]`), causing greedy replies to run to max_tokens.
    """
    cfg_path = model / "generation_config.json"
    if not cfg_path.is_file():
        return []
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    eos = cfg.get("eos_token_id")
    if isinstance(eos, int) and not isinstance(eos, bool):
        return [eos]
    if isinstance(eos, (list, tuple)):
        ids: list[int] = []
        for item in eos:
            if isinstance(item, int) and not isinstance(item, bool) and item not in ids:
                ids.append(item)
        return ids
    return []


def _vllm_max_model_len(model: Path) -> int | None:
    """Resolve an automatic KV-cache-safe `max_model_len` for vLLM.

    Honors `PF_VLLM_MAX_MODEL_LEN` when set; otherwise caps long-context models
    (whose `max_position_embeddings` or `text_config.max_position_embeddings`
    exceeds `VLLM_DEFAULT_MAX_MODEL_LEN_CAP` = 16384, e.g. Qwen3/Qwen3.5/Ministral-3
    at 262144) so vLLM does not OOM allocating KV cache on 24–40 GB GPUs.
    """
    raw_env = os.environ.get("PF_VLLM_MAX_MODEL_LEN", "").strip()
    if raw_env:
        try:
            env_len = int(raw_env)
        except ValueError:
            raise ValueError(f"PF_VLLM_MAX_MODEL_LEN must be a positive integer, got {raw_env!r}") from None
        if env_len <= 0:
            raise ValueError(f"PF_VLLM_MAX_MODEL_LEN must be a positive integer, got {raw_env!r}")
        return env_len
    cfg_path = model / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    text_cfg = cfg.get("text_config")
    max_pos = text_cfg.get("max_position_embeddings") if isinstance(text_cfg, dict) else None
    if not isinstance(max_pos, int) or isinstance(max_pos, bool):
        max_pos = cfg.get("max_position_embeddings")
    if isinstance(max_pos, int) and not isinstance(max_pos, bool) and max_pos > VLLM_DEFAULT_MAX_MODEL_LEN_CAP:
        return VLLM_DEFAULT_MAX_MODEL_LEN_CAP
    return None


class VLLMBackend(_LocalChat):
    engine = "vllm"

    def __init__(self, model: Path, adapter: Path | None, *, enforce_eager: bool = True,
                 enable_prefix_caching: bool | None = None, max_new_tokens: int = LOCAL_MAX_NEW_TOKENS,
                 max_model_len: int | None = None):
        self.max_new_tokens = _validate_max_new_tokens(max_new_tokens)
        family = _model_family(model)
        self.ministral_composite = family == "ministral3_composite"
        self.muse_glimmer = family == "muse_glimmer"
        self.gpt_oss = family == "gpt_oss"
        self.inkling2_loop = family in INKLING2_LOOP_FAMILIES
        self.gemma4 = family in GEMMA4_FAMILIES
        self.nemotron_h = family in NEMOTRON_H_FAMILIES
        self.qwen4_moe = family in QWEN4_MOE_FAMILIES
        if self.ministral_composite and adapter is not None:
            raise ValueError(
                "Ministral composite LoRA adapters cannot be loaded raw in vLLM (language_model.* PEFT prefix "
                "mismatch). Export a standalone BF16 merged checkpoint first via:\n"
                f"  python3 scripts/export_merged_bf16.py --base {model} --adapter {adapter} --out <merged_dir>\n"
                "then evaluate <merged_dir> with --engine vllm (without --adapter), or pass --engine transformers."
            )
        if self.nemotron_h and adapter is not None:
            adapter_cfg = json.loads((adapter / "adapter_config.json").read_text())
            targets = adapter_cfg.get("target_modules") or []
            target_items = [str(t) for t in targets] if isinstance(targets, list) else [str(targets)]
            if any(tok in item for item in target_items for tok in _NEMOTRON_EXPERT_TARGETS):
                raise ValueError(
                    "Nemotron-H expert LoRA adapters (up_proj/down_proj) cannot be loaded raw in vLLM. "
                    "Fold during training with merge_expert_lora_on_save: true and evaluate the exported BF16 "
                    "checkpoint without --adapter."
                )

        import vllm

        options = {"enforce_eager": enforce_eager}
        if self.gpt_oss:
            options.update(enable_prefix_caching=False, max_model_len=GPT_OSS_MAX_MODEL_LEN)
            if os.environ.get("PF_GPTOSS_LORA") == "1":
                options.update(enable_lora=True, max_lora_rank=GPT_OSS_MAX_LORA_RANK)
        if self.ministral_composite and (model / "tokenizer.json").is_file() and _vllm_accepts_kwarg(vllm, "tokenizer_mode"):
            options["tokenizer_mode"] = "hf"
        if family in ("gemma4", "qwen4_moe", "ministral3_composite", "qwen3_5") and _vllm_accepts_kwarg(vllm, "language_model_only"):
            options["language_model_only"] = True
        if self.nemotron_h and _vllm_accepts_kwarg(vllm, "mamba_ssm_cache_dtype"):
            options["mamba_ssm_cache_dtype"] = "float32"
        if enable_prefix_caching is not None:
            options["enable_prefix_caching"] = enable_prefix_caching
        if _vllm_accepts_kwarg(vllm, "generation_config"):
            options["generation_config"] = "vllm"
        if max_model_len is not None:
            if type(max_model_len) is not int or max_model_len <= 0:
                raise ValueError("max_model_len must be a positive integer")
            options["max_model_len"] = max_model_len
        elif "max_model_len" not in options:
            capped_len = _vllm_max_model_len(model)
            if capped_len is not None:
                options["max_model_len"] = capped_len
        self.lora_request = None
        if adapter is not None:
            from vllm.lora.request import LoRARequest

            config = json.loads((adapter / "adapter_config.json").read_text())
            rank = max([config["r"], *config.get("rank_pattern", {}).values()])
            supported = (8, 16, 32, 64, 128, 256, 320, 512)
            max_rank = next((value for value in supported if value >= rank), None)
            if max_rank is None:
                raise ValueError("LoRA rank exceeds vLLM's supported range")
            options.update(enable_lora=True, max_lora_rank=max_rank)
            self.lora_request = LoRARequest("policyforge", 1, str(adapter))
        self.weights = vllm.LLM(
            model=str(model), tokenizer=str(model), trust_remote_code=self.qwen4_moe, **options
        )
        self.tokenizer = self.weights.get_tokenizer()
        self._ministral_hf_detokenize = False
        if (self.ministral_composite or self.muse_glimmer or self.gemma4 or self.nemotron_h
                or self.inkling2_loop or self.qwen4_moe) and (
            not hasattr(self.tokenizer, "apply_chat_template")
            or not getattr(self.tokenizer, "chat_template", None)
        ):
            from transformers import AutoTokenizer

            tok_kwargs: dict = {"local_files_only": True, "token": False}
            if self.qwen4_moe:
                tok_kwargs["trust_remote_code"] = True
            self.tokenizer = AutoTokenizer.from_pretrained(str(model), **tok_kwargs)
        if self.ministral_composite:
            self.tokenizer, self._ministral_hf_detokenize = _maybe_replace_mistral_common_tokenizer(
                self.tokenizer, model
            )
        _ensure_chat_template(self.tokenizer, model)
        if self.nemotron_h:
            _configure_nemotron_pad_token(self.tokenizer)
        self.sampling_params = vllm.SamplingParams
        self._stop_token_ids = _load_generation_stop_token_ids(model)
        if self.inkling2_loop:
            end_msg_id = self.tokenizer.convert_tokens_to_ids("<|end_message|>") if callable(getattr(self.tokenizer, "convert_tokens_to_ids", None)) else None
            if end_msg_id is not None and end_msg_id in self._stop_token_ids:
                self._stop_token_ids = [tid for tid in self._stop_token_ids if tid != end_msg_id]
            if not self._stop_token_ids:
                self._stop_token_ids = _inkling_fallback_stop_token_ids(self.tokenizer)
        self._sampling_extra: dict = {"skip_special_tokens": False} if (self.gpt_oss or self.inkling2_loop) else {}
        if self.inkling2_loop:
            self._sampling_extra["include_stop_str_in_output"] = True
        if (
            len(self._stop_token_ids) > 1
            or ((self.gemma4 or self.inkling2_loop or self.qwen4_moe) and self._stop_token_ids)
        ):
            self._sampling_extra["stop_token_ids"] = list(self._stop_token_ids)
        self.params = self.sampling_params(temperature=0, max_tokens=self.max_new_tokens, **self._sampling_extra)

    def generate(self, prompts: list[str], *, temperature: float = 0, seed: int = 0) -> list[str]:
        rendered = [self._render(prompt) for prompt in prompts] if self.nemotron_thinking_enabled else []
        tokens = ([self.tokenizer.encode(text, add_special_tokens=False) for text in rendered]
                  if rendered else [self._encode(prompt) for prompt in prompts])
        return self._generate_tokens(tokens, rendered, temperature=temperature, seed=seed)

    def generate_messages(self, conversations: list[list[dict]], *,
                          tools: list[list[dict] | None]) -> list[str]:
        rendered = [self.render_messages(messages, tools=schema)
                    for messages, schema in zip(conversations, tools, strict=True)]
        tokens = [self.tokenizer.encode(text, add_special_tokens=False) for text in rendered]
        return self._generate_tokens(tokens, rendered, preserve_tools=any(tools))

    def _generate_tokens(self, tokens: list[list[int]], rendered_prompts: list[str], *,
                         temperature: float = 0, seed: int = 0, preserve_tools: bool = False) -> list[str]:
        strip_think = self.nemotron_thinking_enabled
        requests = [{"prompt_token_ids": sequence} for sequence in tokens]
        params = self.params if not temperature else self.sampling_params(
            temperature=temperature, seed=seed, max_tokens=self.max_new_tokens, **self._sampling_extra,
        )
        if preserve_tools:
            params = self.sampling_params(temperature=0, max_tokens=self.max_new_tokens,
                                          **{**self._sampling_extra, "skip_special_tokens": False})
        results = self.weights.generate(requests, params, lora_request=self.lora_request, use_tqdm=False)
        outputs = [result.outputs[0] for result in results]
        self.replies_at_token_limit += sum(len(result.token_ids) >= self.max_new_tokens for result in outputs)
        if getattr(self, "_ministral_hf_detokenize", False):
            return [
                self.tokenizer.decode(
                    list(result.token_ids),
                    skip_special_tokens=not preserve_tools,
                    clean_up_tokenization_spaces=False,
                )
                for result in outputs
            ]
        if preserve_tools:
            return [result.text for result in outputs]
        if self.gpt_oss:
            return [strip_harmony_channels(result.text) for result in outputs]
        if self.inkling2_loop:
            return [strip_inkling_markers(result.text) for result in outputs]
        texts = [result.text for result in outputs]
        if strip_think:
            return self._postprocess_nemotron_thinking(
                texts, rendered_prompts, raw_token_counts=[len(result.token_ids) for result in outputs]
            )
        return texts


def load_local_backend(model: str, adapter: Path | None, engine: str, *, expect_template_sha: str | None = None,
                       enforce_eager: bool = True, enable_prefix_caching: bool | None = None,
                       max_new_tokens: int = LOCAL_MAX_NEW_TOKENS):
    """Use staged weights and optionally require the base's exact or rendered compatibility SHA."""
    _validate_max_new_tokens(max_new_tokens)
    _offline_environment()
    model_path = _local_model_path(model)
    if adapter is not None:
        adapter = adapter.resolve(strict=True)
        config = json.loads((adapter / "adapter_config.json").read_text())
        if config.get("peft_type") != "LORA":
            raise ValueError("--adapter must be a staged LoRA adapter")
        if not (adapter / "adapter_model.safetensors").is_file():
            raise ValueError("--adapter must contain adapter_model.safetensors")
    options = {"enforce_eager": enforce_eager} if engine == "vllm" else {}
    if max_new_tokens != LOCAL_MAX_NEW_TOKENS:
        options["max_new_tokens"] = max_new_tokens
    if engine == "vllm" and enable_prefix_caching is not None:
        options["enable_prefix_caching"] = enable_prefix_caching
    backend = {"transformers": TransformersBackend, "vllm": VLLMBackend}[engine](model_path, adapter, **options)
    try:
        fingerprint = backend._template_fingerprint(model_path)
    except _UnverifiedMinistralTemplate:
        # A reformatted pinned template may have no clock and a different raw SHA.
        # It must match the caller's compatibility SHA before the backend is returned.
        template = backend.tokenizer.chat_template
        if expect_template_sha is None or not isinstance(template, str) or "strftime_now" in template:
            raise
        backend._ministral_template_override = template
        fingerprint = backend._template_fingerprint(model_path)
    observed = fingerprint["template_sha256"]
    if expect_template_sha is not None:
        if expect_template_sha == observed and getattr(backend, "_ministral_template_override", None) is None:
            fingerprint["template_verification"] = "exact"
        elif expect_template_sha == fingerprint.get("template_compat_sha256"):
            fingerprint["template_verification"] = "rendered"
        else:
            raise ValueError(f"template/tokenizer SHA-256 mismatch: expected {expect_template_sha}, got {observed}")
    backend.template_fingerprint = fingerprint
    backend.model_path = str(model_path)
    return backend
