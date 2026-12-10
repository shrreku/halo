"""Cached remote chat requests and offline batched inference from staged weights."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import tempfile
import threading
import time
from contextlib import nullcontext
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import (HTTPHandler, HTTPRedirectHandler, HTTPSHandler, ProxyHandler,
                            Request, build_opener)

from ._deadline import deadline
from .chat_template import eval_template, muse_glimmer_template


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


class _UnverifiedMinistralTemplate(ValueError):
    pass


class _LocalChat:
    replies_at_token_limit = 0
    ministral_composite = False
    muse_glimmer = False
    _ministral_template_override: str | None = None

    def _render(self, prompt: str) -> str:
        template_options = {}
        final_channel = False
        if self.ministral_composite:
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
        elif self.muse_glimmer:
            template_options["chat_template"] = muse_glimmer_template()
            final_channel = True
        # Qwen3 supports this switch. Templates without a thinking mode ignore it.
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False, **template_options,
        )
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


def _hits_token_limit(tokens: list[int], eos_ids: set[int]) -> bool:
    # Transformers pads rows that finish before other rows in a batch.
    return len(tokens) == LOCAL_MAX_NEW_TOKENS and eos_ids.isdisjoint(tokens[:-1])


def _ensure_chat_template(tokenizer, model: Path) -> None:
    if getattr(tokenizer, "chat_template", None):
        return
    template_file = model / "chat_template.jinja"
    if template_file.is_file():
        tokenizer.chat_template = template_file.read_text(encoding="utf-8")


class TransformersBackend(_LocalChat):
    engine = "transformers"

    def __init__(self, model: Path, adapter: Path | None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        family = _model_family(model)
        self.ministral_composite = family == "ministral3_composite"
        self.muse_glimmer = family == "muse_glimmer"
        model_class = AutoModelForCausalLM
        if self.ministral_composite or self.muse_glimmer:
            from transformers import AutoModelForImageTextToText

            model_class = AutoModelForImageTextToText

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, token=False)
        _ensure_chat_template(self.tokenizer, model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.pad_token_id is None:
            raise ValueError("tokenizer has neither a padding nor an EOS token")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        weights = model_class.from_pretrained(
            model, torch_dtype=dtype, local_files_only=True, token=False,
        )
        if adapter is not None:
            from peft import PeftModel

            weights = PeftModel.from_pretrained(weights, str(adapter), local_files_only=True, token=False)
        self.weights = weights.to(self.device).eval()

    def generate(self, prompts: list[str], *, temperature: float = 0, seed: int = 0) -> list[str]:
        batch = self.tokenizer.pad(
            [{"input_ids": self._encode(prompt)} for prompt in prompts],
            padding=True, return_attention_mask=True, return_tensors="pt",
        ).to(self.device)
        sampling = {"temperature": temperature, "top_k": 0, "top_p": 1.0} if temperature else {}
        if sampling:
            self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            generated = self.weights.generate(
                **batch, do_sample=bool(sampling), num_beams=1, max_new_tokens=LOCAL_MAX_NEW_TOKENS,
                pad_token_id=self.tokenizer.pad_token_id, **sampling,
            )
        new_tokens = generated[:, batch["input_ids"].shape[1]:]
        eos = self.weights.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
        self.replies_at_token_limit += sum(_hits_token_limit(tokens, eos_ids) for tokens in new_tokens.tolist())
        return self.tokenizer.batch_decode(
            new_tokens, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )


class VLLMBackend(_LocalChat):
    engine = "vllm"

    def __init__(self, model: Path, adapter: Path | None, *, enforce_eager: bool = True,
                 enable_prefix_caching: bool | None = None):
        family = _model_family(model)
        self.ministral_composite = family == "ministral3_composite"
        self.muse_glimmer = family == "muse_glimmer"
        if self.ministral_composite and adapter is not None:
            raise ValueError("Ministral composite LoRA adapters require --engine transformers")

        import vllm

        parameters = inspect.signature(vllm.LLM).parameters
        options = {"enforce_eager": enforce_eager}
        if enable_prefix_caching is not None:
            options["enable_prefix_caching"] = enable_prefix_caching
        if "generation_config" in parameters or (
                any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values())
                and hasattr(vllm, "EngineArgs")
                and "generation_config" in inspect.signature(vllm.EngineArgs).parameters):
            options["generation_config"] = "vllm"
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
        self.weights = vllm.LLM(model=str(model), tokenizer=str(model), trust_remote_code=False, **options)
        self.tokenizer = self.weights.get_tokenizer()
        if (self.ministral_composite or self.muse_glimmer) and (
            not hasattr(self.tokenizer, "apply_chat_template")
            or not getattr(self.tokenizer, "chat_template", None)
        ):
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, token=False)
        _ensure_chat_template(self.tokenizer, model)
        self.sampling_params = vllm.SamplingParams
        self.params = self.sampling_params(temperature=0, max_tokens=LOCAL_MAX_NEW_TOKENS)

    def generate(self, prompts: list[str], *, temperature: float = 0, seed: int = 0) -> list[str]:
        requests = [{"prompt_token_ids": self._encode(prompt)} for prompt in prompts]
        params = self.params if not temperature else self.sampling_params(
            temperature=temperature, seed=seed, max_tokens=LOCAL_MAX_NEW_TOKENS,
        )
        results = self.weights.generate(requests, params, lora_request=self.lora_request, use_tqdm=False)
        outputs = [result.outputs[0] for result in results]
        self.replies_at_token_limit += sum(len(result.token_ids) >= LOCAL_MAX_NEW_TOKENS for result in outputs)
        return [result.text for result in outputs]


def load_local_backend(model: str, adapter: Path | None, engine: str, *, expect_template_sha: str | None = None,
                       enforce_eager: bool = True, enable_prefix_caching: bool | None = None):
    """Use staged weights and optionally require the base's exact or rendered compatibility SHA."""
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
