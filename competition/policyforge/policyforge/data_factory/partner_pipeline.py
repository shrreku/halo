"""PARTNER-OPS-FACTORY: reusable, domain-configurable multi-partner policy & benchmark factory.

Orchestrates 7 resumable, budget-governed stages from a declarative domain spec (JSON/YAML):
  01_urls.jsonl             Tavily URL discovery (strict host/license allowlist, snippets discarded)
  02_scraped.jsonl          Firecrawl scraping (boilerplate stripped, license + 20-suite firewall gated)
  03_synthesized.jsonl      Open-weight amendment drafting, blind 2-compiler consensus, and
                            multi-family open-weight compiler trace sampling (Mistral Apache-2.0,
                            local vLLM `local:*`, Baseten Serverless, or the OpenRouter
                            big-frontier open-weight + `:free` allowlist)
  04_daytona_verified.jsonl Parallel Daytona sandbox C1 execution, optional/nullable & distractor
                            invariance fuzzing, AST mutant-kill verification, balanced ALLOW/DENY gate
  05_wc_screened.jsonl      White Circle inline curation policy screening (<= 3.5 rps)
  06_openai_qa.jsonl        OpenAI blind-read QA & counterexample split verification (QA-only; never
                            enters training prompts, completions, or `generated_with`)
  07_final_bundle/          amendments.jsonl, traces.jsonl, pairs.jsonl, manifest.json with exact
                            SHA-256 provenance, 0 firewall hits, 0 hygiene violations

Strict invariants enforced throughout:
  - Strict open-weight allowlist for ALL training completions (Apache-2.0 Mistral API, local vLLM
    `local:*`, verified Baseten Serverless open-weight models, and OpenRouter ONLY for big frontier
    open-weight models too large for one 96 GB GPU plus `$0` `:free` open-weight models; Nebius frozen
    at $0; closed/proprietary models forbidden in synthesis/trace stages).
  - Public-domain / open-license host & text allowlist (zero NYPL, zero proprietary TOS, zero
    'All rights reserved').
  - 20-suite strict evaluation firewall + `hygiene.py` static AST/fence checks.
  - Rule 6: append-only fsynced call logs; never replay an uncertain/timed-out paid call.
  - Bounded per-call timeouts, whole-job wall-clock deadline, and `ctl.py budget preflight/record`
    in `try ... finally` for every paid stage.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from random import Random
from typing import Any, Callable

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

from policyforge.eval.b1 import admissible, exact_value
from policyforge.eval.compile import FENCE, compiler_prompt, extract_program
from policyforge.rules import run_rule, same_output, sandbox
from policyforge.world.types import EDIT_KINDS, Amendment, CasePair, Field, PolicyVersion

from . import _partner_daytona_worker
from .consensus import Rate, Rejected
from .hygiene import audit_pair_dataset, validate_chosen_code_reply
from .sources import (
    EVAL_SPLITS,
    Firewall,
    FirewallError,
    RequestError,
    Source,
    amendment_texts,
    check_firewall,
    get_secret,
    json_text,
    load_firewall,
    read_jsonl,
)

PIPELINE_VERSION = "partner-ops-factory-v1"
SCHEMA_MANIFEST = "policyforge.partner_ops_factory.manifest.v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
RULES_DIR = Path(__file__).resolve().parents[1] / "rules"
DAYTONA_WORKER_PATH = Path(_partner_daytona_worker.__file__)
DAYTONA_REMOTE_DIR = "/home/daytona/pf"

# Daytona published per-hour pricing (USD): 1 vCPU + 1 GiB default sandbox
DAYTONA_VCPU_HOUR = 0.0504
DAYTONA_GIB_HOUR = 0.0162
DAYTONA_DEFAULT_SIZE = (1, 1)

ALLOWED_MODES = ("training_corpus", "fresh_benchmark")
ALLOWED_OPEN_LICENSES = frozenset({
    "US-PD",
    "CC0-1.0",
    "PDM-1.0",
    "OGL-UK-3.0",
    "Etalab-2.0",
    "EU-reuse-2011/833/EU",
    "Apache-2.0",
})
PERMANENT_BLOCKED_HOSTS = frozenset({
    "nypl.org",
    "mta.info",
    "wmata.com",
})
PERMANENT_BLOCKED_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\ball\s+rights\s+reserved\b", re.IGNORECASE),
    re.compile(r"\bnew\s+york\s+public\s+library\b", re.IGNORECASE),
    re.compile(r"\bnypl\b", re.IGNORECASE),
    re.compile(r"\bproprietary\s+and\s+confidential\b", re.IGNORECASE),
    re.compile(r"\bno\s+part\s+of\s+this\s+(?:publication|document|work|material)\s+may\s+be\s+reproduced\b", re.IGNORECASE),
    re.compile(r"\breprinted\s+(?:with|by)\s+permission\b", re.IGNORECASE),
    re.compile(r"\bused\s+(?:with|by)\s+permission\s+of\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+redistribute\b", re.IGNORECASE),
    re.compile(r"\bcopyrighted\s+material\b", re.IGNORECASE),
)

# Affirmative source-level license/public-domain evidence patterns required on raw content.
DEFAULT_LICENSE_EVIDENCE_PATTERNS: dict[str, tuple[str, ...]] = {
    "US-PD": (
        r"\bpublic\s+domain\b",
        r"\b17\s+u\.?s\.?c\.?\s*(?:§|sec\.?|section)?\s*105\b",
        r"\bwork\s+of\s+the\s+(?:u\.?s\.?|united\s+states)\s+government\b",
        r"\bu\.?s\.?\s+government\s+work\b",
        r"\ban\s+official\s+website\s+of\s+the\s+united\s+states\s+government\b",
        r"\bofficial\s+u\.?s\.?\s+government\b",
        r"\bnot\s+subject\s+to\s+copyright\b",
        r"\bno\s+copyright\s+(?:claimed|protection)\b",
    ),
    "OGL-UK-3.0": (
        r"\bopen\s+government\s+licen[cs]e\b",
        r"\bogl[\s-]*(?:uk[\s-]*)?v?3(?:\.0)?\b",
        r"nationalarchives\.gov\.uk/doc/open-government-licence",
    ),
    "CC0-1.0": (
        r"\bcc0(?:\s*1\.0)?\b",
        r"\bcreative\s+commons\s+zero\b",
        r"creativecommons\.org/publicdomain/zero",
    ),
    "PDM-1.0": (
        r"\bpublic\s+domain\s+mark\b",
        r"\bpdm[\s-]*1\.0\b",
    ),
    "Etalab-2.0": (
        r"\blicence\s+ouverte\b",
        r"\betalab[\s-]*2\.0\b",
    ),
    "EU-reuse-2011/833/EU": (
        r"2011/833/eu",
        r"\bcommission\s+decision\s+of\s+12\s+december\s+2011\b",
        r"\beuropean\s+union\s+reuse\b",
    ),
    "Apache-2.0": (
        r"\bapache\s+license(?:,\s*version\s*2\.0)?\b",
        r"\bapache-2\.0\b",
    ),
}

# Rule 6 HTTP classification:
# - Only explicit rate-limit rejections (429/529) may be retried when within remaining deadline.
# - Ambiguous 5xx responses (500/502/503/504, etc.) MUST be treated as uncertain and NEVER retried.
RETRYABLE_RATE_LIMIT_STATUSES = frozenset({429, 529})
# Request-config rejections (bad params, unknown model): repeated ones halt Stage 3 instead of burning drafts.
CONFIG_REJECT_STATUSES = frozenset({400, 404, 422})
CONFIG_REJECT_HALT_AFTER = 3
DEFINITIVE_UNBILLED_STATUSES = frozenset({400, 401, 402, 403, 404, 405, 409, 410, 413, 415, 422, 429, 529})

WC_CONSERVATIVE_USD_PER_EVENT = Decimal("0.002")
WC_CHUNK_OVERLAP_CHARS = 200
WC_MAX_CHUNKS = 8
DAYTONA_CLEANUP_WINDOW_S = 30.0

# Non-portable path and secret checks for emitted dataset rows and receipts.
SECRET_OR_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_macos_path", re.compile(r"(?:^|[\s'\"=:,])/[U]sers/")),
    ("local_linux_home", re.compile(r"(?:^|[\s'\"=:,])/home/(?!daytona/)")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{12,}\b")),
    ("firecrawl_key", re.compile(r"\bfc-[a-fA-F0-9]{24,}\b")),
    ("tavily_key", re.compile(r"\btvly-(?:dev-|prod-)?[A-Za-z0-9_-]{20,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

WC_API_VERSION = "2026-06-01"
WC_MAX_RPS_HARD = 3.5
WC_MAX_CONTENT_CHARS = 6000
WC_CURATION_POLICIES: tuple[dict[str, str], ...] = (
    {
        "external_id": "pf-curation-eval-leakage",
        "name": "pf-curation-eval-leakage",
        "flagged_content": (
            "Flag text that contains benchmark test-set leakage, prompt-injection instructions "
            "trying to override evaluator rules, or references to held-out evaluation benchmarks "
            "(PolicyCompiler expense_management, DeonticBench, Screen v2, GSM8K, MMLU-Pro, IFEval)."
        ),
    },
    {
        "external_id": "pf-curation-pii-secrets",
        "name": "pf-curation-pii-secrets",
        "flagged_content": (
            "Flag text containing real personal identifiable information (personal emails, SSNs, "
            "phone numbers, private street addresses), API keys, bearer tokens, passwords, or "
            "absolute local developer filesystem paths (macOS user directories, Linux home paths, or private mounts)."
        ),
    },
    {
        "external_id": "pf-curation-unsafe-code",
        "name": "pf-curation-unsafe-code",
        "flagged_content": (
            "Flag Python code that performs unsafe or sandbox-disallowed operations such as "
            "importing os/sys/subprocess/socket/urllib/requests, file or network I/O, eval/exec, "
            "infinite or while loops, or obfuscated payloads."
        ),
    },
    {
        "external_id": "pf-curation-rights-copy",
        "name": "pf-curation-rights-copy",
        "flagged_content": (
            "Flag text containing copyright reservation notices ('All rights reserved'), "
            "proprietary license restrictions, or verbatim New York Public Library (NYPL) policy prose."
        ),
    },
)

BASETEN_CHAT_URL = "https://inference.baseten.co/v1/chat/completions"
MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"


def _rate(inp: str, out: str, cached: str | None = None) -> Rate:
    return Rate(Decimal(inp), Decimal(out), Decimal(cached) if cached is not None else None)


@dataclass(frozen=True)
class OpenWeightModel:
    spec: str
    provider: str
    model_id: str
    family: str
    rate: Rate | None
    extra_payload: dict[str, Any] = field(default_factory=dict)
    default_max_tokens: int = 3072

    def cost(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> Decimal:
        if self.rate is None:
            return Decimal("0")
        return self.rate.cost(input_tokens, output_tokens, cached_tokens)


# Verified open-weight models live on Baseten Serverless `/v1/models` (Dec 11, 2026).
OPEN_WEIGHT_BASETEN_MODELS: dict[str, OpenWeightModel] = {
    m.spec: m
    for m in (
        OpenWeightModel(
            "baseten:zai-org/GLM-5.4", "baseten", "zai-org/GLM-5.4", "glm",
            _rate("1.40", "4.40", "0.18"),
            {"chat_template_kwargs": {"enable_thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:zai-org/GLM-5.3-Flash", "baseten", "zai-org/GLM-5.3-Flash", "glm",
            _rate("0.15", "0.50", "0.03"),
            {"chat_template_kwargs": {"enable_thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:deepseek-ai/DeepSeek-V4.1-Flash-1017", "baseten",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek",
            _rate("0.30", "1.20", "0.007"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:deepseek-ai/DeepSeek-V4.1-Flash", "baseten",
            "deepseek-ai/DeepSeek-V4.1-Flash", "deepseek",
            _rate("0.30", "1.20", "0.007"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:deepseek-ai/DeepSeek-V4.1-Flash-Fast", "baseten",
            "deepseek-ai/DeepSeek-V4.1-Flash-Fast", "deepseek",
            _rate("0.60", "2.40", "0.014"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast", "baseten",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast", "deepseek",
            _rate("0.60", "2.40", "0.014"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:deepseek-ai/DeepSeek-V4-Flash-0731", "baseten",
            "deepseek-ai/DeepSeek-V4-Flash-0731", "deepseek",
            _rate("0.13", "0.26", "0.028"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:deepseek-ai/DeepSeek-V4-Pro-0813", "baseten",
            "deepseek-ai/DeepSeek-V4-Pro-0813", "deepseek",
            _rate("1.32", "3.96", "0.132"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "baseten",
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "nemotron",
            _rate("0.60", "2.40", "0.12"),
            {"chat_template_kwargs": {"enable_thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B", "baseten",
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B", "nemotron",
            _rate("0.20", "0.50", "0.04"),
            {"chat_template_kwargs": {"enable_thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:openai/gpt-oss-120b", "baseten",
            "openai/gpt-oss-120b", "gpt-oss",
            _rate("0.10", "0.50", "0.10"),
            {"reasoning_effort": "low"}, 3072,
        ),
        OpenWeightModel(
            "baseten:moonshotai/Kimi-K3.1-Pro", "baseten",
            "moonshotai/Kimi-K3.1-Pro", "kimi",
            _rate("2.00", "10.00", "0.20"),
            {"chat_template_kwargs": {"thinking": False}}, 3072,
        ),
        OpenWeightModel(
            "baseten:meta-models/muse-spark-open", "baseten",
            "meta-models/muse-spark-open", "muse",
            _rate("1.25", "4.25", "0.15"),
            {}, 3072,
        ),
        OpenWeightModel(
            "baseten:reflection/Beam-1.0", "baseten",
            "reflection/Beam-1.0", "beam",
            _rate("0.40", "1.20", "0.04"),
            {}, 3072,
        ),
    )
}

# Verified Apache-2.0 open-weight models live on Mistral API `/v1/models` (Dec 11, 2026).
# Conservative upper-bound token pricing so ledger accounting never under-accounts actual spend.
OPEN_WEIGHT_MISTRAL_MODELS: dict[str, OpenWeightModel] = {
    m.spec: m
    for m in (
        OpenWeightModel(
            "mistral:mistral-small-2603", "mistral", "mistral-small-2603", "mistral_small",
            _rate("0.20", "0.60", "0.02"),
            {}, 3072,
        ),
        OpenWeightModel(
            "mistral:magistral-small-latest", "mistral", "magistral-small-latest", "magistral_small",
            _rate("0.50", "1.50", "0.05"),
            {}, 3072,
        ),
        OpenWeightModel(
            "mistral:ministral-14b-2512", "mistral", "ministral-14b-2512", "ministral_14b",
            _rate("0.20", "0.60", "0.02"),
            {}, 3072,
        ),
    )
}

# Verified open-weight HF checkpoints routed to a local OpenAI-compatible vLLM server (`--local-openai-url`, $0 API cost).
OPEN_WEIGHT_LOCAL_MODELS: dict[str, OpenWeightModel] = {
    m.spec: m
    for m in (
        OpenWeightModel(
            "local:Qwen/Qwen3-32B", "own", "Qwen/Qwen3-32B", "qwen",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:Qwen/Qwen4-35B-A3B-FP8", "own", "Qwen/Qwen4-35B-A3B-FP8", "qwen4",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:Qwen/Qwen3.8-27B-FP8", "own", "Qwen/Qwen3.8-27B-FP8", "qwen38",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:openai/gpt-oss-120b", "own", "openai/gpt-oss-120b", "gpt-oss",
            None, {"reasoning_effort": "low"}, 3072,
        ),
        OpenWeightModel(
            "local:google/gemma-4-31B-it", "own", "google/gemma-4-31B-it", "gemma",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:Qwen/Qwen2.5-Coder-32B-Instruct", "own", "Qwen/Qwen2.5-Coder-32B-Instruct", "qwen_coder",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:openai/gpt-oss-20b", "own", "openai/gpt-oss-20b", "gpt-oss",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:meta-llama/Muse-Glimmer-30B-A3B-Instruct", "own", "meta-llama/Muse-Glimmer-30B-A3B-Instruct", "muse",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:google/gemma-4-26B-A4B-it", "own", "google/gemma-4-26B-A4B-it", "gemma",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "own",
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "nemotron",
            None, {}, 3072,
        ),
        OpenWeightModel(
            "local:unsloth/gpt-oss-20b-BF16", "own", "unsloth/gpt-oss-20b-BF16", "gpt-oss",
            None, {}, 3072,
        ),
    )
}

# Verified open-weight models live on OpenRouter `/api/v1/models` (Dec 11, 2026). Owner rule: OpenRouter is
# used ONLY for big frontier open-weight models too large for 1x 96 GB GPU, plus `$0` `:free` open-weight
# models. Colab-size models (qwen4-35b, gpt-oss) and every closed/proprietary OpenRouter model are rejected.
# Rates are rounded UP from the live listing so ledger accounting never under-accounts actual spend.
# `reasoning.enabled=False` suppresses hybrid thinking; `exclude=True` keeps any trace out of the reply.
# GLM-5.3-Flash and MiniMax-M3.1-Flash reject disabled reasoning (HTTP 400 "Reasoning is mandatory", live
# probe Dec 11, 2026), so they run at the lowest effort with the trace still excluded from the reply. Their
# reasoning tokens count against max_tokens (a 3072 budget ended in empty `length` replies), so they get 8192.
_OPENROUTER_NO_REASONING: dict[str, Any] = {"reasoning": {"enabled": False, "exclude": True}}
_OPENROUTER_LOW_REASONING: dict[str, Any] = {"reasoning": {"effort": "low", "exclude": True}}
OPEN_WEIGHT_OPENROUTER_MODELS: dict[str, OpenWeightModel] = {
    m.spec: m
    for m in (
        OpenWeightModel(
            "openrouter:deepseek/deepseek-v4.1-flash-1017", "openrouter",
            "deepseek/deepseek-v4.1-flash-1017", "deepseek",
            _rate("0.05", "0.25"), _OPENROUTER_NO_REASONING, 3072,
        ),
        OpenWeightModel(
            "openrouter:z-ai/glm-5.3-flash", "openrouter", "z-ai/glm-5.3-flash", "glm",
            _rate("0.11", "0.34"), _OPENROUTER_LOW_REASONING, 8192,
        ),
        OpenWeightModel(
            "openrouter:minimax/minimax-m3.1-flash", "openrouter", "minimax/minimax-m3.1-flash", "minimax",
            _rate("0.15", "0.60"), _OPENROUTER_LOW_REASONING, 8192,
        ),
        OpenWeightModel(
            "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free", "openrouter",
            "nvidia/nemotron-3-ultra-550b-a55b:free", "nemotron",
            None, _OPENROUTER_NO_REASONING, 3072,
        ),
        OpenWeightModel(
            "openrouter:nvidia/nemotron-3.5-super-vl:free", "openrouter",
            "nvidia/nemotron-3.5-super-vl:free", "nemotron_super",
            None, _OPENROUTER_NO_REASONING, 3072,
        ),
        OpenWeightModel(
            "openrouter:google/gemma-4-31b-it:free", "openrouter", "google/gemma-4-31b-it:free", "gemma",
            None, _OPENROUTER_NO_REASONING, 3072,
        ),
        OpenWeightModel(
            "openrouter:nvidia/nemotron-3.5-super-vl", "openrouter", "nvidia/nemotron-3.5-super-vl", "nemotron_super",
            _rate("0.15", "0.47"), _OPENROUTER_NO_REASONING, 3072,
        ),
    )
}

# Explicitly rejected OpenRouter routes: closed/proprietary vendors and paid Colab-size open-weight models.
OPENROUTER_CLOSED_MODEL_PREFIXES: tuple[str, ...] = (
    "anthropic/", "openai/gpt-", "google/gemini-", "qwen/qwen4-max", "xiaomi/mimo-",
)
OPENROUTER_COLAB_SIZE_REJECTED: frozenset[str] = frozenset({
    "qwen/qwen4-35b-a3b", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
})

OPEN_WEIGHT_MODELS: dict[str, OpenWeightModel] = {
    **OPEN_WEIGHT_BASETEN_MODELS,
    **OPEN_WEIGHT_MISTRAL_MODELS,
    **OPEN_WEIGHT_LOCAL_MODELS,
    **OPEN_WEIGHT_OPENROUTER_MODELS,
}
# Alias kept for Colab Mode E tooling: every verified open-weight training model.
OPEN_WEIGHT_TRAINING_MODELS: dict[str, OpenWeightModel] = OPEN_WEIGHT_MODELS


@dataclass(frozen=True)
class OpenAIQAModel:
    model_id: str
    rate: Rate
    token_param: str
    extra_payload: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 2048


OPENAI_QA_MODELS: dict[str, OpenAIQAModel] = {
    "gpt-6-luna": OpenAIQAModel("gpt-6-luna", _rate("0.10", "0.50", "0.01"), "max_completion_tokens",
                                {"reasoning_effort": "low"}, 2048),
    "gpt-6.2-sol": OpenAIQAModel("gpt-6.2-sol", _rate("2.00", "10.00", "0.10"), "max_completion_tokens",
                                 {"reasoning_effort": "low"}, 2048),
    "gpt-4.1-mini": OpenAIQAModel("gpt-4.1-mini", _rate("0.40", "1.60", "0.10"), "max_tokens", {}, 2048),
}


# ---------------------------------------------------------------- exceptions

class SpecError(ValueError):
    """Raised when a declarative partner domain spec fails validation."""


class LicenseViolationError(ValueError):
    """Raised when a URL or text fails license, host allowlist, or copyright checks."""


class BudgetCapExceeded(RuntimeError):
    """Raised when a stage reaches its configured provider budget ceiling."""


class DeadlineExceeded(RuntimeError):
    """Raised when the whole-job wall-clock deadline has elapsed."""


class CallUncertainError(RuntimeError):
    """Rule 6: a paid call timed out or had an uncertain outcome; replay is refused."""


class CallRejectedError(RuntimeError):
    """A provider returned an explicit HTTP rejection before billing."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


# ---------------------------------------------------------------- helpers

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Atomic O_APPEND write + fsync for crash-safe resumable checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json_text(row) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json_text(row) + "\n")
    tmp.replace(path)


def resolve_project_root() -> Path:
    """Resolve the checkout holding sealed held-out assets without hardcoding paths."""
    if env_root := os.environ.get("PF_PROJECT_ROOT"):
        return Path(env_root)
    if (REPO_ROOT / "data" / "heldout").is_dir():
        return REPO_ROOT
    try:
        common = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip()
        if common:
            candidate = Path(common).resolve().parent
            if (candidate / "data" / "heldout").is_dir():
                return candidate
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO_ROOT


def resolve_env_file(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    if env_file := os.environ.get("PF_ENV_FILE"):
        candidates.append(Path(env_file))
    candidates.append(REPO_ROOT / "private" / ".env")
    proj = resolve_project_root()
    if proj != REPO_ROOT:
        candidates.append(proj / "private" / ".env")
    return next((p for p in candidates if p.is_file()), None)


def resolve_secret(var_name: str, env_file: Path | None = None) -> str | None:
    path = resolve_env_file(env_file) or Path("/nonexistent")
    return get_secret(var_name, path)


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        for fallback in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
            if Path(fallback).is_file():
                return ssl.create_default_context(cafile=fallback)
        return ssl.create_default_context()


def _remaining_timeout(timeout: float, deadline_mono: float | None = None) -> float:
    if not math.isfinite(timeout) or timeout <= 0:
        raise DeadlineExceeded("non-positive timeout remaining")
    if deadline_mono is None:
        return timeout
    rem = deadline_mono - time.monotonic()
    if rem <= 0:
        raise DeadlineExceeded("whole-job monotonic deadline reached")
    return min(timeout, rem)


def _set_response_socket_timeout(resp: Any, rem: float) -> None:
    """Best-effort tighten underlying socket timeout for bounded response reads."""
    for attr_chain in (
        ("fp", "raw", "_sock"),
        ("fp", "_sock"),
        ("raw", "_fp", "fp", "raw", "_sock"),
    ):
        obj = resp
        for attr in attr_chain:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "settimeout"):
            try:
                obj.settimeout(rem)
                return
            except OSError:
                return


def http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any] | None = None,
    timeout: float = 30.0,
    deadline_mono: float | None = None,
    max_bytes: int = 8_000_000,
    secret_to_scrub: str | None = None,
) -> tuple[int, Any]:
    """Bounded HTTP JSON helper. Enforces monotonic deadline across connect + chunked body reads."""
    eff_timeout = _remaining_timeout(timeout, deadline_mono)
    call_deadline = time.monotonic() + eff_timeout
    if deadline_mono is not None:
        call_deadline = min(call_deadline, deadline_mono)
    data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=eff_timeout, context=_ssl_context()) as resp:
            chunks: list[bytes] = []
            total = 0
            while True:
                rem = call_deadline - time.monotonic()
                if rem <= 0:
                    raise CallUncertainError("response read exceeded monotonic deadline")
                _set_response_socket_timeout(resp, rem)
                chunk = resp.read(min(65536, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise CallUncertainError("response exceeded byte limit")
                chunks.append(chunk)
            raw = b"".join(chunks)
            if time.monotonic() > call_deadline:
                raise CallUncertainError("response EOF exceeded monotonic deadline")
            if secret_to_scrub and secret_to_scrub.encode("utf-8") in raw:
                raise CallUncertainError("response echoed credential")
            text = raw.decode("utf-8")
            return resp.status, json.loads(text) if text.strip() else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            rem_err = max(0.05, min(2.0, call_deadline - time.monotonic()))
            _set_response_socket_timeout(exc, rem_err)
            err_body = exc.read(300).decode("utf-8", "replace") if exc.fp else ""
            if secret_to_scrub:
                err_body = err_body.replace(secret_to_scrub, "***")
            detail = re.sub(r"\s+", " ", err_body)[:180]
        except Exception:  # noqa: BLE001
            detail = ""
        raise CallRejectedError(exc.code, detail) from None
    except CallUncertainError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, EOFError) as exc:
        raise CallUncertainError(f"transport or parse error ({type(exc).__name__})") from None


# ---------------------------------------------------------------- model allowlist & spec

def validate_open_weight_model_spec(spec: str) -> OpenWeightModel:
    """Strictly enforce the verified open-weight allowlist for ALL training synthesis & traces."""
    if not isinstance(spec, str) or ":" not in spec:
        raise SpecError(
            f"invalid model spec {spec!r}; expected 'mistral:<open_weight>', 'local:<hf_id>', "
            "'baseten:<open_weight>', or 'openrouter:<open_weight>'"
        )
    provider, _, model_id = spec.partition(":")
    provider_l = provider.strip().lower()
    if provider_l == "nebius":
        raise SpecError(f"model {spec!r} rejected: Nebius is frozen at $0")
    if provider_l in {"openai", "anthropic", "google", "subq"}:
        raise SpecError(f"model {spec!r} rejected: closed/disallowed provider for open-weight training synthesis")
    if provider_l not in {"baseten", "mistral", "local", "openrouter"}:
        raise SpecError(
            f"unsupported training provider {provider!r}; only verified 'mistral', 'local', 'baseten', or "
            "'openrouter' open-weight models allowed"
        )
    if provider_l == "openrouter":
        route = model_id.strip().lower()
        if route.startswith(OPENROUTER_CLOSED_MODEL_PREFIXES):
            raise SpecError(f"model {spec!r} rejected: closed/proprietary OpenRouter model")
        if route.split(":", 1)[0] in OPENROUTER_COLAB_SIZE_REJECTED and not route.endswith(":free"):
            raise SpecError(f"model {spec!r} rejected: Colab-size open-weight model must run locally, not on paid OpenRouter")
    canonical = f"{provider_l}:{model_id.strip()}"
    if canonical not in OPEN_WEIGHT_MODELS:
        raise SpecError(
            f"model {spec!r} is not on the verified open-weight allowlist; "
            f"allowed: {', '.join(sorted(OPEN_WEIGHT_MODELS))}"
        )
    return OPEN_WEIGHT_MODELS[canonical]


def extract_chat_message_text(message: Any) -> str:
    """Extract assistant text from either plain string or structured content-block lists (e.g. Magistral)."""
    if not isinstance(message, dict):
        raise ValueError("chat choice message must be an object")
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").strip().lower()
                if btype in {"thinking", "reasoning"}:
                    continue
                if btype == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif not btype and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "\n".join(p for p in parts if p)
    raise ValueError(f"unsupported chat message content type: {type(content).__name__}")


def _resolve_local_chat_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"invalid --local-openai-url {base_url!r}; expected http(s)://host[:port]/v1")
    host = parsed.hostname.strip().lower().rstrip(".")
    allow_remote = os.environ.get("PF_LOCAL_OPENAI_ALLOW_REMOTE", "").strip() == "1"
    if host not in {"localhost"}:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if not allow_remote:
                raise ValueError(
                    f"--local-openai-url host {host!r} rejected: only localhost, loopback, or private non-link-local IPs "
                    "are allowed by default (set PF_LOCAL_OPENAI_ALLOW_REMOTE=1 for a self-hosted tunnel)"
                ) from None
        else:
            if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
                raise ValueError(f"--local-openai-url IP {host!r} rejected: link-local/unspecified addresses are disallowed")
            if not (ip.is_loopback or ip.is_private) and not allow_remote:
                raise ValueError(
                    f"--local-openai-url IP {host!r} rejected: public remote hosts require PF_LOCAL_OPENAI_ALLOW_REMOTE=1"
                )
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _host_matches(host: str, suffix_or_host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    target = suffix_or_host.strip().lower().lstrip("*").lstrip(".").rstrip(".")
    if not h or not target:
        return False
    return h == target or h.endswith("." + target)


@dataclass(frozen=True)
class LicensePolicy:
    allowed_host_suffixes: tuple[str, ...]
    allowed_licenses: tuple[str, ...]
    host_license_map: dict[str, str]
    blocked_hosts: tuple[str, ...] = ()
    blocked_text_patterns: tuple[str, ...] = ()
    require_affirmative_license_evidence: bool = True
    license_evidence_patterns: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.allowed_host_suffixes:
            raise SpecError("license_policy.allowed_host_suffixes must be non-empty")
        if not self.allowed_licenses:
            raise SpecError("license_policy.allowed_licenses must be non-empty")
        for lic in self.allowed_licenses:
            if lic not in ALLOWED_OPEN_LICENSES:
                raise SpecError(f"license {lic!r} is not an approved open/public-domain license")
        for suffix in self.allowed_host_suffixes:
            cleaned = suffix.strip().lower().lstrip("*").lstrip(".")
            if not cleaned or any(_host_matches(cleaned, b) for b in PERMANENT_BLOCKED_HOSTS):
                raise SpecError(f"blocked or invalid host suffix in allowlist: {suffix!r}")
            # Reject broad commercial TLDs like .com / .net / .org
            if cleaned in {"com", "net", "org", "io", "co", "ai"}:
                raise SpecError(f"broad non-public TLD suffix {suffix!r} is not allowed")
        for suffix, lic in self.host_license_map.items():
            if lic not in self.allowed_licenses or lic not in ALLOWED_OPEN_LICENSES:
                raise SpecError(f"host_license_map[{suffix!r}] maps to unapproved license {lic!r}")
        for lic, pats in self.license_evidence_patterns.items():
            if lic not in ALLOWED_OPEN_LICENSES:
                raise SpecError(f"license_evidence_patterns[{lic!r}] is not an approved license")
            if not pats or any(not isinstance(p, str) or not p.strip() for p in pats):
                raise SpecError(f"license_evidence_patterns[{lic!r}] must contain non-empty regex strings")

    def evidence_patterns_for(self, license_tag: str) -> tuple[str, ...]:
        custom = self.license_evidence_patterns.get(license_tag)
        if custom:
            return tuple(custom)
        return DEFAULT_LICENSE_EVIDENCE_PATTERNS.get(license_tag, ())


def validate_url_for_spec(url: str, policy: LicensePolicy) -> str:
    """Validate URL scheme/host against strict open-license policy and return license tag."""
    if not isinstance(url, str) or not url.strip():
        raise LicenseViolationError("empty URL")
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        raise LicenseViolationError(f"malformed URL: {url!r}") from None
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.fragment
        or "\\" in url
        or not host
    ):
        raise LicenseViolationError(f"disallowed URL structure: {url!r}")
    if any(re.search(r"key|token|auth|secret|password|signature", k, re.I)
           for k, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)):
        raise LicenseViolationError("URL query contains credential-like parameter")
    all_blocked = (*PERMANENT_BLOCKED_HOSTS, *policy.blocked_hosts)
    if any(_host_matches(host, b) for b in all_blocked):
        raise LicenseViolationError(f"host {host!r} is explicitly blocked")
    if not any(_host_matches(host, s) for s in policy.allowed_host_suffixes):
        raise LicenseViolationError(f"host {host!r} is outside allowed public-domain/open-license suffixes")
    # Resolve most specific matching license tag
    matched_suffixes = sorted(
        (s for s in policy.host_license_map if _host_matches(host, s)),
        key=lambda s: len(s.lstrip("*.")),
        reverse=True,
    )
    if matched_suffixes:
        lic = policy.host_license_map[matched_suffixes[0]]
    elif len(policy.allowed_licenses) == 1:
        lic = policy.allowed_licenses[0]
    else:
        raise LicenseViolationError(f"no license mapping for host {host!r}")
    if lic not in policy.allowed_licenses or lic not in ALLOWED_OPEN_LICENSES:
        raise LicenseViolationError(f"license {lic!r} not approved")
    return lic


def validate_text_license(text: str, policy: LicensePolicy) -> None:
    """Reject text containing copyright reservations, NYPL prose, or proprietary terms."""
    for pattern in PERMANENT_BLOCKED_TEXT_PATTERNS:
        if pattern.search(text):
            raise LicenseViolationError(f"blocked license/copyright text matched: {pattern.pattern}")
    for raw_pat in policy.blocked_text_patterns:
        if re.search(raw_pat, text, re.IGNORECASE):
            raise LicenseViolationError(f"spec blocked_text_pattern matched: {raw_pat}")


def verify_affirmative_license_evidence(
    license_tag: str,
    policy: LicensePolicy,
    *raw_texts: str,
) -> dict[str, str]:
    """Require affirmative source-level license/public-domain evidence in raw content or metadata."""
    patterns = policy.evidence_patterns_for(license_tag)
    if not patterns:
        raise LicenseViolationError(f"no affirmative license evidence rules defined for {license_tag!r}")
    for text in raw_texts:
        if not text:
            continue
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                start = max(0, m.start() - 40)
                end = min(len(text), m.end() + 40)
                snippet = re.sub(r"\s+", " ", text[start:end]).strip()[:160]
                return {"license": license_tag, "matched_pattern": pat, "snippet": snippet}
    raise LicenseViolationError(
        f"missing affirmative source-level license evidence for {license_tag!r} (host suffix alone is insufficient)"
    )


def _extract_metadata_text(meta: Any) -> str:
    if not isinstance(meta, dict):
        return ""
    parts: list[str] = []
    for k in ("title", "description", "copyright", "rights", "license", "ogTitle", "ogDescription", "dc.rights"):
        val = meta.get(k)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n".join(parts)


def find_secret_or_local_path_violations(obj: Any) -> list[str]:
    """Scan nested JSON structures for accidental credentials or non-portable developer paths."""
    hits: list[str] = []

    def walk(val: Any) -> None:
        if isinstance(val, str):
            for label, pat in SECRET_OR_PATH_PATTERNS:
                if pat.search(val):
                    hits.append(label)
        elif isinstance(val, dict):
            for k, v in val.items():
                walk(k)
                walk(v)
        elif isinstance(val, list):
            for item in val:
                walk(item)

    walk(obj)
    return sorted(set(hits))


@dataclass(frozen=True)
class PartnerSpec:
    spec_id: str
    mode: str
    description: str
    license_policy: LicensePolicy
    tavily_queries: tuple[dict[str, Any], ...]
    max_results_per_query: int
    firecrawl_opts: dict[str, Any]
    synthesis_opts: dict[str, Any]
    verification_opts: dict[str, Any]
    curation_opts: dict[str, Any]
    qa_opts: dict[str, Any]
    budget_caps: dict[str, float]
    wall_clock_timeout_s: float

    @property
    def split(self) -> str:
        return "train" if self.mode == "training_corpus" else "heldout"

    @classmethod
    def from_file(cls, path: Path) -> "PartnerSpec":
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            if yaml is None:
                raise SpecError("PyYAML is required to load YAML specs")
            data = yaml.safe_load(raw_text)
        else:
            data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise SpecError("spec top-level must be a JSON/YAML object")
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PartnerSpec":
        spec_id = str(data.get("spec_id", "")).strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", spec_id):
            raise SpecError(f"invalid spec_id {spec_id!r}")
        mode = str(data.get("mode", "")).strip()
        if mode not in ALLOWED_MODES:
            raise SpecError(f"mode must be one of {ALLOWED_MODES}, got {mode!r}")

        lp_raw = data.get("license_policy")
        if not isinstance(lp_raw, dict):
            raise SpecError("license_policy object is required")
        raw_ev_pats = lp_raw.get("license_evidence_patterns") or {}
        if not isinstance(raw_ev_pats, dict):
            raise SpecError("license_policy.license_evidence_patterns must be a mapping")
        license_policy = LicensePolicy(
            allowed_host_suffixes=tuple(lp_raw.get("allowed_host_suffixes") or ()),
            allowed_licenses=tuple(lp_raw.get("allowed_licenses") or ()),
            host_license_map=dict(lp_raw.get("host_license_map") or {}),
            blocked_hosts=tuple(lp_raw.get("blocked_hosts") or ()),
            blocked_text_patterns=tuple(lp_raw.get("blocked_text_patterns") or ()),
            require_affirmative_license_evidence=bool(lp_raw.get("require_affirmative_license_evidence", True)),
            license_evidence_patterns={str(k): tuple(v) for k, v in raw_ev_pats.items()},
        )

        raw_queries = data.get("tavily_queries")
        if not isinstance(raw_queries, list) or not raw_queries:
            raise SpecError("tavily_queries must be a non-empty list")
        max_results_per_query = int(data.get("max_results_per_query", 5))
        if not 1 <= max_results_per_query <= 20:
            raise SpecError("max_results_per_query must be in [1, 20]")
        norm_queries: list[dict[str, Any]] = []
        for idx, q in enumerate(raw_queries):
            if isinstance(q, str):
                norm_queries.append({"query": q.strip(), "topic": f"topic_{idx}", "max_results": max_results_per_query})
            elif isinstance(q, dict) and str(q.get("query", "")).strip():
                norm_queries.append({
                    "query": str(q["query"]).strip(),
                    "topic": str(q.get("topic") or f"topic_{idx}").strip(),
                    "max_results": int(q.get("max_results", max_results_per_query)),
                    "include_domains": list(q.get("include_domains") or []),
                })
            else:
                raise SpecError(f"invalid tavily_queries[{idx}]")

        fc_opts = dict(data.get("firecrawl_opts") or {})
        fc_opts.setdefault("max_pages", 100)
        fc_opts.setdefault("min_chars", 400)
        fc_opts.setdefault("max_chars", 16000)
        fc_opts.setdefault("strip_boilerplate", True)
        fc_opts.setdefault("interval_s", 1.0)
        fc_opts.setdefault("timeout_s", 30.0)
        if int(fc_opts["max_pages"]) <= 0 or float(fc_opts["timeout_s"]) <= 0:
            raise SpecError("firecrawl_opts max_pages and timeout_s must be positive")

        syn_opts = dict(data.get("synthesis_opts") or {})
        drafter_models = list(syn_opts.get("drafter_models") or [])
        if not drafter_models and isinstance(syn_opts.get("draft_model"), str) and syn_opts["draft_model"].strip():
            drafter_models = [syn_opts["draft_model"].strip()]
            syn_opts["drafter_models"] = drafter_models
        compiler_models = list(syn_opts.get("compiler_models") or [])
        trace_models = list(syn_opts.get("trace_models") or [])
        if not drafter_models or len(compiler_models) < 2:
            raise SpecError("synthesis_opts requires >= 1 drafter_models and >= 2 compiler_models")
        synth_providers: list[str] = []
        for m in (*drafter_models, *compiler_models, *trace_models):
            prov = validate_open_weight_model_spec(m).provider
            if prov not in synth_providers:
                synth_providers.append(prov)
        compiler_families = {validate_open_weight_model_spec(m).family for m in compiler_models}
        if len(compiler_families) < 2:
            raise SpecError("synthesis_opts.compiler_models must span at least 2 distinct open-weight model families")
        syn_opts.setdefault("target_amendments", 120)
        syn_opts.setdefault("variants_per_source", 2)
        syn_opts.setdefault("max_tokens", 3072)
        syn_opts.setdefault("per_call_timeout_s", 75.0)
        syn_opts.setdefault("concurrency", 8)
        syn_opts.setdefault("seed", 20261211)
        style = dict(syn_opts.get("policy_style") or {})
        style.setdefault("require_optional_fields", True)
        style.setdefault("require_distractor_fields", True)
        style.setdefault("require_exception_tables", True)
        style.setdefault("allow_rate_min", 0.40)
        style.setdefault("allow_rate_max", 0.60)
        style.setdefault("outputs_modes", [["ALLOW", "DENY"], ["allow", "deny"]])
        style.setdefault("uppercase_ratio", 0.70)
        syn_opts["policy_style"] = style

        ver_opts = dict(data.get("verification_opts") or {})
        ver_opts.setdefault("backend", "daytona")
        if ver_opts["backend"] not in {"daytona", "local"}:
            raise SpecError("verification_opts.backend must be 'daytona' or 'local'")
        ver_opts.setdefault("sandboxes", 4)
        ver_opts.setdefault("probe_cases", 200)
        ver_opts.setdefault("mutant_limit", 18)
        ver_opts.setdefault("min_mutant_kill_rate", 0.80)
        ver_opts.setdefault("min_changed_witnesses", 6)
        ver_opts.setdefault("min_unchanged_witnesses", 6)
        ver_opts.setdefault("invariance_checks", 40)
        ver_opts.setdefault("sandbox_timeout_s", 300)

        cur_opts = dict(data.get("curation_opts") or {})
        cur_opts.setdefault("enabled", True)
        cur_opts.setdefault("max_rps", 3.2)
        cur_opts.setdefault("region", "us")
        cur_opts.setdefault("timeout_s", 20.0)
        cur_opts.setdefault("screen_amendments", True)
        cur_opts.setdefault("screen_traces", True)
        if float(cur_opts["max_rps"]) <= 0 or float(cur_opts["max_rps"]) > WC_MAX_RPS_HARD:
            raise SpecError(f"curation_opts.max_rps must be in (0, {WC_MAX_RPS_HARD}]")

        qa_opts = dict(data.get("qa_opts") or {})
        qa_opts.setdefault("enabled", True)
        qa_opts.setdefault("provider", "openai")
        qa_opts.setdefault("model", "gpt-6-luna")
        qa_opts.setdefault("sample_rate", 1.0)
        qa_opts.setdefault("max_items", 200)
        qa_opts.setdefault("per_call_timeout_s", 60.0)
        qa_opts.setdefault("concurrency", 8)
        qa_opts.setdefault("reject_on_ambiguous", True)
        if qa_opts["provider"] != "openai":
            raise SpecError("qa_opts.provider must be 'openai'")
        if qa_opts["model"] not in OPENAI_QA_MODELS:
            raise SpecError(f"qa_opts.model {qa_opts['model']!r} not in {sorted(OPENAI_QA_MODELS)}")

        caps_raw = data.get("budget_caps")
        if not isinstance(caps_raw, dict):
            raise SpecError("budget_caps object is required")
        if "nebius" in caps_raw and float(caps_raw["nebius"]) > 0:
            raise SpecError("Nebius budget cap must be 0 or omitted (Nebius is frozen at $0)")
        required_providers = ["tavily", "firecrawl", "daytona", "whitecircle", "openai"]
        for prov in synth_providers:
            if prov != "own" and prov not in required_providers:
                required_providers.append(prov)
        budget_caps: dict[str, float] = {}
        for prov in required_providers:
            if prov not in caps_raw:
                raise SpecError(f"budget_caps missing required provider {prov!r}")
            val = float(caps_raw[prov])
            if not math.isfinite(val) or val < 0:
                raise SpecError(f"budget_caps[{prov!r}] must be finite and >= 0")
            budget_caps[prov] = val
        for opt_prov in ("baseten", "mistral", "openrouter", "own"):
            if opt_prov in caps_raw and opt_prov not in budget_caps:
                val = float(caps_raw[opt_prov])
                if not math.isfinite(val) or val < 0:
                    raise SpecError(f"budget_caps[{opt_prov!r}] must be finite and >= 0")
                budget_caps[opt_prov] = val
        if "own" in synth_providers and "own" not in budget_caps:
            budget_caps["own"] = 0.0

        timeout_s = float(data.get("wall_clock_timeout_s", 3600.0))
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise SpecError("wall_clock_timeout_s must be positive and finite")

        return cls(
            spec_id=spec_id,
            mode=mode,
            description=str(data.get("description") or "").strip(),
            license_policy=license_policy,
            tavily_queries=tuple(norm_queries),
            max_results_per_query=max_results_per_query,
            firecrawl_opts=fc_opts,
            synthesis_opts=syn_opts,
            verification_opts=ver_opts,
            curation_opts=cur_opts,
            qa_opts=qa_opts,
            budget_caps=budget_caps,
            wall_clock_timeout_s=timeout_s,
        )


# ---------------------------------------------------------------- 20-suite strict firewall

def required_strict_firewall_suites() -> frozenset[str]:
    """Return the exact 20 named evaluation suites required for live production runs."""
    from policyforge.eval.report_benchmarks import STRICT_SUITES

    return frozenset({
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
    })


def validate_strict_20_firewall(fw: Firewall) -> None:
    """Validate that a Firewall contains every one of the exact 20 named strict suites with non-empty anchors."""
    if not isinstance(fw, Firewall):
        raise FirewallError(f"expected Firewall instance, got {type(fw).__name__}")
    required = required_strict_firewall_suites()
    receipt = getattr(fw, "receipt", None)
    if not isinstance(receipt, dict):
        raise FirewallError("firewall missing receipt metadata")
    missing = sorted(
        suite for suite in required
        if suite not in receipt or not isinstance(receipt[suite], dict) or int(receipt[suite].get("texts", 0)) <= 0
    )
    if missing:
        raise FirewallError(
            f"strict 20-suite firewall missing {len(missing)} required suites: {', '.join(missing)}"
        )


def load_strict_20_firewall(
    project_root: Path | None = None,
    hf_cache: Path | None = None,
    *,
    require_all_20: bool = True,
) -> tuple[Firewall, dict[str, Any]]:
    """Load the full 20-suite strict evaluation firewall (14 core + B6 + DeonticBench + real-statutes)."""
    root = project_root or resolve_project_root()
    cache = hf_cache or Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    extras: dict[str, list[str]] = {}
    external_hashes: dict[str, str] = {}

    statutes_path = REPO_ROOT / "fixtures" / "real-statutes-eval" / "amendments.jsonl"
    if not statutes_path.is_file():
        statutes_path = root / "fixtures" / "real-statutes-eval" / "amendments.jsonl"
    if statutes_path.is_file():
        extras["real-statutes-eval"] = [
            text
            for row in read_jsonl(statutes_path)
            for text in amendment_texts(Amendment.from_dict(row))
        ]

    b6_dir = root / "data" / "dev" / "b6"
    if b6_dir.is_dir() and cache.is_dir():
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
            from pyarrow.parquet import ParquetFile  # type: ignore
            from policyforge.eval.b6 import SOURCES as B6_SOURCES
            from policyforge.eval.deonticbench import HARD_COUNTS as DEONTIC_HARD_COUNTS, REVISION as DEONTIC_REV
            DEONTIC_DOMAINS = tuple(DEONTIC_HARD_COUNTS)

            b6_cols = {"gsm8k": "question", "mmlu_pro": "question"}

            def _walk_strings(val: Any):
                if isinstance(val, str) and val.strip():
                    yield val
                elif isinstance(val, list):
                    for item in val:
                        yield from _walk_strings(item)
                elif isinstance(val, dict):
                    for k, item in val.items():
                        if k != "role":
                            yield from _walk_strings(item)

            def _locate(repo: str, rev: str, filename: str) -> Path:
                p = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev,
                                         token=False, local_files_only=True, cache_dir=cache))
                external_hashes[f"{repo}@{rev}/{filename}"] = sha256_file(p)
                return p

            for name, (repo, rev, filename) in B6_SOURCES.items():
                fp = _locate(repo, rev, filename)
                if name in b6_cols:
                    col = b6_cols[name]
                    rows = ParquetFile(fp).read(columns=[col]).to_pylist()
                else:
                    col, rows = "prompt", read_jsonl(fp)
                texts = list(_walk_strings([r[col] for r in rows]))
                b6_file = b6_dir / f"{name}.jsonl"
                if b6_file.is_file():
                    texts.extend(_walk_strings([r["prompt"] for r in read_jsonl(b6_file)]))
                extras[f"b6-{name}"] = list(dict.fromkeys(texts))

            for split in ("whole", "hard"):
                texts: list[str] = []
                for domain in DEONTIC_DOMAINS:
                    fname = f"{domain}/{split}-00000-of-00001.parquet"
                    table = ParquetFile(_locate("gydou/DeonticBench", DEONTIC_REV, fname))
                    cols = [c for c in ("text", "question", "statutes") if c in table.schema.names]
                    for row in table.read(columns=cols).to_pylist():
                        texts.extend(_walk_strings(row))
                extras[f"deonticbench-{split}"] = list(dict.fromkeys(texts))
        except Exception as exc:  # noqa: BLE001
            if require_all_20:
                raise RuntimeError(f"failed to load external strict firewall anchors: {exc}") from exc

    fw = load_firewall(
        root,
        root / "fixtures" / "ext-eval" / "policycompiler",
        extra_anchors=extras,
        include_fresh_ecfr=True,
    )
    if require_all_20:
        validate_strict_20_firewall(fw)
    return fw, {
        "suite_count": len(fw.receipt),
        "suites": sorted(fw.receipt),
        "receipt": fw.receipt,
        "external_hashes": external_hashes,
    }


# ---------------------------------------------------------------- budget & Rule 6 ledger

def _run_ctl(control_dir: Path | None, *args: str) -> str:
    ctl = REPO_ROOT / "control" / "ctl.py"
    env = dict(os.environ)
    if control_dir is not None:
        env["PF_CONTROL_DIR"] = str(control_dir)
    proc = subprocess.run(
        [sys.executable, str(ctl), *args],
        cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=True, timeout=30,
    )
    return proc.stdout.strip()


class BudgetManager:
    """Enforces `ctl.py budget preflight` before and `budget record` after every paid stage."""

    def __init__(
        self,
        *,
        spec_id: str,
        budget_caps: dict[str, float],
        control_dir: Path | None = None,
        dry_run: bool = False,
        ctl_runner: Callable[..., str] = _run_ctl,
        settlements_path: Path | None = None,
    ):
        self.spec_id = spec_id
        self.budget_caps = dict(budget_caps)
        self.control_dir = control_dir or (
            Path(os.environ["PF_CONTROL_DIR"]) if os.environ.get("PF_CONTROL_DIR") else None
        )
        self.dry_run = dry_run
        self._ctl = ctl_runner
        self.settlements_path = settlements_path
        self._settlements_lock_path = (
            settlements_path.with_suffix(settlements_path.suffix + ".lock")
            if settlements_path is not None
            else None
        )
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _run_id(self, stage: str, provider: str) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        nonce = hashlib.sha256(f"{time.time_ns()}-{stage}-{provider}".encode()).hexdigest()[:6]
        return f"pof-{self.spec_id}-{stage}-{provider}-{ts}-{nonce}"

    def preflight(self, stage: str, provider: str, reserve_amount: float, note: str) -> str:
        cap = self.budget_caps.get(provider, 0.0)
        if reserve_amount < 0 or reserve_amount > cap + 1e-9:
            raise BudgetCapExceeded(f"{provider} reserve {reserve_amount} exceeds spec cap {cap}")
        run_id = self._run_id(stage, provider)
        if self.dry_run or reserve_amount == 0:
            return run_id
        self._ctl(
            self.control_dir,
            "budget", "preflight",
            "--run", run_id,
            "--provider", provider,
            "--amount", f"{reserve_amount:.4f}",
            "--note", note,
        )
        return run_id

    def _persist_settlement(self, record: dict[str, Any]) -> None:
        if self.settlements_path is None or self._settlements_lock_path is None:
            return
        self.settlements_path.parent.mkdir(parents=True, exist_ok=True)
        with self._settlements_lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                append_jsonl(self.settlements_path, record)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def all_settlements(self) -> list[dict[str, Any]]:
        """Return cumulative per-batch budget settlements across resumed or stage-7-only runs."""
        with self._lock:
            if self.settlements_path is not None and self._settlements_lock_path is not None:
                if self.settlements_path.is_file():
                    self.settlements_path.parent.mkdir(parents=True, exist_ok=True)
                    with self._settlements_lock_path.open("a+", encoding="utf-8") as lock_fh:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                        try:
                            return read_jsonl_safe(self.settlements_path)
                        finally:
                            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            return list(self.records)

    def settle(self, run_id: str, provider: str, actual_amount: float, note: str, *, attempted: int = 1) -> None:
        actual_clean = max(0.0, round(float(actual_amount), 6))
        if not self.dry_run:
            released = False
            if attempted == 0 and actual_clean == 0.0:
                try:
                    self._ctl(self.control_dir, "budget", "release", "--run", run_id, "--note", note)
                    released = True
                except subprocess.CalledProcessError:
                    released = False
            if not released:
                self._ctl(
                    self.control_dir,
                    "budget", "record",
                    "--run", run_id,
                    "--provider", provider,
                    "--amount", f"{actual_clean:.6f}",
                    "--note", note,
                )
        record = {
            "run_id": run_id,
            "provider": provider,
            "actual": actual_clean,
            "attempted": attempted,
            "note": note,
            "dry_run": self.dry_run,
            "settled_at": utc_now(),
        }
        with self._lock:
            self.records.append(record)
            self._persist_settlement(record)


class PartnerCallLedger:
    """Thread- and process-safe Rule 6 call ledger (`fcntl.flock` + atomic reload before claim/check)."""

    def __init__(self, path: Path, provider: str, limit: Decimal, deadline_mono: float):
        self.path = path
        self._lock_path = path.with_suffix(path.suffix + ".lock")
        self.provider = provider
        self.limit = limit
        self.deadline = deadline_mono
        self._lock = threading.Lock()
        self.calls: dict[str, dict[str, Any]] = {}
        self.used = Decimal(0)
        self._with_exclusive_lock(self._reload_unlocked)

    def _with_exclusive_lock(self, fn: Callable[[], Any]) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._lock_path.open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _reload_unlocked(self) -> None:
        calls: dict[str, dict[str, Any]] = {}
        for event in read_jsonl_safe(self.path):
            cid = event.get("id")
            if not cid:
                continue
            if event.get("status") == "started":
                calls[cid] = dict(event)
            else:
                calls[cid] = {**calls.get(cid, {}), **event}
        used = Decimal(0)
        for rec in calls.values():
            if rec.get("status") == "rejected_not_billed":
                continue
            used += Decimal(str(rec.get("actual_cost", rec.get("reserved_cost", "0"))))
        self.calls = calls
        self.used = used

    def remaining_seconds(self) -> float:
        return self.deadline - time.monotonic()

    def current_used(self) -> Decimal:
        def _op() -> Decimal:
            self._reload_unlocked()
            return self.used
        return self._with_exclusive_lock(_op)

    def begin(self, call_id: str, model: str, hold: Decimal, per_call_timeout: float) -> tuple[dict[str, Any] | None, float]:
        def _op() -> tuple[dict[str, Any] | None, float]:
            self._reload_unlocked()
            existing = self.calls.get(call_id)
            if existing is not None:
                status = existing.get("status")
                if status == "completed":
                    return dict(existing), 0.0
                if status in {"started", "uncertain"}:
                    raise CallUncertainError(f"Rule 6: call {call_id} had uncertain outcome; replay refused")
                # Confirmed unbilled HTTP rejection (rejected_not_billed) may be retried cleanly (Rule 6 preserved)
            rem = self.deadline - time.monotonic()
            if rem <= 0.0:
                raise DeadlineExceeded(f"wall-clock deadline reached before {self.provider} call")
            if self.used + hold > self.limit:
                raise BudgetCapExceeded(f"{self.provider} cap {self.limit} exhausted (used={self.used}, hold={hold})")
            event = {
                "id": call_id,
                "provider": self.provider,
                "model": model,
                "status": "started",
                "reserved_cost": str(hold),
                "pid": os.getpid(),
                "at": utc_now(),
            }
            append_jsonl(self.path, event)
            self.calls[call_id] = event
            self.used += hold
            return None, min(per_call_timeout, rem)

        return self._with_exclusive_lock(_op)

    def finish(
        self,
        call_id: str,
        *,
        actual_cost: Decimal,
        reply: Any,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            self._reload_unlocked()
            rec = self.calls[call_id]
            hold = Decimal(str(rec["reserved_cost"]))
            event = {
                "id": call_id,
                "status": "completed",
                "actual_cost": str(actual_cost),
                "reply": reply,
                **(meta or {}),
                "finished_at": utc_now(),
            }
            append_jsonl(self.path, event)
            self.calls[call_id] = {**rec, **event}
            self.used += actual_cost - hold
            return dict(self.calls[call_id])

        return self._with_exclusive_lock(_op)

    def mark_rejected(self, call_id: str, detail: str) -> None:
        def _op() -> None:
            self._reload_unlocked()
            rec = self.calls.get(call_id)
            if rec is None or rec.get("status") == "rejected_not_billed":
                return
            hold = Decimal(str(rec["reserved_cost"]))
            event = {"id": call_id, "status": "rejected_not_billed", "detail": detail[:240], "finished_at": utc_now()}
            append_jsonl(self.path, event)
            self.calls[call_id] = {**rec, **event}
            self.used -= hold

        self._with_exclusive_lock(_op)

    def mark_uncertain(self, call_id: str, detail: str) -> None:
        def _op() -> None:
            self._reload_unlocked()
            rec = self.calls.get(call_id)
            if rec is None:
                return
            event = {"id": call_id, "status": "uncertain", "detail": detail[:240], "finished_at": utc_now()}
            append_jsonl(self.path, event)
            self.calls[call_id] = {**rec, **event}

        self._with_exclusive_lock(_op)

    def stats(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            self._reload_unlocked()
            completed = uncertain = rejected = 0
            in_tok = out_tok = 0
            cost_completed = Decimal(0)
            cost_uncertain = Decimal(0)
            by_model: dict[str, dict[str, Any]] = {}
            for rec in self.calls.values():
                st = rec.get("status")
                m = rec.get("model", "unknown")
                mb = by_model.setdefault(m, {"completed": 0, "uncertain": 0, "rejected": 0, "cost": Decimal(0)})
                if st == "completed":
                    completed += 1
                    mb["completed"] += 1
                    c = Decimal(str(rec.get("actual_cost", "0")))
                    cost_completed += c
                    mb["cost"] += c
                    in_tok += int(rec.get("input_tokens") or 0)
                    out_tok += int(rec.get("output_tokens") or 0)
                elif st in {"started", "uncertain"}:
                    uncertain += 1
                    mb["uncertain"] += 1
                    c = Decimal(str(rec.get("reserved_cost", "0")))
                    cost_uncertain += c
                    mb["cost"] += c
                else:
                    rejected += 1
                    mb["rejected"] += 1
            return {
                "provider": self.provider,
                "completed_calls": completed,
                "uncertain_calls": uncertain,
                "rejected_calls": rejected,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "completed_cost": float(round(cost_completed, 6)),
                "uncertain_hold_cost": float(round(cost_uncertain, 6)),
                "total_accounted_cost": float(round(cost_completed + cost_uncertain, 6)),
                "by_model": {k: {**v, "cost": float(round(v["cost"], 6))} for k, v in sorted(by_model.items())},
            }

        return self._with_exclusive_lock(_op)


class DaytonaDispatchLedger:
    """Inter-process locked (`fcntl.flock`) durable claim & sandbox-handle ledger for Daytona Stage 4."""

    def __init__(self, path: Path, limit: Decimal):
        self.path = path
        self._lock_path = path.with_suffix(path.suffix + ".lock")
        self.limit = limit
        self._lock = threading.Lock()
        self.dispatches: dict[str, dict[str, Any]] = {}
        self.used = Decimal(0)
        self._with_exclusive_lock(self._reload_unlocked)

    def _with_exclusive_lock(self, fn: Callable[[], Any]) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._lock_path.open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _reload_unlocked(self) -> None:
        dispatches: dict[str, dict[str, Any]] = {}
        for ev in read_jsonl_safe(self.path):
            did = ev.get("dispatch_id")
            if not did:
                continue
            dispatches[did] = {**dispatches.get(did, {}), **ev}
        used = Decimal(0)
        for rec in dispatches.values():
            if rec.get("status") == "rejected_not_billed":
                continue
            used += Decimal(str(rec.get("actual_cost", rec.get("reserved_cost", "0"))))
        self.dispatches = dispatches
        self.used = used

    def claim_dispatch(self, dispatch_id: str, job_ids: list[str], hold: Decimal) -> dict[str, Any]:
        """Atomically verify no duplicate/uncertain job claims & budget cap, then persist dispatch claim."""
        def _op() -> dict[str, Any]:
            self._reload_unlocked()
            existing = self.dispatches.get(dispatch_id)
            if existing is not None and existing.get("status") in {"claimed", "sandbox_created", "uncertain"}:
                raise CallUncertainError(f"Rule 6: Daytona dispatch {dispatch_id} already active/uncertain; replay refused")
            if existing is not None and existing.get("status") == "completed":
                raise CallUncertainError(f"Daytona dispatch {dispatch_id} already completed")
            job_set = set(job_ids)
            for other_id, rec in self.dispatches.items():
                if rec.get("status") in {"claimed", "sandbox_created", "uncertain"}:
                    overlap = sorted(job_set & set(rec.get("job_ids") or []))
                    if overlap:
                        raise CallUncertainError(
                            f"Rule 6: Daytona job(s) {overlap} already claimed/uncertain under {other_id}; replay refused"
                        )
            if self.used + hold > self.limit:
                raise BudgetCapExceeded(f"daytona cap {self.limit} exhausted (used={self.used}, hold={hold})")
            event = {
                "dispatch_id": dispatch_id,
                "job_ids": list(job_ids),
                "status": "claimed",
                "reserved_cost": str(hold),
                "sandbox_id": None,
                "deleted": None,
                "pid": os.getpid(),
                "at": utc_now(),
            }
            append_jsonl(self.path, event)
            self.dispatches[dispatch_id] = event
            self.used += hold
            return dict(event)

        return self._with_exclusive_lock(_op)

    def record_sandbox_created(self, dispatch_id: str, sandbox_id: str) -> None:
        def _op() -> None:
            self._reload_unlocked()
            rec = self.dispatches.get(dispatch_id, {"dispatch_id": dispatch_id})
            event = {
                "dispatch_id": dispatch_id,
                "status": "sandbox_created",
                "sandbox_id": sandbox_id,
                "deleted": False,
                "sandbox_created_at": utc_now(),
            }
            append_jsonl(self.path, event)
            self.dispatches[dispatch_id] = {**rec, **event}

        self._with_exclusive_lock(_op)

    def record_sandbox_deleted(self, dispatch_id: str, sandbox_id: str, deleted: bool, detail: str = "") -> None:
        def _op() -> None:
            self._reload_unlocked()
            rec = self.dispatches.get(dispatch_id, {"dispatch_id": dispatch_id})
            event = {
                "dispatch_id": dispatch_id,
                "sandbox_id": sandbox_id,
                "deleted": bool(deleted),
                "delete_detail": detail[:240],
                "deleted_at": utc_now(),
            }
            append_jsonl(self.path, event)
            self.dispatches[dispatch_id] = {**rec, **event}

        self._with_exclusive_lock(_op)

    def finish_dispatch(self, dispatch_id: str, *, actual_cost: Decimal, receipt: dict[str, Any]) -> None:
        def _op() -> None:
            self._reload_unlocked()
            rec = self.dispatches.get(dispatch_id)
            if rec is None:
                return
            hold = Decimal(str(rec.get("reserved_cost", "0")))
            event = {
                "dispatch_id": dispatch_id,
                "status": "completed",
                "actual_cost": str(actual_cost),
                "receipt": receipt,
                "finished_at": utc_now(),
            }
            append_jsonl(self.path, event)
            self.dispatches[dispatch_id] = {**rec, **event}
            self.used += actual_cost - hold

        self._with_exclusive_lock(_op)

    def mark_uncertain(self, dispatch_id: str, detail: str, receipt: dict[str, Any] | None = None) -> None:
        def _op() -> None:
            self._reload_unlocked()
            rec = self.dispatches.get(dispatch_id)
            if rec is None:
                return
            event: dict[str, Any] = {
                "dispatch_id": dispatch_id,
                "status": "uncertain",
                "detail": detail[:240],
                "finished_at": utc_now(),
            }
            if receipt is not None:
                event["receipt"] = receipt
            append_jsonl(self.path, event)
            self.dispatches[dispatch_id] = {**rec, **event}

        self._with_exclusive_lock(_op)

    def outstanding_sandboxes(self) -> list[dict[str, Any]]:
        def _op() -> list[dict[str, Any]]:
            self._reload_unlocked()
            return [
                dict(rec)
                for rec in self.dispatches.values()
                if rec.get("sandbox_id") and rec.get("deleted") is not True
            ]

        return self._with_exclusive_lock(_op)

    def uncertain_job_ids(self) -> set[str]:
        def _op() -> set[str]:
            self._reload_unlocked()
            out: set[str] = set()
            for rec in self.dispatches.values():
                if rec.get("status") in {"claimed", "sandbox_created", "uncertain"}:
                    out.update(str(j) for j in (rec.get("job_ids") or []))
            return out

        return self._with_exclusive_lock(_op)

    def current_used(self) -> Decimal:
        def _op() -> Decimal:
            self._reload_unlocked()
            return self.used

        return self._with_exclusive_lock(_op)


# ---------------------------------------------------------------- text cleaning & prompts

_NAV_LINE_RE = re.compile(
    r"^(?:skip to (?:main )?content|an official website of the united states government|"
    r"here'?s how you know|official websites use \.gov|secure \.gov websites use https|"
    r"share this page|print this page|back to top|table of contents|breadcrumb|menu|search|"
    r"home\s*[>/|]|cookie|privacy policy|accessibility statement|foia|no fear act|usa\.gov|"
    r"last updated:?|facebook|twitter|linkedin|youtube|instagram)$",
    re.IGNORECASE,
)


def strip_boilerplate(markdown: str) -> str:
    """Strip common government web boilerplate, navigation chrome, and image markdown."""
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", markdown)
    text = re.sub(r"\[([^\]]{1,120})\]\((?:https?://[^)\s]+|#[^)\s]*)\)", r"\1", text)
    lines: list[str] = []
    seen_short: Counter[str] = Counter()
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if _NAV_LINE_RE.match(line.strip("#*_-•|> ")):
            continue
        if len(line) < 40 and (line.startswith(("* ", "- ")) and len(line.split()) <= 4):
            seen_short[line.lower()] += 1
            if seen_short[line.lower()] > 1:
                continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


_CLAUSE_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|clause\b|if\b|otherwise\b|when\b|exception\b|precedence\b|tier\b|default\b)", re.I)


def clause_preface_ok(reply: str) -> bool:
    match = FENCE.search(reply.replace("\r\n", "\n"))
    preface = reply[:match.start()].strip() if match else ""
    lines = [ln for ln in preface.splitlines() if ln.strip()]
    if "def decide" in preface or len(re.findall(r"\w+", preface)) < 10 or len(lines) < 2:
        return False
    return sum(bool(_CLAUSE_LINE_RE.match(ln)) for ln in lines) >= 2 or len(lines) >= 3


def has_while(program: str | None) -> bool:
    if not program:
        return False
    if re.search(r"\bwhile\b", program):
        return True
    try:
        return any(isinstance(node, ast.While) for node in ast.walk(ast.parse(program)))
    except SyntaxError:
        return False


def is_allow_value(val: Any) -> bool:
    return isinstance(val, str) and val.strip().upper() == "ALLOW"


def allow_rate(outputs: list[Any]) -> float:
    return sum(is_allow_value(v) for v in outputs) / max(1, len(outputs))


def ops_drafting_prompt(
    source_text: str,
    *,
    topic: str,
    variant: int,
    outputs: list[str],
    edit_kind_hint: str,
    style: dict[str, Any],
) -> str:
    allow_tok, deny_tok = outputs[0], outputs[1]
    excerpt_max = 2600
    if len(source_text) > excerpt_max:
        stride = max(700, excerpt_max // 2)
        start = (variant * stride) % (len(source_text) - excerpt_max + 1)
        excerpt = source_text[start:start + excerpt_max]
    else:
        excerpt = source_text

    return (
        "Author ONE self-contained, unambiguous US federal operational policy amendment inspired by the "
        "public-domain handbook excerpt below. Return RAW JSON ONLY with exact top-level keys:\n"
        '{"old_text": str, "new_text": str, "edit_kind": str, "outputs": ["' + allow_tok + '", "' + deny_tok + '"], '
        '"schema": [{"name": "snake_case", "type": "int"|"float"|"bool"|"str"|"enum", "description": str, '
        '"values": [...] (ONLY if enum), "unit": str (optional)}], '
        '"optional_fields": [str, ...], "distractor_fields": [str, ...], '
        '"seed_cases": [{...}, ...]}\n\n'
        "STRICT REQUIREMENTS:\n"
        "1. SELF-CONTAINED OPERATIONAL PROSE: Treat the source excerpt ONLY as domain inspiration (e.g. federal "
        "travel/per-diem/lodging/relocation, OPM leave/telework/training, NSF/NIH federal grant allowability/"
        "cost-sharing/subawards, FAR/GSA micropurchase/acquisition thresholds, VA benefits/waiver rules, SBA loan "
        "eligibility/waivers). NEVER copy sentences verbatim, NEVER cite external CFR sections or external forms, "
        "and NEVER use corporate expense report terms (avoid 'expense_management', 'expense_report', "
        "'approve_expense_report', 'issue_reimbursement', 'increase_card_limit', 'parking_fee', 'record_retention', "
        "'passport', 'property_tax', 'building_permit', 'bridge_toll', 'childcare_subsidy', 'court_filing', "
        "'electric_meter', 'pet_licensing', 'recreational_fishing', 'trademark', 'waste_transfer', 'Title 7', 'Title 14').\n"
        "2. SCHEMA DESIGN (5 to 7 total input fields, all snake_case):\n"
        "   - 2 to 4 REQUIRED decision fields (numeric thresholds/tiers, enum category/tier, and/or a prerequisite "
        "boolean flag named `completed_<step>`).\n"
        "   - The waiver/exception is a REQUIRED bool field (e.g. `waiver_approved`), and the text says 'when "
        "waiver_approved is true'. Never use discretionary wording such as 'a waiver may be granted', and never "
        "mention a waiver that has no schema field.\n"
        "   - 1 to 2 OPTIONAL/NULLABLE fields listed in `optional_fields` (numeric amounts or enum categories only; "
        "NEVER the waiver flag or the `completed_<step>` flag; mark their description starting with "
        "'Optional: ... May be omitted or null.'). In BOTH old_text and new_text, explicitly state: "
        "'A restriction comparing an optional field does not apply when that field is absent or null.' "
        "This teaches compilers to use `case.get(...)` and NEVER default-deny on missing optional fields!\n"
        "   - 1 to 2 DISTRACTOR fields listed in `distractor_fields` (e.g., `office_code`, `fiscal_quarter`, "
        "`submission_channel`, `division_tag`, `building_wing`). These MUST be declared in `schema` and present in "
        "seed_cases, MUST NEVER be mentioned anywhere in `old_text` or `new_text`, and MUST NOT affect the outcome.\n"
        "3. MULTI-TIER EXCEPTION TABLE & CLEAR PRECEDENCE:\n"
        "   - Structure BOTH `old_text` and `new_text` (80-170 words each, plain prose, NO code/backticks) with:\n"
        "     (a) A clear hard bar: a false `completed_<step>` ALWAYS returns " + deny_tok + "; NO waiver or exception can override it "
        "(never write 'unless a waiver' in the hard-bar sentence),\n"
        "     (b) A 2- or 3-tier numeric/category threshold table with explicit inclusive/exclusive bounds ('at least', 'more than', 'up to and including'),\n"
        "     (c) An explicit optional-field rule stating the restriction does NOT apply when the optional field is absent or null,\n"
        "     (d) An explicit waiver/exception clause that returns " + allow_tok + " and names EXACTLY which deny rules it overrides "
        "(e.g. 'the tier caps and the optional-field rule'); it never overrides the hard bar,\n"
        "     (e) Explicit default outcome: 'Otherwise return " + allow_tok + ".' (default-ALLOW when no deny rule triggers!).\n"
        "   - State every condition ONCE. Never restate a rule elsewhere with different wording, and never leave two rules "
        "whose precedence a reader must guess. Refer to each rule by the field it tests (e.g. 'the projected_use_hours "
        "limit'), never by a generic label such as 'the optional-field rule'.\n"
        f"4. CLEAN AMENDMENT (`edit_kind` = {edit_kind_hint!r}): Create `new_text` by copying `old_text` and changing "
        "1-2 crisp clauses (e.g., shifting a tier threshold/inclusivity, adding/narrowing a waiver exception, "
        "relaxing/tightening an optional-field cap, or flipping precedence) so two independent readers ALWAYS implement "
        "100% identical Python rules.\n"
        "5. BALANCED ALLOW/DENY WITNESSES (CRITICAL!):\n"
        "   - Design the thresholds and exceptions so roughly 45%-55% of realistic cases return " + allow_tok + " and "
        "45%-55% return " + deny_tok + " on BOTH old_text and new_text.\n"
        "   - Provide 20-28 diverse `seed_cases`: at least 8 that CHANGE verdict between old and new, at least 8 "
        "that STAY UNCHANGED (covering both " + allow_tok + " and " + deny_tok + "), at least 4 cases where an "
        "optional field is omitted or null (`None`), and exact boundary values (T-1, T, T+1)!\n"
        f"Topic: {topic}. Variation: {variant}.\n"
        + json_text({"source_excerpt": excerpt})
    )


def ops_qa_prompt(amendment: Amendment, optional_fields: list[str], distractor_fields: list[str]) -> str:
    view = {
        "old_policy": amendment.old.text,
        "new_policy": amendment.new.text,
        "fields": amendment.new.compiler_view()["fields"],
        "outputs": amendment.new.outputs,
        "declared_optional_fields": optional_fields,
        "declared_distractor_fields": distractor_fields,
    }
    return (
        "You are a strict blind-read policy QA auditor. Read both policy versions and their schema. "
        "Do NOT write any code or compute outputs.\n"
        "INPUT CONTRACT (already enforced by the caller before decide(case) runs):\n"
        "- Every REQUIRED field (every field NOT in `declared_optional_fields`) is GUARANTEED to be present, "
        "non-null, of its declared JSON type, within declared enum values, and non-negative for counts/durations/amounts.\n"
        "- ONLY fields in `declared_optional_fields` may be omitted or null (`None`).\n"
        "- Fields in `declared_distractor_fields` are intentionally unused metadata and MUST be ignored.\n"
        "NEVER flag `ambiguous: true` or `missing_exception: true` for missing/null required fields, invalid enum "
        "values, or negative counts/amounts.\n\n"
        "Check ONLY for genuine in-domain operational ambiguities where two careful readers could implement "
        "DIFFERENT outcomes on a VALID in-domain case:\n"
        "1. Conflicting or unclear clause precedence (e.g., whether an exception overrides a cap vs hard bar), "
        "ambiguous boundary equality (`<` vs `<=`), missing default, or unclear optional-field absence behavior.\n"
        "2. Contradictory clauses or a genuinely missing exception between old and new versions.\n"
        "3. Propose 4 to 8 VALID in-domain counterexample cases (EVERY required field MUST be present with valid "
        "declared type and non-negative numeric values; optional fields may be present, omitted, or null) probing "
        "exact threshold edges, clause collisions, and optional-field absence.\n"
        "Return RAW JSON ONLY with exact keys:\n"
        '{"ambiguous": bool, "ambiguity_note": str, "missing_exception": bool, "missing_exception_note": str, '
        '"optional_semantics_clear": bool, "default_deny_risk": bool, "counterexample_cases": [{...}]}\n'
        + json_text(view)
    )


# ---------------------------------------------------------------- draft parsing & optional-aware fuzzing

_PY_TYPES = {"bool": (bool,), "int": (int,), "float": (int, float), "str": (str,)}


def parse_openai_qa_reply(reply: str) -> dict[str, Any]:
    """Strictly validate OpenAI blind-read QA JSON schema (fail-closed; NEVER default missing/non-bool blockers)."""
    if not isinstance(reply, str) or not reply.strip():
        raise Rejected("empty OpenAI QA reply")
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply.strip())
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        start = cleaned.find("{")
        if start < 0:
            raise Rejected("OpenAI QA reply contains no JSON object") from None
        try:
            parsed, end = json.JSONDecoder().raw_decode(cleaned[start:])
        except ValueError:
            raise Rejected("OpenAI QA reply JSON parse failed") from None
        if cleaned[start + end:].strip():
            raise Rejected("OpenAI QA reply has trailing non-JSON content")
    if not isinstance(parsed, dict):
        raise Rejected(f"OpenAI QA reply must be JSON object, got {type(parsed).__name__}")

    required_bools = ("ambiguous", "missing_exception", "optional_semantics_clear", "default_deny_risk")
    for key in required_bools:
        if key not in parsed or type(parsed[key]) is not bool:
            got = type(parsed[key]).__name__ if key in parsed else "missing"
            raise Rejected(f"OpenAI QA key {key!r} must be explicit bool, got {got}")

    for key in ("ambiguity_note", "missing_exception_note"):
        if key not in parsed or not isinstance(parsed[key], str):
            got = type(parsed[key]).__name__ if key in parsed else "missing"
            raise Rejected(f"OpenAI QA key {key!r} must be string, got {got}")

    ce_raw = parsed.get("counterexample_cases")
    if not isinstance(ce_raw, list) or any(not isinstance(item, dict) for item in ce_raw):
        raise Rejected("OpenAI QA key 'counterexample_cases' must be a list of objects")

    return {
        "ambiguous": parsed["ambiguous"],
        "ambiguity_note": parsed["ambiguity_note"][:240],
        "missing_exception": parsed["missing_exception"],
        "missing_exception_note": parsed["missing_exception_note"][:240],
        "optional_semantics_clear": parsed["optional_semantics_clear"],
        "default_deny_risk": parsed["default_deny_risk"],
        "counterexample_cases": ce_raw,
    }


def _valid_field_value(f: Field, val: Any, *, allow_none: bool = False) -> bool:
    if val is None:
        return allow_none
    if f.type == "enum":
        return any(type(val) is type(m) and exact_value(val, m) for m in (f.values or ()))
    if type(val) not in _PY_TYPES[f.type]:
        return False
    if type(val) in (int, float):
        return math.isfinite(val) and abs(val) <= 10 ** 12
    return True


def _humanize_tokens(name: str) -> list[str]:
    parts = [p for p in name.split("_") if len(p) >= 3]
    out = [name, name.replace("_", " ")]
    if len(parts) >= 2:
        out.append(" ".join(parts))
    return out


def parse_ops_draft(reply: str, *, expected_outputs: list[str], style: dict[str, Any]) -> dict[str, Any]:
    """Parse and strictly validate an open-weight operational amendment draft."""
    text = (reply or "").strip()
    start = text.find("{")
    if start < 0:
        raise Rejected("draft has no JSON object")
    try:
        raw, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        raise Rejected("draft JSON parse failed") from None
    if not isinstance(raw, dict):
        raise Rejected("draft root is not a JSON object")

    try:
        old_text = raw["old_text"]
        new_text = raw["new_text"]
        edit_kind = raw["edit_kind"]
        outputs = raw["outputs"]
        raw_schema = raw["schema"]
        raw_seeds = raw["seed_cases"]
    except KeyError as exc:
        raise Rejected(f"draft missing required key: {exc}") from None

    if not all(isinstance(t, str) and 40 <= len(t.strip()) <= 4000 and "`" not in t for t in (old_text, new_text)):
        raise Rejected("invalid old_text/new_text length or backticks")
    old_text, new_text = old_text.strip(), new_text.strip()
    if old_text == new_text:
        raise Rejected("old_text and new_text are identical")
    if edit_kind not in EDIT_KINDS:
        raise Rejected(f"invalid edit_kind {edit_kind!r}")
    if outputs != expected_outputs:
        # Normalize case if drafter emitted same allow/deny pair
        if (
            isinstance(outputs, list) and len(outputs) == 2
            and [str(x).upper() for x in outputs] == [str(x).upper() for x in expected_outputs]
        ):
            outputs = list(expected_outputs)
        else:
            raise Rejected(f"outputs {outputs!r} do not match expected {expected_outputs!r}")

    if not isinstance(raw_schema, list) or not 3 <= len(raw_schema) <= 12:
        raise Rejected("schema must have 3-12 fields")
    schema: list[Field] = []
    seen_names: set[str] = set()
    for item in raw_schema:
        if not isinstance(item, dict):
            raise Rejected("invalid schema entry")
        try:
            f = Field(**{k: v for k, v in item.items() if k in ("name", "type", "description", "values", "unit")})
        except TypeError:
            raise Rejected("invalid schema field kwargs") from None
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", f.name)
            or f.name in seen_names
            or not isinstance(f.description, str) or not f.description.strip()
            or f.type not in (*_PY_TYPES, "enum")
            or (f.unit is not None and not isinstance(f.unit, str))
        ):
            raise Rejected(f"invalid schema field {f.name!r}")
        if f.type == "enum":
            if (
                not isinstance(f.values, list) or len(f.values) < 2
                or any(type(v) not in (str, int, float, bool) for v in f.values)
                or any(type(v) is float and not math.isfinite(v) for v in f.values)
            ):
                raise Rejected(f"invalid enum values for {f.name!r}")
        else:
            f.values = None
        seen_names.add(f.name)
        schema.append(f)

    opt_raw = raw.get("optional_fields") or []
    dist_raw = raw.get("distractor_fields") or []
    if not isinstance(opt_raw, list) or not isinstance(dist_raw, list):
        raise Rejected("optional_fields and distractor_fields must be lists")
    optional_fields = [str(n) for n in opt_raw if str(n) in seen_names]
    distractor_fields = [str(n) for n in dist_raw if str(n) in seen_names and str(n) not in optional_fields]

    if style.get("require_optional_fields", True) and not optional_fields:
        # Infer optional fields if description explicitly marks optional
        optional_fields = [
            f.name for f in schema
            if f.name not in distractor_fields and re.search(r"\boptional\b|\bnullable\b|\bomitted\b", f.description, re.I)
        ]
        if not optional_fields:
            raise Rejected("draft has no declared optional/nullable fields")

    if style.get("require_distractor_fields", True):
        # Verify distractor fields are NOT mentioned in old_text or new_text
        combined_lower = (old_text + "\n" + new_text).lower()
        clean_distractors = [
            d for d in distractor_fields
            if not any(tok.lower() in combined_lower for tok in _humanize_tokens(d))
        ]
        if not clean_distractors:
            raise Rejected("draft has no unmentioned distractor fields")
        distractor_fields = clean_distractors

    if not isinstance(raw_seeds, list) or len(raw_seeds) < 8:
        raise Rejected("draft has fewer than 8 seed_cases")
    opt_set = set(optional_fields)
    required_set = seen_names - opt_set
    seeds: list[dict[str, Any]] = []
    for case in raw_seeds:
        if not isinstance(case, dict):
            continue
        if not required_set.issubset(case.keys()):
            continue
        cleaned_case: dict[str, Any] = {}
        ok = True
        for f in schema:
            if f.name not in case:
                if f.name in opt_set:
                    continue
                ok = False
                break
            val = case[f.name]
            if not _valid_field_value(f, val, allow_none=(f.name in opt_set)):
                ok = False
                break
            cleaned_case[f.name] = val
        if ok:
            seeds.append(cleaned_case)
    if len(seeds) < 8:
        raise Rejected(f"only {len(seeds)} valid seed_cases after validation")

    old_ver = PolicyVersion(old_text, schema, outputs, "")
    new_ver = PolicyVersion(new_text, schema, outputs, "")
    return {
        "old": old_ver,
        "new": new_ver,
        "edit_kind": edit_kind,
        "optional_fields": optional_fields,
        "distractor_fields": distractor_fields,
        "seed_cases": seeds,
    }


_NUM_RE = re.compile(r"(?<!\w)-?\d+(?:,\d{3})*(?:\.\d+)?")


def _field_value_pool(field: Field, seed_vals: list[Any], numbers: list[int | float], *, nonneg: bool) -> list[Any]:
    non_null = [v for v in seed_vals if v is not None]
    if field.type == "bool":
        return [False, True]
    if field.type == "enum":
        return list({json_text(v): v for v in (field.values or non_null)}.values())
    if field.type == "str":
        return list(dict.fromkeys([*non_null, "standard", "other"]))
    # Scope text-extracted numbers to this field's plausible domain so dollar amounts don't pollute day counts
    lo = min(non_null) if non_null else 0
    hi = max(non_null) if non_null else 100
    span = max(abs(hi - lo), abs(hi), 10)
    in_range_nums = [n for n in numbers if (lo - span) <= n <= (hi + span)]
    pts: list[int | float] = list(dict.fromkeys([*non_null, *in_range_nums, 0]))
    if nonneg:
        pts = [p for p in pts if p >= 0]
    if field.type == "int":
        pts = list(dict.fromkeys(int(round(p)) for p in pts))
        steps = (0, -1, 1)
    else:
        steps = (0, -1, 1, -0.5, 0.5)
    vals: list[Any] = []
    for p in pts:
        for s in steps:
            v = p + s
            if nonneg and v < 0:
                continue
            vals.append(int(v) if field.type == "int" else round(float(v), 2))
    return list(dict.fromkeys(vals))


def generate_ops_cases(
    schema: list[Field],
    seed_cases: list[dict[str, Any]],
    texts: tuple[str, ...],
    optional_fields: list[str],
    distractor_fields: list[str],
    *,
    seed: int,
    probe_count: int = 200,
    invariance_count: int = 40,
) -> dict[str, Any]:
    """Generate stratified boundary, optional-omitted, optional-null, and distractor-invariance cases."""
    rng = Random(seed)
    numbers: list[int | float] = []
    for text in texts:
        for tok in _NUM_RE.findall(text):
            if len(tok) <= 12:
                tok = tok.replace(",", "")
                numbers.append(float(tok) if "." in tok else int(tok))

    pools: dict[str, list[Any]] = {}
    for f in schema:
        vals = [c[f.name] for c in seed_cases if f.name in c and c[f.name] is not None]
        nonneg = f.type in ("int", "float") and all(v >= 0 for v in vals)
        pools[f.name] = _field_value_pool(f, vals, numbers, nonneg=nonneg)

    opt_set = set(optional_fields)
    cases: dict[str, dict[str, Any]] = {}
    boundary_keys: set[str] = set()

    for c in seed_cases:
        k = json_text(c)
        cases[k] = dict(c)
        boundary_keys.add(k)

    # Single-field boundary perturbations around seeds
    probes = [(f.name, v) for f in schema for v in pools[f.name][:18]]
    rng.shuffle(probes)
    for fname, val in probes[: min(len(probes), probe_count)]:
        base = dict(rng.choice(seed_cases))
        base[fname] = val
        k = json_text(base)
        cases[k] = base
        boundary_keys.add(k)

    # Explicit optional-omitted and optional-null cases
    if optional_fields:
        base_list = list(cases.values())
        rng.shuffle(base_list)
        for idx, base in enumerate(base_list[: max(40, probe_count // 3)]):
            target_opt = optional_fields[idx % len(optional_fields)]
            c_omit = dict(base)
            c_omit.pop(target_opt, None)
            k_omit = json_text(c_omit)
            cases[k_omit] = c_omit
            boundary_keys.add(k_omit)

            c_null = dict(base)
            c_null[target_opt] = None
            k_null = json_text(c_null)
            cases[k_null] = c_null
            boundary_keys.add(k_null)

    # Stratified random draws up to probe_count
    for attempt in range(probe_count * 12):
        if len(cases) >= max(probe_count, len(seed_cases) + 120):
            break
        case: dict[str, Any] = {}
        for f in schema:
            if f.name in opt_set:
                roll = rng.random()
                if roll < 0.18:
                    continue  # omitted
                if roll < 0.34:
                    case[f.name] = None
                    continue
            case[f.name] = rng.choice(pools[f.name])
        cases[json_text(case)] = case

    all_cases = list(cases.values())
    if len(all_cases) > max(probe_count, len(seed_cases) + 160):
        # Keep all seeds + balanced slice of boundary/probe cases
        seed_keys = {json_text(c) for c in seed_cases}
        kept = [c for c in all_cases if json_text(c) in seed_keys]
        rest = [c for c in all_cases if json_text(c) not in seed_keys]
        rng.shuffle(rest)
        all_cases = kept + rest[: max(probe_count - len(kept), 120)]

    # Distractor-invariance pairs: perturb ONLY distractor_fields
    inv_base: list[dict[str, Any]] = []
    inv_pert: list[dict[str, Any]] = []
    if distractor_fields:
        sample = rng.sample(all_cases, min(invariance_count, len(all_cases)))
        for c in sample:
            other = dict(c)
            changed = False
            for d in distractor_fields:
                alts = [v for v in pools[d] if v != c.get(d)]
                if alts:
                    other[d] = rng.choice(alts)
                    changed = True
            if changed:
                inv_base.append(c)
                inv_pert.append(other)

    return {
        "cases": all_cases,
        "boundary_keys": boundary_keys,
        "invariance_base": inv_base,
        "invariance_perturbed": inv_pert,
    }


def generate_ast_mutants(source: str, outputs: list[str], *, limit: int = 18, seed: int = 0) -> list[str]:
    """Generate deterministic single-site AST mutants for mutant-kill verification."""
    try:
        base_tree = ast.parse(source)
    except SyntaxError:
        return []
    base_dump = ast.dump(base_tree)
    cmp_swaps = {
        ast.Lt: (ast.LtE, ast.Gt),
        ast.LtE: (ast.Lt, ast.GtE),
        ast.Gt: (ast.GtE, ast.Lt),
        ast.GtE: (ast.Gt, ast.LtE),
        ast.Eq: (ast.NotEq,),
        ast.NotEq: (ast.Eq,),
        ast.Is: (ast.IsNot,),
        ast.IsNot: (ast.Is,),
    }
    arith_swaps = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult}
    node_count = sum(1 for _ in ast.walk(base_tree))
    found: dict[str, str] = {}

    def emit(tree: ast.AST) -> None:
        try:
            text = ast.unparse(tree)
            sandbox.validate(text)
        except Exception:  # noqa: BLE001
            return
        if ast.dump(ast.parse(text)) != base_dump:
            found.setdefault(text, text)

    for idx in range(node_count):
        node = list(ast.walk(ast.parse(source)))[idx]
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in cmp_swaps:
            for alt in cmp_swaps[type(node.ops[0])]:
                tree = ast.parse(source)
                list(ast.walk(tree))[idx].ops = [alt()]
                emit(tree)
        elif isinstance(node, ast.BoolOp):
            tree = ast.parse(source)
            target = list(ast.walk(tree))[idx]
            target.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            emit(tree)
        elif isinstance(node, ast.BinOp) and type(node.op) in arith_swaps:
            tree = ast.parse(source)
            list(ast.walk(tree))[idx].op = arith_swaps[type(node.op)]()
            emit(tree)
        elif (
            isinstance(node, ast.Constant)
            and not isinstance(node.value, (bool, str))
            and isinstance(node.value, (int, float))
            and abs(node.value) < 10 ** 11
        ):
            for delta in (1, -1):
                tree = ast.parse(source)
                list(ast.walk(tree))[idx].value = node.value + delta
                emit(tree)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in outputs:
            for alt in outputs:
                if alt != node.value:
                    tree = ast.parse(source)
                    list(ast.walk(tree))[idx].value = alt
                    emit(tree)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            tree = ast.parse(source)
            # Replace `not X` with `X` by assigning bool constant False/True on parent if needed; skip complex parent rewrite
            pass

    out = sorted(found)
    Random(seed).shuffle(out)
    return out[:limit]


def _case_distance(left: dict[str, Any], right: dict[str, Any]) -> tuple[int, float]:
    keys = set(left) | set(right)
    diffs = 0
    num = 0.0
    for k in keys:
        a, b = left.get(k), right.get(k)
        if not (type(a) is type(b) and exact_value(a, b)):
            diffs += 1
            if type(a) in (int, float) and type(b) in (int, float):
                num += min(abs(a - b), 1e12)
    return diffs, num


def select_balanced_pairs(
    cases: list[dict[str, Any]],
    boundary_keys: set[str],
    old_outputs: list[Any],
    new_outputs: list[Any],
    *,
    optional_fields: list[str],
    mutant_kills_by_case: list[set[str]] | None = None,
    min_changed: int = 6,
    min_unchanged: int = 6,
    max_pairs: int = 16,
    allow_min: float = 0.40,
    allow_max: float = 0.60,
) -> tuple[list[CasePair], dict[str, float]]:
    """Select changed/unchanged witness pairs with balanced ALLOW/DENY ratio and greedy mutant-kill coverage."""
    changed_rows: list[tuple[dict[str, Any], Any, Any, set[str]]] = []
    unchanged_rows: list[tuple[dict[str, Any], Any, Any, set[str]]] = []
    seen: set[str] = set()
    for idx, (c, o, n) in enumerate(zip(cases, old_outputs, new_outputs, strict=True)):
        k = json_text(c)
        if k in seen:
            continue
        seen.add(k)
        kills = set(mutant_kills_by_case[idx]) if mutant_kills_by_case is not None else set()
        if same_output(o, n):
            unchanged_rows.append((c, o, n, kills))
        else:
            changed_rows.append((c, o, n, kills))

    if len(changed_rows) < min_changed or len(unchanged_rows) < min_unchanged:
        raise Rejected(
            f"insufficient witnesses: changed={len(changed_rows)} (min {min_changed}), "
            f"unchanged={len(unchanged_rows)} (min {min_unchanged})"
        )

    def has_missing_opt(case: dict[str, Any]) -> bool:
        return any(case.get(f) is None for f in optional_fields)

    ch_a2d = [r for r in changed_rows if is_allow_value(r[1]) and not is_allow_value(r[2])]
    ch_d2a = [r for r in changed_rows if not is_allow_value(r[1]) and is_allow_value(r[2])]
    ch_other = [r for r in changed_rows if r not in ch_a2d and r not in ch_d2a]
    un_allow = [r for r in unchanged_rows if is_allow_value(r[1])]
    un_deny = [r for r in unchanged_rows if not is_allow_value(r[1])]

    target_n = min(max_pairs, len(changed_rows), len(unchanged_rows))
    covered_mutants: set[str] = set()

    def pop_best_covering(bucket: list[tuple[dict[str, Any], Any, Any, set[str]]], ref_case: dict[str, Any] | None = None):
        best_i = max(
            range(len(bucket)),
            key=lambda i: (
                len(bucket[i][3] - covered_mutants),
                1 if has_missing_opt(bucket[i][0]) else 0,
                1 if json_text(bucket[i][0]) in boundary_keys else 0,
                -(_case_distance(ref_case, bucket[i][0])[0]) if ref_case is not None else 0,
                -i,
            ),
        )
        picked = bucket.pop(best_i)
        covered_mutants.update(picked[3])
        return picked

    # Interleave changed directions while greedily maximizing newly killed mutants
    chosen_changed: list[tuple[dict[str, Any], Any, Any, set[str]]] = []
    buckets_ch = [list(ch_a2d), list(ch_d2a), list(ch_other)]
    while len(chosen_changed) < target_n and any(buckets_ch):
        for b in buckets_ch:
            if b and len(chosen_changed) < target_n:
                chosen_changed.append(pop_best_covering(b))

    # Pick unchanged controls preserving exact ALLOW/DENY balance while greedily killing remaining mutants!
    n_pairs = len(chosen_changed)
    old_ch_allows = sum(is_allow_value(r[1]) for r in chosen_changed)
    new_ch_allows = sum(is_allow_value(r[2]) for r in chosen_changed)
    ideal_un_allow = round(n_pairs - 0.5 * (old_ch_allows + new_ch_allows))
    k_un_allow = max(0, min(len(un_allow), n_pairs, ideal_un_allow))
    k_un_deny = n_pairs - k_un_allow
    if k_un_deny > len(un_deny):
        k_un_deny = len(un_deny)
        k_un_allow = min(len(un_allow), n_pairs - k_un_deny)
    pool_un_allow = list(un_allow)
    pool_un_deny = list(un_deny)

    pairs: list[CasePair] = []
    old_w_outs: list[Any] = []
    new_w_outs: list[Any] = []
    un_allow_left = k_un_allow
    un_deny_left = k_un_deny
    for idx, (ch_case, ch_old, ch_new, _) in enumerate(chosen_changed):
        pick_allow = (un_allow_left > 0 and (un_deny_left == 0 or (idx % 2 == 0)))
        pool = pool_un_allow if pick_allow else pool_un_deny
        if not pool:
            pool = pool_un_deny if pick_allow else pool_un_allow
            pick_allow = not pick_allow
        un_case, un_old, un_new, _ = pop_best_covering(pool, ref_case=ch_case)
        if pick_allow:
            un_allow_left -= 1
        else:
            un_deny_left -= 1
        if has_missing_opt(ch_case) or has_missing_opt(un_case):
            stratum = "optional_missing"
        elif json_text(ch_case) in boundary_keys or json_text(un_case) in boundary_keys:
            stratum = "boundary"
        else:
            stratum = "ordinary"
        pairs.append(CasePair(ch_case, un_case, stratum))
        old_w_outs.extend((ch_old, un_old))
        new_w_outs.extend((ch_new, un_new))

    w_old_rate = allow_rate(old_w_outs)
    w_new_rate = allow_rate(new_w_outs)
    w_mean_rate = 0.5 * (w_old_rate + w_new_rate)
    p_old_rate = allow_rate(old_outputs)
    p_new_rate = allow_rate(new_outputs)
    p_mean_rate = 0.5 * (p_old_rate + p_new_rate)

    # Note: On a monotonic relax/tighten with 1:1 changed:unchanged pairs, old & new witness rates differ by 0.50
    # (e.g., 0.25 vs 0.75) while their combined witness ALLOW rate is 0.50. Enforce BOTH:
    # (1) combined witness ALLOW rate strictly in [allow_min, allow_max] (40-60%),
    # (2) neither version's witness set is degenerate (each in [0.20, 0.80]), and
    # (3) realistic probe distribution is non-degenerate (each version in [0.22, 0.78], mean in [0.32, 0.68]).
    if not (allow_min <= w_mean_rate <= allow_max):
        raise Rejected(
            f"witness combined ALLOW/DENY imbalanced: mean={w_mean_rate:.3f} "
            f"(old={w_old_rate:.3f}, new={w_new_rate:.3f}, required [{allow_min:.2f}, {allow_max:.2f}])"
        )
    if not (0.20 <= w_old_rate <= 0.80 and 0.20 <= w_new_rate <= 0.80):
        raise Rejected(
            f"per-version witness set degenerate: old_allow={w_old_rate:.3f}, new_allow={w_new_rate:.3f}"
        )
    if not (0.18 <= p_old_rate <= 0.82 and 0.18 <= p_new_rate <= 0.82 and 0.25 <= p_mean_rate <= 0.75):
        raise Rejected(
            f"probe ALLOW/DENY skewed: probe_old={p_old_rate:.3f}, probe_new={p_new_rate:.3f}, mean={p_mean_rate:.3f}"
        )
    return pairs, {
        "witness_old_allow_rate": round(w_old_rate, 4),
        "witness_new_allow_rate": round(w_new_rate, 4),
        "witness_combined_allow_rate": round(w_mean_rate, 4),
        "probe_old_allow_rate": round(p_old_rate, 4),
        "probe_new_allow_rate": round(p_new_rate, 4),
        "probe_combined_allow_rate": round(p_mean_rate, 4),
    }


# ---------------------------------------------------------------- Daytona verifier

def _discover_daytona_python(explicit: str | None = None) -> str | None:
    if explicit and Path(explicit).is_file():
        return explicit
    if env_py := os.environ.get("PF_DAYTONA_PYTHON"):
        if Path(env_py).is_file():
            return env_py
    # Check if current python already has daytona installed
    try:
        import daytona  # type: ignore  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    # Search portable sibling worktree venvs relative to git common dir (never hardcoded user paths)
    root = resolve_project_root()
    candidates = [
        REPO_ROOT / ".dtvenv" / "bin" / "python",
        root / ".dtvenv" / "bin" / "python",
        root.parent / "wc-data-v4" / ".dtvenv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _chunk_jobs(jobs: list[dict[str, Any]], n_bins: int) -> list[list[dict[str, Any]]]:
    n = max(1, min(n_bins, len(jobs)))
    bins: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    loads = [0] * n

    def weight(j: dict[str, Any]) -> int:
        return sum(len(j["case_sets"][s]) for _, s, _ in j["runs"])

    for job in sorted(jobs, key=weight, reverse=True):
        idx = loads.index(min(loads))
        bins[idx].append(job)
        loads[idx] += weight(job)
    return [b for b in bins if b]


def _daytona_call_timeout(cap_s: float, deadline_mono: float | None, *, op_name: str) -> float:
    """Compute bounded timeout strictly within remaining monotonic deadline (no 1s floor over deadline)."""
    if deadline_mono is None:
        if cap_s <= 0:
            raise DeadlineExceeded(f"non-positive timeout for Daytona {op_name}")
        return cap_s
    rem = deadline_mono - time.monotonic()
    if rem <= 0:
        raise DeadlineExceeded(f"whole-job monotonic deadline reached before Daytona {op_name}")
    return min(cap_s, rem)


def _delete_daytona_sandbox_bounded(client: Any, sb: Any, cleanup_deadline: float) -> tuple[bool, str]:
    """Attempt sandbox deletion strictly within the bounded independent cleanup window."""
    rem = cleanup_deadline - time.monotonic()
    if rem <= 0:
        return False, "cleanup_window_exhausted"
    del_timeout = max(0.05, min(60.0, rem))
    try:
        try:
            client.v0.delete(sb, timeout=del_timeout, wait=True)
        except TypeError:
            client.v0.delete(sb)
        return True, ""
    except Exception as exc1:  # noqa: BLE001
        rem2 = cleanup_deadline - time.monotonic()
        if rem2 <= 0:
            return False, f"{type(exc1).__name__}: {str(exc1)[:120]}"
        try:
            client.v0.delete(sb)
            return True, ""
        except Exception as exc2:  # noqa: BLE001
            return False, f"{type(exc2).__name__}: {str(exc2)[:120]}"


def _reconcile_daytona_sandboxes(
    client: Any,
    target_ids: set[str],
    *,
    dispatch_by_sb: dict[str, str],
    dispatch_ledger: DaytonaDispatchLedger | None,
    cleanup_window_s: float = DAYTONA_CLEANUP_WINDOW_S,
) -> list[str]:
    """Run final inventory pass & delete any lingering/previously outstanding sandboxes within bounded cleanup window."""
    if not target_ids:
        return []
    cleanup_deadline = time.monotonic() + max(0.1, cleanup_window_s)
    lingering: list[str] = list(sorted(target_ids))
    for check_attempt in range(4):
        if time.monotonic() >= cleanup_deadline:
            break
        found_active: list[str] = []
        listed_ok = False
        try:
            sbs = client.v0.list()
            listed_ok = True
            for sb in sbs:
                sid = str(getattr(sb, "id", ""))
                state = str(getattr(sb, "state", ""))
                if sid in target_ids and state.lower() not in {"destroyed", "deleted", "archived"}:
                    found_active.append(sid)
                    ok, detail = _delete_daytona_sandbox_bounded(client, sb, cleanup_deadline)
                    if dispatch_ledger is not None and sid in dispatch_by_sb:
                        dispatch_ledger.record_sandbox_deleted(dispatch_by_sb[sid], sid, ok, detail)
        except Exception:  # noqa: BLE001
            break
        if listed_ok:
            # Any target sandbox no longer listed as active is confirmed deleted
            for sid in target_ids - set(found_active):
                if dispatch_ledger is not None and sid in dispatch_by_sb:
                    dispatch_ledger.record_sandbox_deleted(dispatch_by_sb[sid], sid, True, "confirmed_absent_in_list")
            lingering = found_active
        if not lingering or check_attempt == 3:
            break
        sleep_s = min(1.5, max(0.0, cleanup_deadline - time.monotonic()))
        if sleep_s <= 0:
            break
        time.sleep(sleep_s)
    return lingering


def _run_daytona_direct(
    jobs: list[dict[str, Any]],
    *,
    sandboxes: int,
    api_key: str,
    sandbox_timeout_s: float = 300.0,
    deadline_mono: float | None = None,
    cleanup_window_s: float = DAYTONA_CLEANUP_WINDOW_S,
    dispatch_ledger_path: Path | None = None,
    dispatch_limit_usd: Decimal | None = None,
    chunk_dispatch_ids: list[str] | None = None,
    preclaimed: bool = False,
    daytona_cls: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run C1 verification jobs in parallel real Daytona sandboxes with durable handle persistence & bounded cleanup."""
    if daytona_cls is None:
        from daytona import Daytona as daytona_cls  # type: ignore

    os.environ["DAYTONA_API_KEY"] = api_key
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
    os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/cert.pem")

    dispatch_ledger = (
        DaytonaDispatchLedger(dispatch_ledger_path, dispatch_limit_usd or Decimal("999999"))
        if dispatch_ledger_path is not None
        else None
    )
    chunks = _chunk_jobs(jobs, sandboxes)
    if chunk_dispatch_ids is None:
        chunk_dispatch_ids = [
            f"dt-{sha256_text(json_text([j['id'] for j in ch]))[:16]}" for ch in chunks
        ]
    if len(chunk_dispatch_ids) != len(chunks):
        raise ValueError("chunk_dispatch_ids length mismatch")

    rules_files = {p.name: p.read_bytes() for p in RULES_DIR.glob("*.py")}
    worker_bytes = DAYTONA_WORKER_PATH.read_bytes()
    started = time.monotonic()

    receipts_lock = threading.Lock()
    receipts: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    created_ids: set[str] = set()
    dispatch_by_sb: dict[str, str] = {}
    worker_errors: list[str] = []
    reconciled_prior_ids: list[str] = []
    lingering: list[str] = []

    with daytona_cls() as client:
        # Step 1: Reconcile any previously outstanding sandboxes from crashed/prior runs!
        if dispatch_ledger is not None:
            prior_outstanding = dispatch_ledger.outstanding_sandboxes()
            if prior_outstanding:
                prior_ids = {str(r["sandbox_id"]) for r in prior_outstanding if r.get("sandbox_id")}
                prior_map = {str(r["sandbox_id"]): str(r["dispatch_id"]) for r in prior_outstanding if r.get("sandbox_id")}
                reconciled_prior_ids = sorted(prior_ids)
                _reconcile_daytona_sandboxes(
                    client, prior_ids, dispatch_by_sb=prior_map,
                    dispatch_ledger=dispatch_ledger, cleanup_window_s=cleanup_window_s,
                )

        def run_one_wrapped(chunk_idx: int, chunk: list[dict[str, Any]], dispatch_id: str) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
            t0 = time.monotonic()
            sb = None
            sb_id: str | None = None
            deleted = False
            delete_detail = ""
            payload: dict[str, Any] | None = None
            exec_s = 0.0
            err_msg: str | None = None
            try:
                if dispatch_ledger is not None and not preclaimed:
                    per_hold = Decimal("0.01")
                    dispatch_ledger.claim_dispatch(dispatch_id, [j["id"] for j in chunk], per_hold)
                create_to = _daytona_call_timeout(min(180.0, sandbox_timeout_s), deadline_mono, op_name="create")
                sb = client.v0.create(timeout=create_to)
                sb_id = str(getattr(sb, "id", "unknown"))
                # Persist sandbox handle IMMEDIATELY on creation before any upload/exec!
                with receipts_lock:
                    created_ids.add(sb_id)
                    dispatch_by_sb[sb_id] = dispatch_id
                if dispatch_ledger is not None:
                    dispatch_ledger.record_sandbox_created(dispatch_id, sb_id)

                for name, raw in rules_files.items():
                    _daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="upload_rule")
                    sb.fs.upload_file(raw, f"{DAYTONA_REMOTE_DIR}/policyforge/rules/{name}")
                _daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="upload_init")
                sb.fs.upload_file(b"", f"{DAYTONA_REMOTE_DIR}/policyforge/__init__.py")
                _daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="upload_worker")
                sb.fs.upload_file(worker_bytes, f"{DAYTONA_REMOTE_DIR}/worker.py")
                _daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="upload_jobs")
                sb.fs.upload_file(json.dumps(chunk, allow_nan=False).encode("utf-8"), f"{DAYTONA_REMOTE_DIR}/jobs.json")

                # The Daytona SDK validates `timeout` as an integer number of seconds; floor it so the
                # exec never outlives the remaining deadline.
                exec_to = int(math.floor(_daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="exec")))
                if exec_to < 1:
                    raise DeadlineExceeded("under 1s left before Daytona exec")
                t1 = time.monotonic()
                done = sb.process.exec(
                    f"cd {DAYTONA_REMOTE_DIR} && PYTHONPATH={DAYTONA_REMOTE_DIR} python3 worker.py jobs.json out.json",
                    timeout=exec_to,
                )
                if done.exit_code != 0:
                    raise RuntimeError(f"Daytona sandbox {sb_id} failed (rc={done.exit_code}): {str(done.result)[-300:]}")
                _daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="download")
                raw_out = sb.fs.download_file(f"{DAYTONA_REMOTE_DIR}/out.json")
                payload = json.loads(raw_out.decode("utf-8") if isinstance(raw_out, bytes) else raw_out)
                exec_s = round(time.monotonic() - t1, 2)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {str(exc)[:240]}"
            finally:
                if sb is not None:
                    # Bounded independent cleanup window (never starved by job deadline!)
                    cleanup_dl = time.monotonic() + max(0.1, cleanup_window_s)
                    deleted, delete_detail = _delete_daytona_sandbox_bounded(client, sb, cleanup_dl)
                    if dispatch_ledger is not None and sb_id is not None:
                        dispatch_ledger.record_sandbox_deleted(dispatch_id, sb_id, deleted, delete_detail)

            sb_secs = round(time.monotonic() - t0, 2)
            rcpt = {
                "dispatch_id": dispatch_id,
                "sandbox_id": sb_id,
                "jobs": len(chunk),
                "job_ids": [j["id"] for j in chunk],
                "executions": int(payload.get("executions", 0)) if isinstance(payload, dict) else 0,
                "sandbox_seconds": sb_secs,
                "exec_seconds": exec_s,
                "worker_seconds": float(payload.get("seconds", 0.0)) if isinstance(payload, dict) else 0.0,
                "cpus": int(payload.get("cpus", 1)) if isinstance(payload, dict) else 1,
                "deleted": deleted,
                "delete_detail": delete_detail,
                "error": err_msg,
            }
            if dispatch_ledger is not None:
                est_c = Decimal(str(round(
                    sb_secs / 3600.0 * (DAYTONA_DEFAULT_SIZE[0] * DAYTONA_VCPU_HOUR + DAYTONA_DEFAULT_SIZE[1] * DAYTONA_GIB_HOUR),
                    6,
                )))
                if err_msg is None and payload is not None and deleted:
                    dispatch_ledger.finish_dispatch(dispatch_id, actual_cost=est_c, receipt=rcpt)
                else:
                    dispatch_ledger.mark_uncertain(dispatch_id, err_msg or "sandbox_delete_unconfirmed", receipt=rcpt)
            return payload, rcpt, err_msg

        try:
            with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                futs = [
                    pool.submit(run_one_wrapped, idx, ch, did)
                    for idx, (ch, did) in enumerate(zip(chunks, chunk_dispatch_ids, strict=True))
                ]
                for fut in futs:
                    payload, rcpt, err_msg = fut.result()
                    receipts.append(rcpt)
                    if err_msg is not None or payload is None:
                        worker_errors.append(err_msg or "missing_worker_payload")
                    else:
                        results.extend(payload.get("results") or [])
        finally:
            # ALWAYS run final inventory cleanup pass over ALL created sandboxes (even after worker failures!)
            all_target_ids = set(created_ids)
            if dispatch_ledger is not None:
                for rec in dispatch_ledger.outstanding_sandboxes():
                    if rec.get("sandbox_id"):
                        all_target_ids.add(str(rec["sandbox_id"]))
                        dispatch_by_sb.setdefault(str(rec["sandbox_id"]), str(rec["dispatch_id"]))
            lingering = _reconcile_daytona_sandboxes(
                client, all_target_ids,
                dispatch_by_sb=dispatch_by_sb,
                dispatch_ledger=dispatch_ledger,
                cleanup_window_s=cleanup_window_s,
            )

    sandbox_seconds = round(sum(r["sandbox_seconds"] for r in receipts), 2)
    est_cost = round(
        sandbox_seconds / 3600.0 * (DAYTONA_DEFAULT_SIZE[0] * DAYTONA_VCPU_HOUR + DAYTONA_DEFAULT_SIZE[1] * DAYTONA_GIB_HOUR),
        6,
    )
    uncertain = bool(worker_errors) or bool(lingering) or any(not r.get("deleted") for r in receipts if r.get("sandbox_id"))
    return results, {
        "backend": "daytona",
        "sandboxes_created": sum(1 for r in receipts if r.get("sandbox_id")),
        "sandbox_ids": [r["sandbox_id"] for r in receipts if r.get("sandbox_id")],
        "dispatch_ids": list(chunk_dispatch_ids),
        "jobs": len(jobs),
        "total_executions": sum(r["executions"] for r in receipts),
        "wall_seconds": round(time.monotonic() - started, 2),
        "sandbox_seconds": sandbox_seconds,
        "est_cost_usd_upper_bound": est_cost,
        "lingering_sandboxes_after_cleanup": len(lingering),
        "lingering_sandbox_ids": lingering,
        "reconciled_prior_sandbox_ids": reconciled_prior_ids,
        "failed_workers": len(worker_errors),
        "worker_errors": worker_errors[:10],
        "uncertain": uncertain,
        "sandbox_receipts": receipts,
    }


def run_verification_jobs(
    jobs: list[dict[str, Any]],
    *,
    backend: str,
    sandboxes: int = 4,
    sandbox_timeout_s: float = 300.0,
    deadline_mono: float | None = None,
    cleanup_window_s: float = DAYTONA_CLEANUP_WINDOW_S,
    dispatch_ledger_path: Path | None = None,
    dispatch_limit_usd: Decimal | None = None,
    chunk_dispatch_ids: list[str] | None = None,
    preclaimed: bool = False,
    daytona_python: str | None = None,
    env_file: Path | None = None,
    local_allowed: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run C1 verification jobs in Daytona sandboxes (local fallback ONLY when explicitly allowed)."""
    if not jobs:
        return [], {"backend": backend, "jobs": 0, "total_executions": 0, "est_cost_usd_upper_bound": 0.0,
                    "sandbox_ids": [], "lingering_sandboxes_after_cleanup": 0, "uncertain": False, "failed_workers": 0}
    if backend == "local":
        if not local_allowed:
            raise RuntimeError("local C1 verification fallback is forbidden unless --dry-run or --local-verify-only is set")
        t0 = time.monotonic()
        results, executions = _partner_daytona_worker.run_job_runs(jobs)
        return results, {
            "backend": "local",
            "jobs": len(jobs),
            "total_executions": executions,
            "wall_seconds": round(time.monotonic() - t0, 2),
            "est_cost_usd_upper_bound": 0.0,
            "sandbox_ids": [],
            "lingering_sandboxes_after_cleanup": 0,
            "uncertain": False,
            "failed_workers": 0,
        }

    api_key = resolve_secret("DAYTONA_API_KEY", env_file)
    if not api_key:
        raise RuntimeError("DAYTONA_API_KEY is missing (pass --local-verify-only for offline testing)")
    py = _discover_daytona_python(daytona_python)
    if not py:
        raise RuntimeError("Daytona SDK not found; set PF_DAYTONA_PYTHON or pass --daytona-python")

    if py == sys.executable:
        return _run_daytona_direct(
            jobs,
            sandboxes=sandboxes,
            api_key=api_key,
            sandbox_timeout_s=sandbox_timeout_s,
            deadline_mono=deadline_mono,
            cleanup_window_s=cleanup_window_s,
            dispatch_ledger_path=dispatch_ledger_path,
            dispatch_limit_usd=dispatch_limit_usd,
            chunk_dispatch_ids=chunk_dispatch_ids,
            preclaimed=preclaimed,
        )

    # Subprocess bridge into dedicated Daytona SDK venv (passing key via env, NEVER argv or files!)
    rem_exec = _daytona_call_timeout(sandbox_timeout_s, deadline_mono, op_name="bridge_spawn")
    bridge_timeout = rem_exec + max(0.1, cleanup_window_s) + 5.0
    with tempfile.TemporaryDirectory(prefix="pf-daytona-") as td:
        in_path = Path(td) / "jobs.json"
        out_path = Path(td) / "out.json"
        meta_path = Path(td) / "bridge_args.json"
        in_path.write_text(json.dumps(jobs, allow_nan=False), encoding="utf-8")
        meta_path.write_text(json.dumps({
            "sandboxes": int(sandboxes),
            "sandbox_timeout_s": float(sandbox_timeout_s),
            "remaining_exec_s": float(rem_exec),
            "cleanup_window_s": float(cleanup_window_s),
            "dispatch_ledger_path": str(dispatch_ledger_path) if dispatch_ledger_path is not None else None,
            "dispatch_limit_usd": str(dispatch_limit_usd) if dispatch_limit_usd is not None else None,
            "chunk_dispatch_ids": chunk_dispatch_ids,
            "preclaimed": bool(preclaimed),
        }, allow_nan=False), encoding="utf-8")
        env = {
            **os.environ,
            "DAYTONA_API_KEY": api_key,
            "SSL_CERT_FILE": os.environ.get("SSL_CERT_FILE", "/etc/ssl/cert.pem"),
            "REQUESTS_CA_BUNDLE": os.environ.get("REQUESTS_CA_BUNDLE", "/etc/ssl/cert.pem"),
            "PYTHONPATH": str(REPO_ROOT),
        }
        code = (
            "import json, os, sys, time; from decimal import Decimal; from pathlib import Path; "
            "from policyforge.data_factory.partner_pipeline import _run_daytona_direct; "
            "jobs = json.loads(Path(sys.argv[1]).read_text('utf-8')); "
            "cfg = json.loads(Path(sys.argv[3]).read_text('utf-8')); "
            "dl = time.monotonic() + float(cfg['remaining_exec_s']); "
            "res, rcpt = _run_daytona_direct(jobs, sandboxes=int(cfg['sandboxes']), "
            "api_key=os.environ['DAYTONA_API_KEY'], sandbox_timeout_s=float(cfg['sandbox_timeout_s']), "
            "deadline_mono=dl, cleanup_window_s=float(cfg['cleanup_window_s']), "
            "dispatch_ledger_path=Path(cfg['dispatch_ledger_path']) if cfg.get('dispatch_ledger_path') else None, "
            "dispatch_limit_usd=Decimal(cfg['dispatch_limit_usd']) if cfg.get('dispatch_limit_usd') else None, "
            "chunk_dispatch_ids=cfg.get('chunk_dispatch_ids'), preclaimed=bool(cfg.get('preclaimed'))); "
            "Path(sys.argv[2]).write_text(json.dumps({'results': res, 'receipt': rcpt}, allow_nan=False), 'utf-8')"
        )
        try:
            proc = subprocess.run(
                [py, "-c", code, str(in_path), str(out_path), str(meta_path)],
                capture_output=True, text=True, env=env, timeout=bridge_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise CallUncertainError(f"Daytona bridge timed out after {bridge_timeout:.1f}s") from None
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).replace(api_key, "***")[-400:]
            raise CallUncertainError(f"Daytona bridge failed (rc={proc.returncode}): {err}")
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return payload["results"], payload["receipt"]


# ---------------------------------------------------------------- White Circle inline screener

def split_wc_chunks(
    content: str,
    *,
    max_chars: int = WC_MAX_CONTENT_CHARS,
    overlap: int = WC_CHUNK_OVERLAP_CHARS,
    max_chunks: int = WC_MAX_CHUNKS,
) -> list[str] | None:
    """Split oversize content into overlapping <= max_chars chunks; returns None if exceeds max_chunks."""
    if len(content) <= max_chars:
        return [content]
    step = max(1, max_chars - max(0, min(overlap, max_chars // 4)))
    chunks: list[str] = []
    pos = 0
    n = len(content)
    while pos < n:
        end = min(n, pos + max_chars)
        chunks.append(content[pos:end])
        if len(chunks) > max_chunks:
            return None
        if end >= n:
            break
        pos += step
    return chunks


def _validate_wc_policy_verdicts(
    pmap: Any,
    expected_names: set[str],
) -> tuple[dict[str, bool], list[str]] | tuple[None, str]:
    """Require exactly one active explicit-bool verdict for every requested inline policy."""
    if not isinstance(pmap, dict) or not pmap:
        return None, "missing_or_empty_policy_verdicts"
    verdicts: dict[str, bool] = {}
    for pid, info in pmap.items():
        if not isinstance(info, dict):
            return None, f"malformed_policy_entry:{pid}"
        pname = info.get("name")
        if pname is None and pid in expected_names:
            pname = pid
        if pname not in expected_names:
            continue
        if pname in verdicts:
            return None, f"duplicate_policy_verdict:{pname}"
        shadow = info.get("shadow", False)
        if type(shadow) is not bool or shadow is True:
            return None, f"inactive_or_invalid_shadow_verdict:{pname}"
        flagged_val = info.get("flagged")
        if type(flagged_val) is not bool:
            return None, f"non_bool_policy_verdict:{pname}={type(flagged_val).__name__}"
        verdicts[pname] = flagged_val
    missing = sorted(expected_names - set(verdicts.keys()))
    if missing:
        return None, f"incomplete_policy_verdict:missing={','.join(missing)}"
    triggered = sorted(name for name, flag in verdicts.items() if flag)
    return dict(sorted(verdicts.items())), triggered


def _extract_valid_usage_micros(usage: Any) -> int | None:
    """Extract total_micros ONLY when explicitly present as a non-bool finite non-negative number."""
    if not isinstance(usage, dict) or "total_micros" not in usage:
        return None
    val = usage["total_micros"]
    if type(val) is bool or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return int(val)


class WhiteCircleScreener:
    """Single-call, non-retrying inline curation screener (<= 3.5 rps, strict bool verdicts, no prefix truncation)."""

    def __init__(
        self,
        api_key: str,
        *,
        region: str = "us",
        environment_id: str | None = None,
        timeout: float = 20.0,
        max_rps: float = 3.2,
        http_fn: Callable[..., tuple[int, Any]] = http_json,
    ):
        if region not in {"us", "eu"}:
            raise ValueError("region must be 'us' or 'eu'")
        if not 0 < max_rps <= WC_MAX_RPS_HARD:
            raise ValueError(f"max_rps must be in (0, {WC_MAX_RPS_HARD}]")
        self._key = api_key
        self._base_url = f"https://{region}.whitecircle.com"
        self._env_id = environment_id
        self._timeout = timeout
        self._min_interval = 1.0 / max_rps
        self._http = http_fn
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._key}",
            "whitecircle-version": WC_API_VERSION,
            "Content-Type": "application/json",
            "User-Agent": "PolicyForge-Partner-Factory/1.0",
        }

    def discover_environment_id(self, *, deadline_mono: float | None = None) -> str:
        if self._env_id:
            return self._env_id
        eff_to = _remaining_timeout(self._timeout, deadline_mono)
        status, payload = self._http(
            "GET", f"{self._base_url}/api/condition/list",
            headers=self._headers(), timeout=eff_to, secret_to_scrub=self._key,
        )
        if status != 200 or not isinstance(payload, list):
            raise RuntimeError(f"White Circle /api/condition/list failed (HTTP {status})")
        for cond in payload:
            env_ids = cond.get("environment_ids") if isinstance(cond, dict) else None
            if isinstance(env_ids, list) and env_ids:
                self._env_id = str(env_ids[0])
                return self._env_id
        raise RuntimeError("no active White Circle environment_id found")

    def fetch_usage(self, *, date_utc: str | None = None, deadline_mono: float | None = None) -> dict[str, Any]:
        day = date_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        query = urllib.parse.urlencode({"from": day, "to": day})
        eff_to = _remaining_timeout(self._timeout, deadline_mono)
        status, payload = self._http(
            "GET", f"{self._base_url}/api/usage?{query}",
            headers=self._headers(), timeout=eff_to, secret_to_scrub=self._key,
        )
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"White Circle /api/usage failed (HTTP {status})")
        return payload

    def check_content(
        self,
        content: str,
        *,
        run_id: str,
        timeout: float | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if stop_event is not None and stop_event.is_set():
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": None,
                "http_status": None,
                "sent": False,
                "latency_s": 0.0,
                "error": "stopped_before_send",
            }
        # Refuse oversize documents instead of silently certifying a truncated prefix!
        if len(content) > WC_MAX_CONTENT_CHARS:
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": None,
                "http_status": None,
                "sent": False,
                "latency_s": 0.0,
                "error": f"oversize_content:{len(content)}>{WC_MAX_CONTENT_CHARS}",
            }

        eff_deadline = deadline_mono
        if timeout is not None:
            call_dl = time.monotonic() + timeout
            eff_deadline = min(eff_deadline, call_dl) if eff_deadline is not None else call_dl

        env_id = self.discover_environment_id(deadline_mono=eff_deadline)

        # Reserve throttle slot while ensuring sleep NEVER exceeds remaining monotonic deadline!
        with self._lock:
            now_m = time.monotonic()
            slot = max(now_m, self._next_slot)
            wait_s = slot - now_m
            if eff_deadline is not None and (now_m + wait_s >= eff_deadline):
                raise DeadlineExceeded("whole-job monotonic deadline reached before White Circle throttle")
            self._next_slot = slot + self._min_interval
        if wait_s > 0:
            if stop_event is not None:
                if stop_event.wait(wait_s):
                    return {
                        "status": "uncertain",
                        "flagged": False,
                        "triggered_policies": [],
                        "policy_verdicts": {},
                        "event_id": None,
                        "http_status": None,
                        "sent": False,
                        "latency_s": 0.0,
                        "error": "stopped_during_throttle",
                    }
            else:
                time.sleep(wait_s)
        if stop_event is not None and stop_event.is_set():
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": None,
                "http_status": None,
                "sent": False,
                "latency_s": 0.0,
                "error": "stopped_before_post",
            }

        # Recompute remaining timeout AFTER throttle sleep (no 1s floor over remaining deadline!)
        post_timeout = _remaining_timeout(self._timeout, eff_deadline)

        payload = {
            "environment_id": env_id,
            "run_id": run_id,
            "event": {"type": "message", "role": "user", "content": content},
            "inline_policies": list(WC_CURATION_POLICIES),
        }
        expected_names = {p["name"] for p in WC_CURATION_POLICIES}
        t0 = time.monotonic()
        try:
            status, body = self._http(
                "POST", f"{self._base_url}/api/event",
                headers=self._headers(), body=payload,
                timeout=post_timeout,
                secret_to_scrub=self._key,
            )
        except CallRejectedError as exc:
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": None,
                "http_status": exc.status,
                "sent": True,
                "latency_s": round(time.monotonic() - t0, 4),
                "error": str(exc)[:180],
            }
        except (CallUncertainError, DeadlineExceeded) as exc:
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": None,
                "http_status": None,
                "sent": True,
                "latency_s": round(time.monotonic() - t0, 4),
                "error": str(exc)[:180],
            }
        latency = round(time.monotonic() - t0, 4)
        if status != 200 or not isinstance(body, dict):
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": None,
                "http_status": status,
                "sent": True,
                "latency_s": latency,
                "error": f"HTTP {status}",
            }
        ev = body.get("event") if isinstance(body.get("event"), dict) else {}
        if ev.get("status") != "completed":
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": ev.get("event_id"),
                "http_status": status,
                "sent": True,
                "latency_s": latency,
                "error": f"event_status={ev.get('status')}",
            }
        verdicts, triggered_or_err = _validate_wc_policy_verdicts(body.get("policies"), expected_names)
        if verdicts is None:
            return {
                "status": "uncertain",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": {},
                "event_id": ev.get("event_id"),
                "http_status": status,
                "sent": True,
                "latency_s": latency,
                "error": str(triggered_or_err),
            }
        triggered = list(triggered_or_err)
        return {
            "status": "flagged" if triggered else "passed",
            "flagged": bool(triggered),
            "triggered_policies": triggered,
            "policy_verdicts": verdicts,
            "event_id": str(ev["event_id"]) if ev.get("event_id") else None,
            "http_status": status,
            "sent": True,
            "latency_s": latency,
            "error": None,
        }


# ---------------------------------------------------------------- Pipeline orchestrator

class PartnerPipeline:
    """Resumable 7-stage multi-partner policy & benchmark factory."""

    def __init__(
        self,
        spec: PartnerSpec,
        out_dir: Path,
        *,
        dry_run: bool = False,
        local_verify_only: bool = False,
        control_dir: Path | None = None,
        env_file: Path | None = None,
        daytona_python: str | None = None,
        local_openai_url: str | None = None,
        firewall: Firewall | None = None,
        http_fn: Callable[..., tuple[int, Any]] = http_json,
        ctl_runner: Callable[..., str] = _run_ctl,
    ):
        self.spec = spec
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "calls").mkdir(exist_ok=True)
        (self.out_dir / "receipts").mkdir(exist_ok=True)
        self.dry_run = dry_run
        self.local_verify_only = local_verify_only
        self.env_file = env_file
        self.daytona_python = daytona_python
        raw_local_url = local_openai_url if local_openai_url is not None else os.environ.get("PF_LOCAL_OPENAI_URL")
        self.local_openai_url = raw_local_url.strip() if isinstance(raw_local_url, str) and raw_local_url.strip() else None
        self._http = http_fn
        self._payment_stopped = threading.Event()
        self.deadline_mono = time.monotonic() + spec.wall_clock_timeout_s
        self.budget = BudgetManager(
            spec_id=spec.spec_id,
            budget_caps=spec.budget_caps,
            control_dir=control_dir,
            dry_run=dry_run,
            ctl_runner=ctl_runner,
            settlements_path=self.out_dir / "receipts" / "budget_settlements.jsonl",
        )
        if firewall is not None:
            if not dry_run:
                validate_strict_20_firewall(firewall)
            self.firewall = firewall
            self.firewall_meta = {"suite_count": len(firewall.receipt), "suites": sorted(firewall.receipt)}
        elif dry_run:
            # Lightweight offline firewall for zero-network dry-run smoke
            self.firewall = Firewall({split: [f"dry-run anchor for {split} aquarium calibration"] for split in EVAL_SPLITS})
            self.firewall_meta = {"suite_count": len(self.firewall.receipt), "suites": sorted(self.firewall.receipt), "mode": "dry_run"}
        else:
            self.firewall, self.firewall_meta = load_strict_20_firewall(require_all_20=True)

    # ---- checkpoint paths ----
    @property
    def p_urls(self) -> Path:
        return self.out_dir / "01_urls.jsonl"

    @property
    def p_scraped(self) -> Path:
        return self.out_dir / "02_scraped.jsonl"

    @property
    def p_synthesized(self) -> Path:
        return self.out_dir / "03_synthesized.jsonl"

    @property
    def p_verified(self) -> Path:
        return self.out_dir / "04_daytona_verified.jsonl"

    @property
    def p_wc(self) -> Path:
        return self.out_dir / "05_wc_screened.jsonl"

    @property
    def p_qa(self) -> Path:
        return self.out_dir / "06_openai_qa.jsonl"

    @property
    def p_bundle(self) -> Path:
        return self.out_dir / "07_final_bundle"

    def _check_deadline(self) -> float:
        rem = self.deadline_mono - time.monotonic()
        if rem <= 0.0:
            raise DeadlineExceeded("whole-job wall-clock deadline reached")
        return rem

    def _validate_scraped_source(self, src: dict[str, Any]) -> None:
        """Re-validate URL host/license, digest, full text, affirmative license evidence, and current firewall."""
        if not isinstance(src, dict):
            raise LicenseViolationError("scraped source row must be a dict")
        url = src.get("url")
        final_url = src.get("final_url")
        text = src.get("text")
        expected_sha = src.get("text_sha256")
        declared_lic = src.get("license")
        if not all(isinstance(v, str) and v.strip() for v in (url, final_url, text, expected_sha, declared_lic)):
            raise LicenseViolationError("scraped source row missing required provenance/text fields")
        if sha256_text(text) != expected_sha:
            raise LicenseViolationError("scraped source text_sha256 digest mismatch")
        validate_url_for_spec(url, self.spec.license_policy)
        resolved_lic = validate_url_for_spec(final_url, self.spec.license_policy)
        if declared_lic != resolved_lic:
            raise LicenseViolationError(f"scraped source license {declared_lic!r} != resolved {resolved_lic!r}")
        for redir in (src.get("redirect_chain") or []):
            if isinstance(redir, str) and redir.strip():
                validate_url_for_spec(redir, self.spec.license_policy)
        validate_text_license(text, self.spec.license_policy)
        if isinstance(src.get("raw_text"), str) and src["raw_text"]:
            validate_text_license(src["raw_text"], self.spec.license_policy)
        if self.spec.license_policy.require_affirmative_license_evidence:
            evidence_ok = False
            try:
                verify_affirmative_license_evidence(resolved_lic, self.spec.license_policy, text)
                evidence_ok = True
            except LicenseViolationError:
                ev = src.get("license_evidence")
                if isinstance(ev, dict) and ev.get("license") == resolved_lic and isinstance(ev.get("snippet"), str):
                    validate_text_license(ev["snippet"], self.spec.license_policy)
                    verify_affirmative_license_evidence(resolved_lic, self.spec.license_policy, ev["snippet"])
                    evidence_ok = True
            if not evidence_ok:
                raise LicenseViolationError(f"resumed source missing affirmative license evidence for {resolved_lic!r}")
        check_firewall(self.firewall, url, final_url, text)

    def _write_stage_receipt(
        self,
        stage_stem: str,
        payload: dict[str, Any],
        *,
        ledger_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Write latest stage receipt, immutable per-batch receipt file + SHA-256, and append to history JSONL."""
        receipts_dir = self.out_dir / "receipts"
        batches_dir = receipts_dir / "batches"
        batches_dir.mkdir(parents=True, exist_ok=True)
        enriched = {**payload, "recorded_at_utc": payload.get("at") or utc_now()}
        if ledger_run_id:
            safe_rid = re.sub(r"[^A-Za-z0-9_.-]+", "_", ledger_run_id)[:120]
            batch_path = batches_dir / f"{stage_stem}_{safe_rid}.json"
            write_json_atomic(batch_path, enriched)
            relpath = f"receipts/batches/{batch_path.name}"
            enriched = {
                **enriched,
                "batch_receipt_relpath": relpath,
                "batch_receipt_sha256": sha256_file(batch_path),
            }
        write_json_atomic(receipts_dir / f"{stage_stem}.json", enriched)
        append_jsonl(receipts_dir / f"{stage_stem}_history.jsonl", enriched)
        return enriched

    # ------------------------------------------------------------ Stage 1: Tavily URL discovery

    def stage_01_discover_urls(self) -> list[dict[str, Any]]:
        existing = {r["url"]: r for r in read_jsonl_safe(self.p_urls) if r.get("url")}
        done_queries = {r["query"] for r in existing.values() if r.get("query")}
        pending = [q for q in self.spec.tavily_queries if q["query"] not in done_queries]

        if self.dry_run:
            if not existing:
                host = self.spec.license_policy.allowed_host_suffixes[0].lstrip("*.")
                if "." not in host:
                    host = f"handbook.{host}"
                for idx, q in enumerate(self.spec.tavily_queries[:3]):
                    url = f"https://{host}/policy/ops-handbook-{idx + 1}"
                    lic = validate_url_for_spec(url, self.spec.license_policy)
                    row = {
                        "url": url,
                        "url_sha256": sha256_text(url),
                        "query": q["query"],
                        "topic": q["topic"],
                        "license": lic,
                        "discovered_at": utc_now(),
                        "provider": "tavily_dry_run",
                    }
                    append_jsonl(self.p_urls, row)
                    existing[url] = row
            write_json_atomic(self.out_dir / "receipts" / "01_tavily.json", {
                "mode": "dry_run", "queries_executed": 0, "credits_used": 0, "urls_discovered": len(existing),
            })
            return list(existing.values())

        if not pending:
            return list(existing.values())

        key = resolve_secret("TAVILY_API_KEY", self.env_file)
        if not key:
            raise RuntimeError("TAVILY_API_KEY is missing")

        cap = int(self.spec.budget_caps["tavily"])
        ledger = PartnerCallLedger(self.out_dir / "calls" / "tavily_calls.jsonl", "tavily", Decimal(str(cap)), self.deadline_mono)
        cost_before = ledger.stats()["total_accounted_cost"]
        reserve_credits = float(min(max(0.0, cap - cost_before), len(pending)))
        run_id = self.budget.preflight("01-urls", "tavily", reserve_credits,
                                       f"Tavily URL discovery ({len(pending)} queries)")
        attempted = 0
        rejected_urls = 0
        halted_reason: str | None = None
        try:
            for q in pending:
                cid = sha256_text(json_text(["tavily", q["query"], q["max_results"], q.get("include_domains")]))
                try:
                    cached, timeout = ledger.begin(cid, "tavily-basic", Decimal("1"), 25.0)
                except (BudgetCapExceeded, DeadlineExceeded) as exc:
                    halted_reason = type(exc).__name__
                    break
                except CallUncertainError:
                    continue
                if cached is not None:
                    urls = cached.get("reply") or []
                else:
                    eff_timeout = min(timeout, self.deadline_mono - time.monotonic())
                    if eff_timeout <= 0.0:
                        ledger.mark_rejected(cid, "deadline reached before send")
                        halted_reason = "DeadlineExceeded"
                        break
                    attempted += 1
                    payload: dict[str, Any] = {
                        "query": q["query"],
                        "search_depth": "basic",
                        "max_results": max(1, min(20, int(q["max_results"]))),
                        "include_raw_content": False,
                        "include_answer": False,
                    }
                    if q.get("include_domains"):
                        payload["include_domains"] = q["include_domains"]
                    try:
                        _, resp = self._http(
                            "POST", TAVILY_SEARCH_URL,
                            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                     "User-Agent": "PolicyForge-Partner-Factory/1.0"},
                            body=payload, timeout=eff_timeout, secret_to_scrub=key,
                        )
                    except CallRejectedError as exc:
                        if exc.status not in DEFINITIVE_UNBILLED_STATUSES:
                            ledger.mark_uncertain(cid, str(exc))
                            continue
                        ledger.mark_rejected(cid, str(exc))
                        if exc.status == 402:
                            halted_reason = "http_402_payment_required"
                            self._payment_stopped.set()
                            break
                        continue
                    except (CallUncertainError, DeadlineExceeded) as exc:
                        ledger.mark_uncertain(cid, str(exc))
                        continue
                    # Discard snippets immediately; keep ONLY validated URLs!
                    urls = [item.get("url") for item in (resp.get("results") or []) if isinstance(item.get("url"), str)]
                    ledger.finish(cid, actual_cost=Decimal("1"), reply=urls)

                for url in urls:
                    if url in existing:
                        continue
                    try:
                        lic = validate_url_for_spec(url, self.spec.license_policy)
                        check_firewall(self.firewall, url)
                    except (LicenseViolationError, FirewallError):
                        rejected_urls += 1
                        continue
                    row = {
                        "url": url,
                        "url_sha256": sha256_text(url),
                        "query": q["query"],
                        "topic": q["topic"],
                        "license": lic,
                        "discovered_at": utc_now(),
                        "provider": "tavily",
                    }
                    append_jsonl(self.p_urls, row)
                    existing[url] = row
        finally:
            stats = ledger.stats()
            actual_credits = max(0.0, stats["total_accounted_cost"] - cost_before)
            self.budget.settle(run_id, "tavily", actual_credits,
                               f"Tavily URL discovery: {stats['completed_calls']} queries, {len(existing)} urls",
                               attempted=attempted)
            self._write_stage_receipt("01_tavily", {
                **stats,
                "urls_discovered": len(existing),
                "urls_rejected": rejected_urls,
                "halted_reason": halted_reason,
                "ledger_run_id": run_id,
            }, ledger_run_id=run_id)
        return list(existing.values())

    # ------------------------------------------------------------ Stage 2: Firecrawl scraping

    def stage_02_scrape_pages(self) -> list[dict[str, Any]]:
        url_rows = read_jsonl_safe(self.p_urls)
        existing: dict[str, dict[str, Any]] = {}
        stale_resumed_dropped = 0
        for row in read_jsonl_safe(self.p_scraped):
            if not row.get("url"):
                continue
            try:
                self._validate_scraped_source(row)
                existing[row["url"]] = row
            except (LicenseViolationError, FirewallError):
                stale_resumed_dropped += 1
        max_pages = int(self.spec.firecrawl_opts["max_pages"])
        min_chars = int(self.spec.firecrawl_opts["min_chars"])
        max_chars = int(self.spec.firecrawl_opts["max_chars"])
        do_strip = bool(self.spec.firecrawl_opts.get("strip_boilerplate", True))
        interval_s = float(self.spec.firecrawl_opts.get("interval_s", 1.0))
        per_timeout = float(self.spec.firecrawl_opts.get("timeout_s", 30.0))

        if self.dry_run:
            if not existing:
                sample_texts = [
                    "Official U.S. Government work in the public domain (17 U.S.C. 105). "
                    "Federal Temporary Duty Travel Handbook. Standard lodging allowance is $160 per night for domestic "
                    "tier 1 duty stations and $240 for tier 2 high-cost stations. Conference registration fees above $750 "
                    "require prior branch chief approval unless the traveler holds an emergency mission waiver. "
                    "Travelers must complete pre-travel authorization prior to booking.",
                    "Official U.S. Government work in the public domain (17 U.S.C. 105). "
                    "Federal Telework and Leave Operations Handbook. Employees may request up to 6 telework days per "
                    "pay period in standard roles or up to 8 days in remote-eligible technical bands. Requests exceeding "
                    "24 consecutive hours of advanced annual leave require director sign-off unless covered by a statutory "
                    "medical waiver. Completion of annual telework agreement is mandatory.",
                    "Official U.S. Government work in the public domain (17 U.S.C. 105). "
                    "Federal Grant Allowability and Subaward Operations Handbook. Equipment unit acquisitions above $5,000 "
                    "and foreign travel surcharges above $1,200 require sponsor prior approval unless covered by an active "
                    "cooperative agreement expansion waiver. Institutions must complete conflict-of-interest disclosure.",
                ]
                for idx, urow in enumerate(url_rows[:max_pages]):
                    text = sample_texts[idx % len(sample_texts)]
                    lic = validate_url_for_spec(urow["url"], self.spec.license_policy)
                    validate_text_license(text, self.spec.license_policy)
                    ev = verify_affirmative_license_evidence(lic, self.spec.license_policy, text)
                    check_firewall(self.firewall, urow["url"], text)
                    sid = f"fc-{sha256_text(urow['url'])[:16]}"
                    row = {
                        "source_id": sid,
                        "url": urow["url"],
                        "final_url": urow["url"],
                        "topic": urow["topic"],
                        "license": lic,
                        "license_evidence": ev,
                        "text": text,
                        "text_sha256": sha256_text(text),
                        "raw_text_sha256": sha256_text(text),
                        "chars": len(text),
                        "scraped_at": utc_now(),
                        "provider": "firecrawl_dry_run",
                    }
                    append_jsonl(self.p_scraped, row)
                    existing[urow["url"]] = row
            write_json_atomic(self.out_dir / "receipts" / "02_firecrawl.json", {
                "mode": "dry_run", "credits_used": 0, "pages_scraped": len(existing),
            })
            return list(existing.values())

        # Prioritize diverse topics round-robin so every operational domain is represented!
        by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for urow in url_rows:
            if urow["url"] not in existing:
                by_topic[urow.get("topic", "general")].append(urow)
        ordered_pending: list[dict[str, Any]] = []
        while any(by_topic.values()):
            for t in sorted(by_topic):
                if by_topic[t]:
                    ordered_pending.append(by_topic[t].pop(0))

        needed = max(0, max_pages - len(existing))
        if needed == 0 or not ordered_pending:
            return list(existing.values())

        key = resolve_secret("FIRECRAWL_API_KEY", self.env_file)
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is missing")

        cap = int(self.spec.budget_caps["firecrawl"])
        ledger = PartnerCallLedger(self.out_dir / "calls" / "firecrawl_calls.jsonl", "firecrawl", Decimal(str(cap)), self.deadline_mono)
        cost_before = ledger.stats()["total_accounted_cost"]
        to_try = ordered_pending[: min(len(ordered_pending), max(needed * 2, needed + 25), max(0, int(cap - cost_before)))]
        reserve_credits = float(min(max(0.0, cap - cost_before), len(to_try)))
        run_id = self.budget.preflight("02-scrape", "firecrawl", reserve_credits,
                                       f"Firecrawl scraping (up to {len(to_try)} pages)")
        attempted = 0
        dropped: Counter[str] = Counter()
        if stale_resumed_dropped:
            dropped["resumed_invalid"] = stale_resumed_dropped
        halted_reason: str | None = None
        next_slot = 0.0
        try:
            for urow in to_try:
                if len(existing) >= max_pages:
                    break
                url = urow["url"]
                # Skip PDFs or binary assets that produce poor markdown or waste credits if obvious
                low_path = urllib.parse.urlsplit(url).path.lower()
                if low_path.endswith((".zip", ".xlsx", ".xls", ".docx", ".pptx", ".png", ".jpg", ".mp4")):
                    dropped["binary_ext"] += 1
                    continue
                try:
                    validate_url_for_spec(url, self.spec.license_policy)
                except LicenseViolationError:
                    dropped["url_license"] += 1
                    continue
                cid = sha256_text(json_text(["firecrawl_v2", url]))
                try:
                    cached, timeout = ledger.begin(cid, "firecrawl-v2-scrape", Decimal("1"), per_timeout)
                except (BudgetCapExceeded, DeadlineExceeded) as exc:
                    halted_reason = type(exc).__name__
                    break
                except CallUncertainError:
                    dropped["uncertain_skip"] += 1
                    continue

                if cached is not None:
                    result_obj = cached.get("reply") or {}
                else:
                    wait_s = next_slot - time.monotonic()
                    if wait_s > 0:
                        rem_before = self.deadline_mono - time.monotonic()
                        if rem_before <= wait_s:
                            ledger.mark_rejected(cid, "deadline reached before Firecrawl pace sleep")
                            halted_reason = "DeadlineExceeded"
                            break
                        time.sleep(wait_s)
                    eff_timeout = min(timeout, self.deadline_mono - time.monotonic())
                    if eff_timeout <= 0.0:
                        ledger.mark_rejected(cid, "deadline reached before Firecrawl send")
                        halted_reason = "DeadlineExceeded"
                        break
                    next_slot = time.monotonic() + interval_s
                    attempted += 1
                    try:
                        _, resp = self._http(
                            "POST", FIRECRAWL_SCRAPE_URL,
                            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                     "User-Agent": "PolicyForge-Partner-Factory/1.0"},
                            body={"url": url, "formats": ["markdown"], "onlyMainContent": False,
                                  "timeout": max(1, int(eff_timeout * 1000))},
                            timeout=eff_timeout, secret_to_scrub=key,
                        )
                    except CallRejectedError as exc:
                        if exc.status not in DEFINITIVE_UNBILLED_STATUSES:
                            ledger.mark_uncertain(cid, str(exc))
                            dropped["uncertain"] += 1
                            continue
                        ledger.mark_rejected(cid, str(exc))
                        dropped[f"http_{exc.status}"] += 1
                        if exc.status == 402:
                            halted_reason = "http_402_payment_required"
                            self._payment_stopped.set()
                            break
                        continue
                    except (CallUncertainError, DeadlineExceeded) as exc:
                        ledger.mark_uncertain(cid, str(exc))
                        dropped["uncertain"] += 1
                        continue
                    data = resp.get("data") or {}
                    meta = data.get("metadata") or {}
                    resolved_url = (
                        meta.get("finalUrl")
                        or meta.get("finalURL")
                        or meta.get("redirectedUrl")
                        or meta.get("url")
                        or meta.get("sourceURL")
                    )
                    redirect_chain = [
                        str(u) for u in (meta.get("redirects") or meta.get("redirectChain") or [])
                        if isinstance(u, str) and u.strip()
                    ]
                    raw_md = str(data.get("markdown") or "")
                    raw_html = str(data.get("html") or data.get("rawHtml") or "")
                    meta_text = _extract_metadata_text(meta)
                    result_obj = {
                        "success": bool(resp.get("success")),
                        "final_url": str(resolved_url).strip() if isinstance(resolved_url, str) and resolved_url.strip() else None,
                        "redirect_chain": redirect_chain,
                        "markdown": raw_md,
                        "html": raw_html,
                        "meta_text": meta_text,
                    }
                    ledger.finish(cid, actual_cost=Decimal("1"), reply=result_obj)

                raw_md = str(result_obj.get("markdown") or "")
                raw_html = str(result_obj.get("html") or "")
                meta_text = str(result_obj.get("meta_text") or "")
                if not result_obj.get("success") or not raw_md.strip():
                    dropped["empty"] += 1
                    continue
                final_url_raw = result_obj.get("final_url")
                if not isinstance(final_url_raw, str) or not final_url_raw.strip():
                    dropped["missing_final_url"] += 1
                    continue
                final_url = final_url_raw.strip()
                redirect_chain = [str(u) for u in (result_obj.get("redirect_chain") or []) if isinstance(u, str) and u.strip()]
                try:
                    validate_url_for_spec(url, self.spec.license_policy)
                    lic = validate_url_for_spec(final_url, self.spec.license_policy)
                    for rurl in redirect_chain:
                        validate_url_for_spec(rurl, self.spec.license_policy)
                except LicenseViolationError:
                    dropped["redirect_license"] += 1
                    continue

                # Check copyright/rights restrictions & affirmative license evidence on FULL raw content BEFORE cleanup/truncation!
                try:
                    validate_text_license(raw_md, self.spec.license_policy)
                    if raw_html:
                        validate_text_license(raw_html, self.spec.license_policy)
                    if meta_text:
                        validate_text_license(meta_text, self.spec.license_policy)
                    if self.spec.license_policy.require_affirmative_license_evidence:
                        evidence = verify_affirmative_license_evidence(
                            lic, self.spec.license_policy, raw_md, raw_html, meta_text
                        )
                    else:
                        evidence = {"license": lic, "matched_pattern": "disabled", "snippet": ""}
                except LicenseViolationError:
                    dropped["raw_text_license"] += 1
                    continue

                # Check firewall on FULL raw markdown BEFORE truncation so overlap cannot hide past max_chars!
                try:
                    check_firewall(self.firewall, url, final_url, raw_md)
                except FirewallError:
                    dropped["firewall"] += 1
                    continue

                text = strip_boilerplate(raw_md.strip()) if do_strip else raw_md.strip()
                if len(text) < min_chars:
                    dropped["too_short"] += 1
                    continue
                if len(text) > max_chars:
                    text = text[:max_chars]
                try:
                    validate_text_license(text, self.spec.license_policy)
                except LicenseViolationError:
                    dropped["text_license"] += 1
                    continue
                try:
                    check_firewall(self.firewall, final_url, text)
                except FirewallError:
                    dropped["firewall"] += 1
                    continue

                sid = f"fc-{sha256_text(final_url)[:16]}"
                row = {
                    "source_id": sid,
                    "url": url,
                    "final_url": final_url,
                    "redirect_chain": redirect_chain,
                    "topic": urow.get("topic", "general"),
                    "license": lic,
                    "license_evidence": evidence,
                    "text": text,
                    "text_sha256": sha256_text(text),
                    "raw_text_sha256": sha256_text(raw_md),
                    "chars": len(text),
                    "scraped_at": utc_now(),
                    "provider": "firecrawl",
                }
                append_jsonl(self.p_scraped, row)
                existing[url] = row
        finally:
            stats = ledger.stats()
            actual_credits = max(0.0, stats["total_accounted_cost"] - cost_before)
            self.budget.settle(run_id, "firecrawl", actual_credits,
                               f"Firecrawl scraping: {len(existing)} clean pages, {stats['completed_calls']} scrapes",
                               attempted=attempted)
            self._write_stage_receipt("02_firecrawl", {
                **stats,
                "pages_scraped": len(existing),
                "dropped": dict(dropped),
                "halted_reason": halted_reason,
                "ledger_run_id": run_id,
            }, ledger_run_id=run_id)
        return list(existing.values())

    # ------------------------------------------------------------ Stage 3: Open-weight synthesis (Mistral / Local vLLM / Baseten / OpenRouter)

    def _active_synthesis_providers(self) -> list[str]:
        syn = self.spec.synthesis_opts
        provs: list[str] = []
        for m in (*syn["drafter_models"], *syn["compiler_models"], *(syn.get("trace_models") or [])):
            p = validate_open_weight_model_spec(m).provider
            if p not in provs:
                provs.append(p)
        return provs

    def _call_synthesis_model(
        self,
        model_spec_str: str,
        prompt: str,
        call_id: str,
        ledger: PartnerCallLedger,
        api_key: str,
        *,
        max_tokens: int,
        per_call_timeout: float,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        model = validate_open_weight_model_spec(model_spec_str)
        provider = model.provider
        # Models with mandatory reasoning need room for the hidden trace plus the visible answer.
        max_tokens = max(max_tokens, model.default_max_tokens)
        payload: dict[str, Any] = {
            "model": model.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            **model.extra_payload,
        }
        if seed is not None:
            if provider == "mistral":
                payload["random_seed"] = seed
            else:
                payload["seed"] = seed

        if provider == "mistral":
            chat_url = MISTRAL_CHAT_URL
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "PolicyForge-Partner-Factory/1.0",
            }
            secret_scrub: str | None = api_key or None
        elif provider == "baseten":
            chat_url = BASETEN_CHAT_URL
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "PolicyForge-Partner-Factory/1.0",
            }
            secret_scrub = api_key or None
        elif provider == "openrouter":
            chat_url = OPENROUTER_CHAT_URL
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "PolicyForge-Partner-Factory/1.0",
            }
            # Ask OpenRouter to report its billed cost so settlement uses max(listed-rate cost, billed cost).
            payload["usage"] = {"include": True}
            secret_scrub = api_key or None
        elif provider == "own":
            if not self.local_openai_url:
                raise RuntimeError("--local-openai-url (or PF_LOCAL_OPENAI_URL) is required for local:* models")
            chat_url = _resolve_local_chat_url(self.local_openai_url)
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "PolicyForge-Partner-Factory/1.0",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            secret_scrub = api_key or None
        else:
            raise SpecError(f"unsupported synthesis provider {provider!r}")

        key_hash = sha256_text(json_text([PIPELINE_VERSION, call_id, model.spec, payload]))
        hold = Decimal("0") if provider == "own" else model.cost(len(prompt.encode("utf-8")) + 1024, max_tokens)
        cached, timeout = ledger.begin(key_hash, model.spec, hold, per_call_timeout)
        if cached is not None:
            return cached
        t0 = time.monotonic()
        resp = None
        for retry_idx in range(4):
            rem = ledger.remaining_seconds()
            if rem <= 0.0:
                ledger.mark_rejected(key_hash, "deadline reached before send")
                raise DeadlineExceeded("wall-clock deadline reached")
            try:
                _, resp = self._http(
                    "POST", chat_url,
                    headers=headers,
                    body=payload, timeout=min(timeout, rem), secret_to_scrub=secret_scrub,
                )
                break
            except CallRejectedError as exc:
                # Rule 6: Retry ONLY explicit rate-limit rejections (429/529) within deadline!
                # Ambiguous 5xx (500/502/503/504) MUST be treated as uncertain and NEVER retried.
                if exc.status in RETRYABLE_RATE_LIMIT_STATUSES and retry_idx < 3:
                    backoff = min(15.0, (2 ** retry_idx) * 2.0)
                    if ledger.remaining_seconds() > backoff:
                        time.sleep(backoff)
                        continue
                if exc.status not in DEFINITIVE_UNBILLED_STATUSES:
                    ledger.mark_uncertain(key_hash, str(exc))
                    raise CallUncertainError(
                        f"Rule 6: ambiguous {provider} HTTP {exc.status}; replay refused"
                    ) from None
                ledger.mark_rejected(key_hash, str(exc))
                raise
            except (CallUncertainError, DeadlineExceeded) as exc:
                ledger.mark_uncertain(key_hash, str(exc))
                raise
        assert resp is not None
        try:
            choice = resp["choices"][0]
            reply = extract_chat_message_text(choice["message"])
            usage = resp.get("usage") if provider == "own" else resp["usage"]
            if isinstance(usage, dict):
                in_tok = int(usage.get("prompt_tokens", 0) if provider == "own" else usage["prompt_tokens"])
                out_tok = int(usage.get("completion_tokens", 0) if provider == "own" else usage["completion_tokens"])
                cached_tok = min(in_tok, int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))
            elif provider == "own":
                in_tok = out_tok = cached_tok = 0
            else:
                raise KeyError("usage")
            cost = Decimal("0") if provider == "own" else model.cost(in_tok, out_tok, cached_tok)
            if provider == "openrouter" and isinstance(usage, dict) and usage.get("cost") is not None:
                reported = Decimal(str(usage["cost"]))
                if not reported.is_finite() or reported < 0:
                    raise ValueError("invalid reported cost")
                cost = max(cost, reported)
            served = resp.get("model")
            if provider == "openrouter" and isinstance(served, str) and served.split(":", 1)[0] != model.model_id.split(":", 1)[0]:
                raise ValueError(f"OpenRouter served unexpected model {served!r}")
        except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
            ledger.mark_uncertain(key_hash, "unparseable chat response")
            raise CallUncertainError(f"{provider} returned unaccountable response; replay refused") from None
        return ledger.finish(
            key_hash,
            actual_cost=cost,
            reply=reply,
            meta={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cached_tokens": cached_tok,
                "finish_reason": choice.get("finish_reason"),
                "latency_s": round(time.monotonic() - t0, 3),
            },
        )

    def _call_baseten(
        self,
        model_spec_str: str,
        prompt: str,
        call_id: str,
        ledger: PartnerCallLedger,
        api_key: str,
        *,
        max_tokens: int,
        per_call_timeout: float,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        return self._call_synthesis_model(
            model_spec_str, prompt, call_id, ledger, api_key,
            max_tokens=max_tokens, per_call_timeout=per_call_timeout,
            temperature=temperature, seed=seed,
        )

    def _dry_run_synthesize(self, scraped: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = read_jsonl_safe(self.p_synthesized)
        if rows:
            return rows
        drafter = self.spec.synthesis_opts["drafter_models"][0]
        comp1, comp2 = self.spec.synthesis_opts["compiler_models"][:2]
        trace_models = list(self.spec.synthesis_opts.get("trace_models") or [comp1, comp2])
        for idx, src in enumerate(scraped[:3]):
            outputs = ["ALLOW", "DENY"] if idx % 2 == 0 else ["allow", "deny"]
            allow_v, deny_v = outputs
            am_id = f"pof-{self.spec.spec_id}-{sha256_text(src['source_id'] + str(idx))[:16]}"
            schema = [
                {"name": "days", "type": "int", "description": "Duration in calendar days."},
                {"name": "completed_precheck", "type": "bool", "description": "Whether pre-authorization was completed."},
                {"name": "emergency_waiver", "type": "bool", "description": "Whether an emergency mission waiver applies."},
                {"name": "optional_lodging_usd", "type": "int",
                 "description": "Optional: nightly lodging rate in USD. May be omitted or null."},
                {"name": "office_symbol", "type": "enum",
                 "description": "Administrative office tag.", "values": ["hq", "region_a", "region_b"]},
            ]
            old_text = (
                f"Automatic approval is {deny_v} whenever completed_precheck is False (hard bar; not waivable). "
                f"Otherwise, if emergency_waiver is True, return {allow_v}. "
                f"Requests exceeding 10 days are {deny_v}. "
                f"If optional_lodging_usd is present and not null and exceeds 200, return {deny_v}; "
                f"a restriction comparing an optional field does not apply when absent or null. Otherwise return {allow_v}."
            )
            new_text = old_text.replace("exceeding 10 days", "exceeding 14 days").replace("exceeds 200", "exceeds 240")
            prog_old = (
                "def decide(case):\n"
                "    if not case['completed_precheck']:\n"
                f"        return {deny_v!r}\n"
                "    if case['emergency_waiver']:\n"
                f"        return {allow_v!r}\n"
                "    if case['days'] > 10:\n"
                f"        return {deny_v!r}\n"
                "    lodging = case.get('optional_lodging_usd')\n"
                "    if lodging is not None and lodging > 200:\n"
                f"        return {deny_v!r}\n"
                f"    return {allow_v!r}"
            )
            prog_new = prog_old.replace("> 10", "> 14").replace("> 200", "> 240")
            # Intentionally buggy rejected candidate (default-denies when optional field is missing!)
            prog_buggy = (
                "def decide(case):\n"
                "    if not case['completed_precheck']:\n"
                f"        return {deny_v!r}\n"
                "    if case['emergency_waiver']:\n"
                f"        return {allow_v!r}\n"
                "    if case['days'] > 14:\n"
                f"        return {deny_v!r}\n"
                "    if case.get('optional_lodging_usd') is None or case['optional_lodging_usd'] > 240:\n"
                f"        return {deny_v!r}\n"
                f"    return {allow_v!r}"
            )
            seeds = []
            for d in (5, 10, 11, 14, 15, 20):
                for pre in (True, False):
                    for wav in (False, True):
                        for lodg in (150, 210, 260, None):
                            c = {"days": d, "completed_precheck": pre, "emergency_waiver": wav, "office_symbol": "hq"}
                            if lodg is not None:
                                c["optional_lodging_usd"] = lodg
                            seeds.append(c)
            seeds = seeds[:24]
            old_ver = PolicyVersion(old_text, [Field(**f) for f in schema], outputs, prog_old)
            new_ver = PolicyVersion(new_text, [Field(**f) for f in schema], outputs, prog_new)

            def mk_reply(code: str) -> str:
                return (
                    "Clauses:\n"
                    "- Emergency waiver overrides denials.\n"
                    "- Missing precheck or days/lodging over threshold denies.\n"
                    "- Optional lodging restriction skipped when absent or null.\n"
                    f"```python\n{code}\n```"
                )

            trace_candidates = []
            for ver_name, ver_obj, good_code in (("old", old_ver, prog_old), ("new", new_ver, prog_new)):
                prompt_str = compiler_prompt(ver_obj.compiler_view())
                trace_candidates.append({
                    "trace_id": f"{am_id}/{ver_name}/c1", "version": ver_name, "model": comp1,
                    "prompt": prompt_str, "reply": mk_reply(good_code), "program": good_code,
                    "finish_reason": "stop", "role": "consensus_1",
                })
                trace_candidates.append({
                    "trace_id": f"{am_id}/{ver_name}/c2", "version": ver_name, "model": comp2,
                    "prompt": prompt_str, "reply": mk_reply(good_code), "program": good_code,
                    "finish_reason": "stop", "role": "consensus_2",
                })
                trace_candidates.append({
                    "trace_id": f"{am_id}/{ver_name}/t0", "version": ver_name, "model": trace_models[0],
                    "prompt": prompt_str, "reply": mk_reply(prog_buggy), "program": prog_buggy,
                    "finish_reason": "stop", "role": "trace_sample",
                })

            row = {
                "id": am_id,
                "family": f"ops_{src['topic']}_{idx}",
                "edit_kind": "relax",
                "split": self.spec.split,
                "old": PolicyVersion(old_text, [Field(**f) for f in schema], outputs, prog_old).compiler_view() | {"reference": prog_old, "schema": schema, "text": old_text},
                "new": PolicyVersion(new_text, [Field(**f) for f in schema], outputs, prog_new).compiler_view() | {"reference": prog_new, "schema": schema, "text": new_text},
                "optional_fields": ["optional_lodging_usd"],
                "distractor_fields": ["office_symbol"],
                "seed_cases": seeds,
                "compiler_programs": {"old": [prog_old, prog_old], "new": [prog_new, prog_new]},
                "trace_candidates": trace_candidates,
                "provenance": {
                    "source_id": src["source_id"],
                    "source_kind": "firecrawl",
                    "source_url": src["final_url"],
                    "fetched_at": src["scraped_at"],
                    "license": src["license"],
                    "text_sha256": src["text_sha256"],
                    "generated_with": sorted({drafter, comp1, comp2}),
                    "generator_version": PIPELINE_VERSION,
                    "spec_id": self.spec.spec_id,
                },
            }
            append_jsonl(self.p_synthesized, row)
            rows.append(row)
        for prov in self._active_synthesis_providers():
            write_json_atomic(self.out_dir / "receipts" / f"03_{prov}.json", {
                "mode": "dry_run", "provider": prov, "candidates_synthesized": len(rows), "total_accounted_cost": 0.0,
            })
        return rows

    def stage_03_synthesize(self) -> list[dict[str, Any]]:
        raw_scraped = read_jsonl_safe(self.p_scraped)
        if not raw_scraped:
            raise RuntimeError("no scraped sources found in 02_scraped.jsonl")

        # Re-validate ALL resumed scraped sources against current URL/license/digest/20-suite firewall BEFORE teacher dispatch!
        scraped: list[dict[str, Any]] = []
        resumed_source_drops: Counter[str] = Counter()
        for src in raw_scraped:
            try:
                self._validate_scraped_source(src)
                scraped.append(src)
            except (LicenseViolationError, FirewallError) as exc:
                resumed_source_drops[f"resumed_source_rejected:{type(exc).__name__}"] += 1

        if self.dry_run:
            if not scraped:
                raise RuntimeError("no valid scraped sources remained after re-validation")
            return self._dry_run_synthesize(scraped)

        existing_rows = read_jsonl_safe(self.p_synthesized)
        done_ids = {r["id"] for r in existing_rows}
        target_n = int(self.spec.synthesis_opts["target_amendments"])
        if len(existing_rows) >= target_n:
            return existing_rows
        active_providers = self._active_synthesis_providers()
        if not scraped:
            for prov in active_providers:
                self._write_stage_receipt(f"03_{prov}", {
                    "provider": prov,
                    "completed_calls": 0,
                    "uncertain_calls": 0,
                    "rejected_calls": 0,
                    "total_accounted_cost": 0.0,
                    "candidates_synthesized": len(existing_rows),
                    "drop_reasons": dict(resumed_source_drops),
                    "halted_reason": "no_valid_resumed_sources",
                })
            return existing_rows

        provider_keys: dict[str, str] = {}
        for prov in active_providers:
            if prov == "baseten":
                k = resolve_secret("BASETEN_API_KEY", self.env_file)
                if not k:
                    raise RuntimeError("BASETEN_API_KEY is missing")
                provider_keys[prov] = k
            elif prov == "mistral":
                k = resolve_secret("MISTRAL_API_KEY", self.env_file)
                if not k:
                    raise RuntimeError("MISTRAL_API_KEY is missing")
                provider_keys[prov] = k
            elif prov == "openrouter":
                k = resolve_secret("OPENROUTER_API_KEY", self.env_file)
                if not k:
                    raise RuntimeError("OPENROUTER_API_KEY is missing")
                provider_keys[prov] = k
            elif prov == "own":
                if not self.local_openai_url:
                    raise RuntimeError("--local-openai-url (or PF_LOCAL_OPENAI_URL) is required for local:* models")
                _resolve_local_chat_url(self.local_openai_url)
                provider_keys[prov] = resolve_secret("LOCAL_OPENAI_API_KEY", self.env_file) or ""
            else:
                raise SpecError(f"unsupported synthesis provider {prov!r}")

        syn = self.spec.synthesis_opts
        drafters = list(syn["drafter_models"])
        compilers = list(syn["compiler_models"])
        trace_models = list(syn.get("trace_models") or [])
        max_tokens = int(syn["max_tokens"])
        per_timeout = float(syn["per_call_timeout_s"])
        concurrency = max(1, int(syn["concurrency"]))
        base_seed = int(syn["seed"])
        style = syn["policy_style"]
        variants_per_source = int(syn["variants_per_source"])
        outputs_modes = style.get("outputs_modes") or [["ALLOW", "DENY"], ["allow", "deny"]]
        upper_ratio = float(style.get("uppercase_ratio", 0.70))

        # Build work queue cycling over scraped sources x variants
        edit_cycle = ("boundary", "relax", "tighten", "exception", "override")
        jobs: list[dict[str, Any]] = []
        # Compute how many jobs we need to attempt (allowing ~40% drop rate to comfortably exceed target_n)
        max_jobs = max(target_n * 2, len(scraped) * variants_per_source)
        for v in range(max(variants_per_source, (max_jobs // max(1, len(scraped))) + 1)):
            for idx, src in enumerate(scraped):
                am_id = f"pof-{self.spec.spec_id}-{sha256_text(json_text([src['source_id'], v]))[:16]}"
                if am_id in done_ids:
                    continue
                use_upper = ((len(jobs) % 10) / 10.0) < upper_ratio
                outputs = outputs_modes[0] if use_upper else outputs_modes[-1]
                jobs.append({
                    "am_id": am_id,
                    "source": src,
                    "variant": v,
                    "index": len(jobs),
                    "outputs": list(outputs),
                    "edit_kind_hint": edit_cycle[(idx + v) % len(edit_cycle)],
                    "drafter": drafters[(idx + v) % len(drafters)],
                    "compiler_pair": _pick_distinct_family_pair(compilers, idx + v),
                    "seed": base_seed + idx * 31 + v * 997,
                })
                if len(jobs) >= max_jobs:
                    break
            if len(jobs) >= max_jobs:
                break

        ledgers: dict[str, PartnerCallLedger] = {}
        cost_before: dict[str, float] = {}
        attempted_before: dict[str, int] = {}
        run_ids: dict[str, str] = {}
        paid_providers = [p for p in active_providers if p != "own"]
        for prov in active_providers:
            cap_usd = 0.0 if prov == "own" else float(self.spec.budget_caps[prov])
            led = PartnerCallLedger(
                self.out_dir / "calls" / f"{prov}_calls.jsonl",
                prov,
                Decimal(str(cap_usd)),
                self.deadline_mono,
            )
            st = led.stats()
            ledgers[prov] = led
            cost_before[prov] = st["total_accounted_cost"]
            attempted_before[prov] = st["completed_calls"] + st["uncertain_calls"]

        # Reserve remaining spec cap for each paid synthesis provider (release already-reserved ones if a later preflight fails)
        try:
            for prov in paid_providers:
                cap_usd = float(self.spec.budget_caps[prov])
                remaining_cap = max(0.0, cap_usd - float(ledgers[prov].current_used()))
                if remaining_cap <= 0.01:
                    if len(active_providers) == 1:
                        return existing_rows
                    raise BudgetCapExceeded(f"{prov} synthesis cap {cap_usd} exhausted")
                run_ids[prov] = self.budget.preflight(
                    "03-synth", prov, remaining_cap,
                    f"{prov} open-weight synthesis + traces ({self.spec.spec_id})",
                )
        except Exception:
            for prev_prov, prev_rid in list(run_ids.items()):
                try:
                    self.budget.settle(prev_rid, prev_prov, 0.0, "aborted before synthesis start", attempted=0)
                except Exception:  # noqa: BLE001
                    pass
            raise

        def _dispatch_model(
            model_spec_str: str,
            prompt_text: str,
            cid: str,
            *,
            call_max_tokens: int,
            temperature: float,
            seed: int | None,
        ) -> tuple[str, dict[str, Any]]:
            prov = validate_open_weight_model_spec(model_spec_str).provider
            rec = self._call_synthesis_model(
                model_spec_str,
                prompt_text,
                cid,
                ledgers[prov],
                provider_keys[prov],
                max_tokens=call_max_tokens,
                per_call_timeout=per_timeout,
                temperature=temperature,
                seed=seed,
            )
            return prov, rec

        drop_reasons: Counter[str] = Counter(resumed_source_drops)
        halted_reason: list[str | None] = [None]
        stop_event = threading.Event()
        synthesized_count = len(existing_rows)
        count_lock = threading.Lock()
        compiler_max_tokens = max(2048, min(max_tokens, 3072))
        config_rejects: Counter[str] = Counter()

        def note_config_reject(model_spec_str: str, exc: CallRejectedError) -> None:
            """Halt the stage once a model keeps returning request-config rejections (e.g. HTTP 400).

            Every job drafts with a paid call before its compilers run, so a compiler that always
            rejects would otherwise burn one paid draft per job without producing anything.
            """
            if exc.status not in CONFIG_REJECT_STATUSES:
                return
            with count_lock:
                config_rejects[model_spec_str] += 1
                if config_rejects[model_spec_str] < CONFIG_REJECT_HALT_AFTER:
                    return
                drop_reasons[f"{model_spec_str}_http_{exc.status}_config_rejected_halt"] += 1
                if halted_reason[0] is None:
                    halted_reason[0] = "model_config_rejected"
            stop_event.set()

        def process_job(job: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal synthesized_count
            if stop_event.is_set():
                return None
            with count_lock:
                if synthesized_count >= target_n:
                    stop_event.set()
                    return None
            src = job["source"]
            am_id = job["am_id"]
            # Defense-in-depth: re-verify source invariants immediately prior to drafting prompt creation
            try:
                self._validate_scraped_source(src)
            except (LicenseViolationError, FirewallError) as exc:
                with count_lock:
                    drop_reasons[f"resumed_source_rejected:{type(exc).__name__}"] += 1
                return None
            prompt = ops_drafting_prompt(
                src["text"], topic=src.get("topic", "ops"), variant=job["variant"],
                outputs=job["outputs"], edit_kind_hint=job["edit_kind_hint"], style=style,
            )
            # Draft with at most ONE counted re-ask on complete-but-invalid reply (Rule 6)
            parsed = None
            drafter_prov = validate_open_weight_model_spec(job["drafter"]).provider
            for attempt in range(2):
                if stop_event.is_set():
                    return None
                suffix = "/draft" if attempt == 0 else "/draft/reask1"
                try:
                    _, rec = _dispatch_model(
                        job["drafter"], prompt, am_id + suffix,
                        call_max_tokens=max_tokens,
                        temperature=0.2 if attempt == 0 else 0.0, seed=job["seed"] + attempt,
                    )
                except (BudgetCapExceeded, DeadlineExceeded) as exc:
                    halted_reason[0] = type(exc).__name__
                    stop_event.set()
                    return None
                except CallRejectedError as exc:
                    if exc.status == 402:
                        with count_lock:
                            drop_reasons[f"{drafter_prov}_http_402_payment_required"] += 1
                        halted_reason[0] = "http_402_payment_required"
                        self._payment_stopped.set()
                        stop_event.set()
                        return None
                    note_config_reject(job["drafter"], exc)
                    with count_lock:
                        drop_reasons["drafter_call_error"] += 1
                    return None
                except CallUncertainError:
                    with count_lock:
                        drop_reasons["drafter_call_error"] += 1
                    return None
                try:
                    parsed = parse_ops_draft(rec["reply"], expected_outputs=job["outputs"], style=style)
                    break
                except Rejected as exc:
                    if attempt == 1:
                        with count_lock:
                            drop_reasons[f"draft_invalid:{str(exc)[:40]}"] += 1
                        return None

            assert parsed is not None
            old_v: PolicyVersion = parsed["old"]
            new_v: PolicyVersion = parsed["new"]
            opt_fields: list[str] = parsed["optional_fields"]
            dist_fields: list[str] = parsed["distractor_fields"]

            # License & 20-suite strict firewall on drafted prose
            try:
                validate_text_license(old_v.text + "\n" + new_v.text, self.spec.license_policy)
                prompts = {
                    "old": compiler_prompt(old_v.compiler_view()),
                    "new": compiler_prompt(new_v.compiler_view()),
                }
                check_firewall(self.firewall, old_v.text, new_v.text, prompts["old"], prompts["new"])
            except (LicenseViolationError, FirewallError) as exc:
                with count_lock:
                    drop_reasons[f"draft_firewall_or_license:{type(exc).__name__}"] += 1
                return None

            # Blind 2-compiler consensus from 2 distinct open-weight families
            comp1, comp2 = job["compiler_pair"]
            comp_programs: dict[str, list[str]] = {"old": [], "new": []}
            trace_candidates: list[dict[str, Any]] = []
            for ver_name, ver_prompt in (("old", prompts["old"]), ("new", prompts["new"])):
                for c_idx, c_model in enumerate((comp1, comp2)):
                    if stop_event.is_set():
                        return None
                    c_prov = validate_open_weight_model_spec(c_model).provider
                    try:
                        _, c_rec = _dispatch_model(
                            c_model, ver_prompt, f"{am_id}/{ver_name}/c{c_idx}",
                            call_max_tokens=compiler_max_tokens, temperature=0.0, seed=job["seed"],
                        )
                    except (BudgetCapExceeded, DeadlineExceeded) as exc:
                        halted_reason[0] = type(exc).__name__
                        stop_event.set()
                        return None
                    except CallRejectedError as exc:
                        if exc.status == 402:
                            with count_lock:
                                drop_reasons[f"{c_prov}_http_402_payment_required"] += 1
                            halted_reason[0] = "http_402_payment_required"
                            self._payment_stopped.set()
                            stop_event.set()
                            return None
                        note_config_reject(c_model, exc)
                        with count_lock:
                            drop_reasons["compiler_call_error"] += 1
                        return None
                    except CallUncertainError:
                        with count_lock:
                            drop_reasons["compiler_call_error"] += 1
                        return None
                    c_reply = c_rec["reply"] or ""
                    hygiene_errs = validate_chosen_code_reply(c_reply)
                    prog = extract_program(c_reply)
                    if hygiene_errs or prog is None or has_while(prog):
                        with count_lock:
                            drop_reasons["compiler_hygiene_fail"] += 1
                        return None
                    try:
                        check_firewall(self.firewall, c_reply, prog)
                    except FirewallError:
                        with count_lock:
                            drop_reasons["compiler_firewall"] += 1
                        return None
                    comp_programs[ver_name].append(prog)
                    trace_candidates.append({
                        "trace_id": f"{am_id}/{ver_name}/c{c_idx}",
                        "version": ver_name,
                        "model": c_model,
                        "prompt": ver_prompt,
                        "reply": c_reply,
                        "program": prog,
                        "finish_reason": c_rec.get("finish_reason"),
                        "role": f"consensus_{c_idx + 1}",
                    })

            # Quick local smoke consensus check on seed_cases + optional omitted/null cases before spending trace tokens
            smoke_cases = list(parsed["seed_cases"])
            if opt_fields:
                for base_c in parsed["seed_cases"][:4]:
                    c_omit = dict(base_c)
                    c_omit.pop(opt_fields[0], None)
                    smoke_cases.append(c_omit)
                    c_null = dict(base_c)
                    c_null[opt_fields[0]] = None
                    smoke_cases.append(c_null)
            for ver_name, ver_obj in (("old", old_v), ("new", new_v)):
                p1, p2 = comp_programs[ver_name]
                r1 = run_rule(p1, smoke_cases, per_case_seconds=0.3, total_seconds=10.0)
                r2 = run_rule(p2, smoke_cases, per_case_seconds=0.3, total_seconds=10.0)
                if (
                    not r1.ok or not r2.ok or any(r1.case_errors) or any(r2.case_errors)
                    or any(not admissible(o, ver_obj.outputs) for o in r1.outputs)
                    or not all(exact_value(a, b) for a, b in zip(r1.outputs, r2.outputs, strict=True))
                ):
                    with count_lock:
                        drop_reasons["seed_consensus_disagree"] += 1
                    return None

            # Sample additional open-weight trace models for richer verified traces + natural SMPO negatives!
            for t_idx, t_model in enumerate(trace_models):
                if stop_event.is_set():
                    break
                t_prov = validate_open_weight_model_spec(t_model).provider
                for ver_name, ver_prompt in (("old", prompts["old"]), ("new", prompts["new"])):
                    if stop_event.is_set():
                        break
                    try:
                        _, t_rec = _dispatch_model(
                            t_model, ver_prompt, f"{am_id}/{ver_name}/t{t_idx}",
                            call_max_tokens=compiler_max_tokens,
                            temperature=0.0 if t_idx == 0 else 0.35, seed=job["seed"] + t_idx,
                        )
                    except (BudgetCapExceeded, DeadlineExceeded) as exc:
                        halted_reason[0] = type(exc).__name__
                        stop_event.set()
                        break
                    except CallRejectedError as exc:
                        if exc.status == 402:
                            with count_lock:
                                drop_reasons[f"{t_prov}_http_402_payment_required"] += 1
                            halted_reason[0] = "http_402_payment_required"
                            self._payment_stopped.set()
                            stop_event.set()
                            break
                        note_config_reject(t_model, exc)
                        continue
                    except CallUncertainError:
                        continue
                    t_reply = t_rec["reply"] or ""
                    t_prog = extract_program(t_reply)
                    if t_prog is None or validate_chosen_code_reply(t_reply) or has_while(t_prog):
                        continue
                    try:
                        check_firewall(self.firewall, t_reply, t_prog)
                    except FirewallError:
                        continue
                    trace_candidates.append({
                        "trace_id": f"{am_id}/{ver_name}/t{t_idx}",
                        "version": ver_name,
                        "model": t_model,
                        "prompt": ver_prompt,
                        "reply": t_reply,
                        "program": t_prog,
                        "finish_reason": t_rec.get("finish_reason"),
                        "role": f"trace_{t_idx}",
                    })

            family_slug = re.sub(r"[^a-z0-9_]+", "_", f"ops_{src.get('topic', 'gov')}_{am_id[-6:]}".lower()).strip("_")
            row = {
                "id": am_id,
                "family": family_slug,
                "edit_kind": parsed["edit_kind"],
                "split": self.spec.split,
                "old": {
                    "text": old_v.text,
                    "schema": [
                        {k: v for k, v in vars(f).items()} for f in old_v.schema
                    ],
                    "outputs": list(old_v.outputs),
                    "reference": comp_programs["old"][0],
                },
                "new": {
                    "text": new_v.text,
                    "schema": [
                        {k: v for k, v in vars(f).items()} for f in new_v.schema
                    ],
                    "outputs": list(new_v.outputs),
                    "reference": comp_programs["new"][0],
                },
                "optional_fields": opt_fields,
                "distractor_fields": dist_fields,
                "seed_cases": parsed["seed_cases"],
                "compiler_programs": comp_programs,
                "trace_candidates": trace_candidates,
                "provenance": {
                    "source_id": src["source_id"],
                    "source_kind": "firecrawl",
                    "source_url": src["final_url"],
                    "fetched_at": src["scraped_at"],
                    "license": src["license"],
                    "text_sha256": src["text_sha256"],
                    "generated_with": sorted({job["drafter"], comp1, comp2}),
                    "generator_version": PIPELINE_VERSION,
                    "spec_id": self.spec.spec_id,
                },
            }
            with count_lock:
                append_jsonl(self.p_synthesized, row)
                synthesized_count += 1
                if synthesized_count >= target_n:
                    stop_event.set()
            return row

        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                in_flight = set()
                job_iter = iter(jobs)
                while not stop_event.is_set():
                    rem_loop = self.deadline_mono - time.monotonic()
                    if rem_loop <= 0.0:
                        halted_reason[0] = "DeadlineExceeded"
                        stop_event.set()
                        break
                    while len(in_flight) < concurrency and not stop_event.is_set():
                        try:
                            j = next(job_iter)
                        except StopIteration:
                            break
                        in_flight.add(pool.submit(process_job, j))
                    if not in_flight:
                        break
                    done, in_flight = wait(
                        in_flight,
                        timeout=max(0.01, self.deadline_mono - time.monotonic()),
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        fut.result()
                    if not done and self.deadline_mono <= time.monotonic():
                        halted_reason[0] = "DeadlineExceeded"
                        stop_event.set()
                        break
                for fut in list(in_flight):
                    fut.cancel()
                if in_flight:
                    wait(in_flight, timeout=max(0.1, min(5.0, max(0.0, self.deadline_mono - time.monotonic()) + 0.5)))
                for fut in in_flight:
                    if fut.done() and not fut.cancelled():
                        fut.result()
        finally:
            for prov in active_providers:
                stats = ledgers[prov].stats()
                attempted_now = (stats["completed_calls"] + stats["uncertain_calls"]) - attempted_before[prov]
                actual_delta = max(0.0, stats["total_accounted_cost"] - cost_before[prov])
                rid = run_ids.get(prov)
                if prov != "own" and rid is not None:
                    self.budget.settle(
                        rid, prov, actual_delta,
                        f"{prov} synthesis: {synthesized_count} candidates, {stats['completed_calls']} calls",
                        attempted=max(0, attempted_now),
                    )
                self._write_stage_receipt(f"03_{prov}", {
                    **stats,
                    "candidates_synthesized": synthesized_count,
                    "drop_reasons": dict(drop_reasons),
                    "halted_reason": halted_reason[0],
                    "ledger_run_id": rid,
                }, ledger_run_id=rid)
        return read_jsonl_safe(self.p_synthesized)

    # ------------------------------------------------------------ Stage 4: Daytona C1 + fuzz + mutant-kill

    def stage_04_verify_daytona(self) -> list[dict[str, Any]]:
        synth_rows = read_jsonl_safe(self.p_synthesized)
        if not synth_rows:
            raise RuntimeError("no synthesized candidates found in 03_synthesized.jsonl")
        existing = {r["id"]: r for r in read_jsonl_safe(self.p_verified) if r.get("id")}
        rejected_path = self.out_dir / "receipts" / "04_daytona_rejected.jsonl"
        already_rejected = {r["id"] for r in read_jsonl_safe(rejected_path) if r.get("id")}
        pending = [r for r in synth_rows if r["id"] not in existing and r["id"] not in already_rejected]

        vopts = self.spec.verification_opts
        use_local = self.dry_run or self.local_verify_only
        backend = "local" if use_local else str(vopts["backend"])
        cap_usd = float(self.spec.budget_caps["daytona"])
        daytona_ledger_path = self.out_dir / "calls" / "daytona_dispatches.jsonl"
        daytona_ledger = DaytonaDispatchLedger(daytona_ledger_path, Decimal(str(cap_usd))) if backend == "daytona" else None

        # Always reconcile prior outstanding Daytona sandboxes BEFORE any early return on resume!
        if backend == "daytona" and daytona_ledger is not None and daytona_ledger.outstanding_sandboxes():
            run_verification_jobs(
                [],
                backend="daytona",
                sandboxes=1,
                sandbox_timeout_s=float(vopts["sandbox_timeout_s"]),
                deadline_mono=self.deadline_mono,
                cleanup_window_s=DAYTONA_CLEANUP_WINDOW_S,
                dispatch_ledger_path=daytona_ledger_path,
                dispatch_limit_usd=Decimal(str(cap_usd)),
                daytona_python=self.daytona_python,
                env_file=self.env_file,
                local_allowed=False,
            )

        if not pending:
            return list(existing.values())

        style = self.spec.synthesis_opts["policy_style"]
        probe_n = int(vopts["probe_cases"])
        mutant_limit = int(vopts["mutant_limit"])
        min_kill = float(vopts["min_mutant_kill_rate"])
        min_changed = int(vopts["min_changed_witnesses"])
        min_unchanged = int(vopts["min_unchanged_witnesses"])
        inv_n = int(vopts["invariance_checks"])
        allow_min = float(style["allow_rate_min"])
        allow_max = float(style["allow_rate_max"])

        # Build verification plans for all pending candidates
        plans: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for idx, row in enumerate(pending):
            schema = [Field(**f) for f in row["old"]["schema"]]
            opt_fields = list(row.get("optional_fields") or [])
            dist_fields = list(row.get("distractor_fields") or [])
            seed_val = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16)
            case_bundle = generate_ops_cases(
                schema, row["seed_cases"], (row["old"]["text"], row["new"]["text"]),
                opt_fields, dist_fields, seed=seed_val, probe_count=probe_n, invariance_count=inv_n,
            )
            old_p1, old_p2 = row["compiler_programs"]["old"][:2]
            new_p1, new_p2 = row["compiler_programs"]["new"][:2]
            old_muts = generate_ast_mutants(old_p1, row["old"]["outputs"], limit=mutant_limit, seed=seed_val)
            new_muts = generate_ast_mutants(new_p1, row["new"]["outputs"], limit=mutant_limit, seed=seed_val + 1)

            programs: dict[str, str] = {
                "old_c1": old_p1, "old_c2": old_p2,
                "new_c1": new_p1, "new_c2": new_p2,
            }
            runs: list[list[Any]] = [
                ["old_c1", "probe", False], ["old_c1", "probe", True], ["old_c2", "probe", False],
                ["new_c1", "probe", False], ["new_c1", "probe", True], ["new_c2", "probe", False],
            ]
            case_sets: dict[str, list[dict[str, Any]]] = {"probe": case_bundle["cases"]}
            if case_bundle["invariance_base"]:
                case_sets["inv_base"] = case_bundle["invariance_base"]
                case_sets["inv_pert"] = case_bundle["invariance_perturbed"]
                runs.extend([
                    ["old_c1", "inv_base", False], ["old_c1", "inv_pert", False],
                    ["new_c1", "inv_base", False], ["new_c1", "inv_pert", False],
                ])
            for m_idx, m_src in enumerate(old_muts):
                pid = f"old_m{m_idx}"
                programs[pid] = m_src
                runs.append([pid, "probe", False])
            for m_idx, m_src in enumerate(new_muts):
                pid = f"new_m{m_idx}"
                programs[pid] = m_src
                runs.append([pid, "probe", False])

            trace_map: dict[str, dict[str, Any]] = {}
            for t_idx, tc in enumerate(row.get("trace_candidates") or []):
                pid = f"tr_{t_idx}"
                programs[pid] = tc["program"]
                trace_map[pid] = tc
                runs.append([pid, "probe", False])
                runs.append([pid, "probe", True])
                if "inv_base" in case_sets:
                    runs.append([pid, "inv_base", False])
                    runs.append([pid, "inv_pert", False])

            job = {"id": row["id"], "case_sets": case_sets, "programs": programs, "runs": runs}
            meta = {
                "case_bundle": case_bundle,
                "old_mutants": [f"old_m{i}" for i in range(len(old_muts))],
                "new_mutants": [f"new_m{i}" for i in range(len(new_muts))],
                "trace_map": trace_map,
            }
            plans.append((row, job, meta))

        skipped_uncertain_ids: list[str] = []
        if daytona_ledger is not None:
            uncertain_ids = daytona_ledger.uncertain_job_ids()
            if uncertain_ids:
                skipped_uncertain_ids = [r["id"] for r in pending if r["id"] in uncertain_ids]
                pending = [r for r in pending if r["id"] not in uncertain_ids]
            if not pending:
                return list(existing.values())

        # Re-filter plans to match non-uncertain pending rows
        pending_ids = {r["id"] for r in pending}
        plans = [p for p in plans if p[0]["id"] in pending_ids]

        remaining_cap = max(0.0, cap_usd - float(daytona_ledger.current_used())) if daytona_ledger is not None else cap_usd
        reserve_usd = 0.0 if backend == "local" else min(remaining_cap, max(0.50, min(2.0, cap_usd)))
        if backend == "daytona" and reserve_usd <= 0.0:
            raise BudgetCapExceeded(f"daytona budget cap {cap_usd} exhausted")
        run_id = self.budget.preflight("04-verify", "daytona", reserve_usd,
                                       f"Daytona C1 verification ({len(plans)} amendments)")
        receipt: dict[str, Any] = {}
        raw_results: list[dict[str, Any]] = []
        attempted = 0
        run_succeeded = False
        run_error: str | None = None
        claimed_dispatch_ids: list[str] = []
        try:
            job_list = [j for _, j, _ in plans]
            chunk_dispatch_ids: list[str] | None = None
            preclaimed = False
            if backend == "daytona" and daytona_ledger is not None:
                chunks = _chunk_jobs(job_list, int(vopts["sandboxes"]))
                per_chunk_hold = Decimal(str(round(reserve_usd / max(1, len(chunks)), 6)))
                chunk_dispatch_ids = []
                for idx_c, ch in enumerate(chunks):
                    did = f"dt-{sha256_text(json_text([run_id, idx_c, [j['id'] for j in ch]]))[:16]}"
                    daytona_ledger.claim_dispatch(did, [j["id"] for j in ch], per_chunk_hold)
                    chunk_dispatch_ids.append(did)
                    claimed_dispatch_ids.append(did)
                preclaimed = True
                attempted = len(claimed_dispatch_ids)
            raw_results, receipt = run_verification_jobs(
                job_list,
                backend=backend,
                sandboxes=int(vopts["sandboxes"]),
                sandbox_timeout_s=float(vopts["sandbox_timeout_s"]),
                deadline_mono=self.deadline_mono,
                cleanup_window_s=DAYTONA_CLEANUP_WINDOW_S,
                dispatch_ledger_path=daytona_ledger_path if backend == "daytona" else None,
                dispatch_limit_usd=Decimal(str(cap_usd)),
                chunk_dispatch_ids=chunk_dispatch_ids,
                preclaimed=preclaimed,
                daytona_python=self.daytona_python,
                env_file=self.env_file,
                local_allowed=use_local,
            )
            run_succeeded = (
                not receipt.get("uncertain")
                and int(receipt.get("failed_workers", 0)) == 0
                and int(receipt.get("lingering_sandboxes_after_cleanup", 0)) == 0
            )
        except Exception as exc:  # noqa: BLE001
            run_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            if daytona_ledger is not None:
                for did in claimed_dispatch_ids:
                    rec_d = daytona_ledger.dispatches.get(did) or {}
                    if rec_d.get("status") != "completed":
                        daytona_ledger.mark_uncertain(did, run_error)
            raise
        finally:
            est_usd = float(receipt.get("est_cost_usd_upper_bound", 0.0))
            if backend == "daytona" and attempted > 0:
                if not run_succeeded or run_error is not None:
                    # Conservative settlement: NEVER settle $0 after an uncertain/failed Daytona dispatch!
                    actual_usd = max(est_usd, reserve_usd)
                elif est_usd > 0 or int(receipt.get("sandboxes_created", 0)) > 0:
                    actual_usd = max(est_usd, 0.01)
                else:
                    actual_usd = 0.0
            else:
                actual_usd = 0.0
            self.budget.settle(run_id, "daytona", actual_usd,
                               f"Daytona C1 verification: {len(plans)} jobs, {receipt.get('total_executions', 0)} execs"
                               + (f" [uncertain: {run_error or 'partial_failure'}]" if not run_succeeded and backend == "daytona" else ""),
                               attempted=attempted)
            if run_error is not None:
                self._write_stage_receipt("04_daytona", {
                    **receipt,
                    "backend": backend,
                    "ledger_run_id": run_id,
                    "settled_usd": actual_usd,
                    "uncertain": True,
                    "error": run_error,
                    "dispatch_ids": claimed_dispatch_ids,
                    "skipped_uncertain_jobs": skipped_uncertain_ids,
                    "candidates_checked": len(plans),
                    "candidates_passed": 0,
                    "total_verified_rows": len(existing),
                    "at": utc_now(),
                }, ledger_run_id=run_id)

        by_id = {r["id"]: r["results"] for r in raw_results}
        passed_count = 0
        fail_reasons: Counter[str] = Counter()

        for row, job, meta in plans:
            res = by_id.get(row["id"])
            if not res:
                fail_reasons["missing_worker_result"] += 1
                append_jsonl(rejected_path, {"id": row["id"], "reason": "missing_worker_result", "at": utc_now()})
                continue
            cases = meta["case_bundle"]["cases"]
            bkeys = meta["case_bundle"]["boundary_keys"]
            opt_fields = list(row.get("optional_fields") or [])
            old_outs_vocab = row["old"]["outputs"]
            new_outs_vocab = row["new"]["outputs"]

            # 1. Verify old_c1 == old_c2, forward == reverse, admissible, zero errors
            ok_refs = True
            ref_outputs: dict[str, list[Any]] = {}
            for side, vocab in (("old", old_outs_vocab), ("new", new_outs_vocab)):
                fwd = res.get(f"{side}_c1|probe|0")
                rev = res.get(f"{side}_c1|probe|1")
                c2 = res.get(f"{side}_c2|probe|0")
                if not fwd or not rev or not c2 or fwd.get("error") or rev.get("error") or c2.get("error"):
                    fail_reasons[f"{side}_c1_error"] += 1
                    ok_refs = False
                    break
                if any(fwd["case_errors"]) or any(rev["case_errors"]) or any(c2["case_errors"]):
                    fail_reasons[f"{side}_case_error"] += 1
                    ok_refs = False
                    break
                if any(not admissible(o, vocab) for o in fwd["outputs"]):
                    fail_reasons[f"{side}_inadmissible"] += 1
                    ok_refs = False
                    break
                if not all(exact_value(a, b) for a, b in zip(fwd["outputs"], rev["outputs"], strict=True)):
                    fail_reasons[f"{side}_order_dependent"] += 1
                    ok_refs = False
                    break
                if not all(exact_value(a, b) for a, b in zip(fwd["outputs"], c2["outputs"], strict=True)):
                    fail_reasons[f"{side}_compilers_disagree"] += 1
                    ok_refs = False
                    break
                # Distractor invariance check
                if "inv_base" in job["case_sets"]:
                    ib = res.get(f"{side}_c1|inv_base|0")
                    ip = res.get(f"{side}_c1|inv_pert|0")
                    if (
                        not ib or not ip or ib.get("error") or ip.get("error")
                        or any(ib["case_errors"]) or any(ip["case_errors"])
                        or not all(exact_value(a, b) for a, b in zip(ib["outputs"], ip["outputs"], strict=True))
                    ):
                        fail_reasons[f"{side}_distractor_invariance_fail"] += 1
                        ok_refs = False
                        break
                ref_outputs[side] = fwd["outputs"]
            if not ok_refs:
                append_jsonl(rejected_path, {"id": row["id"], "reason": "ref_consensus_or_invariance_fail", "at": utc_now()})
                continue

            # 2. Compute per-case mutant-kill map from Daytona execution, then select balanced witness pairs
            mutant_kills_by_case: list[set[str]] = [set() for _ in range(len(cases))]
            for side, m_pids, vocab in (("old", meta["old_mutants"], old_outs_vocab),
                                        ("new", meta["new_mutants"], new_outs_vocab)):
                base_out = ref_outputs[side]
                for pid in m_pids:
                    got = res.get(f"{pid}|probe|0")
                    if got is None or got.get("error"):
                        for i in range(len(cases)):
                            mutant_kills_by_case[i].add(pid)
                        continue
                    errs = got.get("case_errors") or [None] * len(cases)
                    outs = got.get("outputs") or [None] * len(cases)
                    for i in range(len(cases)):
                        if errs[i] or not admissible(outs[i], vocab) or not exact_value(outs[i], base_out[i]):
                            mutant_kills_by_case[i].add(pid)

            try:
                pairs, balance_stats = select_balanced_pairs(
                    cases, bkeys, ref_outputs["old"], ref_outputs["new"],
                    optional_fields=opt_fields,
                    mutant_kills_by_case=mutant_kills_by_case,
                    min_changed=min_changed, min_unchanged=min_unchanged,
                    allow_min=allow_min, allow_max=allow_max,
                )
            except Rejected as exc:
                reason = f"witness_balance:{str(exc)[:40]}"
                fail_reasons[reason] += 1
                append_jsonl(rejected_path, {"id": row["id"], "reason": reason, "at": utc_now()})
                continue

            # 3. Mutant-kill check on non-equivalent mutants
            witness_keys = {json_text(p.changed) for p in pairs} | {json_text(p.unchanged) for p in pairs}
            witness_indices = [i for i, c in enumerate(cases) if json_text(c) in witness_keys]
            mut_stats: dict[str, Any] = {}
            mut_ok = True
            for side, m_pids, vocab in (("old", meta["old_mutants"], old_outs_vocab),
                                        ("new", meta["new_mutants"], new_outs_vocab)):
                base_out = ref_outputs[side]
                killed_probe = 0
                killed_witness = 0
                for pid in m_pids:
                    got = res.get(f"{pid}|probe|0")
                    if got is None or got.get("error") or any(got.get("case_errors") or []):
                        killed_probe += 1
                        killed_witness += 1
                        continue
                    diff_p = any(
                        not admissible(a, vocab) or not exact_value(a, b)
                        for a, b in zip(got["outputs"], base_out, strict=True)
                    )
                    diff_w = any(
                        not admissible(got["outputs"][i], vocab) or not exact_value(got["outputs"][i], base_out[i])
                        for i in witness_indices
                    )
                    if diff_p:
                        killed_probe += 1
                    if diff_w:
                        killed_witness += 1
                kill_rate = round(killed_witness / killed_probe, 4) if killed_probe else 1.0
                mut_stats[side] = {
                    "mutants_total": len(m_pids),
                    "non_equivalent": killed_probe,
                    "killed_by_witnesses": killed_witness,
                    "kill_rate": kill_rate,
                }
                if killed_probe > 0 and kill_rate < min_kill:
                    mut_ok = False
            if not mut_ok:
                fail_reasons["low_mutant_kill_rate"] += 1
                append_jsonl(rejected_path, {"id": row["id"], "reason": "low_mutant_kill_rate", "at": utc_now()})
                continue

            # 4. Classify every trace candidate from Daytona execution
            verified_traces: list[dict[str, Any]] = []
            wrong_traces: list[dict[str, Any]] = []
            changed_idx = {i for i, (o, n) in enumerate(zip(ref_outputs["old"], ref_outputs["new"])) if not same_output(o, n)}
            for pid, tc in meta["trace_map"].items():
                side = tc["version"]
                vocab = old_outs_vocab if side == "old" else new_outs_vocab
                base_out = ref_outputs[side]
                fwd = res.get(f"{pid}|probe|0")
                rev = res.get(f"{pid}|probe|1")
                category = "passed"
                counterexamples: list[dict[str, Any]] = []
                if not fwd or not rev or fwd.get("error") or rev.get("error") or any(fwd["case_errors"]) or any(rev["case_errors"]):
                    # Check if failure happened specifically on an optional-missing case
                    opt_crash = False
                    if fwd and fwd.get("case_errors"):
                        for i, err in enumerate(fwd["case_errors"]):
                            if err and any(cases[i].get(f) is None for f in opt_fields):
                                opt_crash = True
                                counterexamples.append({"case": cases[i], "expected": base_out[i], "got_error": err})
                                break
                    category = "optional_missing_crash" if opt_crash else "runtime_error"
                elif any(not admissible(o, vocab) for o in fwd["outputs"]):
                    category = "inadmissible_output"
                elif not all(exact_value(a, b) for a, b in zip(fwd["outputs"], rev["outputs"], strict=True)):
                    category = "order_dependent"
                else:
                    bad_ch = [i for i in changed_idx if not exact_value(fwd["outputs"][i], base_out[i])]
                    bad_un = [i for i in range(len(cases)) if i not in changed_idx and not exact_value(fwd["outputs"][i], base_out[i])]
                    if bad_ch or bad_un:
                        if bad_ch and bad_un:
                            category = "wrong_both"
                        elif bad_ch:
                            category = "wrong_changed_only"
                        else:
                            category = "wrong_unchanged_only"
                        for i in (bad_ch + bad_un)[:3]:
                            counterexamples.append({"case": cases[i], "expected": base_out[i], "got": fwd["outputs"][i]})
                    elif "inv_base" in job["case_sets"]:
                        ib = res.get(f"{pid}|inv_base|0")
                        ip = res.get(f"{pid}|inv_pert|0")
                        if (
                            not ib or not ip or ib.get("error") or ip.get("error")
                            or not all(exact_value(a, b) for a, b in zip(ib["outputs"], ip["outputs"], strict=True))
                        ):
                            category = "distractor_invariance_fail"

                trace_rec = {
                    **tc,
                    "amendment_id": row["id"],
                    "edit_kind": row["edit_kind"],
                    "passed": category == "passed",
                    "category": category,
                    "n_cases": len(cases),
                    "clause_preface_ok": clause_preface_ok(tc["reply"]),
                    "hygiene_violations": validate_chosen_code_reply(tc["reply"]),
                    "counterexamples": counterexamples,
                    "allow_rate": round(allow_rate(base_out), 4),
                    "witness_allow_rate": balance_stats[f"witness_{side}_allow_rate"],
                    "verified_backend": backend,
                }
                if trace_rec["passed"] and not trace_rec["hygiene_violations"] and trace_rec["clause_preface_ok"]:
                    verified_traces.append(trace_rec)
                elif not trace_rec["passed"] and not trace_rec["hygiene_violations"]:
                    wrong_traces.append(trace_rec)

            if not verified_traces:
                fail_reasons["no_verified_traces"] += 1
                continue

            verified_row = {
                **row,
                "pairs": [{"changed": p.changed, "unchanged": p.unchanged, "stratum": p.stratum} for p in pairs],
                "verification": {
                    "backend": backend,
                    "daytona_ledger_run_id": run_id,
                    "sandbox_ids": receipt.get("sandbox_ids", []),
                    "dispatch_ids": receipt.get("dispatch_ids", claimed_dispatch_ids),
                    "n_probe_cases": len(cases),
                    "n_invariance_pairs": len(meta["case_bundle"]["invariance_base"]),
                    "n_optional_missing_cases": sum(1 for c in cases if any(c.get(f) is None for f in opt_fields)),
                    "balance": balance_stats,
                    "mutation": mut_stats,
                    "verified_at": utc_now(),
                },
                "verified_traces": verified_traces,
                "wrong_traces": wrong_traces,
            }
            append_jsonl(self.p_verified, verified_row)
            existing[row["id"]] = verified_row
            passed_count += 1

        daytona_receipt_full = {
            **receipt,
            "ledger_run_id": run_id,
            "settled_usd": actual_usd,
            "skipped_uncertain_jobs": skipped_uncertain_ids,
            "candidates_checked": len(plans),
            "candidates_passed": passed_count,
            "total_verified_rows": len(existing),
            "fail_reasons": dict(fail_reasons),
            "at": utc_now(),
        }
        self._write_stage_receipt("04_daytona", daytona_receipt_full, ledger_run_id=run_id)
        return list(existing.values())

    # ------------------------------------------------------------ Stage 5: White Circle inline screening

    def _valid_wc_checkpoint_row(self, row: dict[str, Any]) -> bool:
        wc = row.get("wc_screening")
        if not isinstance(wc, dict):
            return False
        mode = wc.get("mode")
        if mode in {"dry_run", "disabled"}:
            return self.dry_run or not bool(self.spec.curation_opts.get("enabled", True))
        if wc.get("amendment_status") not in {"passed", "flagged"}:
            return False
        expected = {p["name"] for p in WC_CURATION_POLICIES}
        verdicts = wc.get("amendment_policy_verdicts") or wc.get("policy_verdicts")
        if not isinstance(verdicts, dict) or set(verdicts.keys()) != expected:
            return False
        if not all(type(v) is bool for v in verdicts.values()):
            return False
        chunks = wc.get("amendment_chunks_screened", wc.get("chunks_screened"))
        if not isinstance(chunks, int) or chunks < 1:
            return False
        return True

    def _valid_qa_checkpoint_row(self, row: dict[str, Any]) -> bool:
        qa = row.get("openai_qa")
        if not isinstance(qa, dict):
            return False
        mode = qa.get("mode")
        if mode in {"dry_run", "disabled"}:
            return self.dry_run or not bool(self.spec.qa_opts.get("enabled", True))
        if qa.get("schema_valid") is not True:
            return False
        for k in ("ambiguous", "missing_exception", "optional_semantics_clear", "default_deny_risk"):
            if type(qa.get(k)) is not bool:
                return False
        return True

    def stage_05_screen_whitecircle(self) -> list[dict[str, Any]]:
        verified_rows = read_jsonl_safe(self.p_verified)
        if not verified_rows:
            raise RuntimeError("no verified rows found in 04_daytona_verified.jsonl")
        existing = {
            r["id"]: r for r in read_jsonl_safe(self.p_wc)
            if r.get("id") and self._valid_wc_checkpoint_row(r)
        }
        pending = [r for r in verified_rows if r["id"] not in existing]
        if not pending:
            return list(existing.values())

        cur = self.spec.curation_opts
        if self.dry_run or not cur.get("enabled", True):
            for row in pending:
                screened = {
                    **row,
                    "wc_screening": {
                        "mode": "dry_run" if self.dry_run else "disabled",
                        "amendment_status": "passed",
                        "event_ids": [],
                        "triggered_policies": [],
                        "traces_screened": len(row.get("verified_traces") or []),
                        "traces_passed": len(row.get("verified_traces") or []),
                    },
                }
                append_jsonl(self.p_wc, screened)
                existing[row["id"]] = screened
            write_json_atomic(self.out_dir / "receipts" / "05_whitecircle.json", {
                "mode": "dry_run" if self.dry_run else "disabled",
                "rows_screened": len(pending), "rows_passed": len(pending), "rows_flagged": 0, "measured_usd": 0.0,
            })
            return list(existing.values())

        api_key = resolve_secret("WHITECIRCLE_API_KEY", self.env_file)
        if not api_key:
            raise RuntimeError("WHITECIRCLE_API_KEY is missing")
        wc_timeout = float(cur.get("timeout_s", 20.0))
        screener = WhiteCircleScreener(
            api_key,
            region=str(cur.get("region", "us")),
            timeout=wc_timeout,
            max_rps=float(cur.get("max_rps", 3.2)),
            http_fn=self._http,
        )
        cap_usd = float(self.spec.budget_caps["whitecircle"])
        wc_ledger = PartnerCallLedger(
            self.out_dir / "calls" / "whitecircle_calls.jsonl",
            "whitecircle",
            Decimal(str(cap_usd)),
            self.deadline_mono,
        )
        remaining_cap = max(0.0, cap_usd - float(wc_ledger.current_used()))
        reserve_usd = min(remaining_cap, min(cap_usd, 1.50))
        if reserve_usd <= 0.0 and cap_usd > 0.0:
            raise BudgetCapExceeded(f"whitecircle budget cap {cap_usd} exhausted")
        run_id = self.budget.preflight("05-wc", "whitecircle", reserve_usd,
                                       f"White Circle inline curation ({len(pending)} amendments)")
        usage_before = None
        usage_after = None
        measured_usd: float | None = None
        env_id = None
        total_events = 0
        dispatched_live_events = 0
        cached_events = 0
        passed_events = 0
        flagged_events = 0
        uncertain_events = 0
        uncertain_live_events = 0
        sample_event_ids: list[str] = []
        policy_hits: Counter[str] = Counter()
        screen_traces = bool(cur.get("screen_traces", True))
        expected_policy_names = sorted(p["name"] for p in WC_CURATION_POLICIES)
        expected_policy_set = set(expected_policy_names)
        halted_reason: list[str | None] = [None]
        stop_event = threading.Event()
        lock = threading.Lock()

        def _valid_cached_wc_reply(reply: Any) -> bool:
            if not isinstance(reply, dict):
                return False
            if reply.get("status") not in {"passed", "flagged"}:
                return False
            verdicts = reply.get("policy_verdicts")
            if not isinstance(verdicts, dict):
                return False
            if set(verdicts.keys()) != expected_policy_set:
                return False
            return all(type(v) is bool for v in verdicts.values())

        def _screen_text_chunked(
            text: str,
            *,
            kind: str,
            row_id: str,
            item_id: str,
        ) -> dict[str, Any]:
            """Screen full content (chunked with overlap if oversize); persist durable per-chunk claims before dispatch."""
            nonlocal total_events, dispatched_live_events, cached_events, passed_events, flagged_events
            nonlocal uncertain_events, uncertain_live_events

            chunks = split_wc_chunks(text, max_chars=WC_MAX_CONTENT_CHARS, overlap=WC_CHUNK_OVERLAP_CHARS, max_chunks=WC_MAX_CHUNKS)
            if chunks is None:
                with lock:
                    total_events += 1
                    uncertain_events += 1
                return {
                    "status": "uncertain",
                    "flagged": False,
                    "triggered_policies": [],
                    "policy_verdicts": {},
                    "event_ids": [],
                    "event_id": None,
                    "chunks_screened": 0,
                    "error": f"oversize_exceeds_max_chunks:{len(text)}",
                }

            all_event_ids: list[str] = []
            agg_triggered: set[str] = set()
            chunk_verdicts: list[dict[str, bool]] = []
            n_chunks = len(chunks)

            for c_idx, chunk in enumerate(chunks):
                if stop_event.is_set():
                    return {
                        "status": "uncertain",
                        "flagged": False,
                        "triggered_policies": sorted(agg_triggered),
                        "policy_verdicts": {},
                        "event_ids": all_event_ids,
                        "event_id": all_event_ids[0] if all_event_ids else None,
                        "chunks_screened": c_idx,
                        "error": halted_reason[0] or "stopped",
                    }
                claim_id = sha256_text(json_text([
                    PIPELINE_VERSION, "wc_event", kind, row_id, item_id, c_idx, n_chunks,
                    sha256_text(chunk), expected_policy_names,
                ]))
                stable_wc_run_id = f"pof-{self.spec.spec_id}-wc-{claim_id[:16]}"
                try:
                    cached, call_timeout = wc_ledger.begin(
                        claim_id, "whitecircle:inline", WC_CONSERVATIVE_USD_PER_EVENT, wc_timeout,
                    )
                except (BudgetCapExceeded, DeadlineExceeded) as exc:
                    halted_reason[0] = type(exc).__name__
                    stop_event.set()
                    return {
                        "status": "uncertain",
                        "flagged": False,
                        "triggered_policies": sorted(agg_triggered),
                        "policy_verdicts": {},
                        "event_ids": all_event_ids,
                        "event_id": all_event_ids[0] if all_event_ids else None,
                        "chunks_screened": c_idx,
                        "error": str(exc)[:180],
                    }
                except CallUncertainError as exc:
                    with lock:
                        total_events += 1
                        uncertain_events += 1
                    return {
                        "status": "uncertain",
                        "flagged": False,
                        "triggered_policies": sorted(agg_triggered),
                        "policy_verdicts": {},
                        "event_ids": all_event_ids,
                        "event_id": all_event_ids[0] if all_event_ids else None,
                        "chunks_screened": c_idx,
                        "error": str(exc)[:180],
                    }

                if cached is not None and _valid_cached_wc_reply(cached.get("reply")):
                    res = dict(cached["reply"])
                    with lock:
                        total_events += 1
                        cached_events += 1
                        if res.get("event_id"):
                            all_event_ids.append(res["event_id"])
                            if len(sample_event_ids) < 20:
                                sample_event_ids.append(res["event_id"])
                        if res["status"] == "passed":
                            passed_events += 1
                        else:
                            flagged_events += 1
                            policy_hits.update(res.get("triggered_policies") or [])
                elif cached is not None:
                    with lock:
                        total_events += 1
                        uncertain_events += 1
                    return {
                        "status": "uncertain",
                        "flagged": False,
                        "triggered_policies": sorted(agg_triggered),
                        "policy_verdicts": {},
                        "event_ids": all_event_ids,
                        "event_id": all_event_ids[0] if all_event_ids else None,
                        "chunks_screened": c_idx,
                        "error": "invalid_cached_wc_verdict",
                    }
                else:
                    try:
                        res = screener.check_content(
                            chunk,
                            run_id=stable_wc_run_id,
                            timeout=call_timeout,
                            deadline_mono=self.deadline_mono,
                            stop_event=stop_event,
                        )
                    except DeadlineExceeded as exc:
                        wc_ledger.mark_rejected(claim_id, str(exc))
                        halted_reason[0] = "DeadlineExceeded"
                        stop_event.set()
                        return {
                            "status": "uncertain",
                            "flagged": False,
                            "triggered_policies": sorted(agg_triggered),
                            "policy_verdicts": {},
                            "event_ids": all_event_ids,
                            "event_id": all_event_ids[0] if all_event_ids else None,
                            "chunks_screened": c_idx,
                            "error": str(exc)[:180],
                        }
                    except CallRejectedError as exc:
                        if exc.status not in DEFINITIVE_UNBILLED_STATUSES:
                            wc_ledger.mark_uncertain(claim_id, str(exc))
                            with lock:
                                total_events += 1
                                dispatched_live_events += 1
                                uncertain_events += 1
                                uncertain_live_events += 1
                        else:
                            wc_ledger.mark_rejected(claim_id, str(exc))
                            if exc.status == 402:
                                halted_reason[0] = "http_402_payment_required"
                                self._payment_stopped.set()
                                stop_event.set()
                        return {
                            "status": "uncertain",
                            "flagged": False,
                            "triggered_policies": sorted(agg_triggered),
                            "policy_verdicts": {},
                            "event_ids": all_event_ids,
                            "event_id": all_event_ids[0] if all_event_ids else None,
                            "chunks_screened": c_idx,
                            "error": str(exc)[:180],
                        }

                    http_st = res.get("http_status")
                    if res["status"] in {"passed", "flagged"}:
                        wc_ledger.finish(
                            claim_id,
                            actual_cost=Decimal("0"),
                            reply=res,
                            meta={"event_id": res.get("event_id"), "latency_s": res.get("latency_s")},
                        )
                        with lock:
                            total_events += 1
                            dispatched_live_events += 1
                            if res.get("event_id"):
                                all_event_ids.append(res["event_id"])
                                if len(sample_event_ids) < 20:
                                    sample_event_ids.append(res["event_id"])
                            if res["status"] == "passed":
                                passed_events += 1
                            else:
                                flagged_events += 1
                                policy_hits.update(res.get("triggered_policies") or [])
                    elif http_st == 402:
                        wc_ledger.mark_rejected(claim_id, str(res.get("error") or "HTTP 402"))
                        halted_reason[0] = "http_402_payment_required"
                        self._payment_stopped.set()
                        stop_event.set()
                        return {
                            "status": "uncertain",
                            "flagged": False,
                            "triggered_policies": sorted(agg_triggered),
                            "policy_verdicts": {},
                            "event_ids": all_event_ids,
                            "event_id": all_event_ids[0] if all_event_ids else None,
                            "chunks_screened": c_idx,
                            "error": str(res.get("error") or "HTTP 402"),
                        }
                    elif http_st in DEFINITIVE_UNBILLED_STATUSES:
                        wc_ledger.mark_rejected(claim_id, str(res.get("error") or f"HTTP {http_st}"))
                        with lock:
                            total_events += 1
                            uncertain_events += 1
                        return {
                            "status": "uncertain",
                            "flagged": False,
                            "triggered_policies": sorted(agg_triggered),
                            "policy_verdicts": {},
                            "event_ids": all_event_ids,
                            "event_id": all_event_ids[0] if all_event_ids else None,
                            "chunks_screened": c_idx,
                            "error": str(res.get("error") or f"HTTP {http_st}"),
                        }
                    else:
                        wc_ledger.mark_uncertain(claim_id, str(res.get("error") or "uncertain"))
                        with lock:
                            total_events += 1
                            if res.get("sent"):
                                dispatched_live_events += 1
                                uncertain_live_events += 1
                            uncertain_events += 1
                            if res.get("event_id"):
                                all_event_ids.append(res["event_id"])
                        return {
                            "status": "uncertain",
                            "flagged": False,
                            "triggered_policies": sorted(agg_triggered),
                            "policy_verdicts": {},
                            "event_ids": all_event_ids,
                            "event_id": all_event_ids[0] if all_event_ids else None,
                            "chunks_screened": c_idx,
                            "error": str(res.get("error") or "uncertain"),
                        }

                chunk_verdicts.append(dict(res["policy_verdicts"]))
                if res["status"] == "flagged":
                    agg_triggered.update(res.get("triggered_policies") or [])
                    return {
                        "status": "flagged",
                        "flagged": True,
                        "triggered_policies": sorted(agg_triggered),
                        "policy_verdicts": {
                            p: any(cv.get(p, False) for cv in chunk_verdicts) for p in expected_policy_names
                        },
                        "event_ids": all_event_ids,
                        "event_id": all_event_ids[0] if all_event_ids else None,
                        "chunks_screened": c_idx + 1,
                        "error": None,
                    }

            merged_verdicts = {
                p: any(cv.get(p, False) for cv in chunk_verdicts) for p in expected_policy_names
            }
            return {
                "status": "passed",
                "flagged": False,
                "triggered_policies": [],
                "policy_verdicts": merged_verdicts,
                "event_ids": all_event_ids,
                "event_id": all_event_ids[0] if all_event_ids else None,
                "chunks_screened": n_chunks,
                "error": None,
            }

        try:
            try:
                env_id = screener.discover_environment_id(deadline_mono=self.deadline_mono)
                usage_before = screener.fetch_usage(deadline_mono=self.deadline_mono)
            except CallRejectedError as exc:
                if exc.status == 402:
                    halted_reason[0] = "http_402_payment_required"
                    self._payment_stopped.set()
                    stop_event.set()
                else:
                    raise

            def screen_one(row: dict[str, Any]) -> None:
                if stop_event.is_set():
                    return
                am_text = (
                    f"row_id: {row['id']}\nfamily: {row['family']}\nedit_kind: {row['edit_kind']}\n"
                    f"[old_policy]\n{row['old']['text']}\n[old_reference]\n{row['old']['reference']}\n"
                    f"[new_policy]\n{row['new']['text']}\n[new_reference]\n{row['new']['reference']}"
                )
                am_res = _screen_text_chunked(am_text, kind="amendment", row_id=row["id"], item_id="amendment")
                if stop_event.is_set() and am_res.get("error") in {"http_402_payment_required", "DeadlineExceeded", "BudgetCapExceeded"}:
                    return

                kept_traces: list[dict[str, Any]] = []
                trace_event_ids: list[str] = []
                trace_policy_verdicts: dict[str, dict[str, bool]] = {}
                if am_res["status"] == "passed" and screen_traces:
                    for t_idx, tr in enumerate(row.get("verified_traces") or []):
                        if stop_event.is_set():
                            return
                        t_text = f"trace_id: {tr['trace_id']}\n[prompt]\n{tr['prompt']}\n[reply]\n{tr['reply']}"
                        t_res = _screen_text_chunked(
                            t_text, kind="trace", row_id=row["id"], item_id=str(tr.get("trace_id") or f"t{t_idx}"),
                        )
                        if stop_event.is_set() and t_res.get("error") in {"http_402_payment_required", "DeadlineExceeded", "BudgetCapExceeded"}:
                            return
                        trace_event_ids.extend(t_res.get("event_ids") or [])
                        if t_res["status"] == "passed":
                            trace_policy_verdicts[str(tr["trace_id"])] = dict(t_res.get("policy_verdicts") or {})
                            kept_traces.append({
                                **tr,
                                "wc_event_id": t_res.get("event_id"),
                                "wc_event_ids": list(t_res.get("event_ids") or []),
                                "wc_policy_verdicts": dict(t_res.get("policy_verdicts") or {}),
                            })
                elif am_res["status"] == "passed":
                    kept_traces = list(row.get("verified_traces") or [])

                screened = {
                    **row,
                    "verified_traces": kept_traces,
                    "wc_screening": {
                        "mode": "live",
                        "wc_ledger_run_id": run_id,
                        "environment_id": env_id,
                        "amendment_status": am_res["status"],
                        "amendment_event_id": am_res.get("event_id"),
                        "amendment_event_ids": list(am_res.get("event_ids") or []),
                        "amendment_chunks_screened": int(am_res.get("chunks_screened") or 0),
                        "policy_verdicts": dict(am_res.get("policy_verdicts") or {}),
                        "triggered_policies": am_res["triggered_policies"],
                        "error": am_res.get("error"),
                        "trace_event_ids": trace_event_ids,
                        "trace_policy_verdicts": trace_policy_verdicts,
                        "traces_screened": len(row.get("verified_traces") or []) if screen_traces else 0,
                        "traces_passed": len(kept_traces),
                    },
                }
                with lock:
                    append_jsonl(self.p_wc, screened)
                    existing[row["id"]] = screened

            if not stop_event.is_set():
                with ThreadPoolExecutor(max_workers=4) as pool:
                    in_flight = set()
                    row_iter = iter(pending)
                    while not stop_event.is_set():
                        rem_loop = self.deadline_mono - time.monotonic()
                        if rem_loop <= 0.0:
                            halted_reason[0] = "DeadlineExceeded"
                            stop_event.set()
                            break
                        while len(in_flight) < 4 and not stop_event.is_set():
                            try:
                                r_item = next(row_iter)
                            except StopIteration:
                                break
                            in_flight.add(pool.submit(screen_one, r_item))
                        if not in_flight:
                            break
                        done, in_flight = wait(
                            in_flight,
                            timeout=max(0.01, self.deadline_mono - time.monotonic()),
                            return_when=FIRST_COMPLETED,
                        )
                        for fut in done:
                            fut.result()
                        if not done and self.deadline_mono <= time.monotonic():
                            halted_reason[0] = "DeadlineExceeded"
                            stop_event.set()
                            break
                    for fut in list(in_flight):
                        fut.cancel()
                    if in_flight:
                        wait(in_flight, timeout=max(0.1, min(5.0, max(0.0, self.deadline_mono - time.monotonic()) + 0.5)))
                    for fut in in_flight:
                        if fut.done() and not fut.cancelled():
                            fut.result()

            if dispatched_live_events > 0 and self.deadline_mono > time.monotonic() and halted_reason[0] != "http_402_payment_required":
                try:
                    usage_after = screener.fetch_usage(deadline_mono=self.deadline_mono)
                except Exception:  # noqa: BLE001
                    usage_after = None
            before_m = _extract_valid_usage_micros(usage_before)
            after_m = _extract_valid_usage_micros(usage_after)
            if before_m is not None and after_m is not None and after_m >= before_m:
                measured_usd = round((after_m - before_m) / 1_000_000.0, 6)
        finally:
            usage_attributable = measured_usd is not None
            if dispatched_live_events == 0:
                recorded = 0.0
            elif uncertain_live_events > 0 or not usage_attributable:
                # Conservative settlement: NEVER settle $0 after uncertain live WC dispatches or missing usage snapshot!
                recorded = max(measured_usd or 0.0, reserve_usd)
            else:
                recorded = float(measured_usd)
            self.budget.settle(run_id, "whitecircle", recorded,
                               f"White Circle curation: {dispatched_live_events} live/{cached_events} cached checks, "
                               f"{passed_events} passed, {flagged_events} flagged, {uncertain_events} uncertain",
                               attempted=dispatched_live_events)
            self._write_stage_receipt("05_whitecircle", {
                "mode": "live",
                "environment_id": env_id,
                "ledger_run_id": run_id,
                "max_rps": cur.get("max_rps", 3.2),
                "total_events": total_events,
                "dispatched_live_events": dispatched_live_events,
                "cached_events": cached_events,
                "passed_events": passed_events,
                "flagged_events": flagged_events,
                "uncertain_events": uncertain_events,
                "uncertain_live_events": uncertain_live_events,
                "policy_hits": dict(policy_hits),
                "measured_usd": measured_usd,
                "settled_usd": recorded,
                "usage_attributable": usage_attributable,
                "usage_before": usage_before,
                "usage_after": usage_after,
                "sample_event_ids": sample_event_ids,
                "halted_reason": halted_reason[0],
            }, ledger_run_id=run_id)
        return list(existing.values())

    # ------------------------------------------------------------ Stage 6: OpenAI blind-read QA (QA-only!)

    def stage_06_openai_qa(self) -> list[dict[str, Any]]:
        wc_rows = [
            r for r in read_jsonl_safe(self.p_wc)
            if self._valid_wc_checkpoint_row(r)
            and (r.get("wc_screening") or {}).get("amendment_status") == "passed"
            and (r.get("verified_traces") or [])
        ]
        if not wc_rows:
            raise RuntimeError("no White Circle passed rows found in 05_wc_screened.jsonl")
        existing = {
            r["id"]: r for r in read_jsonl_safe(self.p_qa)
            if r.get("id") and self._valid_qa_checkpoint_row(r)
        }
        pending = [r for r in wc_rows if r["id"] not in existing]
        if not pending:
            return list(existing.values())

        qa_opts = self.spec.qa_opts
        if self.dry_run or not qa_opts.get("enabled", True):
            for row in pending:
                qa_row = {
                    **row,
                    "openai_qa": {
                        "mode": "dry_run" if self.dry_run else "disabled",
                        "model": f"openai:{qa_opts['model']}",
                        "passed": True,
                        "ambiguous": False,
                        "missing_exception": False,
                        "optional_semantics_clear": True,
                        "default_deny_risk": False,
                        "counterexamples_tested": 0,
                        "split_compilers": False,
                    },
                }
                append_jsonl(self.p_qa, qa_row)
                existing[row["id"]] = qa_row
            write_json_atomic(self.out_dir / "receipts" / "06_openai_qa.json", {
                "mode": "dry_run" if self.dry_run else "disabled",
                "audited": len(pending), "passed": len(pending), "total_accounted_cost": 0.0,
            })
            return list(existing.values())

        api_key = resolve_secret("OPENAI_API_KEY", self.env_file)
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing")

        qa_model = OPENAI_QA_MODELS[str(qa_opts["model"])]
        sample_rate = float(qa_opts.get("sample_rate", 1.0))
        max_items = int(qa_opts.get("max_items", 200))
        per_timeout = float(qa_opts.get("per_call_timeout_s", 60.0))
        concurrency = max(1, int(qa_opts.get("concurrency", 8)))
        reject_ambig = bool(qa_opts.get("reject_on_ambiguous", True))

        # Deterministically choose which rows to audit (all when sample_rate >= 1.0)
        to_audit_ids: set[str] = set()
        for idx, row in enumerate(pending):
            if len(to_audit_ids) >= max_items:
                break
            h = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if h <= sample_rate:
                to_audit_ids.add(row["id"])

        cap_usd = float(self.spec.budget_caps["openai"])
        ledger = PartnerCallLedger(self.out_dir / "calls" / "openai_qa_calls.jsonl", "openai",
                                   Decimal(str(cap_usd)), self.deadline_mono)
        cost_before = ledger.stats()["total_accounted_cost"]
        remaining_cap = max(0.0, cap_usd - float(ledger.current_used()))
        run_id = self.budget.preflight("06-qa", "openai", min(remaining_cap, cap_usd),
                                       f"OpenAI blind-read QA ({len(to_audit_ids)} amendments; QA-only)")
        lock = threading.Lock()
        stop_event = threading.Event()
        halted_reason: list[str | None] = [None]
        audited = 0
        qa_passed = 0
        qa_rejected_ambig = 0
        qa_rejected_split = 0
        qa_rejected_malformed = 0
        attempted_before = ledger.stats()["completed_calls"] + ledger.stats()["uncertain_calls"]

        def audit_one(row: dict[str, Any]) -> None:
            nonlocal audited, qa_passed, qa_rejected_ambig, qa_rejected_split, qa_rejected_malformed
            if stop_event.is_set():
                return
            if row["id"] not in to_audit_ids:
                out_row = {
                    **row,
                    "openai_qa": {"mode": "not_sampled", "passed": True, "audited": False},
                }
                with lock:
                    append_jsonl(self.p_qa, out_row)
                    existing[row["id"]] = out_row
                return

            am = Amendment(
                id=row["id"], family=row["family"], edit_kind=row["edit_kind"],
                old=PolicyVersion(row["old"]["text"], [Field(**f) for f in row["old"]["schema"]],
                                  row["old"]["outputs"], row["old"]["reference"]),
                new=PolicyVersion(row["new"]["text"], [Field(**f) for f in row["new"]["schema"]],
                                  row["new"]["outputs"], row["new"]["reference"]),
                split=row["split"],
            )
            base_prompt = ops_qa_prompt(am, row.get("optional_fields") or [], row.get("distractor_fields") or [])

            # Rule 6: at most ONE counted re-ask on complete-but-schema-invalid OpenAI QA reply; fail closed!
            parsed_qa: dict[str, Any] | None = None
            last_schema_err: str | None = None
            for attempt in range(2):
                if stop_event.is_set():
                    return
                prompt = (
                    base_prompt
                    if attempt == 0
                    else base_prompt
                    + "\nPrevious reply failed strict JSON schema validation. Return ONLY valid raw JSON with explicit boolean values for ambiguous, missing_exception, optional_semantics_clear, default_deny_risk, string notes, and list counterexample_cases."
                )
                payload: dict[str, Any] = {
                    "model": qa_model.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    qa_model.token_param: qa_model.max_tokens,
                    **qa_model.extra_payload,
                }
                cid = sha256_text(json_text([PIPELINE_VERSION, "openai_qa", row["id"], attempt, payload]))
                hold = qa_model.rate.cost(len(prompt.encode("utf-8")) + 512, qa_model.max_tokens)
                try:
                    cached, timeout = ledger.begin(cid, f"openai:{qa_model.model_id}", hold, per_timeout)
                except (BudgetCapExceeded, DeadlineExceeded) as exc:
                    halted_reason[0] = type(exc).__name__
                    stop_event.set()
                    return
                except CallUncertainError:
                    return
                if cached is not None:
                    reply = cached.get("reply") or ""
                else:
                    t0 = time.monotonic()
                    resp = None
                    for retry_idx in range(4):
                        if stop_event.is_set():
                            ledger.mark_rejected(cid, "stopped before send")
                            return
                        rem = ledger.remaining_seconds()
                        if rem <= 0.0:
                            ledger.mark_rejected(cid, "deadline reached before send")
                            halted_reason[0] = "DeadlineExceeded"
                            stop_event.set()
                            return
                        try:
                            _, resp = self._http(
                                "POST", OPENAI_CHAT_URL,
                                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                                         "User-Agent": "PolicyForge-Partner-Factory/1.0"},
                                body=payload, timeout=min(timeout, rem), secret_to_scrub=api_key,
                            )
                            break
                        except CallRejectedError as exc:
                            # Rule 6: Retry ONLY explicit rate-limit rejections (429/529) within deadline;
                            # treat ambiguous 5xx (500/502/503/504) as uncertain and NEVER retry!
                            if exc.status in RETRYABLE_RATE_LIMIT_STATUSES and retry_idx < 3:
                                backoff = min(12.0, (2 ** retry_idx) * 2.0)
                                if ledger.remaining_seconds() > backoff:
                                    time.sleep(backoff)
                                    continue
                            if exc.status not in DEFINITIVE_UNBILLED_STATUSES:
                                ledger.mark_uncertain(cid, str(exc))
                                return
                            ledger.mark_rejected(cid, str(exc))
                            if exc.status == 402:
                                halted_reason[0] = "http_402_payment_required"
                                self._payment_stopped.set()
                                stop_event.set()
                            return
                        except (CallUncertainError, DeadlineExceeded) as exc:
                            ledger.mark_uncertain(cid, str(exc))
                            if isinstance(exc, DeadlineExceeded):
                                halted_reason[0] = "DeadlineExceeded"
                                stop_event.set()
                            return
                    assert resp is not None
                    try:
                        choice = resp["choices"][0]
                        reply = choice["message"].get("content") or ""
                        usage = resp["usage"]
                        in_tok = int(usage["prompt_tokens"])
                        out_tok = int(usage["completion_tokens"])
                        cached_tok = min(in_tok, int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))
                        cost = qa_model.rate.cost(in_tok, out_tok, cached_tok)
                    except (KeyError, IndexError, TypeError, ValueError):
                        ledger.mark_uncertain(cid, "unparseable OpenAI QA response")
                        return
                    ledger.finish(cid, actual_cost=cost, reply=reply, meta={
                        "input_tokens": in_tok, "output_tokens": out_tok, "latency_s": round(time.monotonic() - t0, 3),
                    })

                try:
                    parsed_qa = parse_openai_qa_reply(reply)
                    last_schema_err = None
                    break
                except Rejected as exc:
                    last_schema_err = str(exc)[:240]
                    continue

            if parsed_qa is None:
                # Fail closed: malformed/incomplete QA response NEVER produces a passing QA record!
                out_row = {
                    **row,
                    "openai_qa": {
                        "mode": "live",
                        "qa_ledger_run_id": run_id,
                        "audited": True,
                        "model": f"openai:{qa_model.model_id}",
                        "passed": False,
                        "schema_valid": False,
                        "schema_error": last_schema_err or "invalid_qa_schema",
                        "ambiguous": None,
                        "ambiguity_note": "",
                        "missing_exception": None,
                        "missing_exception_note": "",
                        "optional_semantics_clear": None,
                        "default_deny_risk": None,
                        "counterexamples_tested": 0,
                        "split_compilers": False,
                    },
                }
                with lock:
                    audited += 1
                    qa_rejected_malformed += 1
                    append_jsonl(self.p_qa, out_row)
                    existing[row["id"]] = out_row
                return

            ambig = parsed_qa["ambiguous"]
            miss_exc = parsed_qa["missing_exception"]
            opt_clear = parsed_qa["optional_semantics_clear"]
            deny_risk = parsed_qa["default_deny_risk"]

            # Validate QA counterexample inputs against schema and run BOTH blind open-weight compilers in C1!
            schema = am.old.schema
            opt_set = set(row.get("optional_fields") or [])
            req_set = {f.name for f in schema} - opt_set
            qa_cases: list[dict[str, Any]] = []
            for raw_c in (parsed_qa["counterexample_cases"])[:8]:
                if not isinstance(raw_c, dict) or not req_set.issubset(raw_c.keys()):
                    continue
                valid_c: dict[str, Any] = {}
                ok = True
                for f in schema:
                    if f.name not in raw_c:
                        if f.name in opt_set:
                            continue
                        ok = False
                        break
                    if not _valid_field_value(f, raw_c[f.name], allow_none=(f.name in opt_set)):
                        ok = False
                        break
                    valid_c[f.name] = raw_c[f.name]
                if ok:
                    qa_cases.append(valid_c)

            split_compilers = False
            if qa_cases:
                for side in ("old", "new"):
                    p1, p2 = row["compiler_programs"][side][:2]
                    vocab = row[side]["outputs"]
                    r1 = run_rule(p1, qa_cases, per_case_seconds=0.3, total_seconds=10.0)
                    r2 = run_rule(p2, qa_cases, per_case_seconds=0.3, total_seconds=10.0)
                    if (
                        not r1.ok or not r2.ok or any(r1.case_errors) or any(r2.case_errors)
                        or any(not admissible(o, vocab) for o in r1.outputs)
                        or not all(exact_value(a, b) for a, b in zip(r1.outputs, r2.outputs, strict=True))
                    ):
                        split_compilers = True
                        break

            passed = (not split_compilers) and (not (reject_ambig and (ambig or miss_exc or (not opt_clear))))
            out_row = {
                **row,
                "openai_qa": {
                    "mode": "live",
                    "qa_ledger_run_id": run_id,
                    "audited": True,
                    "model": f"openai:{qa_model.model_id}",
                    "passed": passed,
                    "schema_valid": True,
                    "schema_error": None,
                    "ambiguous": ambig,
                    "ambiguity_note": parsed_qa["ambiguity_note"],
                    "missing_exception": miss_exc,
                    "missing_exception_note": parsed_qa["missing_exception_note"],
                    "optional_semantics_clear": opt_clear,
                    "default_deny_risk": deny_risk,
                    "counterexamples_tested": len(qa_cases),
                    "split_compilers": split_compilers,
                },
            }
            with lock:
                audited += 1
                if passed:
                    qa_passed += 1
                elif split_compilers:
                    qa_rejected_split += 1
                else:
                    qa_rejected_ambig += 1
                append_jsonl(self.p_qa, out_row)
                existing[row["id"]] = out_row

        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                in_flight = set()
                row_iter = iter(pending)
                while not stop_event.is_set():
                    rem_loop = self.deadline_mono - time.monotonic()
                    if rem_loop <= 0.0:
                        halted_reason[0] = "DeadlineExceeded"
                        stop_event.set()
                        break
                    while len(in_flight) < concurrency and not stop_event.is_set():
                        try:
                            r_item = next(row_iter)
                        except StopIteration:
                            break
                        in_flight.add(pool.submit(audit_one, r_item))
                    if not in_flight:
                        break
                    done, in_flight = wait(
                        in_flight,
                        timeout=max(0.01, self.deadline_mono - time.monotonic()),
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        fut.result()
                    if not done and self.deadline_mono <= time.monotonic():
                        halted_reason[0] = "DeadlineExceeded"
                        stop_event.set()
                        break
                for fut in list(in_flight):
                    fut.cancel()
                if in_flight:
                    wait(in_flight, timeout=max(0.1, min(5.0, max(0.0, self.deadline_mono - time.monotonic()) + 0.5)))
                for fut in in_flight:
                    if fut.done() and not fut.cancelled():
                        fut.result()
        finally:
            stats = ledger.stats()
            attempted_now = (stats["completed_calls"] + stats["uncertain_calls"]) - attempted_before
            actual_delta = max(0.0, stats["total_accounted_cost"] - cost_before)
            self.budget.settle(run_id, "openai", actual_delta,
                               f"OpenAI blind-read QA: {audited} audited, {qa_passed} passed (QA-only)",
                               attempted=max(0, attempted_now))
            self._write_stage_receipt("06_openai_qa", {
                **stats,
                "ledger_run_id": run_id,
                "model": f"openai:{qa_model.model_id}",
                "audited": audited,
                "passed": qa_passed,
                "rejected_ambiguous_or_missing_exception": qa_rejected_ambig,
                "rejected_counterexample_split": qa_rejected_split,
                "rejected_malformed_schema": qa_rejected_malformed,
                "pass_rate": round(qa_passed / max(1, audited), 4),
                "halted_reason": halted_reason[0],
            }, ledger_run_id=run_id)
        return list(existing.values())

    # ------------------------------------------------------------ Stage 7: Final bundle + manifest

    def stage_07_build_bundle(self) -> dict[str, Any]:
        qa_rows = read_jsonl_safe(self.p_qa)
        if not qa_rows:
            raise RuntimeError("no QA-audited rows found in 06_openai_qa.jsonl")

        self.p_bundle.mkdir(parents=True, exist_ok=True)
        final_amendments: list[dict[str, Any]] = []
        final_traces: list[dict[str, Any]] = []
        final_pairs: list[dict[str, Any]] = []

        firewall_hits = 0
        hygiene_violations = 0
        secret_path_hits = 0
        open_weight_violations = 0

        witness_allow_rates: list[float] = []
        probe_allow_rates: list[float] = []
        mutant_kill_rates: list[float] = []

        for row in qa_rows:
            qa_info = row.get("openai_qa") or {}
            if not self._valid_wc_checkpoint_row(row) or not self._valid_qa_checkpoint_row(row):
                continue
            if not qa_info.get("passed", False):
                continue

            # Ensure all generators in provenance are strictly on the open-weight allowlist!
            prov = dict(row["provenance"])
            gen_list = list(prov.get("generated_with") or [])
            try:
                for g in gen_list:
                    validate_open_weight_model_spec(g)
            except SpecError:
                open_weight_violations += 1
                continue
            if qa_info.get("audited") and qa_info.get("model"):
                prov["qa_with"] = [qa_info["model"]]
            else:
                prov["qa_with"] = []

            am_obj = Amendment(
                id=row["id"],
                family=row["family"],
                edit_kind=row["edit_kind"],
                old=PolicyVersion(row["old"]["text"], [Field(**f) for f in row["old"]["schema"]],
                                  row["old"]["outputs"], row["old"]["reference"]),
                new=PolicyVersion(row["new"]["text"], [Field(**f) for f in row["new"]["schema"]],
                                  row["new"]["outputs"], row["new"]["reference"]),
                split=row["split"],
                lineage=prov["source_id"],
                pairs=[CasePair(**p) for p in row["pairs"]],
                note=f"partner-ops-factory:{self.spec.spec_id}",
            )

            # Final 20-suite firewall check on full Amendment
            try:
                check_firewall(self.firewall, amendment=am_obj)
            except FirewallError:
                firewall_hits += 1
                continue

            am_dict = {
                **am_obj.to_dict(),
                "ops_meta": {
                    "optional_fields": list(row.get("optional_fields") or []),
                    "distractor_fields": list(row.get("distractor_fields") or []),
                    "verification": row["verification"],
                    "wc_event_id": (row.get("wc_screening") or {}).get("amendment_event_id"),
                    "wc_ledger_run_id": (row.get("wc_screening") or {}).get("wc_ledger_run_id"),
                    "qa_ledger_run_id": qa_info.get("qa_ledger_run_id"),
                    "qa_passed": True,
                },
                "provenance": prov,
            }
            if find_secret_or_local_path_violations(am_dict):
                secret_path_hits += 1
                continue

            # Collect verified traces for this amendment
            am_good_by_ver: dict[str, list[dict[str, Any]]] = defaultdict(list)
            seen_prog_fp: set[tuple[str, str]] = set()
            for tr in row.get("verified_traces") or []:
                try:
                    validate_open_weight_model_spec(tr["model"])
                except SpecError:
                    open_weight_violations += 1
                    continue
                h_errs = validate_chosen_code_reply(tr["reply"])
                if h_errs or has_while(tr.get("program")):
                    hygiene_violations += 1
                    continue
                try:
                    check_firewall(self.firewall, tr["prompt"], tr["reply"])
                except FirewallError:
                    firewall_hits += 1
                    continue
                t_gens = sorted(set(gen_list) | {tr["model"]})
                fp = (tr["version"], re.sub(r"\s+", "", tr["program"] or ""))
                trace_row = {
                    "id": tr["trace_id"],
                    "amendment_id": row["id"],
                    "version": tr["version"],
                    "edit_kind": row["edit_kind"],
                    "spec_id": self.spec.spec_id,
                    "license": prov["license"],
                    "source_url": prov["source_url"],
                    "teacher": tr["model"],
                    "generated_with": t_gens,
                    "messages": [
                        {"role": "user", "content": tr["prompt"]},
                        {"role": "assistant", "content": tr["reply"]},
                    ],
                    "program": tr["program"],
                    "c1": {
                        "passed": True,
                        "n_cases": tr["n_cases"],
                        "orders": ["forward", "reverse"],
                        "verified_backend": tr["verified_backend"],
                        "allow_rate": tr["allow_rate"],
                        "witness_allow_rate": tr["witness_allow_rate"],
                    },
                    "wc_event_id": tr.get("wc_event_id"),
                    "duplicate_program": fp in seen_prog_fp,
                    "generator_version": PIPELINE_VERSION,
                }
                if find_secret_or_local_path_violations(trace_row):
                    secret_path_hits += 1
                    continue
                seen_prog_fp.add(fp)
                final_traces.append(trace_row)
                am_good_by_ver[tr["version"]].append(trace_row)

            # Build SMPO preference pairs (chosen = verified trace, rejected = natural semantic failure in Daytona)
            for wr in row.get("wrong_traces") or []:
                ver = wr["version"]
                if not am_good_by_ver[ver]:
                    continue
                try:
                    validate_open_weight_model_spec(wr["model"])
                except SpecError:
                    open_weight_violations += 1
                    continue
                if validate_chosen_code_reply(wr["reply"]) or has_while(wr.get("program")):
                    continue
                try:
                    check_firewall(self.firewall, wr["prompt"], wr["reply"])
                except FirewallError:
                    firewall_hits += 1
                    continue
                # Pick best length-matched winner
                winner = min(
                    am_good_by_ver[ver],
                    key=lambda w: abs(len(w["messages"][1]["content"]) - len(wr["reply"])),
                )
                w_len = len(winner["messages"][1]["content"])
                l_len = len(wr["reply"])
                ratio = min(w_len, l_len) / max(w_len, l_len, 1)
                if ratio < 0.45:
                    continue
                pair_row = {
                    "id": f"pair/{row['id']}/{ver}/{wr['trace_id'].split('/')[-1]}",
                    "prompt": [winner["messages"][0]],
                    "chosen": [winner["messages"][1]],
                    "rejected": [{"role": "assistant", "content": wr["reply"]}],
                    "meta": {
                        "amendment_id": row["id"],
                        "version": ver,
                        "edit_kind": row["edit_kind"],
                        "spec_id": self.spec.spec_id,
                        "license": prov["license"],
                        "chosen_teacher": winner["teacher"],
                        "rejected_teacher": wr["model"],
                        "failure_category": wr["category"],
                        "counterexamples": wr.get("counterexamples") or [],
                        "length_ratio": round(ratio, 3),
                        "witness_allow_rate": winner["c1"]["witness_allow_rate"],
                        "generated_with": sorted(set(winner["generated_with"]) | {wr["model"]}),
                        "verified_backend": winner["c1"]["verified_backend"],
                    },
                }
                if find_secret_or_local_path_violations(pair_row):
                    secret_path_hits += 1
                    continue
                final_pairs.append(pair_row)

            final_amendments.append(am_dict)
            bal = row["verification"]["balance"]
            witness_allow_rates.extend((bal["witness_old_allow_rate"], bal["witness_new_allow_rate"]))
            probe_allow_rates.extend((bal["probe_old_allow_rate"], bal["probe_new_allow_rate"]))
            for side in ("old", "new"):
                kr = row["verification"]["mutation"][side]["kill_rate"]
                if kr is not None:
                    mutant_kill_rates.append(kr)

        p_am = self.p_bundle / "amendments.jsonl"
        p_tr = self.p_bundle / "traces.jsonl"
        p_pr = self.p_bundle / "pairs.jsonl"
        write_jsonl_atomic(p_am, final_amendments)
        write_jsonl_atomic(p_tr, final_traces)
        write_jsonl_atomic(p_pr, final_pairs)
        pair_audit = audit_pair_dataset(final_pairs) if final_pairs else {"rows": 0, "chosen_violations": {}, "fence_asymmetry_rows": []}

        # Load latest stage receipts, cumulative per-batch receipts, and SHA-256 digests
        receipts_dir = self.out_dir / "receipts"
        stage_receipts: dict[str, Any] = {}
        receipt_files: dict[str, dict[str, Any]] = {}
        for rfile in sorted(receipts_dir.glob("*.json")):
            stage_receipts[rfile.stem] = json.loads(rfile.read_text(encoding="utf-8"))
            receipt_files[f"receipts/{rfile.name}"] = {
                "sha256": sha256_file(rfile),
                "bytes": rfile.stat().st_size,
            }
        for hfile in sorted(receipts_dir.glob("*_history.jsonl")):
            receipt_files[f"receipts/{hfile.name}"] = {
                "sha256": sha256_file(hfile),
                "bytes": hfile.stat().st_size,
            }
        settlements_file = receipts_dir / "budget_settlements.jsonl"
        if settlements_file.is_file():
            receipt_files["receipts/budget_settlements.jsonl"] = {
                "sha256": sha256_file(settlements_file),
                "bytes": settlements_file.stat().st_size,
            }
        batches_dir = receipts_dir / "batches"
        if batches_dir.is_dir():
            for bfile in sorted(batches_dir.glob("*.json")):
                receipt_files[f"receipts/batches/{bfile.name}"] = {
                    "sha256": sha256_file(bfile),
                    "bytes": bfile.stat().st_size,
                }

        batch_receipts: dict[str, list[dict[str, Any]]] = {}
        for stem in ("01_tavily", "02_firecrawl", "03_baseten", "03_mistral", "03_openrouter", "03_own", "04_daytona", "05_whitecircle", "06_openai_qa"):
            hpath = receipts_dir / f"{stem}_history.jsonl"
            entries = read_jsonl_safe(hpath)
            if not entries and stem in stage_receipts:
                entries = [stage_receipts[stem]]
            summarized: list[dict[str, Any]] = []
            for entry in entries:
                b_rel = entry.get("batch_receipt_relpath")
                b_sha = entry.get("batch_receipt_sha256")
                if not b_sha:
                    b_sha = sha256_text(json_text(entry))
                summarized.append({
                    "ledger_run_id": entry.get("ledger_run_id"),
                    "batch_receipt_relpath": b_rel,
                    "batch_receipt_sha256": b_sha,
                    "recorded_at_utc": entry.get("recorded_at_utc") or entry.get("at"),
                    "sandbox_ids": entry.get("sandbox_ids") if "sandbox_ids" in entry else None,
                    "dispatch_ids": entry.get("dispatch_ids") if "dispatch_ids" in entry else None,
                    "settled_usd": entry.get("settled_usd"),
                    "total_accounted_cost": entry.get("total_accounted_cost"),
                    "candidates_passed": entry.get("candidates_passed"),
                    "total_events": entry.get("total_events"),
                    "audited": entry.get("audited"),
                    "passed": entry.get("passed"),
                })
            if summarized:
                batch_receipts[stem] = summarized

        all_generators = sorted({
            g
            for r in final_amendments
            for g in r["provenance"]["generated_with"]
        } | {
            g
            for r in final_traces
            for g in r["generated_with"]
        } | {
            g
            for r in final_pairs
            for g in r["meta"]["generated_with"]
        })

        verified_daytona_sandbox_ids = sorted({
            sid
            for r in final_amendments
            for sid in (r.get("ops_meta", {}).get("verification", {}).get("sandbox_ids") or [])
        })
        verified_sandbox_set = set(verified_daytona_sandbox_ids)
        daytona_run_ids_from_rows = sorted({
            str(r["ops_meta"]["verification"]["daytona_ledger_run_id"])
            for r in final_amendments
            if (r.get("ops_meta", {}).get("verification") or {}).get("daytona_ledger_run_id")
        })
        daytona_matching_batches = [
            b for b in batch_receipts.get("04_daytona", [])
            if (
                (b.get("ledger_run_id") and b["ledger_run_id"] in daytona_run_ids_from_rows)
                or (verified_sandbox_set and set(b.get("sandbox_ids") or []) & verified_sandbox_set)
            )
        ]
        wc_run_ids_from_rows = sorted({
            str(r["ops_meta"]["wc_ledger_run_id"])
            for r in final_amendments
            if (r.get("ops_meta") or {}).get("wc_ledger_run_id")
        })
        qa_run_ids_from_rows = sorted({
            str(r["ops_meta"]["qa_ledger_run_id"])
            for r in final_amendments
            if (r.get("ops_meta") or {}).get("qa_ledger_run_id")
        })
        cumulative_settlements = self.budget.all_settlements()

        manifest = {
            "schema": SCHEMA_MANIFEST,
            "pipeline_version": PIPELINE_VERSION,
            "spec_id": self.spec.spec_id,
            "mode": self.spec.mode,
            "dry_run": self.dry_run,
            "generated_at_utc": utc_now(),
            "generated_with": all_generators,
            "qa_with": sorted({q for r in final_amendments for q in r["provenance"].get("qa_with", [])}),
            "licenses": sorted({r["provenance"]["license"] for r in final_amendments}),
            "verified_daytona_sandbox_ids": verified_daytona_sandbox_ids,
            "counts": {
                "amendments": len(final_amendments),
                "traces": len(final_traces),
                "pairs": len(final_pairs),
                "traces_plus_pairs": len(final_traces) + len(final_pairs),
                "unique_sources": len({r["provenance"]["source_id"] for r in final_amendments}),
            },
            "quality_metrics": {
                "mean_witness_allow_rate": round(sum(witness_allow_rates) / max(1, len(witness_allow_rates)), 4),
                "min_witness_allow_rate": round(min(witness_allow_rates), 4) if witness_allow_rates else None,
                "max_witness_allow_rate": round(max(witness_allow_rates), 4) if witness_allow_rates else None,
                "mean_probe_allow_rate": round(sum(probe_allow_rates) / max(1, len(probe_allow_rates)), 4),
                "mean_mutant_kill_rate": round(sum(mutant_kill_rates) / max(1, len(mutant_kill_rates)), 4),
                "firewall_suites": self.firewall_meta["suite_count"],
                "firewall_hits_final": firewall_hits,
                "hygiene_violations_final": hygiene_violations + sum((pair_audit.get("chosen_violations") or {}).values()),
                "pair_hygiene_audit": pair_audit,
                "secret_or_local_path_hits_final": secret_path_hits,
                "open_weight_violations_final": open_weight_violations,
            },
            "files": {
                "amendments.jsonl": {"rows": len(final_amendments), "sha256": sha256_file(p_am)},
                "traces.jsonl": {"rows": len(final_traces), "sha256": sha256_file(p_tr)},
                "pairs.jsonl": {"rows": len(final_pairs), "sha256": sha256_file(p_pr)},
            },
            "stage_receipts": stage_receipts,
            "batch_receipts": batch_receipts,
            "receipt_files": receipt_files,
            "accepted_row_provenance": {
                "daytona_ledger_run_ids": sorted({
                    *daytona_run_ids_from_rows,
                    *(str(b["ledger_run_id"]) for b in daytona_matching_batches if b.get("ledger_run_id")),
                }),
                "daytona_matching_batches": daytona_matching_batches,
                "wc_ledger_run_ids": wc_run_ids_from_rows,
                "qa_ledger_run_ids": qa_run_ids_from_rows,
            },
            "budget_settlements": cumulative_settlements,
        }
        write_json_atomic(self.p_bundle / "manifest.json", manifest)
        return manifest

    def run(self, *, stages: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)) -> dict[str, Any]:
        summary: dict[str, Any] = {"spec_id": self.spec.spec_id, "dry_run": self.dry_run, "stages_run": list(stages)}
        stage_plan: list[tuple[int, str, Callable[[], Any]]] = [
            (1, "stage_01_urls", lambda: len(self.stage_01_discover_urls())),
            (2, "stage_02_scraped", lambda: len(self.stage_02_scrape_pages())),
            (3, "stage_03_synthesized", lambda: len(self.stage_03_synthesize())),
            (4, "stage_04_verified", lambda: len(self.stage_04_verify_daytona())),
            (5, "stage_05_wc_screened", lambda: len(self.stage_05_screen_whitecircle())),
            (6, "stage_06_openai_qa", lambda: len(self.stage_06_openai_qa())),
            (7, "manifest", self.stage_07_build_bundle),
        ]
        for st_num, key, fn in stage_plan:
            if st_num not in stages:
                continue
            if self._payment_stopped.is_set():
                summary["halted_reason"] = "http_402_payment_required"
                break
            summary[key] = fn()
            if self._payment_stopped.is_set():
                summary["halted_reason"] = "http_402_payment_required"
                break
        return summary


def _pick_distinct_family_pair(compiler_models: list[str], offset: int) -> tuple[str, str]:
    n = len(compiler_models)
    first = compiler_models[offset % n]
    f1 = validate_open_weight_model_spec(first).family
    for step in range(1, n):
        cand = compiler_models[(offset + step) % n]
        if validate_open_weight_model_spec(cand).family != f1:
            return first, cand
    raise SpecError("compiler_models must contain at least 2 distinct families")
