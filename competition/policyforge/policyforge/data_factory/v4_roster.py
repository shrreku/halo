"""DATA-V4 model roster: open-weight models only for every training-visible text; OpenAI only for QA and grading.

Everything open-weight goes through OpenRouter: the Nebius Token Factory account answered HTTP 402
`insufficient_quota` on Dec 11 (smoke call data-v4-smoke2, 72 calls, all rejected and unbilled), so its $25 cap
could not be used. Rates are USD per million tokens from the OpenRouter `/models` listing (Dec 11). The spend guard
also keeps OpenRouter's own reported per-call cost, so the guard bills the larger of the two.
"""

from __future__ import annotations

from decimal import Decimal

from .consensus import Rate
from .teacher_pool import Teacher


def _p(i: str, o: str, c: str | None = None) -> Rate:
    return Rate(Decimal(i), Decimal(o), Decimal(c) if c else None)


NOTHINK = {"reasoning": {"enabled": False}}
LOW = {"reasoning": {"effort": "low"}}


def _or(name: str, model: str, i: str, o: str, extra: dict | None = None, max_tokens: int = 2600,
        temperature: float | None = 0, variant: str = "") -> Teacher:
    payload = dict(extra or {})
    if temperature is not None:
        payload["temperature"] = temperature
    return Teacher(name, "openrouter", model, _p(i, o), payload, max_tokens, variant=variant)


# Drafters and blind compilers (one family each; a job's compilers never share the drafter's family)
DSV41F = _or("v4-deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash-1017", "0.045", "0.25", NOTHINK, 3600,
             temperature=0.8, variant="draft")
QWEN4 = _or("v4-qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "0.024", "0.144", NOTHINK, 3600, temperature=0.8,
            variant="draft")
MINIMAX = _or("v4-minimax-m3.1-flash", "minimax/minimax-m3.1-flash", "0.075", "0.3", LOW, 4200, temperature=None,
              variant="draft")
DSV4PRO = _or("v4-deepseek-v4-pro", "deepseek/deepseek-v4-pro-0813", "0.55", "2", NOTHINK, 3600, temperature=0.8,
              variant="draft")
# Pilot (45 jobs): minimax and v4-pro drafts cost 2-5x the flash/qwen4 drafts for no better yield, so they are idle.
DRAFTERS = (DSV41F, QWEN4)

C_DSV41F = _or("v4-c-deepseek-v4-flash-0731", "deepseek/deepseek-v4-flash-0731", "0.06", "0.18", NOTHINK, 2200)
C_QWEN4 = _or("v4-c-qwen4-35b-a3b", "qwen/qwen4-35b-a3b", "0.024", "0.144", NOTHINK, 2200)
C_MINIMAX = _or("v4-c-minimax-m3.1-flash", "minimax/minimax-m3.1-flash", "0.075", "0.3", LOW, 2600,
                temperature=None)
C_GPTOSS = _or("v4-c-gpt-oss-120b", "openai/gpt-oss-120b", "0.09", "0.36", LOW, 2600)
TIEBREAK = _or("v4-c3-glm-5.3-flash", "z-ai/glm-5.3-flash", "0.105", "0.34", LOW, 2600, temperature=None)
COMPILER_POOL = (C_DSV41F, C_QWEN4, C_GPTOSS, C_MINIMAX)
FAMILY = {"deepseek": "deepseek", "qwen": "qwen", "minimax": "minimax", "openai": "openai", "z-ai": "zhipu",
          "mistralai": "mistral", "nvidia": "nvidia"}


def family(teacher: Teacher) -> str:
    return FAMILY[teacher.model.split("/")[0]]


def compilers_for(drafter: Teacher) -> tuple[Teacher, Teacher]:
    pool = [c for c in COMPILER_POOL if family(c) != family(drafter)]
    return pool[0], pool[1]


# Weaker open models: pair negatives and the difficulty proxy. Ministral-8B is the actual training target.
# Qwen3-4B has no hosted copy on OpenRouter; ministral-3b and qwen3-14b bracket it from below and above.
W_MIN8 = _or("v4-w-ministral-8b-2512", "mistralai/ministral-8b-2512", "0.15", "0.15", None, 1400, temperature=0.7)
W_MIN3 = _or("v4-w-ministral-3b-2512", "mistralai/ministral-3b-2512", "0.1", "0.1", None, 1400, temperature=0.7)
W_QWEN14 = _or("v4-w-qwen3-14b", "qwen/qwen3-14b", "0.12", "0.24", NOTHINK, 1600, temperature=0.7)
W_NANO = _or("v4-w-nemotron-3-nano-30b", "nvidia/nemotron-3-nano-30b-a3b", "0.06", "0.24", NOTHINK, 1400,
             temperature=0.7)
WEAK = (W_MIN8, W_QWEN14, W_MIN3, W_NANO)

# OpenAI: blind QA, counterexample mining and difficulty grading only; never a training generator
QA_LUNA = Teacher("v4-qa-gpt-6-luna", "openai", "gpt-6-luna", _p("0.1", "0.5", "0.01"),
                  {"reasoning_effort": "low"}, 1800, "max_completion_tokens")
QA_SOL = Teacher("v4-qa-gpt-6.2-sol", "openai", "gpt-6.2-sol", _p("2", "10", "0.1"), {"reasoning_effort": "low"}, 2400,
                 "max_completion_tokens")

ALL = {t.name: t for t in (DSV41F, QWEN4, MINIMAX, DSV4PRO, C_DSV41F, C_QWEN4, C_MINIMAX, C_GPTOSS, TIEBREAK,
                           *WEAK, QA_LUNA, QA_SOL)}

# Every model whose text can reach a training prompt, completion or pair (QA models are excluded on purpose).
# All are open-weight releases (DeepSeek, Qwen, MiniMax, OpenAI gpt-oss, Zhipu GLM, Mistral Ministral, NVIDIA Nemotron).
OPEN_WEIGHT_SPECS = frozenset(t.spec for t in ALL.values() if t.provider == "openrouter")


def is_open_weight(spec: str) -> bool:
    return spec in OPEN_WEIGHT_SPECS


# ---------------------------------------------------------------- Baseten Model APIs (bulk open-weight generation)
# Rates: Baseten /v1/models listing, Dec 11 (USD per million tokens).
def _bt(name, model, i, o, extra=None, max_tokens=2600, variant=""):
    return Teacher(name, "baseten", model, _p(i, o), {"temperature": 0, **(extra or {})}, max_tokens, variant=variant)


_NT = {"chat_template_kwargs": {"thinking": False}}
_NT_GLM = {"chat_template_kwargs": {"enable_thinking": False}}
B_DSV41F = _bt("v4b-deepseek-v4.1-flash", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "0.3", "1.2", {**_NT, "temperature": 0.8},
               3600, "no-thinking")
B_GLM54 = _bt("v4b-glm-5.4", "zai-org/GLM-5.4", "1.4", "4.4", {**_NT_GLM, "temperature": 0.8}, 3600)
B_GLM53F = _bt("v4b-glm-5.3-flash", "zai-org/GLM-5.3-Flash", "0.15", "0.5", {**_NT_GLM, "temperature": 0.8}, 3600)
B_DSV4PRO = _bt("v4b-deepseek-v4-pro", "deepseek-ai/DeepSeek-V4-Pro-0813", "1.32", "3.96", {**_NT, "temperature": 0.8},
                3600, "no-thinking")
BT_DRAFTERS = (B_DSV41F, B_GLM53F, B_DSV41F, B_GLM53F, B_GLM54, B_DSV41F, B_GLM53F, B_DSV4PRO)
BC_GPTOSS = _bt("v4b-c-gpt-oss-120b", "openai/gpt-oss-120b", "0.1", "0.5", {"reasoning_effort": "low"}, 3000)
BC_DSV0731 = _bt("v4b-c-deepseek-v4-flash-0731", "deepseek-ai/DeepSeek-V4-Flash-0731", "0.13", "0.26", _NT, 2200)
BC_GLM53F = _bt("v4b-c-glm-5.3-flash", "zai-org/GLM-5.3-Flash", "0.15", "0.5", _NT_GLM, 2200)
BC_NEMO = _bt("v4b-c-nemotron-3-ultra", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", "0.6", "2.4", _NT_GLM, 2200)
# gpt-oss-120b answered HTTP 429 on 25% of Baseten calls (also in DATA-V3), so it only compiles via OpenRouter.
BT_COMPILERS = (BC_DSV0731, BC_GLM53F, BC_NEMO, BC_GPTOSS)
FAMILY.update({"zai-org": "zhipu", "deepseek-ai": "deepseek", "nvidia": "nvidia"})


def bt_compilers_for(drafter: Teacher) -> tuple[Teacher, Teacher]:
    pool = [c for c in BT_COMPILERS if family(c) != family(drafter)]
    return pool[0], pool[1]


ALL.update({t.name: t for t in (*BT_DRAFTERS, *BT_COMPILERS)})
OPEN_WEIGHT_SPECS = frozenset(t.spec for t in ALL.values() if t.provider in ("openrouter", "baseten"))
