"""PROSE-AUG: rewrite generated policy prose into hand-written styles, keeping the canonical program as the label.

An open-weight rewriter restyles both versions of one amendment in one call. The rewrite is accepted only if an
open-weight compiler, reading the rewritten prose through the same public compiler view the student sees, emits
programs whose decisions match the canonical rule tree on the family's full case grid, for both versions
(back-compile check, "execution is the label"). The training target stays the canonical program.

Selection bias is measured, not assumed away: every attempt is logged with its style, family, shape and edit kind,
and a sampled control back-compiles the ORIGINAL generated prose with the same compiler, which separates compiler
failures from unfaithful rewrites.

Backends are pluggable (`make_backend`): local Ollama is free; Nebius and OpenRouter open-weight models read keys
from the environment and must run under a ledger reservation with a dollar ceiling (`PaidMeter`).
Closed-API models are refused (AGENTS.md rule 5).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from random import Random

from policyforge.eval.backends import BackendError, CachedChat
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules.sandbox import run_rule
from policyforge.world.generator import Scenario
from policyforge.world.tree import Case, RuleTree
from policyforge.world.types import Amendment, PolicyVersion, check_training_split

PROMPT_VERSION = "prose-aug-v2"
BUILDER = "policyforge.train.prose_aug"

# ---------------------------------------------------------------------------------------------------------------
# Style guidance. Written fresh for this lane from the failure categories named in the PROSE-AUG brief; no screen,
# dev or held-out text was consulted. Each draw combines one structure, one register and optional features.

STRUCTURES = {
    "gated": (
        "Write it as a decision procedure that tells the reader what to check first and nests the later checks "
        "inside the earlier answers (for example: 'Start with X. If X applies, stop: ... . If not, look at Y; "
        "within that, two situations still send it to ...'). Group conditions under the check that gates them "
        "instead of listing flat rules."),
    "crossref": (
        "Write it as numbered sections or lettered clauses (1, 2, 2(a), ...) that refer to each other by number, "
        "for example 'Subject to section 3', 'except as provided in clause 2(b)', 'section 4 does not apply where "
        "section 1 does'. Precedence must be recoverable from these references."),
    "defined_terms": (
        "Open with a short definitions block that introduces two or three capitalised defined terms (for example "
        "a term for the cases that pass the main limit, or for the flagged situation), then state the rules using "
        "those terms only."),
    "bullets": (
        "Use bullet points with a short bolded lead-in per bullet. Put the order in which bullets take priority in "
        "one sentence near the top or bottom, in your own words."),
    "table": (
        "Put the main conditions and outcomes in a small markdown table, then add short notes under the table "
        "that say which row wins when more than one applies and anything the table cannot show."),
    "paragraphs": (
        "Write flowing paragraphs with no lists or headings, as in a handbook page or an email to staff. "
        "Precedence must come from words such as 'regardless of', 'unless', 'even if', 'only once ... is ruled out'."),
    "faq": (
        "Write it as a short FAQ: three to six questions a staff member would ask, each answered in one to three "
        "sentences, with precedence explained inside the answers."),
}

REGISTERS = {
    "legalistic": "Use a formal, legalistic register ('shall', 'notwithstanding', 'in respect of', 'the Company').",
    "casual": "Use a casual internal-chat or wiki register, contractions allowed, as a team lead would write it.",
    "handbook": "Use a plain corporate-handbook register.",
    "runbook": "Use a terse operations-runbook register: short imperative sentences.",
}

FEATURES = {
    "worked_examples": (
        "Add one or two short worked examples with concrete numbers. Every example must be correct under the "
        "rules and must not introduce a new rule."),
}

FEE_NOTE = (
    "This policy charges an amount. Present the charge as a fee note with several separate parts, as a real "
    "price list would: the starting amount for each situation, the surcharge and when it is added, the reduction "
    "and when it is taken off, the minimum and maximum the running amount is held between, and the add-on that "
    "is applied after that limit. For each situation, state its own starting amount and its own reduction next to "
    "that situation, so a reader never has to guess which amount belongs where. Keep the order in which these "
    "parts are applied exactly as the reference does.")

BOUNDARY_NOTE = (
    "Vary how limits are phrased the way people actually write them ('two or more', 'more than 12', 'after day "
    "7', 'at least', 'no later than', 'up to and including', 'fewer than', 'under'), but each limit must still "
    "say unambiguously whether the stated value itself is included.")


@dataclass(frozen=True)
class Style:
    structure: str
    register: str
    features: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return "+".join((self.structure, self.register, *self.features))

    def guidance(self, fee: bool) -> str:
        parts = [STRUCTURES[self.structure], REGISTERS[self.register], BOUNDARY_NOTE]
        parts += [FEATURES[name] for name in self.features]
        if fee:
            parts.append(FEE_NOTE)
        return "\n".join(f"- {part}" for part in parts)


def draw_style(rng: Random) -> Style:
    structure = rng.choice(sorted(STRUCTURES))
    register = rng.choice(sorted(REGISTERS))
    features = ("worked_examples",) if rng.random() < 0.35 else ()
    return Style(structure, register, features)


# ---------------------------------------------------------------------------------------------------------------
# Prompts and parsing.

def _check_rewritable(scenario: Scenario | Amendment) -> None:
    check_training_split(scenario.split if isinstance(scenario, Amendment) else scenario.family.split)


def rewrite_prompt(scenario: Scenario, old: PolicyVersion, new: PolicyVersion, style: Style) -> str:
    _check_rewritable(scenario)
    family = scenario.family
    same_meaning = scenario.edit_kind == "rewrite"
    numeric = isinstance(old.outputs[0], int)
    fields = "\n".join(f"- {f.description} ({f.type}{', unit ' + f.unit if f.unit else ''}"
                       f"{', one of ' + ', '.join(map(str, f.values)) if f.values else ''})" for f in old.schema)
    relation = ("The two versions mean exactly the same thing. Write the new version as a reworded, restructured "
                "revision of the old one." if same_meaning else
                "The new version is an amendment of the old one. Keep the two versions in the same format and "
                "change only what the amendment changes, the way an edited policy document reads.")
    if numeric:
        decisions = f"The policy decides an amount charged, in {family.fee_unit}."
        naming = "State amounts as plain money amounts; never attach codes or label numbers to amounts."
    else:
        decisions = f"Decision labels the policy must produce: {', '.join(map(str, old.outputs))}."
        naming = "Name every decision so a reader can map it to one of the labels above; use each label word."
    return f"""You are rewriting an internal policy document so it reads like one a person wrote by hand.

Domain: {family.title}.
Facts available about each request:
{fields}
{decisions}

Required style:
{style.guidance(numeric)}

Hard rules:
- Keep the meaning exactly. The reference logic below is the ground truth: for every possible request your text must
  lead to the same decision, including which rule wins when several apply and whether each stated limit is included.
- Keep every number in the unit the original text uses. Do not add, drop or merge rules.
- {naming}
- Write it as the real document: do not call the texts old or new versions, and never mention rewriting, styles,
  labels, numbering of outcomes or the reference logic. No emojis.
- Never show code, the reference logic, variable names with underscores, or comparison symbols such as >= or ==.
- Sentences that decide nothing (filing notes, reminders) may be kept, reworded or dropped.
- {relation}

Original old version:
<<<
{old.text}
>>>
Reference logic for the old version (for you only):
<<<
{old.reference}>>>

Original new version:
<<<
{new.text}
>>>
Reference logic for the new version (for you only):
<<<
{new.reference}>>>

Reply with exactly two blocks and nothing else:
<old_policy>
...the rewritten old version...
</old_policy>
<new_policy>
...the rewritten new version...
</new_policy>"""


_BLOCK = re.compile(r"<(old|new)_policy>\s*(.*?)\s*</\1_policy>", re.DOTALL)
_CODE_LEAK = re.compile(r"case\[|def decide|```|\breturn\b|==|>=|<=|!=")


def parse_rewrite(reply: str, field_names: Iterable[str]) -> tuple[str, str] | str:
    """Return (old, new) rewritten texts, or a rejection reason."""
    blocks: dict[str, list[str]] = {}
    for name, body in _BLOCK.findall(reply):
        blocks.setdefault(name, []).append(body.strip())
    if sorted(blocks) != ["new", "old"] or any(len(v) != 1 or not v[0] for v in blocks.values()):
        return "format"
    texts = blocks["old"][0], blocks["new"][0]
    names = [name for name in field_names if "_" in name]
    for text in texts:
        if _CODE_LEAK.search(text) or any(name in text for name in names):
            return "code_leak"
    return texts


def verification_error(program: str | None, tree: RuleTree, cases: list[Case]) -> str | None:
    """Compare a compiled program with the canonical tree on every case of the grid."""
    if program is None:
        return "extraction"
    result = run_rule(program, cases)
    if not result.ok or any(result.case_errors):
        return "execution"
    expected = [tree.decide(case) for case in cases]
    if [(type(v), v) for v in result.outputs] != [(type(v), v) for v in expected]:
        return "oracle_mismatch"
    return None


# ---------------------------------------------------------------------------------------------------------------
# Backends.

OPEN_WEIGHT = re.compile(r"(gpt-oss|qwen|deepseek|kimi|llama|mistral|ministral|gemma|glm)", re.IGNORECASE)
PROVIDERS = {
    # name: (default base URL, key env var, base-URL override env var)
    "nebius": ("https://api.studio.nebius.com/v1", "NEBIUS_API_KEY", "NEBIUS_BASE_URL"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OPENROUTER_BASE_URL"),
}


class PaidMeter:
    """Accumulate the price of paid calls and refuse a call once the reserved ceiling could be crossed."""

    def __init__(self, ceiling_usd: Decimal, usd_per_m_in: Decimal, usd_per_m_out: Decimal, max_tokens: int):
        self.ceiling = Decimal(ceiling_usd)
        self.price_in = Decimal(usd_per_m_in)
        self.price_out = Decimal(usd_per_m_out)
        self.max_tokens = max_tokens
        self.spent = Decimal(0)
        self.lock = threading.Lock()

    def worst_case(self, prompt: str) -> Decimal:
        # Overestimate input tokens as bytes/3, output at the token ceiling.
        return (Decimal(len(prompt.encode()) // 3 + 64) * self.price_in
                + Decimal(self.max_tokens) * self.price_out) / Decimal(1_000_000)

    def admit(self, prompt: str) -> Decimal:
        with self.lock:
            hold = self.worst_case(prompt)
            if self.spent + hold > self.ceiling:
                raise BackendError("paid ceiling reached")
            self.spent += hold
            return hold

    def settle(self, hold: Decimal, usage: dict | None) -> None:
        with self.lock:
            self.spent -= hold
            if usage is None:  # uncertain call: keep the worst case
                self.spent += hold
                return
            self.spent += (Decimal(usage.get("prompt_tokens", 0)) * self.price_in
                           + Decimal(usage.get("completion_tokens", 0)) * self.price_out) / Decimal(1_000_000)


class ChatModel:
    """One open-weight chat model behind the cached, reserve-before-send client."""

    def __init__(self, spec: str, client: CachedChat, meter: PaidMeter | None = None):
        self.spec = spec
        self.client = client
        self.meter = meter

    def __call__(self, prompt: str, seed: int = 0, think: str | None = None) -> str:
        if think is not None and self.client.api_style == "ollama":
            client = self._variant(think)
        else:
            client = self.client
        cached = client.cached_reply(prompt, seed)
        if cached is not None or self.meter is None:
            return cached if cached is not None else client.chat(prompt, seed)
        hold = self.meter.admit(prompt)
        usage = None
        try:
            reply = client.chat(prompt, seed)
            path = client.cache_dir / f"{client._identity(prompt, seed)[3]}.json"
            usage = json.loads(path.read_text()).get("usage", {})
            return reply
        finally:
            self.meter.settle(hold, usage)

    def _variant(self, think: str) -> CachedChat:
        c = self.client
        return CachedChat(c.url, c.model, c.cache_dir.parent, c.timeout, api_style=c.api_style, key=c.key,
                          think=think, max_tokens=c.max_tokens)


def make_backend(spec: str, cache_dir: Path, *, timeout: float = 600, max_tokens: int = 4096,
                 think: str | None = "low", meter: PaidMeter | None = None) -> ChatModel:
    """spec is provider:model, e.g. ollama:gpt-oss:20b, nebius:openai/gpt-oss-120b, openrouter:qwen/qwen3-235b."""
    provider, _, model = spec.partition(":")
    if not model or not OPEN_WEIGHT.search(model):
        raise ValueError(f"{spec}: only open-weight models may generate training data (AGENTS.md rule 5)")
    if provider == "ollama":
        client = CachedChat("http://localhost:11434/api/chat", model, cache_dir, timeout, api_style="ollama",
                            think=think, max_tokens=max_tokens)
        return ChatModel(spec, client)
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider}")
    if meter is None:
        raise ValueError(f"{provider} is paid: pass a PaidMeter sized to the ledger reservation")
    base_url, key_env, url_env = PROVIDERS[provider]
    key = os.environ.get(key_env)
    if not key:
        raise ValueError(f"{key_env} is not set")
    url = os.environ.get(url_env, base_url).rstrip("/") + "/chat/completions"
    client = CachedChat(url, model, cache_dir, timeout, api_style="openai", key=key, max_tokens=max_tokens)
    return ChatModel(spec, client, meter)


# ---------------------------------------------------------------------------------------------------------------
# Batched pipeline. `generate` maps a list of requests {"prompt", "effort"} to replies (None for a failed call),
# so the same pipeline runs on local Ollama threads or on a Modal vLLM batch.

REWRITE_TEMPERATURE = 0.7  # compile requests are greedy
Generate = Callable[[list[dict]], list[str | None]]


@dataclass
class Attempt:
    scenario_id: str
    split: str
    family: str
    shape: str
    edit_kind: str
    style: str
    rewriter: str
    compiler: str
    prompt_version: str = PROMPT_VERSION
    status: str = "pending"            # accepted | rejected | error
    reason: str | None = None
    old_text: str | None = None
    new_text: str | None = None
    compile: dict = field(default_factory=dict)   # version -> {"attempts": [error | None, ...], "passed_on"}
    control: dict | None = None                   # version -> verification error on the ORIGINAL prose


@dataclass(frozen=True)
class Job:
    scenario: Scenario
    style: Style
    control: bool


def plan_jobs(scenarios: Iterable[Scenario], seed: int, control_every: int = 4) -> list[Job]:
    rng = Random(f"{PROMPT_VERSION}/{seed}")
    jobs = []
    for index, scenario in enumerate(scenarios):
        _check_rewritable(scenario)
        jobs.append(Job(scenario, draw_style(rng), index % control_every == 0))
    return jobs


def run_batched(jobs: list[Job], generate: Generate, rewriter: str, compiler: str,
                efforts: tuple[str, ...] = ("low", "medium")) -> list[Attempt]:
    """Rewrite, back-compile and verify every job; a version that fails at one effort is retried at the next."""
    records, contexts = [], []
    for job in jobs:
        scenario = job.scenario
        _check_rewritable(scenario)
        amendment = scenario.amendment()
        records.append(Attempt(scenario.id, scenario.family.split, scenario.family.name, scenario.family.shape,
                               scenario.edit_kind, job.style.id, rewriter, compiler))
        contexts.append((amendment, list(scenario.family.cases()),
                         {"old": scenario.old, "new": scenario.new}))

    # Phase 1: rewrites, plus control compiles of the original prose.
    requests, slots = [], []
    for index, (job, (amendment, _, _)) in enumerate(zip(jobs, contexts)):
        requests.append({"prompt": rewrite_prompt(job.scenario, amendment.old, amendment.new, job.style),
                         "effort": "low", "temperature": REWRITE_TEMPERATURE})
        slots.append(("rewrite", index, None))
        if job.control:
            for name in ("old", "new"):
                view = getattr(amendment, name).compiler_view()
                requests.append({"prompt": compiler_prompt(view), "effort": efforts[0]})
                slots.append(("control", index, name))
    replies = generate(requests)
    views: dict[tuple[int, str], dict] = {}
    for (kind, index, name), reply in zip(slots, replies, strict=True):
        record = records[index]
        amendment, cases, trees = contexts[index]
        if kind == "control":
            record.control = record.control or {}
            record.control[name] = ("backend" if reply is None else
                                    verification_error(extract_program(reply), trees[name], cases))
            continue
        if reply is None:
            record.status, record.reason = "error", "rewriter backend"
            continue
        parsed = parse_rewrite(reply, [f.name for f in amendment.old.schema])
        if isinstance(parsed, str):
            record.status, record.reason = "rejected", parsed
            continue
        record.old_text, record.new_text = parsed
        for name, text in zip(("old", "new"), parsed):
            views[(index, name)] = {**getattr(amendment, name).compiler_view(), "policy": text}
            record.compile[name] = {"attempts": [], "passed_on": None}

    # Phase 2+: back-compile the rewritten prose; retry failures at the next effort.
    open_keys = list(views)
    for level, effort in enumerate(efforts):
        if not open_keys:
            break
        replies = generate([{"prompt": compiler_prompt(views[key]), "effort": effort} for key in open_keys])
        still_open = []
        for key, reply in zip(open_keys, replies, strict=True):
            index, name = key
            _, cases, trees = contexts[index]
            error = "backend" if reply is None else verification_error(extract_program(reply), trees[name], cases)
            check = records[index].compile[name]
            check["attempts"].append(error)
            if error is None:
                check["passed_on"] = level
            else:
                still_open.append(key)
        open_keys = still_open

    for record in records:
        if record.status != "pending":
            continue
        failed = [name for name in ("old", "new") if record.compile[name]["passed_on"] is None]
        if failed:
            record.status = "rejected"
            record.reason = f"{failed[0]}: {record.compile[failed[0]]['attempts'][-1]}"
        else:
            record.status = "accepted"
    return records


def threaded_generate(rewriter: ChatModel, compiler: ChatModel, workers: int = 2) -> Generate:
    """Local route: cached, reserve-before-send calls on a small thread pool."""
    def generate(requests: list[dict]) -> list[str | None]:
        def one(request):
            model = rewriter if "temperature" in request else compiler
            try:
                return model(request["prompt"], 0, request.get("effort"))
            except BackendError:
                return None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, requests))
    return generate


def load_attempts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_attempts(path: Path, records: list[Attempt]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
