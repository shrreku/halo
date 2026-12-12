"""TEACHER-POOL: an unattended, resumable batch factory of C1-verified teacher programs.

For every amendment version, several frontier or open teachers write `decide(case)` plus a short clause list in the
exact prompt our tracks are evaluated on (`compiler_prompt`, zero-shot). Execution is the label: each reply is run in
the C1 sandbox on fresh, deterministic changed/unchanged cases whose truth is the amendment's reference program.

Files under a pool directory (all append-only jsonl, safe to resume or tail):
  calls.jsonl      one started/completed/failed event per paid call (reply, tokens, USD, reservation)
  results.jsonl    one verified verdict per (teacher, amendment, version, sample)
  errors.jsonl     transient failures; those jobs are retried on the next run (bounded by max_attempts)
  pools/           derived by `build_pools` (verified, wrong, pairs, disagreement, hard, quarantine, stats)

Budget: every provider runs against a ledger reservation made through `control/ctl.py budget preflight`; the in-process
`SpendGuard` holds the worst-case cost of each call before sending and refuses once the reservation is exhausted.
`settle` records the measured spend with `ctl.py budget record`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from policyforge.eval.b1 import admissible, exact_value
from policyforge.eval.compile import FENCE, compiler_prompt, extract_program
from policyforge.rules import run_rule, same_output
from policyforge.world.types import Amendment

from .consensus import Rate, Rejected, stratified_cases, verified_outputs
from .sources import FirewallError, check_firewall, get_secret, json_text

GENERATOR_VERSION = "policyforge-teacher-pool-v1"
PROMPT_VERSION = "compiler_prompt/zero_shot"
CONTROL_CTL = Path(__file__).resolve().parents[2] / "control" / "ctl.py"
PROVIDER_URLS = {
    "nebius": "https://api.studio.nebius.com/v1/chat/completions",
    "baseten": "https://inference.baseten.co/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "subq": "https://api.subq.ai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
PROVIDER_KEYS = {"nebius": "NEBIUS_API_KEY", "baseten": "BASETEN_API_KEY", "openai": "OPENAI_API_KEY",
                 "subq": "SUBQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
PROVIDER_TERMS = {
    "nebius": "Nebius Token Factory terms; open-weight model licences apply to outputs",
    "baseten": "Baseten Model APIs terms; open-weight model licences apply to outputs",
    "openai": "OpenAI API terms (owner approved teacher use Dec 9, AGENTS rule 5)",
    "subq": "SubQ API terms (owner approved teacher use Dec 9, AGENTS rule 5); rates unpublished, accounted conservatively",
    "openrouter": "OpenRouter terms plus the upstream model provider's terms (owner approved, AGENTS rule 5)",
}


class BudgetStop(RuntimeError):
    """A provider reservation is exhausted. Pending work stays resumable."""


class CallUncertain(RuntimeError):
    """A request may have been billed; it is never replayed."""


class CallRejected(RuntimeError):
    """The provider refused the call (HTTP status), nothing was billed."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


# ---------------------------------------------------------------- teachers

@dataclass(frozen=True)
class Teacher:
    name: str
    provider: str
    model: str
    rate: Rate
    payload: dict = field(default_factory=dict)
    max_tokens: int = 3072
    token_param: str = "max_tokens"
    variant: str = ""

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.model}" + (f"@{self.variant}" if self.variant else "")


def _price(inp: str, out: str, cached: str | None = None) -> Rate:
    return Rate(Decimal(inp), Decimal(out), Decimal(cached) if cached else None)


# Rates are USD per million tokens from each provider's /models listing or pricing page (Dec 9).
TEACHERS = {t.name: t for t in (
    # Reasoning-on models spend 1.5-3k tokens thinking; at 3072 a third of Muse replies were cut (pilot), so 6144.
    Teacher("muse-spark", "nebius", "meta-models/muse-spark-open", _price("1.25", "4.25", "0.15"), max_tokens=6144),
    Teacher("kimi-k3.1-pro", "nebius", "moonshotai/Kimi-K3.1-Pro", _price("2", "10", "0.2"), max_tokens=6144),
    Teacher("deepseek-v4-pro", "nebius", "deepseek-ai/DeepSeek-V4-Pro-0813", _price("1.32", "3.96", "0.04"),
            {"chat_template_kwargs": {"thinking": False}}),
    Teacher("glm-5.4", "nebius", "zai-org/GLM-5.4", _price("1.4", "4.4", "0.26"),
            {"chat_template_kwargs": {"enable_thinking": False}}),
    Teacher("kimi-k3.1-pro-nt", "nebius", "moonshotai/Kimi-K3.1-Pro", _price("2", "10", "0.2"),
            {"chat_template_kwargs": {"thinking": False}}, variant="no-thinking"),
    Teacher("nemotron-ultra", "nebius", "nvidia/Nemotron-3-Ultra-550b-a55b", _price("1", "3", "0.12")),
    Teacher("nemotron-ultra-nt", "nebius", "nvidia/Nemotron-3-Ultra-550b-a55b", _price("1", "3", "0.12"),
            {"chat_template_kwargs": {"enable_thinking": False}}, variant="no-thinking"),
    Teacher("baseten-kimi-k3", "baseten", "moonshotai/Kimi-K3", _price("3", "15", "0.3")),
    Teacher("baseten-kimi-k3-nt", "baseten", "moonshotai/Kimi-K3", _price("3", "15", "0.3"),
            {"chat_template_kwargs": {"thinking": False}}, variant="no-thinking"),
    Teacher("baseten-deepseek-v4.1-flash", "baseten", "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            _price("0.3", "1.2", "0.006")),
    Teacher("gpt-6.2-sol", "openai", "gpt-6.2-sol", _price("2", "10", "0.1"),
            {"reasoning_effort": "low"}, 4096, "max_completion_tokens"),
    Teacher("gpt-6-luna", "openai", "gpt-6-luna", _price("0.1", "0.5", "0.01"),
            {"reasoning_effort": "low"}, 4096, "max_completion_tokens"),
    # v2 teachers (owner request Dec 9). SubQ publishes no rates: the accounting rate is a conservative guess and the
    # cap is what protects the budget.
    Teacher("gpt-6.2-astra", "openai", "gpt-6.2-astra", _price("8", "40", "0.4"),
            {"reasoning_effort": "low"}, 4096, "max_completion_tokens"),
    Teacher("reflection-beam", "nebius", "reflection/beam", _price("0.25", "1", "0.05"), max_tokens=6144),
    Teacher("minimax-m3.1-flash", "nebius", "MiniMaxAI/MiniMax-M3.1-Flash", _price("0.15", "0.6", "0.015"),
            max_tokens=6144),
    Teacher("qwen3.8-27b-nt", "nebius", "Qwen/Qwen3.8-27B", _price("0.45", "3", "0.1"),
            {"chat_template_kwargs": {"enable_thinking": False}}, variant="no-thinking"),
    Teacher("baseten-reflection-beam", "baseten", "reflection/Beam-1.0", _price("0.4", "1.2", "0.04"),
            max_tokens=6144),
    Teacher("baseten-kimi-k3.1-pro-nt", "baseten", "moonshotai/Kimi-K3.1-Pro", _price("2", "10", "0.2"),
            {"chat_template_kwargs": {"thinking": False}}, variant="no-thinking"),
    Teacher("subq-savant-1.4", "subq", "subq-savant-1.4", _price("3", "15"), max_tokens=4096),
    # OpenRouter ":batch" ids return HTTP 404 on chat/completions (batch endpoint only), so standard ids are used.
    Teacher("or-claude-fable-5.2", "openrouter", "anthropic/claude-fable-5.2", _price("8", "40", "0.2"),
            max_tokens=4096),
    Teacher("or-claude-opus-5.5", "openrouter", "anthropic/claude-opus-5.5", _price("4", "20", "0.2"),
            max_tokens=4096),
    Teacher("or-gemini-4-carbon", "openrouter", "google/gemini-4-carbon", _price("4", "20", "0.2"),
            {"reasoning": {"effort": "low"}}, max_tokens=6144),
    Teacher("or-mimo-v2.6-pro", "openrouter", "xiaomi/mimo-v2.6-pro", _price("0.435", "0.87"),
            {"reasoning": {"effort": "low"}}, max_tokens=6144),
    Teacher("or-mimo-v2.6-flash", "openrouter", "xiaomi/mimo-v2.6-flash", _price("0.14", "0.28"), max_tokens=6144),
    Teacher("or-minimax-m4", "openrouter", "minimax/minimax-m4", _price("0.8", "3.1"),
            {"reasoning": {"effort": "low"}}, max_tokens=6144),
    Teacher("or-qwen4-max", "openrouter", "qwen/qwen4-max", _price("1.425", "4.275"),
            {"reasoning": {"effort": "low"}}, max_tokens=6144),
    Teacher("or-qwen4-35b-a3b", "openrouter", "qwen/qwen4-35b-a3b", _price("0.06", "0.36"),
            {"reasoning": {"effort": "low"}}, max_tokens=6144),
    Teacher("or-deepseek-v4.1-flash", "openrouter", "deepseek/deepseek-v4.1-flash", _price("0.05", "0.48"),
            max_tokens=6144),
)}


def find_env_file() -> Path | None:
    """private/.env of this checkout, or of the main checkout when running from a worktree."""
    here = Path(__file__).resolve().parents[2]
    candidates = [Path(p) for p in (os.environ.get("PF_ENV_FILE"),) if p]
    candidates.append(here / "private" / ".env")
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--git-common-dir"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
        if common:
            candidates.append(Path(common).resolve().parent / "private" / ".env")
    except (OSError, subprocess.SubprocessError):
        pass
    return next((path for path in candidates if path.is_file()), None)


def secret(provider: str) -> str | None:
    return get_secret(PROVIDER_KEYS[provider], find_env_file() or Path("/nonexistent"))


def _post(url: str, key: str, payload: dict, timeout: float) -> dict:
    """POST json. Returns the parsed body, raises CallRejected (not billed) or CallUncertain (maybe billed)."""
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "PolicyForge/1.0", "Accept": "application/json"})
    context = None
    if ssl.get_default_verify_paths().cafile is None and Path("/etc/ssl/cert.pem").is_file():
        context = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
            raw = response.read(8_000_001)
    except urllib.error.HTTPError as error:
        body = error.read(400).decode("utf-8", "replace") if error.fp else ""
        raise CallRejected(error.code, re.sub(r"\s+", " ", body.replace(key, "***"))[:200]) from None
    except (OSError, ValueError) as error:
        raise CallUncertain(f"request failed ({type(getattr(error, 'reason', error)).__name__})") from None
    try:
        return json.loads(raw)
    except ValueError:
        raise CallUncertain("unparseable response") from None


# ---------------------------------------------------------------- journal, spend guard

def append_jsonl(path: Path, row: dict) -> None:
    """One O_APPEND write per row, so concurrent pool processes never interleave a line."""
    data = (json_text(row) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)


def read_jsonl_safe(path: Path) -> list[dict]:
    """Rows of a jsonl file; an interrupted last line is dropped, never fatal."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


class SpendGuard:
    """Reserve worst-case cost before every send; replay completed calls from cache; never replay uncertain ones.

    `limits` is the per-provider ceiling for this reservation; `shares` optionally caps a teacher at a fraction of
    its provider's ceiling so one expensive teacher cannot starve the others.
    """

    def __init__(self, path: Path, reservations: dict[str, str], limits: dict[str, Decimal],
                 shares: dict[str, float] | None = None, teachers: dict[str, Teacher] | None = None):
        self.path, self.reservations, self.limits = path, reservations, limits
        self.shares, self.teachers = shares or {}, teachers or TEACHERS
        self.lock = threading.Lock()
        self.calls: dict[str, dict] = {}
        for event in read_jsonl_safe(path):
            self.calls[event["id"]] = {**self.calls.get(event["id"], {}), **event}
        self.used: dict[str, Decimal] = defaultdict(Decimal)
        self.used_by_teacher: dict[str, Decimal] = defaultdict(Decimal)
        for call in self.calls.values():
            if call.get("status") == "failed":
                continue
            amount = Decimal(call.get("usd", call["reserved_usd"]))
            if call["reservation"] == reservations.get(call["provider"]):
                self.used[call["provider"]] += amount
                self.used_by_teacher[call["teacher"]] += amount

    def spent(self, provider: str) -> Decimal:
        return self.used[provider]

    def teacher_limit(self, teacher: Teacher) -> Decimal:
        share = self.shares.get(teacher.name)
        return self.limits[teacher.provider] * Decimal(str(share)) if share is not None else self.limits[teacher.provider]

    def begin(self, key: str, teacher: Teacher, hold: Decimal):
        """Returns the cached completed call, or None after reserving `hold`."""
        with self.lock:
            record = self.calls.get(key)
            if record:
                if record.get("status") == "completed":
                    return record
                if record.get("status") != "failed":
                    raise CallUncertain("previous call has uncertain outcome; replay refused")
            provider = teacher.provider
            if provider not in self.limits or provider not in self.reservations:
                raise BudgetStop(f"no reservation for {provider}")
            if (self.used[provider] + hold > self.limits[provider]
                    or self.used_by_teacher[teacher.name] + hold > self.teacher_limit(teacher)):
                raise BudgetStop(f"{teacher.name}: reservation {self.reservations[provider]} exhausted")
            event = {"id": key, "status": "started", "provider": provider, "teacher": teacher.name,
                     "model": teacher.model, "reservation": self.reservations[provider], "reserved_usd": str(hold),
                     "at": time.time()}
            append_jsonl(self.path, event)
            self.calls[key] = event
            self.used[provider] += hold
            self.used_by_teacher[teacher.name] += hold
            return None

    def finish(self, key: str, teacher: Teacher, reply: str, usage: dict, finish_reason: str | None,
               elapsed: float) -> dict:
        prompt_tokens, completion_tokens = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        cost = teacher.rate.cost(prompt_tokens, completion_tokens, min(cached, prompt_tokens))
        reported = usage.get("cost")
        if isinstance(reported, (int, float)) and not isinstance(reported, bool) and reported > 0:
            cost = max(cost, Decimal(str(reported)))  # OpenRouter reports the billed amount
        with self.lock:
            record = self.calls[key]
            hold = Decimal(record["reserved_usd"])
            event = {"id": key, "status": "completed", "usd": str(cost), "reply": reply, "input_tokens": prompt_tokens,
                     "output_tokens": completion_tokens, "cached_tokens": cached, "finish_reason": finish_reason,
                     "latency_seconds": round(elapsed, 3)}
            append_jsonl(self.path, event)
            self.calls[key] = {**record, **event}
            self.used[teacher.provider] += cost - hold
            self.used_by_teacher[teacher.name] += cost - hold
            return self.calls[key]

    def fail(self, key: str, teacher: Teacher, detail: str) -> None:
        """A rejected call was not billed: release its hold."""
        with self.lock:
            record = self.calls[key]
            append_jsonl(self.path, {"id": key, "status": "failed", "detail": detail[:300]})
            self.calls[key] = {**record, "status": "failed"}
            hold = Decimal(record["reserved_usd"])
            self.used[teacher.provider] -= hold
            self.used_by_teacher[teacher.name] -= hold

    def summary(self) -> dict:
        out: dict[str, dict] = {}
        with self.lock:
            for call in self.calls.values():
                row = out.setdefault(call["teacher"], {"provider": call["provider"], "calls": 0, "uncertain": 0,
                                                       "input_tokens": 0, "output_tokens": 0, "usd": Decimal(0),
                                                       "uncertain_usd": Decimal(0)})
                if call.get("status") == "completed":
                    row["calls"] += 1
                    row["input_tokens"] += call["input_tokens"]
                    row["output_tokens"] += call["output_tokens"]
                    row["usd"] += Decimal(call["usd"])
                elif call.get("status") == "started":
                    row["uncertain"] += 1
                    row["uncertain_usd"] += Decimal(call["reserved_usd"])
        return {name: {**row, "usd": str(row["usd"]), "uncertain_usd": str(row["uncertain_usd"])}
                for name, row in out.items()}

    def spent_by_reservation(self) -> dict[tuple[str, str], Decimal]:
        total: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
        with self.lock:
            for call in self.calls.values():
                if call.get("status") == "failed":
                    continue
                total[(call["provider"], call["reservation"])] += Decimal(call.get("usd", call["reserved_usd"]))
        return dict(total)


class TeacherClient:
    """One chat completion per (teacher, task, sample), cached by request hash in the guard's journal."""

    def __init__(self, guard: SpendGuard, *, timeout: float = 240.0, retries: int = 3, post=_post, sleep=time.sleep):
        self.guard, self.timeout, self.retries, self.post, self.sleep = guard, timeout, retries, post, sleep
        self._keys: dict[str, str | None] = {}

    def key_for(self, provider: str) -> str:
        if provider not in self._keys:
            self._keys[provider] = secret(provider)
        if not self._keys[provider]:
            raise BudgetStop(f"{PROVIDER_KEYS[provider]} is missing")
        return self._keys[provider]

    @staticmethod
    def request(teacher: Teacher, prompt: str) -> dict:
        return {"model": teacher.model, "messages": [{"role": "user", "content": prompt}],
                teacher.token_param: teacher.max_tokens, **teacher.payload}

    def chat(self, teacher: Teacher, prompt: str, call_id: str) -> dict:
        payload = self.request(teacher, prompt)
        key = hashlib.sha256(json_text([GENERATOR_VERSION, call_id, teacher.spec, payload]).encode()).hexdigest()
        hold = teacher.rate.cost(len(prompt.encode("utf-8")) + 1024, teacher.max_tokens)
        cached = self.guard.begin(key, teacher, hold)
        if cached:
            return cached
        started = time.monotonic()
        for attempt in range(self.retries + 1):
            try:
                response = self.post(PROVIDER_URLS[teacher.provider], self.key_for(teacher.provider), payload,
                                     self.timeout)
                break
            except CallRejected as error:
                if error.status in (429, 500, 502, 503, 504, 529) and attempt < self.retries:
                    self.sleep(min(60, 2 ** attempt * 5))
                    continue
                self.guard.fail(key, teacher, str(error))
                raise
        try:
            choice = response["choices"][0]
            reply = choice["message"].get("content")
            usage = response["usage"]
            return self.guard.finish(key, teacher, reply if isinstance(reply, str) else "", usage,
                                     choice.get("finish_reason"), time.monotonic() - started)
        except (KeyError, IndexError, TypeError, ValueError):
            raise CallUncertain("unaccountable response; replay refused") from None


# ---------------------------------------------------------------- tasks and verification sets

@dataclass
class Task:
    id: str
    amendment: Amendment
    version: str
    prompt: str
    meta: dict

    @property
    def view(self):
        return getattr(self.amendment, self.version)


def rights_restricted(row: dict) -> bool:
    """NYPL pages keep source prose: export_pf_realworld withholds them from release, and so must the pools.

    Raw exports label them US-PD with no review flag, so the source host and the licence text are checked too.
    """
    provenance = row.get("provenance") or {}
    host = (urllib.parse.urlsplit(provenance.get("source_url") or "").hostname or "").removeprefix("www.")
    return bool(provenance.get("requires_rights_review")) or host == "nypl.org" or any(
        marker in str(provenance.get("license", "")).lower() for marker in ("new york public library", "nypl"))


def load_amendments(paths: list[Path]) -> list[tuple[dict, str]]:
    """Rows of every amendments.jsonl, minus rights-restricted ones; a directory means its `amendments.jsonl`."""
    rows, seen = [], set()
    for path in paths:
        file = path / "amendments.jsonl" if path.is_dir() else path
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] not in seen and not rights_restricted(row):
                seen.add(row["id"])
                rows.append((row, str(path)))
    return rows


def build_tasks(rows: list[tuple[dict, str]], versions=("new", "old")) -> list[Task]:
    tasks = []
    for row, batch in rows:
        amendment = Amendment.from_dict(row)
        if amendment.split != "train":
            raise ValueError(f"{amendment.id}: only train amendments may feed teachers")
        if rights_restricted(row):
            raise ValueError(f"{amendment.id}: rights-restricted source, withheld from teachers and pools")
        provenance = row.get("provenance") or {}
        for version in versions:
            policy = getattr(amendment, version)
            tasks.append(Task(
                f"{amendment.id}/{version}", amendment, version, compiler_prompt(policy.compiler_view()),
                {"amendment_id": amendment.id, "version": version, "edit_kind": amendment.edit_kind,
                 "family": amendment.family, "output_kind": "number" if policy.outputs == ["number"] else "label",
                 "source_kind": provenance.get("source_kind", "unknown"), "license": provenance.get("license"),
                 "batch": batch}))
    return tasks


def _json_key(case: dict) -> str:
    return json_text(case)


def nonnegative_domain(schema, seed_cases: list[dict]):
    """Predicate keeping cases inside the seed-implied domain: a numeric field whose seeds are all >= 0 stays >= 0."""
    fields = [f.name for f in schema if f.type in ("int", "float")
              and all(isinstance(c.get(f.name), (int, float)) and c[f.name] >= 0 for c in seed_cases)]
    return lambda case: all(case[name] >= 0 for name in fields)


def verification_set(amendment: Amendment, version: str, *, count: int = 200, salt: str = "teacher-pool-v1",
                     extra_cases: list[dict] | tuple = (), seed_domain: bool = False) -> dict:
    """Fresh deterministic cases with truth from the reference programs, tagged changed/unchanged between versions.

    `extra_cases` (e.g. QA counterexample inputs) join the case set; their truth still comes only from the references.
    `seed_domain` drops cases outside the non-negative domain implied by the amendment's own witness cases.
    Raises Rejected when the amendment cannot yield enough witnesses of both kinds.
    """
    seed = int(hashlib.sha256(f"{salt}/{amendment.id}".encode()).hexdigest()[:8], 16)
    seed_cases = [case for pair in amendment.pairs for case in (pair.changed, pair.unchanged)]
    if not seed_cases:
        raise Rejected("amendment has no seed cases")
    schema = amendment.new.schema
    fresh, _ = stratified_cases(schema, seed_cases, (amendment.old.text, amendment.new.text), seed, count)
    original = {_json_key(case) for case in seed_cases}
    cases = list({_json_key(case): case for case in [*fresh, *seed_cases, *extra_cases]}.values())
    if seed_domain:
        keep = nonnegative_domain(schema, seed_cases)
        cases = [case for case in cases if keep(case)]
    old = verified_outputs(amendment.old.reference, cases, amendment.old.outputs)
    new = verified_outputs(amendment.new.reference, cases, amendment.new.outputs)
    roles = ["unchanged" if same_output(a, b) else "changed" for a, b in zip(old, new, strict=True)]
    n_changed = roles.count("changed")
    if amendment.edit_kind != "rewrite" and (n_changed < 4 or roles.count("unchanged") < 4):
        raise Rejected("too few changed or unchanged witnesses")
    expected = old if version == "old" else new
    return {"cases": cases, "expected": expected, "roles": roles,
            "origin": ["original" if _json_key(case) in original else "fresh" for case in cases],
            "outputs": getattr(amendment, version).outputs}


# ---------------------------------------------------------------- verification

FAIL_CATEGORIES = (
    "truncated", "no_code_block", "multiple_code_blocks", "invalid_rule", "runtime_error", "timeout",
    "inadmissible_output", "order_dependent", "numeric_rounding", "wrong_changed_only", "wrong_unchanged_only",
    "wrong_both", "empty_reply",
)


def _count_blocks(reply: str) -> int:
    return len([1 for label, _ in FENCE.findall(reply.replace("\r\n", "\n")) if label.lower() in {"python", "py", ""}])


def verify_reply(reply: str, vset: dict, finish_reason: str | None = None, *, max_examples: int = 3) -> dict:
    """Run the reply's rule in C1 against the verification set. Execution decides, never the text."""
    result = {"passed": False, "category": None, "n_cases": len(vset["cases"]), "fail_changed": 0,
              "fail_unchanged": 0, "examples": [], "program": None}
    if not reply.strip():
        result["category"] = "truncated" if finish_reason == "length" else "empty_reply"
        return result
    program = extract_program(reply)
    if program is None:
        blocks = _count_blocks(reply)
        result["category"] = ("truncated" if finish_reason == "length" and blocks == 0 else
                              "multiple_code_blocks" if blocks > 1 else "no_code_block")
        return result
    result["program"] = program
    cases, expected, roles, outputs = vset["cases"], vset["expected"], vset["roles"], vset["outputs"]
    try:
        forward = run_rule(program, cases)
        backward = run_rule(program, cases[::-1]) if forward.ok else None
    except (RecursionError, UnicodeError, ValueError):
        result["category"] = "invalid_rule"
        return result
    if not forward.ok:
        error = forward.error or ""
        result["category"] = "timeout" if "timeout" in error else "invalid_rule"
        result["error"] = error[:200]
        return result
    if backward is None or not backward.ok or any(not exact_value(a, b) for a, b in
                                                 zip(forward.outputs, reversed(backward.outputs), strict=True)):
        result["category"] = "order_dependent"
        return result
    wrong, errors, tolerant_ok = [], 0, True
    for index, (got, want) in enumerate(zip(forward.outputs, expected, strict=True)):
        if forward.case_errors[index]:
            errors += 1
            wrong.append(index)
        elif not admissible(got, outputs):
            wrong.append(index)
            result.setdefault("inadmissible", 0)
            result["inadmissible"] += 1
        elif not exact_value(got, want):
            wrong.append(index)
            tolerant_ok = tolerant_ok and same_output(got, want)
    result["fail_changed"] = sum(roles[i] == "changed" for i in wrong)
    result["fail_unchanged"] = sum(roles[i] == "unchanged" for i in wrong)
    result["n_changed"], result["n_unchanged"] = roles.count("changed"), roles.count("unchanged")
    if not wrong:
        result["passed"] = True
        return result
    result["examples"] = [{"case": cases[i], "expected": expected[i],
                           "observed": None if forward.case_errors[i] else forward.outputs[i],
                           "error": forward.case_errors[i], "role": roles[i]} for i in wrong[:max_examples]]
    if errors == len(wrong) and errors:
        result["category"] = "runtime_error"
    elif result.get("inadmissible") == len(wrong):
        result["category"] = "inadmissible_output"
    elif tolerant_ok and not errors and not result.get("inadmissible"):
        result["category"] = "numeric_rounding"
    elif result["fail_changed"] and result["fail_unchanged"]:
        result["category"] = "wrong_both"
    else:
        result["category"] = "wrong_changed_only" if result["fail_changed"] else "wrong_unchanged_only"
    return result


# ---------------------------------------------------------------- ledger wiring (control/ctl.py)

def canonical_control_dir() -> Path:
    """PF_CONTROL_DIR, else the control/ of the main checkout: a lane worktree's own ledger is not the ledger."""
    if os.environ.get("PF_CONTROL_DIR"):
        return Path(os.environ["PF_CONTROL_DIR"])
    try:
        common = subprocess.run(["git", "-C", str(CONTROL_CTL.parent), "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        if common and (Path(common).resolve().parent / "control" / "ledger.jsonl").is_file():
            return Path(common).resolve().parent / "control"
    except (OSError, subprocess.SubprocessError):
        pass
    return CONTROL_CTL.parent


def ctl(*args: str, control_dir: Path | None = None) -> str:
    env = {**os.environ, "PF_CONTROL_DIR": str(control_dir or canonical_control_dir())}
    done = subprocess.run([sys.executable, str(CONTROL_CTL), *args], capture_output=True, text=True, env=env,
                          timeout=120)
    if done.returncode:
        raise RuntimeError((done.stderr or done.stdout).strip()[:400])
    return done.stdout.strip()


def ledger_entries(control_dir: Path | None = None) -> list[dict]:
    path = (control_dir or canonical_control_dir()) / "ledger.jsonl"
    return read_jsonl_safe(path)


def preflight(run: str, provider: str, amount: float, note: str, control_dir: Path | None = None) -> str:
    return ctl("budget", "preflight", "--run", run, "--provider", provider, "--amount", f"{amount:.2f}",
               "--note", note, control_dir=control_dir)


def settle(run: str, provider: str, amount: Decimal, note: str, control_dir: Path | None = None) -> str:
    """Record measured spend once; a closed run is left alone."""
    for entry in ledger_entries(control_dir):
        if entry["run"] == run and entry["kind"] in ("actual", "release"):
            return f"{run} already settled"
    return ctl("budget", "record", "--run", run, "--provider", provider, "--amount",
               f"{amount.quantize(Decimal('0.01')):.2f}", "--note", note, control_dir=control_dir)


def reservation_amount(run: str, control_dir: Path | None = None) -> Decimal | None:
    for entry in ledger_entries(control_dir):
        if entry["run"] == run and entry["kind"] == "reserve":
            return Decimal(str(entry["amount"]))
    return None


# ---------------------------------------------------------------- the batch run

@dataclass
class RunConfig:
    pool: Path
    teachers: list[Teacher]
    reservations: dict[str, str]          # provider -> ledger run id
    limits: dict[str, Decimal]            # provider -> USD ceiling of that reservation
    shares: dict[str, float] = field(default_factory=dict)
    concurrency: dict[str, int] = field(default_factory=lambda: {"nebius": 16, "baseten": 8, "openai": 8})
    samples: int = 1
    max_attempts: int = 3
    timeout: float = 240.0
    firewall: object | None = None
    extra_cases: dict[str, list[dict]] = field(default_factory=dict)  # amendment id -> extra verification inputs
    seed_domain: bool = False                                          # see verification_set


def _job_id(teacher: Teacher, task: Task, sample: int) -> str:
    return f"{teacher.name}/{task.id}/s{sample}"


def run_pool(config: RunConfig, tasks: list[Task], *, client: TeacherClient | None = None,
             log=lambda message: None, limit_jobs: int | None = None) -> dict:
    """Run every missing (teacher, task, sample) job, task-major so each task gets all teachers early."""
    pool = config.pool
    pool.mkdir(parents=True, exist_ok=True)
    results_path, errors_path = pool / "results.jsonl", pool / "errors.jsonl"
    guard = client.guard if client else SpendGuard(pool / "calls.jsonl", config.reservations, config.limits,
                                                   config.shares, {t.name: t for t in config.teachers})
    client = client or TeacherClient(guard, timeout=config.timeout)
    done = {row["job_id"] for row in read_jsonl_safe(results_path)}
    attempts = Counter(row["job_id"] for row in read_jsonl_safe(errors_path))
    vsets: dict[str, dict | None] = {}
    vlock = threading.Lock()
    stopped: set[str] = set()
    stats = Counter()
    write_lock = threading.Lock()

    def vset_for(task: Task):
        with vlock:
            if task.id not in vsets:
                try:
                    vsets[task.id] = verification_set(task.amendment, task.version,
                                                      extra_cases=config.extra_cases.get(task.amendment.id, ()),
                                                      seed_domain=config.seed_domain)
                except Rejected as error:
                    vsets[task.id] = None
                    append_jsonl(errors_path, {"job_id": f"unverifiable/{task.id}", "error": str(error)[:200],
                                               "kind": "unverifiable"})
            return vsets[task.id]

    def work(teacher: Teacher, task: Task, sample: int):
        job = _job_id(teacher, task, sample)
        vset = vset_for(task)
        if vset is None:
            return "unverifiable"
        try:
            call = client.chat(teacher, task.prompt, f"{task.id}/s{sample}")
        except BudgetStop:
            stopped.add(teacher.name)
            return "budget"
        except CallUncertain as error:
            row = {"job_id": job, "status": "uncertain", "teacher": teacher.name, "error": str(error)[:200]}
            with write_lock:
                append_jsonl(results_path, {**row, **task.meta, "generated_with": [teacher.spec], "passed": False,
                                            "category": "uncertain_call"})
            return "uncertain"
        except CallRejected as error:
            with write_lock:
                append_jsonl(errors_path, {"job_id": job, "teacher": teacher.name, "error": str(error)[:240]})
            return "error"
        verdict = verify_reply(call["reply"], vset, call.get("finish_reason"))
        overlap = []
        if config.firewall is not None:
            try:
                overlap = sorted(config.firewall.overlaps(call["reply"]))
                check_firewall(config.firewall, call["reply"])
            except FirewallError:
                overlap = overlap or ["blocked-marker"]
        row = {"job_id": job, "teacher": teacher.name, "sample": sample, **task.meta, "prompt": task.prompt,
               "reply": call["reply"], "passed": verdict["passed"], "category": verdict["category"],
               "fail_changed": verdict["fail_changed"], "fail_unchanged": verdict["fail_unchanged"],
               "n_cases": verdict["n_cases"], "n_changed": verdict.get("n_changed"),
               "n_unchanged": verdict.get("n_unchanged"), "examples": verdict["examples"],
               "program": verdict["program"], "firewall_overlap": overlap,
               "generated_with": [teacher.spec], "provider": teacher.provider, "model": teacher.model,
               "max_tokens": teacher.max_tokens,
               "reservation": config.reservations.get(teacher.provider), "usd": call["usd"],
               "input_tokens": call["input_tokens"], "output_tokens": call["output_tokens"],
               "finish_reason": call.get("finish_reason"), "latency_seconds": call.get("latency_seconds"),
               "prompt_version": PROMPT_VERSION, "generator_version": GENERATOR_VERSION}
        with write_lock:
            append_jsonl(results_path, row)
        return "pass" if verdict["passed"] else "fail"

    jobs = [(teacher, task, sample) for sample in range(config.samples) for task in tasks
            for teacher in config.teachers
            if _job_id(teacher, task, sample) not in done and attempts[_job_id(teacher, task, sample)]
            < config.max_attempts]
    if limit_jobs is not None:
        jobs = jobs[:limit_jobs]
    log(f"{len(jobs)} jobs to run ({len(done)} already done)")
    pools = {provider: ThreadPoolExecutor(max_workers=config.concurrency.get(provider, 4))
             for provider in {t.provider for t in config.teachers}}
    pending, index, started = set(), 0, time.monotonic()
    window = sum(config.concurrency.get(p, 4) for p in pools) * 3
    try:
        while index < len(jobs) or pending:
            while index < len(jobs) and len(pending) < window:
                teacher, task, sample = jobs[index]
                index += 1
                if teacher.name in stopped:
                    stats["skipped_budget"] += 1
                    continue
                pending.add(pools[teacher.provider].submit(work, teacher, task, sample))
            if not pending:
                continue
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                stats[future.result()] += 1
            total = sum(stats.values())
            if total and total % 50 == 0:
                log(f"{total} done {dict(stats)} elapsed {time.monotonic() - started:.0f}s "
                    f"spend {({p: str(guard.spent(p)) for p in pools})}")
    finally:
        for executor in pools.values():
            executor.shutdown(wait=True, cancel_futures=True)
    return {"stats": dict(stats), "stopped_teachers": sorted(stopped), "spend": guard.summary()}


# ---------------------------------------------------------------- pools and reports

def task_pass_rates(pool: Path) -> dict[str, tuple[int, int]]:
    """(passed, n) per task id over the clean result rows so far."""
    rates: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in read_jsonl_safe(pool / "results.jsonl"):
        if row.get("category") == "uncertain_call" or row.get("firewall_overlap"):
            continue
        rates[f"{row['amendment_id']}/{row['version']}"][0] += bool(row["passed"])
        rates[f"{row['amendment_id']}/{row['version']}"][1] += 1
    return {k: (v[0], v[1]) for k, v in rates.items()}


def hard_first(pool: Path, tasks: list[Task], *, only_hard: bool = False, min_teachers: int = 3) -> list[Task]:
    """Hardest tasks first (lowest pass rate). only_hard keeps tasks where fewer than half pass or teachers disagree."""
    rates = task_pass_rates(pool)
    keep = []
    for task in tasks:
        passed, n = rates.get(task.id, (0, 0))
        if n < min_teachers:
            continue
        if only_hard and passed == n:
            continue
        keep.append((passed / n, -n, task.id, task))
    keep.sort(key=lambda item: item[:3])
    return [item[3] for item in keep]


def _rate(passed: int, total: int) -> float | None:
    return round(passed / total, 4) if total else None


def _group_rates(rows: list[dict], key) -> dict:
    groups: dict = defaultdict(lambda: [0, 0])
    for row in rows:
        groups[key(row)][1] += 1
        groups[key(row)][0] += bool(row["passed"])
    return {str(k): {"passed": p, "n": n, "rate": _rate(p, n)} for k, (p, n) in sorted(groups.items(), key=str)}


def _messages(prompt: str, reply: str | None = None) -> list[dict]:
    turns = [{"role": "user", "content": prompt}]
    return turns + ([{"role": "assistant", "content": reply}] if reply is not None else [])


def build_pools(pool: Path, *, hard_threshold: float = 0.5) -> dict:
    """Derive the training pools and report tables from results.jsonl. Idempotent; rewrites pools/."""
    rows = [r for r in read_jsonl_safe(pool / "results.jsonl") if r.get("category") != "uncertain_call"]
    out = pool / "pools"
    out.mkdir(exist_ok=True)
    clean = [r for r in rows if not r.get("firewall_overlap")]
    quarantine = [r for r in rows if r.get("firewall_overlap")]
    verified = [r for r in clean if r["passed"]]
    wrong = [r for r in clean if not r["passed"]]

    def write(name: str, items: list[dict]):
        (out / name).write_text("".join(json_text(item) + "\n" for item in items), encoding="utf-8")

    def common(row):
        return {"job_id": row["job_id"], "amendment_id": row["amendment_id"], "version": row["version"],
                "license": row.get("license"), "teacher": row["teacher"], "edit_kind": row["edit_kind"], "output_kind": row["output_kind"],
                "source_kind": row["source_kind"], "generated_with": row["generated_with"],
                "prompt_version": row["prompt_version"]}

    seen_programs, sft = set(), []
    for row in verified:
        fingerprint = (row["amendment_id"], row["version"], re.sub(r"\s+", "", row["program"] or ""))
        sft.append({**common(row), "messages": _messages(row["prompt"], row["reply"]), "program": row["program"],
                    "duplicate_program": fingerprint in seen_programs})
        seen_programs.add(fingerprint)
    write("verified.jsonl", sft)
    write("wrong.jsonl", [{**common(r), "messages": _messages(r["prompt"], r["reply"]), "category": r["category"],
                           "fail_changed": r["fail_changed"], "fail_unchanged": r["fail_unchanged"],
                           "n_cases": r["n_cases"], "counterexamples": r["examples"]} for r in wrong])

    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in clean:
        by_task[f"{row['amendment_id']}/{row['version']}"].append(row)
    pairs, disagreement, hard = [], [], []
    for task_id, group in sorted(by_task.items()):
        good = [r for r in group if r["passed"]]
        bad = [r for r in group if not r["passed"]]
        entry = {"task": task_id, "n_teachers": len({r["teacher"] for r in group}),
                 "passed": sorted({r["teacher"] for r in good}), "failed": sorted({r["teacher"] for r in bad}),
                 "failure_categories": dict(Counter(r["category"] for r in bad)),
                 "pass_rate": _rate(len(good), len(group)), "edit_kind": group[0]["edit_kind"]}
        if good and bad:
            disagreement.append(entry)
            used = set()
            for loser in bad:
                if loser["category"] in used and len(used) >= 3:
                    continue
                used.add(loser["category"])
                winner = min(good, key=lambda r: abs(len(r["reply"]) - len(loser["reply"])))
                pairs.append({"prompt": _messages(winner["prompt"]), "chosen": [_messages(winner["prompt"], winner["reply"])[1]],
                              "rejected": [_messages(loser["prompt"], loser["reply"])[1]],
                              "meta": {**common(winner), "chosen_teacher": winner["teacher"],
                                       "rejected_teacher": loser["teacher"], "failure_category": loser["category"],
                                       "counterexamples": loser["examples"],
                                       "generated_with": sorted({*winner["generated_with"], *loser["generated_with"]})}})
        if entry["pass_rate"] is not None and entry["pass_rate"] <= hard_threshold:
            hard.append({**entry, "all_failed": not good,
                         "counterexamples": [e for r in bad for e in r["examples"]][:4]})
    write("pairs.jsonl", pairs)
    write("disagreement.jsonl", disagreement)
    write("hard.jsonl", hard)
    write("quarantine.jsonl", [{**common(r), "firewall_overlap": r["firewall_overlap"], "passed": r["passed"]}
                               for r in quarantine])

    teachers = {}
    for name, group in sorted(_split(clean, "teacher").items()):
        passed = [r for r in group if r["passed"]]
        usd = sum(Decimal(r["usd"]) for r in group)
        teachers[name] = {"n": len(group), "verified": len(passed), "rate": _rate(len(passed), len(group)),
                          "usd": str(usd.quantize(Decimal("0.0001"))),
                          "verified_per_usd": round(len(passed) / float(usd), 1) if usd else None,
                          "usd_per_verified": round(float(usd) / len(passed), 4) if passed else None,
                          "mean_output_tokens": round(sum(r["output_tokens"] for r in group) / len(group), 1),
                          "failure_categories": dict(Counter(r["category"] for r in group if not r["passed"])),
                          "by_edit_kind": _group_rates(group, lambda r: r["edit_kind"]),
                          "by_version": _group_rates(group, lambda r: r["version"])}
    mechanism = {name: _group_rates(group, lambda r: r["teacher"]) for name, group in
                 sorted(_split(clean, "edit_kind").items())}
    stats = {
        "rows": len(rows), "clean_rows": len(clean), "quarantined": len(quarantine), "verified": len(verified),
        "wrong": len(wrong), "tasks": len(by_task), "preference_pairs": len(pairs),
        "disagreement_tasks": len(disagreement), "hard_tasks": len(hard),
        "tasks_with_a_verified_program": sum(any(r["passed"] for r in g) for g in by_task.values()),
        "tasks_with_at_least_4_teachers": sum(len({r["teacher"] for r in g}) >= 4 for g in by_task.values()),
        "amendments_with_verified_new_and_old": len({k.rsplit("/", 1)[0] for k, g in by_task.items()
                                                      if any(r["passed"] for r in g)
                                                      and any(r["passed"] for r in by_task.get(
                                                          k.rsplit('/', 1)[0] + '/' + ('old' if k.endswith('/new') else 'new'), []))}),
        "per_teacher": teachers, "per_mechanism_by_teacher": mechanism,
        "per_output_kind": _group_rates(clean, lambda r: r["output_kind"]),
        "per_source_kind": _group_rates(clean, lambda r: r["source_kind"]),
        "per_version": _group_rates(clean, lambda r: r["version"]),
        "failure_categories": dict(Counter(r["category"] for r in wrong)),
        "generated_with": sorted({g for r in rows for g in r["generated_with"]}),
        "total_usd": str(sum((Decimal(r["usd"]) for r in rows), Decimal(0)).quantize(Decimal("0.0001"))),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def _split(rows: list[dict], key: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def pilot_decision(pool: Path, names: list[str], *, min_rate: float = 0.05, min_n: int = 10) -> dict:
    """Stop rule: a teacher under `min_rate` verified on at least `min_n` pilot items is dropped."""
    rows = [r for r in read_jsonl_safe(pool / "results.jsonl") if r.get("category") != "uncertain_call"]
    decision = {}
    for name in names:
        group = [r for r in rows if r["teacher"] == name]
        passed = sum(bool(r["passed"]) for r in group)
        rate = _rate(passed, len(group))
        keep = len(group) < min_n or (rate or 0) >= min_rate
        decision[name] = {"n": len(group), "verified": passed, "rate": rate, "keep": keep,
                          "reason": None if keep else f"verified rate {rate} < {min_rate} on {len(group)} items"
                          if len(group) >= min_n else "insufficient pilot items"}
    return decision
