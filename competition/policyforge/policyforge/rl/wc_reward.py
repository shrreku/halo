"""White Circle policy reward for Halo Online DAPO: REST client, reply cache and a timeout guard.

Training-time only. Nothing in `policyforge.eval` or `eval_command` imports this module, so judged evaluation stays
offline and key-free. The reward itself is Halo's native `source: whitecircle` term; `install_guard` wraps its
scorer so that a slow or failing check costs the step at most `timeout_s`, contributes 0 (logged, counted) and a
repeated completion is never paid for twice.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger("policyforge.wc_reward")

HERE = Path(__file__).resolve().parent
POLICY_DEFINITIONS = HERE / "wc_compiler_policies.json"
POLICY_IDS = HERE / "wc_policy_ids.json"
API_VERSION = "2026-06-01"
KEY_VARIABLE = "WHITECIRCLE_API_KEY"
CACHE_VERSION = "pf-wc-reward-v1"


class WcError(RuntimeError):
    """A White Circle call that produced no usable verdict. Never contains the API key."""


def resolve_api_key(env_file: Path | None = None) -> str:
    key = os.environ.get(KEY_VARIABLE, "").strip()
    if key:
        return key
    repo = HERE.parents[1]
    for path in [env_file] if env_file else [repo / "private" / ".env", repo / ".env"]:
        if path and path.is_file():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                name, _, value = line.strip().partition("=")
                if name == KEY_VARIABLE and value.strip():
                    return value.strip().strip("'\"")
    raise WcError(f"{KEY_VARIABLE} not found in the environment or private/.env")


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        for fallback in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
            if Path(fallback).is_file():
                return ssl.create_default_context(cafile=fallback)
        return ssl.create_default_context()


def default_http(method: str, url: str, *, headers: dict[str, str], body: Any = None,
                 timeout: float = 30.0) -> tuple[int, Any]:
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise WcError(f"transport error ({type(exc).__name__})") from None


class WcEventsClient:
    """One non-retrying `POST /api/events` per conversation; returns {policy id: flagged} for the last event."""

    def __init__(self, api_key: str, *, environment_id: str, region: str = "us", timeout: float = 30.0,
                 http_fn: Callable[..., tuple[int, Any]] = default_http):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", api_key or ""):
            raise ValueError("invalid White Circle API key format")
        if region not in {"us", "eu"}:
            raise ValueError("region must be 'us' or 'eu'")
        self._key, self._env, self._timeout, self._http = api_key, environment_id, timeout, http_fn
        self._base = f"https://{region}.whitecircle.com"

    def check_conversation(self, messages: list[dict], *, run_id: str) -> dict[str, bool]:
        events = [{"type": "message", "role": m["role"], "content": m["content"], "event_id": f"e{i}"}
                  for i, m in enumerate(messages) if str(m.get("content", "")).strip()]
        if not events:
            raise WcError("empty conversation")
        body = {"environment_id": self._env, "run_id": run_id, "external_session_id": run_id, "events": events}
        headers = {"Authorization": f"Bearer {self._key}", "whitecircle-version": API_VERSION,
                   "Content-Type": "application/json", "User-Agent": "PolicyForge-WC-Reward/1.0"}
        status, payload = self._http("POST", f"{self._base}/api/events", headers=headers, body=body,
                                     timeout=self._timeout)
        if status != 200 or not isinstance(payload, dict):
            raise WcError(f"HTTP {status}")
        results = {}
        for group in ("messages", "artifacts", "tools", "functions", "agents", "reasoning", "resets"):
            for item in payload.get(group) or []:
                results[item.get("event_id")] = item
        last = results.get(events[-1]["event_id"])
        if not last or last.get("status") != "completed":
            note = (last or {}).get("note") or (last or {}).get("status")
            raise WcError(f"no verdict ({note})")
        policies_raw = last.get("policies")
        if not isinstance(policies_raw, dict) or not policies_raw:
            raise WcError("incomplete verdict (missing or empty policies)")
        parsed: dict[str, bool] = {}
        for pid, info in policies_raw.items():
            if not isinstance(info, dict) or type(info.get("flagged")) is not bool:
                raise WcError(f"malformed policy verdict for {pid!r}")
            parsed[pid] = info["flagged"]
        return parsed


def cache_key(prompt: Any, completion: Any, *, environment_id: str, policies: tuple[str, ...], view: str) -> str:
    blob = json.dumps([CACHE_VERSION, environment_id, list(policies), view, prompt, completion],
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class RewardCache:
    """Append-only JSONL cache of successful verdicts, shared across restarts. Failures are never cached."""

    def __init__(self, path: Path | None):
        self.path = path
        self._data: dict[str, dict] = {}
        if path is not None and path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._data[row["k"]] = row["v"]
                except (ValueError, KeyError):
                    continue

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        self._data[key] = value
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"k": key, "v": value}) + "\n")


class GuardStats:
    FIELDS = ("calls", "cache_hits", "ok", "timeouts", "failures", "latency_s")

    def __init__(self) -> None:
        self.values = dict.fromkeys(self.FIELDS, 0.0)

    def add(self, name: str, amount: float = 1.0) -> None:
        self.values[name] += amount

    def summary(self) -> dict[str, float]:
        live = self.values["ok"] + self.values["timeouts"] + self.values["failures"]
        return {**{k: round(v, 3) for k, v in self.values.items()},
                "mean_live_latency_s": round(self.values["latency_s"] / live, 3) if live else 0.0}


def guard_score_one(inner: Callable[[Any], Awaitable[Any]], *, term: Any, cache: RewardCache,
                    timeout_s: float, stats: GuardStats, make_result: Callable[..., Any],
                    stats_path: Path | None = None) -> Callable[[Any], Awaitable[Any]]:
    """Wrap a scorer's `score_one`: cache by completion, hard timeout, 0 contribution (score None) on failure."""
    policies = tuple(getattr(term, "policies", ()) or getattr(term, "checklist", ()) or ())
    env_id, view = term.environment_id, str(getattr(term, "view", "final"))

    async def guarded(sample: Any) -> Any:
        stats.add("calls")
        key = cache_key(sample.prompt, sample.completion, environment_id=env_id, policies=policies, view=view)
        hit = cache.get(key)
        if hit is not None:
            stats.add("cache_hits")
            return make_result(hit["score"], hit.get("metrics") or {}, detail=hit.get("detail"))
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(inner(sample), timeout=timeout_s)
        except asyncio.TimeoutError:
            stats.add("timeouts")
            stats.add("latency_s", time.monotonic() - started)
            logger.warning("%s: White Circle check exceeded %.0fs; reward contribution 0", term.owner, timeout_s)
            result = make_result(None, {}, error=f"timeout after {timeout_s:g}s")
        else:
            stats.add("latency_s", time.monotonic() - started)
            if result.score is None:
                stats.add("failures")
                logger.warning("%s: White Circle check failed (%s); reward contribution 0", term.owner,
                               result.error)
            else:
                stats.add("ok")
                cache.put(key, {"score": result.score, "metrics": dict(result.metrics), "detail": result.detail})
        if stats_path is not None and int(stats.values["calls"]) % 25 == 0:
            try:
                stats_path.write_text(json.dumps(stats.summary()) + "\n", encoding="utf-8")
            except OSError:
                pass
        return result

    return guarded


def install_guard(*, timeout_s: float | None = None, cache_path: Path | None = None) -> GuardStats:
    """Patch Halo's `WhiteCircleScorer` in this process. Configure through PF_WC_TIMEOUT_S, PF_WC_CACHE and
    PF_WC_STATS so launchers need no new CLI flags."""
    from halo.rewards.scorers.base import ScoreResult  # noqa: PLC0415 - only exists inside the Halo image
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    timeout_s = timeout_s if timeout_s is not None else float(os.environ.get("PF_WC_TIMEOUT_S", "45"))
    env_cache = os.environ.get("PF_WC_CACHE")
    cache = RewardCache(cache_path if cache_path is not None else Path(env_cache) if env_cache else None)
    stats_env = os.environ.get("PF_WC_STATS")
    stats = GuardStats()
    original_init = WhiteCircleScorer.__init__

    def make_result(score, metrics, *, detail=None, error=None):
        return ScoreResult(score, metrics, error=error, detail=detail)

    def init(self, term):
        original_init(self, term)
        self.score_one = guard_score_one(self.score_one, term=term, cache=cache, timeout_s=timeout_s,
                                         stats=stats, make_result=make_result,
                                         stats_path=Path(stats_env) if stats_env else None)

    WhiteCircleScorer.__init__ = init
    return stats
