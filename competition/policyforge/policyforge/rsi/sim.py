"""Self-Improvement Memory (SIM) store for PolicyForge.

Stores structured improvement trajectories `(failure_tags, track, operator_type, params,
cost, metrics_before, metrics_after, verdict, lesson, guardrail)` in an append-only JSONL
file so orchestrators and subagents retrieve proven operators and avoid known failure modes.

Optional fields: `scope` (one of VALID_SCOPES; entries without it normalize to "domain") says how
far a lesson generalizes, and `guard_ref` (a repo-relative test/check reference) names the
automated guard that enforces it. A universal loss without a guard_ref is an open guard gap.
"""

from __future__ import annotations

import fcntl
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SIM_SCHEMA_VERSION = "policyforge-sim-v1"
VALID_VERDICTS: frozenset[str] = frozenset({"win", "mixed", "loss", "inconclusive"})
VALID_SCOPES: frozenset[str] = frozenset({"universal", "model_family", "domain"})
DEFAULT_SCOPE = "domain"
VALID_TRACKS: frozenset[str] = frozenset({
    "ft-meta",
    "ft-mistral",
    "ft-hf",
    "ft-gpt-oss",
    "ft-gemma",
    "ft-nemotron",
    "ft-inkling",
    "common",
})

REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version",
    "id",
    "recorded_at",
    "track",
    "run_id",
    "source_ref",
    "failure_tags",
    "operator_type",
    "hypothesis",
    "params",
    "cost",
    "metrics_before",
    "metrics_after",
    "verdict",
    "lesson",
    "guardrail",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-_\.=]{16,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"\b(?:api_key|secret_key|access_token|refresh_token|auth_token|bearer_token|private_key|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{6,}", re.I),
)

_CREDENTIAL_KEY_RE = re.compile(
    r"^(?:.*_)?(?:api_key|secret|secret_key|access_token|refresh_token|auth_token|bearer_token|password|passwd|private_key|hf_token|client_secret|credential)$",
    re.I,
)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")

# Home directories may contain spaces ("/Users/Alice Smith/..." or bare "/Users/Alice Smith").
_PERSONAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/Users/[^/\r\n]+(?:/|$)"),
    re.compile(r"/home/[^/\r\n]+(?:/|$)"),
    re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/:*?\"<>|\r\n]+(?:[\\/]|$)"),
)
# A key is echoed in an error message only when it cannot plausibly carry a secret: short lowercase snake_case.
_SAFE_KEY_RE = re.compile(r"[a-z][a-z_]{0,31}")


def _normalize_key_snake(key: str) -> str:
    s = key.strip().replace("-", "_")
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", s).lower()


class SIMValidationError(ValueError):
    """Raised when a SIM entry fails schema, numerical, secret, or uniqueness checks."""


def _is_sequence(obj: Any) -> bool:
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def _safe_key(key: Any) -> str:
    """A key fit for an error message; anything that could carry a secret is redacted."""
    return key if isinstance(key, str) and _SAFE_KEY_RE.fullmatch(key) else "<redacted>"


def _join(path: str, key: Any) -> str:
    return f"{path}.{_safe_key(key)}" if path else _safe_key(key)


def _walk_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _walk_strings(v)
    elif _is_sequence(obj):
        for item in obj:
            yield from _walk_strings(item)


def _check_secret_strings(obj: Any, label: str) -> None:
    """Secret tokens and personal paths anywhere in keys or values. Run before any check that echoes input."""
    for text in _walk_strings(obj):
        if any(pat.search(text) for pat in _SECRET_PATTERNS):
            raise SIMValidationError(f"{label} contains a secret-like token; refused")
        if any(pat.search(text) for pat in _PERSONAL_PATH_PATTERNS):
            raise SIMValidationError(f"{label} contains a personal path; use repo-relative paths only")


def _check_structured_credentials(obj: Any, path: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_norm = _normalize_key_snake(str(k))
            subpath = _join(path, k)
            if _CREDENTIAL_KEY_RE.match(key_norm):
                if v is not None and not (isinstance(v, str) and not v.strip()):
                    raise SIMValidationError("SIM entry contains a populated credential-bearing field; refused")
            _check_structured_credentials(v, subpath)
    elif _is_sequence(obj):
        for idx, item in enumerate(obj):
            _check_structured_credentials(item, f"{path}[{idx}]")


def _check_finite_numbers(obj: Any, path: str = "") -> None:
    """Refuse NaN/inf/overflowing ints anywhere. Never echoes the value."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        try:
            ok = math.isfinite(obj)
        except OverflowError:
            ok = False
        if not ok:
            raise SIMValidationError(f"non-finite numeric value at {path or 'root'}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_finite_numbers(v, _join(path, k))
    elif _is_sequence(obj):
        for idx, item in enumerate(obj):
            _check_finite_numbers(item, f"{path}[{idx}]")


def compute_deltas(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    """Compute exact numeric `after - before` deltas across shared metric keys."""
    deltas: dict[str, float] = {}
    for key in sorted(set(before) & set(after)):
        b_val, a_val = before[key], after[key]
        if isinstance(b_val, bool) or isinstance(a_val, bool):
            continue
        if isinstance(b_val, (int, float)) and isinstance(a_val, (int, float)):
            try:
                if math.isfinite(b_val) and math.isfinite(a_val):
                    diff = float(a_val) - float(b_val)
                    if not math.isfinite(diff):
                        raise SIMValidationError("derived SIM delta is not finite")
                    deltas[key] = round(diff, 6)
            except OverflowError as exc:
                raise SIMValidationError("derived SIM delta is not finite") from exc
    return deltas


def validate_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one SIM entry; returns a clean copy with computed deltas."""
    if not isinstance(entry, dict):
        raise SIMValidationError("SIM entry must be a JSON object")
    # Hygiene first: later messages may name fields, so secrets and personal paths are refused before them.
    _check_secret_strings(entry, "SIM entry")
    _check_structured_credentials(entry)
    _check_finite_numbers(entry)
    missing = [f for f in REQUIRED_FIELDS if f not in entry]
    if missing:
        raise SIMValidationError(f"SIM entry missing required fields: {', '.join(missing)}")
    if entry["schema_version"] != SIM_SCHEMA_VERSION:
        raise SIMValidationError(f"unsupported schema_version; expected {SIM_SCHEMA_VERSION!r}")
    if not isinstance(entry["id"], str) or not entry["id"].strip():
        raise SIMValidationError("SIM entry id must be a non-empty string")
    if entry["track"] not in VALID_TRACKS:
        raise SIMValidationError(f"invalid track; expected one of {sorted(VALID_TRACKS)}")
    if entry["verdict"] not in VALID_VERDICTS:
        raise SIMValidationError(f"invalid verdict; expected one of {sorted(VALID_VERDICTS)}")
    if not isinstance(entry["failure_tags"], list) or not entry["failure_tags"] or any(
        not isinstance(t, str) or not t.strip() for t in entry["failure_tags"]
    ):
        raise SIMValidationError("failure_tags must be a non-empty list of non-empty strings")
    for dict_field in ("params", "cost", "metrics_before", "metrics_after"):
        if not isinstance(entry[dict_field], dict):
            raise SIMValidationError(f"{dict_field} must be a dict")
    for str_field in ("recorded_at", "run_id", "source_ref", "operator_type", "hypothesis", "lesson", "guardrail"):
        if not isinstance(entry[str_field], str) or not entry[str_field].strip():
            raise SIMValidationError(f"{str_field} must be a non-empty string")
    scope = entry.get("scope")
    if scope is not None and (not isinstance(scope, str) or scope not in VALID_SCOPES):
        raise SIMValidationError(f"invalid scope; expected one of {sorted(VALID_SCOPES)}")
    guard_ref = entry.get("guard_ref")
    if guard_ref is not None and (not isinstance(guard_ref, str) or not guard_ref.strip()):
        raise SIMValidationError("guard_ref must be None or a non-empty string")

    # Rule 7 provenance guard: held checkpoints and single-seed screens cannot be recorded as proven wins.
    params = entry["params"]
    held = bool(entry.get("held") or params.get("held"))
    evidence_tier = str(entry.get("evidence_tier") or params.get("evidence_tier") or "").strip().lower()
    has_eval_seeds = ("eval_seeds" in entry) or ("eval_seeds" in params)
    eval_seeds = entry.get("eval_seeds") if "eval_seeds" in entry else params.get("eval_seeds")
    validated_seeds: list[int] | None = None
    if has_eval_seeds and eval_seeds is not None:
        if not isinstance(eval_seeds, list) or not eval_seeds:
            raise SIMValidationError(
                f"eval_seeds must be a non-empty list of integer seed IDs, got {type(eval_seeds).__name__}"
            )
        parsed_seeds: list[int] = []
        for s in eval_seeds:
            if isinstance(s, bool) or not isinstance(s, int):
                raise SIMValidationError(
                    f"eval_seeds entries must be integers (not strings/bools), got {type(s).__name__}"
                )
            parsed_seeds.append(s)
        validated_seeds = parsed_seeds

    if entry["verdict"] == "win":
        if held or evidence_tier == "held_regression":
            raise SIMValidationError("held checkpoint cannot be recorded with verdict='win'; use 'mixed' or 'loss'")
        if evidence_tier == "single_seed_screen":
            raise SIMValidationError(
                "single-seed screen cannot be recorded with verdict='win'; use 'inconclusive' until multi-seed confirmed"
            )
        if evidence_tier != "data_pipeline":
            if validated_seeds is None or len(set(validated_seeds)) < 2:
                raise SIMValidationError(
                    f"verdict='win' requires eval_seeds with >=2 distinct integer seeds (or evidence_tier='data_pipeline'); "
                    f"got eval_seeds={validated_seeds!r}"
                )

    normalized = dict(entry)
    normalized["scope"] = scope if scope is not None else DEFAULT_SCOPE
    normalized["failure_tags"] = list(dict.fromkeys(t.strip() for t in entry["failure_tags"]))
    normalized["deltas"] = compute_deltas(entry["metrics_before"], entry["metrics_after"])
    return normalized


def load_sim(path: Path) -> list[dict[str, Any]]:
    """Load and validate all entries from a SIM JSONL file."""
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SIMValidationError(f"{path.name}:{lineno}: invalid JSON: {exc.msg}") from exc
        clean = validate_entry(obj)
        if clean["id"] in seen_ids:
            raise SIMValidationError(f"{path.name}:{lineno}: duplicate SIM id {clean['id']!r}")
        seen_ids.add(clean["id"])
        entries.append(clean)
    return entries


def append_sim(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically append a SIM entry under an exclusive file lock."""
    clean = validate_entry(entry)
    line = json.dumps(clean, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            existing = load_sim(path)
            if any(row["id"] == clean["id"] for row in existing):
                raise SIMValidationError(f"duplicate SIM id {clean['id']!r}")
            if path.is_file() and path.stat().st_size > 0:
                with path.open("rb") as handle:
                    handle.seek(-1, 2)
                    if handle.read(1) != b"\n":
                        line = "\n" + line
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return clean


def _entry_cost_scalar(entry: dict[str, Any]) -> float:
    cost = entry.get("cost") or {}
    usd = float(cost.get("usd") or 0.0)
    credits = float(cost.get("credits") or 0.0)
    cu = float(cost.get("cu") or 0.0)
    # Approximate comparable effort scalar (USD + HF credits + $0.05/CU equivalent).
    return max(0.0, usd + credits + 0.05 * cu)


def _mean_delta(entry: dict[str, Any]) -> float:
    deltas = entry.get("deltas") or compute_deltas(entry["metrics_before"], entry["metrics_after"])
    if not deltas:
        return 0.0
    return sum(deltas.values()) / len(deltas)


def query_sim(
    entries: list[dict[str, Any]],
    *,
    track: str | None = None,
    failure_tags: Iterable[str] | None = None,
    operator_type: str | None = None,
    verdict: str | None = None,
    scope: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Retrieve ranked proven operators and anti-pattern warnings matching a diagnostic signature.

    ``scope`` keeps only entries of that scope; entries without one count as "domain".
    """
    want_tags = {t.strip() for t in (failure_tags or ()) if t and t.strip()}
    scored: list[tuple[tuple[float, ...], dict[str, Any]]] = []
    for entry in entries:
        if operator_type is not None and entry["operator_type"] != operator_type:
            continue
        if verdict is not None and entry["verdict"] != verdict:
            continue
        if scope is not None and (entry.get("scope") or DEFAULT_SCOPE) != scope:
            continue
        entry_tags = set(entry["failure_tags"])
        overlap = len(want_tags & entry_tags) if want_tags else 1
        if want_tags and overlap == 0:
            continue
        same_track = 1 if (track is None or entry["track"] == track or entry["track"] == "common") else 0
        exact_track = 1 if (track is not None and entry["track"] == track) else 0
        mean_d = _mean_delta(entry)
        cost = _entry_cost_scalar(entry)
        # Prefer exact track, tag overlap, higher gain, lower cost.
        rank_key = (
            float(exact_track),
            float(same_track),
            float(overlap),
            mean_d if entry["verdict"] == "win" else -abs(mean_d),
            -cost,
            entry["id"],
        )
        scored.append((rank_key, entry))

    wins = [e for _, e in sorted((item for item in scored if item[1]["verdict"] == "win"), key=lambda x: x[0], reverse=True)]
    warnings = [
        e
        for _, e in sorted(
            (item for item in scored if item[1]["verdict"] in ("loss", "mixed")),
            key=lambda x: (x[0][0], x[0][1], x[0][2], 1.0 if x[1]["verdict"] == "loss" else 0.5, x[1]["id"]),
            reverse=True,
        )
    ]
    inconclusive = [e for _, e in scored if e["verdict"] == "inconclusive"]

    return {
        "query": {
            "track": track,
            "failure_tags": sorted(want_tags),
            "operator_type": operator_type,
            "verdict": verdict,
            "scope": scope,
        },
        "total_matches": len(scored),
        "recommended": wins[:limit],
        "warnings": warnings[:limit],
        "inconclusive": inconclusive[:limit],
    }


def render_brief_context(result: dict[str, Any], *, max_wins: int = 4, max_warnings: int = 4) -> str:
    """Render a compact Markdown context block for orchestrator/subagent dispatch briefs."""
    q = result["query"]
    header = f"### SIM Prior Experience (track={q['track'] or 'any'}, tags={','.join(q['failure_tags']) or 'any'})"
    lines = [header]
    wins = result.get("recommended") or []
    warnings = result.get("warnings") or []
    if wins:
        lines.append("**Proven Operators:**")
        for row in wins[:max_wins]:
            deltas = ", ".join(f"{k}:{v:+.4f}" for k, v in sorted((row.get("deltas") or {}).items())[:3])
            lines.append(
                f"- `{row['id']}` ({row['track']}, `{row['operator_type']}`, {row['source_ref']}): "
                f"{row['lesson']} [{deltas or 'n/a'}]"
            )
    else:
        lines.append("**Proven Operators:** none matching yet.")
    if warnings:
        lines.append("**Guardrails / Anti-Patterns (DO NOT REPEAT):**")
        for row in warnings[:max_warnings]:
            lines.append(
                f"- `{row['id']}` ({row['track']}, `{row['operator_type']}`, {row['verdict'].upper()}): "
                f"{row['guardrail']}"
            )
    return "\n".join(lines) + "\n"


def next_sim_id(entries: list[dict[str, Any]]) -> str:
    """Compute the next sequential `SIM-NNN` identifier."""
    highest = 0
    for row in entries:
        m = re.fullmatch(r"SIM-(\d+)", str(row.get("id", "")))
        if m:
            highest = max(highest, int(m.group(1)))
    return f"SIM-{highest + 1:03d}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
