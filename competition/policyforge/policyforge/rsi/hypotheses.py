"""Validated JSONL backlog for hypotheses and their falsification evidence."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from .sim import (
    SIMValidationError,
    _check_finite_numbers,
    _check_secret_strings,
    _check_structured_credentials,
    utc_now_iso,
)

HYPOTHESIS_SCHEMA_VERSION = "policyforge-hypothesis-v1"
VALID_HYPOTHESIS_SCOPES = frozenset({"universal", "model_family", "domain"})
VALID_HYPOTHESIS_CATEGORIES = frozenset({
    "data", "preference", "rlvr", "distillation", "consolidation", "eval", "architecture", "infra",
})
VALID_HYPOTHESIS_STATUSES = frozenset({"proposed", "active", "validated", "falsified", "deferred"})

_TEXT_FIELDS = ("title", "mechanism", "cheap_falsification_test", "kill_criteria")
_REQUIRED_FIELDS = frozenset({
    "schema_version", "id", "recorded_at", "updated_at", "scope", "category", "status",
    "evidence_refs", *_TEXT_FIELDS,
})
_OPTIONAL_FIELDS = frozenset({"notes", "tags", "model_family"})
_FILTERS = {
    "scope": VALID_HYPOTHESIS_SCOPES,
    "category": VALID_HYPOTHESIS_CATEGORIES,
    "status": VALID_HYPOTHESIS_STATUSES,
}
_ID_PATTERN = re.compile(r"H-(?:[0-9]{3}|[1-9][0-9]{3,})")
_TIMESTAMP_PATTERN = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?"
    r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


class HypothesisValidationError(ValueError):
    """A hypothesis or its backlog failed validation."""


def _check_hygiene(value: Any) -> None:
    try:
        _check_secret_strings(value, "hypothesis")
        _check_structured_credentials(value)
    except SIMValidationError as exc:
        raise HypothesisValidationError(str(exc)) from None
    try:
        _check_finite_numbers(value)
    except SIMValidationError:
        raise HypothesisValidationError("hypothesis contains a non-finite numeric value") from None


def _check_id(value: Any) -> None:
    if not isinstance(value, str) or value == "H-000" or not _ID_PATTERN.fullmatch(value):
        raise HypothesisValidationError("id must be a positive H-NNN identifier")


def _check_timestamp(field: str, value: Any) -> None:
    if isinstance(value, str) and _TIMESTAMP_PATTERN.fullmatch(value):
        try:
            datetime.fromisoformat(value)
            return
        except ValueError:
            pass
    raise HypothesisValidationError(f"{field} must be an ISO 8601 timestamp with a time zone")


def _check_filter(field: str, value: Any) -> None:
    allowed = _FILTERS[field]
    if not isinstance(value, str) or value not in allowed:
        raise HypothesisValidationError(f"invalid {field}; expected one of {', '.join(sorted(allowed))}")


def _is_nonblank_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_string_list(field: str, value: Any) -> None:
    if not isinstance(value, list) or not all(_is_nonblank_string(item) for item in value):
        raise HypothesisValidationError(f"{field} must be a list of non-empty strings")


def validate_hypothesis(entry: dict[str, Any]) -> dict[str, Any]:
    """Validate one record and return a copy of its JSON-compatible data."""
    if not isinstance(entry, dict):
        raise HypothesisValidationError("hypothesis must be a JSON object")
    _check_hygiene(entry)
    missing = _REQUIRED_FIELDS - entry.keys()
    if missing:
        raise HypothesisValidationError(f"missing required fields: {', '.join(sorted(missing))}")
    if entry.keys() - _REQUIRED_FIELDS - _OPTIONAL_FIELDS:
        raise HypothesisValidationError("hypothesis contains unknown fields")
    if entry["schema_version"] != HYPOTHESIS_SCHEMA_VERSION:
        raise HypothesisValidationError(f"expected schema_version {HYPOTHESIS_SCHEMA_VERSION}")
    _check_id(entry["id"])
    for field in ("recorded_at", "updated_at"):
        _check_timestamp(field, entry[field])
    for field in _FILTERS:
        _check_filter(field, entry[field])
    for field in (*_TEXT_FIELDS, "notes", "model_family"):
        if field in entry and not _is_nonblank_string(entry[field]):
            raise HypothesisValidationError(f"{field} must be a non-empty string")
    clean = dict(entry)
    for field in ("evidence_refs", "tags"):
        if field in entry:
            _check_string_list(field, entry[field])
            clean[field] = list(entry[field])
    if entry["status"] in {"validated", "falsified"} and not entry["evidence_refs"]:
        raise HypothesisValidationError("validated and falsified hypotheses require non-empty evidence_refs")
    return clean


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise HypothesisValidationError("duplicate JSON field")
    return obj


def load_hypotheses(path: Path) -> list[dict[str, Any]]:
    """Load a complete snapshot. An absent backlog has no entries."""
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        return []

    entries = []
    seen_ids: set[str] = set()
    with handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                entry = validate_hypothesis(json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object))
                if entry["id"] in seen_ids:
                    raise HypothesisValidationError("duplicate hypothesis id")
            except HypothesisValidationError as exc:
                raise HypothesisValidationError(f"line {line_number}: {exc}") from None
            except (ValueError, RecursionError):
                raise HypothesisValidationError(f"line {line_number}: invalid JSON") from None
            seen_ids.add(entry["id"])
            entries.append(entry)
    return entries


@contextmanager
def _writer_lock(path: Path) -> Iterator[None]:
    # Keep the lock on a stable inode while writers replace the JSONL file itself.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _replace_backlog(path: Path, entries: Iterable[dict[str, Any]]) -> None:
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temporary_path = Path(handle.name)
    try:
        with handle:
            for entry in entries:
                handle.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def next_hypothesis_id(entries: Iterable[dict[str, Any]]) -> str:
    """Return the ID after the maximum allocated ID."""
    highest = max((int(entry["id"][2:]) for entry in entries), default=0)
    return f"H-{highest + 1:03d}"


def append_hypothesis(
    path: Path, entry: dict[str, Any], *, assign_id: bool = False,
) -> dict[str, Any]:
    """Append one record. Assign an omitted ID under the write lock when requested."""
    with _writer_lock(path):
        entries = load_hypotheses(path)
        if assign_id and isinstance(entry, dict) and "id" not in entry:
            entry = {**entry, "id": next_hypothesis_id(entries)}
        clean = validate_hypothesis(entry)
        if any(row["id"] == clean["id"] for row in entries):
            raise HypothesisValidationError("duplicate hypothesis id")
        entries.append(clean)
        _replace_backlog(path, entries)
    return clean


def update_hypothesis_status(
    path: Path,
    hypothesis_id: str,
    status: str,
    *,
    evidence_refs: list[str] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Update status and merge evidence and notes in a single atomic replacement."""
    _check_hygiene([hypothesis_id, status, evidence_refs, notes])
    _check_id(hypothesis_id)
    _check_filter("status", status)
    if evidence_refs is not None:
        _check_string_list("evidence_refs", evidence_refs)
    if notes is not None and not _is_nonblank_string(notes):
        raise HypothesisValidationError("notes must be a non-empty string")

    with _writer_lock(path):
        entries = load_hypotheses(path)
        for index, entry in enumerate(entries):
            if entry["id"] == hypothesis_id:
                break
        else:
            raise HypothesisValidationError("unknown hypothesis id")
        revised = {**entry, "status": status, "updated_at": utc_now_iso()}
        if evidence_refs is not None:
            revised["evidence_refs"] = list(dict.fromkeys([*entry["evidence_refs"], *evidence_refs]))
        if notes is not None:
            previous = entry.get("notes")
            if previous is None:
                revised["notes"] = notes
            elif previous != notes and not previous.endswith("\n\n" + notes):
                revised["notes"] = f"{previous}\n\n{notes}"
        clean = validate_hypothesis(revised)
        entries[index] = clean
        _replace_backlog(path, entries)
    return clean


def query_hypotheses(
    entries: Iterable[dict[str, Any]],
    *,
    scope: str | None = None,
    category: str | None = None,
    status: str | None = None,
    tags: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Return entries matching every supplied filter and tag, in backlog order."""
    supplied = {"scope": scope, "category": category, "status": status}
    filters = {field: value for field, value in supplied.items() if value is not None}
    tag_list = list(tags)
    _check_hygiene([filters, tag_list])
    _check_string_list("tags", tag_list)
    required_tags = frozenset(tag_list)
    for field, value in filters.items():
        _check_filter(field, value)
    return [
        entry for entry in entries
        if all(entry[field] == value for field, value in filters.items())
        and required_tags.issubset(entry.get("tags", []))
    ]


def render_hypotheses_markdown(entries: Iterable[dict[str, Any]]) -> str:
    """Render the matching hypotheses with their tests, criteria and evidence."""
    lines = ["## Hypotheses"]
    for entry in entries:
        labels = [entry["status"], entry["scope"], entry["category"]]
        if "model_family" in entry:
            labels.append(entry["model_family"])
        lines.extend([
            "",
            f"### {entry['id']} · {entry['title']}",
            "",
            " · ".join(labels),
            "",
            f"- **Mechanism.** {entry['mechanism']}",
            f"- **Cheap falsification test.** {entry['cheap_falsification_test']}",
            f"- **Kill criteria.** {entry['kill_criteria']}",
        ])
        if entry["evidence_refs"]:
            lines.append(f"- **Evidence.** {', '.join(entry['evidence_refs'])}")
        if entry.get("tags"):
            lines.append(f"- **Tags.** {', '.join(entry['tags'])}")
        if "notes" in entry:
            lines.extend(["", entry["notes"]])
    if len(lines) == 1:
        lines.extend(["", "No matching hypotheses."])
    return "\n".join(lines)
