"""Immutable JSONL-backed Candidate Registry and deterministic Markdown scoreboard generator.

Every registration and state transition is appended as a hash-chained JSONL record
(`record_sha256` + `prev_record_sha256`) so prior lines are never mutated and any
tampering with the registry or referenced evaluation receipt files fails loudly.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
APPROVAL_STATES = ("draft", "held", "champion", "released")
_STATE_ORDER = {"released": 0, "champion": 1, "held": 2, "draft": 3}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_HF_REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")


@dataclass(frozen=True)
class CandidateRecord:
    track: str
    candidate_id: str
    parent_sha: str
    train_seed: int
    recipe_path: str
    data_sha256: str
    weights_sha256: str
    hf_repo: str
    hf_revision: str
    engine: str
    batch_size: int
    max_new_tokens: int
    prompt_mode: str
    eval_receipts: dict[str, dict[str, Any]]
    approval_state: str
    created_at: str
    record_sha256: str
    prev_record_sha256: str | None
    schema_version: int = SCHEMA_VERSION
    history: tuple[dict[str, Any], ...] = ()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record_digest(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "record_sha256"}
    return _sha256_bytes(_canonical_json(body).encode("utf-8"))


def _validate_hex64(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a 64-character lowercase hex SHA-256 digest")


def _validate_promotion_fields(
    approval_state: str, *, hf_repo: str, hf_revision: str, eval_receipts: dict[str, Any]
) -> None:
    if approval_state not in APPROVAL_STATES:
        raise ValueError(f"approval_state must be one of {APPROVAL_STATES}, got {approval_state!r}")
    if hf_repo and not _HF_REPO_RE.fullmatch(hf_repo):
        raise ValueError(f"invalid hf_repo: {hf_repo!r}")
    if hf_revision and not _GIT_SHA_RE.fullmatch(hf_revision):
        raise ValueError(f"hf_revision must be a 40-character lowercase git SHA, got {hf_revision!r}")
    if approval_state in ("champion", "released"):
        if not eval_receipts:
            raise ValueError(f"approval_state={approval_state!r} requires at least one verified eval_receipts entry")
        if not hf_repo or not _GIT_SHA_RE.fullmatch(hf_revision):
            raise ValueError(
                f"approval_state={approval_state!r} requires a valid hf_repo and immutable 40-char hf_revision"
            )


_B6_SLICE_NAME_RE = re.compile(r"^b6[_-](ifeval|gsm8k|mmlu[_-]pro)$")


def _canonical_b6_slice(name: str) -> str | None:
    m = _B6_SLICE_NAME_RE.fullmatch(name.strip().lower())
    if not m:
        return None
    return m.group(1).replace("-", "_")


def extract_receipt_metrics(receipt_path: Path) -> dict[str, Any]:
    """Extract verified scalar metrics from a submission_eval summary.json or standalone suite metrics.json."""
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"eval receipt must be a JSON object: {receipt_path}")

    out: dict[str, Any] = {}
    fresh = raw.get("fresh")
    if isinstance(fresh, dict):
        if isinstance(fresh.get("dev"), dict) and fresh["dev"].get("mean_b1") is not None:
            out["dev_b1"] = float(fresh["dev"]["mean_b1"])
        if isinstance(fresh.get("dev-hard"), dict) and fresh["dev-hard"].get("mean_b1") is not None:
            out["dev_hard_b1"] = float(fresh["dev-hard"]["mean_b1"])
    elif isinstance(raw.get("b1"), (int, float)) and not isinstance(raw.get("b1"), bool):
        split = raw.get("split")
        if split == "dev":
            out["dev_b1"] = float(raw["b1"])
        elif split == "dev-hard":
            out["dev_hard_b1"] = float(raw["b1"])

    if isinstance(raw.get("screen_v2"), dict) and raw["screen_v2"].get("b1") is not None:
        out["screen_v2_b1"] = float(raw["screen_v2"]["b1"])
    elif isinstance(raw.get("b1_screen_v2"), dict) and raw["b1_screen_v2"].get("b1") is not None:
        out["screen_v2_b1"] = float(raw["b1_screen_v2"]["b1"])

    if isinstance(raw.get("real_statutes"), dict) and raw["real_statutes"].get("b1") is not None:
        out["real_statutes_b1"] = float(raw["real_statutes"]["b1"])
    elif isinstance(raw.get("b1_adjudicated"), dict) and raw["b1_adjudicated"].get("b1") is not None:
        out["real_statutes_b1"] = float(raw["b1_adjudicated"]["b1"])

    if isinstance(raw.get("fresh_ecfr"), dict) and raw["fresh_ecfr"].get("b1") is not None:
        out["fresh_ecfr_b1"] = float(raw["fresh_ecfr"]["b1"])

    pc = raw.get("policycompiler")
    if isinstance(pc, dict):
        if pc.get("accuracy") is not None:
            out["policycompiler_acc"] = float(pc["accuracy"])
        if pc.get("balanced_accuracy") is not None:
            out["policycompiler_bal_acc"] = float(pc["balanced_accuracy"])
        if "default_deny_alert" in pc:
            out["policycompiler_default_deny_alert"] = bool(pc["default_deny_alert"])
    elif raw.get("split") == "heldout" and ("allow_recall" in raw or "gold_allow" in raw) and raw.get("accuracy") is not None:
        out["policycompiler_acc"] = float(raw["accuracy"])
        if raw.get("balanced_accuracy") is not None:
            out["policycompiler_bal_acc"] = float(raw["balanced_accuracy"])
        if "default_deny_alert" in raw:
            out["policycompiler_default_deny_alert"] = bool(raw["default_deny_alert"])

    db_row = raw.get("deonticbench")
    if isinstance(db_row, dict) and isinstance(db_row.get("pass_at_1"), dict):
        if db_row["pass_at_1"].get("accuracy") is not None:
            out["deonticbench_pass1"] = float(db_row["pass_at_1"]["accuracy"])
    elif isinstance(raw.get("pass_at_1"), dict) and raw.get("protocol") in (1, 2, 3):
        if raw["pass_at_1"].get("accuracy") is not None:
            out["deonticbench_pass1"] = float(raw["pass_at_1"]["accuracy"])

    tu_row = raw.get("tool_use")
    if isinstance(tu_row, dict) and tu_row.get("tool_use_score") is not None:
        out["tool_use_score"] = float(tu_row["tool_use_score"])
        if tu_row.get("false_action_rate") is not None:
            out["tool_use_false_action_rate"] = float(tu_row["false_action_rate"])
    elif raw.get("tool_use_score") is not None:
        out["tool_use_score"] = float(raw["tool_use_score"])
        if raw.get("false_action_rate") is not None:
            out["tool_use_false_action_rate"] = float(raw["false_action_rate"])

    b6 = raw.get("b6")
    if isinstance(b6, dict):
        slice_accs: dict[str, float] = {}
        for slice_name, val in sorted(b6.items()):
            if isinstance(val, dict) and val.get("accuracy") is not None:
                acc = float(val["accuracy"])
                norm_slice = str(slice_name).strip().lower().replace("-", "_")
                slice_accs[norm_slice] = acc
                out[f"b6_{norm_slice}"] = acc
        if slice_accs:
            out["b6_mean"] = sum(slice_accs.values()) / len(slice_accs)

    return out


def _ingest_receipts(eval_receipts: dict[str, Path | str | dict[str, Any]]) -> dict[str, dict[str, Any]]:
    ingested: dict[str, dict[str, Any]] = {}
    for name, ref in sorted(eval_receipts.items()):
        if isinstance(ref, (Path, str)):
            path = Path(ref)
            if not path.is_file():
                raise ValueError(f"eval receipt file not found for {name!r}: {path}")
            sha = _file_sha256(path)
            metrics = extract_receipt_metrics(path)
            ingested[name] = {"path": str(path), "sha256": sha, "metrics": metrics}
        elif isinstance(ref, dict):
            path = Path(ref["path"])
            if not path.is_file():
                raise ValueError(f"eval receipt file not found for {name!r}: {path}")
            actual_sha = _file_sha256(path)
            if "sha256" in ref and ref["sha256"] != actual_sha:
                raise ValueError(f"eval receipt SHA-256 mismatch for {name!r}: {path}")
            metrics = extract_receipt_metrics(path)
            ingested[name] = {"path": str(path), "sha256": actual_sha, "metrics": metrics}
        else:
            raise ValueError(f"invalid eval receipt spec for {name!r}")
    return ingested


def _read_raw_events(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.exists():
        return []
    events: list[dict[str, Any]] = []
    prev_sha: str | None = None
    for line_no, raw_line in enumerate(registry_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            event = json.loads(raw_line)
        except ValueError as exc:
            raise ValueError(f"{registry_path}:{line_no}: corrupt JSONL record ({exc})") from None
        if not isinstance(event, dict):
            raise ValueError(f"{registry_path}:{line_no}: expected JSON object")
        if event.get("prev_record_sha256") != prev_sha:
            raise ValueError(
                f"{registry_path}:{line_no}: hash chain broken "
                f"(expected prev_record_sha256={prev_sha!r}, got {event.get('prev_record_sha256')!r})"
            )
        expected_sha = _record_digest(event)
        if event.get("record_sha256") != expected_sha:
            raise ValueError(
                f"{registry_path}:{line_no}: record digest mismatch (tampered record_sha256)"
            )
        prev_sha = expected_sha
        events.append(event)
    return events


def _append_event(registry_path: Path, event: dict[str, Any]) -> dict[str, Any]:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = registry_path.with_suffix(registry_path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            existing = _read_raw_events(registry_path)
            prev_sha = existing[-1]["record_sha256"] if existing else None
            event = {**event, "schema_version": SCHEMA_VERSION, "prev_record_sha256": prev_sha}
            event["record_sha256"] = _record_digest(event)
            with registry_path.open("a", encoding="utf-8") as handle:
                handle.write(_canonical_json(event) + "\n")
                handle.flush()
            return event
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def load_registry(registry_path: Path) -> dict[str, CandidateRecord]:
    """Load and cryptographically verify the entire append-only candidate registry."""
    events = _read_raw_events(registry_path)
    candidates: dict[str, CandidateRecord] = {}
    for event in events:
        etype = event.get("event_type")
        if etype == "register":
            cid = event["candidate_id"]
            if cid in candidates:
                raise ValueError(f"duplicate candidate_id in registry: {cid!r}")
            candidates[cid] = CandidateRecord(
                track=event["track"],
                candidate_id=cid,
                parent_sha=event["parent_sha"],
                train_seed=int(event["train_seed"]),
                recipe_path=event["recipe_path"],
                data_sha256=event["data_sha256"],
                weights_sha256=event["weights_sha256"],
                hf_repo=event["hf_repo"],
                hf_revision=event["hf_revision"],
                engine=event["engine"],
                batch_size=int(event["batch_size"]),
                max_new_tokens=int(event["max_new_tokens"]),
                prompt_mode=event["prompt_mode"],
                eval_receipts=dict(event["eval_receipts"]),
                approval_state=event["approval_state"],
                created_at=event["created_at"],
                record_sha256=event["record_sha256"],
                prev_record_sha256=event["prev_record_sha256"],
                schema_version=int(event["schema_version"]),
                history=(event,),
            )
        elif etype == "state_transition":
            cid = event["candidate_id"]
            if cid not in candidates:
                raise ValueError(f"state_transition references unknown candidate_id: {cid!r}")
            cur = candidates[cid]
            merged_receipts = {**cur.eval_receipts, **(event.get("added_receipts") or {})}
            hf_repo = event.get("hf_repo") or cur.hf_repo
            hf_revision = event.get("hf_revision") or cur.hf_revision
            _validate_promotion_fields(
                event["approval_state"],
                hf_repo=hf_repo,
                hf_revision=hf_revision,
                eval_receipts=merged_receipts,
            )
            candidates[cid] = replace(
                cur,
                approval_state=event["approval_state"],
                hf_repo=hf_repo,
                hf_revision=hf_revision,
                eval_receipts=merged_receipts,
                record_sha256=event["record_sha256"],
                prev_record_sha256=event["prev_record_sha256"],
                history=(*cur.history, event),
            )
        else:
            raise ValueError(f"unknown registry event_type: {etype!r}")
    return candidates


def register_candidate(
    registry_path: Path,
    *,
    track: str,
    candidate_id: str,
    parent_sha: str,
    train_seed: int,
    recipe_path: str,
    data_sha256: str,
    weights_sha256: str,
    hf_repo: str,
    hf_revision: str,
    engine: str,
    batch_size: int,
    max_new_tokens: int,
    prompt_mode: str,
    eval_receipts: dict[str, Path | str | dict[str, Any]],
    approval_state: str = "draft",
) -> CandidateRecord:
    """Append an immutable candidate registration record after verifying all hashes and receipts."""
    if not track or not candidate_id or not recipe_path:
        raise ValueError("track, candidate_id, and recipe_path must be non-empty")
    if not _GIT_SHA_RE.fullmatch(parent_sha):
        raise ValueError(f"parent_sha must be a 40-character lowercase git SHA, got {parent_sha!r}")
    _validate_hex64(data_sha256, "data_sha256")
    _validate_hex64(weights_sha256, "weights_sha256")
    if engine not in ("vllm", "transformers"):
        raise ValueError(f"engine must be 'vllm' or 'transformers', got {engine!r}")
    if type(train_seed) is not int or type(batch_size) is not int or batch_size <= 0:
        raise ValueError("train_seed must be int and batch_size must be a positive int")
    if type(max_new_tokens) is not int or not 128 <= max_new_tokens <= 8192:
        raise ValueError("max_new_tokens must be an int between 128 and 8192")

    existing = load_registry(registry_path)
    if candidate_id in existing:
        raise ValueError(f"candidate_id {candidate_id!r} is already registered (immutable registry)")

    ingested = _ingest_receipts(eval_receipts)
    _validate_promotion_fields(
        approval_state, hf_repo=hf_repo, hf_revision=hf_revision, eval_receipts=ingested
    )

    event = _append_event(
        registry_path,
        {
            "event_type": "register",
            "track": track,
            "candidate_id": candidate_id,
            "parent_sha": parent_sha,
            "train_seed": train_seed,
            "recipe_path": recipe_path,
            "data_sha256": data_sha256,
            "weights_sha256": weights_sha256,
            "hf_repo": hf_repo,
            "hf_revision": hf_revision,
            "engine": engine,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "prompt_mode": prompt_mode,
            "eval_receipts": ingested,
            "approval_state": approval_state,
            "created_at": _utc_now(),
        },
    )
    return load_registry(registry_path)[event["candidate_id"]]


def transition_state(
    registry_path: Path,
    candidate_id: str,
    new_state: str,
    *,
    reason: str = "",
    extra_receipts: dict[str, Path | str | dict[str, Any]] | None = None,
    hf_repo: str | None = None,
    hf_revision: str | None = None,
) -> CandidateRecord:
    """Append an immutable state-transition event without mutating prior registry lines."""
    candidates = load_registry(registry_path)
    if candidate_id not in candidates:
        raise ValueError(f"candidate_id {candidate_id!r} not found in registry")
    cur = candidates[candidate_id]
    added = _ingest_receipts(extra_receipts or {})
    merged = {**cur.eval_receipts, **added}
    resolved_repo = hf_repo if hf_repo is not None else cur.hf_repo
    resolved_rev = hf_revision if hf_revision is not None else cur.hf_revision
    _validate_promotion_fields(
        new_state, hf_repo=resolved_repo, hf_revision=resolved_rev, eval_receipts=merged
    )
    _append_event(
        registry_path,
        {
            "event_type": "state_transition",
            "candidate_id": candidate_id,
            "from_state": cur.approval_state,
            "approval_state": new_state,
            "reason": reason,
            "hf_repo": resolved_repo,
            "hf_revision": resolved_rev,
            "added_receipts": added,
            "created_at": _utc_now(),
        },
    )
    return load_registry(registry_path)[candidate_id]


def verify_registry(registry_path: Path) -> dict[str, Any]:
    """Verify hash chain integrity AND re-verify every referenced eval receipt file on disk."""
    events = _read_raw_events(registry_path)
    candidates = load_registry(registry_path)
    receipts_checked = 0
    for cid, rec in sorted(candidates.items()):
        for rname, ref in sorted(rec.eval_receipts.items()):
            path = Path(ref["path"])
            if not path.is_file():
                raise ValueError(f"{cid}: missing eval receipt file for {rname!r}: {path}")
            actual_sha = _file_sha256(path)
            if actual_sha != ref["sha256"]:
                raise ValueError(
                    f"{cid}: eval receipt SHA-256 mismatch for {rname!r} ({path}): "
                    f"recorded {ref['sha256']}, disk {actual_sha}"
                )
            disk_metrics = extract_receipt_metrics(path)
            recorded_metrics = ref.get("metrics") or {}
            if not isinstance(recorded_metrics, dict) or any(
                k not in disk_metrics or disk_metrics[k] != v for k, v in recorded_metrics.items()
            ):
                raise ValueError(f"{cid}: eval receipt metrics mismatch for {rname!r} ({path})")
            receipts_checked += 1
    return {
        "ok": True,
        "records": len(events),
        "candidates": len(candidates),
        "receipts_verified": receipts_checked,
        "head_sha256": events[-1]["record_sha256"] if events else None,
    }


_MULTI_SEED_MEAN_KEYS: tuple[str, ...] = (
    "dev_b1",
    "dev_hard_b1",
    "screen_v2_b1",
    "real_statutes_b1",
    "fresh_ecfr_b1",
)
_SUMMARY_RECEIPT_NAMES: frozenset[str] = frozenset({"summary", "scoreboard", "scoreboard_receipt"})


def _merged_metrics(record: CandidateRecord) -> dict[str, Any]:
    """Merge receipt metrics deterministically without alphabetical B6 overwrite or single-seed clobbering."""
    merged: dict[str, Any] = {}
    b6_slices: dict[str, float] = {}
    combined_b6_mean: float | None = None
    summary_scalars: dict[str, float] = {}
    per_receipt_scalars: dict[str, list[float]] = {k: [] for k in _MULTI_SEED_MEAN_KEYS}

    for name in sorted(record.eval_receipts):
        ref = record.eval_receipts[name]
        metrics = ref.get("metrics") or {}
        if not isinstance(metrics, dict):
            continue

        slice_from_name = _canonical_b6_slice(name)
        explicit_slices = {
            k.removeprefix("b6_"): float(v)
            for k, v in metrics.items()
            if k in ("b6_ifeval", "b6_gsm8k", "b6_mmlu_pro") and v is not None
        }
        if explicit_slices:
            b6_slices.update(explicit_slices)
            if len(explicit_slices) >= 2 and metrics.get("b6_mean") is not None:
                combined_b6_mean = float(metrics["b6_mean"])
        elif slice_from_name is not None and metrics.get("b6_mean") is not None:
            # Backward compatibility for legacy single-slice receipts storing only b6_mean under b6_<slice>.
            b6_slices[slice_from_name] = float(metrics["b6_mean"])
        elif metrics.get("b6_mean") is not None:
            combined_b6_mean = float(metrics["b6_mean"])

        is_summary = name.strip().lower() in _SUMMARY_RECEIPT_NAMES
        # Historical periodic probes share the adjudicated output field with
        # statutes. Preserve the recorded metrics and hash checks, but keep
        # these diagnostic scores out of the statutes mean.
        path = Path(ref["path"])
        periodic = any(
            label.lower().replace("_", "-") == "periodic-probe-48"
            for label in (name, path.parent.name, path.stem)
        )
        for k, v in metrics.items():
            if periodic and k == "real_statutes_b1":
                continue
            if k == "b6_mean" or k in ("b6_ifeval", "b6_gsm8k", "b6_mmlu_pro"):
                continue
            if k in per_receipt_scalars and v is not None:
                val = float(v)
                if is_summary:
                    summary_scalars[k] = val
                else:
                    per_receipt_scalars[k].append(val)
            else:
                merged[k] = v

    for k in _MULTI_SEED_MEAN_KEYS:
        if k in summary_scalars:
            merged[k] = summary_scalars[k]
        elif per_receipt_scalars[k]:
            merged[k] = sum(per_receipt_scalars[k]) / len(per_receipt_scalars[k])

    for sname, sval in sorted(b6_slices.items()):
        merged[f"b6_{sname}"] = sval
    if b6_slices:
        # Prefer full 3-slice macro average across slices over any single-slice overwrite.
        if len(b6_slices) >= 3 or combined_b6_mean is None:
            merged["b6_mean"] = sum(b6_slices.values()) / len(b6_slices)
        else:
            merged["b6_mean"] = combined_b6_mean
    elif combined_b6_mean is not None:
        merged["b6_mean"] = combined_b6_mean

    return merged


def _fmt_score(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def render_markdown(
    records: Iterable[CandidateRecord],
    *,
    track: str | None = None,
    states: Iterable[str] | None = None,
    title: str | None = None,
) -> str:
    """Deterministically render an auditable Markdown scoreboard from verified candidate records."""
    allowed_states = set(states) if states is not None else None
    filtered = [
        rec
        for rec in records
        if (track is None or rec.track == track)
        and (allowed_states is None or rec.approval_state in allowed_states)
    ]
    ordered = sorted(
        filtered,
        key=lambda r: (r.track, _STATE_ORDER.get(r.approval_state, 99), r.candidate_id),
    )

    lines: list[str] = []
    if title:
        lines.append(f"## {title}")
        lines.append("")
    lines.append(
        "| Track | Candidate | State | Seed | Decode | Dev B1 | Dev-Hard | Real-Statutes | Fresh-eCFR | PolicyCompiler (Bal) | DeonticBench | Tool-Use | B6 | HF Rev | Receipt SHA |"
    )
    lines.append(
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
    )
    for rec in ordered:
        m = _merged_metrics(rec)
        decode = f"{rec.engine}/bs{rec.batch_size}/t{rec.max_new_tokens}/{rec.prompt_mode}"
        pc_str = _fmt_score(m.get("policycompiler_acc"))
        if m.get("policycompiler_bal_acc") is not None:
            pc_str = f"{pc_str} ({_fmt_score(m.get('policycompiler_bal_acc'))})"
        if m.get("policycompiler_default_deny_alert"):
            pc_str += " [DENY-ALERT]"
        rev_short = rec.hf_revision[:8] if rec.hf_revision else "—"
        receipt_shas = [rec.eval_receipts[k]["sha256"][:8] for k in sorted(rec.eval_receipts)]
        receipt_cell = ",".join(receipt_shas) if receipt_shas else "—"
        lines.append(
            "| "
            + " | ".join(
                (
                    rec.track,
                    rec.candidate_id,
                    rec.approval_state,
                    str(rec.train_seed),
                    decode,
                    _fmt_score(m.get("dev_b1")),
                    _fmt_score(m.get("dev_hard_b1")),
                    _fmt_score(m.get("real_statutes_b1")),
                    _fmt_score(m.get("fresh_ecfr_b1")),
                    pc_str,
                    _fmt_score(m.get("deonticbench_pass1")),
                    _fmt_score(m.get("tool_use_score")),
                    _fmt_score(m.get("b6_mean")),
                    rev_short,
                    receipt_cell,
                )
            )
            + " |"
        )
    lines.append("")
    digest_input = [rec.record_sha256 for rec in ordered]
    table_sig = _sha256_bytes(_canonical_json(digest_input).encode("utf-8"))[:12]
    lines.append(f"_Generated deterministically from {len(ordered)} verified candidate record(s); table_sig={table_sig}._")
    return "\n".join(lines) + "\n"
