"""Offline evaluator for FRESH-ECFR-EVAL (data/fresh-dec2026/).

Loads the sealed post-Dec-9-2026 Federal Register policy-amendment benchmark,
verifies its SHA-256 seal and C1 reference integrity, constructs standalone
`compiler_prompt` tasks for every (amendment, version), and scores candidate
replies using both Pass@1 and C1-Checked Pass@K (public smoke-probe selection
only; evaluation cases are never consulted during candidate selection).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from policyforge.world.types import Amendment, CasePair, Field, PolicyVersion

from .b1 import PreparedAmendment, prepare_amendment, score_prepared, summarize
from .c1_passk import SMOKE_VERSION, select_candidate
from .compile import compiler_prompt, extract_program

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "fresh-dec2026"
W2_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "fresh-dec2026-w2"
SPLITS = ("w1", "w2", "combined")
MIN_PUBLICATION_DATE = "2026-12-09"
MIN_PAIRS_PER_ITEM = 20
VERSIONS = ("old", "new")


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _unique_object(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON keys")
    return result


def _nonfinite(token):
    raise ValueError(f"non-finite JSON value: {token}")


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_nonfinite)


def json_text(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def _canonical_case_key(case: dict) -> str:
    return json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class SealedItem:
    amendment: Amendment
    prepared: PreparedAmendment
    provenance: dict


@dataclass(frozen=True)
class Task:
    id: str
    amendment_id: str
    version: str
    family: str
    agency: str
    edit_kind: str
    prompt: str
    fields: list[dict]
    outputs: list
    reference: str


def _parse_sha256_file(path: Path) -> str:
    text = path.read_text(encoding="ascii").strip()
    parts = text.split()
    if len(parts) < 2 or parts[1] != "amendments.jsonl" or len(parts[0]) != 64:
        raise ValueError(f"invalid amendments.sha256 format: {path}")
    return parts[0].lower()


def load_sealed(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[list[SealedItem], dict]:
    """Load and cryptographically verify the sealed FRESH-ECFR-EVAL benchmark."""
    amendments_path = data_dir / "amendments.jsonl"
    manifest_path = data_dir / "manifest.json"
    sha_path = data_dir / "amendments.sha256"

    raw_jsonl = amendments_path.read_bytes()
    actual_sha = sha256(raw_jsonl)
    expected_sha = _parse_sha256_file(sha_path)
    if actual_sha != expected_sha:
        raise ValueError(f"FRESH-ECFR-EVAL SHA-256 mismatch vs amendments.sha256: {amendments_path}")

    raw_manifest = manifest_path.read_bytes()
    manifest = strict_json(raw_manifest)
    if not isinstance(manifest, dict) or manifest.get("amendments_sha256") != actual_sha:
        raise ValueError("FRESH-ECFR-EVAL manifest.json SHA-256 mismatch")
    if manifest.get("license") != "US-PD" or manifest.get("split") != "heldout":
        raise ValueError("FRESH-ECFR-EVAL manifest must be sealed heldout US-PD")
    overlap = manifest.get("overlap_audit") or {}
    if overlap.get("total_overlap_hits") != 0:
        raise ValueError("FRESH-ECFR-EVAL manifest does not certify 0 overlap hits")

    items: list[SealedItem] = []
    seen_ids: set[str] = set()
    seen_families: set[str] = set()
    for line_no, raw_line in enumerate(raw_jsonl.splitlines(), 1):
        if not raw_line.strip():
            continue
        row = strict_json(raw_line)
        amendment = Amendment.from_dict(row)
        if amendment.split != "heldout":
            raise ValueError(f"line {line_no}: expected heldout split, got {amendment.split!r}")
        if amendment.id in seen_ids or amendment.family in seen_families:
            raise ValueError(f"line {line_no}: duplicate id or family ({amendment.id}, {amendment.family})")
        seen_ids.add(amendment.id)
        seen_families.add(amendment.family)
        if len(amendment.pairs) < MIN_PAIRS_PER_ITEM:
            raise ValueError(f"{amendment.id}: expected >={MIN_PAIRS_PER_ITEM} pairs, got {len(amendment.pairs)}")
        all_cases = [c for p in amendment.pairs for c in (p.changed, p.unchanged)]
        if len({_canonical_case_key(c) for c in all_cases}) != len(all_cases):
            raise ValueError(f"{amendment.id}: duplicate witness cases")
        prov = row.get("provenance")
        if not isinstance(prov, dict):
            raise ValueError(f"{amendment.id}: missing provenance metadata")
        pub_date = prov.get("publication_date", "")
        if not isinstance(pub_date, str) or pub_date < MIN_PUBLICATION_DATE:
            raise ValueError(f"{amendment.id}: invalid publication_date {pub_date!r}")
        if prov.get("license") != "US-PD":
            raise ValueError(f"{amendment.id}: expected US-PD license")
        if not prov.get("document_number") or not prov.get("html_url") or not prov.get("source_sha256"):
            raise ValueError(f"{amendment.id}: incomplete Federal Register provenance")
        prepared = prepare_amendment(amendment)
        items.append(SealedItem(amendment=amendment, prepared=prepared, provenance=prov))

    if len(items) != manifest.get("item_count"):
        raise ValueError(f"item count mismatch: jsonl={len(items)} manifest={manifest.get('item_count')}")

    identity = {
        "benchmark": manifest["benchmark"],
        "version": manifest["version"],
        "split": "sealed",
        "item_count": len(items),
        "amendments_sha256": actual_sha,
        "manifest_sha256": sha256(raw_manifest),
        "publication_date_range": manifest["publication_date_range"],
    }
    return items, identity


def load_combined(w1_dir: Path = DEFAULT_DATA_DIR, w2_dir: Path = W2_DATA_DIR) -> tuple[list[SealedItem], dict]:
    """Wave 1 + Wave 2 as one population. Each wave is verified against its own seal first."""
    items1, id1 = load_sealed(w1_dir)
    items2, id2 = load_sealed(w2_dir)
    ids = [item.amendment.id for item in items1 + items2]
    families = [item.amendment.family for item in items1 + items2]
    docs1 = {item.provenance["document_number"] for item in items1}
    if len(set(ids)) != len(ids) or len(set(families)) != len(families):
        raise ValueError("Wave 1 and Wave 2 share an amendment id or family")
    if docs1 & {item.provenance["document_number"] for item in items2}:
        raise ValueError("Wave 1 and Wave 2 share a source document")
    identity = {
        "benchmark": "fresh-ecfr-eval",
        "version": "fresh-dec2026-combined-v1",
        "split": "sealed",
        "item_count": len(ids),
        "amendments_sha256": sha256((id1["amendments_sha256"] + id2["amendments_sha256"]).encode("ascii")),
        "manifest_sha256": sha256((id1["manifest_sha256"] + id2["manifest_sha256"]).encode("ascii")),
        "publication_date_range": {
            "min": min(id1["publication_date_range"]["min"], id2["publication_date_range"]["min"]),
            "max": max(id1["publication_date_range"]["max"], id2["publication_date_range"]["max"]),
        },
        "components": {"w1": id1, "w2": id2},
    }
    return items1 + items2, identity


def load_split(split: str, data_dir: Path | None = None) -> tuple[list[SealedItem], dict]:
    """Load one of `SPLITS`; `data_dir` overrides the Wave 1 / Wave 2 directory for tests and staged copies."""
    if split == "w1":
        return load_sealed(data_dir or DEFAULT_DATA_DIR)
    if split == "w2":
        return load_sealed(data_dir or W2_DATA_DIR)
    if split == "combined":
        return load_combined(*( (data_dir / "fresh-dec2026", data_dir / "fresh-dec2026-w2") if data_dir else () ))
    raise ValueError(f"unknown FRESH-ECFR split {split!r}")


def _synthetic_fixture_rows() -> list[dict]:
    """Build two deterministic synthetic amendments for fast CPU self-tests."""
    fields1 = [
        Field("amount", "int", "Transaction amount in whole US dollars.", unit="USD"),
        Field("exempt", "bool", "True when a statutory exemption applies."),
    ]
    old_p1 = 'def decide(case):\n    if case["exempt"]:\n        return "exempt"\n    return "review" if case["amount"] >= 100 else "clear"'
    new_p1 = 'def decide(case):\n    if case["exempt"]:\n        return "exempt"\n    return "review" if case["amount"] >= 150 else "clear"'
    a1 = Amendment(
        id="fresh-fixture:001",
        family="synthetic_threshold_raise",
        edit_kind="relax",
        old=PolicyVersion(
            text="Evaluate rules in order. 1. If exempt is true, return \"exempt\". 2. If amount is at least 100 USD, return \"review\". 3. Otherwise return \"clear\".",
            schema=fields1,
            outputs=["exempt", "review", "clear"],
            reference=old_p1,
        ),
        new=PolicyVersion(
            text="Evaluate rules in order. 1. If exempt is true, return \"exempt\". 2. If amount is at least 150 USD, return \"review\". 3. Otherwise return \"clear\".",
            schema=fields1,
            outputs=["exempt", "review", "clear"],
            reference=new_p1,
        ),
        split="heldout",
        lineage="fresh-fixture/001",
        pairs=[
            CasePair(changed={"amount": 100, "exempt": False}, unchanged={"amount": 99, "exempt": False}, stratum="boundary"),
            CasePair(changed={"amount": 125, "exempt": False}, unchanged={"amount": 150, "exempt": False}, stratum="boundary"),
            CasePair(changed={"amount": 149, "exempt": False}, unchanged={"amount": 120, "exempt": True}, stratum="exception"),
        ],
        note="Synthetic fixture amendment raising review threshold from 100 to 150.",
    )
    fields2 = [
        Field("units", "int", "Number of covered units."),
        Field("tier", "enum", "Applicant tier.", values=["standard", "priority"]),
    ]
    old_p2 = 'def decide(case):\n    base = 10 if case["tier"] == "priority" else 20\n    return base * max(0, case["units"])'
    new_p2 = 'def decide(case):\n    base = 12 if case["tier"] == "priority" else 20\n    return base * max(0, case["units"])'
    a2 = Amendment(
        id="fresh-fixture:002",
        family="synthetic_fee_schedule",
        edit_kind="tighten",
        old=PolicyVersion(
            text="Compute total fee in whole USD. For priority tier, charge 10 USD per unit (minimum 0 units); for standard tier, charge 20 USD per unit (minimum 0 units).",
            schema=fields2,
            outputs=["number"],
            reference=old_p2,
        ),
        new=PolicyVersion(
            text="Compute total fee in whole USD. For priority tier, charge 12 USD per unit (minimum 0 units); for standard tier, charge 20 USD per unit (minimum 0 units).",
            schema=fields2,
            outputs=["number"],
            reference=new_p2,
        ),
        split="heldout",
        lineage="fresh-fixture/002",
        pairs=[
            CasePair(changed={"units": 1, "tier": "priority"}, unchanged={"units": 1, "tier": "standard"}, stratum="scope"),
            CasePair(changed={"units": 5, "tier": "priority"}, unchanged={"units": 0, "tier": "priority"}, stratum="boundary"),
        ],
        note="Synthetic fixture amendment raising priority per-unit fee from 10 to 12.",
    )
    out = []
    for idx, am in enumerate((a1, a2), 1):
        row = am.to_dict()
        row["provenance"] = {
            "document_number": f"FIXTURE-2026-000{idx}",
            "publication_date": "2026-12-10",
            "agency": "Synthetic Fixture Agency",
            "html_url": f"https://example.invalid/fixture/{idx}",
            "source_url": f"https://example.invalid/fixture/{idx}.txt",
            "source_sha256": sha256(am.id.encode()),
            "license": "US-PD",
        }
        out.append(row)
    return out


def load_fixture() -> tuple[list[SealedItem], dict]:
    rows = _synthetic_fixture_rows()
    payload = json_text(rows).encode("utf-8")
    items = []
    for row in rows:
        am = Amendment.from_dict(row)
        items.append(SealedItem(amendment=am, prepared=prepare_amendment(am), provenance=row["provenance"]))
    return items, {"benchmark": "fresh-ecfr-eval", "split": "synthetic", "item_count": len(items),
                   "fixture_sha256": sha256(payload)}


def tasks_for(items: list[SealedItem]) -> list[Task]:
    tasks: list[Task] = []
    for item in items:
        am = item.amendment
        agency = item.provenance.get("agency", "Unknown")
        for version_name in VERSIONS:
            ver = getattr(am, version_name)
            view = ver.compiler_view()
            tasks.append(
                Task(
                    id=f"{am.id}:{version_name}",
                    amendment_id=am.id,
                    version=version_name,
                    family=am.family,
                    agency=agency,
                    edit_kind=am.edit_kind,
                    prompt=compiler_prompt(view),
                    fields=view["fields"],
                    outputs=view["outputs"],
                    reference=ver.reference,
                )
            )
    return tasks


def gold_replies(tasks: list[Task], k: int = 1) -> dict[str, list[str]]:
    """Wrap gold C1 references as fenced Python replies for offline round-trip self-test."""
    out = {}
    for task in tasks:
        fenced = f"Clauses verified against reference.\n```python\n{task.reference}\n```"
        if k == 1:
            out[task.id] = [fenced]
        else:
            out[task.id] = [fenced] + [""] * (k - 1)
    return out


def _aggregate_b1(rows: list[dict], agencies: dict[str, str]) -> dict:
    summary = summarize(rows)
    by_agency_rows: dict[str, list[dict]] = defaultdict(list)
    by_edit_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_agency_rows[agencies[row["id"]]].append(row)
        by_edit_rows[row["edit_kind"]].append(row)
    summary["by_agency"] = {
        ag: {
            "amendments": len(group),
            "pairs": sum(len(r["pairs"]) for r in group),
            "b1": summarize(group)["b1"],
            "unconditional_agreement": summarize(group)["unconditional_agreement"],
        }
        for ag, group in sorted(by_agency_rows.items())
    }
    summary["by_edit_kind"] = {
        ek: {
            "amendments": len(group),
            "pairs": sum(len(r["pairs"]) for r in group),
            "b1": summarize(group)["b1"],
            "unconditional_agreement": summarize(group)["unconditional_agreement"],
        }
        for ek, group in sorted(by_edit_rows.items())
    }
    return summary


def score(items: list[SealedItem], tasks: list[Task], replies: dict[str, list[str]], k: int,
          *, seed: int = 0) -> tuple[dict, list[dict], dict]:
    """Score Pass@1 and (when k > 1) C1-Checked Pass@K from raw candidate replies."""
    if set(replies) != {t.id for t in tasks} or k < 1:
        raise ValueError("saved replies must match the exact task population")

    task_by_key = {(t.amendment_id, t.version): t for t in tasks}
    agencies = {item.amendment.id: item.provenance.get("agency", "Unknown") for item in items}

    pass1_rows: list[dict] = []
    passk_rows: list[dict] = []
    checks: dict[str, dict] = {}
    predictions: list[dict] = []

    for item in items:
        am = item.amendment
        p1_subs: dict[str, str | None] = {}
        pk_subs: dict[str, str | None] = {}
        for vname in VERSIONS:
            task = task_by_key[(am.id, vname)]
            cands = replies[task.id]
            if not isinstance(cands, list) or len(cands) != k or any(not isinstance(c, str) for c in cands):
                raise ValueError(f"wrong candidate population for {task.id}")
            p1_subs[vname] = extract_program(cands[0])
            if k > 1:
                sel = select_candidate(cands, task.fields, task.outputs)
                pk_subs[vname] = sel.program
                checks[task.id] = {"selected_index": sel.selected_index, "checks": sel.checks}

        row_p1 = score_prepared(item.prepared, None, seed, submissions=p1_subs)
        pass1_rows.append(row_p1)
        row_pk = None
        if k > 1:
            row_pk = score_prepared(item.prepared, None, seed, submissions=pk_subs)
            passk_rows.append(row_pk)

        predictions.append({
            "id": am.id,
            "family": am.family,
            "agency": agencies[am.id],
            "edit_kind": am.edit_kind,
            "document_number": item.provenance["document_number"],
            "publication_date": item.provenance["publication_date"],
            "pass_at_1": {
                "b1": sum(p["passed"] for p in row_p1["pairs"]) / len(row_p1["pairs"]),
                "changed_case_success": sum(p["changed_success"] for p in row_p1["pairs"]) / len(row_p1["pairs"]),
                "reopening_recall": (len(row_p1["pairs"]) - sum(p["missed_reopenings"] for p in row_p1["pairs"])) / len(row_p1["pairs"]),
                "false_alert_rate": sum(p["unnecessary_reopenings"] for p in row_p1["pairs"]) / len(row_p1["pairs"]),
                "old_executable": row_p1["versions"]["old"]["executable"],
                "new_executable": row_p1["versions"]["new"]["executable"],
                "old_matches": sum(row_p1["versions"]["old"]["matches"]),
                "new_matches": sum(row_p1["versions"]["new"]["matches"]),
                "case_count": len(item.prepared.cases),
            },
            "c1_checked_pass_at_k": (
                {
                    "b1": sum(p["passed"] for p in row_pk["pairs"]) / len(row_pk["pairs"]),
                    "changed_case_success": sum(p["changed_success"] for p in row_pk["pairs"]) / len(row_pk["pairs"]),
                    "reopening_recall": (len(row_pk["pairs"]) - sum(p["missed_reopenings"] for p in row_pk["pairs"])) / len(row_pk["pairs"]),
                    "false_alert_rate": sum(p["unnecessary_reopenings"] for p in row_pk["pairs"]) / len(row_pk["pairs"]),
                    "old_executable": row_pk["versions"]["old"]["executable"],
                    "new_executable": row_pk["versions"]["new"]["executable"],
                    "old_matches": sum(row_pk["versions"]["old"]["matches"]),
                    "new_matches": sum(row_pk["versions"]["new"]["matches"]),
                    "case_count": len(item.prepared.cases),
                }
                if row_pk is not None
                else None
            ),
        })

    p1_summary = _aggregate_b1(pass1_rows, agencies)
    pk_summary = _aggregate_b1(passk_rows, agencies) if passk_rows else None
    if pk_summary is not None:
        pk_summary["k"] = k

    metrics = {
        "amendment_count": len(items),
        "task_count": len(tasks),
        "witness_case_count": sum(len(item.prepared.cases) for item in items),
        "pass_at_1": p1_summary,
        "c1_checked_pass_at_k": pk_summary,
    }
    return metrics, predictions, checks


__all__ = [
    "DEFAULT_DATA_DIR",
    "MIN_PAIRS_PER_ITEM",
    "MIN_PUBLICATION_DATE",
    "SMOKE_VERSION",
    "SPLITS",
    "SealedItem",
    "Task",
    "W2_DATA_DIR",
    "gold_replies",
    "json_text",
    "load_combined",
    "load_fixture",
    "load_sealed",
    "load_split",
    "score",
    "sha256",
    "strict_json",
    "tasks_for",
]
