"""Audit frozen training files against PolicyCompiler and saved EU-4Lang training prose."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.e1b.overlap import audit, jsonl
from policyforge.data_factory.cli import PINNED_BENCHMARK
from policyforge.data_factory.policycompiler_eval import EXPOSED_POLICY_IDS, load_stage


def policy_text(text: str) -> str:
    """Remove the compiler instruction and schema, preserving the actual policy."""
    try:
        view = json.loads(text.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return text
    if isinstance(view, dict) and isinstance(view.get("policy"), str):
        return view["policy"]
    return text


def lineage_matches(row: dict, lineages: set[str], sources: set[str]) -> set[str]:
    provenance = row.get("provenance") or {}
    urls = {row.get("source_url"), provenance.get("source_url")}
    for citation in provenance.get("citations", ()):
        urls.add(citation.get("url"))
    return (urls & sources) | (lineages & {
        row.get("lineage"), row.get("id", "").rsplit("/", 1)[0], provenance.get("equivalence_id"),
    })


def row_texts(row: dict):
    for key in ("prompt", "messages"):
        value = row.get(key)
        if isinstance(value, str):
            yield policy_text(value)
        elif isinstance(value, list):
            for message in value:
                if message.get("role") == "user" and isinstance(message.get("content"), str):
                    yield policy_text(message["content"])
    for key in ("old", "new"):
        if isinstance(row.get(key), dict) and isinstance(row[key].get("text"), str):
            yield row[key]["text"]
    for key in ("policy_text", "text"):
        if isinstance(row.get(key), str):
            yield row[key]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_files(eu_path: Path, train_paths: list[Path]) -> dict:
    data = load_stage(PINNED_BENCHMARK)
    eu = list(jsonl(eu_path))
    lineages = {row["provenance"]["equivalence_id"] for row in eu}
    sources = {citation["url"] for row in eu for citation in row["provenance"]["citations"]}
    anchors = {
        "PolicyCompiler": [row["policy_text"] for row in data["policies"]
                           if row["policy_index"] not in EXPOSED_POLICY_IDS],
        "PolicyCompiler_README": [row["policy_text"] for row in data["policies"]
                                  if row["policy_index"] in EXPOSED_POLICY_IDS],
        "EU-4Lang": [row[version]["text"] for row in eu for version in ("old", "new")],
    }
    files = []
    for path in train_paths:
        rows = list(jsonl(path))
        if not rows:
            raise ValueError(f"training file is empty: {path}")
        texts = [(i, text) for i, row in enumerate(rows, 1) for text in row_texts(row) if text.strip()]
        matches = {}
        for i, row in enumerate(rows, 1):
            if hits := lineage_matches(row, lineages, sources):
                matches[i] = sorted(hits)
        overlap = audit(texts, anchors)
        conflict_rows = {}
        for hit in overlap.pop("conflicts"):
            conflict_rows.setdefault(hit["row"], set()).update(hit["benchmarks"])
        files.append({"path": str(path), "sha256": sha256(path), "rows": len(rows),
                      "rows_with_text": len({i for i, _ in texts}), "texts_checked": len(texts),
                      "text_overlap_rows": {row: sorted(hits) for row, hits in conflict_rows.items()},
                      "eu_lineage_or_source_matches": matches, **overlap})
    return {
        "method": "Casefolded word exact match; five-gram containment >= 0.8 or Jaccard >= 0.5. "
                  "Checks user messages and structured policy prose, plus exact EU lineage/citation URL "
                  "metadata where present. Row numbers are 1-based.",
        "policycompiler_fixture_sha256": sha256(PINNED_BENCHMARK / "expense_management.json"),
        "policycompiler_exposed_ids": list(EXPOSED_POLICY_IDS),
        "eu_anchor": {"path": str(eu_path), "sha256": sha256(eu_path), "rows": len(eu),
                      "splits": sorted({row["split"] for row in eu}), "lineages": sorted(lineages),
                      "languages": sorted({row["provenance"]["language"] for row in eu}),
                      "generated_with": sorted({generator for row in eu
                                                for generator in row["provenance"]["generated_with"]})},
        "files": files,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eu", required=True, type=Path)
    parser.add_argument("training", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_files(args.eu, args.training), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
