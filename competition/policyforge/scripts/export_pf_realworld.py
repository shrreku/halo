"""Build a local PF-RealWorld release from frozen runs and locally staged eval anchors."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policyforge.data_factory.sources import (  # noqa: E402
    LICENSES, REPOSITORIES, amendment_texts, json_text, load_firewall, read_jsonl,
)
from policyforge.eval.b6 import SOURCES  # noqa: E402
from policyforge.world.types import Amendment  # noqa: E402
from scripts.submission_eval import digest, verify_statutes  # noqa: E402

DEONTIC = "805fb0529d7ae295679c5c1730765ec07d2c20ac"
DEONTIC_DOMAINS = ("airline", "housing", "sara_binary", "sara_numeric", "uscis-aao")
REALWORLD = "20261208-pf-realworld-2k"
GLIMMER = "20261208-glimmer-repair-full"
QWEN = "20261208-qwen-repair-full"
CORPORA = {
    "amendments": (f"{REALWORLD}/amendments.jsonl", None, False),
    "glimmer-preferences": (f"{GLIMMER}/train-data/glimmer-r1-smpo.jsonl",
                            f"{GLIMMER}/dpo_smpo_pairs.jsonl", True),
    "qwen-preferences": ("20261208-smpo-data/qwen3-4b-pairs.jsonl", f"{QWEN}/dpo_smpo_pairs.jsonl", True),
    "glimmer-sdpo": (f"{GLIMMER}/self_distill_rows.jsonl", f"{GLIMMER}/self_distill_rows.jsonl", False),
    "qwen-sdpo": ("20261208-sdpo-data/qwen3-4b-sdpo-balanced.jsonl",
                  f"{QWEN}/self_distill_rows.jsonl", False),
}
GENERATORS = {
    "glimmer": "local: meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7",
    "qwen": "local: Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
}
B6_COLUMNS = {"gsm8k": "question", "mmlu_pro": "question"}


WEB_OWNERS = {
    "nypl.org": "The New York Public Library",
    "maine.gov": "State of Maine",
    "phoenix.gov": "City of Phoenix",
}


def release_provenance(provenance):
    """Check a frozen source label against its origin and describe web-derived text honestly."""
    result = dict(provenance)
    kind, license_name = result["source_kind"], result["license"]
    if license_name not in LICENSES.get(kind, ()):
        raise ValueError(f"unexpected source license for {kind}")
    url = urlsplit(result.get("source_url") or "")
    host = (url.hostname or "").removeprefix("www.")
    if url.scheme != "https" and kind != "blueprint":
        raise ValueError(f"expected an HTTPS source for {kind}")
    if kind == "firecrawl":
        if host not in WEB_OWNERS or not result["source_id"].startswith("tavily-"):
            raise ValueError("web policy source requires a reviewed owner and source ID")
        owner = WEB_OWNERS[host]
        contains_prose = host == "nypl.org"
        label = "source wording retained" if contains_prose else "facts-only derivative"
        note = "Open-weight models generated amendments from published fee, fine, and rule facts."
        if contains_prose:
            note += " Some versions retain source prose, so these rows are withheld from the public release."
        result.update(license=f"source-terms: {owner}, {label}", source_owner=owner,
                      retrieved_on=datetime.fromisoformat(result["fetched_at"]).date().isoformat(),
                      source_terms_note=note, requires_rights_review=contains_prose)
    elif kind in REPOSITORIES:
        _, revision, _ = result["source_id"].split(":", 2)
        prefix = f"/{REPOSITORIES[kind]}/{revision}/"
        if host != "raw.githubusercontent.com" or not url.path.startswith(prefix):
            raise ValueError(f"source URL does not match the pinned {kind} repository")
    elif kind == "ecfr":
        if host != "ecfr.gov" or not url.path.startswith("/api/versioner/"):
            raise ValueError("US-PD eCFR source must come from the federal eCFR versioner")
    elif kind == "eurlex" and host != "eur-lex.europa.eu":
        raise ValueError("EU document reuse label requires an EUR-Lex source")
    elif kind == "blueprint" and result.get("source_url"):
        raise ValueError("PolicyForge blueprint should have internal provenance")
    return result


def _strings(value):
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key != "role":
                yield from _strings(item)


def _key(row):
    return json_text({key: value for key, value in row.items() if key != "meta"})


def _source_metadata(path):
    return {_key(row): row["meta"] for row in read_jsonl(path)}


def _metadata(config, row, source, amendment_provenance, fallback):
    original = source.get(_key(row))
    if original is None and config != "qwen-preferences":
        raise ValueError(f"missing exact source provenance for {config}")
    result = dict(original or {"provenance_scope": "corpus", "source": "HF-R1 audited arm B"})
    result["generated_with"] = sorted(set(result.get("generated_with", fallback))
                                      | {GENERATORS[config.split("-")[0]]})
    if provenance := amendment_provenance.get(result.get("amendment_id")):
        result["source_provenance"] = provenance
    return result


def _external_anchors(cache_dir, b6_dir):
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    anchors, receipts = {}, {}

    def locate(repo, revision, filename):
        file = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision,
                                    token=False, local_files_only=True, cache_dir=cache_dir))
        receipts[f"{repo}@{revision}/{filename}"] = digest(file)
        return file

    for name, (repo, rev, filename) in SOURCES.items():
        file = locate(repo, rev, filename)
        if name in B6_COLUMNS:
            column = B6_COLUMNS[name]
            rows = ParquetFile(file).read(columns=[column]).to_pylist()
        else:
            column, rows = "prompt", read_jsonl(file)
        # The staged evaluator prompts include fixed formatting and, for MMLU-Pro, answer options.
        texts = [*(_strings([row[column] for row in rows])),
                 *(_strings([row["prompt"] for row in read_jsonl(b6_dir / f"{name}.jsonl")]))]
        anchors[f"b6-{name}"] = list(dict.fromkeys(texts))
    for split in ("whole", "hard"):
        texts = []
        for domain in DEONTIC_DOMAINS:
            filename = f"{domain}/{split}-00000-of-00001.parquet"
            table = ParquetFile(locate("gydou/DeonticBench", DEONTIC, filename))
            columns = [name for name in ("text", "question", "statutes") if name in table.schema.names]
            for row in table.read(columns=columns).to_pylist():
                texts.extend(_strings(row))
        anchors[f"deonticbench-{split}"] = list(dict.fromkeys(texts))
    return anchors, receipts


def export_rows(path, out, conflicts, *, exact_training, allow_blocked=False, metadata=None, transform=None,
                withhold=None):
    """Copy rows that pass the evaluation firewall. `withhold(row)` drops rows whose source rights forbid release;
    a frozen training file that loses rows that way is no longer the exact training bytes, and the report says so."""
    if exact_training and transform:
        raise ValueError("cannot rewrite exact training data")
    rows = rejected = withheld = 0
    counts = Counter()
    kept = []
    for line in path.read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        rows += 1
        if withhold and withhold(row):
            withheld += 1
        elif hits := conflicts(row):
            rejected += 1
            counts.update(hits)
        else:
            if transform:
                transformed = transform(row)
                if transformed != row:
                    row = transformed
                    line = (json_text(row) + "\n").encode()
            kept.append((line, row))
    report = {"input_sha256": digest(path), "input_rows": rows, "overlap_rows": rejected,
              "overlap_by_suite": dict(sorted(counts.items())), "exact_training": exact_training,
              "rights_withheld_rows": withheld}
    if exact_training and withheld:
        report["exact_training_bytes"] = False
        report["note"] = "rows withheld for source rights; the released file is a filtered copy of the training file"
    if exact_training and rejected:
        if not allow_blocked:
            raise ValueError(f"{path.name}: frozen training data has evaluation overlap")
        return {**report, "status": "blocked", "released_rows": 0}
    if not kept:
        return {**report, "status": "blocked", "released_rows": 0}
    out.write_bytes(b"".join(line for line, _ in kept))
    if metadata:
        provenance = out.parent / "provenance"
        provenance.mkdir(exist_ok=True)
        target = provenance / out.name
        target.write_text("".join(json_text({"row": index, **metadata(row)}) + "\n"
                                  for index, (_, row) in enumerate(kept)), encoding="utf-8")
        report["provenance_sha256"] = digest(target)
    return {**report, "status": "exported", "released_rows": len(kept), "sha256": digest(out)}


def _card(root, output, entries):
    card = (root / "docs/writeup/dataset-card.md").read_text(encoding="utf-8")
    configs = ["configs:"]
    for name, entry in entries.items():
        if entry["status"] == "exported":
            configs.extend((f"- config_name: {name}", "  data_files:", "  - split: train",
                            f"    path: {name}.jsonl"))
    (output / "README.md").write_text(card.replace("\n---\n", "\n" + "\n".join(configs) + "\n---\n", 1),
                                    encoding="utf-8")


def export(runs, project, out, cache_dir):
    if out.exists():
        raise ValueError("output directory already exists")
    verify_statutes()
    from policyforge.eval.b6 import load_slices

    b6_dir = project / "data/dev/b6"
    load_slices(b6_dir, "dev")
    extras, external_hashes = _external_anchors(cache_dir, b6_dir)
    statutes = ROOT / "fixtures/real-statutes-eval/amendments.jsonl"
    extras["real-statutes-eval"] = [text for row in read_jsonl(statutes)
                                   for text in amendment_texts(Amendment.from_dict(row))]
    firewall = load_firewall(project, project / "data/heldout/policycompiler", extra_anchors=extras)
    source_rows = {row["id"]: row for row in read_jsonl(runs / REALWORLD / "sources.jsonl")}
    known_amendments = {}
    for row in read_jsonl(runs / CORPORA["amendments"][0]):
        provenance = row["provenance"]
        source = source_rows[provenance["source_id"]]
        keys = ("source_url", "license", "fetched_at")
        if source["kind"] != provenance["source_kind"] or any(source[k] != provenance[k] for k in keys):
            raise ValueError("amendment label does not match frozen source provenance")
        known_amendments[row["id"]] = release_provenance(provenance)
    hf_r1 = json.loads((runs / "20261208-hf-r1-data/manifest.json").read_text())
    initial_receipts = {
        tag: json.loads((runs / tag / "run.json").read_text())["overlap_anchors"]
        for tag in (REALWORLD, GLIMMER, QWEN)
    }

    @cache
    def overlaps(text):
        return firewall.overlaps(text)

    def conflicts(row):
        if "old" in row:
            if row["split"] != "train":
                raise ValueError("invalid amendment split")
            texts = amendment_texts(Amendment.from_dict(row))
            texts.extend((row["old"]["reference"], row["new"]["reference"]))
        else:
            texts = list(_strings({key: row[key] for key in
                                   ("prompt", "chosen", "rejected", "messages", "answer", "solution") if key in row}))
        return set().union(*(overlaps(text) for text in texts))

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pf-export-", dir=out.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        entries = {}
        for config, (relative, provenance_file, preserve) in CORPORA.items():
            source = _source_metadata(runs / provenance_file) if provenance_file else {}
            metadata = None
            if provenance_file:
                def metadata(row):
                    return _metadata(config, row, source, known_amendments, hf_r1["generated_with"])
            transform = None
            if config == "amendments":
                def transform(row):
                    return {**row, "provenance": known_amendments[row["id"]]}

                def withhold(row):
                    return bool(known_amendments[row["id"]].get("requires_rights_review"))
            elif metadata:
                def withhold(row, metadata=metadata):
                    return bool(metadata(row).get("source_provenance", {}).get("requires_rights_review"))
            else:
                withhold = None
            entries[config] = {
                "source": relative, "provenance_source": provenance_file,
                **export_rows(runs / relative, staged / f"{config}.jsonl", conflicts,
                              exact_training=preserve, allow_blocked=True, metadata=metadata, transform=transform,
                              withhold=withhold),
            }
            print(json_text({"config": config, **entries[config]}), flush=True)
        review = [amendment_id for amendment_id, p in known_amendments.items() if p.get("requires_rights_review")]
        source_rights = {
            "amendments_by_label": dict(Counter(p["license"] for p in known_amendments.values())),
            "publication_status": "rights_restricted_rows_withheld" if review else "source_labels_reviewed",
            "withheld_amendment_ids": sorted(review),
        }
        receipt = {"source_rights": source_rights, "status": "blocked" if any(e["status"] == "blocked" for e in entries.values()) else "complete",
                   "method": "normalized exact match, 5-gram containment >= 0.8 or Jaccard >= 0.5",
                   "anchors": firewall.receipt, "external_source_sha256": external_hashes,
                   "historical_factory_anchors": initial_receipts,
                   "hf_r1_arm_b": hf_r1["artifacts"]["b"], "configs": entries}
        (staged / "receipt.json").write_text(json_text(receipt) + "\n", encoding="utf-8")
        _card(ROOT, staged, entries)
        shutil.move(staged, out)
    return receipt["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True,
                        help="checkout holding offline data/dev/b6 and data/heldout/policycompiler")
    parser.add_argument("--hf-cache", type=Path, help="local Hub cache with pinned public benchmark files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        return int(export(args.runs, args.project_root, args.out, args.hf_cache) != "complete")
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
