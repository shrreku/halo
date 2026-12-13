"""Drop preference rows that overlap screen-v2 or the sealed real-statutes eval, and save the report.

Every message of a row (prompt turns, chosen and rejected replies) is checked against each eval amendment's prose and
its compiler prompt, with the repository firewall's rule: normalized exact match, 5-gram containment >= 0.8 on the
shorter text, or 5-gram Jaccard >= 0.5. The full repair firewall (dev, dev-hard, screen, screen-v2, heldout,
PolicyCompiler) already ran when the pairs were built; real-statutes-eval is not one of its splits, so this pass
adds it. Only counts and row indices are written, never eval text.

    .venv/bin/python experiments/glimmer/overlap_filter.py --pairs IN.jsonl --out-dir runs/<run>/train-data
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from policyforge.data_factory.sources import amendment_texts, grams, words
from policyforge.eval.screen_v2 import load_screen_v2
from policyforge.world.types import Amendment

ROOT = Path(__file__).resolve().parents[2]
REAL_STATUTES = ROOT / "fixtures/real-statutes-eval/amendments.jsonl"


def eval_anchors(root: Path = ROOT) -> dict[str, list[str]]:
    screen_v2, _ = load_screen_v2(root / "fixtures/screen-v2")
    statutes = [Amendment.from_dict(json.loads(line))
                for line in (root / "fixtures/real-statutes-eval/amendments.jsonl").read_text().splitlines()
                if line.strip()]
    return {"screen-v2": [text for item in screen_v2 for text in amendment_texts(item.amendment)],
            "real-statutes-eval": [text for amendment in statutes for text in amendment_texts(amendment)]}


class Index:
    def __init__(self, anchors: dict[str, list[str]]):
        self.exact = defaultdict(set)
        self.inverted = defaultdict(list)
        self.sizes = {}
        for suite, texts in anchors.items():
            for number, text in enumerate(texts):
                tokens = words(text)
                self.exact[tokens].add(suite)
                shingles = grams(tokens)
                self.sizes[suite, number] = len(shingles)
                for shingle in shingles:
                    self.inverted[shingle].append((suite, number))

    def check(self, text: str) -> tuple[set[str], dict[str, float]]:
        tokens = words(text)
        shingles = grams(tokens)
        hits = set(self.exact.get(tokens, ()))
        peak: dict[str, float] = {}
        shared_by_key = Counter(key for shingle in shingles for key in self.inverted.get(shingle, ()))
        for key, shared in shared_by_key.items():
            size = self.sizes[key]
            containment = shared / max(1, min(len(shingles), size))
            jaccard = shared / (len(shingles) + size - shared)
            peak[key[0]] = max(peak.get(key[0], 0.0), containment)
            if containment >= 0.8 or jaccard >= 0.5:
                hits.add(key[0])
        return hits, peak


def row_texts(row: dict) -> list[str]:
    texts = []
    for field in ("prompt", "chosen", "rejected", "messages"):
        value = row.get(field)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts.extend(turn["content"] for turn in value if isinstance(turn, dict)
                         and isinstance(turn.get("content"), str))
    return texts


def filter_rows(rows: list[dict], anchors: dict[str, list[str]]) -> tuple[list[dict], dict]:
    index = Index(anchors)
    kept, dropped = [], []
    by_suite = Counter()
    peak = {suite: 0.0 for suite in anchors}
    for number, row in enumerate(rows):
        hits = set()
        for text in row_texts(row):
            found, row_peak = index.check(text)
            hits |= found
            for suite, value in row_peak.items():
                peak[suite] = max(peak[suite], value)
        if hits:
            dropped.append({"row": number, "suites": sorted(hits)})
            by_suite.update(hits)
        else:
            kept.append(row)
    report = {"rows": len(rows), "kept": len(kept), "dropped": len(dropped), "dropped_by_suite": dict(by_suite),
              "max_5gram_containment": peak, "anchor_texts": {suite: len(texts) for suite, texts in anchors.items()},
              "anchor_sha256": {suite: hashlib.sha256(json.dumps(texts).encode()).hexdigest()
                                for suite, texts in anchors.items()},
              "method": "normalized exact match, 5-gram containment >= 0.8 on the shorter text or Jaccard >= 0.5",
              "dropped_rows": dropped}
    return kept, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, action="append", required=True, help="JSONL, repeatable")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", default="pairs")
    args = parser.parse_args(argv)
    rows = [json.loads(line) for path in args.pairs for line in path.read_text().splitlines() if line.strip()]
    kept, report = filter_rows(rows, eval_anchors())
    report["inputs"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.pairs}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.name}.jsonl"
    with out.open("x") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["output_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    (args.out_dir / f"{args.name}.overlap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("rows", "kept", "dropped", "dropped_by_suite",
                                                   "max_5gram_containment")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
