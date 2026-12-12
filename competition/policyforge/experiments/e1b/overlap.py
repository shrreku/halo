"""Audit E1B candidate text against benchmark prompts without exporting benchmark text."""

import argparse
import functools
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from policyforge.eval.command import _adjudicated_items
from policyforge.eval.compile import compiler_prompt
from policyforge.eval.fresh_blind_v3 import get_fresh_blind_v3_fingerprints
from policyforge.eval.tool_use import suite_sha256 as tool_use_suite_sha256
from policyforge.eval.tool_use import tool_use_firewall_anchors


@functools.lru_cache(maxsize=2)
def _cached_fresh_blind_v3(seeds: tuple[int, ...] = (101, 202, 303)) -> dict:
    return get_fresh_blind_v3_fingerprints(seeds=seeds)


def jsonl(path: Path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


def grams(tokens: tuple[str, ...]) -> set[tuple[str, ...]]:
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def audit(texts, anchors: dict[str, list[str]]) -> dict:
    exact = defaultdict(list)
    inverted = defaultdict(list)
    gram_counts = {}
    results = {}
    for benchmark, prompts in anchors.items():
        results[benchmark] = {"prompts": len(prompts), "exact_pairs": 0, "near_pairs": 0,
                              "max_containment": 0.0, "max_jaccard": 0.0}
        for number, prompt in enumerate(prompts):
            key = (benchmark, number)
            normalized = words(prompt)
            exact[normalized].append(key)
            shingles = grams(normalized)
            gram_counts[key] = len(shingles)
            for shingle in shingles:
                inverted[shingle].append(key)

    conflicts = []
    for row, text in texts:
        normalized = words(text)
        identical = exact.get(normalized, [])
        for benchmark, _ in identical:
            results[benchmark]["exact_pairs"] += 1
        shingles = grams(normalized)
        overlaps = Counter(key for shingle in shingles for key in inverted.get(shingle, ()))
        hits = {benchmark for benchmark, _ in identical}
        for key, shared in overlaps.items():
            result = results[key[0]]
            size = gram_counts[key]
            containment = shared / min(len(shingles), size)
            jaccard = shared / (len(shingles) + size - shared)
            result["max_containment"] = max(result["max_containment"], containment)
            result["max_jaccard"] = max(result["max_jaccard"], jaccard)
            if containment >= 0.8 or jaccard >= 0.5:
                result["near_pairs"] += 1
                hits.add(key[0])
        if hits:
            conflicts.append({"row": row, "benchmarks": sorted(hits)})
    return {"results": results, "conflicts": conflicts}


def audit_deonticbench(rows: dict, paths: list[Path]) -> list[dict]:
    """Audit release artifacts against pinned eval text without emitting anchors."""
    from experiments.ext_eval.audit import row_texts
    from policyforge.eval.deonticbench import sha256, strict_json
    from scripts.export_pf_realworld import _strings

    anchors = {
        f"deonticbench-{subset}": list(dict.fromkeys(
            row[column] for row in items for column in ("text", "question", "statutes") if column in row
        ))
        for subset, items in rows.items()
    }
    files = []
    for path in paths:
        raw = path.read_bytes()
        training = [strict_json(line) for line in raw.splitlines() if line.strip()]
        texts = [(index, text) for index, row in enumerate(training, 1)
                 for text in row_texts(row) if text.strip()]
        covered = len({index for index, _ in texts})
        if not training or covered != len(training):
            raise ValueError(f"missing auditable policy text in {path}")
        for index, row in enumerate(training, 1):
            targets = {key: row.get(key) for key in ("answer", "chosen", "rejected", "solution", "program", "pairs")}
            for key in ("messages", "prompt"):
                turns = row.get(key)
                if isinstance(turns, list):
                    targets[key] = [turn.get("content") for turn in turns if turn.get("role") == "assistant"]
            texts.extend((index, text) for text in _strings(targets))
        texts = list(dict.fromkeys(texts))
        result = audit(texts, anchors)
        by_row = defaultdict(set)
        for conflict in result["conflicts"]:
            by_row[conflict["row"]].update(conflict["benchmarks"])
        result["conflicts"] = [{"row": index, "benchmarks": sorted(suites)}
                               for index, suites in sorted(by_row.items())]
        files.append({"path": str(path), "sha256": sha256(raw), "rows": len(training),
                      "texts_checked": len(texts), **result})
    return files


def parquet_questions(sources: list[tuple[str, Path]]) -> tuple[dict, dict]:
    from pyarrow import parquet

    benchmarks = {}
    hashes = {}
    for name, path in sources:
        if name in benchmarks:
            raise ValueError(f"duplicate benchmark source name: {name}")
        benchmarks[name] = parquet.read_table(path, columns=["question"])["question"].to_pylist()
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return benchmarks, hashes


def load_anchors(b6: Path, screen: Path, parquet: list[tuple[str, Path]], ifeval: Path | None):
    staged = {name: b6 / f"{name}.jsonl" for name in ("gsm8k", "mmlu_pro", "ifeval")}
    benchmarks = {name: [row["prompt"] for row in jsonl(path)] for name, path in staged.items()}
    benchmarks["screen"] = [compiler_prompt(getattr(item.amendment, version).compiler_view())
                            for item in _adjudicated_items(screen) for version in ("old", "new")]
    benchmarks["tool_use"] = tool_use_firewall_anchors()
    fb_fp = _cached_fresh_blind_v3()
    benchmarks.update(fb_fp["anchors"])
    files = {**staged, "screen": screen}
    if ifeval:
        benchmarks["ifeval_public"] = [row["prompt"] for row in jsonl(ifeval)]
        files["ifeval_public"] = ifeval
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    hashes["tool_use"] = tool_use_suite_sha256()
    hashes[fb_fp["suite"]] = fb_fp["suite_sha256"]
    if parquet:
        questions, parquet_hashes = parquet_questions(parquet)
        if questions.keys() & benchmarks.keys():
            raise ValueError("duplicate staged and public benchmark names")
        benchmarks.update(questions)
        hashes.update(parquet_hashes)
    return benchmarks, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--b6", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--parquet", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--ifeval-all", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    benchmarks, hashes = load_anchors(args.b6, args.screen,
                                      [(name, Path(path)) for name, path in args.parquet], args.ifeval_all)
    messages = []
    for number, row in enumerate(jsonl(args.training), 1):
        prompt = row["prompt"]
        if isinstance(prompt, str):
            messages.append((number, prompt))
        else:
            messages.extend((number, turn["content"]) for turn in prompt)
    receipt = {
        "train_sha256": hashlib.sha256(args.training.read_bytes()).hexdigest(),
        "benchmark_file_sha256": hashes,
        "messages": len(messages),
        "method": "Normalized exact match, 5-gram containment >= 0.8 on the shorter string or Jaccard >= 0.5.",
        **audit(messages, benchmarks),
    }
    with args.out.open("x") as output:
        output.write(json.dumps(receipt, indent=2) + "\n")
    return bool(receipt["conflicts"])


if __name__ == "__main__":
    raise SystemExit(main())
