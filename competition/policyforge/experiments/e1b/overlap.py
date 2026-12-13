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


@functools.lru_cache(maxsize=2)
def _cached_fresh_blind_hard_v4(seeds: tuple[int, ...] = (101, 202, 303)) -> dict:
    from policyforge.eval.fresh_blind_hard_v4 import get_fresh_blind_hard_v4_fingerprints

    return get_fresh_blind_hard_v4_fingerprints(seeds=seeds)


def jsonl(path: Path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


def grams(tokens: tuple[str, ...]) -> set[tuple[str, ...]]:
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))


def audit(texts, anchors: dict[str, list[str]], *,
          identifiers: dict[str, list[str]] | None = None) -> dict:
    exact = defaultdict(list)
    inverted = defaultdict(list)
    gram_counts = {}
    protected = defaultdict(set)
    for suite, names in (identifiers or {}).items():
        if suite not in anchors:
            raise ValueError(f"missing overlap suite for blocked identifiers: {suite}")
        for name in names:
            protected[name.casefold()].add(suite)
    results = {}
    for benchmark, prompts in anchors.items():
        results[benchmark] = {"prompts": len(prompts), "exact_pairs": 0, "near_pairs": 0,
                              "max_containment": 0.0, "max_jaccard": 0.0}
        if benchmark in (identifiers or {}):
            results[benchmark]["identifier_hits"] = 0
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
        if protected:
            identifier_suites = {suite for token in set(normalized) for suite in protected.get(token, ())}
            for suite in identifier_suites:
                results[suite]["identifier_hits"] += 1
            hits.update(identifier_suites)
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
    from policyforge.eval.fresh_blind_v5 import get_fresh_blind_v5_fingerprints
    from policyforge.eval.wave1_common import firewall_fingerprints

    staged = {name: b6 / f"{name}.jsonl" for name in ("gsm8k", "mmlu_pro", "ifeval")}
    benchmarks = {name: [row["prompt"] for row in jsonl(path)] for name, path in staged.items()}
    benchmarks["screen"] = [compiler_prompt(getattr(item.amendment, version).compiler_view())
                            for item in _adjudicated_items(screen) for version in ("old", "new")]
    benchmarks["tool_use"] = tool_use_firewall_anchors()
    fb_fp = _cached_fresh_blind_v3()
    benchmarks.update(fb_fp["anchors"])
    fb4_fp = _cached_fresh_blind_hard_v4()
    benchmarks.update(fb4_fp["anchors"])
    fb5_fp = get_fresh_blind_v5_fingerprints()
    benchmarks.update(fb5_fp["anchors"])
    files = {**staged, "screen": screen}
    if ifeval:
        benchmarks["ifeval_public"] = [row["prompt"] for row in jsonl(ifeval)]
        files["ifeval_public"] = ifeval
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    hashes["tool_use"] = tool_use_suite_sha256()
    hashes[fb_fp["suite"]] = fb_fp["suite_sha256"]
    hashes[fb4_fp["suite"]] = fb4_fp["suite_sha256"]
    hashes[fb5_fp["suite"]] = fb5_fp["suite_sha256"]
    for fingerprints in firewall_fingerprints():
        benchmarks.update(fingerprints["anchors"])
        hashes[fingerprints["suite"]] = fingerprints["suite_sha256"]
    if parquet:
        questions, parquet_hashes = parquet_questions(parquet)
        if questions.keys() & benchmarks.keys():
            raise ValueError("duplicate staged and public benchmark names")
        benchmarks.update(questions)
        hashes.update(parquet_hashes)
    return benchmarks, hashes



COMPOSITE_AUDIT_SCHEMA = "policyforge-composite-overlap-v1"
COMPOSITE_TEXT_FIELDS = ("prompt", "answer", "policy_text", "old_prompt", "old_answer", "old_policy_text")


def composite_suite_minimums() -> dict[str, int]:
    from policyforge.eval.report_benchmarks import STRICT_SUITES

    return {
        "dev": 50,
        "dev-hard": 50,
        "heldout": 50,
        "screen": 10,
        "screen-v2": 20,
        "policycompiler": 40,
        "fresh-dec2026": 20,
        "fresh-dec2026-w2": 20,
        **dict.fromkeys(STRICT_SUITES, 10),
        "real-statutes-eval": 15,
        "b6-ifeval": 20,
        "b6-gsm8k": 50,
        "b6-mmlu_pro": 50,
        "deonticbench-whole": 50,
        "deonticbench-hard": 50,
        "fresh_dec12_realworld": 32,
        "fresh-blind-v3": 10,
        "fresh-blind-hard-v4": 10,
        "fresh_blind_v5": 10,
        "periodic_probe_48": 48,
        "tool_use": 10,
        "transfer_battery": 50,
        "native_retention": 50,
    }


def composite_pool_texts(raw: bytes) -> list[tuple[str, str]]:
    """Audit both policy versions, generator tags, and every independent component target."""
    texts = []
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line)
        if (row["id"] in seen or row["split"] != "train"
                or len(row["components"]) not in (2, 3)
                or not isinstance(row.get("generator"), str) or not row["generator"].strip()):
            raise ValueError("invalid train-only composite pool row")
        seen.add(row["id"])
        texts.append((row["id"], row["generator"]))
        for item in (row, *row["components"]):
            if item["split"] != "train":
                raise ValueError("composite audit received a non-train component")
            for name in COMPOSITE_TEXT_FIELDS:
                text = item[name]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"missing auditable composite field: {name}")
                texts.append((row["id"], text))
    if not texts:
        raise ValueError("composite pool has no auditable text")
    return list(dict.fromkeys(texts))


def audit_composite_pool(pool: Path, anchors: dict[str, list[str]]) -> dict:
    """Run on the firewall side and export only digests, coverage and hit counts."""
    from policyforge.eval.report_benchmarks import IDENTIFIER_MARKERS

    minimums = composite_suite_minimums()
    if set(anchors) != set(minimums):
        raise ValueError(f"composite pool audit requires all {len(minimums)} canonical suite names")
    if any(len(set(anchors[name])) < minimum or any(not words(text) for text in anchors[name])
           for name, minimum in minimums.items()):
        raise ValueError("missing or underpopulated composite firewall anchors")
    raw = pool.read_bytes()
    texts = composite_pool_texts(raw)
    marker_hits = len({row_id for row_id, text in texts if IDENTIFIER_MARKERS.search(text)})
    result = audit(texts, anchors, identifiers=wave1_identifiers())
    overlap_conflicts = {conflict["row"] for conflict in result["conflicts"]}
    if marker_hits:
        overlap_conflicts.update(row_id for row_id, text in texts if IDENTIFIER_MARKERS.search(text))
    return {
        "schema": COMPOSITE_AUDIT_SCHEMA,
        "pool_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(raw.splitlines()),
        "texts": len(texts),
        "conflicts": len(overlap_conflicts),
        "identifier_marker_hits": marker_hits,
        "suites": {
            name: {
                **stats,
                "sha256": hashlib.sha256(json.dumps(anchors[name], ensure_ascii=False).encode()).hexdigest(),
            }
            for name, stats in sorted(result["results"].items())
        },
    }


def verify_composite_receipt(
    raw: bytes,
    receipt: dict,
    *,
    expected_suite_hashes: dict[str, str] | None = None,
) -> None:
    """Check an aggregate receipt from the canonical firewall operator."""
    import math

    minimums = composite_suite_minimums()
    if (not isinstance(receipt, dict) or receipt.get("schema") != COMPOSITE_AUDIT_SCHEMA
            or receipt.get("pool_sha256") != hashlib.sha256(raw).hexdigest()
            or type(receipt.get("rows")) is not int or receipt["rows"] != len(raw.splitlines())
            or type(receipt.get("texts")) is not int or receipt["texts"] != len(composite_pool_texts(raw))):
        raise ValueError("firewall receipt is not bound to this composite pool")
    if type(receipt.get("identifier_marker_hits", 0)) is not int or receipt.get("identifier_marker_hits", 0) != 0:
        raise ValueError("composite pool firewall reports benchmark identifier marker hits")
    suites = receipt.get("suites", {})
    if not isinstance(suites, dict) or set(suites) != set(minimums) or any(
        not isinstance(suites[name], dict) or type(suites[name].get("prompts")) is not int
        or suites[name]["prompts"] < minimum or not isinstance(suites[name].get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", suites[name]["sha256"])
        for name, minimum in minimums.items()
    ):
        raise ValueError(f"firewall receipt must cover all {len(minimums)} canonical suites")
    if expected_suite_hashes is not None:
        if set(expected_suite_hashes) != set(minimums) or any(
            suites[name]["sha256"] != expected_suite_hashes[name] for name in minimums
        ):
            raise ValueError("firewall receipt suite hashes do not match pinned canonical anchors")
    for name, stats in suites.items():
        mc, mj = stats.get("max_containment"), stats.get("max_jaccard")
        if (not isinstance(mc, (int, float)) or isinstance(mc, bool) or not math.isfinite(mc) or not (0.0 <= mc < 0.8)
                or not isinstance(mj, (int, float)) or isinstance(mj, bool) or not math.isfinite(mj) or not (0.0 <= mj < 0.5)):
            raise ValueError(f"composite pool firewall reports out-of-range overlap score on {name}")
    counts = [receipt.get("conflicts"),
              *(stats.get(metric) for stats in suites.values() for metric in ("exact_pairs", "near_pairs"))]
    if any(type(count) is not int or count != 0 for count in counts):
        raise ValueError("composite pool firewall reports overlap or missing hit counts")


def wave1_identifiers() -> dict[str, list[str]]:
    from policyforge.eval.wave1_common import firewall_fingerprints

    return {group["suite"]: [*group["families"], *group.get("fields", ())]
            for group in firewall_fingerprints() if group["families"] or group.get("fields")}


def audit_wave1_training(paths: list[Path]) -> dict:
    """Stream accessible training rows through both sealed instruments' overlap checks."""
    from policyforge.eval.wave1_common import firewall_fingerprints

    if not paths:
        raise ValueError("no training paths supplied")

    def strings(value):
        if isinstance(value, str):
            if value.strip():
                yield value
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)
        elif isinstance(value, dict):
            yield from value
            for child in value.values():
                yield from strings(child)

    counts = {}

    def texts():
        for path in paths:
            with path.open("rb") as source:
                hasher = hashlib.sha256()
                rows = checked = 0
                for line in source:
                    hasher.update(line)
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        raise ValueError(f"{path}:{rows + 1} is not valid training JSONL") from None
                    if not isinstance(row, dict):
                        raise ValueError(f"{path}:{rows + 1} is not a training object")
                    rows += 1
                    for text in dict.fromkeys(strings(row)):
                        checked += 1
                        yield (str(path), rows), text
                if not rows or not checked:
                    raise ValueError(f"{path} has no auditable training rows")
                counts[str(path)] = {"sha256": hasher.hexdigest(), "rows": rows, "texts_checked": checked}

    anchors = {suite: prompts for group in firewall_fingerprints() for suite, prompts in group["anchors"].items()}
    result = audit(texts(), anchors, identifiers=wave1_identifiers())
    return {"files": counts, **result}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composite-pool", type=Path)
    parser.add_argument("--anchors-json", type=Path, help="Canonical suite-to-anchors mapping, firewall side only")
    parser.add_argument("--training", type=Path)
    parser.add_argument("--b6", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--parquet", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--ifeval-all", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.composite_pool:
        if args.anchors_json is None or any((args.training, args.b6, args.screen, args.parquet, args.ifeval_all)):
            parser.error("composite auditing requires --composite-pool and --anchors-json")
        receipt = audit_composite_pool(args.composite_pool, json.loads(args.anchors_json.read_bytes()))
        with args.out.open("x") as output:
            output.write(json.dumps(receipt, indent=2) + "\n")
        return bool(receipt["conflicts"])
    if args.anchors_json or not all((args.training, args.b6, args.screen)):
        parser.error("the standard audit requires --training, --b6 and --screen")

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
        **audit(messages, benchmarks, identifiers=wave1_identifiers()),
    }
    with args.out.open("x") as output:
        output.write(json.dumps(receipt, indent=2) + "\n")
    return bool(receipt["conflicts"])


if __name__ == "__main__":
    raise SystemExit(main())
