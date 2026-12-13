"""Frozen B6 slices and deterministic local scorers.

GSM8K prefers a boxed number and MMLU-Pro prefers an explicit uppercase option marker.
IFEval uses strict prompt-level scoring over six supported instruction kinds.
Unlike the official loose evaluator, it tries no response variants. Blank
replies fail even negative-only checks, and end phrases must be literal
case-insensitive suffixes (no optional closing quotes).
"""

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from string import ascii_uppercase

SOURCES = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84",
               "ifeval_input_data.jsonl"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              "main/test-00000-of-00001.parquet"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
                 "data/test-00000-of-00001.parquet"),
}
SLICE_VERSION = "b6-v2"
DEFAULT_COUNTS = {"gsm8k": 200, "mmlu_pro": 200, "ifeval": 100}
IFEVAL_ARGS = {
    "punctuation:no_comma": None,
    "startend:quotation": None,
    "startend:end_checker": "end_phrase",
    "keywords:existence": "keywords",
    "keywords:forbidden_words": "forbidden_words",
    "detectable_format:title": None,
}
NUMBER = re.compile(
    r"(?<![\w.])(?:[+-]?(?:\\?\$)?|\\?\$[+-]?)(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?!\w|\.\d)"
)
BOXED = re.compile(r"\\boxed\s*\{\s*([^{}]*?)\s*\}")
ANSWER_MARKER = re.compile(
    r"\b(?:(?P<final>(?i:final\s+(?:answer|option(?:\s+letter)?))\b)(?:\s+(?i:is)\b)?\s*:?"
    r"|(?i:(?:answer|option(?:\s+letter)?)(?:\s+is\b\s*:?|\s*:)))\s*"
    r"(?:\(([A-J])\)|([A-J])(?=[ \t]*(?:$|[.)!,;:?\n—-])))"
)
LETTER = re.compile(r"(?:\(([A-J])\)|([A-J])\)?)[.]?")
OPTION_START = re.compile(r"^(?:\(([A-J])\)|([A-J])[.)])(?:\s|$)")


def _number(reply: str) -> Decimal | None:
    for boxed in reversed(BOXED.findall(reply)):
        if NUMBER.fullmatch(boxed):
            break
    else:
        numbers = NUMBER.findall(reply)
        if not numbers:
            return None
        boxed = numbers[-1]
    return Decimal(boxed.translate(str.maketrans("", "", "\\$,")))


def _letter(reply: str) -> str | None:
    cleaned = reply.replace("*", "").strip()
    matches = list(ANSWER_MARKER.finditer(cleaned))
    if matches:
        match = next((match for match in reversed(matches) if match["final"]), matches[-1])
        return match[2] or match[3]
    for boxed in reversed(BOXED.findall(cleaned)):
        b_match = LETTER.fullmatch(boxed.strip())
        if b_match:
            return b_match[1] or b_match[2]
    last_line = cleaned.rsplit("\n", 1)[-1].strip()
    match = LETTER.fullmatch(last_line) or OPTION_START.match(last_line)
    return (match[1] or match[2]) if match else None


def _ifeval_check(kind: str, args: dict, reply: str) -> bool:
    if kind == "punctuation:no_comma":
        return "," not in reply
    if kind == "startend:quotation":
        return len(reply) >= 2 and reply.startswith('"') and reply.endswith('"')
    if kind == "startend:end_checker":
        return reply.casefold().endswith(args["end_phrase"].strip().casefold())
    if kind == "detectable_format:title":
        return any(title.strip() for title in re.findall(r"<<([^\n]+)>>", reply))
    field = IFEVAL_ARGS[kind]
    if kind == "keywords:existence":
        return all(re.search(re.escape(word), reply, re.IGNORECASE) for word in args[field])
    return not any(re.search(r"\b" + re.escape(word) + r"\b", reply, re.IGNORECASE)
                   for word in args[field])


def assess_reply(name: str, item: dict, reply: str) -> tuple[bool, bool]:
    """Return (correct, parsed). IFEval checks raw text and has no answer parser."""
    if name == "gsm8k":
        number = _number(reply)
        return number == Decimal(item["answer"]), number is not None
    if name == "mmlu_pro":
        letter = _letter(reply)
        return letter == item["answer"], letter is not None
    if name == "ifeval":
        reply = reply.strip()
        return bool(reply) and all(_ifeval_check(kind, args, reply)
                                   for kind, args in item["instructions"]), True
    raise ValueError(f"unknown B6 slice: {name}")


def score_reply(name: str, item: dict, reply: str) -> bool:
    return assess_reply(name, item, reply)[0]


def _normalize(name: str, raw: dict) -> dict | None:
    if name == "ifeval":
        kinds = raw["instruction_id_list"]
        if not kinds or any(kind not in IFEVAL_ARGS for kind in kinds):
            return None
        instructions = []
        for kind, args in zip(kinds, raw["kwargs"], strict=True):
            field = IFEVAL_ARGS[kind]
            try:
                instructions.append((kind, {field: args[field]} if field else {}))
            except KeyError as error:
                raise ValueError(f"IFEval row {raw['key']}: {kind} is missing kwarg {field}") from error
        return {"id": str(raw["key"]), "prompt": raw["prompt"], "instructions": instructions}
    if name == "gsm8k":
        question = raw["question"]
        number = _number(raw["answer"])
        if number is None:
            raise ValueError("GSM8K reference has no valid final number")
        return {"id": hashlib.sha256(question.encode()).hexdigest(), "answer": str(number),
                "prompt": question + "\nGive your final number on its own line."}

    letters = ascii_uppercase[:len(raw["options"])]
    if not 2 <= len(letters) <= 10 or raw["answer"] not in list(letters):
        raise ValueError("invalid MMLU-Pro option list or reference")
    options = "\n".join(f"{letter}. {option}" for letter, option in zip(letters, raw["options"]))
    return {"id": str(raw["question_id"]), "answer": raw["answer"],
            "prompt": raw["question"] + "\n" + options + "\nGive your final option letter on its own line."}


def asset_dir(root: Path, split: str) -> Path:
    return root / ("heldout" if split == "final" else "dev") / "b6"


def _ranked_buckets(name: str, rows: list[dict]) -> dict[str, list[dict]]:
    # Partition after deduplication. The low bit of a versioned SHA-256 digest
    # assigns membership, so slice sizes never move the boundary.
    unique = {}
    ids = set()
    for raw in rows:
        item = _normalize(name, raw)
        if item is not None and item["id"] not in ids:
            unique.setdefault(item["prompt"], item)
            ids.add(item["id"])
    def item_hash(item):
        return hashlib.sha256(f"{SLICE_VERSION}/{name}/{item['id']}".encode()).digest()

    keyed = [(item_hash(item), item) for item in unique.values()]
    ranked = sorted(keyed, key=lambda entry: entry[0])
    buckets = {"dev": [], "final": []}
    for digest, item in ranked:
        buckets["final" if digest[-1] & 1 else "dev"].append(item)
    return buckets


def stage_slices(out: Path, split: str, rows: dict, *, counts: dict | None = None,
                 source_hashes: dict | None = None) -> dict:
    """Freeze a split and record eligible counts for each benchmark and bucket."""
    counts = {**DEFAULT_COUNTS, **(counts or {})}
    if split not in ("dev", "final") or any(size <= 0 for size in counts.values()):
        raise ValueError("expected a dev/final split and positive slice sizes")
    manifest = {"version": SLICE_VERSION, "split": split, "slices": {}}
    files = {}
    for name, (repo, revision, source_file) in SOURCES.items():
        buckets = _ranked_buckets(name, rows[name])
        selected = buckets[split][:counts[name]]
        if not selected or (name != "ifeval" and len(selected) < counts[name]):
            raise ValueError(f"{name}: insufficient eligible rows for {split} "
                             f"({len(selected)} available, {counts[name]} requested)")
        payload = "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n"
                          for item in selected).encode()
        files[name] = payload
        manifest["slices"][name] = {
            "repo": repo, "revision": revision, "source_file": source_file,
            "source_sha256": (source_hashes or {}).get(name),
            "sha256": hashlib.sha256(payload).hexdigest(), "count": len(selected),
            "requested_count": counts[name], "eligible_counts": {key: len(items) for key, items in buckets.items()},
        }

    out.mkdir(parents=True, exist_ok=False)
    for name, payload in files.items():
        (out / f"{name}.jsonl").write_bytes(payload)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_slices(root: Path, split: str) -> tuple[dict, dict]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != SLICE_VERSION or manifest["split"] != split:
        raise ValueError(f"B6 manifest must describe {SLICE_VERSION}/{split}")
    slices = {}
    for name, source in SOURCES.items():
        info = manifest["slices"][name]
        if tuple(info[key] for key in ("repo", "revision", "source_file")) != source:
            raise ValueError(f"{name}: unexpected source revision or file")
        payload = (root / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != info["sha256"]:
            raise ValueError(f"{name}: staged slice failed SHA-256 verification")
        items = [json.loads(line) for line in payload.splitlines()]
        if not items or len(items) != info["count"] or len({item["id"] for item in items}) != len(items):
            raise ValueError(f"{name}: invalid staged item count or IDs")
        slices[name] = items
    return slices, manifest
