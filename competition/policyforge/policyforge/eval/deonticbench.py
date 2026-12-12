"""Offline hard-split transfer evaluation of the pinned gydou/DeonticBench dataset.

See https://huggingface.co/datasets/gydou/DeonticBench for attribution (CC BY 4.0).
This adapter uses native case text and excludes gold labels and reference Prolog
from inference. Supports three explicit protocols:
- ``compile-once`` (protocol 1, default): PolicyForge compile-once variant on shared-statute subsets.
- ``case-compile`` (protocol 2): statute + case together compiled to a case-specific C1 Python rule.
- ``direct`` (protocol 3): strict-JSON direct answers across all five subsets.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from policyforge.world.types import Field

from .c1_passk import Outcome, assess_candidates, score_reply, valid_output
from .compile import compiler_prompt

REPO = "gydou/DeonticBench"
REVISION = "805fb0529d7ae295679c5c1730765ec07d2c20ac"
HARD_COUNTS = {"airline": 80, "housing": 78, "sara_binary": 30, "sara_numeric": 35, "uscis-aao": 28}
HARD_SHA256 = {
    "airline": "e45cad6c5f1719baaf52fde3aaa6daf626dbec4cd3ad6a731d2a868c38db85e8",
    "housing": "39906400943ef8c3220188189de3612944588a45689bf966888e15fe7c11b916",
    "sara_binary": "ff8b295b33e1356767c7fdd37af4bf76d4e959a36bd1bbb45ea4bba63293c0df",
    "sara_numeric": "d97c29e51f8ead262145a0e61948bea72cd85af7d148e62b7a363ee802c8bc55",
    "uscis-aao": "841fbaa5ac003d21bdd4750d9174462f7ab2c7094a71314503544e0fd93ab717",
}
FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures/ext-eval/deonticbench/synthetic.json"
FIXTURE_SHA256 = "aa830f11d8bf97d73f299285ea20d01378520e690a6155c8ed0f4b3e50bfd6eb"
COMPILE_SUBSETS = ("airline", "sara_binary", "sara_numeric")
MODES = ("compile-once", "case-compile", "direct")
DEFAULT_MODE = "compile-once"
PROTOCOL_BY_MODE = {"compile-once": 1, "case-compile": 2, "direct": 3}
OUTPUTS = {
    "airline": ["number"], "housing": ["yes", "no"], "sara_binary": ["0", "1"],
    "sara_numeric": ["number"], "uscis-aao": ["Accepted", "Dismissed"],
}
COMMON = {"id", "question", "label", "statutes", "reference_prolog"}
SCHEMAS = {subset: COMMON | ({"state"} if subset == "housing" else {"text"})
           for subset in HARD_COUNTS}
SCHEMAS["uscis-aao"].add("case_number")
FIELDS = [
    asdict(Field("facts", "str", "Facts of a new case in natural language.")),
    asdict(Field("question", "str", "Question or proposition about those facts.")),
]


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


def default_snapshot() -> Path:
    hf_home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) /
                                  "huggingface")).expanduser()
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub")))
    return cache.expanduser() / "datasets--gydou--DeonticBench" / "snapshots" / REVISION


def _pinned(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw) != expected:
        raise ValueError(f"DeonticBench pinned SHA-256 mismatch: {path}")
    return raw


def _expected(subset: str, row: dict):
    value = row["label"]
    return int(value) if OUTPUTS[subset] == ["number"] else value


def _validate_rows(subset: str, rows: list[dict], count: int) -> None:
    if len(rows) != count or len({row["id"] for row in rows}) != count:
        raise ValueError(f"unexpected DeonticBench population: {subset}")
    for row in rows:
        if any(not isinstance(value, str) or not value.strip() for value in row.values()):
            raise ValueError(f"unexpected DeonticBench column value: {subset}")
        if not valid_output(_expected(subset, row), OUTPUTS[subset]):
            raise ValueError(f"unexpected DeonticBench gold label: {subset}")


def load_hard(snapshot: Path) -> tuple[dict, dict]:
    """Read only hard Parquet files, verifying immutable bytes before decoding."""
    from pyarrow import BufferReader
    from pyarrow.parquet import ParquetFile

    rows = {}
    for subset, expected_sha in HARD_SHA256.items():
        raw = _pinned(snapshot / subset / "hard-00000-of-00001.parquet", expected_sha)
        table = ParquetFile(BufferReader(raw))
        schema = table.schema_arrow
        if set(schema.names) != SCHEMAS[subset] or any(str(field.type) != "string" for field in schema):
            raise ValueError(f"unexpected DeonticBench Parquet schema: {subset}")
        # Do not load reference programs or case numbers into the evaluation.
        items = table.read(columns=sorted(SCHEMAS[subset] - {"reference_prolog", "case_number"})).to_pylist()
        _validate_rows(subset, items, HARD_COUNTS[subset])
        rows[subset] = items
    identity = {"repo": REPO, "revision": REVISION, "split": "hard", "files_sha256": HARD_SHA256}
    return rows, identity


def load_fixture(path: Path = FIXTURE_PATH) -> tuple[dict, dict]:
    rows = strict_json(_pinned(path, FIXTURE_SHA256))
    for subset in HARD_COUNTS:
        _validate_rows(subset, rows[subset], 2)
    return rows, {"split": "synthetic", "fixture_sha256": FIXTURE_SHA256}


@dataclass(frozen=True)
class Task:
    id: str
    subset: str
    prompt: str
    rows: list[dict]
    compile: bool
    case_specific: bool = False


def _public_policy(subset: str, statute: str) -> str:
    instruction = {
        "airline": "Compute the total cost in US dollars for the itinerary described by facts.",
        "sara_binary": "Return '1' when the proposition in question follows from the facts and statute, else '0'.",
        "sara_numeric": "Compute the requested amount in US dollars. Return the amount rounded to a whole dollar.",
    }[subset]
    return statute + "\n\n" + instruction


def _case_compile_policy(subset: str, row: dict) -> str:
    instruction = {
        "airline": (
            "Compute the total cost in US dollars for this itinerary. "
            "Write decide(case) to compute and return the numeric answer directly from the statute "
            "and case facts above (case is an empty dict)."
        ),
        "sara_binary": (
            "Return '1' when the proposition in question follows from the facts and statute above, else '0'. "
            "Write decide(case) to compute and return '1' or '0' directly from the statute "
            "and case facts above (case is an empty dict)."
        ),
        "sara_numeric": (
            "Compute the requested amount in US dollars rounded to a whole dollar. "
            "Write decide(case) to compute and return the numeric answer directly from the statute "
            "and case facts above (case is an empty dict)."
        ),
    }[subset]
    return (
        row["statutes"]
        + "\n\nCase facts:\n" + row["text"]
        + "\n\nQuestion:\n" + row["question"]
        + "\n\n" + instruction
    )


def _direct_prompt(subset: str, row: dict) -> str:
    context = {key: row[key] for key in ("statutes", "question", "state", "text") if key in row}
    if OUTPUTS[subset] == ["number"]:
        value_spec = "a finite integer (or numeric) value rounded to a whole dollar"
    else:
        value_spec = f"one of these string values: {json_text(OUTPUTS[subset])}"
    return ("Answer the question using the supplied context. Return a JSON object with only the key "
            f"\"answer\" and {value_spec}.\n" + json_text(context))


def tasks_for(rows: dict, mode: str = DEFAULT_MODE) -> list[Task]:
    if mode not in MODES:
        raise ValueError(f"unknown DeonticBench mode: {mode!r} (expected one of {', '.join(MODES)})")
    tasks = []
    for subset in HARD_COUNTS:
        if mode == "compile-once" and subset in COMPILE_SUBSETS:
            by_statute = {}
            for row in rows[subset]:
                by_statute.setdefault(row["statutes"], []).append(row)
            for statute, group in by_statute.items():
                view = {"policy": _public_policy(subset, statute), "fields": FIELDS, "outputs": OUTPUTS[subset]}
                task_id = f"{subset}:{sha256(statute.encode())}"
                tasks.append(Task(task_id, subset, compiler_prompt(view), group, True))
        elif mode == "case-compile" and subset in COMPILE_SUBSETS:
            for row in rows[subset]:
                view = {"policy": _case_compile_policy(subset, row), "fields": [], "outputs": OUTPUTS[subset]}
                tasks.append(Task(f"{subset}:{row['id']}", subset, compiler_prompt(view), [row], True, True))
        else:
            tasks.extend(Task(f"{subset}:{row['id']}", subset, _direct_prompt(subset, row), [row], False)
                         for row in rows[subset])
    return tasks


def _answer(reply: str, outputs: list) -> Outcome:
    try:
        obj = strict_json(reply)
    except (ValueError, RecursionError):
        return Outcome(error="invalid_json")
    if not isinstance(obj, dict) or set(obj) != {"answer"} or not valid_output(obj["answer"], outputs):
        return Outcome(error="invalid_output")
    return Outcome(obj["answer"])


def label_self_test_replies(task: Task) -> list[str]:
    """Oracle round trip for the hard-split scorer and row mapping."""
    return [json_text({"answer": _expected(task.subset, row)}) for row in task.rows]


def fixture_replies(task: Task) -> list[str]:
    if task.compile:
        if task.case_specific:
            row = task.rows[0]
            if task.subset == "airline":
                body = f"return 2 * {int(row['text'])}"
            elif task.subset == "sara_binary":
                body = f"return {'1' if row['text'] == 'bright' else '0'!r}"
            else:
                body = f"return {int(row['text'])} + 1"
        else:
            body = {
                "airline": "return 2 * int(case['facts']) if case['facts'].isdigit() else 0",
                "sara_binary": "return '1' if case['facts'] == 'bright' else '0'",
                "sara_numeric": "return int(case['facts']) + 1 if case['facts'].isdigit() else 0",
            }[task.subset]
        program = f"```python\ndef decide(case):\n    {body}\n```"
        return [program, "", "", ""]
    row = task.rows[0]
    if task.subset == "airline":
        value = 2 * int(row["text"])
    elif task.subset == "sara_binary":
        value = "1" if row["text"] == "bright" else "0"
    elif task.subset == "sara_numeric":
        value = int(row["text"]) + 1
    elif task.subset == "housing":
        value = "yes" if "blue" in row["statutes"] else "no"
    else:
        value = "Accepted" if "green" in row["text"] else "Dismissed"
    return [json_text({"answer": value})]


def _correct(predicted, expected) -> bool:
    if predicted is None:
        return False
    if type(expected) is int:
        return abs(predicted - expected) <= 1
    return predicted == expected


def _summary(rows: list[dict], key: str) -> dict:
    def aggregate(group: list[dict]) -> dict:
        correct = sum(_correct(row[key]["value"], row["expected"]) for row in group)
        return {"case_count": len(group), "correct": correct, "accuracy": correct / len(group),
                "invalid": sum(row[key]["error"] is not None for row in group)}

    subsets = {}
    for subset, labels in OUTPUTS.items():
        group = [row for row in rows if row["subset"] == subset]
        if not group:
            continue
        metric = subsets[subset] = aggregate(group)
        if labels != ["number"]:
            scores = []
            for label in labels:
                relevant = sum(row["expected"] == label for row in group)
                predicted = sum(row[key]["value"] == label for row in group)
                true_positive = sum(row["expected"] == row[key]["value"] == label for row in group)
                scores.append(2 * true_positive / (relevant + predicted) if relevant + predicted else 0.0)
            metric["macro_f1"] = sum(scores) / len(scores)
        else:
            metric["numeric_tolerance"] = 1
    return {**aggregate(rows), "by_subset": subsets}


def score(tasks: list[Task], replies: dict[str, list[str]], k: int, *, label_self_test: bool = False) -> tuple:
    """Recompute both metrics from raw replies. Secondary support is compile tasks only."""
    if set(replies) != {task.id for task in tasks} or k < 1:
        raise ValueError("saved replies must match the exact task population")
    predictions, checks = [], {}
    for task in tasks:
        outputs = OUTPUTS[task.subset]
        candidates = replies[task.id]
        expected_count = len(task.rows) if label_self_test else k if task.compile else 1
        if (not isinstance(candidates, list) or len(candidates) != expected_count
                or any(not isinstance(candidate, str) for candidate in candidates)):
            raise ValueError(f"wrong candidate population: {task.id}")
        checked = [None] * len(task.rows)
        if label_self_test or not task.compile:
            primary = [_answer(candidate, outputs) for candidate in candidates]
        else:
            if task.case_specific:
                fields, cases = [], [{}]
            else:
                fields = FIELDS
                cases = [{"facts": row["text"], "question": row["question"]} for row in task.rows]
            if k > 1:
                result = assess_candidates(candidates, fields, outputs, cases)
                primary, checked = result.primary, result.checked
                checks[task.id] = {"selected_index": result.selection.selected_index,
                                   "checks": result.selection.checks}
            else:
                primary = score_reply(candidates[0], outputs, cases)
        for row, outcome, secondary in zip(task.rows, primary, checked, strict=True):
            predictions.append({"subset": task.subset, "case_id": row["id"], "task_id": task.id,
                                "expected": _expected(task.subset, row), "pass_at_1": asdict(outcome),
                                "c1_checked_pass_at_k": asdict(secondary) if secondary is not None else None})
    scaled = [row for row in predictions if row["c1_checked_pass_at_k"] is not None]
    compile_task_ids = {task.id for task in tasks if task.compile}
    compile_rows = []
    if not label_self_test:
        compile_rows = [row for row in predictions if row["task_id"] in compile_task_ids]
    metrics = {"pass_at_1": _summary(predictions, "pass_at_1"), "task_count": len(tasks),
               "compile_task_count": sum(task.compile for task in tasks) if compile_rows else 0,
               "compile_pass_at_1": _summary(compile_rows, "pass_at_1") if compile_rows else None,
               "c1_checked_pass_at_k": _summary(scaled, "c1_checked_pass_at_k") if scaled else None}
    if scaled:
        metrics["c1_checked_pass_at_k"]["k"] = k
    return metrics, predictions, checks
