"""Offline, report-only zero-shot slice of four pinned LegalBench tasks.

LegalBench: https://github.com/HazyResearch/legalbench, data nguha/legalbench (CC-BY-4.0 collection;
per-task licenses are in the pin manifest). Prompts keep each task's upstream instruction and item
template but drop the few-shot examples. Replies are parsed deterministically. A reply that does not
start with exactly one allowed label counts as invalid and incorrect.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .deonticbench import sha256, strict_json
from .report_benchmarks import LEGAL_TASKS, legal_rows, load_assets

FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures/ext-eval/legalbench/synthetic.json"
FIXTURE_SHA256 = "9ae527a6d9973976f376921a57c1d159ffe367bd5aa34c25cd6111086e210ea7"
SAMPLE_VERSION = 1
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_PREFIX = re.compile(r"^(?:(?:answer|label)\s*[:\-]\s*)?[\s\"'`*_(\[]*", re.IGNORECASE)


@dataclass(frozen=True)
class Task:
    id: str
    task: str
    prompt: str
    expected: str


def labels_of(task: str) -> tuple[str, ...]:
    return LEGAL_TASKS[task][1]


def parse_label(task: str, reply: str) -> str | None:
    """Return the allowed label the first non-empty line starts with, else None."""
    lines = [line for line in reply.strip().splitlines() if line.strip()]
    if not lines:
        return None
    head = _PREFIX.sub("", lines[0].strip(), count=1)
    for label in sorted(labels_of(task), key=len, reverse=True):
        if len(label) == 1:  # a bare letter must stand alone, so "A claim is covered" is not an answer
            if re.match(re.escape(label) + r"(?:[\s*_`\"')\].]*$|[.:)\]])", head):
                return label
        elif re.match(re.escape(label) + r"(?![A-Za-z0-9])", head, re.IGNORECASE):
            return label
    return None


def zero_shot_prompt(task: str, template: str, row: dict) -> str:
    paragraphs = [part for part in re.split(r"\n\s*\n", template.strip()) if part.strip()]
    instruction, item = paragraphs[0].strip(), paragraphs[-1]
    if not _PLACEHOLDER.search(item):
        raise ValueError(f"LegalBench template for {task} has no item block")
    filled = _PLACEHOLDER.sub(lambda match: row[match.group(1)], item)
    choice = " Answer with exactly one of: " + ", ".join(labels_of(task)) + "."
    return f"{instruction}{choice}\n\n{filled}"


def _sample(rows: list[dict], task: str, limit: int | None) -> list[dict]:
    if limit is None or limit >= len(rows):
        return rows
    rank = lambda row: hashlib.sha256(f"legalbench-slice-{SAMPLE_VERSION}:{task}:{row['index']}".encode()).hexdigest()
    return sorted(sorted(rows, key=rank)[:limit], key=lambda row: int(row["index"]))


def load_slice(root: Path, limit: int | None = None) -> tuple[list[Task], dict]:
    """Tasks for the pinned test splits. Missing or altered assets raise."""
    files, pin = load_assets(root, "legalbench/")
    tasks = []
    for task, (_, _, _, count, _) in LEGAL_TASKS.items():
        template = files[f"legalbench/tasks/{task}/base_prompt.txt"].decode()
        rows = legal_rows(task, files[f"legalbench/data/{task}/test.tsv"], count)
        tasks.extend(Task(f"{task}/test/{row['index']}", task, zero_shot_prompt(task, template, row), row["answer"])
                     for row in _sample(rows, task, limit))
    identity = {"split": "test", "source": "nguha/legalbench", "limit_per_task": limit,
                "sample_version": SAMPLE_VERSION, **pin}
    return tasks, identity


def load_fixture(path: Path = FIXTURE_PATH) -> tuple[list[Task], dict]:
    raw = path.read_bytes()
    if sha256(raw) != FIXTURE_SHA256:
        raise ValueError(f"LegalBench fixture SHA-256 mismatch: {path}")
    body = strict_json(raw)
    tasks = []
    for task in LEGAL_TASKS:
        template = body[task]["template"]
        for row in legal_rows_unchecked(task, body[task]["rows"]):
            tasks.append(Task(f"{task}/synthetic/{row['index']}", task, zero_shot_prompt(task, template, row),
                              row["answer"]))
    return tasks, {"split": "synthetic", "fixture_sha256": FIXTURE_SHA256}


def legal_rows_unchecked(task: str, rows: list[dict]) -> list[dict]:
    names, labels = LEGAL_TASKS[task][:2]
    if not rows or any(set(row) != set(names) or row["answer"] not in labels for row in rows):
        raise ValueError(f"invalid LegalBench fixture rows for {task}")
    return rows


def gold_replies(tasks: list[Task]) -> dict[str, list[str]]:
    return {task.id: [task.expected] for task in tasks}


def score(tasks: list[Task], replies: dict[str, list[str]]) -> tuple[dict, list[dict]]:
    if set(replies) != {task.id for task in tasks} or len(replies) != len(tasks):
        raise ValueError("saved replies must match the exact task population")
    predictions = []
    for task in tasks:
        candidates = replies[task.id]
        if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], str):
            raise ValueError(f"wrong candidate population: {task.id}")
        predicted = parse_label(task.task, candidates[0])
        predictions.append({"task": task.task, "id": task.id, "expected": task.expected, "predicted": predicted})

    def aggregate(group: list[dict]) -> dict:
        correct = sum(row["predicted"] == row["expected"] for row in group)
        labels = labels_of(group[0]["task"])
        recalls = [sum(r["predicted"] == r["expected"] == label for r in group)
                   / sum(r["expected"] == label for r in group)
                   for label in labels if any(r["expected"] == label for r in group)]
        return {"item_count": len(group), "correct": correct, "accuracy": correct / len(group),
                "balanced_accuracy": sum(recalls) / len(recalls),
                "invalid": sum(row["predicted"] is None for row in group)}

    by_task = {task: aggregate(group) for task in LEGAL_TASKS
               if (group := [row for row in predictions if row["task"] == task])}
    overall = {"item_count": len(predictions), "correct": sum(m["correct"] for m in by_task.values()),
               "invalid": sum(m["invalid"] for m in by_task.values())}
    overall["accuracy"] = overall["correct"] / overall["item_count"]
    overall["macro_task_accuracy"] = sum(m["accuracy"] for m in by_task.values()) / len(by_task)
    return {"overall": overall, "by_task": by_task, "task_count": len(tasks)}, predictions
