"""Pinned, report-only RuleArena and LegalBench assets and scoring."""

from __future__ import annotations

import ast
import csv
import urllib.parse
import hashlib
import io
import json
import os
import re
from pathlib import Path

from .deonticbench import strict_json

PIN_MANIFEST = Path(__file__).with_name("assets") / "report-benchmarks.json"
ASSET_SUBDIR = Path("data/heldout/report-benchmarks")
LEGAL_TASKS = {
    "sara_entailment": (("index", "case id", "statute", "description", "question", "text", "answer"),
                        ("Entailment", "Contradiction"), 4, 272, "MIT"),
    "insurance_policy_interpretation": (("index", "policy", "claim", "answer"),
                                        ("A", "B", "C"), 5, 133, "CC BY 4.0"),
    "privacy_policy_entailment": (("index", "text", "description", "answer"),
                                 ("Correct", "Incorrect"), 8, 4335, "CC BY-NC 3.0"),
    "opp115_policy_change": (("index", "answer", "text"),
                            ("Yes", "No"), 8, 362, "CC Attribution-NonCommercial (version unspecified upstream)"),
}
IDENTIFIER_MARKERS = re.compile(
    r"(?<![a-z0-9])(?:rule[-_ ]?arena|legal[-_ ]?bench|"
    + "|".join(task.replace("_", "[_ -]") for task in LEGAL_TASKS)
    + r")(?![a-z0-9])", re.IGNORECASE,
)
RULE_DOMAINS = ("airline", "tax")
STRICT_SUITES = (*(f"rulearena/{domain}" for domain in ("airline", "tax")),
                 *(f"legalbench/{task}" for task in LEGAL_TASKS))
TAX_FORMS = ("basic_forms", "basic_forms_textual", "edu_forms", "f8863_part_iii",
             "itemized_forms", "self_employ_forms", "rr_forms", "schedule_8812")


def asset_root(root: Path) -> Path:
    return Path(os.environ.get("POLICYFORGE_REPORT_BENCHMARKS", root / ASSET_SUBDIR))


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked_bytes(path: Path, expected: dict) -> bytes:
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"missing pinned benchmark asset: {path}") from exc
    if len(data) != expected["bytes"] or digest(data) != expected["sha256"]:
        raise ValueError(f"pinned benchmark asset failed SHA-256 verification: {path}")
    return data


def load_assets(root: Path, prefix: str = "") -> tuple[dict[str, bytes], dict]:
    """Verify and read every pinned file under `prefix` (all of them by default). Missing or altered files raise."""
    raw_manifest = PIN_MANIFEST.read_bytes()
    manifest = strict_json(raw_manifest)
    if manifest["version"] != 1:
        raise ValueError("unsupported report benchmark pin manifest")
    pins = {name: pin for name, pin in manifest["files"].items() if name.startswith(prefix)}
    if not pins:
        raise ValueError(f"no pinned benchmark assets under {prefix!r}")
    files = {name: checked_bytes(root / name, pin) for name, pin in pins.items()}
    return files, {"manifest_sha256": digest(raw_manifest), "revisions": manifest["revisions"],
                   "file_sha256": {name: pin["sha256"] for name, pin in pins.items()}}


def legal_rows(task: str, raw: bytes, count: int) -> list[dict]:
    names, labels, *_ = LEGAL_TASKS[task]
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t",
                        strict=False)  # opp115 test has a stray quote; row count and width are checked below
    if tuple(next(reader, ())) != names:
        raise ValueError(f"unexpected LegalBench columns for {task}")
    rows = []
    for values in reader:
        if len(values) != len(names) or any(not value.strip() for value in values):
            raise ValueError(f"invalid LegalBench row in {task}")
        row = dict(zip(names, values, strict=True))
        if not row["index"].isdecimal() or row["answer"] not in labels:
            raise ValueError(f"invalid LegalBench index or label in {task}")
        rows.append(row)
    if len(rows) != count or len({row["index"] for row in rows}) != count:
        raise ValueError(f"unexpected LegalBench population for {task}")
    return rows


def rule_rows(files: dict[str, bytes], domain: str, complexity: int) -> list[dict]:
    if domain not in RULE_DOMAINS or complexity not in (0, 1, 2):
        raise ValueError("unknown RuleArena domain or complexity")
    prefix = f"rulearena/{domain}/synthesized_problems/comp_{complexity}"
    if domain == "airline":
        rows = [strict_json(line) for line in files[prefix + ".jsonl"].splitlines()]
        valid = lambda row: (set(row) == {"prompt", "info"} and isinstance(row["prompt"], str)
                             and isinstance(row["info"], dict))
    else:
        rows = strict_json(files[prefix + ".json"])
        valid = lambda row: set(row) == {"dict", "pydantic"} and all(isinstance(x, dict) for x in row.values())
    if not isinstance(rows, list) or len(rows) != 100 or not all(isinstance(row, dict) and valid(row) for row in rows):
        raise ValueError(f"unexpected RuleArena population or schema for {domain}/comp_{complexity}")
    return rows


def tax_forms(files: dict[str, bytes]) -> dict[str, str]:
    tree = ast.parse(files["rulearena/tax/prompt.py"])
    forms = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id in TAX_FORMS}
    if forms.keys() != set(TAX_FORMS) or not all(isinstance(value, str) and value.strip() for value in forms.values()):
        raise ValueError("unexpected RuleArena tax form definitions")
    return forms


def training_texts(value):
    """Walk each JSON field, including assistants, source IDs and nested metadata."""
    if isinstance(value, str) and value.strip():
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from training_texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from training_texts(item)


def _unique_texts(texts):
    return list(dict.fromkeys(text for text in texts if re.search(r"\w", text)))


def _rule_id(domain: str, complexity: int, index: int) -> str:
    return f"rulearena/{domain}/comp_{complexity}/{index}"


def _legal_id(task: str, split: str, index: str) -> str:
    return f"legalbench/{task}/{split}/{index}"


def has_benchmark_identifier(text: str) -> bool:
    return bool(IDENTIFIER_MARKERS.search(urllib.parse.unquote(text)))


def collect_anchors(files: dict[str, bytes]) -> dict[str, list[str]]:
    anchors = {}
    forms = tax_forms(files)
    for domain in RULE_DOMAINS:
        texts = ["rulearena", f"rulearena/{domain}"]
        if domain == "airline":
            for name in ("reference_rules.txt", "reference_rules_textual.txt"):
                rules = files[f"rulearena/airline/{name}"].decode()
                texts.extend([rules, *_rule_sections(rules)])
        else:
            texts.extend(text for form in forms.values() for text in (form, *_rule_sections(form)))
        for complexity in range(3):
            for index, row in enumerate(rule_rows(files, domain, complexity)):
                public = row["info"] if domain == "airline" else row["dict"]
                texts.extend((_rule_id(domain, complexity, index), canonical_json(public)))
                if domain == "airline":
                    texts.append(row["prompt"])
                else:
                    texts.extend(training_texts(public["data"]))
                    texts.extend(_rule_sections(render_tax_forms(forms, public)))
        anchors[f"rulearena/{domain}"] = _unique_texts(texts)
    for task, (_, _, train_count, test_count, _) in LEGAL_TASKS.items():
        texts = ["legalbench", task, files[f"legalbench/tasks/{task}/base_prompt.txt"].decode()]
        for split, count in (("train", train_count), ("test", test_count)):
            for row in legal_rows(task, files[f"legalbench/data/{task}/{split}.tsv"], count):
                texts.append(_legal_id(task, split, row["index"]))
                public = [value for key, value in row.items() if key not in {"index", "answer"}]
                texts.extend([*public, "\n".join(public)])
        anchors[f"legalbench/{task}"] = _unique_texts(texts)
    return anchors


def _rule_sections(text: str) -> list[str]:
    return [section for section in re.split(r"\n\s*\n", text) if len(section.split()) >= 5]


def render_tax_forms(forms: dict[str, str], taxpayer: dict) -> str:
    selected = ("basic_forms", *(form for flag, form in (
        ("itemized", "itemized_forms"), ("self_employed", "self_employ_forms"),
        ("has_student_loans_or_education_expenses", "edu_forms"), ("child_and_dependent", "schedule_8812"))
        if taxpayer[flag]))
    text = "".join(forms[name] for name in selected)
    for key, value in taxpayer["data"].items():
        text = text.replace("$" + key, value if isinstance(value, str) else f"${value:,}")
    return text.replace("$TBD", "[__]")


def canonical_json(value) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
