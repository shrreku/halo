"""Offline, report-only compile-once evaluation on pinned RuleArena airline and tax problems.

RuleArena: https://github.com/SkyRiver-2000/RuleArena (MIT, arXiv:2412.08972). The model
compiles each domain's rulebook into a restricted program once. The program then runs on
every problem of that domain. Gold labels come from the pinned upstream calculators, which
are executed here without their pandas, numpy or pydantic dependencies. Labels never reach
a prompt. This is a PolicyForge variant of the upstream protocol, not the upstream score.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import typing
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from policyforge.world.types import Field

from .c1_passk import Outcome, assess_candidates, score_reply, smoke_probes, valid_output
from .compile import compiler_prompt
from .deonticbench import json_text, sha256, strict_json
from .report_benchmarks import RULE_DOMAINS, TAX_FORMS, load_assets, rule_rows, tax_forms

FIXTURE_PATH = Path(__file__).resolve().parents[2] / "fixtures/ext-eval/rulearena/synthetic.json"
FIXTURE_SHA256 = "0fad71506f7fe9463038ed78f79973263083d9b02fc79eca6c27cf5ec17247f0"
OUTPUTS = ["number"]
COMPLEXITIES = (0, 1, 2)
FIELDS = [asdict(Field("problem", "str", "The problem instance: facts of one new case in natural language."))]
INSTRUCTION = {
    "airline": "Compute the total cost in US dollars of the ticket plus all baggage fees for the "
               "itinerary described by problem. The first listed item is the carry-on.",
    "tax": "Compute the total amount owed (positive) or overpaid (negative) in US dollars for the "
           "taxpayer whose Form 1040 inputs are listed in problem, one 'field: value' per line. "
           "The forms above name each field as a $field_name placeholder.",
}
TAX_ORACLE_FUNCTIONS = {
    "standard_deduction", "itemized_deduction", "tax_table", "calc_tax",
    "qualified_dividends_and_capital_gain_tax_worksheet", "credit_limit_worksheet",
    "earned_income_worksheet", "compute_child_and_dependent_credits", "compute_education_credits",
    "compute_answer",
}
OVERSIZE_HIGH = {"Panama", "South America", "Peru", "Colombia", "Ecuador", "Europe", "Israel", "Qatar"}
ASIA = {"India", "China", "Japan", "South Korea", "Hong Kong"}


@dataclass(frozen=True)
class Problem:
    id: str
    domain: str
    complexity: int | None
    text: str
    label: int | float


@dataclass(frozen=True)
class Task:
    id: str
    domain: str
    prompt: str
    rows: list[Problem]


# ---- gold oracles (ported or extracted from the pinned upstream sources) ----


def _fee_tables(files: dict[str, bytes]) -> list[dict[int, dict[str, dict[str, int]]]]:
    tables = []
    for bag in range(1, 5):
        entry = {}
        for direction in (0, 1):
            raw = files[f"rulearena/airline/fee_tables/bag_{bag}/{direction}.csv"].decode("utf-8-sig")
            rows = list(csv.reader(io.StringIO(raw)))
            entry[direction] = {row[0]: dict(zip(rows[0][1:], map(int, row[1:]), strict=True)) for row in rows[1:]}
        tables.append(entry)
    return tables


def _oversize(bag: dict, routine: str) -> int:
    total = sum(bag["size"])
    if total <= 62:
        return 0
    if total <= 65:
        return 30
    return 150 if routine in OVERSIZE_HIGH else 200


def _overweight(bag: dict, routine: str, customer_class: str, complementary: bool) -> int:
    weight = bag["weight"]
    if routine in ("Australia", "New Zealand"):
        if complementary:
            return 0 if weight <= 70 else 200
    elif complementary and customer_class in ("Business", "First"):
        if weight <= 70:
            return 0
        return 450 if routine in ASIA else 200
    if weight <= 50:
        return 0
    if weight <= 53:
        return 30
    if weight <= 70:
        return 200 if routine == "Cuba" else 100
    return 450 if routine in ASIA else 200


def airline_answer(info: dict, tables: list) -> int:
    """Pure-Python port of the pinned airline compute_answer. The first bag is the carry-on."""
    bags, routine, cls = info["bag_list"][1:], info["routine"], info["customer_class"]
    oversize = [_oversize(bag, routine) for bag in bags]
    gain = [max(o, _overweight(bag, routine, cls, False)) - max(o, _overweight(bag, routine, cls, True))
            for o, bag in zip(oversize, bags, strict=True)]
    order = sorted(range(len(bags)), key=lambda i: -gain[i])
    total = 0
    for rank, index in enumerate(order):
        base = tables[min(3, rank)][info["direction"]][routine][cls]
        bag = bags[index]
        total += base + max(oversize[index], _overweight(bag, routine, cls, base == 0))
    return info["base_price"] + total


class _NumpyShim:
    floor = staticmethod(lambda value: float(math.floor(value)))
    ceil = staticmethod(lambda value: float(math.ceil(value)))


def _tax_oracle(files: dict[str, bytes]):
    tree = ast.parse(files["rulearena/tax/micro_evaluation.py"])
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in TAX_ORACLE_FUNCTIONS]
    if {node.name for node in body} != TAX_ORACLE_FUNCTIONS:
        raise ValueError("pinned RuleArena tax calculator is missing expected functions")
    namespace = {"np": _NumpyShim, "Union": typing.Union, "TaxPayer": type("TaxPayer", (), {}),
                 "Form1040": type("Form1040", (), {}), "Student": type("Student", (), {})}
    exec(compile(ast.Module(body, []), "rulearena-tax-oracle", "exec"), namespace)  # noqa: S102 pinned, SHA-verified
    return namespace["compute_answer"]


# ---- problems ----


def _tax_text(row: dict) -> str:
    return "\n".join(f"{key}: {json_text(value) if isinstance(value, (list, dict)) else value}"
                     for key, value in row["pydantic"].items())


def policy_text(files: dict[str, bytes], domain: str) -> str:
    if domain == "airline":
        rules = files["rulearena/airline/reference_rules.txt"].decode()
    else:
        forms = tax_forms(files)
        rules = "".join(forms[name] for name in TAX_FORMS)
    return rules.rstrip() + "\n\n" + INSTRUCTION[domain]


def load_problems(root: Path) -> tuple[dict, dict]:
    """Return {domain: (policy, problems)} and the pinned identity. Missing assets raise."""
    files, pin = load_assets(root, "rulearena/")
    tables, oracle = _fee_tables(files), _tax_oracle(files)
    data = {}
    for domain in RULE_DOMAINS:
        problems = []
        for complexity in COMPLEXITIES:
            for index, row in enumerate(rule_rows(files, domain, complexity)):
                if domain == "airline":
                    text, label = row["prompt"], airline_answer(row["info"], tables)
                else:
                    text, label = _tax_text(row), oracle(SimpleNamespace(**row["pydantic"]))[0]
                if not math.isfinite(label):
                    raise ValueError(f"non-finite RuleArena oracle label: {domain}/{complexity}/{index}")
                problems.append(Problem(f"{domain}/comp_{complexity}/{index}", domain, complexity, text, label))
        data[domain] = (policy_text(files, domain), problems)
    return data, {"split": "real", "source": "SkyRiver-2000/RuleArena", **pin}


def load_fixture(path: Path = FIXTURE_PATH) -> tuple[dict, dict]:
    raw = path.read_bytes()
    if sha256(raw) != FIXTURE_SHA256:
        raise ValueError(f"RuleArena fixture SHA-256 mismatch: {path}")
    data = {}
    for domain, body in strict_json(raw).items():
        problems = [Problem(f"{domain}/synthetic/{i}", domain, None, row["text"], row["label"])
                    for i, row in enumerate(body["problems"])]
        data[domain] = (body["rules"] + "\n\n" + INSTRUCTION[domain], problems)
    if set(data) != set(RULE_DOMAINS):
        raise ValueError("RuleArena fixture must cover airline and tax")
    return data, {"split": "synthetic", "fixture_sha256": FIXTURE_SHA256}


def tasks_for(data: dict) -> list[Task]:
    """One compile task per domain. Its program is executed on every problem of that domain."""
    return [Task(f"{domain}:{sha256(policy.encode())}", domain,
                 compiler_prompt({"policy": policy, "fields": FIELDS, "outputs": OUTPUTS}), problems)
            for domain, (policy, problems) in data.items()]


def fixture_replies(task: Task) -> list[str]:
    scale = {"airline": "2 * int(last)", "tax": "-int(last)"}[task.domain]
    program = ("    last = ''.join(case['problem'].split()[-1:])\n"
               f"    return {scale} if last.isdigit() else 0")
    return [f"```python\ndef decide(case):\n{program}\n```", "", "", ""]


# ---- scoring ----


def _correct(domain: str, outcome: dict, expected) -> bool:
    value = outcome["value"]
    if outcome["error"] is not None or value is None:
        return False
    if domain == "airline":
        return value == expected
    return abs(value - expected) <= 1e-8 + 1e-5 * abs(expected)


def _summary(rows: list[dict], key: str) -> dict:
    def aggregate(group):
        correct = sum(_correct(row["domain"], row[key], row["expected"]) for row in group)
        return {"case_count": len(group), "correct": correct, "accuracy": correct / len(group),
                "invalid": sum(row[key]["error"] is not None for row in group)}

    by_domain = {d: aggregate([r for r in rows if r["domain"] == d]) for d in RULE_DOMAINS
                 if any(r["domain"] == d for r in rows)}
    by_complexity = {f"{d}/comp_{c}": aggregate(group) for d in RULE_DOMAINS for c in COMPLEXITIES
                     if (group := [r for r in rows if r["domain"] == d and r["complexity"] == c])}
    return {**aggregate(rows), "by_domain": by_domain, "by_complexity": by_complexity}


def score(tasks: list[Task], replies: dict[str, list[str]], k: int) -> tuple[dict, list[dict], dict]:
    """Recompute Pass@1 and C1-Checked Pass@K from raw replies."""
    if set(replies) != {task.id for task in tasks} or k < 1:
        raise ValueError("saved replies must match the exact task population")
    probes = smoke_probes(FIELDS)
    predictions, checks = [], {}
    for task in tasks:
        candidates = replies[task.id]
        if (not isinstance(candidates, list) or len(candidates) != k
                or any(not isinstance(candidate, str) for candidate in candidates)):
            raise ValueError(f"wrong candidate population: {task.id}")
        cases = [{"problem": row.text} for row in task.rows]
        if k > 1:
            result = assess_candidates(candidates, FIELDS, OUTPUTS, cases, probes=probes)
            primary, checked = result.primary, result.checked
            checks[task.id] = {"selected_index": result.selection.selected_index, "checks": result.selection.checks}
        else:
            primary, checked = score_reply(candidates[0], OUTPUTS, cases), [None] * len(cases)
        for row, outcome, secondary in zip(task.rows, primary, checked, strict=True):
            predictions.append({"domain": row.domain, "complexity": row.complexity, "case_id": row.id,
                                "task_id": task.id, "expected": row.label, "pass_at_1": asdict(outcome),
                                "c1_checked_pass_at_k": asdict(secondary) if secondary is not None else None})
    scaled = [row for row in predictions if row["c1_checked_pass_at_k"] is not None]
    metrics = {"pass_at_1": _summary(predictions, "pass_at_1"), "task_count": len(tasks),
               "c1_checked_pass_at_k": _summary(scaled, "c1_checked_pass_at_k") if scaled else None}
    if scaled:
        metrics["c1_checked_pass_at_k"]["k"] = k
    return metrics, predictions, checks


def gold_self_test(data: dict) -> dict:
    """Oracle round trip: every label is finite and valid for the output contract. No inference."""
    labels = [{"id": p.id, "label": p.label} for _, problems in data.values() for p in problems]
    if not all(valid_output(row["label"], OUTPUTS) for row in labels):
        raise ValueError("invalid RuleArena oracle label")
    return {"problem_count": len(labels), "labels_sha256": sha256(json_text(labels).encode()),
            "by_domain": {d: len(problems) for d, (_, problems) in data.items()}}
