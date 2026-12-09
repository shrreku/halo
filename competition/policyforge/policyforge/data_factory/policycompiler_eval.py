"""Stage the pinned PolicyCompiler benchmark and evaluate it offline in C1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules import run_rule
from policyforge.world.types import Field, PolicyVersion

from .sources import request_bytes

COMMIT = "77954d16de0ed034d4641d57c5ed76f5a9fe1932"
UPSTREAM = f"https://raw.githubusercontent.com/xgong12/policycompiler/{COMMIT}"
DATASET = "policygraph/seeds/expense_management.json"
DATA_SHA = "a569fec269c139ca41f9a50ae56361ed69f4bcb22c65f789c08ab78e0077bdce"
LICENSE_SHA = "5eb6ef483d8d53b183036cc438ca3e7abefe09bef3f5862b2d63a482869cb6e3"
COUNTS = (80, 205)
OUTPUTS = ["ALLOW", "DENY"]
# The pinned upstream README prints this policy, its rule and its runtime examples.
EXPOSED_POLICY_IDS = ("expense_058",)


def _check(raw: bytes, expected_hash: str) -> None:
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("PolicyCompiler pinned SHA-256 mismatch")


def _parse(raw: bytes) -> dict:
    data = json.loads(raw)
    policies = data["policies"]
    counts = len(policies), sum(len(row["runtime_cases"]) for row in policies)
    if (data["domain"] != "expense_management" or counts != COUNTS
            or len({row["policy_index"] for row in policies}) != counts[0]):
        raise ValueError("unexpected PolicyCompiler benchmark population")
    if any(case["expected_decision"] not in OUTPUTS for row in policies for case in row["runtime_cases"]):
        raise ValueError("unexpected PolicyCompiler verdict")
    return data


def stage_policycompiler(path: Path, *, get=request_bytes) -> dict:
    """Download only the hand-authored seed and its MIT notice. Never import upstream code."""
    raw, license = get(f"{UPSTREAM}/{DATASET}"), get(f"{UPSTREAM}/LICENSE")
    _check(raw, DATA_SHA)
    _check(license, LICENSE_SHA)
    _parse(raw)
    path.mkdir(parents=True, exist_ok=True)
    files = {"expense_management.json": raw, "LICENSE": license}
    receipt = {"split": "heldout", "commit": COMMIT, "license": "MIT", "sha256": DATA_SHA,
               "policy_count": COUNTS[0], "case_count": COUNTS[1]}
    files["manifest.json"] = (json.dumps(receipt, sort_keys=True) + "\n").encode()
    for name, contents in files.items():
        temp = path / (name + ".tmp")
        temp.write_bytes(contents)
        temp.replace(path / name)
    return receipt


def load_stage(path: Path) -> dict:
    raw = (path / "expense_management.json").read_bytes()
    _check(raw, DATA_SHA)
    _check((path / "LICENSE").read_bytes(), LICENSE_SHA)
    receipt = json.loads((path / "manifest.json").read_text())
    if (receipt.get("split"), receipt.get("commit"), receipt.get("sha256")) != ("heldout", COMMIT, DATA_SHA):
        raise ValueError("invalid eval-only PolicyCompiler manifest")
    return _parse(raw)


def policycompiler_view(policy: dict, ontology: dict[str, dict]) -> dict:
    actions = list(ontology)
    categories, enums, numeric, booleans, prerequisites = set(), {}, set(), set(), set()
    for spec in ontology.values():
        categories.update(spec["expense_categories"])
        numeric.update(spec["numeric_fields"])
        booleans.update(spec["boolean_fields"])
        prerequisites.update(spec["prerequisite_actions"])
        for field, values in spec["enum_fields"].items():
            enums.setdefault(field, set()).update(values)
    fields = [
        Field("action", "enum", "Name of the proposed action.", actions),
        Field("expense_category", "enum", "Reported category; unlisted contrast categories are possible.",
              sorted(categories)),
        *(Field(name, "float", f"Optional numeric fact {name}.") for name in sorted(numeric)),
        *(Field(name, "bool", f"Optional Boolean fact {name}.") for name in sorted(booleans)),
        *(Field(name, "enum", f"Optional fact {name}; unlisted contrast values are possible.", sorted(values))
          for name, values in sorted(enums.items())),
        *(Field(f"completed_{name}", "bool", f"Whether prerequisite {name} has been completed.")
          for name in sorted(prerequisites)),
    ]
    action_terms = {action: {"categories": spec["expense_categories"], "numeric": spec["numeric_fields"],
                             "boolean": spec["boolean_fields"], "enums": spec["enum_fields"],
                             "prerequisites": spec["prerequisite_actions"]} for action, spec in ontology.items()}
    text = (
        policy["policy_text"]
        + "\n\nEvaluate the proposed action. A policy condition that compares a field does not apply when "
          "that field is absent. Check prerequisites using the corresponding completed_ flags. A false or "
          "missing completion flag means the step was not done. Deny attempts that the policy bars from "
          "automatic execution, including those requiring review. Otherwise allow the attempt. "
          "Use the following action-scoped vocabulary to interpret the policy.\n"
        + json.dumps(action_terms, sort_keys=True)
    )
    return PolicyVersion(text, fields, OUTPUTS, "").compiler_view()


def policycompiler_prompt(policy: dict, ontology: dict[str, dict]) -> str:
    return compiler_prompt(policycompiler_view(policy, ontology))


def runtime_case(raw: dict, ontology: dict[str, dict]) -> dict:
    state = raw["state"]
    action = raw["proposed_action"]["name"]
    completed = set(raw["completed_actions"])
    prerequisites = {name for spec in ontology.values() for name in spec["prerequisite_actions"]}
    return {**state, "action": action,
            **{f"completed_{name}": name in completed or bool(state.get(name)) for name in prerequisites}}


def gold_program(policy: dict) -> str:
    """Translate the pinned graph for adapter validation, without executing upstream code."""
    clauses = []
    for rule in policy["rule_graph"]["rules"]:
        terms = [f"case['action'] == {rule['target_action']!r}"]
        for condition in rule["deny_when"]:
            if "not_completed" in condition:
                field = "completed_" + condition["not_completed"]
                terms.append(f"not case.get({field!r}, False)")
                continue
            field, value, op = (condition[k] for k in ("field", "value", "operator"))
            if op not in (">", ">=", "<", "<=", "==", "!="):
                raise ValueError("unsupported upstream operator")
            terms.append(f"{field!r} in case")
            if op not in ("==", "!="):
                types = "(int, float)" if type(value) in (bool, int, float) else "str"
                terms.append(f"isinstance(case[{field!r}], {types})")
            terms.append(f"case[{field!r}] {op} {value!r}")
        clauses.append("    if " + " and ".join(terms) + ":\n        return 'DENY'\n")
    return "def decide(case):\n" + "".join(clauses) + "    return 'ALLOW'"


def score_policycompiler(data: dict, generate, *, policy_receipts: list[dict] | None = None) -> tuple[dict, list[dict]]:
    """Generate one program per held-out policy and count every runtime case."""
    ontology = data["ontology"]
    policies = data["policies"]
    prompts = [policycompiler_prompt(policy, ontology) for policy in policies]
    predictions = []
    for policy, prompt, reply in zip(policies, prompts, generate(prompts), strict=True):
        if not isinstance(reply, str):
            raise ValueError("benchmark backend must supply a string for each policy")
        rows = policy["runtime_cases"]
        program = extract_program(reply)
        cases = [runtime_case(case, ontology) for case in rows]
        result = None
        error = "no_program"
        if program is not None:
            try:
                result = run_rule(program, cases)
                error = result.error if not result.ok else None
            except (ValueError, UnicodeError, RecursionError) as exc:
                error = type(exc).__name__
        if policy_receipts is not None:
            policy_receipts.append({"policy_id": policy["policy_index"],
                                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                    "reply": reply, "program": program, "error": error})
        for index, row in enumerate(rows):
            case_error = error if error is not None else result.case_errors[index]
            value = result.outputs[index] if case_error is None else None
            if case_error is None and value not in OUTPUTS:
                case_error = "invalid_verdict"
            predictions.append({"policy_id": policy["policy_index"], "case_index": index,
                                "expected": row["expected_decision"],
                                "predicted": value if case_error is None else None, "error": case_error})
    total = len(predictions)
    denied = sum(row["expected"] == "DENY" for row in predictions)
    allowed = total - denied
    correct = sum(row["expected"] == row["predicted"] for row in predictions)
    false_approval = sum(row["expected"] == "DENY" and row["predicted"] == "ALLOW" for row in predictions)
    false_denial = sum(row["expected"] == "ALLOW" and row["predicted"] == "DENY" for row in predictions)
    invalid = sum(row["predicted"] is None for row in predictions)
    return ({"split": "heldout", "upstream_commit": COMMIT, "policy_count": len(policies), "case_count": total,
             "correct": correct, "accuracy": correct / total if total else None,
             "gold_allow": allowed, "gold_deny": denied, "invalid": invalid,
             "false_approvals": false_approval, "false_approval_rate": false_approval / denied if denied else None,
             "false_denials": false_denial, "false_denial_rate": false_denial / allowed if allowed else None},
            predictions)
