"""Verify minimal repairs and export Halo preferences and self-distillation rollouts."""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass
from random import Random

from policyforge.eval.b1 import admissible, exact_value
from policyforge.eval.compile import FENCE, compiler_prompt, extract_program
from policyforge.rules import run_rule
from policyforge.world.types import Amendment

from .consensus import Rejected, digest, verified_outputs
from .sources import Firewall, RequestError, check_firewall, json_text


@dataclass
class Rollout:
    text: str
    outputs: list
    errors: list
    failures: tuple[int, ...]
    executable: bool


def _rollout(text: str, cases: list[dict], expected: list, outputs: list) -> Rollout:
    program = extract_program(text)
    try:
        result = run_rule(program, cases) if program else None
    except (ValueError, UnicodeError, RecursionError):
        result = None
    if result is None or not result.ok:
        return Rollout(text, [None] * len(cases), ["invalid Python rule"] * len(cases),
                       tuple(range(len(cases))), False)
    errors = [error or (None if admissible(actual, outputs) else "inadmissible decision")
              for error, actual in zip(result.case_errors, result.outputs, strict=True)]
    failures = tuple(i for i, (got, want, error) in enumerate(zip(result.outputs, expected, errors, strict=True))
                     if error or not exact_value(got, want))
    if not failures:
        try:
            verified_outputs(program, cases, outputs)
        except Rejected:
            return Rollout(text, result.outputs, ["order-dependent execution"] * len(cases),
                           tuple(range(len(cases))), False)
    return Rollout(text, result.outputs, errors, failures, not any(errors))


def _nearby_cases(version, cases: list[dict], failures: tuple[int, ...]) -> list[dict]:
    seen = {json_text(case) for case in cases}
    neighbors = []
    for index in failures:
        case = cases[index]
        for field in version.schema:
            if field.name not in case:
                continue
            value = case[field.name]
            if type(value) is bool:
                alternatives = [not value]
            elif field.type == "enum":
                alternatives = field.values or []
            elif type(value) in (int, float):
                alternatives = [value + offset for offset in (-2, -1, 1, 2)]
            else:
                continue
            for alternative in alternatives:
                candidate = {**case, field.name: alternative}
                key = json_text(candidate)
                if key not in seen:
                    seen.add(key)
                    neighbors.append(candidate)
                    if len(neighbors) == 64:
                        return neighbors
    return neighbors


def _messages(prompt) -> list[dict]:
    if isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    if (not isinstance(prompt, list) or not prompt
            or any(not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant")
                   or not isinstance(msg.get("content"), str) or not msg["content"].strip() for msg in prompt)
            or prompt[-1]["role"] != "user"):
        raise Rejected("invalid rollout prompt")
    return [{"role": msg["role"], "content": msg["content"]} for msg in prompt]


def _completion(value) -> str:
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        value = value[0] if value[0].get("role") == "assistant" else None
    if isinstance(value, dict):
        value = value.get("text", value.get("content"))
    if not isinstance(value, str) or not value.strip():
        raise Rejected("invalid rollout completion")
    return value


def _feedback(indices: list[int], cases: list[dict], expected: list, rollout: Rollout) -> list[dict]:
    return [{"case": cases[i], "expected": expected[i],
             "observed": rollout.outputs[i] if not rollout.errors[i] else None,
             "error": "execution error" if rollout.errors[i] else None} for i in indices]


def _line_distance(before: str, after: str) -> int:
    return sum(max(a_end - a, b_end - b)
               for op, a, a_end, b, b_end in difflib.SequenceMatcher(
                   None, before.splitlines(), after.splitlines(), autojunk=False).get_opcodes()
               if op != "equal")


def _clause_style(text: str) -> list[str]:
    fence = FENCE.search(text)
    prefix = text[:fence.start()] if fence else text
    return [("bullet" if re.match(r"\s*[-*+]\s", line) else
             "numbered" if re.match(r"\s*\d+[.)]\s", line) else "text")
            for line in prefix.splitlines() if line.strip()]


def _locals(program: str | None) -> set[str] | None:
    if not program:
        return None
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return None
    assignments = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
                   and isinstance(node.ctx, ast.Store)}
    return assignments | {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}


def is_minimal_patch(before: str, after: str, max_lines: int = 8) -> bool:
    if not before or not 0.6 <= len(after) / len(before) <= 1.5:
        return False
    old_locals = _locals(extract_program(before))
    new_locals = _locals(extract_program(after))
    return (new_locals is not None and (old_locals is None or len(old_locals ^ new_locals) <= 4)
            and _line_distance(before, after) <= max_lines and _clause_style(before) == _clause_style(after))


def repair_group(sample: dict, amendment: Amendment, teacher, firewall: Firewall, *, seed: int = 0,
                 max_lines: int = 8, max_pairs: int = 3, feedback_count: int = 4,
                 source_provenance: dict | None = None) -> dict:
    if (not 1 <= max_pairs <= 3 or not 3 <= feedback_count <= 5 or max_lines < 1
            or sample.get("version") not in ("old", "new") or sample.get("amendment_id") != amendment.id):
        raise Rejected("invalid repair settings or rollout provenance")
    version_name = sample["version"]
    version = getattr(amendment, version_name)
    raw_prompt = sample.get("prompt")
    if raw_prompt is None:
        raw_prompt = compiler_prompt(version.compiler_view())
    messages = _messages(raw_prompt)
    raw_completions = sample["completions"] if "completions" in sample else sample.get("samples", [])
    completions = [_completion(value) for value in raw_completions]
    if not completions:
        raise Rejected("rollout group contains no completions")
    check_firewall(firewall, *(msg["content"] for msg in messages), *completions, amendment=amendment)
    case_map = {json_text(case): case for pair in amendment.pairs for case in (pair.changed, pair.unchanged)}
    cases = [case_map[key] for key in sorted(case_map)]
    if len(cases) < feedback_count + 3:
        raise Rejected("repair requires distinct feedback and verification witnesses")
    expected = verified_outputs(version.reference, cases, version.outputs)
    rollouts = [_rollout(text, cases, expected, version.outputs) for text in completions]
    passers = [rollout for rollout in rollouts if not rollout.failures]
    failures = sorted((rollout for rollout in rollouts if rollout.failures),
                      key=lambda rollout: (not rollout.executable, len(rollout.failures), len(rollout.text)))

    order = list(range(len(cases)))
    Random(f"{seed}/{amendment.id}/{version_name}").shuffle(order)
    selected = failures[0] if failures else None
    # Divide witnesses once for the prompt. Move at most five selected failures into feedback;
    # every other witness stays private to verification, even for alternate rejected completions.
    feedback = [i for i in order if selected and i in selected.failures][:feedback_count]
    verify = [i for i in order if i not in feedback]
    repaired = None
    teacher_unavailable = False
    examples = _feedback(feedback, cases, expected, selected) if selected else []
    if selected and teacher is not None and 0 < len(examples) < 3:
        neighbors = _nearby_cases(version, cases, selected.failures)
        if neighbors:
            try:
                extra_expected = verified_outputs(version.reference, neighbors, version.outputs)
            except Rejected:
                pass
            else:
                extra = _rollout(selected.text, neighbors, extra_expected, version.outputs)
                examples.extend(_feedback(list(extra.failures[:feedback_count - len(examples)]),
                                          neighbors, extra_expected, extra))
    if selected and len(examples) >= 1 and teacher is not None:
        prompt = (
            "Make the minimal patch (at most 6 lines changed) to fix the failing cases while keeping the "
            "student's exact clause-list format, style, and variable names. Return the complete repaired reply, "
            "with its original clause-list format and one Python block. Diagnose the behavior from the policy.\n"
            + json_text({"policy": version.compiler_view(), "student_response": selected.text,
                         "feedback_cases": examples})
        )
        check_firewall(firewall, *(json_text(example) for example in examples))
        try:
            reply = teacher.chat(prompt, f"repair/{digest([amendment.id, version_name, messages])}", seed)
        except RequestError:
            teacher_unavailable = True
            reply = ""
        if is_minimal_patch(selected.text, reply, max_lines):
            check_firewall(firewall, reply)
            program = extract_program(reply)
            try:
                partitions = [
                    ([item["case"] for item in examples], [item["expected"] for item in examples]),
                    ([cases[i] for i in verify], [expected[i] for i in verify]),
                    (cases, expected),
                ]
                for subset, truth in partitions:
                    changed = verified_outputs(program, subset, version.outputs)
                    if not all(exact_value(value, target) for value, target in zip(changed, truth, strict=True)):
                        raise Rejected("repair failed a witness")
            except Rejected:
                pass
            else:
                repaired = reply

    generators = sample.get("generated_with", sample.get("sampler", []))
    if isinstance(generators, str):
        generators = [generators]
    source_generators = (source_provenance or {}).get("generated_with", [])
    if (not isinstance(generators, list) or not isinstance(source_generators, list)
            or any(not isinstance(item, str) for item in (*source_generators, *generators))):
        raise Rejected("invalid rollout generator provenance")
    meta = {"amendment_id": amendment.id, "version": version_name, "seed": seed,
            "feedback_count": len(examples), "verify_count": len(verify),
            "repair_teacher_unavailable": teacher_unavailable,
            "generated_with": list(dict.fromkeys([*source_generators, *generators,
                                                 *([teacher.spec] if repaired else [])]))}

    def assistant(text):
        return {"role": "assistant", "content": text}

    preferences, distill = [], []
    seen_failures = set()
    for rollout in failures:
        signature = (rollout.executable, rollout.failures)
        chosen = repaired if repaired and is_minimal_patch(rollout.text, repaired, max_lines) else None
        if chosen is None and passers:
            chosen = min(passers, key=lambda passing: abs(len(passing.text) - len(rollout.text))).text
        if chosen and signature not in seen_failures and len(preferences) < max_pairs:
            seen_failures.add(signature)
            preferences.append({"prompt": messages, "chosen": [assistant(chosen)], "rejected": [assistant(rollout.text)],
                                "meta": {**meta, "semantic_failure": rollout.executable,
                                         "failed_witnesses": len(rollout.failures)}})
    fallback_solution = repaired or (passers[0].text if passers else None)
    for rollout in rollouts:
        if not rollout.failures:
            answer, solution = "C1 verified every witness for this response.", rollout.text
        else:
            own_feedback = [i for i in feedback if i in rollout.failures] or list(rollout.failures[:feedback_count])
            solution = repaired if (repaired and is_minimal_patch(rollout.text, repaired, max_lines)) else fallback_solution
            if not own_feedback or not solution:
                continue
            shown = examples if rollout is selected else _feedback(own_feedback, cases, expected, rollout)
            answer = "\n".join(json_text(row) for row in shown)
        check_firewall(firewall, answer, solution)
        distill.append({"messages": [*messages, assistant(rollout.text)], "passed": float(not rollout.failures),
                        "answer": answer, "solution": solution, "meta": meta})
    return {"preferences": preferences, "self_distill": distill}
