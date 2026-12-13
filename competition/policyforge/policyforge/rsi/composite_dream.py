"""Synthetic train-only policy decompositions and offline Dream arm builders."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from random import Random

from policyforge.data_factory.consensus import verified_outputs
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules import run_rule
from policyforge.world.types import Field, PolicyVersion, check_training_split

GENERATOR = "policyforge-composite-dream-v1"
EDIT_TYPES = ("numeric_unit", "exception_precedence", "periodic_window", "optional_nullable")
CONTROL_FLOW_TEMPLATES = ("conjunction", "override_precedence", "tiered_adjustment")
VERIFY_SALTS = ("train-verify-a", "train-verify-b")
WITNESS_SALTS = (*VERIFY_SALTS, "train-behavior", "train-component-retrieval", "train-combine",
                 "train-teacher", "train-native")
OUTPUTS = ("allow", "deny")
ROLLOUTS = 8


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _decision(passed: bool) -> str:
    return "allow" if passed else "deny"


@dataclass(frozen=True)
class Component:
    id: str
    category: str
    parameter: int
    split: str = "train"

    @property
    def source_id(self) -> str:
        return f"{GENERATOR}:{self.id}"

    @property
    def operator_id(self) -> str:
        return f"{self.category}:{self.parameter}"

    @property
    def fields(self) -> tuple[str, str]:
        prefix = self.id.replace("-", "_")
        return f"{prefix}_value", f"{prefix}_mode"

    def _parts(self, amended: bool) -> tuple[str, list[Field], str]:
        a, b = self.fields
        limit = self.parameter + int(amended)
        if self.category == "numeric_unit":
            kg = f"case[{b!r}] == 'kg'"
            return (
                f"The parcel passes at or below {limit} kg. A gram reading must be at or below {limit * 1000} g.",
                [Field(a, "int", "Reported parcel weight"), Field(b, "enum", "Weight unit", ["g", "kg"])],
                f"(case[{a!r}] <= ({limit} if {kg} else {limit * 1000}))",
            )
        if self.category == "exception_precedence":
            cutoff = f"case[{a!r}] >= {self.parameter}"
            condition = f"case[{b!r}] == 'rescue'"
            expression = f"({condition} or {cutoff})" if amended else f"({condition} and {cutoff})"
            relation = "either a rescue permit or" if amended else "a rescue permit and"
            return (
                f"Dispatch requires {relation} a rating of at least {self.parameter}. "
                + ("A rescue permit overrides a low rating." if amended else "A low rating blocks rescue dispatch too."),
                [Field(a, "int", "Dispatch rating"), Field(b, "enum", "Permit", ["ordinary", "rescue"])],
                expression,
            )
        if self.category == "periodic_window":
            period = self.parameter + 4
            return (
                f"Maintenance is permitted every {period} ticks. Count tick zero as the start of the first cycle. "
                f"Each cycle permits offsets 1 through {limit}, inclusive.",
                [Field(a, "int", "Absolute maintenance tick")],
                f"(1 <= case[{a!r}] % {period} <= {limit})",
            )
        if self.category == "optional_nullable":
            return (
                f"An absent or null sensor reading bypasses this guard. Otherwise the reading must be "
                f"at least {limit}, inclusive. Zero is a real reading.",
                [Field(a, "int", "Optional sensor reading, can be absent or null")],
                f"(case.get({a!r}) is None or case[{a!r}] >= {limit})",
            )
        raise ValueError(f"unknown component edit type {self.category!r}")

    def version(self, amended: bool) -> PolicyVersion:
        text, schema, condition = self._parts(amended)
        return PolicyVersion(text, schema, list(OUTPUTS),
                             f'def decide(case):\n    return "allow" if {condition} else "deny"')

    @property
    def old(self) -> PolicyVersion:
        return self.version(False)

    @property
    def new(self) -> PolicyVersion:
        return self.version(True)

    def allows(self, case: dict, amended: bool) -> bool:
        """World oracle using the case semantics, independently of compiled source."""
        value_key, mode = self.fields
        value = case.get(value_key)
        limit = self.parameter + int(amended)
        if self.category == "numeric_unit":
            grams = value * 1000 if case[mode] == "kg" else value
            return grams <= limit * 1000
        if self.category == "exception_precedence":
            permit_ok, rating_ok = case[mode] == "rescue", value >= self.parameter
            return sum((permit_ok, rating_ok)) >= (1 if amended else 2)
        if self.category == "periodic_window":
            _, offset = divmod(value, self.parameter + 4)
            return offset in range(1, limit + 1)
        if self.category == "optional_nullable":
            return value is None or value >= limit
        raise ValueError(f"unknown component edit type {self.category!r}")

    def cases(self, rng: Random, replica: int) -> list[dict]:
        a, b = self.fields
        limit = self.parameter
        margin = rng.randrange(2, 12) + 12 * replica
        if self.category == "numeric_unit":
            return [
                {a: limit * units + offset, b: unit}
                for unit, units in (("kg", 1), ("g", 1000))
                for offset in (-1, 0, 1, units, units + 1, units + margin)
            ]
        if self.category == "exception_precedence":
            return [{a: score, b: permit} for score in (limit - margin, limit - 1, limit, limit + margin)
                    for permit in ("ordinary", "rescue")]
        if self.category == "periodic_window":
            period = limit + 4
            return [{a: cycle * period + offset}
                    for cycle in sorted(rng.sample(range(1 + 32 * replica, 32 * (replica + 1)), 3))
                    for offset in (0, 1, limit, limit + 1, limit + 2, period - 1)]
        return [{}, {a: None}, *({a: reading} for reading in (0, limit - 1, limit, limit + 1, limit + margin))]


@dataclass(frozen=True)
class CompositePolicy:
    id: str
    components: tuple[Component, ...]
    split: str = "train"
    template: str = "conjunction"

    @property
    def depth(self) -> int:
        return len(self.components)

    @property
    def category(self) -> str:
        return self.components[0].category

    @property
    def _prefix(self) -> str:
        return self.id.replace("-", "_")

    @property
    def _override_field(self) -> str:
        return f"{self._prefix}_override"

    @property
    def _tier_field(self) -> str:
        return f"{self._prefix}_tier_points"

    def version(self, amended: bool) -> PolicyVersion:
        parts = [component._parts(amended) for component in self.components]
        base_fields = [field for _, fields, _ in parts for field in fields]
        if self.template == "conjunction":
            text = "A dispatch advances through these independent gates in order. Allow it only if it passes every gate. "
            text += " ".join(f"Gate {i}. {clause}" for i, (clause, _, _) in enumerate(parts, 1))
            # Early returns encode the dependency of each later gate on all earlier gates.
            body = "".join(f'    if not {condition}:\n        return "deny"\n' for _, _, condition in parts)
            return PolicyVersion(text, base_fields, list(OUTPUTS), f'def decide(case):\n{body}    return "allow"')

        if self.template == "override_precedence":
            ov = self._override_field
            fields = [Field(ov, "bool", "Executive override waiver flag"), *base_fields]
            c0 = parts[0][2]
            if len(parts) == 2:
                c1 = parts[1][2]
                text = (
                    f"Evaluate dispatch precedence using override flag {ov}. "
                    f"If {ov} is true, bypass Gate 1 and allow if and only if Gate 2 passes. "
                    f"If {ov} is false, require Gate 1 first and then Gate 2; deny otherwise. "
                    f"Gate 1. {parts[0][0]} Gate 2. {parts[1][0]}"
                )
                code = (
                    f"def decide(case):\n"
                    f"    if case[{ov!r}]:\n"
                    f"        if {c1}:\n"
                    f'            return "allow"\n'
                    f'        return "deny"\n'
                    f"    if {c0}:\n"
                    f"        if {c1}:\n"
                    f'            return "allow"\n'
                    f'    return "deny"'
                )
            else:
                c1, c2 = parts[1][2], parts[2][2]
                text = (
                    f"Evaluate dispatch precedence using override flag {ov}. "
                    f"If {ov} is true, bypass Gate 1 and Gate 2 and allow if and only if Gate 3 passes. "
                    f"If {ov} is false, require Gate 1 and at least one of Gate 2 or Gate 3; deny otherwise. "
                    f"Gate 1. {parts[0][0]} Gate 2. {parts[1][0]} Gate 3. {parts[2][0]}"
                )
                code = (
                    f"def decide(case):\n"
                    f"    if case[{ov!r}]:\n"
                    f"        if {c2}:\n"
                    f'            return "allow"\n'
                    f'        return "deny"\n'
                    f"    if {c0}:\n"
                    f"        if {c1} or {c2}:\n"
                    f'            return "allow"\n'
                    f'    return "deny"'
                )
            return PolicyVersion(text, fields, list(OUTPUTS), code)

        if self.template == "tiered_adjustment":
            tf = self._tier_field
            fields = [Field(tf, "int", "Baseline priority score in integer points"), *base_fields]
            bonuses = (25, 20, 15)[: len(parts)]
            cutoff = 95 if len(parts) == 2 else 110
            bonus_clauses = " ".join(
                f"Gate {i} adds {pts} points when satisfied: {clause}"
                for i, ((clause, _, _), pts) in enumerate(zip(parts, bonuses, strict=True), 1)
            )
            text = (
                f"Compute an adjusted priority total starting from integer {tf}. "
                f"Apply tiered band adjustments: if {tf} is at least 80, add 20 points; "
                f"otherwise if {tf} is at least 50, add 10 points; otherwise add 0 points. "
                f"Then apply gate bonuses. {bonus_clauses} "
                f"Allow if the final adjusted total is at least {cutoff}; otherwise deny."
            )
            lines = [
                "def decide(case):",
                f"    score = case[{tf!r}]",
                "    if score >= 80:",
                "        total = score + 20",
                "    elif score >= 50:",
                "        total = score + 10",
                "    else:",
                "        total = score",
            ]
            for (_, _, condition), pts in zip(parts, bonuses, strict=True):
                lines.append(f"    if {condition}:")
                lines.append(f"        total += {pts}")
            lines.append(f'    return "allow" if total >= {cutoff} else "deny"')
            return PolicyVersion(text, fields, list(OUTPUTS), "\n".join(lines))

        raise ValueError(f"unknown composite control-flow template {self.template!r}")

    @property
    def old(self) -> PolicyVersion:
        return self.version(False)

    @property
    def new(self) -> PolicyVersion:
        return self.version(True)

    def allows(self, case: dict, amended: bool) -> bool:
        results = [component.allows(case, amended) for component in self.components]
        if self.template == "conjunction":
            return all(results)
        if self.template == "override_precedence":
            if bool(case[self._override_field]):
                return results[-1]
            if len(results) == 2:
                return results[0] and results[1]
            return results[0] and (results[1] or results[2])
        if self.template == "tiered_adjustment":
            score = int(case[self._tier_field])
            if score >= 80:
                total = score + 20
            elif score >= 50:
                total = score + 10
            else:
                total = score
            bonuses = (25, 20, 15)[: len(results)]
            cutoff = 95 if len(results) == 2 else 110
            for ok, pts in zip(results, bonuses, strict=True):
                if ok:
                    total += pts
            return total >= cutoff
        raise ValueError(f"unknown composite control-flow template {self.template!r}")

    def cases(self, rng: Random, replica: int) -> list[dict]:
        # Probe each gate with all other gates open, then exercise cross-gate masking.
        cases_by_component = [component.cases(rng, replica) for component in self.components]
        passes = [rng.choice([case for case in cases if component.allows(case, False)
                             and component.allows(case, True)])
                  for component, cases in zip(self.components, cases_by_component, strict=True)]
        fails = [rng.choice([case for case in cases if not component.allows(case, False)
                            and not component.allows(case, True)])
                 for component, cases in zip(self.components, cases_by_component, strict=True)]

        if self.template == "conjunction":
            cases = [
                _join((*passes[:i], case, *passes[i + 1:]))
                for i, options in enumerate(cases_by_component) for case in options
            ]
            cases.extend(_join([rng.choice(options) for options in cases_by_component]) for _ in range(16))
            return cases

        if self.template == "override_precedence":
            ov = self._override_field
            cases: list[dict] = []
            # Probe each component under non-override (with companions chosen so each component is decisive).
            for i, options in enumerate(cases_by_component):
                for case in options:
                    if len(self.components) == 2:
                        row = _join((*passes[:i], case, *passes[i + 1:]))
                    elif i == 0:
                        row = _join((case, passes[1], fails[2]))
                    elif i == 1:
                        row = _join((passes[0], case, fails[2]))
                    else:
                        row = _join((passes[0], fails[1], case))
                    cases.append({ov: False, **row})
            # Probe override=True (bypasses earlier gates, relies only on final gate).
            for case in cases_by_component[-1]:
                cases.append({ov: True, **_join((*fails[:-1], case))})
            for _ in range(16):
                cases.append({ov: rng.choice((False, True)),
                              **_join([rng.choice(options) for options in cases_by_component])})
            return cases

        if self.template == "tiered_adjustment":
            tf = self._tier_field
            cases = []
            # At tier_points=50 (band +10 -> 60), all gates are needed to cross cutoff (95 for depth 2, 110 for depth 3).
            for i, options in enumerate(cases_by_component):
                for case in options:
                    cases.append({tf: 50, **_join((*passes[:i], case, *passes[i + 1:]))})
            # Probe tiered band boundaries (low <50, mid 50..79, high >=80) with passing & failing gates.
            for score in (20, 49, 50, 70, 79, 80, 95):
                cases.append({tf: score, **_join(passes)})
                cases.append({tf: score, **_join(fails)})
            for _ in range(16):
                cases.append({tf: rng.choice((20, 49, 50, 65, 79, 80, 90)),
                              **_join([rng.choice(options) for options in cases_by_component])})
            return cases

        raise ValueError(f"unknown composite control-flow template {self.template!r}")


def _join(parts: Sequence[dict]) -> dict:
    return {key: value for part in parts for key, value in part.items()}


Policy = CompositePolicy | Component


@dataclass(frozen=True)
class WitnessBank:
    salt: str
    cases: tuple[dict, ...]
    old: tuple[str, ...]
    new: tuple[str, ...]

    def receipt(self) -> dict:
        return {"salt": self.salt, "sha256": _digest(asdict(self)), "cases": len(self.cases),
                "changed": sum(a != b for a, b in zip(self.old, self.new, strict=True)),
                "unchanged": sum(a == b for a, b in zip(self.old, self.new, strict=True))}


def _check_train(policy: Policy) -> None:
    check_training_split(policy.split)
    if isinstance(policy, CompositePolicy):
        if policy.template not in CONTROL_FLOW_TEMPLATES:
            raise ValueError(f"unknown composite control-flow template {policy.template!r}")
        if policy.depth not in (2, 3) or len({item.category for item in policy.components}) != policy.depth:
            raise ValueError("expected two or three distinct component types")
        for component in policy.components:
            check_training_split(component.split)


def _bank(policy: Policy, salt: str) -> WitnessBank:
    _check_train(policy)
    rng = Random(_digest([GENERATOR, asdict(policy), salt]))
    cases_by_hash = {_digest(case): case for case in policy.cases(rng, WITNESS_SALTS.index(salt))}
    cases = list(cases_by_hash.values())
    rng.shuffle(cases)
    return WitnessBank(salt, tuple(cases),
                       tuple(_decision(policy.allows(case, False)) for case in cases),
                       tuple(_decision(policy.allows(case, True)) for case in cases))


def witness_banks(policy: Policy) -> tuple[WitnessBank, WitnessBank]:
    return _bank(policy, VERIFY_SALTS[0]), _bank(policy, VERIFY_SALTS[1])


def verify_policy(policy: Policy) -> tuple[dict, dict]:
    """Compare both C1 references with the oracle on two independently sampled banks."""
    banks = witness_banks(policy)
    receipts = tuple(bank.receipt() for bank in banks)
    for bank, receipt in zip(banks, receipts, strict=True):
        if (not receipt["changed"] or not receipt["unchanged"]
                or set(bank.old) != set(OUTPUTS) or set(bank.new) != set(OUTPUTS)):
            raise ValueError("degenerate composite witness coverage")
    for amended in (False, True):
        reference = policy.version(amended).reference
        for bank in banks:
            outputs = verified_outputs(reference, list(bank.cases), list(OUTPUTS))
            if tuple(outputs) != (bank.new if amended else bank.old):
                raise ValueError("reference failed C1 oracle verification")
    return receipts


def generate_pool(
    count: int = 512,
    *,
    seed: int = 0,
    templates: Sequence[str] = CONTROL_FLOW_TEMPLATES,
) -> list[CompositePolicy]:
    """Cycle across all eight depth and leading-edit strata and control-flow templates in a seeded order."""
    if type(count) is not int or count < 1:
        raise ValueError("pool size must be a positive integer")
    template_tuple = tuple(templates)
    if not template_tuple or any(t not in CONTROL_FLOW_TEMPLATES for t in template_tuple):
        raise ValueError(f"templates must be a nonempty subset of {CONTROL_FLOW_TEMPLATES}")
    rng = Random(seed)
    strata = list(itertools.product((2, 3), EDIT_TYPES))
    rng.shuffle(strata)
    parameters = {category: rng.sample(range(12, 12 + 4 * count), count) for category in EDIT_TYPES}
    policies = []
    for i in range(count):
        depth, lead = strata[i % len(strata)]
        template = template_tuple[i % len(template_tuple)]
        operators = [lead, *rng.sample([category for category in EDIT_TYPES if category != lead], depth - 1)]
        identity = f"cd-{_digest([GENERATOR, seed, count, i])[:12]}"
        components = tuple(Component(f"{identity}-{j}", category, parameters[category][i])
                           for j, category in enumerate(operators))
        policies.append(CompositePolicy(identity, components, template=template))
    return policies


def _policy_payload(policy: Policy) -> dict:
    return {
        "id": policy.id, "split": policy.split,
        "prompt": compiler_prompt(policy.new.compiler_view()), "answer": _fenced(policy.new.reference),
        "old_prompt": compiler_prompt(policy.old.compiler_view()), "old_answer": _fenced(policy.old.reference),
        "policy_text": policy.new.text, "old_policy_text": policy.old.text,
        "verification": verify_policy(policy),
    }


def pool_row(policy: CompositePolicy) -> dict:
    return {
        **_policy_payload(policy),
        "generator": GENERATOR,
        "control_flow_template": policy.template,
        "wake_bucket": policy.category,
        "kind": "numeric" if policy.category == "numeric_unit" else "categorical",
        "difficulty": policy.depth,
        "source_components": [item.source_id for item in policy.components],
        "operator_components": [item.operator_id for item in policy.components],
        "components": [{**asdict(item), **_policy_payload(item)} for item in policy.components],
    }


def policy_from_row(row: dict) -> CompositePolicy:
    if row["generator"] != GENERATOR:
        raise ValueError("unknown composite pool generator")
    policy = CompositePolicy(row["id"], tuple(
        Component(item["id"], item["category"], item["parameter"], item["split"]) for item in row["components"]
    ), row["split"], template=row.get("control_flow_template", "conjunction"))
    _check_train(policy)
    return policy


@dataclass(frozen=True)
class Behavior:
    decisions: tuple[str | None, ...]
    rollout_indices: tuple[int, ...]


def _program(reply: str) -> str | None:
    return extract_program(reply) if "```" in reply else reply.strip() or None


def _fenced(source: str) -> str:
    return f"```python\n{source}\n```"


def cluster_rollouts(policy: CompositePolicy, rollouts: Sequence[str]) -> tuple[Behavior, ...]:
    """Group exactly by decision vector. Invalid executions receive a missing decision."""
    if len(rollouts) != ROLLOUTS:
        raise ValueError(f"expected exactly {ROLLOUTS} rollouts")
    bank = _bank(policy, "train-behavior")
    grouped: dict[tuple, list[int]] = {}
    for i, rollout in enumerate(rollouts):
        program = _program(rollout)
        vector = (None,) * len(bank.cases)
        if program is not None:
            result = run_rule(program, list(bank.cases))
            if result.ok:
                vector = tuple(output if error is None and output in OUTPUTS else None
                               for output, error in zip(result.outputs, result.case_errors, strict=True))
        grouped.setdefault(vector, []).append(i)
    return tuple(Behavior(decisions, tuple(indices)) for decisions, indices in grouped.items())


class DreamArm(StrEnum):
    DIRECT = "direct_more_samples"
    IRRELEVANT = "irrelevant_components"
    STUDENT = "student_components"
    TEACHER = "teacher_answer"


@dataclass(frozen=True)
class ComponentRollout:
    component_id: str
    student_checkpoint: str
    reply: str
    split: str = "train"


@dataclass(frozen=True)
class DreamBudget:
    component_tokens: int
    combine_tokens: int
    native_tokens: int

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in asdict(self).values()):
            raise ValueError("Dream stage token quotas must be positive integers")


@dataclass(frozen=True)
class Stage:
    name: str
    prompt: str
    sampled_tokens: int


@dataclass(frozen=True)
class DreamPlan:
    arm: DreamArm
    policy_id: str
    native_prompt: str
    stages: tuple[Stage, ...]
    teacher_program: str | None = None

    @property
    def sampled_tokens(self) -> int:
        return sum(stage.sampled_tokens for stage in self.stages)


def _verified_program(policy: Policy, reply: str, salt: str) -> str:
    bank = _bank(policy, salt)
    program = _program(reply)
    outputs = verified_outputs(program, list(bank.cases), list(OUTPUTS))
    if tuple(outputs) != bank.new:
        raise ValueError("candidate disagrees with C1 truth on changed or unchanged cases")
    return program


def _component_programs(policy: CompositePolicy, rollouts: Sequence[ComponentRollout],
                        checkpoint: str) -> tuple[str, ...]:
    _check_train(policy)
    if not checkpoint:
        raise ValueError("student checkpoint is required")
    by_id = {item.component_id: item for item in rollouts}
    if len(by_id) != len(rollouts) or set(by_id) != {item.id for item in policy.components}:
        raise ValueError("need one student rollout per component")
    programs = []
    for item in policy.components:
        rollout = by_id[item.id]
        check_training_split(rollout.split)
        if rollout.student_checkpoint != checkpoint:
            raise ValueError("component rollout belongs to a different student checkpoint")
        programs.append(_verified_program(item, rollout.reply, "train-component-retrieval"))
    return tuple(programs)


def _component_context(policy: CompositePolicy, programs: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple((compiler_prompt(component.new.compiler_view()),
                  f"{component.new.text}\n{_fenced(program)}")
                 for component, program in zip(policy.components, programs, strict=True))


def _combine_prompt(native: str, context: Sequence[tuple[str, str]]) -> str:
    examples = "\n\n".join(example for _, example in context)
    return f"{native}\n\nUse the following component work where applicable.\n\n{examples}"


def build_dream_arms(
    policy: CompositePolicy, student_rollouts: Sequence[ComponentRollout],
    irrelevant_candidates: Sequence[tuple[CompositePolicy, Sequence[ComponentRollout]]], *,
    student_checkpoint: str, teacher_program: str, budget: DreamBudget,
    count_prompt_tokens: Callable[[str], int],
) -> dict[DreamArm, DreamPlan]:
    """Match component and combined prompt lengths using the caller's native token counter.

    Component stage quotas include the cost of producing the supplied retrieval
    rollouts. Callers record actual token usage with assert_sampled_parity.
    """
    native = compiler_prompt(policy.new.compiler_view())
    related = _component_context(policy, _component_programs(policy, student_rollouts, student_checkpoint))
    related_combine = _combine_prompt(native, related)
    lengths = tuple(count_prompt_tokens(prompt) for prompt, _ in related)
    target_length = count_prompt_tokens(related_combine)
    if any(type(length) is not int or length < 1 for length in (*lengths, target_length)):
        raise ValueError("prompt token counter must return positive integer lengths")
    source_ids = {part.source_id for part in policy.components}
    operator_ids = {part.operator_id for part in policy.components}
    sorted_lengths = sorted(lengths)
    for other, rollouts in irrelevant_candidates:
        if (other.id == policy.id or other.depth != policy.depth
                or source_ids.intersection(part.source_id for part in other.components)
                or operator_ids.intersection(part.operator_id for part in other.components)):
            continue
        other_lengths = sorted(
            count_prompt_tokens(compiler_prompt(part.new.compiler_view())) for part in other.components
        )
        if other_lengths != sorted_lengths:
            continue
        controls = _component_context(other, _component_programs(other, rollouts, student_checkpoint))
        for ordered in itertools.permutations(controls):
            combined = _combine_prompt(native, ordered)
            if (tuple(count_prompt_tokens(prompt) for prompt, _ in ordered) == lengths
                    and count_prompt_tokens(combined) == target_length):
                break
        else:
            continue
        break
    else:
        raise ValueError("no independently verified, token-length-matched unrelated component bundle")

    def scaffolded(context, combine):
        return (*[Stage("component", prompt, budget.component_tokens) for prompt, _ in context],
                Stage("combine", combine, budget.combine_tokens), Stage("native", native, budget.native_tokens))

    unassisted = (Stage("native", native, budget.component_tokens),) * policy.depth + (
        Stage("native", native, budget.combine_tokens), Stage("native", native, budget.native_tokens))
    teacher = _verified_program(policy, teacher_program, "train-teacher")
    return {
        DreamArm.DIRECT: DreamPlan(DreamArm.DIRECT, policy.id, native, unassisted),
        DreamArm.IRRELEVANT: DreamPlan(DreamArm.IRRELEVANT, policy.id, native, scaffolded(ordered, combined)),
        DreamArm.STUDENT: DreamPlan(DreamArm.STUDENT, policy.id, native, scaffolded(related, related_combine)),
        DreamArm.TEACHER: DreamPlan(DreamArm.TEACHER, policy.id, native, unassisted, teacher),
    }


def assert_sampled_parity(plans: dict[DreamArm, DreamPlan], actual: dict[DreamArm, Sequence[int]]) -> None:
    """Validate realized sampling, including retrieved component generation."""
    if set(plans) != set(actual) or set(plans) != set(DreamArm):
        raise ValueError("sampling receipts must cover all four Dream arms")
    budgets = set()
    policy_ids = set()
    for arm, plan in plans.items():
        if plan.arm != arm:
            raise ValueError(f"{arm}: plan arm mismatch ({plan.arm})")
        policy_ids.add(plan.policy_id)
        if any(type(tokens) is not int for tokens in actual[arm]) or tuple(actual[arm]) != tuple(
            stage.sampled_tokens for stage in plan.stages
        ):
            raise ValueError(f"{arm}: realized stage token usage differs from the plan")
        budgets.add(plan.sampled_tokens)
    if len(policy_ids) != 1:
        raise ValueError("Dream arms must bind to the same policy_id")
    if len(budgets) != 1:
        raise ValueError("Dream arms have different sampling budgets")


def build_training_row(policy: CompositePolicy, plan: DreamPlan, *, native_reply: str | None = None,
                       combined_reply: str | None = None) -> dict:
    """Training sees only the unassisted prompt and verified fenced program."""
    _check_train(policy)
    if (policy.id != plan.policy_id or not plan.stages
            or plan.native_prompt != compiler_prompt(policy.new.compiler_view())
            or plan.stages[-1].prompt != plan.native_prompt):
        raise ValueError("Dream plan is not bound to the native policy prompt")
    if plan.arm in (DreamArm.STUDENT, DreamArm.IRRELEVANT):
        if combined_reply is None:
            raise ValueError("a combined reply is required before the unassisted rewrite")
        _verified_program(policy, combined_reply, "train-combine")
    elif plan.arm == DreamArm.DIRECT and combined_reply is not None:
        raise ValueError("direct arm must not accept a combined reply")
    if plan.arm == DreamArm.TEACHER:
        if plan.teacher_program is None or native_reply is not None or combined_reply is not None:
            raise ValueError("teacher arm requires a separate teacher target")
        native_reply = plan.teacher_program
    elif plan.teacher_program is not None:
        raise ValueError("teacher targets belong only to the teacher arm")
    if native_reply is None:
        raise ValueError("native reply is required")
    answer = _verified_program(policy, native_reply, "train-native")
    for salt in VERIFY_SALTS:
        _verified_program(policy, native_reply, salt)
    return {"id": policy.id, "split": "train", "dream_arm": plan.arm,
            "prompt": plan.native_prompt, "answer": _fenced(answer),
            "verification": {**_bank(policy, "train-native").receipt(), "dual_salt_verified": True, "reversed_order": True}}
