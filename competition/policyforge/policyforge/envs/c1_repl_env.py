"""C1 repair episodes. Context contains nonempty cases and a trusted training reference,
or aligned expected outputs. Only the failing witness is exposed to the model.
"""
import ast
import json

from policyforge.eval.compile import extract_program, FENCE
from policyforge.rules import RuleError, run_rule, same_output, validate


def _boundaries(reference, seed):
    """Probe direct integer comparisons on the reference, independent of the candidate."""
    for expr in ast.walk(validate(reference)):
        if not isinstance(expr, ast.Compare):
            continue
        operands = [expr.left, *expr.comparators]
        for field in operands:
            if not (isinstance(field, ast.Subscript) and isinstance(field.value, ast.Name)
                    and field.value.id == "case" and isinstance(field.slice, ast.Constant)):
                continue
            key = field.slice.value
            if type(seed.get(key)) is not int:
                continue
            for limit in operands:
                if isinstance(limit, ast.Constant) and type(limit.value) is int:
                    for dx in (-1, 0, 1):
                        yield {**seed, key: limit.value + dx}


def evaluate_action(action, context):
    cases = list(context["cases"])
    if not cases:
        raise ValueError("C1 requires witnesses")
    source = extract_program(action)
    if source is None and "```" in action:
        return 0., "Provide exactly one Python fence."
    source = source or action.strip()
    try:
        tree = validate(source)
    except (RuleError, RecursionError) as error:
        return 0., str(error)[:180]
    if context.get("reference"):
        ref = context["reference"]
        for probe in _boundaries(ref, cases[0]):
            if probe not in cases:
                cases.append(probe)
            if len(cases) >= len(context["cases"]) + 24:
                break
        oracle = run_rule(ref, cases)
        if not oracle.ok or any(oracle.case_errors):
            raise ValueError("invalid C1 reference or boundary")
        expected = oracle.outputs
    else:
        expected = context["expected"]
    if len(expected) != len(cases):
        raise ValueError("misaligned C1 witnesses")
    result = run_rule(source, cases)
    if result.error:
        return 0., result.error[:180]
    failures = []
    for i, (case, got, want) in enumerate(zip(cases, result.outputs, expected, strict=True)):
        error = result.case_errors[i] if result.case_errors else None
        if error or not same_output(got, want):
            # Place expected & got FIRST so 400-char truncation never deletes the verdict delta!
            payload = {"expected": want, "got": error or got, "case": case}
            failures.append(json.dumps(payload, sort_keys=False))
    exact = 1 - len(failures) / len(cases)
    clean = bool(FENCE.fullmatch(action.strip())) and action.count("```") == 2
    is_numeric = any(type(v) in (int, float) and not isinstance(v, bool) for v in expected)
    if is_numeric:
        cents = all(type(v) is int for v in result.outputs) and not any(
            isinstance(n, ast.Div) or (isinstance(n, ast.Constant) and type(n.value) is float)
            for n in ast.walk(tree))
    else:
        cents = True
    score = exact * (80 + 10 * clean + 10 * cents) / 100
    return score, min(failures, key=lambda x: (len(x), x))[:400] if failures else ""


class _C1Hooks:
    DEFAULT_MAX_TURNS = 2

    def _reset_single(self, prompt, context=None):
        return self._init_trajectory(prompt, context, self.system_prompt)

    def _step_single(self, trajectory, action, context=None):
        from halo.environments.episodes.messages import Message, StepOutcome
        score, feedback = evaluate_action(action, trajectory.info["context"])
        done = not feedback or trajectory.num_turns >= self.max_turns
        if not done:
            trajectory.add_message(Message.user(f"{feedback}\nRepair decide(case) in one Python fence."))
        return StepOutcome(trajectory, 0., done, False, {"completed": done, "c1_score": score})

    def _grade_episode(self, trajectory, context=None):
        from halo.environments.episodes.episode_scoring import EpisodeGrade
        return EpisodeGrade(trajectory.info.get("c1_score", 0.))


try:
    from halo.environments.environment_base import EnvironmentBase
except ModuleNotFoundError as exc:
    if exc.name != "halo":
        raise
    EnvironmentBase = object


class C1ReplEnv(_C1Hooks, EnvironmentBase):
    """Native Halo environment with per-trajectory state and no tool calls."""

    def __init__(self, max_turns=2, **kwargs):
        if max_turns not in (2, 3):
            raise ValueError("max_turns must be 2 or 3")
        if EnvironmentBase is object:
            raise ImportError("Halo is required to run episodes")
        super().__init__(max_turns=max_turns, **kwargs)
