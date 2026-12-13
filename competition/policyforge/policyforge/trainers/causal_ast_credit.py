"""Assign Wake token credit using bounded C1 executions of AST transplants."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from textwrap import dedent
from typing import Any

from policyforge.rules.sandbox import MAX_SOURCE_CHARS, run_rule
from policyforge.rules.scoring import same_output

from .sbfl_credit import (
    _code_line_spans,
    _overlaps_any,
    _python_fence_matches,
    build_token_credit_weights,
)

MAX_TRANSPLANTS = 12
LineRange = tuple[int, int]
Edit = tuple[int, int, int, int]
ScoreFn = Callable[[str], float]


@dataclass(frozen=True)
class _Rule:
    source: str
    module: ast.Module
    function: ast.FunctionDef


def _parse(text: str) -> _Rule:
    fences = _python_fence_matches(text)
    if len(fences) > 1:
        raise ValueError("multiple rule fences")
    source = dedent(fences[0].group(2) if fences else text).strip()
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError("rule exceeds the sandbox source limit")
    module = ast.parse(source)
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "decide"]
    if len(functions) != 1:
        raise ValueError("expected one decide function")
    return _Rule(source, module, functions[0])


def _ranges(block: Sequence[ast.stmt], other: Sequence[ast.stmt]) -> list[LineRange]:
    """Localize predicate-only changes to the branch header."""
    nodes: Sequence[ast.stmt | ast.expr] = block
    if len(block) == len(other) == 1 and isinstance(block[0], ast.If) and isinstance(other[0], ast.If):
        a, b = block[0], other[0]
        if (list(map(ast.dump, a.body)) == list(map(ast.dump, b.body))
                and list(map(ast.dump, a.orelse)) == list(map(ast.dump, b.orelse))):
            nodes = [a.test]
    return [(node.lineno, node.end_lineno or node.lineno) for node in nodes]


def _transplant(
    target: _Rule, lo: int, hi: int, replacement: Sequence[ast.stmt]
) -> str:
    module, rule = copy(target.module), copy(target.function)
    rule.body = [*rule.body[:lo], *replacement, *rule.body[hi:]] or [ast.Pass()]
    module.body = [rule if node is target.function else node for node in module.body]
    return ast.unparse(module)


def _structural_key(node: ast.stmt) -> tuple[type, str]:
    if isinstance(node, ast.Assign):
        return type(node), " ".join(map(ast.dump, node.targets))
    return type(node), ""


def _split_edit(fl: int, fh: int, pl: int, ph: int) -> Iterator[Edit]:
    if fh - fl == ph - pl:
        for i, j in zip(range(fl, fh), range(pl, ph), strict=True):
            yield i, i + 1, j, j + 1
    elif fl == fh:
        for j in range(pl, ph):
            yield fl, fh, j, j + 1
    elif pl == ph:
        for i in range(fl, fh):
            yield i, i + 1, pl, ph
    else:
        yield fl, fh, pl, ph


def _edits(fail: Sequence[ast.stmt], passed: Sequence[ast.stmt]) -> Iterator[Edit]:
    matcher = SequenceMatcher(None, list(map(ast.dump, fail)), list(map(ast.dump, passed)), autojunk=False)
    for tag, fl, fh, pl, ph in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and fh - fl != ph - pl:
            # Unchanged ASTs anchor the outer diff. Structural matches inside a
            # replacement keep adjacent insertions separate from an edited branch.
            aligned = SequenceMatcher(None, list(map(_structural_key, fail[fl:fh])),
                                      list(map(_structural_key, passed[pl:ph])), autojunk=False)
            for _, i, j, k, l in aligned.get_opcodes():
                yield from _split_edit(fl + i, fl + j, pl + k, pl + l)
        else:
            yield from _split_edit(fl, fh, pl, ph)


def _weights(
    text: str, offsets: Sequence[tuple[int, int]], lifts: Mapping[LineRange, float],
    min_weight: float, max_weight: float,
) -> list[float]:
    spans = _code_line_spans(text)
    weighted_spans = [(spans[n], lift) for (lo, hi), lift in lifts.items()
                      for n in range(lo, hi + 1) if n in spans]
    values = [max((lift for span, lift in weighted_spans if _overlaps_any(offset, [span])), default=0.0)
              for offset in offsets]
    active = [i for i, (start, end) in enumerate(offsets) if 0 <= start < end <= len(text)]
    weights = [1.0] * len(offsets)
    lift_sum = math.fsum(values[i] for i in active)
    neutral_count = sum(values[i] == 0.0 for i in active)
    if not lift_sum or not neutral_count:
        return weights
    max_lift = max(values[i] for i in active)
    scale = min(3.0, (1 - min_weight) * neutral_count / lift_sum, (max_weight - 1) / max_lift)
    neutral_weight = max(min_weight, 1 - scale * lift_sum / neutral_count)
    for i in active:
        weights[i] = min(max_weight, 1 + scale * values[i]) if values[i] else neutral_weight
    return weights


def _witness_scorer(cases: Sequence[dict], truth: Sequence[Any]) -> ScoreFn:
    if not cases or len(cases) != len(truth):
        raise ValueError("witness_cases and ground_truth must have the same non-zero length")

    def score(source: str) -> float:
        result = run_rule(source, list(cases))
        if not result.ok:
            return 0.0
        return sum(error is None and same_output(output, expected)
                   for output, expected, error in zip(result.outputs, truth, result.case_errors, strict=True)) / len(cases)

    return score


def enrich_wake_group_with_causal_credit(
    group: Mapping[str, Any], eval_fn: ScoreFn | None = None, tokenizer: Any = None, *,
    max_transplants: int = MAX_TRANSPLANTS, min_weight: float = 0.25, max_weight: float = 2.5,
) -> dict[str, Any]:
    """Return a Wake group copy with grouped token weights and causal diagnostics.

    Supply ``completions`` (text), ``rewards``, and either explicit ``token_offsets``
    or a fast tokenizer using the same completion tokenization as the trainer.
    Without either offset source the standalone helper treats each character as a
    token. The default evaluator uses the group's ``witness_cases`` and ``ground_truth``.
    Each failure is paired with the first passing sibling. Counts include forward
    and reverse interventions. Mean causal lift averages the positive forward
    lifts and reverse harms. Original-program evaluations are outside the mutant cap.
    """
    if not 0 <= max_transplants <= MAX_TRANSPLANTS:
        raise ValueError(f"max_transplants must be within [0, {MAX_TRANSPLANTS}]")
    if not 0 < min_weight <= 1 <= max_weight < math.inf:
        raise ValueError("credit bounds must be finite, positive and contain 1")

    texts = group["completions"]
    rewards = group["rewards"]
    offsets = group.get("token_offsets")
    if offsets is None:
        if tokenizer is None:
            offsets = [[(i, i + 1) for i in range(len(text))] for text in texts]
        else:
            offsets = [tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                       for text in texts]
    if not len(texts) == len(rewards) == len(offsets):
        raise ValueError("completions, rewards and token_offsets must align")

    parsed = []
    for text in texts:
        try:
            parsed.append(_parse(text))
        except (SyntaxError, ValueError, RecursionError):
            parsed.append(None)

    @lru_cache(maxsize=None)
    def baseline(source: str) -> float:
        return score(source)

    def score(source: str) -> float:
        value = float(eval_fn(source))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("eval_fn must return a finite pass rate in [0, 1]")
        return value

    credits: list[dict[LineRange, float]] = [{} for _ in texts]
    n_transplants = 0
    flips = []
    comparisons = []
    pass_idx = next((idx for idx, reward in enumerate(rewards) if reward == 1.0 and parsed[idx]), None)
    if pass_idx is not None and max_transplants:
        passed = parsed[pass_idx]
        for fail_idx, (reward, failed) in enumerate(zip(rewards, parsed, strict=True)):
            if not reward < 1.0 or failed is None:
                continue
            edits = list(_edits(failed.function.body, passed.function.body))
            if not edits:
                continue
            if eval_fn is None:
                eval_fn = _witness_scorer(group["witness_cases"], group["ground_truth"])
            fail_score = baseline(failed.source)
            pass_score = baseline(passed.source)
            # Test distinct repairs first, then their reverse probes with any remaining slots.
            probes = [(False, edit) for edit in edits] + [(True, edit) for edit in edits]
            pair_stats = {}
            for reverse, edit in probes[:max_transplants]:
                fl, fh, pl, ph = edit
                fail_block = failed.function.body[fl:fh]
                pass_block = passed.function.body[pl:ph]
                fail_ranges, pass_ranges = _ranges(fail_block, pass_block), _ranges(pass_block, fail_block)
                stats = pair_stats.setdefault(edit, {
                    "fail_index": fail_idx, "pass_index": pass_idx,
                    "fail_lines": fail_ranges, "pass_lines": pass_ranges,
                    "delta": None, "harm": None,
                })
                if reverse:
                    effect = pass_score - score(_transplant(passed, pl, ph, fail_block))
                    stats["harm"] = effect
                else:
                    effect = score(_transplant(failed, fl, fh, pass_block)) - fail_score
                    stats["delta"] = effect
                n_transplants += 1
                if effect > 0:
                    flips.append(effect)
                    for index, ranges in ((fail_idx, fail_ranges), (pass_idx, pass_ranges)):
                        for lines in ranges:
                            credits[index][lines] = max(effect, credits[index].get(lines, 0.0))
            comparisons.extend(pair_stats.values())

    fail_text = next((text for text, reward in zip(texts, rewards, strict=True) if reward < 1.0), None)
    pass_text = next((text for text, reward in zip(texts, rewards, strict=True) if reward == 1.0), None)
    weights = []
    for i, (text, reward, row_offsets) in enumerate(zip(texts, rewards, offsets, strict=True)):
        if credits[i]:
            weights.append(_weights(text, row_offsets, credits[i], min_weight, max_weight))
        else:
            weights.append(build_token_credit_weights(
                text, row_offsets, passed=reward == 1.0, executable=parsed[i] is not None,
                sibling_pass_text=pass_text, sibling_fail_text=fail_text,
                code_only=False, min_weight=min_weight, max_weight=max_weight,
            ))
    return {**group, "token_weights": weights, "causal_credit": {
        "n_transplants": n_transplants, "n_causal_flips": len(flips),
        "mean_causal_lift": math.fsum(flips) / len(flips) if flips else 0.0,
        "comparisons": comparisons,
    }}
