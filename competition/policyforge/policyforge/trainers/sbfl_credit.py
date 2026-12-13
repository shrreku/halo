"""C1 SBFL line-coverage token credit assignment (Method 1) and Joint Pair-B1 scoring (Method 5).

Pure stdlib/PolicyForge implementation (no torch/halo dependency):
- Exact Ochiai spectrum-based fault localization over ``sandbox.run_rule(..., trace_lines=True)``.
- 2D token credit weights localizing RL policy gradients onto suspicious lines, AST error lines,
  multi-fence violations, and sibling-divergent spans, always finite, strictly positive, and
  mean-1.0 normalized over active completion tokens.
- Method 5 joint amendment-pair marginal rewards blending single-version agreement with expected
  cross-version B1 pair pass rate.
"""

from __future__ import annotations

import ast
import difflib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from policyforge.eval.compile import FENCE
from policyforge.rules.sandbox import ALLOWED_NODES, SAFE_BUILTINS, SAFE_METHODS, RuleResult
from policyforge.rules.scoring import same_output

# Raw credit levels before active-token mean-1.0 normalization.
FAIL_EXEC_HIGH_WEIGHT = 1.0
FAIL_EXEC_BASE_WEIGHT = 0.15
FAIL_NONEXEC_HIGH_WEIGHT = 1.0
FAIL_NONEXEC_BASE_WEIGHT = 0.20
PASS_HIGH_WEIGHT = 1.5
PASS_BASE_WEIGHT = 0.50


def compute_ochiai_line_suspiciousness(
    line_traces: Sequence[Sequence[int]],
    passed_mask: Sequence[bool],
) -> dict[int, float]:
    """Compute exact Ochiai suspiciousness per executed source line.

    For each line ``l``:
        ``susp(l) = n_fail(l) / sqrt(N_fail * (n_fail(l) + n_pass(l)))``
    Returns ``0.0`` when ``N_fail == 0`` or the line has no failing executions.
    """
    if len(line_traces) != len(passed_mask):
        raise ValueError(
            f"line_traces ({len(line_traces)}) and passed_mask ({len(passed_mask)}) must have equal length"
        )
    if not line_traces:
        return {}

    n_fail_total = sum(1 for passed in passed_mask if not passed)
    fail_counts: dict[int, int] = {}
    pass_counts: dict[int, int] = {}
    all_lines: set[int] = set()

    for trace, passed in zip(line_traces, passed_mask, strict=True):
        unique_lines = {int(lineno) for lineno in trace}
        all_lines.update(unique_lines)
        target = pass_counts if passed else fail_counts
        for lineno in unique_lines:
            target[lineno] = target.get(lineno, 0) + 1

    scores: dict[int, float] = {}
    for lineno in sorted(all_lines):
        if n_fail_total == 0:
            scores[lineno] = 0.0
            continue
        nf = fail_counts.get(lineno, 0)
        np_ = pass_counts.get(lineno, 0)
        denom = math.sqrt(n_fail_total * (nf + np_))
        scores[lineno] = (nf / denom) if (nf > 0 and denom > 0.0) else 0.0
    return scores


def _python_fence_matches(text: str) -> list[Any]:
    # Template terminators may immediately follow the fence. Keep original offsets.
    import re
    text = re.sub(r"(?m)(?<=```)<[^\n]*$", lambda m: " " * len(m[0]), text)
    return [m for m in FENCE.finditer(text) if m.group(1).lower() in {"python", "py", ""}]


def find_multi_fence_span(completion_text: str) -> tuple[int, int] | None:
    """Return the character span ``(start, end)`` covering the 2nd+ code fence, or ``None``."""
    matches = _python_fence_matches(completion_text)
    if len(matches) < 2:
        return None
    return (matches[1].start(), matches[-1].end())


def find_ast_error_line(source: str) -> int | None:
    """Return the 1-based line number of the first C1 syntax/AST violation, or ``None`` if valid."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return int(error.lineno) if error.lineno is not None else 1

    if not any(isinstance(node, ast.FunctionDef) and node.name == "decide" for node in tree.body):
        return int(getattr(tree.body[0], "lineno", 1)) if tree.body else 1

    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for node in ast.walk(tree):
        lineno = int(getattr(node, "lineno", 1))
        if not isinstance(node, ALLOWED_NODES):
            return lineno
        if (
            (isinstance(node, ast.Name) and node.id.startswith("_"))
            or (isinstance(node, ast.arg) and node.arg.startswith("_"))
            or (isinstance(node, ast.FunctionDef) and node.name.startswith("_"))
        ):
            return lineno
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in SAFE_METHODS:
                return lineno
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            return lineno
        if isinstance(node, ast.arguments) and (node.vararg or node.kwarg):
            return lineno
        if isinstance(node, ast.Call):
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                keyword.arg is None for keyword in node.keywords
            ):
                return lineno
            if isinstance(node.func, ast.Name) and node.func.id not in SAFE_BUILTINS:
                if node.func.id not in defined or node.func.id in {"eval", "exec"}:
                    return lineno
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, complex)):
            return lineno
    return None


def _code_line_spans(completion_text: str) -> dict[int, tuple[int, int]]:
    """Map 1-based extracted Python line numbers to ``(start, end)`` char spans in ``completion_text``."""
    matches = _python_fence_matches(completion_text)
    if matches:
        body = matches[0].group(2)
        base_offset = matches[0].start(2)
    else:
        body = completion_text
        base_offset = 0

    # Match extract_program()'s leading-whitespace strip so line 1 aligns with sandbox line numbers.
    lines_with_end = body.splitlines(keepends=True)
    idx = 0
    while idx < len(lines_with_end) and not lines_with_end[idx].strip():
        base_offset += len(lines_with_end[idx])
        idx += 1
    end_idx = len(lines_with_end)
    while end_idx > idx and not lines_with_end[end_idx - 1].strip():
        end_idx -= 1

    spans: dict[int, tuple[int, int]] = {}
    pos = base_offset
    for lineno, raw_line in enumerate(lines_with_end[idx:end_idx], start=1):
        stripped_nl = raw_line.rstrip("\r\n")
        spans[lineno] = (pos, pos + len(stripped_nl))
        pos += len(raw_line)
    return spans


def _divergent_char_spans(text: str, sibling_text: str) -> list[tuple[int, int]]:
    """Character spans in ``text`` that differ from ``sibling_text`` (inserts highlight boundary chars)."""
    spans: list[tuple[int, int]] = []
    n = len(text)
    if n == 0:
        return spans
    matcher = difflib.SequenceMatcher(None, text, sibling_text, autojunk=False)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if i2 > i1:
            spans.append((i1, i2))
        else:
            lo = max(0, i1 - 1)
            hi = min(n, i1 + 1)
            if hi > lo:
                spans.append((lo, hi))
    return spans


def _decisive_code_spans(completion_text: str) -> list[tuple[int, int]]:
    """Non-boilerplate body lines inside ``decide(case)`` when no failing sibling is available."""
    line_spans = _code_line_spans(completion_text)
    decisive: list[tuple[int, int]] = []
    for _lineno, (start, end) in line_spans.items():
        segment = completion_text[start:end].strip()
        if not segment or segment.startswith("#") or segment.startswith("def decide"):
            continue
        decisive.append((start, end))
    return decisive


def _overlaps_any(token_span: tuple[int, int], spans: Sequence[tuple[int, int]]) -> bool:
    t_start, t_end = token_span
    if t_end <= t_start:
        return False
    return any(t_end > s_start and t_start < s_end for s_start, s_end in spans)


def _first_statement_change(text, sibling):
    """Compare statement headers in source order, ignoring nested bodies and prose."""
    def statements(source):
        fences = _python_fence_matches(source)
        body = fences[0].group(2) if fences else source
        nodes = sorted((n for n in ast.walk(ast.parse(body.strip()))
                        if isinstance(n, ast.stmt) and not isinstance(n, ast.FunctionDef)),
                       key=lambda n: (n.lineno, n.col_offset))
        return [(ast.dump(n.test if isinstance(n, ast.If) else n), n.lineno) for n in nodes]

    try:
        left, right = statements(text), statements(sibling)
    except (SyntaxError, ValueError):
        return []
    lines = _code_line_spans(text)
    matcher = difflib.SequenceMatcher(None, [x for x, _ in left], [x for x, _ in right], autojunk=False)
    for tag, i, _, _, _ in matcher.get_opcodes():
        if tag != "equal" and left:
            # Missing clause has no tokens. Credit the preceding branch header.
            if tag == "insert":
                prior = [n for _, n in left[:i] if text[slice(*lines[n])].lstrip().startswith(("if ", "elif "))]
                return [lines[prior[-1] if prior else 1]]
            return [lines[left[i][1]]]
    return []


def build_egca_v2_weights(completion_text, token_offsets, *, min_weight=0.6, max_weight=1.8, **kwargs):
    """Bound code weights while keeping all non-code tokens at exactly one."""
    return build_token_credit_weights(completion_text, token_offsets, min_weight=min_weight,
                                      max_weight=max_weight, **kwargs)


def build_token_credit_weights(
    completion_text: str,
    token_offsets: Sequence[tuple[int, int]],
    *,
    passed: bool,
    line_suspiciousness: Mapping[int, float] | None = None,
    ast_error_line: int | None = None,
    multi_fence_span: tuple[int, int] | None = None,
    sibling_pass_text: str | None = None,
    sibling_fail_text: str | None = None,
    sibling_fail_texts: Sequence[str] | None = None,
    suspicious_threshold: float = 0.5,
    executable: bool | None = None,
    active_mask: Sequence[bool] | None = None,
    code_only: bool = True,
    min_weight: float | None = None,
    max_weight: float | None = None,
) -> list[float]:
    """Build per-token 2D credit weights normalized to mean ``1.0`` over active completion tokens.

    - Failing executable rollout: suspicious lines (``susp >= suspicious_threshold``) + sibling-
      divergent spans get raw weight ``1.0``, shared valid lines get ``0.15``.
    - Non-executable rollout: AST error line or 2nd+ `````python`` multi-fence span gets ``1.0``,
      remaining tokens get ``0.20``.
    - Passing rollout: tokens diverging from failing sibling(s) (or decisive code tokens when no
      failing sibling is given) get ``1.5``, shared boilerplate gets ``0.5``.
    """
    n_tokens = len(token_offsets)
    if n_tokens == 0:
        return []
    if active_mask is not None and len(active_mask) != n_tokens:
        raise ValueError(
            f"active_mask ({len(active_mask)}) must match token_offsets ({n_tokens})"
        )

    line_spans = _code_line_spans(completion_text)
    highlight_spans: list[tuple[int, int]] = []

    if passed:
        high_w, base_w = PASS_HIGH_WEIGHT, PASS_BASE_WEIGHT
        failing_siblings: list[str] = []
        if sibling_fail_text is not None:
            failing_siblings.append(sibling_fail_text)
        if sibling_fail_texts:
            failing_siblings.extend(sibling_fail_texts)
        if failing_siblings:
            for sib in failing_siblings:
                highlight_spans.extend(_divergent_char_spans(completion_text, sib))
        else:
            highlight_spans.extend(_decisive_code_spans(completion_text))
    else:
        auto_multi = multi_fence_span if multi_fence_span is not None else find_multi_fence_span(completion_text)
        if executable is None:
            is_nonexec = (
                ast_error_line is not None
                or auto_multi is not None
                or (line_suspiciousness is None and sibling_pass_text is None)
            )
        else:
            is_nonexec = not executable

        if is_nonexec:
            high_w, base_w = FAIL_NONEXEC_HIGH_WEIGHT, FAIL_NONEXEC_BASE_WEIGHT
            if auto_multi is not None:
                highlight_spans.append(auto_multi)
            err_line = ast_error_line
            if err_line is None and auto_multi is None:
                matches = _python_fence_matches(completion_text)
                code_str = matches[0].group(2).strip() if matches else completion_text.strip()
                if code_str:
                    err_line = find_ast_error_line(code_str)
            if err_line is not None and err_line in line_spans:
                highlight_spans.append(line_spans[err_line])
        else:
            high_w, base_w = FAIL_EXEC_HIGH_WEIGHT, FAIL_EXEC_BASE_WEIGHT
            if line_suspiciousness:
                for lineno, score in line_suspiciousness.items():
                    if score >= suspicious_threshold and int(lineno) in line_spans:
                        highlight_spans.append(line_spans[int(lineno)])
            if sibling_pass_text is not None:
                changed = _first_statement_change(completion_text, sibling_pass_text)
                if changed:
                    highlight_spans.extend(changed)
                else:
                    highlight_spans.extend(_divergent_char_spans(completion_text, sibling_pass_text))

    legacy = min_weight is None and max_weight is None
    min_weight = 0.6 if min_weight is None else min_weight
    max_weight = 1.8 if max_weight is None else max_weight
    if not (0 < min_weight <= 1 <= max_weight < math.inf):
        raise ValueError("credit bounds must be finite, positive and contain 1")
    fences = _python_fence_matches(completion_text)
    ranges = [m.span(2) for m in fences] if code_only else [(0, len(completion_text))]
    active = [i for i, (start, end) in enumerate(token_offsets)
              if (active_mask is None or active_mask[i])
              and any(lo <= start < end <= hi for lo, hi in ranges)]
    peaks = {i for i in active if _overlaps_any(token_offsets[i], highlight_spans)}
    if legacy:
        # Retain historical raw ratios. Prose receives only baseline credit.
        # Keep trailing template tokens and zero-width special tokens at one.
        stop = fences[-1].end(2) if code_only and fences else len(completion_text)
        active = [i for i, (start, end) in enumerate(token_offsets)
                  if (active_mask is None or active_mask[i]) and 0 <= start < end <= stop
                  and not completion_text[start:end].startswith("<|")]
        peaks.intersection_update(active)
        min_weight, max_weight = 0., math.inf
    weights = [1.0] * n_tokens
    if not peaks or len(peaks) == len(active):
        return weights
    # Preserve mean exactly by balancing the boost against the available baseline mass.
    share = len(peaks) / len(active)
    gap = min((high_w - base_w) / (share * high_w + (1 - share) * base_w),
              (max_weight - 1) / (1 - share), (1 - min_weight) / share)
    for i in active:
        weights[i] = min(max_weight, max(min_weight, 1 + gap * ((i in peaks) - share)))
    return weights


def _extract_case_matches(result: Any, truth: Sequence[Any]) -> list[bool]:
    n_cases = len(truth)
    if result is None:
        return [False] * n_cases
    if isinstance(result, RuleResult):
        if not result.ok or len(result.outputs) != n_cases:
            return [False] * n_cases
        errors = result.case_errors if len(result.case_errors) == n_cases else [None] * n_cases
        return [
            err is None and same_output(pred, gold)
            for pred, err, gold in zip(result.outputs, errors, truth, strict=True)
        ]
    if isinstance(result, Mapping):
        if not result.get("ok", True):
            return [False] * n_cases
        outputs = result.get("outputs")
        if outputs is None or len(outputs) != n_cases:
            return [False] * n_cases
        errors = result.get("case_errors") or [None] * n_cases
        return [
            err is None and same_output(pred, gold)
            for pred, err, gold in zip(outputs, errors, truth, strict=True)
        ]
    if isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        if len(result) != n_cases:
            return [False] * n_cases
        return [same_output(pred, gold) for pred, gold in zip(result, truth, strict=True)]
    return [False] * n_cases


def score_amendment_pair_group(
    old_results: Sequence[Any],
    new_results: Sequence[Any],
    ground_truth_old: Sequence[Any],
    ground_truth_new: Sequence[Any],
    alpha: float = 0.5,
) -> tuple[list[float], list[float]]:
    """Method 5: Joint Pair-B1 marginal rewards for coupled old/new amendment rollout groups.

    Cases must be ordered in ``(changed, unchanged)`` B1 pairs so ``len(ground_truth_old) ==
    len(ground_truth_new) == 2 * P``. Each rollout ``i`` receives:
        ``(1 - alpha) * R_single(i) + alpha * E_j[B1(rollout_i, other_j)]``
    where ``R_single`` is single-version case agreement and ``B1(old_i, new_j)`` is the fraction
    of pairs where both versions decide both cases correctly.
    """
    if not (0.0 <= alpha <= 1.0) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite and in [0, 1], got {alpha}")
    if len(ground_truth_old) != len(ground_truth_new):
        raise ValueError(
            f"ground_truth_old ({len(ground_truth_old)}) and ground_truth_new ({len(ground_truth_new)}) "
            "must have identical length"
        )
    n_cases = len(ground_truth_old)
    if n_cases % 2 != 0:
        raise ValueError(
            f"ground truth sequences must contain (changed, unchanged) pairs (even length), got {n_cases}"
        )
    if n_cases == 0:
        return ([0.0] * len(old_results), [0.0] * len(new_results))

    n_pairs = n_cases // 2
    old_matches = [_extract_case_matches(res, ground_truth_old) for res in old_results]
    new_matches = [_extract_case_matches(res, ground_truth_new) for res in new_results]

    old_pair_pass = [
        [m[2 * p] and m[2 * p + 1] for p in range(n_pairs)] for m in old_matches
    ]
    new_pair_pass = [
        [m[2 * p] and m[2 * p + 1] for p in range(n_pairs)] for m in new_matches
    ]

    old_pair_share = (
        [sum(row[p] for row in old_pair_pass) / len(old_pair_pass) for p in range(n_pairs)]
        if old_pair_pass
        else [0.0] * n_pairs
    )
    new_pair_share = (
        [sum(row[p] for row in new_pair_pass) / len(new_pair_pass) for p in range(n_pairs)]
        if new_pair_pass
        else [0.0] * n_pairs
    )

    old_rewards: list[float] = []
    for matches, pair_flags in zip(old_matches, old_pair_pass, strict=True):
        r_single = sum(matches) / n_cases
        exp_b1 = sum(new_pair_share[p] for p, ok in enumerate(pair_flags) if ok) / n_pairs
        old_rewards.append(float((1.0 - alpha) * r_single + alpha * exp_b1))

    new_rewards: list[float] = []
    for matches, pair_flags in zip(new_matches, new_pair_pass, strict=True):
        r_single = sum(matches) / n_cases
        exp_b1 = sum(old_pair_share[p] for p, ok in enumerate(pair_flags) if ok) / n_pairs
        new_rewards.append(float((1.0 - alpha) * r_single + alpha * exp_b1))

    return old_rewards, new_rewards
