"""Output comparison and the differential-testing agreement score."""

from __future__ import annotations

from collections.abc import Sequence

DECISIONS = ("allow", "deny", "escalate", "undecided")
NUMERIC_TOLERANCE = 0.01


def same_output(candidate, truth) -> bool:
    if candidate is None or truth is None:
        return False
    if isinstance(truth, bool) or isinstance(candidate, bool):
        return candidate is truth
    if isinstance(truth, (int, float)) and isinstance(candidate, (int, float)):
        # At this magnitude float spacing is larger than the tolerance.
        if any(isinstance(value, int) and abs(value) >= 2 ** 53 for value in (candidate, truth)):
            return candidate == truth
        return abs(float(candidate) - float(truth)) <= NUMERIC_TOLERANCE
    return candidate == truth


def agreement(candidate: Sequence, truth: Sequence, weights: Sequence[float] | None = None) -> float:
    """Weighted share of cases where the candidate rule's output matches ground truth. Errors count as misses."""
    if len(candidate) != len(truth):
        raise ValueError("candidate and truth must cover the same cases")
    if not truth:
        return 0.0
    weights = list(weights) if weights is not None else [1.0] * len(truth)
    total = sum(weights)
    hit = sum(w for c, t, w in zip(candidate, truth, weights) if same_output(c, t))
    return round(hit / total, 6) if total else 0.0
