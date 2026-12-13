"""Deterministic serialization, strict reply contracts and paired eval statistics."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

FENCE = re.compile(r"```|~~~")
CODE_BLOCK = re.compile(r"\s*(?:```|~~~)(?:python|py)?[ \t]*\r?\n(.*)\r?\n(?:```|~~~)\s*", re.S | re.I)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def seal(suite: str, manifest: dict, payload, *sources: str) -> dict:
    source_hashes = {Path(name).name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                     for name in (*sources, __file__)}
    body = {"suite": suite, "manifest": manifest, "source_sha256": source_hashes,
            "content_sha256": digest(payload)}
    return {**body, "suite_sha256": digest(body)}


def strict_json(text: str):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def read_predictions(path: Path, expected_seal: str) -> dict[str, str]:
    bundle = strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or set(bundle) != {"suite_sha256", "replies"}:
        raise ValueError("expected a bundle with suite_sha256 and replies")
    if bundle["suite_sha256"] != expected_seal:
        raise ValueError("prediction suite seal does not match the instrument")
    replies = bundle["replies"]
    if not isinstance(replies, dict) or any(not isinstance(reply, str) for reply in replies.values()):
        raise ValueError("replies must map request IDs to strings")
    return replies


def require_coverage(replies: dict, ids) -> None:
    expected = set(ids)
    if not isinstance(replies, dict) or expected != set(replies):
        raise ValueError("reply coverage must match the sealed request IDs")
    if any(not isinstance(reply, str) for reply in replies.values()):
        raise ValueError("every reply must be a string")


def code_source(reply: str) -> str:
    block = CODE_BLOCK.fullmatch(reply)
    return block[1] if block else reply


def one_line(reply: str) -> bool:
    return bool(reply) and len(reply.splitlines()) == 1 and reply == reply.strip()


def binomial_cdf(k: int, n: int, p: float) -> float:
    if k < 0 or p == 1:
        return float(k >= n)
    if k >= n or p == 0:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_factorial = math.lgamma(n + 1)
    return min(1.0, math.fsum(
        math.exp(log_factorial - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                 + i * log_p + (n - i) * log_q)
        for i in range(k + 1)
    ))


def exact_upper(events: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper bound by monotone binomial inversion."""
    if events == n:
        return 1.0
    if not events:
        return -math.expm1(math.log(alpha) / n)
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if binomial_cdf(events, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def paired_bounds(tuned: Sequence[bool], base: Sequence[bool]) -> dict:
    """Conservative one-sided 95% bounds on the difference of paired Bernoulli means.

    Decompose the delta as P(tuned-only) minus P(base-only). Project the two
    relevant 97.5% marginal Clopper-Pearson bounds for each direction.
    Bonferroni gives at least 95% coverage even with dependent discordance counts.
    """
    n = len(tuned)
    if not n or n != len(base):
        raise ValueError("paired scores must be nonempty and cover the same items")
    gains = sum(a and not b for a, b in zip(tuned, base, strict=True))
    losses = sum(b and not a for a, b in zip(tuned, base, strict=True))
    return {
        "n": n, "tuned_only": gains, "base_only": losses, "delta": (gains - losses) / n,
        "lower_95": math.fsum((1, -exact_upper(n - gains, n, 0.025), -exact_upper(losses, n, 0.025))),
        "upper_95": math.fsum((exact_upper(gains, n, 0.025), -1, exact_upper(n - losses, n, 0.025))),
    }


def firewall_fingerprints() -> tuple[dict, dict]:
    """Return both protected suites without loading model or benchmark data."""
    from policyforge.eval import native_retention, transfer_battery

    return transfer_battery.fingerprints(), native_retention.fingerprints()
