"""CPU Dream-RSI Policy Replay Simulator ($0, pure Python stdlib + policyforge.rl.online_grpo).

Replays saved rollout groups (canonical JSONL or PolicyForge E4 ``samples.jsonl`` + ``rewards.jsonl``)
across candidate reward policies and advantage estimators before spending any GPU Compute Units.
Quantifies active group coverage, 0/8 Dream-queue zero-mean rate, rank flips vs baseline,
length-advantage Pearson correlation (verbosity-drift predictor), truncation hazard rate,
and White-Circle vs C1 pairwise inversion rate.
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from policyforge.eval.compile import extract_program
from policyforge.rl.online_grpo import validate_length_shaping_params

REPLAY_SCHEMA_VERSION = "policyforge-dream-replay-v1"
ADVANTAGE_METHODS: tuple[str, ...] = (
    "grpo_zscore",
    "dr_grpo_centered",
    "maxrl",
    "halo_quantile_norm",
)

_NORMAL = NormalDist()
_WHILE_RE = re.compile(r"\bwhile\b")
_SPREAD_EPS = 1e-9
_PAIR_TOL = 1e-9
_DRIFT_ORDER = {"low": 0, "moderate": 1, "high": 2}


@dataclass(frozen=True)
class RewardPolicy:
    """Declarative reward shaping specification for offline CPU policy replay."""

    name: str
    kind: str  # legacy_c1 | dapo_soft_overlong | c1_plus_wc | c1_plus_wc_calibrated_ties
    max_completion_length: int | None = None
    soft_overlong_ratio: float = 0.25
    soft_overlong_penalty: float = 0.20
    conciseness_bonus: float = 0.03
    wc_weight: float = 0.25
    c1_tie_tol: float = 0.0

    def __post_init__(self) -> None:
        valid_kinds = {"legacy_c1", "dapo_soft_overlong", "c1_plus_wc", "c1_plus_wc_calibrated_ties"}
        if self.kind not in valid_kinds:
            raise ValueError(f"unknown RewardPolicy kind {self.kind!r}; expected one of {sorted(valid_kinds)}")
        if self.kind == "dapo_soft_overlong":
            if self.max_completion_length is None or self.max_completion_length <= 0:
                raise ValueError("dapo_soft_overlong requires positive max_completion_length")
            validate_length_shaping_params(
                soft_overlong_ratio=self.soft_overlong_ratio,
                soft_overlong_penalty=self.soft_overlong_penalty,
                conciseness_bonus=self.conciseness_bonus,
            )
        if not math.isfinite(self.wc_weight) or self.wc_weight < 0.0:
            raise ValueError(f"wc_weight must be finite and >= 0, got {self.wc_weight!r}")
        if not math.isfinite(self.c1_tie_tol) or self.c1_tie_tol < 0.0:
            raise ValueError(f"c1_tie_tol must be finite and >= 0, got {self.c1_tie_tol!r}")

    def score_group(self, samples: Sequence[dict[str, Any]]) -> list[float]:
        """Evaluate every sample in a rollout group under this reward policy."""
        return score_group_with_policy(samples, self)


DEFAULT_REWARD_POLICIES: dict[str, RewardPolicy] = {
    "legacy_c1": RewardPolicy(
        name="legacy_c1",
        kind="legacy_c1",
    ),
    "dapo_soft_overlong_2048": RewardPolicy(
        name="dapo_soft_overlong_2048",
        kind="dapo_soft_overlong",
        max_completion_length=2048,
        soft_overlong_ratio=0.25,
        soft_overlong_penalty=0.20,
        conciseness_bonus=0.03,
    ),
    "dapo_soft_overlong_1024": RewardPolicy(
        name="dapo_soft_overlong_1024",
        kind="dapo_soft_overlong",
        max_completion_length=1024,
        soft_overlong_ratio=0.25,
        soft_overlong_penalty=0.20,
        conciseness_bonus=0.03,
    ),
    "c1_plus_wc": RewardPolicy(
        name="c1_plus_wc",
        kind="c1_plus_wc",
        wc_weight=0.25,
    ),
    "c1_plus_wc_calibrated_ties": RewardPolicy(
        name="c1_plus_wc_calibrated_ties",
        kind="c1_plus_wc_calibrated_ties",
        wc_weight=0.25,
        c1_tie_tol=0.0,
    ),
}


def _has_unclosed_code_fence(text: str) -> bool:
    return text.count("```") % 2 == 1


def _has_while_or_insert(text: str) -> bool:
    """Detect forbidden `while` loops or `.insert` calls via AST when parseable, else text scan."""
    source = extract_program(text) or text
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return bool(_WHILE_RE.search(text)) or ".insert" in text
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "insert":
            return True
    return False


def _normalize_sample(raw: dict[str, Any]) -> dict[str, Any]:
    text = str(raw.get("text") or "")
    if raw.get("tokens") is not None:
        tokens = int(raw["tokens"])
    elif raw.get("token_count") is not None:
        tokens = int(raw["token_count"])
    else:
        tokens = max(1, len(text) // 4)
    if tokens < 0:
        raise ValueError(f"sample tokens must be >= 0, got {tokens!r}")
    c1_rate = float(raw.get("c1_rate", raw.get("reward", 0.0)))
    if not math.isfinite(c1_rate):
        raise ValueError(f"sample c1_rate must be finite, got {c1_rate!r}")
    executable = bool(raw["executable"]) if "executable" in raw else (c1_rate > 0.0)
    truncated = bool(raw.get("truncated", False))
    wc_raw = raw.get("wc_score")
    wc_score: float | None = None
    if wc_raw is not None:
        if isinstance(wc_raw, bool):
            # Preserve boolean WC grades as invalid/uncalibrated (None -> abstain) rather than coercing to 0.0/1.0.
            wc_score = None
        else:
            wc_score = float(wc_raw)
            if not math.isfinite(wc_score):
                raise ValueError(f"sample wc_score must be finite, got {wc_score!r}")
    return {
        "text": text,
        "c1_rate": c1_rate,
        "executable": executable,
        "truncated": truncated,
        "tokens": tokens,
        "wc_score": wc_score,
    }


def _normalize_group(raw_group: dict[str, Any], index: int) -> dict[str, Any]:
    group_id = str(raw_group.get("group_id") or f"group-{index}")
    raw_samples = raw_group.get("samples") or []
    samples = [_normalize_sample(s) for s in raw_samples]
    out: dict[str, Any] = {"group_id": group_id, "samples": samples}
    if raw_group.get("max_completion_length") is not None:
        out["max_completion_length"] = int(raw_group["max_completion_length"])
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_canonical_replay_groups(groups_path: str | Path) -> list[dict[str, Any]]:
    """Load canonical replay groups from a JSONL file."""
    rows = _read_jsonl(Path(groups_path))
    return [_normalize_group(row, idx) for idx, row in enumerate(rows)]


def load_e4_replay_groups(
    samples_path: str | Path,
    rewards_path: str | Path,
    *,
    arm: str = "edit_targeted",
    max_tokens_cap: int = 1024,
) -> list[dict[str, Any]]:
    """Join PolicyForge E4 `samples.jsonl` and `rewards.jsonl` into canonical replay groups."""
    if max_tokens_cap <= 0:
        raise ValueError(f"max_tokens_cap must be positive, got {max_tokens_cap!r}")

    sample_rows = _read_jsonl(Path(samples_path))
    reward_rows = _read_jsonl(Path(rewards_path))
    by_gid = {str(row["group_id"]): row for row in sample_rows}

    groups: list[dict[str, Any]] = []
    for rrow in reward_rows:
        gid = str(rrow["group_id"])
        srow = by_gid.get(gid)
        if srow is None:
            continue
        arm_payload = (rrow.get("arms") or {}).get(arm)
        if not arm_payload:
            continue
        own_pass_rates = arm_payload.get("own_pass_rate")
        if own_pass_rates is None:
            raise ValueError(
                f"E4 arm {arm!r} on group {gid!r} is missing 'own_pass_rate'; "
                "refusing to substitute pair-discounted 'rewards' as C1 accuracy"
            )
        pair_rewards = arm_payload.get("rewards") or []
        raw_samples = srow.get("samples") or []
        if len(own_pass_rates) != len(raw_samples):
            continue
        exec_flags = arm_payload.get("executable")
        if exec_flags is None or len(exec_flags) != len(own_pass_rates):
            exec_flags = [float(r) > 0.0 for r in own_pass_rates]
        if len(pair_rewards) != len(own_pass_rates):
            pair_rewards = [None] * len(own_pass_rates)

        canonical_samples: list[dict[str, Any]] = []
        for s, rate, is_exec, pair_r in zip(raw_samples, own_pass_rates, exec_flags, pair_rewards, strict=True):
            text = str(s.get("text") or "")
            if s.get("tokens") is not None:
                tokens = int(s["tokens"])
            elif s.get("token_count") is not None:
                tokens = int(s["token_count"])
            else:
                tokens = max(1, len(text) // 4)
            truncated = (
                bool(s.get("truncated", False))
                or s.get("finish_reason") == "length"
                or tokens >= max_tokens_cap
                or _has_unclosed_code_fence(text)
            )
            wc_val = s.get("wc_score")
            sample_dict: dict[str, Any] = {
                "text": text,
                "c1_rate": float(rate),
                "executable": bool(is_exec),
                "truncated": truncated,
                "tokens": tokens,
                "wc_score": None if (wc_val is None or isinstance(wc_val, bool)) else float(wc_val),
            }
            if pair_r is not None:
                sample_dict["e4_pair_reward"] = float(pair_r)
            canonical_samples.append(sample_dict)
        groups.append({"group_id": gid, "max_completion_length": max_tokens_cap, "samples": canonical_samples})
    return groups


def _observed_wc_score(sample: dict[str, Any]) -> float | None:
    """Return observed calibrated WC score in [0.0, 1.0], or None to abstain when missing/uncalibrated."""
    wc = sample.get("wc_score")
    if wc is None or isinstance(wc, bool):
        return None
    val = float(wc)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return val


def _effective_cap(policy: RewardPolicy | None, group_cap: int | None) -> int | None:
    p_cap = int(policy.max_completion_length) if (policy is not None and policy.max_completion_length is not None and policy.max_completion_length > 0) else None
    g_cap = int(group_cap) if (group_cap is not None and group_cap > 0) else None
    if p_cap is not None and g_cap is not None:
        return min(p_cap, g_cap)
    return p_cap if p_cap is not None else g_cap


def _is_truncated_under_policy(
    sample: dict[str, Any],
    policy: RewardPolicy | None = None,
    *,
    group_max_completion_length: int | None = None,
) -> bool:
    if sample["truncated"]:
        return True
    eff_cap = _effective_cap(policy, group_max_completion_length)
    if eff_cap is not None and sample["tokens"] > eff_cap:
        return True
    return False


def _score_legacy_c1(
    sample: dict[str, Any],
    policy: RewardPolicy | None = None,
    *,
    group_max_completion_length: int | None = None,
) -> float:
    if _is_truncated_under_policy(sample, policy, group_max_completion_length=group_max_completion_length) or not sample["executable"]:
        return 0.0
    return 0.15 + 0.85 * sample["c1_rate"]


def _score_dapo_soft_overlong(
    sample: dict[str, Any],
    policy: RewardPolicy,
    *,
    group_max_completion_length: int | None = None,
) -> float:
    """Exact replica of policyforge.rl.online_grpo.score_completion length-shaping math."""
    if _is_truncated_under_policy(sample, policy, group_max_completion_length=group_max_completion_length) or not sample["executable"]:
        return 0.0
    max_len = int(policy.max_completion_length or 0)
    rate = sample["c1_rate"]
    tokens = sample["tokens"]
    base_reward = 0.15 + (0.85 - policy.conciseness_bonus) * rate
    soft_start = max(1.0, max_len * (1.0 - policy.soft_overlong_ratio))
    if tokens > soft_start:
        frac = min(1.0, (tokens - soft_start) / max(1.0, max_len - soft_start))
        length_penalty = policy.soft_overlong_penalty * frac
    else:
        length_penalty = 0.0
    if rate == 1.0 and tokens < soft_start:
        bonus = policy.conciseness_bonus * max(0.0, 1.0 - tokens / soft_start)
    else:
        bonus = 0.0
    return min(1.0, max(0.0, base_reward - length_penalty + bonus))


def _score_c1_plus_wc_calibrated_ties(
    samples: list[dict[str, Any]],
    policy: RewardPolicy,
    *,
    group_max_completion_length: int | None = None,
) -> list[float]:
    """Astra N2 calibrated tie-breaking: WC breaks C1 ties without EVER reversing strict C1 ordering.

    Mathematical guarantee: for any two executable non-truncated samples with ``c1_rate_i > c1_rate_j``
    (gap >= ``min_gap > 1e-9``), ``eff_weight <= 0.45 * 0.85 * min_gap / (1 + min_gap)`` ensures
    ``base_i - base_j >= (0.85 - eff_weight) * min_gap > eff_weight >= adj_j - adj_i``, so
    ``score_i > score_j`` strictly holds for ALL pairs regardless of WC scores.
    Abstains (adds 0.0 WC adjustment) on samples without observed calibrated ``wc_score`` in [0, 1].
    """
    n = len(samples)
    if n == 0:
        return []
    exec_ok = [
        bool(s["executable"]) and not _is_truncated_under_policy(s, policy, group_max_completion_length=group_max_completion_length)
        for s in samples
    ]
    rates = [float(s["c1_rate"]) for s in samples]
    tol = float(policy.c1_tie_tol)

    distinct_rates: list[float] = []
    for r in sorted(rates[i] for i in range(n) if exec_ok[i]):
        if not distinct_rates or (r - distinct_rates[-1]) > _PAIR_TOL:
            distinct_rates.append(r)

    if len(distinct_rates) >= 2:
        min_gap = min(distinct_rates[k + 1] - distinct_rates[k] for k in range(len(distinct_rates) - 1))
        gap_bound = 0.45 * 0.85 * min_gap / (1.0 + min_gap)
        eff_weight = min(policy.wc_weight, gap_bound)
    else:
        eff_weight = min(policy.wc_weight, 0.03)

    if tol > 0.0:
        tol_bound = 0.45 * 0.85 * tol / (1.0 + tol)
        eff_weight = min(eff_weight, tol_bound)

    scores: list[float] = []
    for i, sample in enumerate(samples):
        if not exec_ok[i]:
            scores.append(0.0)
            continue
        wc_obs = _observed_wc_score(sample)
        has_tie_peer = any(
            j != i and exec_ok[j] and abs(rates[i] - rates[j]) <= max(_PAIR_TOL, tol)
            for j in range(n)
        )
        base = 0.15 + (0.85 - eff_weight) * rates[i]
        if has_tie_peer and wc_obs is not None:
            val = base + eff_weight * wc_obs
        else:
            val = base
        scores.append(min(1.0, max(0.0, val)))
    return scores


def score_group_with_policy(
    samples: Sequence[dict[str, Any]],
    policy: RewardPolicy,
    *,
    group_max_completion_length: int | None = None,
) -> list[float]:
    """Score a rollout group under `policy`, honoring both policy and group completion caps."""
    normalized = [_normalize_sample(s) for s in samples]
    if policy.kind == "legacy_c1":
        return [_score_legacy_c1(s, policy, group_max_completion_length=group_max_completion_length) for s in normalized]
    if policy.kind == "dapo_soft_overlong":
        return [_score_dapo_soft_overlong(s, policy, group_max_completion_length=group_max_completion_length) for s in normalized]
    if policy.kind == "c1_plus_wc":
        out: list[float] = []
        for s in normalized:
            if _is_truncated_under_policy(s, policy, group_max_completion_length=group_max_completion_length) or not s["executable"]:
                out.append(0.0)
                continue
            base = _score_legacy_c1(s, policy, group_max_completion_length=group_max_completion_length)
            wc_obs = _observed_wc_score(s)
            out.append(base + (policy.wc_weight * wc_obs if wc_obs is not None else 0.0))
        return out
    if policy.kind == "c1_plus_wc_calibrated_ties":
        return _score_c1_plus_wc_calibrated_ties(
            normalized, policy, group_max_completion_length=group_max_completion_length
        )
    raise ValueError(f"unsupported RewardPolicy kind: {policy.kind!r}")


def compute_advantages(rewards: Sequence[float], method: str) -> list[float]:
    """Compute group-relative advantages for one rollout group.

    Supported methods:
    - ``grpo_zscore``: ``(r - mean) / (std + 1e-8)`` (``0.0`` when ``std < 1e-8``)
    - ``dr_grpo_centered``: ``r - mean``
    - ``maxrl``: ``(r - mean) / mean`` if ``mean > 0`` else ``0.0`` (Halo 1.3.0 ``use_maxrl: true``;
      raises ``ValueError`` if any ``r < 0``)
    - ``halo_quantile_norm``: rank-based normal quantiles ``Phi^{-1}((rank - 0.5) / n)`` with
      average ranks on ties (all tied -> ``0.0``), matching Halo offline GRPO ``quantile_norm``.
    """
    if method not in ADVANTAGE_METHODS:
        raise ValueError(f"unknown advantage method {method!r}; expected one of {ADVANTAGE_METHODS}")
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        return []
    if any(not math.isfinite(r) for r in vals):
        raise ValueError(f"rewards must all be finite, got {vals!r}")

    mean = sum(vals) / n

    if method == "dr_grpo_centered":
        return [r - mean for r in vals]

    if method == "grpo_zscore":
        var = sum((r - mean) ** 2 for r in vals) / n
        std = math.sqrt(var)
        if std < 1e-8:
            return [0.0] * n
        return [(r - mean) / (std + 1e-8) for r in vals]

    if method == "maxrl":
        if any(r < 0.0 for r in vals):
            raise ValueError(f"maxrl requires non-negative rewards, got {vals!r}")
        if mean <= 0.0:
            return [0.0] * n
        return [(r - mean) / mean for r in vals]

    # halo_quantile_norm
    order = sorted(range(n), key=lambda idx: vals[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-based average rank across tied block [i, j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j

    out: list[float] = []
    for rk in ranks:
        u = (rk - 0.5) / n
        if abs(u - 0.5) < 1e-15:
            out.append(0.0)
        else:
            out.append(_NORMAL.inv_cdf(u))
    return out


def _pair_sign(a: float, b: float, tol: float = _PAIR_TOL) -> int:
    if a > b + tol:
        return 1
    if a < b - tol:
        return -1
    return 0


def _orderings_differ(adv: Sequence[float], base_adv: Sequence[float]) -> bool:
    n = len(adv)
    if n == 0:
        return False
    max_a = max(adv)
    max_b = max(base_adv)
    top_a = {i for i, x in enumerate(adv) if x >= max_a - _PAIR_TOL}
    top_b = {i for i, x in enumerate(base_adv) if x >= max_b - _PAIR_TOL}
    if top_a != top_b:
        return True
    for i in range(n):
        for j in range(i + 1, n):
            if _pair_sign(adv[i], adv[j]) != _pair_sign(base_adv[i], base_adv[j]):
                return True
    return False


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 1e-18 or vy <= 1e-18:
        return 0.0
    corr = sum(a * b for a, b in zip(dx, dy, strict=True)) / math.sqrt(vx * vy)
    return max(-1.0, min(1.0, corr))


def _classify_drift_risk(length_advantage_corr: float, truncation_hazard_rate: float) -> str:
    if length_advantage_corr > 0.25 or truncation_hazard_rate >= 0.20:
        return "high"
    if length_advantage_corr > 0.15 or truncation_hazard_rate >= 0.08:
        return "moderate"
    return "low"


def _resolve_policies(
    policies: Sequence[RewardPolicy | str] | dict[str, RewardPolicy] | None,
) -> list[RewardPolicy]:
    if policies is None:
        return list(DEFAULT_REWARD_POLICIES.values())
    if isinstance(policies, dict):
        return list(policies.values())
    resolved: list[RewardPolicy] = []
    for item in policies:
        if isinstance(item, RewardPolicy):
            resolved.append(item)
        elif isinstance(item, str):
            if item not in DEFAULT_REWARD_POLICIES:
                raise ValueError(f"unknown default reward policy {item!r}")
            resolved.append(DEFAULT_REWARD_POLICIES[item])
        else:
            raise TypeError(f"expected RewardPolicy or str, got {type(item).__name__}")
    return resolved


def replay_policies(
    groups: Iterable[dict[str, Any]],
    policies: Sequence[RewardPolicy | str] | dict[str, RewardPolicy] | None = None,
    *,
    advantage_methods: Sequence[str] = ADVANTAGE_METHODS,
    baseline_name: str = "legacy_c1__grpo_zscore",
    default_max_completion_length: int = 1024,
) -> dict[str, Any]:
    """Replay rollout groups across every (reward_policy, advantage_method) combination."""
    normalized_groups = [_normalize_group(g, idx) for idx, g in enumerate(groups)]
    non_empty_groups = [g for g in normalized_groups if g["samples"]]
    policy_list = _resolve_policies(policies)
    methods = tuple(advantage_methods)
    for m in methods:
        if m not in ADVANTAGE_METHODS:
            raise ValueError(f"unknown advantage method {m!r}; expected one of {ADVANTAGE_METHODS}")

    # Pre-score each policy across all non-empty groups once (respecting group-level max_completion_length).
    policy_rewards: dict[str, list[list[float]]] = {}
    for policy in policy_list:
        policy_rewards[policy.name] = [
            score_group_with_policy(
                g["samples"],
                policy,
                group_max_completion_length=g.get("max_completion_length"),
            )
            for g in non_empty_groups
        ]

    # Compute every requested (policy, method) advantage tensor.
    combo_advantages: dict[str, list[list[float]]] = {}
    for policy in policy_list:
        for method in methods:
            combo = f"{policy.name}__{method}"
            combo_advantages[combo] = [compute_advantages(rews, method) for rews in policy_rewards[policy.name]]

    # Resolve baseline advantages for rank_flip_rate even if baseline is outside a filtered policy list.
    if baseline_name in combo_advantages:
        baseline_advs = combo_advantages[baseline_name]
    else:
        parts = baseline_name.split("__", 1)
        if len(parts) == 2 and parts[0] in DEFAULT_REWARD_POLICIES and parts[1] in ADVANTAGE_METHODS:
            b_pol = DEFAULT_REWARD_POLICIES[parts[0]]
            b_rews = [
                score_group_with_policy(
                    g["samples"],
                    b_pol,
                    group_max_completion_length=g.get("max_completion_length"),
                )
                for g in non_empty_groups
            ]
            baseline_advs = [compute_advantages(rews, parts[1]) for rews in b_rews]
        elif combo_advantages:
            first_key = next(iter(combo_advantages))
            baseline_advs = combo_advantages[first_key]
        else:
            baseline_advs = []

    num_groups = len(non_empty_groups)
    num_samples = sum(len(g["samples"]) for g in non_empty_groups)
    observed_wc_samples = sum(
        1 for g in non_empty_groups for s in g["samples"] if _observed_wc_score(s) is not None
    )
    wc_coverage = observed_wc_samples / num_samples if num_samples else 0.0
    all_pass_count = sum(
        1 for g in non_empty_groups if all(s["c1_rate"] >= 0.999 and s["executable"] for s in g["samples"])
    )
    all_pass_group_frac = all_pass_count / num_groups if num_groups else 0.0

    results: dict[str, dict[str, Any]] = {}
    for policy in policy_list:
        rews_per_group = policy_rewards[policy.name]
        uses_wc = policy.kind in {"c1_plus_wc", "c1_plus_wc_calibrated_ties"}
        abstained = uses_wc and wc_coverage < 1.0
        abstain_reason = (
            f"missing_or_uncalibrated_wc_grades (coverage={wc_coverage:.3f})" if abstained else None
        )

        # Policy-level C1-vs-WC pairwise inversion rate and zero-mean rate (shared across advantage methods).
        zero_mean_groups = 0
        eligible_pairs = 0
        inverted_pairs = 0
        for g, rews in zip(non_empty_groups, rews_per_group, strict=True):
            mean_r = sum(rews) / len(rews)
            if mean_r <= 1e-12:
                zero_mean_groups += 1
            samples = g["samples"]
            g_cap = g.get("max_completion_length")
            m_len = len(samples)
            for i in range(m_len):
                ok_i = bool(samples[i]["executable"]) and not _is_truncated_under_policy(samples[i], policy, group_max_completion_length=g_cap)
                rate_i = samples[i]["c1_rate"] if ok_i else -1.0
                rew_i = rews[i]
                for j in range(m_len):
                    if i == j:
                        continue
                    ok_j = bool(samples[j]["executable"]) and not _is_truncated_under_policy(samples[j], policy, group_max_completion_length=g_cap)
                    rate_j = samples[j]["c1_rate"] if ok_j else -1.0
                    if ok_i and ok_j and rate_i > rate_j + _PAIR_TOL:
                        eligible_pairs += 1
                        if rew_i < rews[j] - 1e-12:
                            inverted_pairs += 1
                    elif ok_i and not ok_j:
                        eligible_pairs += 1
                        if rew_i < rews[j] - 1e-12:
                            inverted_pairs += 1

        zero_mean_group_frac = zero_mean_groups / num_groups if num_groups else 0.0
        wc_c1_inversion_rate = inverted_pairs / eligible_pairs if eligible_pairs else 0.0

        for method in methods:
            combo = f"{policy.name}__{method}"
            advs_per_group = combo_advantages[combo]

            active_groups = 0
            flipped_active_groups = 0
            active_tokens: list[float] = []
            active_advs: list[float] = []
            positive_adv_samples = 0
            truncation_hazard_samples = 0

            for g, advs, base_advs in zip(non_empty_groups, advs_per_group, baseline_advs, strict=True):
                spread = max(advs) - min(advs)
                is_active = spread > _SPREAD_EPS
                eff_cap = policy.max_completion_length or g.get("max_completion_length") or default_max_completion_length
                hazard_threshold = 0.85 * eff_cap

                if is_active:
                    active_groups += 1
                    if combo != baseline_name and _orderings_differ(advs, base_advs):
                        flipped_active_groups += 1
                    for s, a in zip(g["samples"], advs, strict=True):
                        active_tokens.append(float(s["tokens"]))
                        active_advs.append(float(a))

                for s, a in zip(g["samples"], advs, strict=True):
                    if a > _SPREAD_EPS:
                        positive_adv_samples += 1
                        if s["tokens"] >= hazard_threshold:
                            truncation_hazard_samples += 1

            active_group_frac = active_groups / num_groups if num_groups else 0.0
            rank_flip_rate = flipped_active_groups / active_groups if active_groups else 0.0
            length_advantage_corr = _pearson(active_tokens, active_advs)
            truncation_hazard_rate = (
                truncation_hazard_samples / positive_adv_samples if positive_adv_samples else 0.0
            )
            drift_risk = _classify_drift_risk(length_advantage_corr, truncation_hazard_rate)

            results[combo] = {
                "name": combo,
                "reward_policy": policy.name,
                "advantage_method": method,
                "max_completion_length": policy.max_completion_length or default_max_completion_length,
                "active_group_frac": active_group_frac,
                "zero_mean_group_frac": zero_mean_group_frac,
                "all_pass_group_frac": all_pass_group_frac,
                "rank_flip_rate": rank_flip_rate,
                "length_advantage_corr": length_advantage_corr,
                "truncation_hazard_rate": truncation_hazard_rate,
                "wc_c1_inversion_rate": wc_c1_inversion_rate,
                "wc_coverage": wc_coverage if uses_wc else None,
                "abstained": abstained,
                "abstain_reason": abstain_reason,
                "drift_risk": drift_risk,
            }

    ranked = sorted(
        results.values(),
        key=lambda row: (
            1 if row["abstained"] else 0,
            row["wc_c1_inversion_rate"],
            _DRIFT_ORDER[row["drift_risk"]],
            row["truncation_hazard_rate"],
            max(0.0, row["length_advantage_corr"]),
            -row["active_group_frac"],
            row["name"],
        ),
    )

    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "baseline_name": baseline_name,
        "num_groups": num_groups,
        "num_samples": num_samples,
        "wc_coverage": wc_coverage,
        "results": results,
        "ranked": ranked,
    }


def render_replay_markdown(report: dict[str, Any]) -> str:
    """Render a crisp ranked Markdown comparison table from a `replay_policies` report."""
    lines = [
        f"### Dream-RSI Policy Replay ({report.get('schema_version', REPLAY_SCHEMA_VERSION)})",
        "",
        (
            f"- Groups: `{report.get('num_groups', 0)}` | Samples: `{report.get('num_samples', 0)}` "
            f"| Baseline: `{report.get('baseline_name', 'legacy_c1__grpo_zscore')}`"
        ),
        "",
        (
            "| Rank | Policy | Active | 0/8 Dream | All-Pass | Rank Flip | Len-Adv r | "
            "Trunc Haz | WC-C1 Inv | Drift |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows = report.get("ranked") or list((report.get("results") or {}).values())
    for rank, row in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | `{row['name']}` "
            f"| {row['active_group_frac']:.3f} "
            f"| {row['zero_mean_group_frac']:.3f} "
            f"| {row['all_pass_group_frac']:.3f} "
            f"| {row['rank_flip_rate']:.3f} "
            f"| {row['length_advantage_corr']:+.3f} "
            f"| {row['truncation_hazard_rate']:.3f} "
            f"| {row['wc_c1_inversion_rate']:.3f} "
            f"| {row['drift_risk']} |"
        )
    return "\n".join(lines) + "\n"
