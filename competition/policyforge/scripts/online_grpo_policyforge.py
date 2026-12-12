#!/usr/bin/env python
"""Register the C1 reward and track-specific rendering with Halo 1.3.0 Online GRPO."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import ClassVar

HERE = Path(__file__).resolve().parent
_SYNCED_HALO = HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent
_LOCAL_HALO = HERE.parent / "halo-private"
HALO_ROOT = _SYNCED_HALO if (_SYNCED_HALO / "scripts/training/grpo/online.py").is_file() else _LOCAL_HALO
sys.path.insert(0, str(HERE.parent))
if str(HALO_ROOT) not in sys.path:
    sys.path.insert(0, str(HALO_ROOT))

from halo.data.chat_render import tokenize_rendered  # noqa: E402
from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES, completion_text  # noqa: E402
from halo.rewards.terms import RewardTerm  # noqa: E402

from policyforge.rl.online_grpo import (  # noqa: E402
    TRACKS,
    render_for_track,
    score_completion,
    validate_length_shaping_params,
)


@dataclass(frozen=True, kw_only=True)
class PolicyPairTerm(RewardTerm):
    """C1 executability plus the changed/unchanged witness pair rate."""

    source: ClassVar[str] = "policyforge_pairs"
    name: str = "policyforge_pairs"

    @property
    def reads_answer(self) -> bool:
        return True


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _completion_token_count(text: str, ids) -> int:
    """Use Halo's exact sampled token count when provided, else a ceil(chars / 4) fallback."""
    if ids is not None:
        count = len(ids)
        if count > 0:
            return count
    return max(1, (len(text) + 3) // 4) if text else 0


def resolve_length_shaping_config(
    *,
    max_completion_length: int | None = None,
    soft_overlong_ratio: float | None = None,
    soft_overlong_penalty: float | None = None,
    conciseness_bonus: float | None = None,
    default_max_completion_length: int | None = None,
) -> dict[str, int | float | None]:
    """Resolve and validate optional DAPO soft-overlong + conciseness shaping settings.

    Backwards-compatible by default: when `max_completion_length` is not passed explicitly and
    `PF_ENABLE_LENGTH_SHAPING` is not enabled, returns `max_completion_length=None` immediately
    without parsing unused shaping env vars so the disabled path cannot fail on stale env settings.
    """
    if max_completion_length is not None:
        if max_completion_length <= 0:
            return {"max_completion_length": None}
        ratio = soft_overlong_ratio if soft_overlong_ratio is not None else _env_float("PF_SOFT_OVERLONG_RATIO", 0.25)
        penalty = (
            soft_overlong_penalty
            if soft_overlong_penalty is not None
            else _env_float("PF_SOFT_OVERLONG_PENALTY", 0.20)
        )
        bonus = conciseness_bonus if conciseness_bonus is not None else _env_float("PF_CONCISENESS_BONUS", 0.03)
        ratio, penalty, bonus = validate_length_shaping_params(
            soft_overlong_ratio=ratio,
            soft_overlong_penalty=penalty,
            conciseness_bonus=bonus,
        )
        return {
            "max_completion_length": int(max_completion_length),
            "soft_overlong_ratio": ratio,
            "soft_overlong_penalty": penalty,
            "conciseness_bonus": bonus,
        }

    enabled = _env_flag("PF_ENABLE_LENGTH_SHAPING")
    if not enabled:
        return {"max_completion_length": None}

    env_max_len = _env_int("PF_MAX_COMPLETION_LENGTH")
    resolved_max_len = env_max_len if env_max_len is not None else default_max_completion_length
    if resolved_max_len is None or resolved_max_len <= 0:
        raise ValueError(
            "PF_ENABLE_LENGTH_SHAPING=1 requires a positive max_completion_length "
            "(from GRPO config or PF_MAX_COMPLETION_LENGTH)"
        )

    ratio = soft_overlong_ratio if soft_overlong_ratio is not None else _env_float("PF_SOFT_OVERLONG_RATIO", 0.25)
    penalty = (
        soft_overlong_penalty if soft_overlong_penalty is not None else _env_float("PF_SOFT_OVERLONG_PENALTY", 0.20)
    )
    bonus = conciseness_bonus if conciseness_bonus is not None else _env_float("PF_CONCISENESS_BONUS", 0.03)
    ratio, penalty, bonus = validate_length_shaping_params(
        soft_overlong_ratio=ratio,
        soft_overlong_penalty=penalty,
        conciseness_bonus=bonus,
    )
    return {
        "max_completion_length": int(resolved_max_len),
        "soft_overlong_ratio": ratio,
        "soft_overlong_penalty": penalty,
        "conciseness_bonus": bonus,
    }


def policy_pair_reward(
    completions,
    answer,
    completion_ids=None,
    *,
    terminals,
    log_metric=None,
    max_completion_length: int | None = None,
    soft_overlong_ratio: float | None = None,
    soft_overlong_penalty: float | None = None,
    conciseness_bonus: float | None = None,
    runtime_state: dict | None = None,
    **kwargs,
):
    explicit_override = any(
        v is not None for v in (max_completion_length, soft_overlong_ratio, soft_overlong_penalty, conciseness_bonus)
    )
    cached_shaping = (runtime_state or {}).get("shaping")
    if not explicit_override and cached_shaping is not None:
        shaping = cached_shaping
    else:
        shaping = resolve_length_shaping_config(
            max_completion_length=max_completion_length,
            soft_overlong_ratio=soft_overlong_ratio,
            soft_overlong_penalty=soft_overlong_penalty,
            conciseness_bonus=conciseness_bonus,
            default_max_completion_length=(runtime_state or {}).get("max_completion_length"),
        )
    active_max_len = shaping["max_completion_length"]
    ids_seq = [None] * len(completions) if completion_ids is None else completion_ids

    def score(job):
        text, payload, ids = job
        rendered = completion_text(text)
        truncated = False if completion_ids is None else (not ids or ids[-1] not in terminals)
        if active_max_len is None:
            return score_completion(rendered, payload, truncated=truncated)
        return score_completion(
            rendered,
            payload,
            truncated=truncated,
            completion_tokens=_completion_token_count(rendered, ids),
            max_completion_length=int(active_max_len),
            soft_overlong_ratio=float(shaping["soft_overlong_ratio"]),
            soft_overlong_penalty=float(shaping["soft_overlong_penalty"]),
            conciseness_bonus=float(shaping["conciseness_bonus"]),
        )

    workers = int(os.environ.get("PF_REWARD_WORKERS", "8"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(score, zip(completions, answer, ids_seq, strict=True)))
    if callable(log_metric):
        for metric, values in (
            ("executable_rate", [r["executable"] for r in results]),
            ("full_pass_rate", [r["executable"] and r["pairs"] == 1.0 for r in results]),
            ("length_penalty_mean", [r["length_penalty"] for r in results]),
            ("conciseness_bonus_mean", [r["conciseness_bonus"] for r in results]),
        ):
            log_metric(f"policyforge/{metric}", fmean(values) if values else 0.0)
    return [result["reward"] for result in results]


def register(online, track: str, *, wc_guard: bool = False) -> None:
    if track not in TRACKS:
        raise ValueError(f"unknown PolicyForge track {track!r}")
    if wc_guard:
        # White Circle reward ablation only: cache, hard timeout and zero-on-failure around Halo's scorer.
        from policyforge.rl.wc_reward import install_guard  # noqa: PLC0415

        install_guard()
    RLVR_REWARD_SOURCES[PolicyPairTerm.source] = PolicyPairTerm
    terminals = set()
    runtime_state: dict[str, object] = {"max_completion_length": None, "shaping": None}
    RLVR_GRADERS[PolicyPairTerm] = lambda term: partial(
        policy_pair_reward, terminals=terminals, runtime_state=runtime_state
    )
    if hasattr(online, "parse_script_args"):
        parse_args = online.parse_script_args

        def parse_with_budget(*args, **kwargs):
            parsed = parse_args(*args, **kwargs)
            if len(parsed) >= 2 and getattr(parsed[1], "max_completion_length", None):
                runtime_state["max_completion_length"] = int(parsed[1].max_completion_length)
            # Resolve and validate active shaping settings once up front before any rollout starts.
            runtime_state["shaping"] = resolve_length_shaping_config(
                default_max_completion_length=runtime_state["max_completion_length"],
            )
            return parsed

        online.parse_script_args = parse_with_budget
    load_model = online.load_model_and_tokenizer
    render = online.render_generation_prompt

    def load_with_terminals(*args, **kwargs):
        model, processing = load_model(*args, **kwargs)
        # Match TRL 1.14.2's completion mask, which also accepts model-level end-of-turn ids.
        tokenizer = getattr(processing, "tokenizer", processing)
        eos = model.generation_config.eos_token_id
        terminals.update([eos] if isinstance(eos, int) else eos or [])
        terminals.update(tid for tid in (tokenizer.eos_token_id, tokenizer.pad_token_id) if tid is not None)
        if not terminals:
            raise ValueError("PolicyForge DAPO requires a completion terminator")
        return model, processing

    def render_track(tokenizer, messages, *, max_prompt_length=None, **kwargs):
        kwargs["enable_thinking"] = False
        if track != "glimmer":
            return render(tokenizer, messages, max_prompt_length=max_prompt_length, **kwargs)
        text = render_for_track(track, render(tokenizer, messages, **kwargs))
        if max_prompt_length is not None:
            ids = tokenize_rendered(tokenizer, text, for_generation=True, truncation=False, padding=False)
            if len(ids["input_ids"]) > max_prompt_length:
                return None
        return text

    online.load_model_and_tokenizer = load_with_terminals
    online.render_generation_prompt = render_track


def load_online():
    spec = importlib.util.spec_from_file_location("halo_online_grpo", HALO_ROOT / "scripts/training/grpo/online.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--pf-track", choices=TRACKS, required=True)
    parser.add_argument("--pf-wc-guard", action="store_true",
                        help="wrap Halo's whitecircle scorer with the PolicyForge cache and timeout fallback")
    args, sys.argv[1:] = parser.parse_known_args()
    online = load_online()
    register(online, args.pf_track, wc_guard=args.pf_wc_guard)
    from halo.entrypoints.script import with_distributed_teardown  # noqa: E402

    with_distributed_teardown(online.main)()
