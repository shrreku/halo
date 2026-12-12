"""Build C1 reward payloads and score PolicyForge online DAPO completions."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from collections.abc import Iterable, Sequence
from statistics import fmean

from policyforge.data_factory.consensus import Rejected, _pair_cases, stratified_cases, verified_outputs
from policyforge.data_factory.sources import json_text
from policyforge.eval.b1 import _evaluate, prepare_amendment
from policyforge.eval.backends import MUSE_GLIMMER_FINAL_CHANNEL, MUSE_GLIMMER_GENERATION_PROMPT
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules import same_output
from policyforge.world.types import Amendment, CasePair

ONLINE_VERSION = "rl-online-dapo-v2"
TRACKS = ("qwen", "ministral", "glimmer", "gptoss", "gemma4", "nemotron", "inkling")
MAX_PAIRS = 16
CASE_COUNT = 224
VERSIONS = ("old", "new")


def _seed(seed: int, amendment_id: str) -> int:
    digest = hashlib.sha256(f"{ONLINE_VERSION}/{seed}/{amendment_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def fresh_pairs(amendment: Amendment, seed: int, *, count: int = CASE_COUNT) -> list[CasePair]:
    """New changed/unchanged pairs from both references; raises Rejected when the domain cannot supply them."""
    seeds = [case for pair in amendment.pairs for case in (pair.changed, pair.unchanged)]
    if not seeds:
        raise Rejected("amendment has no witness cases to seed the generator")
    cases, boundary = stratified_cases(amendment.old.schema, seeds, (amendment.old.text, amendment.new.text),
                                       _seed(seed, amendment.id), count)
    released = {json_text(case) for case in seeds}
    cases = [case for case in cases if json_text(case) not in released]
    boundary = boundary - released
    old = verified_outputs(amendment.old.reference, cases, amendment.old.outputs)
    new = verified_outputs(amendment.new.reference, cases, amendment.new.outputs)
    return _pair_cases(cases, boundary, old, new)[:MAX_PAIRS]


def training_prompt(view: dict, track: str) -> str:
    """Use the shared policy view and native Qwen single-fence output instruction."""
    if track not in TRACKS:
        raise ValueError(f"unknown PolicyForge track {track!r}")
    text = compiler_prompt(view)
    if track == "qwen":
        text = text.replace(
            "Briefly list the clauses, including exceptions and precedence, then emit",
            "Return only",
            1,
        )
    return text


def _payload(amendment: Amendment, version: str, cases: list[dict], truth: list) -> str:
    policy = getattr(amendment, version)
    if len(policy.outputs) == 2 and any(
        not any(same_output(expected, label) for expected in truth) for label in policy.outputs
    ):
        raise Rejected("binary reward requires witnesses for both outcomes")
    return json_text({"v": ONLINE_VERSION, "id": amendment.id, "version": version,
                      "outputs": policy.outputs, "cases": cases, "truth": truth})


def prompt_rows(amendments: Iterable[Amendment], seed: int, *, track: str,
                use_generated_pairs: bool = False) -> tuple[list[dict], dict]:
    """Build both policy versions together and verify every changed/unchanged witness with C1."""
    rows = []
    report = dict.fromkeys(("amendments", "fresh", "released", "generated", "skipped_rewrite",
                            "skipped_unbalanced", "pairs"), 0)
    for amendment in amendments:
        if amendment.split != "train":
            raise ValueError("PolicyForge online DAPO requires the training split")
        report["amendments"] += 1
        if amendment.edit_kind == "rewrite" or not amendment.pairs:
            report["skipped_rewrite"] += 1
            continue

        def build(pairs):
            checked = prepare_amendment(replace(amendment, pairs=pairs))
            return [
                {"prompt": [{"role": "user", "content": training_prompt(
                    getattr(amendment, version).compiler_view(), track)}],
                 "answer": _payload(amendment, version, checked.cases, checked.references[version].decisions),
                 "key": f"{amendment.id}/{version}", "amendment_id": amendment.id,
                 "version": version, "family": amendment.family, "edit_kind": amendment.edit_kind,
                 "track": track}
                for version in VERSIONS
            ]

        if not use_generated_pairs:
            try:
                pairs = fresh_pairs(amendment, seed)
                rows.extend(build(pairs))
            except Rejected:
                pass
            else:
                report["fresh"] += 1
                report["pairs"] += len(pairs)
                continue

        pairs = amendment.pairs[:MAX_PAIRS]
        try:
            rows.extend(build(pairs))
        except Rejected:
            report["skipped_unbalanced"] += 1
            continue
        report["generated" if use_generated_pairs else "released"] += 1
        report["pairs"] += len(pairs)
    return rows, report


def validate_length_shaping_params(
    *,
    soft_overlong_ratio: float = 0.25,
    soft_overlong_penalty: float = 0.20,
    conciseness_bonus: float = 0.03,
) -> tuple[float, float, float]:
    """Validate DAPO length-shaping hyperparameters once before rollout or scoring."""
    if not math.isfinite(soft_overlong_ratio) or not (0.0 <= soft_overlong_ratio < 1.0):
        raise ValueError(f"soft_overlong_ratio must be finite and in [0, 1), got {soft_overlong_ratio!r}")
    if not math.isfinite(soft_overlong_penalty) or soft_overlong_penalty < 0.0:
        raise ValueError(f"soft_overlong_penalty must be finite and >= 0, got {soft_overlong_penalty!r}")
    if not math.isfinite(conciseness_bonus) or not (0.0 <= conciseness_bonus <= 0.85):
        raise ValueError(f"conciseness_bonus must be finite and in [0, 0.85], got {conciseness_bonus!r}")
    return float(soft_overlong_ratio), float(soft_overlong_penalty), float(conciseness_bonus)


def score_completion(
    completion: str,
    answer: str,
    *,
    truncated: bool = False,
    completion_tokens: int | None = None,
    max_completion_length: int | None = None,
    soft_overlong_ratio: float = 0.25,
    soft_overlong_penalty: float = 0.20,
    conciseness_bonus: float = 0.03,
) -> dict:
    """Shape the fraction of fully correct witness pairs, macro-averaged for binary outputs.

    Always returns `reward` strictly in `[0.0, 1.0]` (required by Halo 1.3.0 `RewardTerm.shape`
    and `use_maxrl: true`). When `completion_tokens` and a positive `max_completion_length` are
    provided, applies:
    - accuracy headroom reservation `base_reward = 0.15 + (0.85 - conciseness_bonus) * rate`
      so exact full passes (`rate == 1.0`) with conciseness bonus stay strictly in `[0.0, 1.0]`,
    - a DAPO soft-overlong linear penalty over the final `soft_overlong_ratio` of `max_completion_length`,
    - a strictly accuracy-gated conciseness tie-breaker (`rate == 1.0` and `completion_tokens < soft_start`),
    - a `[0.0, 1.0]` clamp (`min(1.0, max(0.0, ...))`).
    """
    data = json.loads(answer)
    if data.get("v") != ONLINE_VERSION:
        raise ValueError(f"unexpected PolicyForge reward payload version {data.get('v')!r}")
    cases, truth, outputs = data["cases"], data["truth"], data["outputs"]
    if len(cases) != len(truth) or not cases or len(cases) % 2:
        raise ValueError("expected aligned, nonempty changed/unchanged reward pairs")

    shaping_active = completion_tokens is not None and max_completion_length is not None and max_completion_length > 0
    if shaping_active:
        validate_length_shaping_params(
            soft_overlong_ratio=soft_overlong_ratio,
            soft_overlong_penalty=soft_overlong_penalty,
            conciseness_bonus=conciseness_bonus,
        )
        if completion_tokens < 0:
            raise ValueError(f"completion_tokens must be >= 0, got {completion_tokens!r}")

    zero = {
        "reward": 0.0,
        "executable": False,
        "pairs": 0.0,
        "length_penalty": 0.0,
        "conciseness_bonus": 0.0,
    }
    if truncated:
        return zero
    result = _evaluate(extract_program(completion), cases, outputs)
    if not result.executable or result.error or any(result.case_errors):
        return zero
    matches = [same_output(value, expected) for value, expected in zip(result.decisions, truth, strict=True)]
    pairs = [changed and unchanged for changed, unchanged in zip(matches[::2], matches[1::2], strict=True)]
    if len(outputs) == 2:
        def by_label(label):
            group = [passed for i, passed in enumerate(pairs)
                     if any(same_output(value, label) for value in truth[2 * i:2 * i + 2])]
            if not group:
                raise ValueError("binary reward payload is missing an output label")
            return fmean(group)

        rate = fmean(map(by_label, outputs))
    else:
        rate = fmean(pairs)

    if not shaping_active:
        return {
            "reward": 0.15 + 0.85 * rate,
            "executable": True,
            "pairs": rate,
            "length_penalty": 0.0,
            "conciseness_bonus": 0.0,
        }

    # Reserve `conciseness_bonus` headroom at the top of [0, 1] so concise full passes score <= 1.0
    # (Halo 1.3.0 RewardTerm.shape enforces [0.0, 1.0]) while every rate < 1.0 stays strictly below 1.0 - bonus.
    base_reward = 0.15 + (0.85 - conciseness_bonus) * rate
    soft_start = max(1.0, max_completion_length * (1.0 - soft_overlong_ratio))
    if completion_tokens > soft_start:
        frac = min(1.0, (completion_tokens - soft_start) / max(1.0, max_completion_length - soft_start))
        length_penalty = soft_overlong_penalty * frac
    else:
        length_penalty = 0.0

    if rate == 1.0 and completion_tokens < soft_start:
        bonus = conciseness_bonus * max(0.0, 1.0 - completion_tokens / soft_start)
    else:
        bonus = 0.0

    reward = min(1.0, max(0.0, base_reward - length_penalty + bonus))
    return {
        "reward": reward,
        "executable": True,
        "pairs": rate,
        "length_penalty": length_penalty,
        "conciseness_bonus": bonus,
    }


def render_for_track(track: str, rendered: str) -> str:
    """Open Glimmer's final channel exactly as the pinned submission evaluator does."""
    if track not in TRACKS:
        raise ValueError(f"unknown PolicyForge track {track!r}")
    if track != "glimmer":
        return rendered
    if not rendered.endswith(MUSE_GLIMMER_GENERATION_PROMPT):
        raise ValueError("Muse Glimmer prompt must end with the bare assistant header")
    return rendered + MUSE_GLIMMER_FINAL_CHANNEL
