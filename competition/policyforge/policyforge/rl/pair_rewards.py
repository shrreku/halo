"""Pair-level E4 rewards: a candidate earns credit only where it and the other policy version are both right.

B1 passes a case pair (changed, unchanged) only when the old program and the new program both decide both cases
correctly. Groups hold one version's samples, so a candidate's reward is its expected B1 pass rate when combined
with a random sibling sampled for the other version of the same amendment:

    r(c, v) = mean_p  a_c[p] * q_{other(v)}[p]

where `a_c[p]` is 1 when candidate `c` answers both cases of pair `p` correctly under its own version's reference
rule, and `q_w[p]` is the share of version-`w` candidates that do. A missing or unexecutable program scores 0 on
every pair. If no sibling of the other version solves a pair, that pair gives no one credit; if none solves any,
the whole amendment is tied at zero and dropped by the variance filter.

Both versions of an amendment use the same case pairs (as B1 does), drawn once per (amendment, arm, seed):

- `ordinary`: 2P distinct cases drawn uniformly from the family's valid domain, paired in draw order.
- `edit_targeted`: P changed/unchanged pairs from the old and amended reference rules (C2 witnesses first, then
  coverage pairs, then domain fill; `rewards.edit_pairs`).

Both arms run the same number of candidate executions (K * 2P per group). Pair search cost is charged once per
amendment, on the old group; each group is charged its own labelling. No length term.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from random import Random
from statistics import fmean

from policyforge.eval.b1 import admissible
from policyforge.rules import run_rule, same_output
from policyforge.world.generator import Scenario
from policyforge.world.tree import Case

from .candidates import VERSIONS, CandidateGroup, check_scenario, resolve_scenario, version_view
from .rewards import ArmResult, GroupRewards, SearchCost, edit_pairs

PAIR_ARMS = ("ordinary", "edit_targeted")
PAIR_REWARD_VERSION = "e4-pair-rewards-v1"
Pair = tuple[Case, Case, str]


@dataclass
class PairDraw:
    arm: str
    pairs: list[Pair]
    cost: SearchCost

    @property
    def cases(self) -> list[Case]:
        return [dict(case) for first, second, _ in self.pairs for case in (first, second)]

    @property
    def strata(self) -> list[str]:
        return [stratum for _, _, stratum in self.pairs]


def ordinary_pairs(scenario: Scenario, n_pairs: int, rng: Random) -> PairDraw:
    start = time.process_time()
    domain = list(scenario.family.cases())
    n = 2 * n_pairs
    cases = rng.sample(domain, n) if n <= len(domain) else [rng.choice(domain) for _ in range(n)]
    pairs = [(cases[i], cases[i + 1], "uniform") for i in range(0, n, 2)]
    return PairDraw("ordinary", pairs, SearchCost(n, 0, time.process_time() - start))


def edit_targeted_pairs(scenario: Scenario, n_pairs: int, rng: Random) -> PairDraw:
    start, counter = time.process_time(), [0]
    pairs, draws = edit_pairs(scenario, n_pairs, rng, counter)
    rng.shuffle(pairs)
    return PairDraw("edit_targeted", pairs, SearchCost(draws, counter[0], time.process_time() - start))


PAIR_DRAWERS = {"ordinary": ordinary_pairs, "edit_targeted": edit_targeted_pairs}


def draw_pairs(scenario: Scenario, arm: str, n_pairs: int, seed: int) -> PairDraw:
    if n_pairs < 1:
        raise ValueError("n_pairs must be positive")
    draw = PAIR_DRAWERS[arm](scenario, n_pairs, Random(f"{PAIR_REWARD_VERSION}/{scenario.id}/{arm}/{seed}"))
    if len(draw.pairs) != n_pairs:
        raise AssertionError(f"{arm} produced {len(draw.pairs)} pairs, expected {n_pairs}")
    return draw


def case_matches(source: str | None, cases: Sequence[Case], truth: Sequence, outputs: Sequence) -> list[bool] | None:
    """Per-case correctness, or None for a missing or unexecutable program. Case errors and inadmissible outputs miss."""
    if source is None:
        return None
    result = run_rule(source, list(cases))
    if not result.ok:
        return None
    return [err is None and admissible(value, list(outputs)) and same_output(value, expected)
            for value, err, expected in zip(result.outputs, result.case_errors, truth)]


def _match_job(job: tuple) -> list[bool] | None:
    return case_matches(*job)


def pair_passes(matches: list[bool] | None, n_pairs: int) -> list[bool]:
    if matches is None:
        return [False] * n_pairs
    return [matches[2 * p] and matches[2 * p + 1] for p in range(n_pairs)]


def pair_level_rewards(own: list[list[bool]], other: list[list[bool]]) -> list[float]:
    """r_c = mean_p own_c[p] * (share of `other` candidates passing p)."""
    n_pairs = len(own[0])
    share = [fmean(row[p] for row in other) for p in range(n_pairs)]
    return [fmean(row[p] * share[p] for p in range(n_pairs)) for row in own]


@dataclass
class PairArmResult(ArmResult):
    own_pass_rate: list[float] = field(default_factory=list)   # per candidate: share of pairs right on its version


def compute_pair_rewards(groups: Sequence[CandidateGroup], n_pairs: int, seed: int, *,
                         arms: Sequence[str] = PAIR_ARMS, workers: int = 0,
                         scenarios: dict[str, Scenario] | None = None) -> list[GroupRewards]:
    """Score every group of every amendment; each amendment must supply exactly one old and one new group."""
    ids = [group.group_id for group in groups]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate group ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    by_amendment: dict[str, dict[str, CandidateGroup]] = {}
    for group in groups:
        by_amendment.setdefault(group.amendment_id, {})[group.version] = group
    if missing := sorted(a for a, pair in by_amendment.items() if set(pair) != set(VERSIONS)):
        raise ValueError(f"pair-level rewards need both versions; incomplete amendments: {missing[:3]}")
    if bad := sorted({g.group_id for pair in by_amendment.values() for g in pair.values()
                      if g.k != pair["old"].k}):
        raise ValueError(f"both versions of an amendment need the same K: {bad[:3]}")
    scenarios = dict(scenarios or {})

    jobs, job_index, plans = [], {}, []
    for amendment_id, pair in by_amendment.items():
        first = pair["old"]
        if amendment_id in scenarios:
            scenario = check_scenario(first, scenarios[amendment_id])
        else:
            scenario = scenarios[amendment_id] = resolve_scenario(first)
        check_scenario(pair["new"], scenario)
        for arm in arms:
            draw = draw_pairs(scenario, arm, n_pairs, seed)
            cases = draw.cases
            per_version = {}
            for version in VERSIONS:
                group = pair[version]
                started, tree = time.process_time(), {"old": scenario.old, "new": scenario.new}[version]
                truth = tuple(tree.decide(case) for case in cases)
                label_cost = SearchCost(0, len(cases), time.process_time() - started)
                outputs = tuple(version_view(scenario, version).outputs)
                slots = []
                for program in group.extracted_programs():  # never trust stored programs
                    if program is None:
                        slots.append(None)
                        continue
                    key = (group.group_id, arm, program)
                    if key not in job_index:
                        job_index[key] = len(jobs)
                        jobs.append((program, tuple(cases), truth, outputs))
                    slots.append(job_index[key])
                per_version[version] = (group, slots, label_cost)
            plans.append((arm, draw, per_version))

    if workers <= 0:
        matched = [_match_job(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            matched = list(pool.map(_match_job, jobs, chunksize=max(1, len(jobs) // (workers * 8))))

    results: dict[str, GroupRewards] = {}
    for arm, draw, per_version in plans:
        passes = {version: [pair_passes(matched[s] if s is not None else None, n_pairs) for s in slots]
                  for version, (_, slots, _) in per_version.items()}
        for version, (group, slots, label_cost) in per_version.items():
            other = "new" if version == "old" else "old"
            cost = SearchCost()
            if version == "old":
                cost.add(draw.cost)
            cost.add(label_cost)
            result = PairArmResult(
                arm, pair_level_rewards(passes[version], passes[other]),
                [s is not None and matched[s] is not None for s in slots], 2 * n_pairs, group.k * 2 * n_pairs,
                len({s for s in slots if s is not None}), cost, draw.strata,
                own_pass_rate=[fmean(row) for row in passes[version]],
            )
            entry = results.setdefault(group.group_id, GroupRewards(group.group_id, group.edit_kind, group.version,
                                                                    {}, group.content_hash()))
            entry.arms[arm] = result
    return [results[group.group_id] for group in groups]
