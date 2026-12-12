"""E4 reward arms at equal candidate executions per group.

Every arm picks exactly `n_cases` cases per group, shares them across the group's K candidates and grades each
candidate's program against the reference rule of the version shown in the prompt. Reward is the share of cases
answered correctly; a missing, invalid or unloadable program earns 0. There is no length term.

Arms:
- `ordinary`: cases drawn uniformly from the version's valid domain (`Family.cases()`).
- `edit_targeted`: half changed, half unchanged cases, found with the old and amended reference rules. The C2
  edit witnesses (boundary, exception, flagged, preferred pairs, whose unchanged side catches over-generalisation)
  are always included, so `n_cases` must be at least twice the witness count (8 for threshold edits) or the draw
  raises. The remaining pairs are sampled from the C2 coverage/comparison pairs, and any shortfall is filled by
  rejection sampling from the domain.
- `boundary_control`: one-step contrast pairs under the current rule only (metric ±1 across a threshold, or one
  categorical/flag fact toggled, where the current decision flips). Same paired structure, no knowledge of the edit.

Search cost is charged per arm: domain cases examined (`draws`, discarded ones included), reference-rule `decide`
calls plus structural coverage evaluations (one per rule version and case examined by C2 coverage search)
and parent CPU seconds. The `oracle_evals` total includes labelling. Shared prompt and output-vocabulary setup
uses one version's renderer and performs zero reference-rule evaluations. Only the edit arm evaluates both rules.

Rewards are bound to their group: programs are re-extracted from the completion text, every group's prompt is
checked against its scenario, duplicate group ids are refused and each result carries `content_hash` of the exact
prompt and ordered completions, which the dataset writer verifies.

Candidate programs run through the C1 sandbox (`run_rule`, one subprocess per call). `execute_jobs` fans those calls
out over a process pool and runs each distinct (program, arm) once per group; the logical candidate executions
(`K * n_cases` per arm) are what the arms hold equal.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from random import Random

from policyforge.eval.b1 import admissible
from policyforge.rules import run_rule, same_output
from policyforge.world.generator import Scenario
from policyforge.world.tree import Case, RuleTree

from .candidates import CandidateGroup, check_scenario, resolve_scenario, version_view

ARMS = ("ordinary", "edit_targeted", "boundary_control")
EDIT_WITNESS_STRATA = ("boundary", "exception", "flagged", "preferred", "priority", "scope")
REWARD_VERSION = "e4-rewards-v1"


@dataclass
class SearchCost:
    draws: int = 0
    oracle_evals: int = 0
    cpu_seconds: float = 0.0

    def add(self, other: "SearchCost") -> None:
        self.draws += other.draws
        self.oracle_evals += other.oracle_evals
        self.cpu_seconds += other.cpu_seconds


@dataclass
class CaseDraw:
    arm: str
    cases: list[Case]
    truth: list
    strata: list[str]
    cost: SearchCost


class _CountingTree:
    """Delegates to a RuleTree and counts decide() calls."""

    def __init__(self, tree: RuleTree, counter: list[int]):
        self._tree, self._counter = tree, counter

    def __getattr__(self, name):
        return getattr(self._tree, name)

    def decide(self, case: Case):
        self._counter[0] += 1
        return self._tree.decide(case)


def _tree(scenario: Scenario, version: str) -> RuleTree:
    return {"old": scenario.old, "new": scenario.new}[version]


def _label(tree: RuleTree, cases: list[Case], counter: list[int]) -> list:
    counter[0] += len(cases)
    return [tree.decide(case) for case in cases]


def _check_n(n: int) -> None:
    if n < 2 or n % 2:
        raise ValueError("n_cases must be an even number of at least 2")


def ordinary_cases(scenario: Scenario, version: str, n: int, rng: Random) -> CaseDraw:
    _check_n(n)
    start, counter = time.process_time(), [0]
    domain = list(scenario.family.cases())
    cases = rng.sample(domain, n) if n <= len(domain) else [rng.choice(domain) for _ in range(n)]
    truth = _label(_tree(scenario, version), cases, counter)
    cost = SearchCost(len(cases), counter[0], time.process_time() - start)
    return CaseDraw("ordinary", cases, truth, ["uniform"] * n, cost)


def _flatten(pairs: list[tuple[Case, Case, str]], rng: Random, roles: tuple[str, str] = ("changed", "unchanged")
             ) -> tuple[list[Case], list[str]]:
    rows = [(case, f"{stratum}:{role}") for first, second, stratum in pairs
            for case, role in ((first, roles[0]), (second, roles[1]))]
    rng.shuffle(rows)
    return [dict(case) for case, _ in rows], [stratum for _, stratum in rows]


def edit_pairs(scenario: Scenario, want: int, rng: Random, counter: list[int], *, max_fill_draws: int = 20000
               ) -> tuple[list[tuple[Case, Case, str]], int]:
    """`want` (changed, unchanged, stratum) pairs: every C2 edit witness, then C2 coverage pairs, then domain fill.

    Uses the old and amended reference rules only; returns the pairs and the domain cases examined."""
    if scenario.edit_kind == "rewrite":
        raise ValueError(f"{scenario.id}: a rewrite has no changed cases for the edit-targeted arm")
    old, new = _CountingTree(scenario.old, counter), _CountingTree(scenario.new, counter)
    domain = list(scenario.family.cases())
    draws = len(domain)  # C2 pair search enumerates the whole domain

    def count_coverage(evaluations: int) -> None:
        counter[0] += evaluations

    c2_pairs = replace(scenario, old=old, new=new)._pairs(count_coverage=count_coverage)
    witnesses = [p for p in c2_pairs if p.stratum in EDIT_WITNESS_STRATA]
    rest = [p for p in c2_pairs if p.stratum not in EDIT_WITNESS_STRATA]
    if len(witnesses) > want:
        raise ValueError(f"{scenario.id}: n_cases={2 * want} cannot hold the {len(witnesses)} mandatory edit witness "
                         f"pairs; use n_cases >= {2 * len(witnesses)}")
    chosen = list(witnesses)
    chosen += rng.sample(rest, min(want - len(chosen), len(rest)))
    pairs = [(p.changed, p.unchanged, p.stratum) for p in chosen]

    changed_pool, unchanged_pool = [], []
    while len(pairs) < want:
        if draws - len(domain) >= max_fill_draws:
            raise ValueError(f"{scenario.id}: no changed/unchanged fill after {max_fill_draws} draws")
        case = rng.choice(domain)
        draws += 1
        (changed_pool if old.decide(case) != new.decide(case) else unchanged_pool).append(case)
        if changed_pool and unchanged_pool:
            pairs.append((changed_pool.pop(), unchanged_pool.pop(), "fill"))
    return pairs, draws


def edit_targeted_cases(scenario: Scenario, version: str, n: int, rng: Random, *, max_fill_draws: int = 20000
                        ) -> CaseDraw:
    _check_n(n)
    start, counter = time.process_time(), [0]
    pairs, draws = edit_pairs(scenario, n // 2, rng, counter, max_fill_draws=max_fill_draws)
    cases, strata = _flatten(pairs, rng)
    truth = _label(_tree(scenario, version), cases, counter)
    return CaseDraw("edit_targeted", cases, truth, strata, SearchCost(draws, counter[0], time.process_time() - start))


def _contrast_pairs(scenario: Scenario, tree: _CountingTree) -> tuple[list, list]:
    """One-step perturbations that flip the current rule's decision: (numeric, categorical/flag)."""
    family = scenario.family
    domain = list(family.cases())
    keys = {frozenset(case.items()) for case in domain}
    decisions = {frozenset(case.items()): tree.decide(case) for case in domain}
    numeric, categorical = [], []
    for case in domain:
        here = decisions[frozenset(case.items())]
        neighbours = [({**case, family.metric: case[family.metric] + 1}, numeric, "edge")]
        neighbours += [({**case, family.category: value}, categorical, "category")
                       for value in family.values if value > case[family.category]]
        if not case[family.flag]:
            neighbours.append(({**case, family.flag: True}, categorical, "exception"))
        for other, bucket, stratum in neighbours:
            key = frozenset(other.items())
            if key in keys and decisions[key] != here:
                bucket.append((case, other, stratum))
    return numeric, categorical


def boundary_control_cases(scenario: Scenario, version: str, n: int, rng: Random) -> CaseDraw:
    _check_n(n)
    start, counter = time.process_time(), [0]
    tree = _CountingTree(_tree(scenario, version), counter)
    numeric, categorical = _contrast_pairs(scenario, tree)
    draws = len(list(scenario.family.cases()))
    want = n // 2
    take_numeric = min(len(numeric), (want + 1) // 2)
    take_categorical = min(len(categorical), want - take_numeric)
    take_numeric = min(len(numeric), want - take_categorical)
    chosen = rng.sample(numeric, take_numeric) + rng.sample(categorical, take_categorical)
    pool = numeric + categorical
    if not pool:
        raise ValueError(f"{scenario.id}: current rule has no contrast pairs")
    while len(chosen) < want:  # tiny domains only: repeat pairs
        chosen.append(rng.choice(pool))
    cases, strata = _flatten(chosen, rng, ("base", "contrast"))
    truth = _label(_tree(scenario, version), cases, counter)
    return CaseDraw("boundary_control", cases, truth, strata,
                    SearchCost(draws, counter[0], time.process_time() - start))


DRAWERS: dict[str, Callable[[Scenario, str, int, Random], CaseDraw]] = {
    "ordinary": ordinary_cases, "edit_targeted": edit_targeted_cases, "boundary_control": boundary_control_cases,
}


def draw_cases(scenario: Scenario, version: str, arm: str, n: int, seed: int, group_id: str) -> CaseDraw:
    rng = Random(f"{REWARD_VERSION}/{group_id}/{arm}/{seed}")
    draw = DRAWERS[arm](scenario, version, n, rng)
    if len(draw.cases) != n or len(draw.truth) != n:
        raise AssertionError(f"{arm} produced {len(draw.cases)} cases, expected {n}")
    return draw


# --- execution -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    source: str
    cases: tuple            # tuple of case dicts
    truth: tuple
    outputs: tuple


@dataclass
class Graded:
    reward: float
    executable: bool
    error: str | None = None


def grade(source: str | None, cases: Sequence[Case], truth: Sequence, outputs: Sequence) -> Graded:
    """Share of cases matching truth. Unexecutable programs earn 0; case errors and inadmissible outputs miss."""
    if source is None:
        return Graded(0.0, False, "missing program")
    result = run_rule(source, list(cases))
    if not result.ok:
        return Graded(0.0, False, result.error)
    hits = sum(err is None and admissible(value, list(outputs)) and same_output(value, expected)
               for value, err, expected in zip(result.outputs, result.case_errors, truth))
    return Graded(hits / len(cases), True)


def _run_job(job: Job) -> Graded:
    return grade(job.source, job.cases, job.truth, job.outputs)


def execute_jobs(jobs: Sequence[Job], workers: int = 0) -> list[Graded]:
    """Grade jobs in order. workers=0 runs serially; otherwise a process pool (each job spawns one sandbox)."""
    if workers <= 0:
        return [_run_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_job, jobs, chunksize=max(1, len(jobs) // (workers * 8))))


# --- groups ----------------------------------------------------------------------------------------------------

@dataclass
class ArmResult:
    arm: str
    rewards: list[float]
    executable: list[bool]
    n_cases: int
    candidate_executions: int     # logical: K * n_cases
    sandbox_calls: int            # physical: distinct programs actually run
    cost: SearchCost
    strata: list[str] = field(default_factory=list)


@dataclass
class GroupRewards:
    group_id: str
    edit_kind: str
    version: str
    arms: dict[str, ArmResult]
    content_hash: str = ""        # hash of the exact prompt + ordered completions these rewards belong to


def compute_rewards(groups: Sequence[CandidateGroup], n_cases: int, seed: int, *,
                    arms: Sequence[str] = ARMS, workers: int = 0,
                    scenarios: dict[str, Scenario] | None = None) -> list[GroupRewards]:
    """Draw shared cases per (group, arm), grade every candidate, and charge search cost per arm."""
    ids = [group.group_id for group in groups]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate group ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    scenarios = dict(scenarios or {})
    plans, jobs, job_index = [], [], {}
    for group in groups:
        if group.amendment_id in scenarios:
            scenario = check_scenario(group, scenarios[group.amendment_id])
        else:
            scenario = scenarios[group.amendment_id] = resolve_scenario(group)
        outputs = tuple(version_view(scenario, group.version).outputs)
        programs = group.extracted_programs()  # never trust stored programs
        for arm in arms:
            draw = draw_cases(scenario, group.version, arm, n_cases, seed, group.group_id)
            slots = []
            for program in programs:
                if program is None:
                    slots.append(None)
                    continue
                job = Job(program, tuple(draw.cases), tuple(draw.truth), outputs)
                key = (group.group_id, arm, program)
                if key not in job_index:
                    job_index[key] = len(jobs)
                    jobs.append(job)
                slots.append(job_index[key])
            plans.append((group, arm, draw, slots))

    graded = execute_jobs(jobs, workers)
    by_group: dict[str, GroupRewards] = {}
    for group, arm, draw, slots in plans:
        scores = [graded[s] if s is not None else Graded(0.0, False, "missing program") for s in slots]
        result = ArmResult(arm, [g.reward for g in scores], [g.executable for g in scores], n_cases,
                           group.k * n_cases, len({s for s in slots if s is not None}), draw.cost, draw.strata)
        entry = by_group.setdefault(group.group_id, GroupRewards(group.group_id, group.edit_kind, group.version, {},
                                                                 group.content_hash()))
        entry.arms[arm] = result
    return [by_group[group.group_id] for group in groups]
