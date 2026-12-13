"""Train-only, difficulty-matched H-019 scheduling and realized budget checks."""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from policyforge.world.types import check_training_split

ARMS = ("fixed", "adaptive", "permuted", "reset", "fixed_replay")
DEFAULT_MIN_WEIGHT = Fraction(1)
DEFAULT_MAX_WEIGHT = Fraction(2)
WIDE_MIN_WEIGHT = Fraction(1, 2)
WIDE_MAX_WEIGHT = Fraction(4)


def _to_positive_weight(value: int | float | Fraction, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError(f"{label} must be a positive finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be a positive finite number")
    frac = value if isinstance(value, Fraction) else Fraction(str(value))
    if frac <= 0:
        raise ValueError(f"{label} must be positive")
    return frac


def adaptive_category_weights(
    categories: Sequence[str] | set[str],
    failures: Mapping[str, int],
    exposures: Mapping[str, int],
    *,
    min_weight: int | float | Fraction = DEFAULT_MIN_WEIGHT,
    max_weight: int | float | Fraction = DEFAULT_MAX_WEIGHT,
) -> dict[str, Fraction]:
    """Map per-category Round-1 failure rates in [0, 1] linearly onto [min_weight, max_weight]."""
    min_w = _to_positive_weight(min_weight, "min_weight")
    max_w = _to_positive_weight(max_weight, "max_weight")
    if max_w < min_w:
        raise ValueError("max_weight must be greater than or equal to min_weight")
    span = max_w - min_w
    return {
        category: min_w
        + span
        * Fraction(
            failures.get(category, 0),
            max(1, exposures.get(category, 0), failures.get(category, 0)),
        )
        for category in categories
    }


@dataclass(frozen=True)
class CurriculumPolicy:
    id: str
    category: str
    difficulty: int
    source_components: tuple[str, ...]
    operator_components: tuple[str, ...]
    split: str = "train"

    @classmethod
    def from_pool_row(cls, row: Mapping) -> CurriculumPolicy:
        check_training_split(row["split"])
        for component in row.get("components", ()):
            check_training_split(component["split"])
        return cls(row["id"], row["wake_bucket"], row["difficulty"], tuple(row["source_components"]),
                   tuple(row["operator_components"]), row["split"])


@dataclass(frozen=True)
class Blocks:
    round1: tuple[CurriculumPolicy, ...]
    round2: tuple[CurriculumPolicy, ...]
    sibling_dev: tuple[CurriculumPolicy, ...]


def _keys(policy: CurriculumPolicy) -> frozenset[tuple[str, str]]:
    check_training_split(policy.split)
    if (not policy.id or not policy.category or type(policy.difficulty) is not int or policy.difficulty < 1
            or not policy.source_components or not policy.operator_components
            or any(not key for key in (*policy.source_components, *policy.operator_components))):
        raise ValueError("policy requires ID, category, difficulty and source/operator provenance")
    return frozenset([*(("source", key) for key in policy.source_components),
                      *(("operator", key) for key in policy.operator_components)])


def _validate_blocks(blocks: Blocks) -> None:
    seen, ids = set(), set()
    for block in (blocks.round1, blocks.round2, blocks.sibling_dev):
        if not block:
            raise ValueError("each curriculum block must be nonempty")
        keys = set().union(*(_keys(item) for item in block))
        block_ids = {item.id for item in block}
        if seen & keys or ids & block_ids or len(block_ids) != len(block):
            raise ValueError("curriculum blocks share policy IDs or source/operator components")
        seen.update(keys)
        ids.update(block_ids)


def partition_policies(policies: Sequence[CurriculumPolicy], *, seed: int,
                       block_weights: tuple[int, int, int] = (2, 2, 1)) -> Blocks:
    """Assign connected source/operator groups as units, balancing difficulty and category.

    Internal sibling dev stays train-provenance data and is inaccessible to the scheduler.
    """
    if len(block_weights) != 3 or any(type(weight) is not int or weight < 1 for weight in block_weights):
        raise ValueError("three positive integer block weights are required")
    by_id = {item.id: item for item in policies}
    if len(by_id) != len(policies):
        raise ValueError("duplicate policy ID")

    ids_by_key = defaultdict(set)
    keys_by_id = {}
    for policy in policies:
        keys_by_id[policy.id] = _keys(policy)
        for key in keys_by_id[policy.id]:
            ids_by_key[key].add(policy.id)

    unassigned = set(by_id)
    groups = []
    for identity in sorted(by_id):
        if identity not in unassigned:
            continue
        pending = [identity]
        unassigned.remove(identity)
        group, visited = [], set()
        while pending:
            current = pending.pop()
            group.append(by_id[current])
            for key in keys_by_id[current] - visited:
                linked = unassigned & ids_by_key[key]
                pending.extend(sorted(linked))
                unassigned.difference_update(linked)
                visited.add(key)
        groups.append(sorted(group, key=lambda item: item.id))
    if len(groups) < 3:
        raise ValueError("three provenance-disjoint blocks require at least three independent policy groups")

    def stratum(item):
        return item.difficulty, item.category

    rng = Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    totals = Counter(map(stratum, policies))
    sizes = [Counter() for _ in block_weights]
    assigned = [[] for _ in block_weights]
    weight_sum = sum(block_weights)
    for position, group in enumerate(groups):
        additions = Counter(map(stratum, group))

        def allocation_cost(index: int):
            weight = block_weights[index]
            return (sum(n * ((2 * sizes[index][tag] + n) * weight_sum - 2 * totals[tag] * weight)
                        for tag, n in additions.items()), Fraction(len(assigned[index]), weight), index)

        empty = [index for index, block in enumerate(assigned) if not block]
        candidates = empty if len(groups) - position == len(empty) else range(3)
        target = min(candidates, key=allocation_cost)
        assigned[target].extend(group)
        sizes[target].update(additions)
    blocks = Blocks(*(tuple(sorted(items, key=lambda item: item.id)) for items in assigned))
    _validate_blocks(blocks)
    return blocks


@dataclass(frozen=True)
class Budget:
    sampled_tokens: int
    c1_calls: int
    optimizer_tokens: int

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.sampled_tokens, self.c1_calls, self.optimizer_tokens)):
            raise ValueError("budget counters must be nonnegative integers")

    def __mul__(self, count: int) -> Budget:
        return Budget(self.sampled_tokens * count, self.c1_calls * count, self.optimizer_tokens * count)

    def __add__(self, other: Budget) -> Budget:
        return Budget(self.sampled_tokens + other.sampled_tokens, self.c1_calls + other.c1_calls,
                      self.optimizer_tokens + other.optimizer_tokens)


@dataclass(frozen=True)
class Slot:
    policy_id: str
    budget: Budget


@dataclass(frozen=True)
class TrainRollout:
    policy_id: str
    failure_categories: tuple[str, ...]
    split: str = "train"


@dataclass(frozen=True)
class Schedule:
    arm: str
    round1: tuple[Slot, ...]
    round2: tuple[Slot, ...]
    restart_from: str | None = None
    fresh_rerollout: bool = False
    replay: bool = False

    @property
    def budget(self) -> tuple[Budget, Budget]:
        zero = Budget(0, 0, 0)
        return (sum((slot.budget for slot in self.round1), zero),
                sum((slot.budget for slot in self.round2), zero))


def _quotas(total: int, weights: Mapping) -> dict:
    """Hamilton apportionment with deterministic ties."""
    weight_sum = sum(weights.values())
    exact = {key: Fraction(total) * weight / weight_sum for key, weight in weights.items()}
    quotas = {key: int(value) for key, value in exact.items()}
    remaining = total - sum(quotas.values())
    for key in sorted(quotas, key=lambda key: (quotas[key] - exact[key], key))[:remaining]:
        quotas[key] += 1
    return quotas


def _sequence(quotas: Mapping) -> list:
    order = []
    used = Counter()
    total = sum(quotas.values())
    for step in range(1, total + 1):
        key = max((key for key in quotas if used[key] < quotas[key]),
                  key=lambda key: (step * quotas[key] - total * used[key], key))
        order.append(key)
        used[key] += 1
    return order


def _by_stratum(block: Sequence[CurriculumPolicy]) -> dict:
    grouped = defaultdict(list)
    for policy in block:
        grouped[policy.difficulty, policy.category].append(policy.id)
    return {key: sorted(ids) for key, ids in grouped.items()}


def _sample(grouped: Mapping, difficulties: Sequence[int], by_difficulty: Mapping,
            budget: Budget, *, seed: int) -> tuple[Slot, ...]:
    orders = {difficulty: deque(_sequence(quotas)) for difficulty, quotas in by_difficulty.items()}
    random_by_stratum = {key: Random(f"{seed}:{key!r}") for key in grouped}
    choices = {key: deque() for key in grouped}
    slots = []
    for difficulty in difficulties:
        key = difficulty, orders[difficulty].popleft()
        if not choices[key]:
            ids = list(grouped[key])
            random_by_stratum[key].shuffle(ids)
            choices[key].extend(ids)
        slots.append(Slot(choices[key].popleft(), budget))
    return tuple(slots)


def _phase(block: Sequence[CurriculumPolicy], slots: int, budget: Budget, *, seed: int) -> tuple[Slot, ...]:
    strata = _by_stratum(block)
    difficulty = _sequence(_quotas(slots, dict.fromkeys(sorted({key[0] for key in strata}), 1)))
    uniform = {level: _quotas(n, {category: 1 for d, category in strata if d == level})
               for level, n in Counter(difficulty).items()}
    return _sample(strata, difficulty, uniform, budget, seed=seed)


def round1_schedule(blocks: Blocks, *, slots: int, per_slot: Budget, seed: int) -> tuple[Slot, ...]:
    """Freeze the common Round-1 plan before collecting feedback."""
    _validate_blocks(blocks)
    if type(slots) is not int or slots < 1 or min(per_slot.sampled_tokens, per_slot.c1_calls,
                                               per_slot.optimizer_tokens) < 1:
        raise ValueError("positive per-slot budgets and phase lengths are required")
    return _phase(blocks.round1, slots, per_slot, seed=seed)


def build_schedules(
    blocks: Blocks, feedback: Sequence[TrainRollout], *,
    parent: str, round1_slots: int, round2_slots: int, per_slot: Budget, seed: int,
    min_weight: int | float | Fraction = DEFAULT_MIN_WEIGHT,
    max_weight: int | float | Fraction = DEFAULT_MAX_WEIGHT,
) -> dict[str, Schedule]:
    """Freeze five plans with identical phase budgets and difficulty slots.

    Reset runs both adaptive prompt phases anew from the original parent.
    Fixed replay uses the fixed prompt plan and reuses its material for training.
    Its runner must still allocate a matched fresh collection phase. Cached tokens
    and cached checker decisions do not count toward a new arm's realized budget.
    """
    if not parent or type(round2_slots) is not int or round2_slots < 1:
        raise ValueError("parent and positive phase lengths are required")
    round1 = round1_schedule(blocks, slots=round1_slots, per_slot=per_slot, seed=seed)
    r1_ids = {slot.policy_id for slot in round1}
    strata = _by_stratum(blocks.round2)
    categories = {category for _, category in strata}
    r1_category = {item.id: item.category for item in blocks.round1}
    failures, exposures = Counter(), Counter()
    for rollout in feedback:
        check_training_split(rollout.split)
        if rollout.policy_id not in r1_ids:
            raise ValueError("feedback must originate from the scheduled Round-1 train prompts")
        tags = set(rollout.failure_categories)
        if tags - categories:
            raise ValueError("unknown failure category")
        exposures[r1_category[rollout.policy_id]] += 1
        failures.update(tags)
    weights = adaptive_category_weights(
        categories, failures, exposures, min_weight=min_weight, max_weight=max_weight
    )

    difficulty = _sequence(_quotas(round2_slots, dict.fromkeys(sorted({key[0] for key in strata}), 1)))
    fixed, adaptive, permuted = {}, {}, {}
    by_eligible = defaultdict(list)
    for level, n in Counter(difficulty).items():
        eligible = tuple(sorted(category for d, category in strata if d == level))
        by_eligible[eligible].append(level)
        fixed[level] = _quotas(n, dict.fromkeys(eligible, 1))
        adaptive[level] = _quotas(n, {category: weights[category] for category in eligible})

    rng = Random(seed + 1)
    for eligible, levels in by_eligible.items():
        donors = list(eligible)
        rng.shuffle(donors)
        if all(adaptive[level][category] == adaptive[level][donor]
               for level in levels for category, donor in zip(eligible, donors, strict=True)):
            pair = next(((i, j) for i in range(len(donors)) for j in range(i + 1, len(donors))
                         if any(adaptive[level][donors[i]] != adaptive[level][donors[j]] for level in levels)),
                        None)
            if pair is not None:
                i, j = pair
                donors[i], donors[j] = donors[j], donors[i]
        for level in levels:
            permuted[level] = {category: adaptive[level][donor]
                               for category, donor in zip(eligible, donors, strict=True)}

    fixed_r2, adaptive_r2, permuted_r2 = (
        _sample(strata, difficulty, quotas, per_slot, seed=seed + 2)
        for quotas in (fixed, adaptive, permuted)
    )
    plans = {
        "fixed": Schedule("fixed", round1, fixed_r2),
        "adaptive": Schedule("adaptive", round1, adaptive_r2),
        "permuted": Schedule("permuted", round1, permuted_r2),
        "reset": Schedule("reset", round1, adaptive_r2, restart_from=parent, fresh_rerollout=True),
        "fixed_replay": Schedule("fixed_replay", round1, fixed_r2, replay=True),
    }
    assert_budget_parity(plans)
    return plans


def assert_budget_parity(plans: Mapping[str, Schedule],
                         actual: Mapping[str, tuple[Budget, Budget]] | None = None) -> tuple[Budget, Budget]:
    """Fail unless all five arms match each phase on sampled tokens, C1 calls and optimizer tokens."""
    if set(plans) != set(ARMS) or (actual is not None and set(actual) != set(ARMS)):
        raise ValueError("budget parity requires all five H-019 arms")
    required = plans["fixed"].budget
    for name, plan in plans.items():
        if plan.arm != name or plan.budget != required:
            raise ValueError(f"{name}: planned budget differs from fixed")
        if actual is not None and actual[name] != required:
            raise ValueError(f"{name}: realized budget differs from plan")
    return required
