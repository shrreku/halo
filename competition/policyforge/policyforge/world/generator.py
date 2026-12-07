"""Generate authored policies and oracle-labeled pairs deterministically.

Each scored amendment has explicit witnesses for its edit and additional
controls for rule priority, numeric edges and ordinary comparisons.

Policies are rendered as natural operator prose by default (`natural.py`); the
controlled-English templates (`prose.py`) remain available with style="controlled".
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import nsmallest
from itertools import cycle, product
from random import Random

from .families import FAMILIES, Family
from .natural import LEXICON_VARIANTS, RENDERERS, choose_fillers, render_natural
from .prose import TEMPLATES, render_policy
from .tree import AnyOf, Branch, Case, Fee, Output, RuleTree, Test
from .types import EDIT_KINDS, Amendment, CasePair, PolicyVersion

GENERATOR_SPLITS = ("train", "dev", "heldout")
VERSION = "c2-v6"
# Prose revisions retain the same seeded rule trees, cases and edit witnesses.
_SCENARIO_SEED_VERSION = "c2-v5"
STYLES = ("natural", "controlled")
# Renderer draws are taken modulo the lineage count of the chosen style (3 natural, 2 controlled).
_RENDERER_DRAWS = 6
# At most 17 witness pairs across the authored families and parameter grid.
PAIRS_PER_AMENDMENT = 17
_SEED_NAMESPACE = {"train": "train", "dev": "dev", "heldout": "sealed-heldout"}


def _trees(family: Family, kind: str, limit: int, inclusive: bool, delta: int, floor: int
           ) -> tuple[RuleTree, RuleTree, tuple[int, ...]]:
    upper = family.direction == "upper"
    direction = "<" if upper else ">"
    limit *= family.scale
    delta *= family.scale
    threshold = Test(family.metric, direction + ("=" if inclusive else ""), limit)
    normal, fallback, preferred, flagged = family.outcomes
    category = Test(family.category, "==", family.values[-1])
    flag = Test(family.flag, "==", True)
    base_checks, category_checks, flag_checks = (), (category,), (flag,)
    if family.shape == "threshold" and family.split == "dev":
        category_checks += (Test(family.metric, ">", 0),)
    elif family.shape == "threshold" and family.split == "heldout":
        opening = Test(family.metric, ">=", floor)
        base_checks = (opening,)
        category_checks = (Test(family.category, "in", family.values[1:]), opening)
        flag_checks += (Test(family.metric, "<", family.center + 8),)

    tail = ()
    if family.shape == "bands":
        tail = (Branch((Test(family.metric, "<=", family.center + 10),), "review"),)
    elif family.shape == "scoped":
        flag_checks = (category, flag)
        alternate = Test(family.metric, ">=", family.center - 8)
        # The conditions overlap, and each can still win in either priority order.
        no_flag = replace(flag, value=False)
        category_checks = (category, AnyOf((no_flag, alternate)))
    elif family.shape == "additive":
        flag_checks = (category, flag)
        category_checks = (category, Test(family.metric, ">=", family.center + 8))
        normal, fallback, preferred, flagged = family.fees()

    exception = Branch(flag_checks, flagged)
    privilege = Branch(category_checks, preferred)
    standard = Branch((threshold, *base_checks), normal)
    old = RuleTree((exception, privilege, standard, *tail), fallback)
    new_threshold = threshold
    if kind in ("relax", "tighten"):
        shift = delta if upper == (kind == "relax") else -delta
        new_threshold = replace(threshold, value=limit + shift)
    elif kind == "boundary":
        new_threshold = replace(threshold, op=direction if inclusive else direction + "=")
    elif kind == "override":
        return old, RuleTree((privilege, exception, standard, *tail), fallback), (limit,)
    elif kind == "exception":
        return old, RuleTree((privilege, standard, *tail), fallback), (limit,)
    new = RuleTree((exception, privilege, replace(standard, tests=(new_threshold, *base_checks)), *tail), fallback)
    limits = (limit,) if new_threshold.value == limit else (limit, new_threshold.value)
    return old, new, limits


def _fee_has_effect(fee: Fee, cases: list[Case]) -> bool:
    surcharge, extra = fee.surcharge
    protected, retained = fee.protected
    for test, amount in (fee.surcharge, fee.protected):
        if 0 < amount == fee.discount and all(test.matches(case) for case in cases):
            return False

    # Check both the adjustments themselves and the result after caps and floors.
    baseline = min(fee.cap, max(fee.floor, fee.base))
    has_net_adjustment = any(
        extra * surcharge.matches(case) + retained * protected.matches(case) != fee.discount
        for case in cases
    )
    return has_net_adjustment and any(fee.evaluate(case) != baseline for case in cases)


@lru_cache(maxsize=4096)
def _valid_scenario(family: Family, kind: str, old: RuleTree, new: RuleTree) -> bool:
    cases = tuple(family.cases())
    for tree in dict.fromkeys((old, new)):
        decisions = [branch.output for branch in tree.branches] + [tree.fallback]
        reached = [[] for _ in decisions]
        for case in cases:
            reached[tree.branch_index(case)].append(case)
        if any(not matched for matched in reached):
            return False
        if any(isinstance(decision, Fee) and not _fee_has_effect(decision, matched)
               for decision, matched in zip(decisions, reached)):
            return False
    if kind == "rewrite":
        return old == new or all(old.decide(case) == new.decide(case) for case in cases)
    return any(old.decide(case) != new.decide(case) for case in cases)


def _case_coverage(trees: tuple[RuleTree, RuleTree], case: Case) -> set[tuple]:
    """Describe the priority and individual condition checks a case can distinguish."""
    coverage = set()
    for version, tree in enumerate(trees):
        checks = [tuple(test.matches(case) for test in branch.tests) for branch in tree.branches]
        active = tuple(index for index, matches in enumerate(checks) if all(matches))
        output = tree.branches[active[0]].output if active else tree.fallback
        if isinstance(output, Fee):
            coverage.add((version, "fee", active, case[output.surcharge[0].field],
                          case[output.protected[0].field]))
        if any(tree.branches[index].output != tree.fallback for index in active):
            coverage.add((version, "priority", active))

        # A preceding match masks this branch. Other conditions in the same branch
        # must hold before changing an individual check can affect the decision.
        for index, (branch, matches) in enumerate(zip(tree.branches, checks)):
            if active and active[0] < index:
                break
            later_output = next((tree.branches[i].output for i in active if i > index), tree.fallback)
            branch_result = branch.output.evaluate(case) if isinstance(branch.output, Fee) else branch.output
            later_result = later_output.evaluate(case) if isinstance(later_output, Fee) else later_output
            if branch_result == later_result:
                continue
            for check, test in enumerate(branch.tests):
                if not all(matches[:check] + matches[check + 1:]):
                    continue
                leaves = test.tests if isinstance(test, AnyOf) else (test,)
                if isinstance(test, AnyOf):
                    coverage.add((version, index, check, tuple(leaf.matches(case) for leaf in leaves)))
                for leaf_index, leaf in enumerate(leaves):
                    if leaf.op in ("<", "<=", ">", ">="):
                        distance = case[leaf.field] - leaf.value
                        if abs(distance) <= 1:
                            coverage.add((version, index, check, leaf_index, distance))
                    elif not leaf.matches(case) and type(leaf.value) is not bool:
                        coverage.add((version, index, check, leaf_index, "other category"))
    return coverage


@dataclass(frozen=True)
class Scenario:
    """An in-memory scenario. Only Amendment is written to JSONL."""

    id: str
    family: Family
    edit_kind: str
    old: RuleTree
    new: RuleTree
    thresholds: tuple[int, ...]
    outputs: tuple[Output, ...]
    phrasing: int
    style: str = "natural"
    filler: int = 0
    lexicon: int = 0

    def lexicon_for(self, version_index: int) -> int:
        return (self.lexicon + (self.edit_kind == "rewrite" and version_index == 1)) % LEXICON_VARIANTS

    def _pairs(self, *, count_coverage: Callable[[int], None] | None = None,
               pair_count: int = PAIRS_PER_AMENDMENT) -> list[CasePair]:
        if self.edit_kind == "rewrite":
            return []

        family = self.family
        cases = list(family.cases())
        changed_ids = {index for index, case in enumerate(cases)
                       if self.old.decide(case) != self.new.decide(case)}
        changed = [case for index, case in enumerate(cases) if index in changed_ids]
        stable = [case for index, case in enumerate(cases) if index not in changed_ids]
        pairs = self._edit_pairs(changed, stable)
        covered_cases = [case for pair in pairs for case in (pair.changed, pair.unchanged)]

        # Keep at least one case for each effective priority profile and numeric edge.
        # A witness can cover several profiles across the two policy versions.
        trees = (self.old, self.new)
        coverage = [_case_coverage(trees, case) for case in cases]
        if count_coverage is not None:
            count_coverage(len(trees) * len(cases))
        case_indices = {frozenset(case.items()): index for index, case in enumerate(cases)}
        remaining = set().union(*coverage)

        def credit(case: Case) -> None:
            remaining.difference_update(coverage[case_indices[frozenset(case.items())]])

        for case in covered_cases:
            credit(case)
        while remaining:
            index = max(range(len(cases)), key=lambda i: len(coverage[i] & remaining))
            case = cases[index]
            credit(case)
            choices = stable if index in changed_ids else changed
            other = min(choices, key=lambda candidate: (
                -len(coverage[case_indices[frozenset(candidate.items())]] & remaining),
                self._distance(case, candidate),
            ))
            credit(other)
            if index in changed_ids:
                pairs.append(CasePair(case, other, "coverage"))
            else:
                pairs.append(CasePair(other, case, "coverage"))

        spare_pairs = pair_count - len(pairs)
        if spare_pairs > 0:
            used_controls = {frozenset(pair.unchanged.items()) for pair in pairs}
            comparisons = (CasePair(self._nearest(control, changed), control)
                           for control in stable if frozenset(control.items()) not in used_controls)
            pairs.extend(nsmallest(spare_pairs, comparisons,
                                   key=lambda p: self._distance(p.changed, p.unchanged)))
        if len(pairs) != pair_count:
            raise ValueError(f"{self.id} needs {len(pairs)} pairs, expected {pair_count}")
        return pairs

    def _edit_pairs(self, changed: list[Case], stable: list[Case]) -> list[CasePair]:
        family = self.family
        if family.shape != "threshold":
            return self._expanded_edit_pairs(changed, stable)
        if self.edit_kind in ("exception", "override"):
            preferred = self.old.branches[1]
            pairs = []
            for in_preferred in (False, True):
                matches = [case for case in changed
                           if all(test.matches(case) for test in preferred.tests) == in_preferred]
                if matches:
                    case = min(matches, key=lambda c: abs(c[family.metric] - self.thresholds[0]))
                    control = {**case, family.flag: False}
                    pairs.append(CasePair(case, control, "exception"))
            if self.edit_kind == "override":
                case = pairs[0].changed
                control = {**case, family.category: family.values[0]}
                pairs.append(CasePair(case, control, "flagged"))
            return pairs

        stable_by_facts = {frozenset(case.items()) for case in stable}
        boundaries = {}
        for case in changed:
            value = case[family.metric]
            for step in (-1, 1):
                control = {**case, family.metric: value + step}
                if frozenset(control.items()) not in stable_by_facts:
                    continue
                for threshold in self.thresholds:
                    if abs(value - threshold) <= 1 and abs(value + step - threshold) <= 1:
                        side = step if self.edit_kind == "boundary" else 0
                        boundaries.setdefault((threshold, side), CasePair(case, control, "boundary"))
        if len(boundaries) != 2:
            raise ValueError(f"{self.id} has incomplete numeric boundaries")

        # Hold the metric fixed within the edit band, changing one priority fact.
        case = changed[0]
        return [
            *boundaries.values(),
            CasePair(case, {**case, family.flag: True}, "flagged"),
            CasePair(case, {**case, family.category: family.values[-1]}, "preferred"),
        ]

    def _expanded_edit_pairs(self, changed: list[Case], stable: list[Case]) -> list[CasePair]:
        family = self.family
        stable_facts = {frozenset(case.items()) for case in stable}
        pairs = {}
        numeric = self.edit_kind in ("relax", "tighten", "boundary")
        for case in changed:
            value = case[family.metric]
            controls = []
            if numeric:
                for step in (-1, 1):
                    for limit in self.thresholds:
                        if abs(value - limit) <= 1 and abs(value + step - limit) <= 1:
                            controls.append((("boundary", limit, step), {**case, family.metric: value + step}))
            for category in family.values:
                if case[family.category] != category:
                    controls.append((("scope", category), {**case, family.category: category}))
            controls.append((("priority" if numeric else "exception",), {**case, family.flag: not case[family.flag]}))
            for key, control in controls:
                if frozenset(control.items()) in stable_facts:
                    pairs.setdefault(key, CasePair(case, control, key[0]))
        return list(pairs.values())

    def _distance(self, case: Case, other: Case) -> tuple[int, int]:
        return (sum(case[key] != other[key] for key in case),
                abs(case[self.family.metric] - other[self.family.metric]))

    def _nearest(self, case: Case, choices: list[Case]) -> Case:
        return min(choices, key=lambda other: self._distance(case, other))

    def _renderer_index(self, version_index: int, count: int) -> int:
        # A rewrite switches to a different renderer of the same split.
        advance = self.edit_kind == "rewrite" and version_index == 1
        return (self.phrasing + advance) % count

    def version(self, version: str) -> PolicyVersion:
        """Render one version without searching for pairs or evaluating either rule."""
        if version not in ("old", "new"):
            raise ValueError("version must be old or new")
        version_index = int(version == "new")
        tree = self.new if version_index else self.old
        family = self.family
        if self.style == "natural":
            index = self._renderer_index(version_index, len(RENDERERS[family.split]))
            fillers = choose_fillers(family, self.filler)
            text = render_natural(family, tree, index, fillers, self.lexicon_for(version_index))
        else:
            index = self._renderer_index(version_index, len(TEMPLATES[family.split]))
            text = render_policy(family, tree, index)
        return PolicyVersion(text, family.schema(), list(self.outputs), tree.source())

    def amendment(self) -> Amendment:
        family = self.family
        if self.style == "natural":
            names = [renderer.name for renderer in RENDERERS[family.split]]
        else:
            names = [str(index) for index in range(len(TEMPLATES[family.split]))]

        old_index = self._renderer_index(0, len(names))
        new_index = self._renderer_index(1, len(names))
        used = names[old_index] if new_index == old_index else f"{names[old_index]}>{names[new_index]}"
        lineage = f"{VERSION}/{family.split}/{family.name}/{self.style}/{used}"
        return Amendment(self.id, family.name, self.edit_kind, self.version("old"),
                         self.version("new"), family.split, lineage, self._pairs())


def generate_scenarios(split: str, n: int, seed: int, *, allow_heldout: bool = False,
                       style: str = "natural") -> Iterator[Scenario]:
    """Shuffle family/edit sweeps. Held-out draws from a separately shuffled parameter grid."""
    if split == "dev-hard":
        from .hard import generate_hard

        if n < 0 or style != "natural":
            raise ValueError("dev-hard requires a nonnegative count and natural prose")
        yield from generate_hard(n, seed)
        return
    if split not in GENERATOR_SPLITS:
        raise ValueError(f"unknown generator split: {split}")
    if split == "heldout" and not allow_heldout:
        raise ValueError("heldout generation requires allow_heldout=True")
    if n < 0:
        raise ValueError("n must be nonnegative")
    if style not in STYLES:
        raise ValueError(f"unknown prose style: {style}")
    rng = Random(f"{_SCENARIO_SEED_VERSION}/{_SEED_NAMESPACE[split]}/{seed}")
    families = [family for family in FAMILIES if family.split == split]
    schedule = list(product(families, EDIT_KINDS))
    outputs = {family: tuple(family.admissible_outputs()) for family in families}
    if split == "heldout":
        grid = list(product(range(-3, 4), (False, True), (4, 5, 6), (2, 3), range(_RENDERER_DRAWS)))
        rng.shuffle(grid)
        heldout_parameters = cycle(grid)
    for index in range(n):
        if index % len(schedule) == 0:
            rng.shuffle(schedule)
        family, kind = schedule[index % len(schedule)]
        for _ in range(32):
            if split == "heldout":
                offset, inclusive, delta, floor, phrasing = next(heldout_parameters)
            else:
                offset, inclusive, delta, floor, phrasing = (
                    rng.randint(-3, 3), rng.choice((False, True)), rng.randint(4, 6), 0, rng.randrange(_RENDERER_DRAWS)
                )
            old, new, thresholds = _trees(family, kind, family.center + offset, inclusive, delta, floor)
            if _valid_scenario(family, kind, old, new):
                break
        else:
            raise ValueError(f"could not generate a reachable, effective {kind} policy for {family.name}")
        filler = rng.randrange(_RENDERER_DRAWS * 3)
        yield Scenario(f"{VERSION}/{split}/{seed}/{index}", family, kind, old, new, thresholds, outputs[family],
                       phrasing, style, filler, rng.randrange(LEXICON_VARIANTS))


def generate(split: str, n: int, seed: int, *, allow_heldout: bool = False,
             style: str = "natural") -> Iterator[Amendment]:
    """Yield serializable amendments. Held-out material requires explicit opt-in."""
    for scenario in generate_scenarios(split, n, seed, allow_heldout=allow_heldout, style=style):
        yield scenario.amendment()
