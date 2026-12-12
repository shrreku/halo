"""Catalogue, progressive and recurring-window policies on disjoint train and dev families."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import cycle, product
from random import Random

from .families import FAMILIES, Family
from .generator import Scenario
from .hard_templates import CycleFee, ProgressiveFee
from .tree import AnyOf, Branch, Case, Fee, RuleTree, Test
from .types import Amendment, CasePair, Field, PolicyVersion

SPLIT = "dev-hard"
VERSION = "c2d-v3"
PAIRS = 40
TEMPLATES = ("fee-catalog", "progressive", "cycle-window")
_MANUAL = "manual_processing"
# The stored field keeps the original name only when its stored unit is unchanged.
_UNITS = {
    "refund": ("days_since_delivery", "days", "weeks", 7),
    "class_cancellation": ("notice_hours", "hours", "days", 24),
    "booking_change": ("hours_to_arrival", "hours", "days", 24),
    "shipping": ("order_value_cents", "cents", "dollars", 100),
    "cold_storage": ("pallet_count", "pallets", "groups of 10 pallets", 10),
    "equipment_service": ("notice_hours", "hours", "days", 24),
    "courier": ("distance_meters", "meters", "kilometers", 1000),
    "archive": ("requested_pages", "pages", "groups of 10 pages", 10),
}
_TRAIN_UNITS = {
    "kg": ("groups of 5 kg", 5),
    "USD": ("groups of 10 dollars", 10),
    "hours": ("days", 24),
    "months": ("years", 12),
    "GB": ("groups of 10 GB", 10),
    "days": ("weeks", 7),
    "cents": ("dollars", 100),
    "people": ("groups of 10 people", 10),
}
_SCHEDULES = ("Recovery", "Special contract", "First band", "Second band", "Standard")
_OPERATIONS = (
    "For the weekly operations report, log a case in every category that applies. That report can list "
    "several categories for one case. Billing selects a single schedule.",
    "The intake guide asks staff to confirm the recorded exception flag before submitting a case. "
    "Use the submitted facts for billing. Weekly reports aggregate fee totals by customer category.",
    "When an invoice is disputed, keep the original category and flag in the audit record. The audit "
    "team tracks manual processing separately. Calculate the billed amount under the procedure below.",
)


@dataclass(frozen=True)
class HardFamily(Family):
    def cases(self) -> Iterator[Case]:
        for case in super().cases():
            for manual in (False, True):
                yield {**case, _MANUAL: manual}

    def schema(self) -> list[Field]:
        return [*super().schema(), Field(_MANUAL, "bool", "A manual processing step was required.")]


@dataclass(frozen=True)
class HardScenario(Scenario):
    schedule_order: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    priority_cutoffs: tuple[int, int] = (0, 0)

    def version(self, version: str) -> PolicyVersion:
        if version not in ("old", "new"):
            raise ValueError("version must be old or new")
        index = int(version == "new")
        tree = (self.old, self.new)[index]
        return PolicyVersion(self._text(tree, self.schedule_order[index]), self.family.schema(),
                             list(self.outputs), tree.source())

    def _text(self, tree: RuleTree, order: tuple[str, ...]) -> str:
        family = self.family
        metric, category = family.metric, family.category

        def clause(test: Test | AnyOf) -> str:
            if isinstance(test, AnyOf):
                return "at least one of (" + ") or (".join(clause(leaf) for leaf in test.tests) + ")"
            if test.field == metric:
                relation = {"<": "is below", "<=": "is at most", ">=": "is at least"}[test.op]
                assert isinstance(test.value, int) and test.value % family.scale == 0
                return f"the measurement {relation} {test.value // family.scale} {family.policy_unit}"
            if type(test.value) is bool:
                return f"`{test.field}` is {str(test.value).lower()}"
            return f"`{test.field}` is {test.value!r}"

        # Conditional priority duplicates eligible schedule branches ahead of the regular list.
        priority_count = 2 if "Recovery" in order else 0
        regular = tree.branches[priority_count:]
        criteria = {
            name: " and ".join(clause(test) for test in branch.tests)
            for name, branch in zip(order, regular, strict=True)
        }
        fees = {name: branch.output for name, branch in zip(order, regular, strict=True)}
        fees["Standard"] = tree.fallback
        # Display schedules in a stable catalog order, with billing precedence stated separately.
        lines = [
            f"{family.title} | Billing schedule",
            _OPERATIONS[self.filler],
            f"Use `{metric}` as the measurement. One policy unit ({family.policy_unit}) equals "
            f"{family.scale} stored {family.unit}. Compare the exact measurement without rounding.",
            "Schedule eligibility:",
        ]
        for name in _SCHEDULES[:-1]:
            if name in criteria:
                lines.append(f"- {name} applies if {criteria[name]}.")
        if priority_count:
            lower, upper = self.priority_cutoffs
            lines.extend([
                "When both Recovery and Special contract qualify, apply the following exceptions "
                "to the priority list:",
                f"- Prefer Recovery if `{_MANUAL}` is true and the measurement is below "
                f"{lower} {family.policy_unit}.",
                f"- Prefer Special contract if `{_MANUAL}` is false and the measurement is above "
                f"{upper} {family.policy_unit}.",
            ])
        selection = "In all other cases select" if priority_count else "Select"
        lines.extend([
            f"{selection} the first eligible schedule in this priority list: " + ", ".join(order)
            + ". If none qualifies, select Standard.",
            "Calculate the fee in billing units using only the selected schedule. For each schedule, "
            "start with its base and apply its conditional charge, then subtract its credit. "
            "Bound that subtotal to its stated minimum and maximum. Apply the final conditional charge "
            "after bounding the subtotal, even if this takes the fee above the maximum.",
        ])
        for name in _SCHEDULES:
            if name in fees:
                fee = fees[name]
                assert isinstance(fee, Fee)
                surcharge, extra = fee.surcharge
                protected, retained = fee.protected
                lines.append(
                    f"- {name}: base {fee.base}; add {extra} if {clause(surcharge)}; credit {fee.discount}; "
                    f"minimum {fee.floor}, maximum {fee.cap}; finally add {retained} if {clause(protected)}."
                )
        lines.append("Return the resulting total fee.")
        return "\n".join(lines)

    def amendment(self) -> Amendment:
        split = self.family.split
        return Amendment(self.id, self.family.name, self.edit_kind, self.version("old"), self.version("new"),
                         split, f"{VERSION}/{split}/{self.family.name}/fee-catalog", self._pairs())

    def _pairs(self, *, count_coverage: Callable[[int], None] | None = None,
               pair_count: int = PAIRS) -> list[CasePair]:
        return super()._pairs(count_coverage=count_coverage, pair_count=pair_count)


@dataclass(frozen=True)
class CycleFamily(HardFamily):
    period: int = 0

    def cases(self) -> Iterator[Case]:
        durations = (1, 2, 3, self.period - 1, self.period, self.period + 2, 2 * self.period + 1)
        for day, duration, category, flagged, manual in product(
            range(-self.period, 2 * self.period), durations, self.values, (False, True), (False, True)
        ):
            yield {self.metric: day, "service_days": duration, self.category: category,
                   self.flag: flagged, _MANUAL: manual}

    def schema(self) -> list[Field]:
        return [*super().schema(), Field("service_days", "int", "Positive number of consecutive service days.",
                                       unit="days")]


@dataclass(frozen=True)
class FormulaScenario(Scenario):
    template: str = ""

    def version(self, version: str) -> PolicyVersion:
        if version not in ("old", "new"):
            raise ValueError("version must be old or new")
        tree = self.old if version == "old" else self.new
        fee = tree.fallback
        assert isinstance(fee, (ProgressiveFee, CycleFee))
        return PolicyVersion(fee.text(self.family.title, self.family.unit), self.family.schema(),
                             list(self.outputs), tree.source())

    def amendment(self) -> Amendment:
        split = self.family.split
        return Amendment(self.id, self.family.name, self.edit_kind, self.version("old"), self.version("new"),
                         split, f"{VERSION}/{split}/{self.family.name}/{self.template}", self._pairs())

    def _pairs(self, *, count_coverage: Callable[[int], None] | None = None,
               pair_count: int = PAIRS) -> list[CasePair]:
        # Cover the flag/category/processing combinations and both short and
        # multi-cycle requests. Balance the changed and stable pools independently.
        family = self.family
        pools = (defaultdict(list), defaultdict(list))
        for case in family.cases():
            changed = self.old.decide(case) != self.new.decide(case)
            group = (case[family.category], case[family.flag], case[_MANUAL], case.get("service_days", 0))
            pools[changed][group].append(case)
        rng = Random(f"{self.id}/pairs")

        def witnesses(groups: dict) -> Iterator[Case]:
            if not groups:
                raise ValueError(f"{self.id} is missing changed or stable cases")
            batches = list(groups.values())
            rng.shuffle(batches)
            for batch in batches:
                rng.shuffle(batch)
            for index in cycle(range(max(map(len, batches)))):
                for batch in batches:
                    if index < len(batch):
                        yield batch[index]

        changed, stable = (witnesses(pool) for pool in pools[::-1])
        pairs = []
        seen = set()
        for _ in range(pair_count * 10):
            changed_case, stable_case = next(changed), next(stable)
            key = tuple(changed_case.values()), tuple(stable_case.values())
            if key in seen:
                continue
            seen.add(key)
            pairs.append(CasePair(changed_case, stable_case, self.template))
            if len(pairs) == pair_count:
                return pairs
        raise ValueError(f"{self.id} has fewer than {pair_count} unique pairs")


def _formula_scenario(rng: Random, family: HardFamily, template: str, variant: int,
                      scenario_id: str) -> FormulaScenario:
    category, premium, flag = family.category, family.values[-1], family.flag
    if template == "progressive":
        scale = family.scale
        rate = rng.randint(4, 9)
        old = ProgressiveFee(
            family.metric, category, premium, flag, _MANUAL, scale,
            (family.center // 2 + rng.randint(-2, 1)) * scale,
            rng.randint(2, 4) * scale + rng.randint(1, scale - 1),
            scale + rng.randint(1, scale - 1), rate * rng.randint(3, 5) + 1,
            rate, rng.randint(9, 15), rng.randint(4, 12), rate * 6 + rng.randint(3, 9),
        )
        if variant == 0:
            kind, new = "extend-relief", replace(old, relief=old.relief + scale)
        else:
            kind, new = "raise-credit", replace(old, credit=old.credit + rate)
    else:
        period = rng.choice((7, 8, 9, 10))
        family = CycleFamily(**{**vars(family), "metric": "submitted_day", "unit": "days", "scale": 1,
                                "description": "First service day, as a signed day number."}, period=period)
        lead = period - rng.randint(1, 2)
        ordinary_rate = rng.randint(5, 9)
        ordinary_days = rng.randint(4, 5)
        courtesy_days = rng.randint(3, 6) if variant == 0 else ordinary_days + 1
        old = CycleFee(
            category, premium, flag, _MANUAL, rng.randint(-3, 3), period, lead,
            ordinary_days, courtesy_days, lead + rng.randint(0, 2),
            ordinary_rate, rng.randint(2, 4), ordinary_rate * 3 + rng.randint(0, 4), rng.randint(2, 6),
        )
        if variant == 0:
            kind, new = "move-blackout", replace(old, blackout=old.blackout + 1)
        else:
            kind, new = "extend-courtesy", replace(old, courtesy_days=old.courtesy_days + 1)
    return FormulaScenario(scenario_id, family, kind, RuleTree((), old), RuleTree((), new),
                           (), ("number",), 0, template=template)


def generate_hard(n: int, seed: int, *, split: str = SPLIT) -> Iterator[Scenario]:
    if split not in (SPLIT, "train"):
        raise ValueError("hard policies require dev-hard or train")
    train = split == "train"
    source_split = "train" if train else "dev"
    namespace = "c2d-train" if train else VERSION
    rng = Random(f"{namespace}/{seed}")
    families = []
    for source in FAMILIES:
        if source.split != source_split:
            continue
        if train:
            metric, unit = source.metric, source.unit
            policy_unit, scale = _TRAIN_UNITS[unit]
        else:
            metric, unit, policy_unit, scale = _UNITS[source.name]
        families.append(HardFamily(**{
            **vars(source), "metric": metric, "unit": unit, "policy_unit": policy_unit,
            "scale": scale, "description": f"Exact recorded measurement in {unit}.",
            "split": split, "shape": "composed",
        }))
    schedule = list(product(families, TEMPLATES, (0, 1)))
    for index in range(n):
        if index % len(schedule) == 0:
            rng.shuffle(schedule)
        family, template, variant = schedule[index % len(schedule)]
        scenario_id = f"{VERSION}/{split}/{seed}/{index}"
        if template != "fee-catalog":
            yield _formula_scenario(rng, family, template, variant, scenario_id)
            continue
        kind = (rng.choice(("relax", "tighten", "boundary")) if variant == 0 else
                rng.choice(("override", "remove-recovery")))
        limit = family.center + rng.randrange(-3, 4)
        scale = family.scale
        threshold = Test(family.metric, rng.choice(("<", "<=")), limit * scale)
        start = Test(family.metric, ">=", (limit - 4) * scale)
        end = Test(family.metric, "<=", (limit + 5) * scale)
        pivot = Test(family.metric, "<", limit * scale)
        premium = Test(family.category, "==", family.values[-1])
        flag = Test(family.flag, "==", True)
        manual = Test(_MANUAL, "==", True)
        protected = Test(family.category, "==", family.values[0])
        factor = rng.randint(1, 3)
        off_flag = replace(flag, value=False)
        off_manual = replace(manual, value=False)
        fees = tuple(
            Fee(base * factor, (charge_if, extra * factor), credit * factor, floor * factor,
                cap * factor, (final_if, retained * factor))
            for base, charge_if, extra, credit, floor, cap, final_if, retained in (
                (8, manual, 13, 9, 2, 11, premium, 3),
                (21, flag, 9, 5, 5, 22, manual, 4),
                (11, manual, 17, 9, 3, 16, protected, 7),
                (25, flag, 14, 7, 6, 24, off_manual, 5),
                (25, off_flag, 12, 2, 8, 26, protected, 9),
            )
        )
        old_order = _SCHEDULES[:-1]
        recovery = Branch((premium, flag, end, AnyOf((off_manual, pivot))), fees[0])
        contract = Branch((premium, start, AnyOf((manual, flag))), fees[1])
        first = Branch((threshold,), fees[2])
        second = Branch((end,), fees[3])
        lower, upper = limit - 2, limit + 1
        priority = (
            replace(recovery, tests=(*recovery.tests, manual, Test(family.metric, "<", lower * scale))),
            replace(contract, tests=(*contract.tests, off_manual, Test(family.metric, ">", upper * scale))),
        )
        old = RuleTree((*priority, recovery, contract, first, second), fees[4])
        new_order = old_order
        new_threshold = threshold
        if kind == "override":
            new_order = (old_order[1], old_order[0], *old_order[2:])
            new = replace(old, branches=(*priority, contract, recovery, first, second))
        elif kind == "remove-recovery":
            new_order = old_order[1:]
            new = replace(old, branches=(contract, first, second))
        else:
            if kind == "boundary":
                new_threshold = replace(threshold, op="<" if threshold.op == "<=" else "<=")
            else:
                # Move by one policy unit within the fixed exception windows.
                new_threshold = replace(threshold, value=(limit + (1 if kind == "relax" else -1)) * scale)
            new = replace(old, branches=(*priority, recovery, contract,
                                         replace(first, tests=(new_threshold,)), second))
        outputs = ("number",)
        yield HardScenario(scenario_id, family, kind, old, new,
                           (threshold.value, new_threshold.value), outputs, 0,
                           filler=rng.randrange(len(_OPERATIONS)), schedule_order=(old_order, new_order),
                           priority_cutoffs=(lower, upper))
