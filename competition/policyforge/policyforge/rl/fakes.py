"""Fake candidate completions built from a scenario's rule trees, for tests and throughput measurement.

Kinds: `correct` (the version's reference), `overgeneraliser` (moves the edited threshold one step past the
amendment, so it is wrong only just beyond the edit), `wrong_threshold` (the other version's rule, i.e. an
old-answer error), `invalid_import` (fails static validation) and `no_code` (nothing to extract).
"""

from __future__ import annotations

from dataclasses import replace
from random import Random

from policyforge.world.generator import Scenario
from policyforge.world.tree import RuleTree

from .candidates import CandidateGroup, make_group

KINDS = ("correct", "overgeneraliser", "wrong_threshold", "invalid_import", "no_code")
THRESHOLD_EDITS = ("relax", "tighten")


def _fence(source: str) -> str:
    return f"Clauses: standard threshold, exception, preferred category.\n```python\n{source}```\n"


def overgeneralised_tree(scenario: Scenario) -> RuleTree:
    if scenario.edit_kind not in THRESHOLD_EDITS:
        raise ValueError("overgeneraliser fakes need a relax or tighten edit")
    branches = list(scenario.new.branches)
    index = next(i for i, (old, new) in enumerate(zip(scenario.old.branches, branches))
                 if old.tests != new.tests)
    standard = branches[index]
    old_test = scenario.old.branches[index].tests[0]
    new_test = standard.tests[0]
    step = 1 if new_test.value > old_test.value else -1
    branches[index] = replace(standard, tests=(replace(new_test, value=new_test.value + step), *standard.tests[1:]))
    return replace(scenario.new, branches=tuple(branches))


def fake_completion(scenario: Scenario, version: str, kind: str) -> str:
    current, other = (scenario.new, scenario.old) if version == "new" else (scenario.old, scenario.new)
    if kind == "correct":
        return _fence(current.source())
    if kind == "overgeneraliser":
        if version != "new":
            raise ValueError("overgeneraliser fakes are defined for the amended version")
        return _fence(overgeneralised_tree(scenario).source())
    if kind == "wrong_threshold":
        return _fence(other.source())
    if kind == "invalid_import":
        return _fence("import os\ndef decide(case):\n    return 0\n")
    if kind == "no_code":
        return "I would allow it."
    raise ValueError(f"unknown fake kind {kind!r}")


def fake_group(scenario: Scenario, version: str = "new", kinds=KINDS) -> CandidateGroup:
    return make_group(scenario, version, [fake_completion(scenario, version, k) for k in kinds],
                      sampler="fake", meta={"kinds": list(kinds)})


class FakeSampler:
    """CandidateSampler returning shuffled fake completions for the scenario that produced the prompt."""

    name = "fake-sampler"

    def __init__(self, scenario: Scenario, version: str, kinds=KINDS):
        self.completions = [fake_completion(scenario, version, k) for k in kinds]

    def sample(self, prompt: str, k: int, seed: int) -> list[str]:
        rng = Random(seed)
        return [rng.choice(self.completions) for _ in range(k)]
