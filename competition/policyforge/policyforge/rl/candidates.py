"""Saved candidate groups for offline GRPO (E4).

A group is K completions sampled for one policy version of one amendment. Its prompt is exactly
`compiler_prompt(version.compiler_view())`, the B1 eval prompt, and each completion's program is extracted with the
eval extractor and hashed. Groups are stored as JSONL and replayed unchanged in every reward arm.

Sampling goes through `CandidateSampler`, so the frozen-E1 backend (vLLM, Modal, HF) plugs in later; tests use fakes.
Only train and dev amendments may form groups: held-out material is never a training input, and the split is checked
before anything is rendered or sampled.

`version_view` uses `Scenario.version()` to render one policy version without the C2 pair search or oracle calls.

Stored `programs` are a convenience for inspection only. They must equal the extraction of `completions` when a
group is built or loaded, and the reward path re-extracts them from the completion text anyway.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.world.generator import VERSION as GENERATOR_VERSION
from policyforge.world.generator import Scenario, generate_scenarios
from policyforge.world.hard import VERSION as HARD_VERSION
from policyforge.world.hard import generate_hard
from policyforge.world.types import TRAINABLE_SPLITS, Amendment, PolicyVersion

FORMAT_VERSION = "e4-groups-v1"
VERSIONS = ("old", "new")


class CandidateSampler(Protocol):
    """Backend-agnostic sampler: K completions for one prompt, deterministic for a seed where the backend allows."""

    name: str

    def sample(self, prompt: str, k: int, seed: int) -> list[str]: ...


def program_hash(program: str | None) -> str | None:
    if program is None:
        return None
    return hashlib.sha256(program.encode("utf-8", errors="surrogatepass")).hexdigest()


def content_hash(prompt: str, completions: list[str]) -> str:
    """Hash of the exact prompt and ordered completions a reward vector belongs to."""
    payload = json.dumps([prompt, list(completions)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8", errors="surrogatepass")).hexdigest()


def check_trainable(scenario: Scenario | Amendment) -> None:
    split = scenario.split if isinstance(scenario, Amendment) else scenario.family.split
    if split not in TRAINABLE_SPLITS:
        raise ValueError(f"{scenario.id}: {split} amendments cannot form training groups")


def version_view(scenario: Scenario, version: str) -> PolicyVersion:
    """One version of `scenario.amendment()`, built from that version's rule only and without C2 pair search."""
    return scenario.version(version)


def group_prompt(scenario: Scenario, version: str) -> str:
    return compiler_prompt(version_view(scenario, version).compiler_view())


@dataclass
class CandidateGroup:
    group_id: str
    amendment_id: str
    version: str                  # "old" or "new": which policy version the prompt shows
    edit_kind: str
    family: str
    style: str                    # prose style used to regenerate the scenario
    prompt: str
    completions: list[str]
    programs: list[str | None]
    program_hashes: list[str | None]
    sampler: str = ""
    seed: int = 0
    generator_version: str = GENERATOR_VERSION
    format_version: str = FORMAT_VERSION
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.version not in VERSIONS:
            raise ValueError(f"{self.group_id}: version must be old or new")
        if not (len(self.completions) == len(self.programs) == len(self.program_hashes)):
            raise ValueError(f"{self.group_id}: completions, programs and hashes must align")
        if any(program_hash(p) != h for p, h in zip(self.programs, self.program_hashes)):
            raise ValueError(f"{self.group_id}: program hash mismatch")
        if self.programs != self.extracted_programs():
            raise ValueError(f"{self.group_id}: stored programs differ from the completions' extraction")

    def extracted_programs(self) -> list[str | None]:
        return [extract_program(text) for text in self.completions]

    def content_hash(self) -> str:
        return content_hash(self.prompt, self.completions)

    @property
    def k(self) -> int:
        return len(self.completions)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CandidateGroup":
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported group format {data.get('format_version')!r}")
        return cls(**data)


def make_group(scenario: Scenario, version: str, completions: list[str], *, sampler: str = "", seed: int = 0,
               meta: dict | None = None) -> CandidateGroup:
    """Wrap completions for one version; extraction and hashing match the B1 eval path."""
    check_trainable(scenario)
    programs = [extract_program(text) for text in completions]
    return CandidateGroup(
        group_id=f"{scenario.id}#{version}", amendment_id=scenario.id, version=version,
        edit_kind=scenario.edit_kind, family=scenario.family.name, style=scenario.style,
        prompt=group_prompt(scenario, version), completions=list(completions), programs=programs,
        program_hashes=[program_hash(p) for p in programs], sampler=sampler, seed=seed,
        generator_version=scenario.id.split("/", 1)[0], meta=dict(meta or {}),
    )


def sample_group(scenario: Scenario, version: str, sampler: CandidateSampler, k: int, seed: int) -> CandidateGroup:
    check_trainable(scenario)  # before rendering: held-out prose never reaches a sampler
    prompt = group_prompt(scenario, version)
    completions = sampler.sample(prompt, k, seed)
    if len(completions) != k:
        raise ValueError(f"sampler returned {len(completions)} completions, expected {k}")
    return make_group(scenario, version, completions, sampler=sampler.name, seed=seed)


def check_scenario(group: CandidateGroup, scenario: Scenario) -> Scenario:
    """Refuse a scenario that is not the one the group was built from, or whose eval prompt differs."""
    check_trainable(scenario)
    if (scenario.id, scenario.edit_kind, scenario.family.name, scenario.style) != (
            group.amendment_id, group.edit_kind, group.family, group.style):
        raise ValueError(f"{group.group_id}: scenario {scenario.id} does not match the group")
    if group.group_id != f"{scenario.id}#{group.version}":
        raise ValueError(f"{group.group_id}: group id does not match amendment and version")
    if group_prompt(scenario, group.version) != group.prompt:
        raise ValueError(f"{group.group_id}: stored prompt differs from the eval prompt")
    return scenario


def resolve_scenario(group: CandidateGroup) -> Scenario:
    """Regenerate the scenario from its id (`<generator>/<split>/<seed>/<index>`) and check the prompt is unchanged."""
    generator, split, seed, index = group.amendment_id.rsplit("/", 3)
    if group.generator_version != generator or generator not in (GENERATOR_VERSION, HARD_VERSION):
        raise ValueError(f"{group.group_id}: unsupported or inconsistent generator {generator}")
    if split not in TRAINABLE_SPLITS:
        raise ValueError(f"{group.group_id}: {split} amendments cannot form training groups")
    if generator == HARD_VERSION and split != "train":
        raise ValueError(f"{group.group_id}: hard training groups require the train split")
    count, seed = int(index) + 1, int(seed)
    candidates = (generate_hard(count, seed, split=split) if generator == HARD_VERSION
                  else generate_scenarios(split, count, seed, style=group.style))
    scenario = None
    for scenario in candidates:
        pass
    if scenario is None or scenario.id != group.amendment_id:
        raise ValueError(f"{group.group_id}: cannot regenerate {group.amendment_id}")
    return check_scenario(group, scenario)


def save_groups(path: Path, groups: Iterable[CandidateGroup]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for group in groups:
            handle.write(json.dumps(group.to_dict(), ensure_ascii=False) + "\n")


def load_groups(path: Path) -> Iterator[CandidateGroup]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield CandidateGroup.from_dict(json.loads(line))
