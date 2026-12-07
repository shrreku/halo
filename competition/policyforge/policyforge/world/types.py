"""Shared data contract for amendments, policy versions and B1 case pairs.

Everything that crosses a lane boundary (world generator, screen fixtures, B1 scorer, eval command,
training-data builders) uses these types. Serialise with `to_dict` / `from_dict`; JSONL rows are dicts.

A compiler sees the policy text, public fields and admissible output vocabulary via `compiler_view`.
It never sees cases, ground-truth answers, the reference program or the other version.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

EDIT_KINDS = ("relax", "tighten", "override", "boundary", "exception", "rewrite")
SCREEN_V2_SPLIT = "screen-v2"
SPLITS = ("train", "dev", "dev-hard", "screen", SCREEN_V2_SPLIT, "heldout")
TRAINABLE_SPLITS = ("train", "dev")


def check_training_split(split: str) -> None:
    """Fail before rendering, sampling, or writing training/rewrite material."""
    if split not in TRAINABLE_SPLITS:
        raise ValueError(f"{split}: amendments cannot be used for training or rewriting")


@dataclass
class Field:
    """One public case field. `type` is int, float, str, bool or enum (then `values` lists the options)."""
    name: str
    type: str
    description: str
    values: list | None = None
    unit: str | None = None


@dataclass
class PolicyVersion:
    text: str                  # the English policy the compiler reads
    schema: list[Field]        # public fields a case may carry
    outputs: list              # admissible decisions, e.g. ["allow", "deny", "escalate"]
    reference: str             # canonical decide(case) source; never shown to a compiler

    def compiler_view(self) -> dict:
        return {"policy": self.text, "fields": [asdict(f) for f in self.schema], "outputs": list(self.outputs)}


@dataclass
class CasePair:
    """A case whose correct outcome changes between versions, and a comparable case whose outcome does not."""
    changed: dict
    unchanged: dict
    stratum: str = "ordinary"  # e.g. boundary, exception, scope, priority, coverage


@dataclass
class Amendment:
    id: str
    family: str
    edit_kind: str
    old: PolicyVersion
    new: PolicyVersion
    split: str
    lineage: str = ""          # paraphrase/template lineage; a lineage never spans two splits
    pairs: list[CasePair] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Amendment":
        def version(v: dict) -> PolicyVersion:
            return PolicyVersion(text=v["text"], schema=[Field(**f) for f in v["schema"]], outputs=v["outputs"],
                                 reference=v["reference"])
        return cls(id=data["id"], family=data["family"], edit_kind=data["edit_kind"], old=version(data["old"]),
                   new=version(data["new"]), split=data["split"], lineage=data.get("lineage", ""),
                   pairs=[CasePair(**p) for p in data.get("pairs", [])], note=data.get("note", ""))
