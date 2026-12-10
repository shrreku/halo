"""Build the frozen fixture from original prose, witness tables and C1 programs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from policyforge.rules.sandbox import run_rule
from policyforge.world import Amendment, CasePair, Field, PolicyVersion
from policyforge.world.types import SCREEN_V2_SPLIT

BLIND_SEED = 20261207


def cases_with_labels(rows, fields, outputs):
    """Decode the hand-worked decision table, which does not call the program."""
    for *values, expected_old, expected_new in rows:
        case = dict(zip((field.name for field in fields), values, strict=True))
        for field, value in zip(fields, values, strict=True):
            if field.type == "enum":
                assert value in field.values, (field, value)
            else:
                assert type(value).__name__ == field.type, (field, value)
        for label in (expected_old, expected_new):
            assert type(label) is int if outputs == ["number"] else label in outputs
        yield case, expected_old, expected_new


def read_domain(path):
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    for number, spec in enumerate(document["policies"], 1):
        amendment_id = f"{SCREEN_V2_SPLIT}-{path.stem}-{number:02}"
        fields = [Field(**field) for field in spec["fields"]]
        outputs = spec.get("outputs", ["number"])
        versions = [PolicyVersion(spec["policy"].replace("@edit@", spec[f"{version}_clause"]),
                                  fields, outputs, spec["program"].replace("@edit@", spec[f"{version}_code"]))
                    for version in ("old", "new")]
        assert "@edit@" in spec["policy"] and "@edit@" in spec["program"], amendment_id
        assert all("@edit@" not in v.text and "@edit@" not in v.reference for v in versions), amendment_id

        witnesses = list(cases_with_labels(spec["witnesses"], fields, outputs))
        assert len({tuple(case.values()) for case, _, _ in witnesses}) == len(witnesses), amendment_id
        cases = [case for case, _, _ in witnesses]
        for label_index, version in enumerate(versions, 1):
            result = run_rule(version.reference, cases)
            assert result.ok and not any(result.case_errors), (amendment_id, result)
            for witness, actual in zip(witnesses, result.outputs, strict=True):
                expected = witness[label_index]
                assert (type(actual), actual) == (type(expected), expected), (amendment_id, witness, actual)

        changed = [case for case, old, new in witnesses if old != new]
        controls = [case for case, old, new in witnesses if old == new]
        pairs = [CasePair(a, b, stratum) for a, b, stratum in zip(changed, controls, spec["strata"], strict=True)]
        assert len(pairs) >= 8, amendment_id
        amendment = Amendment(amendment_id, path.stem, spec["edit_kind"], *versions, SCREEN_V2_SPLIT,
                              f"original-policy/{amendment_id}", pairs, spec["note"])
        metadata = {"id": amendment_id, "family": path.stem, "source": document["source"],
                    "structures": spec["structures"], "pair_count": len(pairs)}
        yield amendment, metadata, witnesses


def render():
    entries = [entry for path in sorted((ROOT / "domains").glob("*.toml")) for entry in read_domain(path)]
    data = "".join(json.dumps(amendment.to_dict(), ensure_ascii=False) + "\n"
                   for amendment, _, _ in entries)
    digest = hashlib.sha256(data.encode()).hexdigest()
    manifest = {
        "split": SCREEN_V2_SPLIT,
        "authorship": "Original fictional prose and manually authored case tables adapted from public agency policies.",
        "generated_with": ["fixtures/screen-v2/build_amendments.py"],
        "amendment_count": len(entries),
        "families": sorted({amendment.family for amendment, _, _ in entries}),
        "sha256": digest,
        "structures": dict(sorted(Counter(tag for _, meta, _ in entries for tag in meta["structures"]).items())),
        "pair_count": sum(len(amendment.pairs) for amendment, _, _ in entries),
        "verified_decisions": sum(2 * len(witnesses) for _, _, witnesses in entries),
        "items": [meta for _, meta, _ in entries],
    }
    return data, manifest, entries


def write_blind(path, entries, digest):
    """One changed case per amendment, balanced over standalone old/new versions."""
    rng = Random(BLIND_SEED)
    selection = [(entry, index % 2) for index, entry in enumerate(entries)]
    rng.shuffle(selection)
    items, answers = [], []
    for index, ((amendment, _, witnesses), version_index) in enumerate(selection, 1):
        item_id = f"b{index:02}"
        case, old, new = rng.choice([row for row in witnesses if row[1] != row[2]])
        version = ("old", "new")[version_index]
        items.append({"item_id": item_id, **getattr(amendment, version).compiler_view(), "case": case})
        answers.append({"item_id": item_id, "amendment_id": amendment.id, "version": version,
                        "expected": (old, new)[version_index]})
    path.mkdir(parents=True, exist_ok=True)
    view = {"instructions": "Use the policy and supplied facts to give the output for each case. "
                            "Flag any wording that admits multiple readings and explain the difference.", "items": items}
    key = {"fixture_sha256": digest, "sample_seed": BLIND_SEED, "answers": answers}
    for name, artifact in (("view.json", view), ("key.json", key)):
        (path / name).write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", type=Path)
    args = parser.parse_args()
    data, manifest, entries = render()
    digest = manifest["sha256"]
    (ROOT / "amendments.jsonl").write_text(data, encoding="utf-8")
    (ROOT / "amendments.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (ROOT / "amendments.sha256").write_text(f"{digest}  amendments.jsonl\n", encoding="ascii")
    if args.blind:
        write_blind(args.blind, entries, digest)


if __name__ == "__main__":
    main()
