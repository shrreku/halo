"""Turn accepted PROSE-AUG rewrites into (a) a compact code-only training mix and (b) a frozen rewritten-dev slice.

Training rows keep the E1B Arm A format: the user turn is the public compiler prompt over the REWRITTEN policy and
the assistant turn is the canonical program in one python fence. Only train-split attempts may enter a mix; only
dev-split attempts may enter the rewritten-dev slice (an eval set that never trains anything).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from policyforge.eval.command import STABILITY_CASES
from policyforge.eval.compile import compiler_prompt
from policyforge.train.e1b_data import _write_dataset
from policyforge.train.prose_aug import BUILDER, PROMPT_VERSION
from policyforge.world.generator import Scenario, generate_scenarios

MIX_BUILDER = "policyforge.train.prose_mix"


def load_accepted(paths: list[Path], split: str) -> list[dict]:
    rows = []
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != split:
                raise ValueError(f"{path}: expected {split} attempts, found {row['split']}")
            parts = row["scenario_id"].split("/")
            if len(parts) != 4 or parts[1] != split:
                raise ValueError(f"{path}: scenario id does not belong to the {split} split")
            if row["status"] == "accepted":
                for version in ("old", "new"):
                    text = row.get(f"{version}_text")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"{path}: accepted rewrite requires prose for both versions")
                    check = row.get("compile", {}).get(version, {})
                    passed = check.get("passed_on")
                    outcomes = check.get("attempts", [])
                    if (type(passed) is not int or not 0 <= passed < len(outcomes)
                            or outcomes[passed] is not None):
                        raise ValueError(f"{path}: accepted rewrite must pass back-compile on both versions")
                rows.append(row)
    ids = [row["scenario_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate accepted scenario ids")
    return rows


def scenarios_for(ids: list[str]) -> dict[str, Scenario]:
    """Regenerate scenarios from ids of the form <version>/<split>/<seed>/<index>."""
    wanted = defaultdict(set)
    for scenario_id in ids:
        _, split, seed, index = scenario_id.split("/")
        wanted[(split, int(seed))].add(int(index))
    found = {}
    for (split, seed), indices in wanted.items():
        for scenario in generate_scenarios(split, max(indices) + 1, seed):
            if int(scenario.id.rsplit("/", 1)[1]) in indices:
                found[scenario.id] = scenario
    missing = set(ids) - set(found)
    if missing:
        raise ValueError(f"cannot regenerate {sorted(missing)[:3]}")
    return found


def _target(reference: str) -> str:
    return f"```python\n{reference.strip()}\n```"


def _rewrite_pairs(accepted: list[dict]):
    scenarios = scenarios_for([row["scenario_id"] for row in accepted])
    for record in accepted:
        amendment = scenarios[record["scenario_id"]].amendment()
        for name in ("old", "new"):
            version = getattr(amendment, name)
            view = version.compiler_view()
            prompt = compiler_prompt({**view, "policy": record[f"{name}_text"]})
            yield compiler_prompt(view), {"prompt": [{"role": "user", "content": prompt},
                                                       {"role": "assistant", "content": _target(version.reference)}]}


def _paired_rows(originals: list[dict], pairs) -> tuple[list[dict], list[dict]]:
    """Replace each matched compact prompt at most once, preserving its exact target."""
    by_prompt = {row["prompt"][0]["content"]: row for row in originals}
    if len(by_prompt) != len(originals):
        raise ValueError("paired mix requires unique compact prompts")
    rewritten = []
    compact_prompts = set(by_prompt)
    seen = compact_prompts.copy()
    for original, row in pairs:
        if original not in compact_prompts:
            raise ValueError("paired rewrite has no compact source")
        compact_row = by_prompt.get(original)
        prompt = row["prompt"][0]["content"]
        if compact_row is None:
            continue
        if row["prompt"][1] != compact_row["prompt"][1]:
            raise ValueError("paired rewrite changes the compact target")
        if prompt in seen:
            continue
        rewritten.append(row)
        seen.add(prompt)
        del by_prompt[original]
    return list(by_prompt.values()), rewritten


def _generators(accepted: list[dict]) -> list[str]:
    return sorted({record["rewriter"] for record in accepted} | {record["compiler"] for record in accepted})


def build_mix(compact: Path, attempts: list[Path], out: Path, *, compact_rows: int, repeats: int, seed: int,
              paired: bool = False) -> dict:
    if out.exists() or any("heldout" in p.resolve().parts for p in (compact, out, *attempts)):
        raise ValueError("output exists or a heldout path was given")
    compact_manifest = json.loads(compact.with_suffix(".manifest.json").read_text())
    data = compact.read_bytes()
    if (compact_manifest.get("target_style") != "code_only" or compact_manifest.get("split") != "train"
            or compact_manifest.get("sha256") != hashlib.sha256(data).hexdigest()):
        raise ValueError("expected the checksum-matched compact train corpus")
    accepted = load_accepted(attempts, "train")
    originals = [json.loads(line) for line in data.splitlines()]
    rng = Random(f"prose-mix/{seed}")
    pairs = _rewrite_pairs(accepted)
    if paired:
        if compact_rows != -1 or repeats != 1:
            raise ValueError("paired mix uses the full compact corpus with one copy of each row")
        kept, rewritten = _paired_rows(originals, pairs)
    else:
        by_prompt = {}
        for _, row in pairs:
            by_prompt.setdefault(row["prompt"][0]["content"], row)
        rewritten = list(by_prompt.values())
        kept = originals if compact_rows < 0 else rng.sample(originals, compact_rows)
    rows = kept + rewritten * repeats
    rng.shuffle(rows)
    counts = {key: dict(Counter(record[key] for record in accepted)) for key in ("family", "shape", "edit_kind")}
    counts["structure"] = dict(Counter(record["style"].split("+")[0] for record in accepted))
    return _write_dataset(out, rows, {
        "split": "train",
        "target_style": "code_only",
        "prompt_version": PROMPT_VERSION,
        "generated_with": [*compact_manifest["generated_with"], BUILDER, MIX_BUILDER, *_generators(accepted)],
        "compact_sha256": compact_manifest["sha256"],
        "attempt_files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in attempts},
        "compact_rows": len(kept),
        "paired_replacements": paired,
        "rewritten_amendments": len(accepted),
        "rewritten_rows": len(rewritten),
        "rewritten_repeats": repeats,
        "rewritten_fraction": round(len(rewritten) * repeats / len(rows), 4),
        "accepted_counts": counts,
        "seed": seed,
    })


def build_dev_slice(attempts: list[Path], out: Path) -> dict:
    """Freeze accepted dev rewrites as adjudicated-format amendments (pairs or stability cases kept)."""
    if out.exists() or any("heldout" in p.resolve().parts for p in (out, *attempts)):
        raise ValueError("output exists or a heldout path was given")
    accepted = load_accepted(attempts, "dev")
    scenarios = scenarios_for([row["scenario_id"] for row in accepted])
    lines = []
    for record in sorted(accepted, key=lambda r: r["scenario_id"]):
        scenario = scenarios[record["scenario_id"]]
        amendment = scenario.amendment()
        amendment.id = f"prose-aug-dev/{scenario.id}"
        amendment.old.text, amendment.new.text = record["old_text"], record["new_text"]
        amendment.lineage = f"{PROMPT_VERSION}/{record['rewriter']}/{record['style']}"
        row = amendment.to_dict()
        if scenario.edit_kind == "rewrite":
            cases = list(scenario.family.cases())
            row["stability_cases"] = Random(scenario.id).sample(cases, min(len(cases), STABILITY_CASES))
        lines.append(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    data = "".join(lines).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    manifest = {
        "split": "dev",
        "purpose": "rewritten-dev eval slice; never training data",
        "amendments": len(lines),
        "sha256": hashlib.sha256(data).hexdigest(),
        "generated_with": ["policyforge.world.generator", BUILDER, MIX_BUILDER, *_generators(accepted)],
        "attempt_files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in attempts},
        "counts": {key: dict(Counter(record[key] for record in accepted)) for key in ("family", "edit_kind")},
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    mix = sub.add_parser("mix")
    mix.add_argument("--compact", type=Path, required=True)
    mix.add_argument("--attempts", type=Path, nargs="+", required=True)
    mix.add_argument("--out", type=Path, required=True)
    mix.add_argument("--compact-rows", type=int, default=-1, help="sample this many compact rows (-1 = all)")
    mix.add_argument("--repeats", type=int, default=1)
    mix.add_argument("--seed", type=int, default=303)
    mix.add_argument("--paired", action="store_true", help="replace matched compact prompts with verified rewrites")
    dev = sub.add_parser("dev-slice")
    dev.add_argument("--attempts", type=Path, nargs="+", required=True)
    dev.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "mix":
        manifest = build_mix(args.compact, args.attempts, args.out, compact_rows=args.compact_rows,
                             repeats=args.repeats, seed=args.seed, paired=args.paired)
    else:
        manifest = build_dev_slice(args.attempts, args.out)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
