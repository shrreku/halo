"""Export RFT and DPO rows from frozen, C1-scored base-model rollouts."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

from experiments.e1b.overlap import audit, load_anchors
from policyforge.eval.compile import compiler_prompt
from policyforge.eval.screen_v2 import load_screen_v2
from policyforge.world.families import FAMILIES
from policyforge.world.hard import SPLIT as HARD_SPLIT
from policyforge.world.hard import TEMPLATES as HARD_TEMPLATES
from policyforge.world.hard import VERSION as HARD_VERSION
from policyforge.world.hard import generate_hard
from policyforge.world.natural import RENDERERS
from policyforge.world.prose import TEMPLATES

from .candidates import CandidateGroup
from .e4 import ARMS, MODEL, REVISION, load_part, read_jsonl, sha256, write_json


DEV_HARD_SEED = 0
DEV_HARD_AMENDMENTS = 48
NON_TRAIN_FAMILIES = {family.name for family in FAMILIES if family.split != "train"}


def _select_pairs(
    group: CandidateGroup, reward: dict, max_pairs_per_prompt: int,
) -> tuple[list[tuple[int, int | None]], bool]:
    if reward["content_hash"] != group.content_hash():
        raise ValueError(f"{group.group_id}: reward content hash differs from the sampled group")
    arms = [reward["arms"][arm] for arm in ARMS]
    correct, incorrect = [], []
    for index, (source, *scores) in enumerate(zip(
            group.programs, *(arm["own_pass_rate"] for arm in arms), strict=True)):
        if source is not None and all(score == 1 for score in scores):
            correct.append(index)
        else:
            incorrect.append(index)
    if not correct:
        return [], False

    lengths = [len(text) for text in group.completions]
    representative_length = median(lengths[i] for i in correct)
    easy = 0 in correct
    used_asts = {ast.dump(ast.parse(group.programs[i])) for i in correct}

    def closest(target: float) -> int:
        return min(correct, key=lambda i: (abs(lengths[i] - target), abs(lengths[i] - representative_length), i))

    if not incorrect:
        return [(closest(representative_length), None)], easy

    semantic = [i for i in incorrect if all(arm["executable"][i] for arm in arms)]
    ranked = sorted(semantic or incorrect, key=lambda i: (
        -min(arm["own_pass_rate"][i] for arm in arms), abs(lengths[i] - representative_length), i,
    ))
    if not semantic:
        rejected = ranked[0]
        return [(closest(lengths[rejected]), rejected)], easy

    pairs = []
    for rejected in ranked:
        tree = ast.dump(ast.parse(group.programs[rejected]))
        if tree in used_asts:
            continue
        used_asts.add(tree)
        pairs.append((closest(lengths[rejected]), rejected))
        if len(pairs) == max_pairs_per_prompt:
            break
    return pairs or [(closest(representative_length), None)], easy


def select(group: CandidateGroup, reward: dict) -> tuple[list[int], int | None, bool]:
    """Return one length-matched winner, its preferred loser and first-draw success."""
    pairs, easy = _select_pairs(group, reward, 1)
    if not pairs:
        return [], None, easy
    chosen, rejected = pairs[0]
    return [chosen], rejected, easy


def _excluded_provenance(group: CandidateGroup, scenario) -> bool:
    labels = (group.amendment_id, group.generator_version, group.family, scenario.id,
              group.meta.get("source", ""), group.meta.get("family", ""), group.meta.get("template", ""),
              getattr(scenario, "template", ""))
    identifiers = {part for label in labels if isinstance(label, str)
                   for part in re.split(r"[^a-z0-9-]+", label.casefold())}
    return (scenario.family.split != "train" or group.family in NON_TRAIN_FAMILIES
            or group.meta.get("family") in NON_TRAIN_FAMILIES
            or bool(identifiers.intersection((HARD_VERSION, HARD_SPLIT, *HARD_TEMPLATES))))


def template_name(group: CandidateGroup, scenario) -> str:
    if group.style == "natural":
        names = [renderer.name for renderer in RENDERERS["train"]]
    else:
        names = [str(index) for index in range(len(TEMPLATES["train"]))]
    index = scenario._renderer_index(int(group.version == "new"), len(names))
    return f"{group.style}/{names[index]}"


def build(root: Path, out: Path, seed: int, *, max_pairs_per_prompt: int = 1) -> dict:
    if type(max_pairs_per_prompt) is not int or not 1 <= max_pairs_per_prompt <= 3:
        raise ValueError("max_pairs_per_prompt must be an integer from 1 to 3")
    source = root / "runs/20261207-e4"
    scored = source / "score-mixed-targeted"
    stats = json.loads((scored / "stats.json").read_text())
    rewards = {row["group_id"]: row for row in read_jsonl(scored / "rewards.jsonl")}
    anchors, hashes = load_anchors(root / "data/dev/b6", source / "screen-input.jsonl", [], None)
    screen, hashes["screen_v2"] = load_screen_v2()
    anchors["screen_v2"] = [compiler_prompt(getattr(item.amendment, version).compiler_view())
                            for item in screen for version in ("old", "new")]
    anchors[HARD_SPLIT] = [compiler_prompt(scenario.version(version).compiler_view())
                           for scenario in generate_hard(DEV_HARD_AMENDMENTS, DEV_HARD_SEED)
                           for version in ("old", "new")]
    hashes[HARD_SPLIT] = hashlib.sha256(json.dumps(anchors[HARD_SPLIT]).encode()).hexdigest()
    rft_easy, rft_hard, dpo = [], [], []
    seen = set()
    rejected_provenance = 0
    for (selection, run), expected in zip((
        ("production", "s303"), ("extra", "extra"), ("c2d-smoke", "c2d-smoke"),
        ("c2d-production", "c2d-prod"),
    ), stats["sampling"]["parts"], strict=True):
        groups, scenarios, receipt = load_part(source / f"selection-{selection}.json",
                                               root / "runs" / f"20261207-e4-sample-{run}", 8)
        if receipt != expected:
            raise ValueError("scored sampling receipt differs from the validated receipt")
        for group in groups:
            if group.prompt in seen:
                raise ValueError("sampling parts share a prompt")
            seen.add(group.prompt)
            reward = rewards.pop(group.group_id)
            scenario = scenarios[group.amendment_id]
            if _excluded_provenance(group, scenario):
                rejected_provenance += 1
                continue
            pairs, easy = _select_pairs(group, reward, max_pairs_per_prompt)
            if not pairs:
                continue
            first, _ = pairs[0]
            metadata = {"id": group.group_id, "family": group.family,
                        "template": template_name(group, scenario),
                        "edit": group.edit_kind, "easy": easy, "chosen_index": first}
            prompt = [{"role": "user", "content": group.prompt}]
            answer = [{"role": "assistant", "content": group.completions[first]}]
            (rft_easy if easy else rft_hard).append(({"prompt": prompt + answer}, metadata))
            for chosen, rejected in pairs:
                if rejected is None:
                    continue
                semantic = all(reward["arms"][arm]["executable"][rejected] for arm in ARMS)
                dpo.append(({"prompt": prompt,
                             "chosen": [{"role": "assistant", "content": group.completions[chosen]}],
                             "rejected": [{"role": "assistant", "content": group.completions[rejected]}]},
                            metadata | {"semantic": semantic, "chosen_index": chosen, "rejected_index": rejected}))
    if rewards:
        raise ValueError("unused score rows")
    rng = Random(seed)
    rng.shuffle(rft_easy)
    rft = rft_hard + rft_easy[:len(rft_hard) // 3]  # First-draw successes are at most 25% of rows.
    report = {"sampled_prompts": len(seen), "rft_usable_before_cap": len(rft_easy) + len(rft_hard),
              "dpo_usable": len(dpo), "max_pairs_per_prompt": max_pairs_per_prompt,
              "rejected_provenance": rejected_provenance, "score_sha256": sha256(scored / "rewards.jsonl"),
              "sampling_receipts": stats["sampling"]["parts"], "generated_with": [f"{MODEL}@{REVISION}"],
              "seed": seed, "benchmark_sha256": hashes, "arms": {}}
    out.mkdir(parents=True, exist_ok=True)
    arms = {"rft": rft, "dpo": dpo}
    conflicts = []
    for name, rows in arms.items():
        texts = dict.fromkeys((meta["id"], turn["content"]) for row, meta in rows
                              for turns in row.values() for turn in turns)
        overlap = audit(texts, anchors)
        write_json(out / f"{name}.overlap.json", overlap)
        if overlap["conflicts"]:
            conflicts.append(name)
    if conflicts:
        raise ValueError(f"{', '.join(conflicts)}: benchmark overlap detected")
    for name, rows in arms.items():
        rng.shuffle(rows)
        data = out / f"{name}.jsonl"
        with data.open("x") as stream:
            for row, _ in rows:
                stream.write(json.dumps(row) + "\n")
        report["arms"][name] = {
            "rows": len(rows), "sha256": sha256(data),
            "families": Counter(meta["family"] for _, meta in rows),
            "templates": Counter(meta["template"] for _, meta in rows),
            "edit_kinds": Counter(meta["edit"] for _, meta in rows),
            "easy": sum(meta["easy"] for _, meta in rows),
            "semantic_negatives": sum(meta.get("semantic", False) for _, meta in rows),
        }
        write_json(out / f"{name}.selection.json", {"rows": [meta for _, meta in rows]})
    write_json(out / "data.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="checkout containing the frozen E4 and B6 artifacts")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--max-pairs-per-prompt", type=int, choices=range(1, 4), default=1)
    args = parser.parse_args()
    report = build(args.root, args.out, args.seed, max_pairs_per_prompt=args.max_pairs_per_prompt)
    print(json.dumps({key: report[key] for key in (
        "sampled_prompts", "rejected_provenance", "rft_usable_before_cap", "dpo_usable", "arms",
    )}))
