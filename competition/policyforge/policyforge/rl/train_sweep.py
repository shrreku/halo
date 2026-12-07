"""Export RFT and DPO rows from frozen, C1-scored base-model rollouts."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from random import Random

from experiments.e1b.overlap import audit, load_anchors
from policyforge.eval.compile import compiler_prompt
from policyforge.eval.screen_v2 import load_screen_v2
from policyforge.world.hard import VERSION as HARD_VERSION
from policyforge.world.natural import RENDERERS
from policyforge.world.prose import TEMPLATES

from .candidates import CandidateGroup
from .e4 import ARMS, MODEL, REVISION, load_part, read_jsonl, sha256, write_json


def select(group: CandidateGroup, reward: dict) -> tuple[list[int], int | None, bool]:
    """Return one shortest AST-distinct winner, a preferred loser and first-draw success."""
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
    easy = 0 in correct
    ranked = sorted(correct, key=lambda i: (len(group.programs[i]), len(group.completions[i]), i))
    unique = {}
    for index in ranked:
        tree = ast.dump(ast.parse(group.programs[index]))
        unique.setdefault(tree, index)
    rejected = min(incorrect, key=lambda i: (
        not all(arm["executable"][i] for arm in arms),
        -min(arm["own_pass_rate"][i] for arm in arms),
        len(group.completions[i]), i,
    ), default=None)
    return list(unique.values())[:1], rejected, easy


def template_name(group: CandidateGroup, scenario) -> str:
    if group.generator_version == HARD_VERSION:
        return getattr(scenario, "template", "fee-catalog")
    if group.style == "natural":
        names = [renderer.name for renderer in RENDERERS["train"]]
    else:
        names = [str(index) for index in range(len(TEMPLATES["train"]))]
    index = scenario._renderer_index(int(group.version == "new"), len(names))
    return f"{group.style}/{names[index]}"


def build(root: Path, out: Path, seed: int) -> dict:
    source = root / "runs/20261207-e4"
    scored = source / "score-mixed-targeted"
    stats = json.loads((scored / "stats.json").read_text())
    rewards = {row["group_id"]: row for row in read_jsonl(scored / "rewards.jsonl")}
    anchors, hashes = load_anchors(root / "data/dev/b6", source / "screen-input.jsonl", [], None)
    screen, hashes["screen_v2"] = load_screen_v2()
    anchors["screen_v2"] = [compiler_prompt(getattr(item.amendment, version).compiler_view())
                            for item in screen for version in ("old", "new")]
    rft_easy, rft_hard, dpo = [], [], []
    seen = set()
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
            chosen, rejected, easy = select(group, reward)
            if not chosen:
                continue
            index, = chosen
            scenario = scenarios[group.amendment_id]
            metadata = {"id": group.group_id, "family": group.family,
                        "template": template_name(group, scenario),
                        "edit": group.edit_kind, "easy": easy, "chosen_index": index}
            prompt = [{"role": "user", "content": group.prompt}]
            answer = [{"role": "assistant", "content": group.completions[index]}]
            (rft_easy if easy else rft_hard).append(({"prompt": prompt + answer}, metadata))
            if rejected is not None:
                semantic = all(reward["arms"][arm]["executable"][rejected] for arm in ARMS)
                dpo.append(({"prompt": prompt, "chosen": answer,
                             "rejected": [{"role": "assistant", "content": group.completions[rejected]}]},
                            metadata | {"semantic": semantic, "rejected_index": rejected}))
    if rewards:
        raise ValueError("unused score rows")
    rng = Random(seed)
    rng.shuffle(rft_easy)
    rft = rft_hard + rft_easy[:len(rft_hard) // 3]  # First-draw successes are at most 25% of rows.
    report = {"sampled_prompts": len(seen), "rft_usable_before_cap": len(rft_easy) + len(rft_hard),
              "dpo_usable": len(dpo), "score_sha256": sha256(scored / "rewards.jsonl"),
              "sampling_receipts": stats["sampling"]["parts"], "generated_with": [f"{MODEL}@{REVISION}"],
              "seed": seed, "benchmark_sha256": hashes, "arms": {}}
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("rft", rft), ("dpo", dpo)):
        rng.shuffle(rows)
        overlap = audit([(meta["id"], turn["content"]) for row, meta in rows
                         for turns in row.values() for turn in turns], anchors)
        write_json(out / f"{name}.overlap.json", overlap)
        if overlap["conflicts"]:
            raise ValueError(f"{name}: benchmark overlap detected")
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
    args = parser.parse_args()
    report = build(args.root, args.out, args.seed)
    print(json.dumps({key: report[key] for key in ("sampled_prompts", "rft_usable_before_cap", "dpo_usable", "arms")}))
