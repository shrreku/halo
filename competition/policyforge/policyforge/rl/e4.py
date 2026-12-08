"""Select train-only E4 prompts and turn frozen base responses into matched Halo datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from random import Random

from policyforge.world.generator import VERSION, Scenario, generate_scenarios
from policyforge.world.hard import VERSION as HARD_VERSION
from policyforge.world.hard import generate_hard

from .analysis import analyse
from .candidates import VERSIONS, group_prompt, make_group, save_groups
from .offline_dataset import write_datasets
from .pair_rewards import PAIR_ARMS, PAIR_REWARD_VERSION, compute_pair_rewards
from .rewards import GroupRewards

ARMS = PAIR_ARMS
# Pre-registered: run the edit-targeted arm only if at least this share of matched groups get different advantages.
MIN_DIFFERENT_ADVANTAGE_SHARE = 0.05
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MODEL_PATH = f"models--{MODEL.replace('/', '--')}/snapshots/{REVISION}"
TEMPLATE_SHA = "c90b29cf7f15cf222f5417cc9e2a06d07d65d415283be99c14930382cfa16ad0"
SELECTION_VERSION = "e4-base-selection-v1"
MAX_TOKENS = 1024
MAX_PROMPT_TOKENS = 896
TEMPERATURE = 0.8


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def require_train(scenario: Scenario) -> Scenario:
    if scenario.family.split != "train":
        raise ValueError(f"{scenario.id}: E4 requires train families")
    return scenario


def request(scenario: Scenario, version: str) -> dict:
    require_train(scenario)
    return {"group_id": f"{scenario.id}#{version}", "amendment_id": scenario.id,
            "family": scenario.family.name, "edit_kind": scenario.edit_kind,
            "version": version, "prompt": group_prompt(scenario, version)}


def build_selection(source: Path, count: int, seed: int, *, offset: int = 0) -> dict:
    if count < 1 or offset < 0:
        raise ValueError("count must be positive and offset must be nonnegative")
    total = count + offset
    manifest = json.loads(source.with_suffix(".manifest.json").read_text())
    if manifest["split"] != "train" or manifest["generator_version"] != VERSION:
        raise ValueError("source must be the verified c2-v6 train corpus")
    digest = sha256(source)
    if digest != manifest["sha256"]:
        raise ValueError("train corpus SHA does not match the manifest")
    prompts = set()
    for row in read_jsonl(source):
        first_turn = row["prompt"][0]
        if first_turn["role"] != "user":
            raise ValueError("train prompt must begin with a user turn")
        prompts.add(first_turn["content"])
    if len(prompts) != manifest["examples"]:
        raise ValueError("train prompt count does not match the manifest")

    buckets = defaultdict(list)
    for scenario in generate_scenarios("train", manifest["amendments"], manifest["seed"]):
        if scenario.edit_kind != "rewrite":
            buckets[scenario.family.name, scenario.edit_kind].append(scenario)
    keys = sorted(buckets)
    rng = Random(seed)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(buckets[key])
        buckets[key] = deque(buckets[key])

    selected = []
    used = set()
    while len(selected) < total and any(buckets.values()):
        for key in keys:
            while buckets[key] and len(selected) < total:
                scenario = buckets[key].popleft()
                pair = [request(scenario, version) for version in VERSIONS]
                texts = {row["prompt"] for row in pair}
                if len(texts) == 2 and texts <= prompts and texts.isdisjoint(used):
                    selected.append(pair)
                    used.update(texts)
                    break
    if len(selected) != total:
        raise ValueError(f"requested {total} amendments including offset, found {len(selected)} eligible pairs")
    return {"format": SELECTION_VERSION, "split": "train", "source_sha256": digest, "selection_seed": seed,
            "generator_version": VERSION, "generator_seed": manifest["seed"],
            "source_amendments": manifest["amendments"], "offset": offset,
            "requests": [row for pair in selected[offset:] for row in pair]}


def build_hard_selection(count: int, generator_seed: int, seed: int, *, offset: int = 0) -> dict:
    if count < 1 or offset < 0:
        raise ValueError("count must be positive and offset must be nonnegative")
    total = count + offset
    scenarios = list(generate_hard(total, generator_seed, split="train"))[offset:]
    selection = {"format": SELECTION_VERSION, "split": "train", "selection_seed": seed,
                 "generator_version": HARD_VERSION, "generator_seed": generator_seed,
                 "source_amendments": total, "offset": offset,
                 "requests": [request(s, v) for s in scenarios for v in VERSIONS]}
    validate_selection(selection)
    return selection


def validate_selection(selection: dict) -> dict:
    generator = selection["generator_version"]
    if (selection["split"], selection["format"]) != ("train", SELECTION_VERSION) or generator not in (
        VERSION, HARD_VERSION,
    ):
        raise ValueError("selection must contain c2-v6 or c2d-v3 train prompts")
    seed = selection["generator_seed"]
    prefix = f"{generator}/train/{seed}/"
    requests = selection["requests"]
    ids = {row["amendment_id"] for row in requests}
    if not ids or not all(item.startswith(prefix) for item in ids):
        raise ValueError("selection must contain train scenario IDs")
    last = max(int(item.removeprefix(prefix)) for item in ids)
    if last >= selection["source_amendments"]:
        raise ValueError("scenario index exceeds the verified train corpus")
    generated = (generate_hard(last + 1, seed, split="train") if generator == HARD_VERSION
                 else generate_scenarios("train", last + 1, seed))
    scenarios = {s.id: require_train(s) for s in generated if s.id in ids}
    if scenarios.keys() != ids or any(s.edit_kind == "rewrite" for s in scenarios.values()):
        raise ValueError("selection has unknown or rewrite-only train amendments")
    if len(requests) != 2 * len(ids) or len({row["prompt"] for row in requests}) != len(requests):
        raise ValueError("selection must have two unique prompts per amendment")
    for old, new in zip(requests[::2], requests[1::2], strict=True):
        scenario = scenarios[old["amendment_id"]]
        if [old, new] != [request(scenario, version) for version in VERSIONS]:
            raise ValueError(f"{scenario.id}: prompt pair differs from regenerated train prompts")
    return scenarios


def replay_samples(selection: dict, rows: list[dict], k: int, *, scenarios: dict | None = None) -> list:
    if scenarios is None:
        scenarios = validate_selection(selection)
    if k < 2 or len(rows) != len(selection["requests"]):
        raise ValueError("need complete samples with at least two candidates per group")
    groups = []
    for saved, row in zip(rows, selection["requests"], strict=True):
        if saved["group_id"] != row["group_id"]:
            raise ValueError("sample group order differs from the frozen selection")
        samples = saved["samples"]
        if len(samples) != k:
            raise ValueError(f"{row['group_id']}: expected {k} samples, got {len(samples)}")
        groups.append(make_group(
            require_train(scenarios[row["amendment_id"]]), row["version"], [sample["text"] for sample in samples],
            sampler=f"{MODEL}@{REVISION}:vllm", seed=selection["selection_seed"],
            meta={"samples": [{key: sample[key] for key in ("token_count", "finish_reason")} for sample in samples]},
        ))
    return groups


def keep_for_training(result: GroupRewards, arms) -> bool:
    """A group trains only if every listed arm gives it reward variance."""
    return all(max(result.arms[arm].rewards) > min(result.arms[arm].rewards) for arm in arms)


def load_part(selection_path: Path, sample_dir: Path, k: int) -> tuple[list, dict, dict]:
    """Replay one frozen sampling run after checking its receipt against the pinned base, template and selection."""
    selection = json.loads(selection_path.read_text())
    scenarios = validate_selection(selection)
    receipt = json.loads((sample_dir / "sampling.json").read_text())
    raw = sample_dir / "samples.jsonl"
    expected = {"selection_sha256": sha256(selection_path), "samples_sha256": sha256(raw),
                "template_sha256": TEMPLATE_SHA, "k": k, "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE, "seed": selection["selection_seed"]}
    model_snapshot = Path(receipt.get("model", "")).parts[-3:]
    if model_snapshot != Path(MODEL_PATH).parts or any(receipt.get(key) != value
                                                      for key, value in expected.items()):
        raise ValueError("sampling receipt does not match the pinned base, template, selection or saved responses")
    return replay_samples(selection, read_jsonl(raw), k, scenarios=scenarios), scenarios, receipt


def score_selection(parts: list[tuple[Path, Path]], out: Path, k: int, n_pairs: int, workers: int) -> dict:
    groups, scenarios, receipts = [], {}, []
    for selection_path, sample_dir in parts:
        part_groups, part_scenarios, receipt = load_part(selection_path, sample_dir, k)
        if overlap := scenarios.keys() & part_scenarios.keys():
            raise ValueError(f"sampling parts share amendments: {sorted(overlap)[:3]}")
        groups += part_groups
        scenarios |= part_scenarios
        receipts.append(receipt)
    if len({receipt["seed"] for receipt in receipts}) != 1:
        raise ValueError("sampling parts must share one seed")
    receipt = receipts[0] if len(receipts) == 1 else {"parts": receipts, "seed": receipts[0]["seed"]}
    out.mkdir(parents=True, exist_ok=True)
    save_groups(out / "groups.jsonl", groups)
    results = compute_pair_rewards(groups, n_pairs, receipt["seed"], arms=ARMS, workers=workers, scenarios=scenarios)
    with (out / "rewards.jsonl").open("x", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(asdict(result)) + "\n")

    report = analyse(results, ARMS)
    either = [r for r in results if any(keep_for_training(r, [arm]) for arm in ARMS)]
    changed = analyse(either, ARMS)["comparisons"]["ordinary vs edit_targeted"] if either else None
    keep = [keep_for_training(result, ARMS) for result in results]
    matched_groups = [group for group, picked in zip(groups, keep, strict=True) if picked]
    matched_results = [result for result, picked in zip(results, keep, strict=True) if picked]
    matched = analyse(matched_results, ARMS)
    comparison = matched["comparisons"]["ordinary vs edit_targeted"]
    different = comparison["groups_with_different_advantages"]
    targeted = bool(matched_groups) and different >= MIN_DIFFERENT_ADVANTAGE_SHARE * len(matched_groups)
    arms = ARMS if targeted else ("ordinary",)
    training_groups, training_results = matched_groups, matched_results
    if not targeted:
        selected = [(group, result) for group, result in zip(groups, results, strict=True)
                    if keep_for_training(result, arms)]
        training_groups = [group for group, _ in selected]
        training_results = [result for _, result in selected]

    paths = write_datasets(out, training_groups, training_results, arms) if training_groups else {}
    executable = [e for r in results for e in r.arms["ordinary"].executable]
    report.update({
        "reward_version": PAIR_REWARD_VERSION,
        "n_pairs": n_pairs,
        "sampling": receipt,
        "candidates": len(executable),
        "executable_rate": sum(executable) / len(executable),
        "non_tied_by_arm": {arm: sum(keep_for_training(r, [arm]) for r in results) for arm in ARMS},
        "non_tied_in_either": len(either),
        "ranking_change": {
            "groups_non_tied_in_either": len(either),
            "groups_with_ranking_change": changed["groups_with_ranking_change"] if changed else 0,
            "rate": changed["groups_with_ranking_change"] / len(either) if either else None,
            "candidate_pairs_changed": changed["changed"] if changed else 0,
            "candidate_pairs": changed["pairs"] if changed else 0,
        },
        "matched": matched,
        "matched_different_advantage_share": different / len(matched_groups) if matched_groups else None,
        "edit_targeted_arm_runs": targeted,
        "training_arms": list(paths),
        "training_groups": len(training_groups),
        "training_groups_by_version": Counter(group.version for group in training_groups),
        "training_groups_by_family": Counter(group.family for group in training_groups),
        "training_groups_by_edit": Counter(group.edit_kind for group in training_groups),
        "datasets": {arm: sha256(path) for arm, path in paths.items()},
        "candidate_cap_hits": sum(sample["finish_reason"] == "length"
                                  for group in groups for sample in group.meta["samples"]),
    })
    write_json(out / "stats.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select")
    select.add_argument("source", type=Path)
    select.add_argument("out", type=Path)
    select.add_argument("--count", type=int, required=True)
    select.add_argument("--offset", type=int, default=0)
    select.add_argument("--seed", type=int, default=303)
    select_hard = sub.add_parser("select-hard")
    select_hard.add_argument("out", type=Path)
    select_hard.add_argument("--count", type=int, required=True)
    select_hard.add_argument("--offset", type=int, default=0)
    select_hard.add_argument("--generator-seed", type=int, required=True)
    select_hard.add_argument("--seed", type=int, default=303)
    score = sub.add_parser("score")
    score.add_argument("out", type=Path)
    score.add_argument("--part", nargs=2, type=Path, action="append", required=True,
                       metavar=("SELECTION", "SAMPLES"), help="a frozen selection and its sampling run directory")
    score.add_argument("--k", type=int, default=8)
    score.add_argument("--n-pairs", type=int, default=12)
    score.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.command == "select":
        write_json(args.out, build_selection(args.source, args.count, args.seed, offset=args.offset))
    elif args.command == "select-hard":
        write_json(args.out, build_hard_selection(args.count, args.generator_seed, args.seed, offset=args.offset))
    else:
        score_selection([tuple(part) for part in args.part], args.out, args.k, args.n_pairs, args.workers)


if __name__ == "__main__":
    main()
