"""Write Halo offline-GRPO rows, one JSONL file per reward arm.

Halo's offline dataset (agent-docs/training-methods/grpo/offline.md) is one row per group with exactly three
conversational columns: `prompt` (message list), `completions` (one message list per completion) and `rewards`
(one finite float per completion). The prompt is a single user message, as the eval backends send it. Arms share
prompts and completions byte for byte; only `rewards` differs. Group ids, content hashes and arm metadata go to a
sidecar manifest, not into the rows. A reward vector is written only next to the exact prompt and completions it was
computed for (`GroupRewards.content_hash`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from .candidates import CandidateGroup
from .rewards import GroupRewards

COLUMNS = ("prompt", "completions", "rewards")


def make_row(group: CandidateGroup, rewards: Sequence[float]) -> dict:
    return {
        "prompt": [{"role": "user", "content": group.prompt}],
        "completions": [[{"role": "assistant", "content": text}] for text in group.completions],
        "rewards": [float(r) for r in rewards],
    }


def validate_row(row: dict) -> None:
    if tuple(row) != COLUMNS:
        raise ValueError(f"row columns must be {COLUMNS}, got {tuple(row)}")
    prompt, completions, rewards = row["prompt"], row["completions"], row["rewards"]

    def messages(value, role=None) -> bool:
        return isinstance(value, list) and bool(value) and all(
            isinstance(m, dict) and set(m) == {"role", "content"} and isinstance(m["content"], str)
            and (role is None or m["role"] == role) for m in value)

    if not messages(prompt) or not prompt[-1]["content"]:
        raise ValueError("prompt must be a non-empty message list")
    if not isinstance(completions, list) or not completions or not all(messages(c, "assistant") for c in completions):
        raise ValueError("completions must be a list of assistant message lists")
    if not isinstance(rewards, list) or len(rewards) != len(completions):
        raise ValueError("rewards must align with completions")
    if not all(isinstance(r, float) and math.isfinite(r) for r in rewards):
        raise ValueError("rewards must be finite floats")


def write_datasets(out_dir: Path, groups: Sequence[CandidateGroup], results: Sequence[GroupRewards],
                   arms: Sequence[str]) -> dict[str, Path]:
    """Write `<arm>.jsonl` and `<arm>.manifest.json` per arm; returns the dataset paths."""
    by_id = {r.group_id: r for r in results}
    if len(by_id) != len(results) or len({g.group_id for g in groups}) != len(groups):
        raise ValueError("group ids must be unique")
    if set(by_id) != {g.group_id for g in groups}:
        raise ValueError("rewards and groups cover different group ids")
    for group in groups:
        result = by_id[group.group_id]
        if result.content_hash != group.content_hash():
            raise ValueError(f"{group.group_id}: rewards were computed for a different prompt or completions")
        for arm in arms:
            if len(result.arms[arm].rewards) != group.k:
                raise ValueError(f"{group.group_id}: {arm} rewards do not align with completions")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for arm in arms:
        rows = [make_row(g, by_id[g.group_id].arms[arm].rewards) for g in groups]
        for row in rows:
            validate_row(row)
        path = out_dir / f"{arm}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest = {
            "arm": arm,
            "rows": len(rows),
            "group_ids": [g.group_id for g in groups],
            "content_hashes": [g.content_hash() for g in groups],
            "n_cases": sorted({by_id[g.group_id].arms[arm].n_cases for g in groups}),
            "candidate_executions": sum(by_id[g.group_id].arms[arm].candidate_executions for g in groups),
            "search_cost": {
                "draws": sum(by_id[g.group_id].arms[arm].cost.draws for g in groups),
                "oracle_evals": sum(by_id[g.group_id].arms[arm].cost.oracle_evals for g in groups),
                "cpu_seconds": sum(by_id[g.group_id].arms[arm].cost.cpu_seconds for g in groups),
            },
        }
        (out_dir / f"{arm}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        paths[arm] = path
    return paths
