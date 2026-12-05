"""Compare saved offline scores on matched items or families."""

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean


def wilson_ci(correct: int, count: int) -> list[float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    z = 1.959963984540054
    rate = correct / count
    denominator = 1 + z**2 / count
    center = (rate + z**2 / (2 * count)) / denominator
    radius = z * sqrt(rate * (1 - rate) / count + z**2 / (4 * count**2)) / denominator
    return [0.0 if correct == 0 else center - radius, 1.0 if correct == count else center + radius]


def paired_b6_difference(base_predictions: Path, tuned_predictions: Path) -> dict:
    """Compare two predictions.jsonl files for the same seed and frozen slices."""
    def read(path):
        rows = {}
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["benchmark"] != "b6":
                    continue
                key = row["slice"], row["seed"], row["id"]
                if key in rows or type(row["correct"]) is not bool:
                    raise ValueError(f"{path}: invalid or duplicate B6 prediction {key}")
                rows[key] = row["correct"]
        return rows

    base, tuned = read(base_predictions), read(tuned_predictions)
    if not base or base.keys() != tuned.keys() or len({key[1] for key in base}) != 1:
        raise ValueError("B6 comparison requires identical item keys from one seed")
    by_slice = defaultdict(list)
    for key, correct in base.items():
        by_slice[key[0]].append(int(tuned[key]) - int(correct))
    return {
        name: {"count": len(values), "gains": values.count(1), "losses": values.count(-1),
               "difference": mean(values)}
        for name, values in sorted(by_slice.items())
    }


def paired_family_bootstrap(base_metrics: Path, tuned_metrics: Path, *,
                            samples: int = 10_000, seed: int = 0) -> dict:
    """Bootstrap tuned minus base macro B1, resampling matched families."""
    base, tuned = (json.loads(path.read_text(encoding="utf-8")) for path in (base_metrics, tuned_metrics))
    for key in ("seed", "split", "input_sha256"):
        if base[key] != tuned[key]:
            raise ValueError(f"B1 comparison requires matching {key}")
    left, right = base["families"], tuned["families"]
    if samples <= 0 or not left or left.keys() != right.keys():
        raise ValueError("B1 bootstrap requires matching nonempty families and positive samples")
    if any(left[name]["pairs"] != right[name]["pairs"] for name in left):
        raise ValueError("B1 comparison requires matching family pair counts")
    differences = [right[name]["b1"] - left[name]["b1"] for name in sorted(left)]
    rng = Random(seed)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return {"family_count": len(differences), "difference": mean(differences),
            "ci95": [draws[int(q * (samples - 1))] for q in (0.025, 0.975)],
            "samples": samples, "seed": seed}
