#!/usr/bin/env python3
"""Mandatory pre-train pair hygiene and pre-eval train.log gates for SMPO lanes.

Prevents the GPTOSS-R1 failure modes:
1. Off-policy full rewrites masquerading as surgical repairs (char_sim << 0.7, >20 diff lines,
   high sft_loss/chosen - sft_loss/rejected gap, or 6-backtick chosen poison).
2. Paying for full eval runs on checkpoints whose training rewards/margins stayed negative
   or rewards/accuracies stayed below 0.65.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import math
import re
import sys
from pathlib import Path
from statistics import median


def _extract_reply_text(field) -> str:
    if isinstance(field, str):
        return field
    if isinstance(field, list) and field:
        last = field[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return ""


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return float(sorted_vals[idx])


def pair_similarity(chosen: str, rejected: str) -> tuple[float, int]:
    """(character similarity ratio, changed line count) between one chosen and rejected reply."""
    sim = difflib.SequenceMatcher(None, chosen, rejected).ratio()
    diff_lines = sum(
        1
        for ln in difflib.unified_diff(rejected.splitlines(), chosen.splitlines(), n=0)
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
    )
    return sim, diff_lines


def audit_pairs(
    pairs_path: Path,
    *,
    min_char_sim: float = 0.70,
    max_changed_lines: float = 20.0,
    max_six_backtick_chosen: int = 0,
    max_rows: int = 5000,
) -> dict:
    """Audit a preference pairs JSONL for on-distribution similarity and fence hygiene."""
    sims: list[float] = []
    diffs: list[int] = []
    six_backtick_chosen = 0
    total = 0

    with pairs_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if total >= max_rows:
                break
            row = json.loads(line)
            c = _extract_reply_text(row.get("chosen"))
            j = _extract_reply_text(row.get("rejected"))
            if not c or not j:
                continue
            total += 1
            if "``````" in c:
                six_backtick_chosen += 1
            sim, diff_lines = pair_similarity(c, j)
            sims.append(sim)
            diffs.append(diff_lines)

    if total == 0:
        raise ValueError(f"no valid chosen/rejected pairs in {pairs_path}")

    sims_sorted = sorted(sims)
    diffs_sorted = sorted(float(d) for d in diffs)
    sim_med = float(median(sims_sorted))
    diff_med = float(median(diffs_sorted))

    failures: list[str] = []
    if sim_med < min_char_sim:
        failures.append(f"char_sim_median={sim_med:.3f} < {min_char_sim:.3f} (off-policy style rewrite risk)")
    if diff_med > max_changed_lines:
        failures.append(f"changed_lines_median={diff_med:.1f} > {max_changed_lines:.1f}")
    if six_backtick_chosen > max_six_backtick_chosen:
        failures.append(f"six_backtick_chosen={six_backtick_chosen} > {max_six_backtick_chosen}")

    return {
        "pairs_path": str(pairs_path),
        "n_audited": total,
        "char_sim_median": round(sim_med, 4),
        "char_sim_p10": round(_quantile(sims_sorted, 0.10), 4),
        "changed_lines_median": round(diff_med, 1),
        "changed_lines_p90": round(_quantile(diffs_sorted, 0.90), 1),
        "six_backtick_chosen": six_backtick_chosen,
        "passed": len(failures) == 0,
        "failures": failures,
    }


_NONFINITE_TOKEN = re.compile(
    r"""(?P<sep>:\s*)(?P<val>[+-]?(?:nan|inf(?:inity)?))(?=\s*[,}])""",
    re.IGNORECASE,
)
_SMPO_FINITE_KEYS = ("loss", "rewards/margins", "rewards/accuracies", "sft_loss/chosen", "sft_loss/rejected")


def _safe_round(value: float | None, ndigits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, ndigits)


def _parse_metric_dict(raw: str) -> dict | None:
    """Parse an HF Trainer Python-repr or JSON metric dict, preserving nan/inf values."""
    for loader in (ast.literal_eval, json.loads):
        try:
            obj = loader(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # HF Trainer logs Python-repr dicts with bare lowercase `nan` / `inf` / `-inf`, which neither
    # ast.literal_eval nor json.loads accepts. Replace those tokens with quoted sentinels, parse,
    # and convert back to float('nan') / float('inf') so diverged tail steps are never dropped.
    if _NONFINITE_TOKEN.search(raw):
        patched = _NONFINITE_TOKEN.sub(lambda m: f'{m.group("sep")}"__PF_NONFINITE__:{m.group("val")}"', raw)
        for loader in (ast.literal_eval, json.loads):
            try:
                obj = loader(patched)
                if isinstance(obj, dict):
                    return {
                        k: float(v.split(":", 1)[1]) if isinstance(v, str) and v.startswith("__PF_NONFINITE__:") else v
                        for k, v in obj.items()
                    }
            except Exception:
                continue
    return None


def _parse_metric_dicts(log_text: str) -> list[dict]:
    matches = re.findall(r"\{[^\n]*?(?:rewards/margins|sft_loss/chosen|rewards/accuracies)[^\n]*?\}", log_text)
    parsed: list[dict] = []
    for raw in matches:
        obj = _parse_metric_dict(raw)
        if obj is not None:
            parsed.append(obj)
    return parsed


def audit_train_log(
    log_path: Path,
    *,
    tail: int = 10,
    min_margin: float = 0.0,
    min_acc: float = 0.65,
    max_initial_chosen_sft: float = 0.40,
    max_initial_sft_gap: float = 0.10,
) -> dict:
    """Audit a Halo SMPO train.log before launching expensive downstream evaluation."""
    rows = _parse_metric_dicts(log_path.read_text(encoding="utf-8", errors="ignore"))
    if not rows:
        raise ValueError(f"no SMPO metric entries found in {log_path}")

    step1 = rows[0]
    tail_rows = rows[-max(1, int(tail)) :]

    non_finite_keys: set[str] = set()
    for row in rows:
        for key in _SMPO_FINITE_KEYS:
            if key in row:
                try:
                    val = float(row[key])
                except (TypeError, ValueError):
                    non_finite_keys.add(key)
                    continue
                if not math.isfinite(val):
                    non_finite_keys.add(key)

    def _mean(items: list[dict], key: str) -> float | None:
        vals = [float(d[key]) for d in items if key in d]
        return (sum(vals) / len(vals)) if vals else None

    tail_margin = _mean(tail_rows, "rewards/margins")
    tail_acc = _mean(tail_rows, "rewards/accuracies")
    tail_chosen = _mean(tail_rows, "sft_loss/chosen")
    tail_rejected = _mean(tail_rows, "sft_loss/rejected")

    step1_chosen = float(step1["sft_loss/chosen"]) if "sft_loss/chosen" in step1 else None
    step1_rejected = float(step1["sft_loss/rejected"]) if "sft_loss/rejected" in step1 else None

    failures: list[str] = []
    warnings: list[str] = []

    if non_finite_keys:
        failures.append(f"non_finite_metrics={sorted(non_finite_keys)}")
    if tail_margin is None or not math.isfinite(tail_margin) or tail_margin <= min_margin:
        failures.append(f"tail_margin={tail_margin} <= {min_margin} (preference did not flip)")
    if tail_acc is None or not math.isfinite(tail_acc) or tail_acc < min_acc:
        failures.append(f"tail_accuracy={tail_acc} < {min_acc} (under-converged)")

    if step1_chosen is not None and math.isfinite(step1_chosen) and step1_chosen > max_initial_chosen_sft:
        warnings.append(f"high_initial_surprise: step1 sft_loss/chosen={step1_chosen:.4f} > {max_initial_chosen_sft}")
    if (
        step1_chosen is not None
        and step1_rejected is not None
        and math.isfinite(step1_chosen)
        and math.isfinite(step1_rejected)
        and (step1_chosen - step1_rejected) > max_initial_sft_gap
    ):
        warnings.append(
            f"high_initial_surprise_gap: step1 chosen-rejected={step1_chosen - step1_rejected:.4f} > {max_initial_sft_gap}"
        )

    return {
        "log_path": str(log_path),
        "n_logged_steps": len(rows),
        "tail_window": len(tail_rows),
        "step1_sft_chosen": _safe_round(step1_chosen, 4),
        "step1_sft_rejected": _safe_round(step1_rejected, 4),
        "tail_margin": _safe_round(tail_margin, 4),
        "tail_accuracy": _safe_round(tail_acc, 4),
        "tail_sft_chosen": _safe_round(tail_chosen, 4),
        "tail_sft_rejected": _safe_round(tail_rejected, 4),
        "non_finite_metrics": sorted(non_finite_keys),
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pair = sub.add_parser("pair-gate", help="Pre-train preference pair similarity and fence hygiene gate.")
    p_pair.add_argument("--pairs", type=Path, required=True)
    p_pair.add_argument("--min-char-sim", type=float, default=0.70)
    p_pair.add_argument("--max-changed-lines", type=float, default=20.0)
    p_pair.add_argument("--warn-only", action="store_true")

    p_log = sub.add_parser("train-log-gate", help="Pre-eval Halo SMPO train.log convergence gate.")
    p_log.add_argument("--log", type=Path, required=True)
    p_log.add_argument("--tail", type=int, default=10)
    p_log.add_argument("--min-margin", type=float, default=0.0)
    p_log.add_argument("--min-acc", type=float, default=0.65)
    p_log.add_argument("--warn-only", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "pair-gate":
        report = audit_pairs(
            args.pairs, min_char_sim=args.min_char_sim, max_changed_lines=args.max_changed_lines
        )
    else:
        report = audit_train_log(
            args.log, tail=args.tail, min_margin=args.min_margin, min_acc=args.min_acc
        )

    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"] and not args.warn_only:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
