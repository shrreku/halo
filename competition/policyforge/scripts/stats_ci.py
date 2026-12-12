"""Paired Base-vs-Candidate statistics from saved PolicyForge eval receipts. Offline, stdlib only, deterministic.

Reads `predictions.jsonl` (or `metrics.json`, family-level) for two arms and reports per suite
(`dev`, `screen-v2`, `real-statutes`, `dev-hard`, `policycompiler`):

* paired bootstrap 95% CI (default 10,000 resamples, fixed seed) on per-amendment B1 differences,
* exact two-sided binomial sign test over untied amendments with win/loss/tie counts,
* a per-edit-kind table (support, Base FN/FP, Candidate FN/FP, B1 delta) as JSON and Markdown.

Examples:
  stats_ci.py --base runs/base/eval --candidate runs/armb/eval --name "Arm B vs Base" --out-json s.json --out-md s.md
  stats_ci.py --spec docs/assets/stats_spec.json --var META_RUNS=/path/to/runs --out-md docs/assets/stats.md
"""

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass, field
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "policyforge.stats_ci/v1"
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20261210
SUITE_ORDER = ("dev", "screen-v2", "real-statutes", "dev-hard", "policycompiler")
SUITE_TITLES = {"dev": "Fresh Dev", "screen-v2": "Screen v2 (hand-written)", "real-statutes": "Real-statutes",
                "dev-hard": "Dev-hard", "policycompiler": "PolicyCompiler (external)"}
KIND_ORDER = ("boundary", "relax", "tighten", "exception", "override", "precedence", "rewrite")
KIND_LABELS = {"override": "override (precedence)", "rewrite": "rewrite (no-op)"}
TIE_EPS = 1e-12
# metrics.json keys holding per-benchmark summaries: (key, suite)
METRIC_BLOCKS = (("b1_screen_v2", "screen-v2"), ("b1_adjudicated", "real-statutes"))


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Unit:
    """One paired unit: an amendment (or policy, or family in metrics mode)."""
    id: str
    family: str | None = None
    edit_kind: str | None = None
    pairs: int = 0          # B1 pairs (or scored cases for policycompiler)
    passed: int = 0
    fn: int | None = 0      # missed reopenings / false denials
    fp: int | None = 0      # unnecessary reopenings / false approvals
    stable: int = 0         # rewrite stability cases that held
    stability_cases: int = 0
    cases_sha: str | None = None
    b1_override: float | None = None  # family-level metrics mode

    @property
    def b1(self):
        if self.b1_override is not None:
            return self.b1_override
        if self.pairs:
            return self.passed / self.pairs
        return None


@dataclass
class ArmSuite:
    units: dict = field(default_factory=dict)
    unit_kind: str = "amendment"
    totals: dict | None = None  # metrics-mode FN/FP totals


def classify(row):
    """Suite name of a predictions row, or None for rows that are not B1/PolicyCompiler results."""
    bench = row.get("benchmark")
    if bench == "b1":
        return row.get("split") or "dev"
    if bench == "b1_screen_v2":
        return "screen-v2"
    if bench == "b1_adjudicated":
        return "real-statutes"
    if bench is None and "policy_id" in row and "expected" in row:
        return "policycompiler"
    return None


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _merge(left, right):
    """Pool a second seed of the same amendment into one unit."""
    left.pairs += right.pairs
    left.passed += right.passed
    left.fn = None if left.fn is None or right.fn is None else left.fn + right.fn
    left.fp = None if left.fp is None or right.fp is None else left.fp + right.fp
    left.stable += right.stable
    left.stability_cases += right.stability_cases
    return left


def _b1_unit(row):
    pairs = row.get("pairs") or []
    stability = row.get("stability") or []
    return Unit(
        id=row["id"], family=row.get("family"), edit_kind=row.get("edit_kind"),
        pairs=len(pairs), passed=sum(bool(p["passed"]) for p in pairs),
        fn=sum(bool(p["missed_reopenings"]) for p in pairs),
        fp=sum(bool(p["unnecessary_reopenings"]) for p in pairs),
        stable=sum(bool(s) for s in stability), stability_cases=len(stability),
        cases_sha=_sha(row["cases"]) if "cases" in row else None,
    )


def expand_paths(path):
    """A file is used as is; a directory contributes every predictions.jsonl beneath it."""
    path = Path(path)
    if path.is_dir():
        found = sorted(path.rglob("predictions.jsonl"))
        if not found:
            raise ValueError(f"{path}: no predictions.jsonl found")
        return found
    if not path.is_file():
        raise ValueError(f"{path}: no such file")
    return [path]


def load_arm(paths):
    """Load one arm from predictions.jsonl files (rows pooled) or metrics.json files (family level)."""
    arm = {}
    policy_rows = {}
    for entry in paths:
        for path in expand_paths(entry):
            if path.name == "metrics.json":
                _load_metrics(path, arm)
                continue
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    suite = classify(row)
                    if suite is None:
                        continue
                    if suite == "policycompiler":
                        policy_rows.setdefault(row["policy_id"], []).append(row)
                        continue
                    unit = _b1_unit(row)
                    bucket = arm.setdefault(suite, ArmSuite()).units
                    if unit.id in bucket:
                        existing = bucket[unit.id]
                        if (existing.cases_sha and unit.cases_sha and existing.cases_sha != unit.cases_sha):
                            raise ValueError(f"{suite}/{unit.id}: seeds disagree on cases; cannot pool")
                        _merge(existing, unit)
                    else:
                        bucket[unit.id] = unit
    if policy_rows:
        arm["policycompiler"] = _policycompiler_suite(policy_rows)
    return arm


def _policycompiler_suite(by_policy):
    suite = ArmSuite(unit_kind="policy")
    for policy_id, rows in sorted(by_policy.items()):
        rows = sorted(rows, key=lambda r: r["case_index"])
        right = [r["predicted"] == r["expected"] and r["predicted"] is not None for r in rows]
        suite.units[policy_id] = Unit(
            id=policy_id, pairs=len(rows), passed=sum(right),
            fn=sum(not ok for ok, r in zip(right, rows) if r["expected"] == "ALLOW"),
            fp=sum(r["predicted"] == "ALLOW" for r in rows if r["expected"] != "ALLOW"),
            cases_sha=_sha([[r["case_index"], r["expected"]] for r in rows]),
        )
    return suite


def _load_metrics(path, arm):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    blocks = [(metrics.get("split") or "dev", metrics)] + [
        (suite, metrics[key]) for key, suite in METRIC_BLOCKS if metrics.get(key)]
    for suite, block in blocks:
        families = block.get("families") or {}
        if not families:
            continue
        target = arm.setdefault(suite, ArmSuite(unit_kind="family"))
        target.totals = {"fn": block.get("missed_reopenings"), "fp": block.get("unnecessary_reopenings")}
        for name, fam in families.items():
            target.units[name] = Unit(id=name, family=name, pairs=fam["pairs"], b1_override=fam["b1"],
                                      fn=None, fp=None)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def sign_test_p(wins, losses):
    """Exact two-sided binomial sign test on untied items (matches policyforge.eval.comparison)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(differences, *, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile 95% CI of the mean paired difference, resampling units with a fixed seed."""
    n = len(differences)
    if n == 0:
        return {"mean": None, "ci95": None, "samples": samples, "seed": seed, "n": 0}
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    return {"mean": sum(differences) / n,
            "ci95": [draws[int(q * (samples - 1))] for q in (0.025, 0.975)],
            "samples": samples, "seed": seed, "n": n}


def family_macro_b1(units):
    """Family-macro B1: pooled pair pass rate per family, averaged over families (the official B1)."""
    totals = {}
    for unit in units:
        if unit.pairs and unit.family is not None and unit.b1_override is None:
            seen = totals.setdefault(unit.family, [0, 0])
            seen[0] += unit.passed
            seen[1] += unit.pairs
        elif unit.b1_override is not None:
            totals.setdefault(unit.id, [unit.b1_override, 1])
    if not totals:
        return None
    return sum(p / n if n else 0.0 for p, n in totals.values()) / len(totals)


def _sum_or_none(values):
    values = list(values)
    return None if any(v is None for v in values) else sum(values)


def _arm_summary(suite, units):
    scored = [u for u in units if u.b1 is not None]
    macro = family_macro_b1(scored) if suite.unit_kind != "policy" else None
    pooled_pairs = sum(u.pairs for u in scored)
    summary = {
        "b1": macro if macro is not None else (sum(u.passed for u in scored) / pooled_pairs if pooled_pairs else None),
        "pairs": pooled_pairs,
        "fn": suite.totals["fn"] if suite.totals else _sum_or_none(u.fn for u in units if u.pairs),
        "fp": suite.totals["fp"] if suite.totals else _sum_or_none(u.fp for u in units if u.pairs),
    }
    stable_total = sum(u.stability_cases for u in units)
    if stable_total:
        summary["stability"] = sum(u.stable for u in units) / stable_total
        summary["stability_cases"] = stable_total
    if suite.unit_kind == "policy":
        summary["accuracy"] = summary.pop("b1")
    return summary


def _kind_rows(base, cand, ids):
    kinds = sorted({base.units[i].edit_kind for i in ids if base.units[i].edit_kind},
                   key=lambda k: (KIND_ORDER.index(k) if k in KIND_ORDER else len(KIND_ORDER), k))
    rows = []
    for kind in kinds:
        members = [i for i in ids if base.units[i].edit_kind == kind]
        row = {"edit_kind": kind, "label": KIND_LABELS.get(kind, kind), "amendments": len(members)}
        for name, arm in (("base", base), ("candidate", cand)):
            units = [arm.units[i] for i in members]
            if kind == "rewrite":
                cases = sum(u.stability_cases for u in units)
                row[name] = {"b1": (sum(u.stable for u in units) / cases) if cases else None,
                             "pairs": cases, "fn": None, "fp": cases - sum(u.stable for u in units),
                             "metric": "stability"}
            else:
                pairs = sum(u.pairs for u in units)
                row[name] = {"b1": (sum(u.passed for u in units) / pairs) if pairs else None, "pairs": pairs,
                             "fn": _sum_or_none(u.fn for u in units), "fp": _sum_or_none(u.fp for u in units),
                             "metric": "b1"}
        left, right = row["base"]["b1"], row["candidate"]["b1"]
        row["delta_b1"] = None if left is None or right is None else right - left
        row["pairs"] = row["base"]["pairs"]
        rows.append(row)
    return rows


def compare_suite(name, base, cand, *, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED, allow_subset=False):
    ids = sorted(set(base.units) & set(cand.units))
    if set(base.units) != set(cand.units) and not allow_subset:
        raise ValueError(f"{name}: arms cover different units "
                         f"({len(base.units)} base vs {len(cand.units)} candidate); matched runs required")
    if not ids:
        raise ValueError(f"{name}: no shared units")
    for unit_id in ids:
        left, right = base.units[unit_id].cases_sha, cand.units[unit_id].cases_sha
        if left and right and left != right:
            raise ValueError(f"{name}/{unit_id}: arms were scored on different cases")
    scored = [i for i in ids if base.units[i].b1 is not None and cand.units[i].b1 is not None]
    diffs = [cand.units[i].b1 - base.units[i].b1 for i in scored]
    wins = sum(d > TIE_EPS for d in diffs)
    losses = sum(d < -TIE_EPS for d in diffs)
    boot = paired_bootstrap(diffs, samples=samples, seed=seed)
    b_sum = _arm_summary(base, [base.units[i] for i in ids])
    c_sum = _arm_summary(cand, [cand.units[i] for i in ids])
    metric = "accuracy" if base.unit_kind == "policy" else "b1"
    b_val, c_val = b_sum.get(metric), c_sum.get(metric)
    return {
        "suite": name, "title": SUITE_TITLES.get(name, name), "unit": base.unit_kind, "units": len(ids),
        "scored_units": len(scored),
        "metric": metric, "base": b_sum, "candidate": c_sum,
        "delta": None if b_val is None or c_val is None else c_val - b_val,
        "paired_mean_diff": boot["mean"], "ci95": boot["ci95"],
        "bootstrap": {"samples": samples, "seed": seed, "unit": base.unit_kind, "scored_units": len(scored)},
        "wins": wins, "losses": losses, "ties": len(diffs) - wins - losses,
        "sign_test_p": sign_test_p(wins, losses),
        "edit_kinds": _kind_rows(base, cand, ids) if base.unit_kind == "amendment" else [],
    }


def compare_arms(base, cand, *, suites=None, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED, allow_subset=False):
    names = [s for s in SUITE_ORDER if s in base and s in cand]
    names += sorted((set(base) & set(cand)) - set(names))
    if suites:
        names = [s for s in names if s in suites]
    return {name: compare_suite(name, base[name], cand[name], samples=samples, seed=seed,
                                allow_subset=allow_subset) for name in names}


# ---------------------------------------------------------------------------
# Receipt verification and reports
# ---------------------------------------------------------------------------

def verify_against_metrics(predictions):
    """Recompute B1/FN/FP from predictions with the canonical scorer and compare to the sibling metrics.json."""
    path = Path(predictions)
    sibling = path.with_name("metrics.json")
    if not sibling.is_file():
        return {"checked": False, "reason": "no sibling metrics.json"}
    sys.path.insert(0, str(ROOT))
    try:
        from policyforge.eval.b1 import summarize
    except ImportError as error:  # pragma: no cover - only outside the repo
        return {"checked": False, "reason": f"policyforge unavailable: {error}"}
    metrics = json.loads(sibling.read_text(encoding="utf-8"))
    by_bench = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("benchmark") in ("b1", "b1_screen_v2", "b1_adjudicated"):
                by_bench.setdefault(row["benchmark"], []).append(row)
    diffs, compared = [], 0
    for bench, rows in sorted(by_bench.items()):
        block = metrics if bench == "b1" else metrics.get(bench)
        if not block:
            continue
        got = summarize(rows)
        for key in ("b1", "missed_reopenings", "unnecessary_reopenings", "pair_count"):
            compared += 1
            if block.get(key) is None or abs(block[key] - got[key]) > 1e-9:
                diffs.append(f"{bench}.{key}: metrics {block.get(key)} vs recomputed {got[key]}")
    return {"checked": True, "ok": not diffs, "compared": compared, "diffs": diffs}


def _file_receipt(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    short = "/".join(path.parts[-3:])
    return {"file": short, "sha256": digest}


def run_comparison(name, base_paths, cand_paths, *, base_label="Base", candidate_label="Candidate", key=None,
                   suites=None, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED, verify=True, allow_subset=False):
    files = {"base": [p for e in base_paths for p in expand_paths(e)],
             "candidate": [p for e in cand_paths for p in expand_paths(e)]}
    result = {
        "name": name, "key": key, "base_label": base_label, "candidate_label": candidate_label,
        "inputs": {side: [{**_file_receipt(p), **({"verification": verify_against_metrics(p)}
                                                   if verify and p.name == "predictions.jsonl" else {})}
                          for p in paths] for side, paths in files.items()},
        "suites": compare_arms(load_arm(base_paths), load_arm(cand_paths), suites=suites, samples=samples,
                               seed=seed, allow_subset=allow_subset),
    }
    return result


def build_report(comparisons, matrices=None):
    return {"schema": SCHEMA, "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "ci": 0.95,
                                            "method": "percentile, paired by unit"},
            "comparisons": comparisons, "matrices": matrices or {}}


def verification_failures(report):
    return [f"{c['name']}: {item['file']}: {d}" for c in report["comparisons"]
            for side in c["inputs"].values() for item in side
            for d in (item.get("verification") or {}).get("diffs", [])]


def _fmt_b1(value):
    return "—" if value is None else f"{value:.4f}".lstrip("0") if value < 1 else f"{value:.4f}"


def _pts(value, signed=True):
    return "—" if value is None else f"{value * 100:+.1f}" if signed else f"{value * 100:.1f}"


def _fnfp(arm):
    return "—" if arm["fn"] is None else f"{arm['fn']}/{arm['fp']}"


def _p(value):
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _ordered_suites(comp):
    """Suites in canonical order, independent of dict order (stats.json is written with sorted keys)."""
    rank = {name: i for i, name in enumerate(SUITE_ORDER)}
    return [s for _, s in sorted(comp["suites"].items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0]))]


def _render_summary_table(suites, base, cand, *, policy):
    metric_col = "Acc" if policy else "B1"
    err_col = "missed/false ALLOW" if policy else "FN/FP"
    lines = [
        f"| Suite | Units (scored) | {base} {metric_col} · {err_col} | {cand} {metric_col} · {err_col} | Δ {metric_col} (pt) | 95% CI of paired unit diff (pt) | W / L / T | Sign-test p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for suite in suites:
        key = suite["metric"]
        ci = "—" if suite["ci95"] is None else f"[{_pts(suite['ci95'][0])}, {_pts(suite['ci95'][1])}]"
        scored = suite.get("scored_units", suite["wins"] + suite["losses"] + suite["ties"])
        unit_cell = (f"{suite['units']} {suite['unit']}s" if scored == suite["units"]
                     else f"{suite['units']} {suite['unit']}s ({scored} scored)")
        lines.append(
            f"| {suite['title']} | {unit_cell} | {_fmt_b1(suite['base'][key])} · {_fnfp(suite['base'])} | "
            f"{_fmt_b1(suite['candidate'][key])} · {_fnfp(suite['candidate'])} | {_pts(suite['delta'])} | {ci} | "
            f"{suite['wins']} / {suite['losses']} / {suite['ties']} | {_p(suite['sign_test_p'])} |")
    return lines


def render_markdown(report):
    out = []
    for comp in report["comparisons"]:
        base, cand = comp["base_label"], comp["candidate_label"]
        suites = _ordered_suites(comp)
        b1_suites = [s for s in suites if s["unit"] != "policy"]
        policy_suites = [s for s in suites if s["unit"] == "policy"]
        notes = []
        if b1_suites:
            notes.append("FN = missed reopenings, FP = unnecessary reopenings.")
        if policy_suites:
            notes.append("PolicyCompiler: case accuracy (Acc); missed ALLOW includes invalid/null predictions on ALLOW cases, false ALLOW counts explicit ALLOW predictions on DENY cases.")
        out += [f"## {comp['name']}", "",
                f"Paired bootstrap: {report['bootstrap']['samples']:,} resamples, seed {report['bootstrap']['seed']}, "
                "equal-weight mean over scored paired units (excluding rewrite-only amendments with no B1 pairs); "
                "headline Δ is family-macro B1 (or case accuracy for PolicyCompiler) in points (pt). "
                f"Sign test is exact, two-sided, over untied scored units. {' '.join(notes)}", ""]
        if b1_suites:
            out += _render_summary_table(b1_suites, base, cand, policy=False)
            out.append("")
        if policy_suites:
            out += _render_summary_table(policy_suites, base, cand, policy=True)
            out.append("")
        for suite in suites:
            if not suite["edit_kinds"]:
                continue
            out += [f"### {suite['title']}: per-edit-kind breakdown, pair-pooled ({base} → {cand})", "",
                    f"| Edit kind | Support (amend. / pairs) | {base} FN/FP | {cand} FN/FP | {base} B1 (pooled) | {cand} B1 (pooled) | Δ B1 (pt) |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
            for row in suite["edit_kinds"]:
                note = " †" if row["edit_kind"] == "rewrite" else ""
                out.append(f"| {row['label']}{note} | {row['amendments']} / {row['pairs']} | {_fnfp(row['base'])} | "
                           f"{_fnfp(row['candidate'])} | {_fmt_b1(row['base']['b1'])} | {_fmt_b1(row['candidate']['b1'])} | "
                           f"{_pts(row['delta_b1'])} |")
            if any(r["edit_kind"] == "rewrite" for r in suite["edit_kinds"]):
                out += ["", "† Rewrite amendments change wording, not behaviour: the B1 column is the stability rate "
                        "(share of cases whose old and new compiled decisions stay correct and identical), FN is n/a "
                        "and FP counts unstable cases."]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def edit_kind_matrix(suite, arms):
    """Edit kind x checkpoint cells (pair-pooled B1, FN, FP) over the units every arm scored on `suite`."""
    present = {label: arm[suite] for label, arm in arms.items() if suite in arm}
    if len(present) != len(arms):
        missing = sorted(set(arms) - set(present))
        raise ValueError(f"{suite}: no results for {missing}")
    shared = set.intersection(*(set(a.units) for a in present.values()))
    first = next(iter(present.values()))
    ids = sorted(shared)
    kinds = sorted({first.units[i].edit_kind for i in ids if first.units[i].edit_kind and first.units[i].edit_kind != "rewrite"},
                   key=lambda k: (KIND_ORDER.index(k) if k in KIND_ORDER else len(KIND_ORDER), k))
    cells = {}
    for label, arm in present.items():
        cells[label] = {}
        for kind in kinds:
            units = [arm.units[i] for i in ids if first.units[i].edit_kind == kind]
            pairs = sum(u.pairs for u in units)
            cells[label][kind] = {"amendments": len(units), "pairs": pairs,
                                  "b1": sum(u.passed for u in units) / pairs if pairs else None,
                                  "fn": _sum_or_none(u.fn for u in units), "fp": _sum_or_none(u.fp for u in units)}
    return {"suite": suite, "arms": list(present), "kinds": kinds,
            "labels": {k: KIND_LABELS.get(k, k) for k in kinds}, "cells": cells}


INJECT_BLOCK = re.compile(r"(<!-- stats:(?P<spec>[\w:.\-]+) -->)(?P<body>.*?)(<!-- /stats:(?P=spec) -->)", re.S)


def _section(comp, parts):
    """Markdown for one comparison: 'summary', or 'edit-kinds:<suite>'."""
    single = {**comp, "suites": comp["suites"]}
    if parts[0] == "summary":
        text = render_markdown(build_report([single]))
        return text.split("### ")[0].split("\n", 2)[2].strip() + "\n"
    if parts[0] == "edit-kinds" and len(parts) == 2 and parts[1] in comp["suites"]:
        only = {**comp, "suites": {parts[1]: comp["suites"][parts[1]]}}
        text = render_markdown(build_report([only]))
        return "### " + text.split("### ", 1)[1].strip() + "\n"
    raise ValueError(f"unknown stats section {':'.join(parts)!r}")


def inject_markdown(text, report):
    """Replace `<!-- stats:KEY:summary -->...<!-- /stats:KEY:summary -->` blocks; unknown keys are left untouched."""
    by_key = {c["key"]: c for c in report["comparisons"] if c.get("key")}

    def replace(match):
        key, *parts = match["spec"].split(":")
        if key not in by_key:
            return match.group(0)
        return f"{match.group(1)}\n{_section(by_key[key], parts or ['summary'])}{match.group(4)}"

    return INJECT_BLOCK.sub(replace, text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _expand_vars(text, variables):
    for key, value in variables.items():
        text = text.replace("{" + key + "}", value)
    if "{" in text and "}" in text:
        raise ValueError(f"unresolved placeholder in {text!r}; pass --var NAME=PATH")
    return text


def comparisons_from_spec(spec_path, variables):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    comparisons = [{"name": c["name"], "key": c.get("key"),
                    "base": [_expand_vars(p, variables) for p in c["base"]],
                    "candidate": [_expand_vars(p, variables) for p in c["candidate"]],
                    "base_label": c.get("base_label", "Base"), "candidate_label": c.get("candidate_label", "Candidate"),
                    "suites": c.get("suites")} for c in spec["comparisons"]]
    matrices = [{"key": m["key"], "suite": m["suite"],
                 "arms": [(a["label"], [_expand_vars(p, variables) for p in a["paths"]]) for a in m["arms"]]}
                for m in spec.get("matrices", [])]
    return comparisons, matrices


def run_matrix(matrix):
    return edit_kind_matrix(matrix["suite"], {label: load_arm(paths) for label, paths in matrix["arms"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", action="append", default=[], help="Base predictions.jsonl / metrics.json / run dir")
    parser.add_argument("--candidate", action="append", default=[], help="Candidate predictions or dir")
    parser.add_argument("--name", default="Candidate vs Base")
    parser.add_argument("--base-label", default="Base")
    parser.add_argument("--candidate-label", default="Candidate")
    parser.add_argument("--spec", type=Path, help="JSON file listing comparisons (paths may use {VAR})")
    parser.add_argument("--var", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--suite", action="append", help="restrict to these suites")
    parser.add_argument("--samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--allow-subset", action="store_true", help="intersect unmatched units instead of failing")
    parser.add_argument("--no-verify", action="store_true", help="skip recomputing B1 against sibling metrics.json")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--inject", type=Path, nargs="*", default=[], metavar="FILE",
                        help="rewrite <!-- stats:KEY:summary --> blocks in these Markdown files")
    args = parser.parse_args(argv)
    try:
        variables = dict(item.split("=", 1) for item in args.var)
        matrices = []
        if args.spec:
            specs, matrices = comparisons_from_spec(args.spec, variables)
        elif args.base and args.candidate:
            specs = [{"name": args.name, "key": None, "base": args.base, "candidate": args.candidate,
                      "base_label": args.base_label, "candidate_label": args.candidate_label, "suites": args.suite}]
        else:
            parser.error("give --spec, or --base and --candidate")
        report = build_report([
            run_comparison(s["name"], s["base"], s["candidate"], base_label=s["base_label"],
                           candidate_label=s["candidate_label"], key=s["key"], suites=args.suite or s.get("suites"),
                           samples=args.samples, seed=args.seed, verify=not args.no_verify,
                           allow_subset=args.allow_subset)
            for s in specs], {m["key"]: run_matrix(m) for m in matrices})
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"stats_ci: {error}\n")
    failures = verification_failures(report)
    if failures:
        for failure in failures:
            print(f"VERIFY MISMATCH {failure}", file=sys.stderr)
        return 2
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    markdown = render_markdown(report)
    for target in args.inject:
        target.write_text(inject_markdown(target.read_text(encoding="utf-8"), report), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
