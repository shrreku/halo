#!/usr/bin/env python3
"""Post-filter AST and skill coverage audit for any SMPO/DPO `train.jsonl` (ALL-TRACKS Operating Rule #1).

Counts what the trainer will actually see after every filter, not what the generator intended:

* single parseable fence in chosen (exactly one fence holding Python code: it parses, is not pure JSON and is
  not a bare expression, so a bare ```` ``` ```` JSON object never counts);
* chosen and rejected AST features: `with_for`, `for_range`, `nested_for`, `while`, comprehensions, merged over
  EVERY fenced block (draft + final replies included). A fence that does not parse, or is left unclosed, is
  counted in `unparseable_code_fences` and searched with a `\bwhile\b` fallback, so a malformed reply can never
  hide a `while` from the gate;
* identical chosen/rejected `Clauses:` preamble fraction (the `SMPO_IDENTICAL_PREAMBLE` heuristic);
* conditional P(positive | optional field present) vs absent, from row witnesses (`witness`) or RL payloads
  (`answer`); rows without either are reported as unavailable;
* proxy token-length percentiles (regex word/punctuation pieces, no model tokenizer);
* family attrition against an optional pre-filter raw JSONL.

Gates (exit 2 on failure): `while` in any chosen program, identical-preamble fraction above
`--max-identical-preamble-frac`, and optional minimum counts for `for_range` / `nested_for`.

    .venv/bin/python scripts/audit_mix_coverage.py runs/<run>/train.jsonl [--raw raw.jsonl] [--out audit.json]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path
from textwrap import dedent
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.data_factory.bounded_iteration import (  # noqa: E402
    ast_features, completion_text, proxy_tokens,
)
from policyforge.rsi.preflight import _preamble  # noqa: E402

FEATURES = ("with_for", "for_range", "nested_for", "while", "comprehension")
REPORTED = (*FEATURES, "unparseable_code_fences")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([\w+.-]*)[^\n]*$", re.MULTILINE)
_WHILE = re.compile(r"\bwhile\b")
_PY_LABELS = frozenset({"python", "py", "python3"})
_CODE_LIKE = re.compile(r"\b(?:def|return|for|while|if|import|lambda)\b")
POSITIVE_WORDS = ("allow", "approve", "accept", "permit", "grant", "eligible", "pass", "release", "ok", "keep",
                  "complete", "clear", "in_service", "standard", "retain")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _family(row: dict) -> str:
    for key in ("family", "template", "bucket", "source", "corpus"):
        if isinstance(row.get(key), str) and row[key]:
            return row[key]
    return "unknown"


def fenced_blocks(text: str) -> list[tuple[str, str, bool]]:
    """Every fenced block as (label, body, closed). An opening fence never closed yields its tail, unclosed."""
    text = text.replace("\r\n", "\n")
    blocks: list[tuple[str, str, bool]] = []
    opening = None
    for match in _FENCE.finditer(text):
        if opening is None:
            opening = match
        elif match[1][0] == opening[1][0] and len(match[1]) >= len(opening[1]) and not match[2]:
            blocks.append((opening[2].lower(), text[opening.end():match.start()], True))
            opening = None
    if opening is not None:
        blocks.append((opening[2].lower(), text[opening.end():], False))
    return blocks


def _is_json(source: str) -> bool:
    try:
        json.loads(source)
    except ValueError:
        return False
    return True


def _python_module(body: str) -> ast.Module | None:
    """The parsed block when it is Python code: parses, is not pure JSON, and is not only bare expressions."""
    source = dedent(body).strip()
    if not source or _is_json(source):
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    if all(isinstance(node, ast.Expr) for node in tree.body):
        return None
    return tree


def code_features(text: str) -> dict[str, Any]:
    """AST features merged over every fenced block, plus a `while` regex over unparseable or unclosed code fences.

    A closed fence counts as code when it parses as Python (not JSON, not bare expressions), or when it is
    labelled python/py, or unlabelled and code-like. Unclosed fences always count: they are malformed and the
    trainer still sees their tokens.
    """
    feats: dict[str, Any] = dict.fromkeys(FEATURES, False)
    feats["unparseable_code_fences"] = 0
    for label, body, closed in fenced_blocks(text):
        source = dedent(body).strip()
        if not source or (closed and _is_json(source)):
            continue
        tree = _python_module(source)
        if tree is not None:
            got = ast_features(source)
            for key in FEATURES:
                feats[key] = feats[key] or got[key]
            if closed:
                continue
        elif closed and not (label in _PY_LABELS or (not label and _CODE_LIKE.search(source))):
            continue
        feats["unparseable_code_fences"] += 1
        feats["while"] = feats["while"] or bool(_WHILE.search(source))
    return feats


def _single_parseable_fence(text: str) -> bool:
    blocks = fenced_blocks(text)
    return len(blocks) == 1 and blocks[0][2] and _python_module(blocks[0][1]) is not None


def _positive_label(outputs: list, hint: str | None) -> str | None:
    if hint is not None:
        return hint
    if not isinstance(outputs, list) or len(outputs) != 2 or outputs == ["number"]:
        return None
    hits = [o for o in outputs if isinstance(o, str) and any(w in o.lower() for w in POSITIVE_WORDS)]
    return hits[0] if len(hits) == 1 else None


def _witnesses(row: dict) -> tuple[list[dict], list, str | None, list[str]] | None:
    """(cases, truth, positive label, optional field names) from `witness` or an RL `answer` payload."""
    w = row.get("witness")
    if isinstance(w, dict) and w.get("cases"):
        if not _aligned(w.get("cases"), w.get("truth")):
            return None
        opt = [w["optional_field"]] if w.get("optional_field") else []
        return w["cases"], w["truth"], _positive_label(w.get("outputs"), w.get("positive_output")), opt
    answer = row.get("answer")
    if isinstance(answer, str):
        try:
            data = json.loads(answer)
        except json.JSONDecodeError:
            return None
        if isinstance(data, dict) and data.get("cases") and _aligned(data.get("cases"), data.get("truth")):
            prompt = " ".join(m.get("content", "") for m in row.get("prompt", []) if isinstance(m, dict))
            opt = sorted({k for case in data["cases"] for k in case
                          if any(c.get(k) is None for c in data["cases"])} |
                         {k for k in _optional_from_prompt(prompt)})
            return data["cases"], data["truth"], _positive_label(data.get("outputs"), None), opt
    return None


def _aligned(cases: Any, truth: Any) -> bool:
    return (isinstance(cases, list) and isinstance(truth, list) and len(cases) == len(truth)
            and all(isinstance(c, dict) for c in cases))


def _optional_from_prompt(prompt: str) -> set[str]:
    """Optional field names from the JSON view in the prompt; braces in prose before the view are skipped."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", prompt):
        try:
            view, _end = decoder.raw_decode(prompt, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(view, dict) and isinstance(view.get("fields"), list):
            return {f["name"] for f in view["fields"] if isinstance(f, dict) and isinstance(f.get("name"), str)
                    and "optional" in str(f.get("description", "")).lower()}
    return set()


def conditional_balance(rows: list[dict]) -> dict[str, Any]:
    tally = {True: [0, 0], False: [0, 0]}
    binary_rows = unavailable = 0
    for row in rows:
        got = _witnesses(row)
        if got is None:
            unavailable += 1
            continue
        cases, truth, positive, optional = got
        if positive is None or not optional:
            continue
        binary_rows += 1
        for case, label in zip(cases, truth):
            present = any(case.get(name) is not None for name in optional)
            tally[present][0] += int(label == positive)
            tally[present][1] += 1

    def frac(pair):
        return round(pair[0] / pair[1], 4) if pair[1] else None

    present, absent = frac(tally[True]), frac(tally[False])
    return {"binary_rows": binary_rows, "rows_without_witnesses": unavailable,
            "p_pos_given_opt_present": present, "p_pos_given_opt_absent": absent,
            "gap": None if present is None or absent is None else round(abs(present - absent), 4),
            "cases_opt_present": tally[True][1], "cases_opt_absent": tally[False][1]}


def _percentiles(values: list[int]) -> dict[str, Any]:
    if not values:
        return {}
    vals = sorted(values)
    pick = lambda q: vals[min(len(vals) - 1, int(q * (len(vals) - 1) + 0.5))]  # noqa: E731
    return {"mean": round(sum(vals) / len(vals), 2), "p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9),
            "p99": pick(0.99), "max": vals[-1]}


def audit_rows(rows: list[dict], raw_rows: list[dict] | None = None) -> dict[str, Any]:
    n = len(rows)
    counts = {side: Counter() for side in ("chosen", "rejected")}
    single = with_preamble = identical = 0
    lengths: dict[str, list[int]] = {"prompt": [], "chosen": [], "rejected": []}
    for row in rows:
        texts = {side: completion_text(row.get(side)) for side in ("chosen", "rejected")}
        single += _single_parseable_fence(texts["chosen"])
        for side, text in texts.items():
            feats = code_features(text)
            counts[side].update(k for k in FEATURES if feats[k])
            counts[side]["unparseable_code_fences"] += int(feats["unparseable_code_fences"] > 0)
            lengths[side].append(proxy_tokens(text))
        prompt = row.get("prompt")
        prompt_text = prompt if isinstance(prompt, str) else " ".join(
            m.get("content", "") for m in prompt or [] if isinstance(m, dict))
        lengths["prompt"].append(proxy_tokens(prompt_text))
        c_pre, r_pre = _preamble(texts["chosen"]), _preamble(texts["rejected"])
        if c_pre and r_pre:
            with_preamble += 1
            identical += c_pre == r_pre

    def stat(count: int) -> dict[str, Any]:
        return {"count": count, "frac": round(count / n, 4) if n else 0.0}

    report: dict[str, Any] = {
        "accepted": n,
        "single_parseable_fence": stat(single),
        "chosen": {k: stat(counts["chosen"][k]) for k in REPORTED},
        "rejected": {k: stat(counts["rejected"][k]) for k in REPORTED},
        "pairs_with_preamble": with_preamble,
        "identical_preamble_frac": round(identical / with_preamble, 4) if with_preamble else 0.0,
        "conditional_balance": conditional_balance(rows),
        "token_proxy": {k: _percentiles(v) for k, v in lengths.items()},
        "token_proxy_note": "regex word/punctuation pieces; not a model tokenizer",
    }
    if raw_rows is not None:
        raw, kept = Counter(map(_family, raw_rows)), Counter(map(_family, rows))
        report["raw"] = len(raw_rows)
        report["family_attrition"] = {
            fam: {"raw": raw[fam], "accepted": kept[fam],
                  "attrition": round(1 - kept[fam] / raw[fam], 4) if raw[fam] else 0.0}
            for fam in sorted(raw | kept)}
    return report


def gate(report: dict[str, Any], *, max_identical_preamble_frac: float, min_for_range: int,
         min_nested_for: int) -> list[str]:
    failures = []
    if report["chosen"]["while"]["count"]:
        failures.append(f"while_in_chosen={report['chosen']['while']['count']} (must be 0; includes the regex "
                        f"fallback over {report['chosen']['unparseable_code_fences']['count']} rows with "
                        "unparseable/unclosed code fences)")
    if report["identical_preamble_frac"] > max_identical_preamble_frac + 1e-9:
        failures.append(f"identical_preamble_frac={report['identical_preamble_frac']} > {max_identical_preamble_frac}")
    if report["chosen"]["for_range"]["count"] < min_for_range:
        failures.append(f"for_range={report['chosen']['for_range']['count']} < {min_for_range}")
    if report["chosen"]["nested_for"]["count"] < min_nested_for:
        failures.append(f"nested_for={report['chosen']['nested_for']['count']} < {min_nested_for}")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("train", type=Path, help="Accepted (post-filter) preference JSONL.")
    parser.add_argument("--raw", type=Path, default=None, help="Optional pre-filter JSONL for family attrition.")
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON report here.")
    parser.add_argument("--max-identical-preamble-frac", type=float, default=0.25)
    parser.add_argument("--min-for-range", type=int, default=0)
    parser.add_argument("--min-nested-for", type=int, default=0)
    args = parser.parse_args(argv)
    report = audit_rows(_read_jsonl(args.train), _read_jsonl(args.raw) if args.raw else None)
    failures = gate(report, max_identical_preamble_frac=args.max_identical_preamble_frac,
                    min_for_range=args.min_for_range, min_nested_for=args.min_nested_for)
    report["gate"] = {"ok": not failures, "failures": failures}
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
