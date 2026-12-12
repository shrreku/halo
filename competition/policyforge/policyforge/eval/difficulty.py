"""Structural difficulty profile of a policy amendment (reference-program and prose features).

Pure functions over `Amendment`; used to compare FRESH-ECFR waves and to gate Wave 2 selection.
"""

from __future__ import annotations

import ast
import re
import statistics

from policyforge.world.types import Amendment, PolicyVersion

_DATE_WORDS = re.compile(r"\b(date|effective|period|deadline|days?|months?|years?|before|after|on or after|fiscal|quarter)\b", re.I)
_XREF = re.compile(r"(paragraph\s*\(|§\s*\d|\bsection\s+\d|\bsubpart\b|\bsubparagraph\b|\bapplies\b.*\bparagraph\b|\bClause\s+\d|\brule\s+\d)", re.I)
_PRECEDENCE = re.compile(r"(in order|first matching|first rule|takes precedence|notwithstanding|overrides?|regardless of|unless|except)", re.I)
_CLAUSE_MARK = re.compile(r"(?:^|\n|\s)(?:\d+[.)]|\([a-z0-9]{1,3}\)|rule\s+\d+)\s", re.I)


def _depth(node: ast.AST, level: int = 0) -> int:
    deepest = level
    for child in ast.iter_child_nodes(node):
        step = level + 1 if isinstance(child, (ast.If, ast.For)) else level
        deepest = max(deepest, _depth(child, step))
    return deepest


def version_profile(version: PolicyVersion) -> dict:
    tree = ast.parse(version.reference)
    numbers = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    }
    branches = sum(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(tree))
    boolops = sum(isinstance(n, ast.BoolOp) for n in ast.walk(tree))
    returns = sum(isinstance(n, ast.Return) for n in ast.walk(tree))
    arithmetic = sum(
        isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Mult, ast.FloorDiv, ast.Mod, ast.Add, ast.Sub, ast.Div))
        for n in ast.walk(tree)
    )
    text = version.text
    sentences = [s for s in re.split(r"(?<=[.;])\s+", text) if len(s.strip()) > 12]
    return {
        "branches": branches,
        "boolops": boolops,
        "returns": returns,
        "numeric_constants": len(numbers),
        "arithmetic_ops": arithmetic,
        "nesting": _depth(tree),
        "fields": len(version.schema),
        "numeric_fields": sum(f.type in ("int", "float") for f in version.schema),
        "enum_values": sum(len(f.values or []) for f in version.schema if f.type == "enum"),
        "outputs": 1 if version.outputs == ["number"] else len(version.outputs),
        "numeric_output": version.outputs == ["number"],
        "clauses": max(len(_CLAUSE_MARK.findall(text)), returns),
        "sentences": len(sentences),
        "words": len(text.split()),
        "date_logic": bool(_DATE_WORDS.search(" ".join([text] + [f.name + " " + f.description for f in version.schema]))),
        "cross_reference": bool(_XREF.search(text)),
        "precedence": bool(_PRECEDENCE.search(text)),
    }


def amendment_profile(amendment: Amendment) -> dict:
    old, new = version_profile(amendment.old), version_profile(amendment.new)
    both = {k: max(old[k], new[k]) if isinstance(old[k], (int, float)) and not isinstance(old[k], bool) else (old[k] or new[k])
            for k in old}
    both["complexity"] = (
        both["branches"] + both["boolops"] + both["numeric_constants"] + 2 * both["nesting"]
        + both["fields"] + int(both["date_logic"]) + int(both["cross_reference"]) + int(both["precedence"])
    )
    return both


def summarize_profiles(profiles: list[dict]) -> dict:
    if not profiles:
        return {"items": 0}
    keys = ("branches", "boolops", "returns", "numeric_constants", "arithmetic_ops", "nesting", "fields",
            "numeric_fields", "clauses", "sentences", "words", "complexity")
    out = {"items": len(profiles)}
    for key in keys:
        vals = [p[key] for p in profiles]
        out[key] = {"mean": round(statistics.fmean(vals), 2), "median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    for key in ("date_logic", "cross_reference", "precedence", "numeric_output"):
        out[key] = sum(bool(p[key]) for p in profiles)
    return out
