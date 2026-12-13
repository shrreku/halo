"""Static validation and isolated execution of rules."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If, ast.IfExp, ast.For, ast.Break,
    ast.Continue, ast.Pass, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Compare, ast.BoolOp,
    ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Slice, ast.Call, ast.Attribute, ast.List,
    ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.keyword, ast.Lambda, ast.JoinedStr, ast.FormattedValue, ast.Starred,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Pow, ast.BitOr, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)
SAFE_BUILTINS = ("abs", "all", "any", "bool", "dict", "float", "int", "len", "list", "max", "min", "range",
                 "round", "set", "sorted", "str", "sum", "tuple", "enumerate", "zip", "isinstance")
SAFE_METHODS = (
    "get", "lower", "upper", "strip", "startswith", "endswith", "keys", "values", "items", "count",
    "append", "extend", "add", "discard", "remove", "pop", "clear", "copy", "sort", "reverse",
    "update", "setdefault", "replace", "split", "rsplit", "join", "lstrip", "rstrip", "title",
    "isdigit", "isalpha", "isalnum", "index", "find",
)
MAX_SOURCE_CHARS = 8000
RUNNER = Path(__file__).with_name("_runner.py")


class RuleError(ValueError):
    pass


@dataclass
class RuleResult:
    ok: bool
    outputs: list
    case_errors: list = field(default_factory=list)
    error: str | None = None
    line_traces: list[list[int]] | None = None


def validate(source: str) -> ast.Module:
    """Parse and check the rule; raise RuleError naming the first problem."""
    if len(source) > MAX_SOURCE_CHARS:
        raise RuleError(f"rule longer than {MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise RuleError(f"syntax error: {error.msg} (line {error.lineno})") from None
    if not any(isinstance(node, ast.FunctionDef) and node.name == "decide" for node in tree.body):
        raise RuleError("rule must define decide(case)")
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise RuleError(f"{type(node).__name__} is not allowed")
        if ((isinstance(node, ast.Name) and node.id.startswith("_"))
                or (isinstance(node, ast.arg) and node.arg.startswith("_"))
                or (isinstance(node, ast.FunctionDef) and node.name.startswith("_"))):
            raise RuleError("private and dunder names are not allowed")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in SAFE_METHODS:
                raise RuleError(f"attribute .{node.attr} is not allowed (dunder or unsafe)")
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            raise RuleError("decorators are not allowed")
        if isinstance(node, ast.arguments) and (node.vararg or node.kwarg):
            raise RuleError("variadic parameters (*args and **kwargs) are not allowed")
        if isinstance(node, ast.Call):
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                    keyword.arg is None for keyword in node.keywords):
                raise RuleError("argument unpacking is not allowed in calls")
            if isinstance(node.func, ast.Name) and node.func.id not in SAFE_BUILTINS:
                if node.func.id not in defined or node.func.id in {"eval", "exec"}:
                    raise RuleError(f"call to {node.func.id} is not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, complex)):
            raise RuleError("bytes and complex constants are not allowed")
    return tree


def run_rule(
    source: str,
    cases: list[dict],
    per_case_seconds: float = 0.5,
    total_seconds: float = 20.0,
    trace_lines: bool = False,
) -> RuleResult:
    """Run decide(case) on every case in an isolated interpreter. Never raises for rule faults."""
    try:
        validate(source)
    except RuleError as error:
        return RuleResult(ok=False, outputs=[None] * len(cases), case_errors=[str(error)] * len(cases), error=str(error))
    request: dict[str, object] = {
        "source": source,
        "cases": cases,
        "per_case_seconds": per_case_seconds,
        "safe_builtins": SAFE_BUILTINS,
    }
    if trace_lines:
        request["trace_lines"] = True
    payload = json.dumps(request)
    try:
        completed = subprocess.run([sys.executable, "-I", "-S", str(RUNNER)], input=payload, text=True,
                                   capture_output=True, timeout=total_seconds)
    except subprocess.TimeoutExpired:
        message = f"total timeout after {total_seconds}s"
        return RuleResult(ok=False, outputs=[None] * len(cases), case_errors=[message] * len(cases), error=message)
    try:
        report = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        message = f"runner failed: {completed.stderr.strip()[-300:] or 'no output'}"
        return RuleResult(ok=False, outputs=[None] * len(cases), case_errors=[message] * len(cases), error=message)
    if report.get("error"):
        return RuleResult(ok=False, outputs=[None] * len(cases), case_errors=[report["error"]] * len(cases),
                          error=report["error"])
    return RuleResult(
        ok=True,
        outputs=report["outputs"],
        case_errors=report["errors"],
        line_traces=report.get("line_traces") if trace_lines else None,
    )
