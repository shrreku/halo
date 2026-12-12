"""RSI-V3 anti-comment-loop SMPO generator (96 C1-verified pairs across 8 novel domains).

Targets the single dominant failure mode diagnosed in Gemma-4-26B-A4B M3-A (`42/48` = `87.5%`
of `dev-hard` non-executable completions): suppressed `<|channel>thought` reasoning leaking
inside `def decide(case):` as inline Python `# Wait, ...` / `# Let me check ...` / `# Actually, ...`
comment-backtracking loops until exhausting the 1024-token generation cap or talking the model
into off-by-one/boundary bugs.

Emits 96 deterministic, C1-verified SMPO pairs across 8 brand-new CC0-1.0 domains and 4 complex
templates (24 pairs per template):
  1. `multiband_started_vs_complete_tariff` (24): multi-band started-vs-complete block tariffs
  2. `periodic_blackout_phase_align` (24): periodic recurring maintenance/blackout windows with phase alignment
  3. `multitier_override_chain` (24): multi-tier override & exception precedence chains
  4. `compound_threshold_surcharge` (24): compound stacked threshold + surcharge/eligibility rules

Every `chosen` completion is:
  - Strictly ZERO Python comments (`count_python_comments(code) == 0` via `tokenize.COMMENT`)
  - Concise (`proxy_tokens(chosen) < 180`), zero preamble, zero `while` loops
  - 100% C1-verified (`run_rule` passes >= 40 positive/negative/boundary witnesses against oracle)

Every `rejected` completion contains realistic inline `# Wait, ...` / `# Let me check ...` /
`# Actually, ...` Python comment-backtracking loops inside `def decide(case):`, split 50/50:
  - `truncated_comment_loop` (48): verbose unclosed inline comment loops (600..900 proxy tokens)
    that fail C1/fence extraction before closing ```
  - `comment_ramble_bug` (48): comment-rambling blocks that talk themselves into a genuine
    off-by-one/boundary/precedence semantic bug verified to fail C1 witnesses
"""

from __future__ import annotations

import ast
import io
import math
import re
import tokenize
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from random import Random
from typing import Any

from policyforge.data_factory.hygiene import validate_chosen_code_reply
from policyforge.data_factory.sources import (
    EVAL_SPLITS,
    FRESH_ECFR_SUITES,
    Firewall,
    check_firewall,
    json_text,
)
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.eval.report_benchmarks import STRICT_SUITES
from policyforge.rules import run_rule, same_output
from policyforge.world.types import Field, PolicyVersion

GENERATOR_ID = "procedural:policyforge-anti-comment-loop-v3"
DEFAULT_SEED = 407
DEFAULT_COUNT = 96
MIN_WITNESSES = 40
MAX_CHOSEN_PROXY_TOKENS = 180
MIN_TRUNCATED_REJECTED_TOKENS = 600
MAX_TRUNCATED_REJECTED_TOKENS = 900
REJECTED_MODES: tuple[str, ...] = ("truncated_comment_loop", "comment_ramble_bug")

_REQUIRED_SUITES: frozenset[str] = frozenset({
    *EVAL_SPLITS,
    *(name for name, _ in FRESH_ECFR_SUITES),
    *STRICT_SUITES,
    "real-statutes-eval",
    "b6-ifeval",
    "b6-gsm8k",
    "b6-mmlu_pro",
    "deonticbench-whole",
    "deonticbench-hard",
    "fresh-blind-v3",
    "tool_use",
})

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class AntiCommentLoopVerificationError(ValueError):
    """Raised when a generated anti-comment-loop pair fails C1, token, or comment checks."""


def proxy_tokens(text: str) -> int:
    """Deterministic regex word/punctuation token proxy."""
    return len(_TOKEN_RE.findall(text))


def count_python_comments(source: str) -> int:
    """Count Python `tokenize.COMMENT` tokens in `source` (strictly 0 required on chosen)."""
    count = 0
    reader = io.StringIO(source).readline
    try:
        for tok in tokenize.generate_tokens(reader):
            if tok.type == tokenize.COMMENT:
                count += 1
    except tokenize.TokenError:
        # Unclosed/truncated rejected snippets can end mid-line; count `#` comment lines safely.
        count = sum(1 for ln in source.splitlines() if ln.lstrip().startswith("#"))
    return count


def ast_features(source: str) -> dict[str, bool]:
    """Extract loop and comprehension AST flags from a Python rule snippet."""
    tree = ast.parse(source)
    for_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
    for_range = any(
        isinstance(n.iter, ast.Call)
        and isinstance(n.iter.func, ast.Name)
        and n.iter.func.id == "range"
        for n in for_nodes
    )
    has_while = any(isinstance(n, ast.While) for n in ast.walk(tree))
    has_comp = any(
        isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
        for n in ast.walk(tree)
    )
    return {
        "with_for": bool(for_nodes),
        "for_range": for_range,
        "while": has_while,
        "comprehension": has_comp,
    }


@dataclass(frozen=True)
class _Domain:
    slug: str
    prefix: str
    unit: str
    units: str
    asset: str
    window_noun: str
    flag_stem: str
    flag_desc: str
    metric_stem: str
    metric_desc: str
    metric_unit: str
    pos: str
    neg: str
    fee_unit: str


DOMAINS: tuple[_Domain, ...] = (
    _Domain(
        slug="funicular_cable_hoist",
        prefix="funic_",
        unit="segment",
        units="segments",
        asset="cable car hoist",
        window_noun="tension brake inspection",
        flag_stem="conductor_dispatch",
        flag_desc="the senior conductor signed a dispatch priority",
        metric_stem="haul_kg",
        metric_desc="recorded cabin load in kilograms",
        metric_unit="kg",
        pos="hoist_go",
        neg="hoist_stop",
        fee_unit="hoist_tokens",
    ),
    _Domain(
        slug="foundry_induction_kiln",
        prefix="kilnf_",
        unit="batch",
        units="batches",
        asset="induction crucible",
        window_noun="slag skimming pause",
        flag_stem="metallurgist_signoff",
        flag_desc="the chief metallurgist approved a signoff",
        metric_stem="melt_degc",
        metric_desc="measured crucible melt temperature in degrees Celsius",
        metric_unit="degC",
        pos="pour_ready",
        neg="pour_hold",
        fee_unit="foundry_credits",
    ),
    _Domain(
        slug="velodrome_track_gate",
        prefix="velo_",
        unit="lap",
        units="laps",
        asset="track sprint gate",
        window_noun="surface sweep interval",
        flag_stem="commissaire_clearance",
        flag_desc="the track commissaire issued race clearance",
        metric_stem="pack_kph",
        metric_desc="measured pace velocity in kilometers per hour",
        metric_unit="kph",
        pos="track_open",
        neg="track_closed",
        fee_unit="sprint_points",
    ),
    _Domain(
        slug="barge_grain_elevator",
        prefix="silo_",
        unit="bin",
        units="bins",
        asset="grain elevator chute",
        window_noun="dust purge window",
        flag_stem="wharf_priority_pass",
        flag_desc="the wharf supervisor granted a priority pass",
        metric_stem="moisture_bp",
        metric_desc="measured grain moisture in basis points",
        metric_unit="bp",
        pos="chute_load",
        neg="chute_halt",
        fee_unit="silo_dues",
    ),
    _Domain(
        slug="quarry_conveyor_belt",
        prefix="qry_",
        unit="span",
        units="spans",
        asset="crusher belt line",
        window_noun="roller grease window",
        flag_stem="foreman_override",
        flag_desc="the quarry foreman authorized an active override",
        metric_stem="tonnage_t",
        metric_desc="recorded belt load in metric tonnes",
        metric_unit="tonnes",
        pos="belt_run",
        neg="belt_lock",
        fee_unit="haul_units",
    ),
    _Domain(
        slug="glider_winch_launch",
        prefix="gldr_",
        unit="slot",
        units="slots",
        asset="airfield tow winch",
        window_noun="crosswind hold window",
        flag_stem="chief_cfi_waiver",
        flag_desc="the chief flight instructor issued a launch waiver",
        metric_stem="shear_kt",
        metric_desc="measured runway wind shear in knots",
        metric_unit="knots",
        pos="launch_clear",
        neg="launch_abort",
        fee_unit="tow_vouchers",
    ),
    _Domain(
        slug="ferry_ramp_apron",
        prefix="aprn_",
        unit="berth",
        units="berths",
        asset="roll-on ramp apron",
        window_noun="tide leveling window",
        flag_stem="harbormaster_waiver",
        flag_desc="the harbormaster cleared a ramp waiver",
        metric_stem="axle_kn",
        metric_desc="measured vehicle axle force in kilonewtons",
        metric_unit="kN",
        pos="ramp_board",
        neg="ramp_wait",
        fee_unit="apron_levy",
    ),
    _Domain(
        slug="saltpan_brine_pump",
        prefix="brine_",
        unit="cycle",
        units="cycles",
        asset="evaporation brine pump",
        window_noun="descaling flush window",
        flag_stem="warden_permit",
        flag_desc="the saltworks warden signed a pump permit",
        metric_stem="salinity_ppt",
        metric_desc="measured brine salinity in parts per thousand",
        metric_unit="ppt",
        pos="pump_flow",
        neg="pump_shut",
        fee_unit="brine_credits",
    ),
)

DOMAIN_SLUGS: tuple[str, ...] = tuple(d.slug for d in DOMAINS)


def _int_field(name: str, desc: str, unit: str | None = None) -> Field:
    return Field(name, "int", desc, unit=unit)


def _bool_field(name: str, desc: str) -> Field:
    return Field(name, "bool", desc)


def _opt_field(name: str, desc: str, unit: str | None = None) -> Field:
    return Field(name, "int", f"Optional: {desc} May be omitted or null.", unit=unit)


def _decide(lines: list[str]) -> str:
    return "def decide(case):\n" + "\n".join("    " + ln if ln else "" for ln in lines)


def _fence(code: str) -> str:
    return f"```python\n{code}\n```"


def _maybe_opt(rng: Random, case: dict[str, Any], key: str, value: int) -> None:
    roll = rng.random()
    if roll < 0.45:
        case[key] = value
    elif roll < 0.72:
        case[key] = None


def _build_truncated_comment_loop(
    setup_lines: list[str],
    comment_cycles: list[list[str]],
    rng: Random,
    target_tokens: int,
) -> str:
    """Build a realistic unclosed ```python reply stuck in inline `# Wait, ...` comments."""
    lines = ["```python", "def decide(case):"]
    for ln in setup_lines:
        lines.append("    " + ln)

    # Rotate through domain-specific comment backtracking cycles until reaching target proxy tokens.
    order = list(range(len(comment_cycles)))
    rng.shuffle(order)
    cycle_idx = 0
    step = 0
    while True:
        block = comment_cycles[order[cycle_idx % len(order)]]
        for raw_comment in block:
            # Slightly vary phrasing across repeats so loops mirror authentic LLM self-backtracking.
            if step == 0:
                comment = raw_comment
            else:
                prefixes = (
                    "# Wait, let me re-check that: ",
                    "# Actually, hold on — ",
                    "# Let me check again: ",
                    "# Wait, does that match the rule? ",
                    "# Hold on, let me trace an edge case: ",
                )
                body = raw_comment.lstrip("# ").strip()
                comment = prefixes[(step + cycle_idx) % len(prefixes)] + body
            lines.append("    " + comment)
            candidate = "\n".join(lines)
            if proxy_tokens(candidate) >= target_tokens:
                # Truncate cleanly mid-comment without closing the code fence, just like a 1024-cap cut.
                return candidate
        cycle_idx += 1
        step += 1


class _Template:
    name: str = ""
    numeric: bool = False

    def fields(self, d: _Domain) -> dict[str, str]:
        raise NotImplementedError

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        raise NotImplementedError

    def sample_params(self, rng: Random) -> dict[str, int]:
        raise NotImplementedError

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        raise NotImplementedError

    def chosen_code(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        raise NotImplementedError

    def rejected_bug_code(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        raise NotImplementedError

    def rejected_truncated_reply(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        raise NotImplementedError

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> Any:
        raise NotImplementedError

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        raise NotImplementedError

    def outputs(self, d: _Domain) -> list[str]:
        return ["number"] if self.numeric else [d.pos, d.neg]


class _MultibandStartedVsComplete(_Template):
    """Template (a): 3-band started-block vs complete-block tariff with waiver & optional rebate."""

    name = "multiband_started_vs_complete_tariff"
    numeric = True

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "qty": f"{d.prefix}billed_{d.units}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "opt": f"{d.prefix}rebate_{d.fee_unit}",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["qty"], f"Total billed {d.units} for the {d.asset}.", d.units),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _opt_field(f["opt"], f"optional {d.fee_unit.replace('_', ' ')} rebate deducted when positive.", d.fee_unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        blk1 = rng.choice((3, 4, 5))
        b1 = blk1 * rng.randint(3, 5)
        blk2 = rng.choice((4, 5, 6))
        b2 = b1 + blk2 * rng.randint(3, 5)
        blk3 = rng.choice((2, 3, 5))
        r1 = rng.randint(4, 9)
        r2 = rng.randint(6, 13)
        r3 = rng.randint(8, 16)
        waiver = rng.randint(5, 14)
        return {
            "blk1": blk1,
            "b1": b1,
            "blk2": blk2,
            "b2": b2,
            "blk3": blk3,
            "r1": r1,
            "r2": r2,
            "r3": r3,
            "waiver": waiver,
        }

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        unit_label = d.fee_unit.replace("_", " ")
        return (
            f"Compute the integer tariff in {unit_label} for {f['qty']} {d.units} on the {d.asset}. "
            f"If {f['qty']} <= 0, return 0. "
            f"Band 1 covers the first {p['b1']} {d.units} (up to {p['b1']}) and charges {p['r1']} {unit_label} "
            f"per started block of {p['blk1']} {d.units}. "
            f"Band 2 covers {d.units} strictly above {p['b1']} up to {p['b2']} and charges {p['r2']} {unit_label} "
            f"per complete block of {p['blk2']} {d.units} (partial blocks in Band 2 are not billed). "
            f"Band 3 covers {d.units} strictly above {p['b2']} and charges {p['r3']} {unit_label} "
            f"per started block of {p['blk3']} {d.units}. "
            f"If {f['flag']} is true, subtract a flat waiver of {p['waiver']} {unit_label} (floored at 0). "
            f"Finally, if {f['opt']} is present, non-null, and positive, subtract {f['opt']} from the total, "
            f"floored at 0. Return the final integer in {unit_label}."
        )

    def chosen_code(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        lines = [
            f'q = case["{f["qty"]}"]',
            "if q <= 0:",
            "    return 0",
            f"u1 = min(q, {p['b1']})",
            f"u2 = max(0, min(q, {p['b2']}) - {p['b1']})",
            f"u3 = max(0, q - {p['b2']})",
            f"total = ((u1 + {p['blk1'] - 1}) // {p['blk1']}) * {p['r1']}",
            f"total += (u2 // {p['blk2']}) * {p['r2']}",
            "if u3 > 0:",
            f"    total += ((u3 + {p['blk3'] - 1}) // {p['blk3']}) * {p['r3']}",
            f'if case["{f["flag"]}"]:',
            f"    total = max(0, total - {p['waiver']})",
            f'reb = case.get("{f["opt"]}")',
            "if reb is not None and reb > 0:",
            "    total = max(0, total - reb)",
            "return total",
        ]
        return _decide(lines)

    def rejected_bug_code(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        # Realistic inline comment backtracking talking the model into swapping started vs complete blocks.
        flip_band1 = rng.random() < 0.5
        lines = [
            f'q = case["{f["qty"]}"]',
            "if q <= 0:",
            "    return 0",
            f"# Wait, let me check the three bands carefully for {f['qty']}.",
            f"# Band 1 is up to {p['b1']} {d.units}, {p['r1']} per started block of {p['blk1']}.",
            f"# Let me check: if u1 = 1, is a started block of {p['blk1']} billed as 1 block or 0?",
            f"# Actually, Band 2 says complete block of {p['blk2']} between {p['b1']} and {p['b2']}.",
            f"# Wait, should partial units in Band 1 use floor division or ceiling division?",
            f"# Let me trace q = {p['b1']} + 1: u1 = {p['b1']}, u2 = 1, u3 = 0.",
            f"# Actually, let me double check whether Band 2 bills partial blocks when u2 > 0.",
            f"u1 = min(q, {p['b1']})",
            f"u2 = max(0, min(q, {p['b2']}) - {p['b1']})",
            f"u3 = max(0, q - {p['b2']})",
            f"# Wait, let me verify the block math again before adding {p['r1']}, {p['r2']}, {p['r3']}.",
            (
                f"total = (u1 // {p['blk1']}) * {p['r1']}"
                if flip_band1
                else f"total = ((u1 + {p['blk1'] - 1}) // {p['blk1']}) * {p['r1']}"
            ),
            (
                f"total += (u2 // {p['blk2']}) * {p['r2']}"
                if flip_band1
                else f"total += ((u2 + {p['blk2'] - 1}) // {p['blk2']}) * {p['r2']} if u2 > 0 else 0"
            ),
            "# Hold on, check Band 3 started blocks and waiver order.",
            "if u3 > 0:",
            f"    total += ((u3 + {p['blk3'] - 1}) // {p['blk3']}) * {p['r3']}",
            f"# Actually, apply {f['flag']} waiver of {p['waiver']} then optional {f['opt']}.",
            f'if case["{f["flag"]}"]:',
            f"    total = max(0, total - {p['waiver']})",
            f'reb = case.get("{f["opt"]}")',
            "if reb is not None and reb > 0:",
            "    total = max(0, total - reb)",
            "return total",
        ]
        return _decide(lines)

    def rejected_truncated_reply(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        setup = [
            f'q = case["{f["qty"]}"]',
            "if q <= 0:",
            "    return 0",
            f"u1 = min(q, {p['b1']})",
        ]
        cycles = [
            [
                f"# Wait, Band 1 says {p['r1']} per started block of {p['blk1']} {d.units} up to {p['b1']}.",
                f"# Let me check: for u1 = {p['blk1'] + 1}, started blocks is 2, complete blocks is 1.",
                f"# Actually, what if u1 == 0? Since q > 0, u1 is at least 1 so (u1 + {p['blk1'] - 1}) // {p['blk1']} >= 1.",
                f"# Wait, does 'started block' mean ceil(u1 / {p['blk1']}) or floor(u1 / {p['blk1']}) + 1?",
                f"# Let me check u1 = {p['blk1']}: floor + 1 would give 2, which is wrong; ceil gives 1.",
            ],
            [
                f"# Wait, now look at Band 2: strictly above {p['b1']} up to {p['b2']} at {p['r2']} per complete block of {p['blk2']}.",
                f"# Let me check: if q = {p['b1'] + p['blk2'] - 1}, u2 = {p['blk2'] - 1}, so complete blocks = 0.",
                f"# Actually, does Band 2 start at {p['b1']} or {p['b1'] + 1}? Strictly above {p['b1']} means q - {p['b1']} units.",
                f"# Hold on, if q = {p['b2']}, u2 = {p['b2'] - p['b1']}, which is an exact multiple of {p['blk2']}.",
                f"# Wait, what if partial blocks in Band 2 carry over into Band 3? No, the text says partial blocks are not billed.",
            ],
            [
                f"# Let me check Band 3: strictly above {p['b2']} at {p['r3']} per started block of {p['blk3']} {d.units}.",
                f"# Wait, if q = {p['b2'] + 1}, u3 = 1, so started block count is 1 and charge is {p['r3']}.",
                f"# Actually, should I compute u3 = max(0, q - {p['b2']}) and guard u3 > 0 before dividing?",
                f"# Wait, what if (0 + {p['blk3'] - 1}) // {p['blk3']} is evaluated? That equals 0 anyway, let me double check.",
                f"# Hold on, let me re-verify {p['blk3'] - 1} // {p['blk3']} == 0 for positive integer {p['blk3']}.",
            ],
            [
                f"# Wait, what about the order of {f['flag']} waiver ({p['waiver']}) and {f['opt']} rebate?",
                f"# Let me check: both floor at 0, so max(0, max(0, total - {p['waiver']}) - reb) vs max(0, total - {p['waiver']} - reb).",
                f"# Actually, if {f['opt']} is negative, the rule says present, non-null, and positive — so ignore negative values!",
                f"# Wait, what if {f['opt']} is missing from case dict? I must use case.get(\"{f['opt']}\"), not case[\"{f['opt']}\"].",
                f"# Let me check whether {f['flag']} can ever make Band 1 free before Band 2 is added.",
            ],
        ]
        target = rng.randint(MIN_TRUNCATED_REJECTED_TOKENS + 30, MAX_TRUNCATED_REJECTED_TOKENS - 60)
        return _build_truncated_comment_loop(setup, cycles, rng, target)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> int:
        q = case[f["qty"]]
        if q <= 0:
            return 0
        u1 = min(q, p["b1"])
        u2 = max(0, min(q, p["b2"]) - p["b1"])
        u3 = max(0, q - p["b2"])
        total = math.ceil(u1 / p["blk1"]) * p["r1"] + (u2 // p["blk2"]) * p["r2"] + math.ceil(u3 / p["blk3"]) * p["r3"]
        if case[f["flag"]]:
            total = max(0, total - p["waiver"])
        reb = case.get(f["opt"])
        if reb is not None and reb > 0:
            total = max(0, total - reb)
        return total

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        b1, b2, blk1, blk2, blk3 = p["b1"], p["b2"], p["blk1"], p["blk2"], p["blk3"]
        cases: list[dict[str, Any]] = [
            # Partial Band 1 block (separates started vs complete bug on Band 1)
            {f["qty"]: 1, f["flag"]: False},
            {f["qty"]: blk1 - 1, f["flag"]: False},
            {f["qty"]: blk1, f["flag"]: False},
            {f["qty"]: blk1 + 1, f["flag"]: False},
            # Exact Band 1 boundary
            {f["qty"]: b1, f["flag"]: False},
            # Partial Band 2 block (separates complete vs started bug on Band 2)
            {f["qty"]: b1 + 1, f["flag"]: False},
            {f["qty"]: b1 + blk2 - 1, f["flag"]: False},
            {f["qty"]: b1 + blk2, f["flag"]: False},
            {f["qty"]: b1 + blk2 + 1, f["flag"]: False},
            # Band 2 -> Band 3 boundary
            {f["qty"]: b2, f["flag"]: False},
            {f["qty"]: b2 + 1, f["flag"]: False},
            {f["qty"]: b2 + blk3, f["flag"]: True, f["opt"]: 4},
            # Zero / negative quantity
            {f["qty"]: 0, f["flag"]: True, f["opt"]: 5},
            {f["qty"]: -3, f["flag"]: False},
            # Waiver and rebate flooring at 0
            {f["qty"]: 1, f["flag"]: True, f["opt"]: 20},
            {f["qty"]: b1 + blk2, f["flag"]: False, f["opt"]: -5},
        ]
        while len(cases) < MIN_WITNESSES:
            c: dict[str, Any] = {
                f["qty"]: rng.randint(0, b2 + 4 * blk3),
                f["flag"]: rng.random() < 0.3,
            }
            _maybe_opt(rng, c, f["opt"], rng.randint(-2, 15))
            cases.append(c)
        return cases


class _PeriodicBlackoutPhaseAlign(_Template):
    """Template (b): Half-open requested interval checked against phase-aligned recurring windows."""

    name = "periodic_blackout_phase_align"
    numeric = False

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "start": f"{d.prefix}req_start_{d.unit}",
            "end": f"{d.prefix}req_end_{d.unit}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "metric": f"{d.prefix}{d.metric_stem}",
            "opt": f"{d.prefix}pad_{d.units}",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["start"], f"Inclusive start {d.unit} for the {d.asset}.", d.unit),
            _int_field(f["end"], f"Exclusive end {d.unit} for the {d.asset}.", d.unit),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _int_field(f["metric"], f"{d.metric_desc.capitalize()}.", d.metric_unit),
            _opt_field(f["opt"], f"extra {d.units} extending each {d.window_noun} when positive.", d.unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        period = rng.randint(7, 13)
        phase = rng.randint(1, period - 1)
        span = rng.randint(2, max(2, period - 4))
        max_ov = rng.randint(3, 6)
        cap = rng.randint(30, 90)
        return {"phase": phase, "period": period, "span": span, "max_ov": max_ov, "cap": cap}

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        ph, per, sp, mx, cap = p["phase"], p["period"], p["span"], p["max_ov"], p["cap"]
        return (
            f"Evaluate a requested {d.asset} run on the half-open interval [{f['start']}, {f['end']}). "
            f"If {f['start']} >= {f['end']}, return {d.neg}. "
            f"If {f['flag']} is true and {f['end']} - {f['start']} <= {mx}, immediately return {d.pos}. "
            f"Otherwise, recurring {d.window_noun}s begin at anchor = {ph} + k * {per} for integers k >= 0. "
            f"Each window covers the half-open interval [anchor, anchor + width), where width is {sp} {d.units} "
            f"plus {f['opt']} whenever {f['opt']} is present, non-null, and positive. "
            f"If [{f['start']}, {f['end']}) overlaps any {d.window_noun} (touching endpoints do not overlap), "
            f"return {d.neg}. Outside all windows, return {d.pos} when {f['metric']} <= {cap} {d.metric_unit}, "
            f"otherwise return {d.neg}."
        )

    def chosen_code(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        ph, per, sp, mx, cap = p["phase"], p["period"], p["span"], p["max_ov"], p["cap"]
        lines = [
            f's = case["{f["start"]}"]',
            f'e = case["{f["end"]}"]',
            "if s >= e:",
            f'    return "{d.neg}"',
            f'if case["{f["flag"]}"] and e - s <= {mx}:',
            f'    return "{d.pos}"',
            f"w = {sp}",
            f'pad = case.get("{f["opt"]}")',
            "if pad is not None and pad > 0:",
            "    w += pad",
            f"a0 = max({ph}, {ph} + ((s - {ph}) // {per}) * {per} - {per})",
            f"for a in range(a0, e, {per}):",
            "    if max(s, a) < min(e, a + w):",
            f'        return "{d.neg}"',
            f'return "{d.pos}" if case["{f["metric"]}"] <= {cap} else "{d.neg}"',
        ]
        return _decide(lines)

    def rejected_bug_code(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        ph, per, sp, mx, cap = p["phase"], p["period"], p["span"], p["max_ov"], p["cap"]
        closed_bug = rng.random() < 0.5
        lines = [
            f's = case["{f["start"]}"]',
            f'e = case["{f["end"]}"]',
            "if s >= e:",
            f'    return "{d.neg}"',
            f"# Wait, let me check if {f['flag']} bypasses the {d.window_noun} when e - s <= {mx}.",
            f"# Yes, if {f['flag']} is true and e - s <= {mx}, return {d.pos} right away.",
            f'if case["{f["flag"]}"] and e - s <= {mx}:',
            f'    return "{d.pos}"',
            f"# Let me check width: base is {sp}, plus optional {f['opt']} when positive.",
            f"w = {sp}",
            f'pad = case.get("{f["opt"]}")',
            "if pad is not None and pad > 0:",
            "    w += pad",
            f"# Wait, anchor = {ph} + k * {per} for k >= 0. Let me check the starting anchor near s.",
            f"# Actually, what if an earlier anchor extends into [s, e) because pad enlarged w?",
            f"# Hold on, should touching endpoints count as overlap or not? Let me check [s, e) vs [a, a + w).",
            (
                f"a0 = max({ph}, {ph} + ((s - {ph}) // {per}) * {per} - {per})"
                if closed_bug
                else f"a0 = max({ph + 1}, {ph + 1} + ((s - {ph}) // {per}) * {per} - {per})"
            ),
            f"# Let me trace a = {ph + per}: interval is [{ph + per}, {ph + per + sp}).",
            f"for a in range(a0, e + 1, {per}):",
            (
                "    if max(s, a) <= min(e, a + w):"
                if closed_bug
                else "    if max(s, a) < min(e, a + w):"
            ),
            f'        return "{d.neg}"',
            f"# Actually, outside all windows check {f['metric']} <= {cap}.",
            f'return "{d.pos}" if case["{f["metric"]}"] <= {cap} else "{d.neg}"',
        ]
        return _decide(lines)

    def rejected_truncated_reply(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        ph, per, sp, mx, cap = p["phase"], p["period"], p["span"], p["max_ov"], p["cap"]
        setup = [
            f's = case["{f["start"]}"]',
            f'e = case["{f["end"]}"]',
            "if s >= e:",
            f'    return "{d.neg}"',
        ]
        cycles = [
            [
                f"# Wait, let me check the half-open interval [{f['start']}, {f['end']}) against [anchor, anchor + width).",
                f"# Anchors are at {ph} + k * {per} for k >= 0. So k=0 gives {ph}, k=1 gives {ph + per}, k=2 gives {ph + 2 * per}.",
                f"# Actually, what if s is less than {ph}? Then (s - {ph}) // {per} is negative, so we must clamp anchor >= {ph}.",
                f"# Let me check: if w exceeds {per}, an anchor from several periods earlier could still overlap s!",
                f"# Wait, let me check whether range(a0, e, {per}) needs to start earlier than base - {per}.",
            ],
            [
                f"# Hold on, touching endpoints do not overlap: if e == anchor, max(s, anchor) == min(e, anchor + w).",
                f"# Let me verify: for [s, e) = [{ph - 1}, {ph}) and [{ph}, {ph + sp}), max is {ph} and min is {ph}, so < is False.",
                f"# Wait, what if [s, e) = [{ph + sp}, {ph + sp + 1})? max is {ph + sp}, min is {ph + sp}, so < is False.",
                f"# Actually, should the range stop at e or e + 1? If anchor == e, then max(s, e) == e == min(e, e + w).",
                f"# Let me double check whether range(a0, e, {per}) could miss anchor == e - 1.",
            ],
            [
                f"# Wait, check the override rule: {f['flag']} and {f['end']} - {f['start']} <= {mx}.",
                f"# Let me check: if {f['flag']} is true and e - s > {mx}, do we fall through to windows and {f['metric']} <= {cap}?",
                f"# Yes, the prompt says 'Otherwise, recurring {d.window_noun}s begin...'.",
                f"# Actually, wait: if {f['flag']} is true and e - s <= {mx}, does {f['metric']} > {cap} still allow {d.pos}?",
                f"# Let me re-read: 'immediately return {d.pos}'. Yes, immediately means before checking {f['metric']}!",
            ],
            [
                f"# Wait, what about optional {f['opt']}? If {f['opt']} is None or <= 0, width stays {sp}.",
                f"# Let me check if {f['opt']} can make width >= {per}. If width >= {per}, every tick >= {ph} is blocked.",
                f"# Actually, let me trace s = {ph + 2 * per}, e = {ph + 2 * per + 1} with pad = 1.",
                f"# Hold on, should I use modular arithmetic or a bounded for-loop over anchors?",
                f"# Wait, if I use ((s - {ph}) // {per}) * {per} + {ph}, let me verify negative s values too.",
            ],
        ]
        target = rng.randint(MIN_TRUNCATED_REJECTED_TOKENS + 30, MAX_TRUNCATED_REJECTED_TOKENS - 60)
        return _build_truncated_comment_loop(setup, cycles, rng, target)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> str:
        s, e = case[f["start"]], case[f["end"]]
        if s >= e:
            return d.neg
        if case[f["flag"]] and (e - s) <= p["max_ov"]:
            return d.pos
        pad = case.get(f["opt"])
        w = p["span"] + (pad if pad is not None and pad > 0 else 0)
        ph, per = p["phase"], p["period"]
        k_lo = max(0, math.floor((s - w - ph) / per))
        k_hi = math.ceil((e - ph) / per)
        for k in range(k_lo, k_hi + 1):
            a = ph + k * per
            if max(s, a) < min(e, a + w):
                return d.neg
        return d.pos if case[f["metric"]] <= p["cap"] else d.neg

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        ph, per, sp, mx, cap = p["phase"], p["period"], p["span"], p["max_ov"], p["cap"]
        cases: list[dict[str, Any]] = [
            # Exact anchor opening (separates phase_drift bug)
            {f["start"]: ph + 2 * per, f["end"]: ph + 2 * per + 1, f["flag"]: False, f["metric"]: cap - 2},
            # Touching right edge without overlap (separates closed_bug)
            {f["start"]: ph + 2 * per + sp, f["end"]: ph + 2 * per + sp + 1, f["flag"]: False, f["metric"]: cap - 2, f["opt"]: None},
            # Touching left edge without overlap (separates closed_bug)
            {f["start"]: ph + 3 * per - 1, f["end"]: ph + 3 * per, f["flag"]: False, f["metric"]: cap - 1},
            # Optional pad extends right edge into collision
            {f["start"]: ph + 2 * per + sp, f["end"]: ph + 2 * per + sp + 1, f["flag"]: False, f["metric"]: cap - 2, f["opt"]: 2},
            # Override succeeds when duration <= max_ov even over blackout & high metric
            {f["start"]: ph + per, f["end"]: ph + per + mx, f["flag"]: True, f["metric"]: cap + 20},
            # Override fails when duration == max_ov + 1 and falls through to blackout
            {f["start"]: ph + per, f["end"]: ph + per + mx + 1, f["flag"]: True, f["metric"]: cap - 5},
            # Empty / reversed interval
            {f["start"]: ph + per, f["end"]: ph + per, f["flag"]: True, f["metric"]: 0},
            {f["start"]: ph + per + 2, f["end"]: ph + per, f["flag"]: False, f["metric"]: 0},
            # Before initial phase
            {f["start"]: 0, f["end"]: ph, f["flag"]: False, f["metric"]: cap},
            # Outside blackout but metric exceeds cap
            {f["start"]: ph + per + sp, f["end"]: ph + per + sp + 1, f["flag"]: False, f["metric"]: cap + 1},
        ]
        while len(cases) < MIN_WITNESSES:
            s = rng.randint(0, ph + 5 * per)
            span_len = rng.randint(-1, mx + 3)
            c: dict[str, Any] = {
                f["start"]: s,
                f["end"]: s + span_len,
                f["flag"]: rng.random() < 0.22,
                f["metric"]: rng.randint(cap - 20, cap + 20),
            }
            _maybe_opt(rng, c, f["opt"], rng.randint(0, 2))
            cases.append(c)
        return cases


class _MultitierOverrideChain(_Template):
    """Template (c): 4-level precedence chain with hard stop, tiered override, and capped optional bonus."""

    name = "multitier_override_chain"
    numeric = False

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "metric": f"{d.prefix}{d.metric_stem}",
            "tier": f"{d.prefix}grade_tier",
            "age": f"{d.prefix}log_age_{d.units}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "opt": f"{d.prefix}provisional_lift",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["metric"], f"{d.metric_desc.capitalize()}.", d.metric_unit),
            _int_field(f["tier"], f"Operator certification tier for the {d.asset} (0..3)."),
            _int_field(f["age"], f"Inspection log age in {d.units}.", d.units),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _opt_field(f["opt"], f"optional {d.metric_unit} allowance lift when positive.", d.metric_unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        base_cap = rng.randint(40, 80)
        max_lift = rng.randint(8, 18)
        hard_stop = base_cap + max_lift + rng.randint(12, 25)
        ord_age = rng.randint(4, 9)
        permit_age = ord_age + rng.randint(3, 7)
        return {
            "base_cap": base_cap,
            "max_lift": max_lift,
            "hard_stop": hard_stop,
            "ord_age": ord_age,
            "permit_age": permit_age,
        }

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        return (
            f"Determine clearance for the {d.asset} using strict precedence: "
            f"(1) Hard safety lock: if {f['metric']} > {p['hard_stop']} {d.metric_unit}, return {d.neg} unconditionally. "
            f"(2) Priority override: otherwise, if {f['flag']} is true, {f['tier']} >= 2, and {f['age']} <= {p['permit_age']} "
            f"{d.units}, return {d.pos}. "
            f"(3) Ordinary clearance: compute effective ceiling = {p['base_cap']} {d.metric_unit}, increased by "
            f"min({f['opt']}, {p['max_lift']}) whenever {f['opt']} is present, non-null, and positive. "
            f"Return {d.pos} if {f['tier']} >= 1, {f['age']} <= {p['ord_age']} {d.units}, and "
            f"{f['metric']} <= effective ceiling; otherwise return {d.neg}."
        )

    def chosen_code(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        lines = [
            f'm = case["{f["metric"]}"]',
            f'tier = case["{f["tier"]}"]',
            f'age = case["{f["age"]}"]',
            f"if m > {p['hard_stop']}:",
            f'    return "{d.neg}"',
            f'if case["{f["flag"]}"] and tier >= 2 and age <= {p["permit_age"]}:',
            f'    return "{d.pos}"',
            f"cap = {p['base_cap']}",
            f'lift = case.get("{f["opt"]}")',
            "if lift is not None and lift > 0:",
            f"    cap += min(lift, {p['max_lift']})",
            f"if tier >= 1 and age <= {p['ord_age']} and m <= cap:",
            f'    return "{d.pos}"',
            f'return "{d.neg}"',
        ]
        return _decide(lines)

    def rejected_bug_code(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        swap_hard_stop = rng.random() < 0.5
        lines = [
            f'm = case["{f["metric"]}"]',
            f'tier = case["{f["tier"]}"]',
            f'age = case["{f["age"]}"]',
            f"# Wait, let me check the precedence between {f['flag']} and the hard safety lock at {p['hard_stop']}.",
            f"# Let me check: does {f['flag']} with {f['tier']} >= 2 override {f['metric']} > {p['hard_stop']}?",
            f"# Actually, let me also check {f['opt']} lift capped at {p['max_lift']} on top of {p['base_cap']}.",
            f"# Hold on, if {f['flag']} is true and {f['age']} <= {p['permit_age']}, return {d.pos} first or check m > {p['hard_stop']} first?",
        ]
        if swap_hard_stop:
            lines += [
                "# Wait, priority override sounds like it takes top precedence over normal limits.",
                f'if case["{f["flag"]}"] and tier >= 2 and age <= {p["permit_age"]}:',
                f'    return "{d.pos}"',
                f"if m > {p['hard_stop']}:",
                f'    return "{d.neg}"',
                f"cap = {p['base_cap']}",
                f'lift = case.get("{f["opt"]}")',
                "if lift is not None and lift > 0:",
                f"    cap += min(lift, {p['max_lift']})",
            ]
        else:
            lines += [
                f"# Yes, hard stop {p['hard_stop']} comes first, then {f['flag']}.",
                f"if m > {p['hard_stop']}:",
                f'    return "{d.neg}"',
                f'if case["{f["flag"]}"] and tier >= 2 and age <= {p["permit_age"]}:',
                f'    return "{d.pos}"',
                f"# Wait, let me check {f['opt']}: just add it directly to {p['base_cap']} when positive.",
                f"cap = {p['base_cap']}",
                f'lift = case.get("{f["opt"]}")',
                "if lift is not None and lift > 0:",
                "    cap += lift",
            ]
        lines += [
            f"# Let me check ordinary rule: tier >= 1, age <= {p['ord_age']}, m <= cap.",
            f"if tier >= 1 and age <= {p['ord_age']} and m <= cap:",
            f'    return "{d.pos}"',
            f'return "{d.neg}"',
        ]
        return _decide(lines)

    def rejected_truncated_reply(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        setup = [
            f'm = case["{f["metric"]}"]',
            f'tier = case["{f["tier"]}"]',
            f'age = case["{f["age"]}"]',
        ]
        cycles = [
            [
                f"# Wait, let me check rule (1): if {f['metric']} > {p['hard_stop']}, return {d.neg} unconditionally.",
                f"# What if {f['metric']} == {p['hard_stop']}? Strictly greater means == {p['hard_stop']} does NOT trigger hard lock.",
                f"# Actually, what if {f['flag']} is true and {f['metric']} == {p['hard_stop']} + 1? Rule (1) says unconditionally.",
                f"# Let me double check whether tier == 3 bypasses rule (1). No, rule (1) comes before rule (2).",
                f"# Wait, let me trace tier = 2, age = {p['permit_age']}, m = {p['hard_stop']} with {f['flag']} = True.",
            ],
            [
                f"# Hold on, look at rule (2): {f['flag']} is true, {f['tier']} >= 2, and {f['age']} <= {p['permit_age']}.",
                f"# Wait, if {f['flag']} is true but {f['tier']} == 1, does it fail immediately or fall through to rule (3)?",
                f"# Let me check: rule (3) is the ordinary clearance path, so if rule (2) does not match we fall through!",
                f"# Actually, what if {f['flag']} is true, tier == 2, age == {p['permit_age']} + 1, and m <= {p['base_cap']}?",
                f"# Since {p['permit_age']} + 1 > {p['ord_age']}, rule (3) also returns {d.neg}, which is consistent.",
            ],
            [
                f"# Let me check rule (3): effective ceiling = {p['base_cap']} + min({f['opt']}, {p['max_lift']}).",
                f"# Wait, what if {f['opt']} is present and equal to 0 or negative? Then do not add it; ceiling stays {p['base_cap']}.",
                f"# Actually, could {p['base_cap']} + {p['max_lift']} ever exceed {p['hard_stop']}? Let me check: {p['base_cap'] + p['max_lift']} < {p['hard_stop']}.",
                f"# Hold on, what if {f['opt']} is None? case.get(\"{f['opt']}\") returns None, so check lift is not None and lift > 0.",
                f"# Wait, does {f['opt']} apply inside rule (2) too? No, rule (2) does not even use {p['base_cap']}.",
            ],
            [
                f"# Let me check boundary values for rule (3): tier >= 1, age <= {p['ord_age']}, m <= cap.",
                f"# Wait, is age == {p['ord_age']} allowed? Yes, '<= {p['ord_age']}' is inclusive.",
                f"# Actually, what if tier == 0 with {f['flag']} == True? Rule (2) needs tier >= 2 and rule (3) needs tier >= 1.",
                f"# Hold on, let me re-read all three clauses from the top to be 100% sure nothing is inverted.",
                f"# Wait, let me verify the return string labels: '{d.pos}' vs '{d.neg}'.",
            ],
        ]
        target = rng.randint(MIN_TRUNCATED_REJECTED_TOKENS + 30, MAX_TRUNCATED_REJECTED_TOKENS - 60)
        return _build_truncated_comment_loop(setup, cycles, rng, target)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> str:
        m = case[f["metric"]]
        tier = case[f["tier"]]
        age = case[f["age"]]
        if m > p["hard_stop"]:
            return d.neg
        if case[f["flag"]] and tier >= 2 and age <= p["permit_age"]:
            return d.pos
        lift = case.get(f["opt"])
        eff_cap = p["base_cap"] + (min(lift, p["max_lift"]) if lift is not None and lift > 0 else 0)
        if tier >= 1 and age <= p["ord_age"] and m <= eff_cap:
            return d.pos
        return d.neg

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        bc, ml, hs, oa, pa = p["base_cap"], p["max_lift"], p["hard_stop"], p["ord_age"], p["permit_age"]
        cases: list[dict[str, Any]] = [
            # Hard stop beats flag override (separates swap_hard_stop bug)
            {f["metric"]: hs + 1, f["tier"]: 3, f["age"]: 1, f["flag"]: True, f["opt"]: ml},
            # Exact hard stop allowed under flag override
            {f["metric"]: hs, f["tier"]: 2, f["age"]: pa, f["flag"]: True},
            # Optional lift exceeds max_lift and MUST be capped (separates uncapped lift bug)
            {f["metric"]: bc + ml + 3, f["tier"]: 1, f["age"]: oa, f["flag"]: False, f["opt"]: ml + 10},
            # Exact capped lift boundary
            {f["metric"]: bc + ml, f["tier"]: 1, f["age"]: oa, f["flag"]: False, f["opt"]: ml + 5},
            # Ordinary pass with flag=True but tier=1 (falls through rule 2 -> rule 3)
            {f["metric"]: bc, f["tier"]: 1, f["age"]: oa, f["flag"]: True},
            # Fails because tier=0
            {f["metric"]: bc - 5, f["tier"]: 0, f["age"]: 1, f["flag"]: True},
            # Fails because age == ord_age + 1 without flag
            {f["metric"]: bc - 5, f["tier"]: 2, f["age"]: oa + 1, f["flag"]: False},
            # Rescued by flag when age == permit_age
            {f["metric"]: bc + ml + 2, f["tier"]: 2, f["age"]: pa, f["flag"]: True},
            # Negative optional lift ignored
            {f["metric"]: bc, f["tier"]: 1, f["age"]: oa, f["flag"]: False, f["opt"]: -5},
        ]
        while len(cases) < MIN_WITNESSES:
            c: dict[str, Any] = {
                f["metric"]: rng.randint(bc - 15, hs + 10),
                f["tier"]: rng.randint(0, 3),
                f["age"]: rng.randint(0, pa + 3),
                f["flag"]: rng.random() < 0.3,
            }
            _maybe_opt(rng, c, f["opt"], rng.randint(-3, ml + 12))
            cases.append(c)
        return cases


class _CompoundThresholdSurcharge(_Template):
    """Template (d): Compound stacked marginal thresholds + bulk flat fee + flag cap + optional credit."""

    name = "compound_threshold_surcharge"
    numeric = True

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "metric": f"{d.prefix}{d.metric_stem}",
            "count": f"{d.prefix}dispatch_{d.units}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "opt": f"{d.prefix}credit_offset",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["metric"], f"{d.metric_desc.capitalize()}.", d.metric_unit),
            _int_field(f["count"], f"Count of scheduled {d.units} for the {d.asset}.", d.units),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _opt_field(f["opt"], f"optional {d.fee_unit.replace('_', ' ')} credit deducted when positive.", d.fee_unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        base = rng.randint(10, 25)
        t1 = rng.randint(25, 45)
        t2 = t1 + rng.randint(15, 30)
        r1 = rng.randint(2, 5)
        r2 = rng.randint(3, 6)
        min_bulk = rng.randint(4, 9)
        bulk_flat = rng.randint(12, 28)
        flag_cap = base + (t2 - t1) * r1 + rng.randint(10, 35)
        return {
            "base": base,
            "t1": t1,
            "t2": t2,
            "r1": r1,
            "r2": r2,
            "min_bulk": min_bulk,
            "bulk_flat": bulk_flat,
            "flag_cap": flag_cap,
        }

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        unit_label = d.fee_unit.replace("_", " ")
        return (
            f"Calculate the total integer charge in {unit_label} for the {d.asset}. "
            f"Start with a base fee of {p['base']} {unit_label}. "
            f"If {f['metric']} > {p['t1']} {d.metric_unit}, add ({f['metric']} - {p['t1']}) * {p['r1']} {unit_label}. "
            f"In addition, if {f['metric']} > {p['t2']} {d.metric_unit}, add an extra "
            f"({f['metric']} - {p['t2']}) * {p['r2']} {unit_label}. "
            f"If {f['count']} >= {p['min_bulk']} {d.units} and {f['flag']} is false, add a flat bulk surcharge of "
            f"{p['bulk_flat']} {unit_label}. "
            f"If {f['flag']} is true, cap the subtotal at {p['flag_cap']} {unit_label}. "
            f"Finally, if {f['opt']} is present, non-null, and positive, subtract {f['opt']} from the result, "
            f"floored at 0. Return the final integer in {unit_label}."
        )

    def chosen_code(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        lines = [
            f'm = case["{f["metric"]}"]',
            f'fl = case["{f["flag"]}"]',
            f"total = {p['base']}",
            f"if m > {p['t1']}:",
            f"    total += (m - {p['t1']}) * {p['r1']}",
            f"if m > {p['t2']}:",
            f"    total += (m - {p['t2']}) * {p['r2']}",
            f'if case["{f["count"]}"] >= {p["min_bulk"]} and not fl:',
            f"    total += {p['bulk_flat']}",
            "if fl:",
            f"    total = min(total, {p['flag_cap']})",
            f'cred = case.get("{f["opt"]}")',
            "if cred is not None and cred > 0:",
            "    total = max(0, total - cred)",
            "return total",
        ]
        return _decide(lines)

    def rejected_bug_code(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        mutually_exclusive_bug = rng.random() < 0.5
        lines = [
            f'm = case["{f["metric"]}"]',
            f'fl = case["{f["flag"]}"]',
            f"total = {p['base']}",
            f"# Wait, let me check the two thresholds {p['t1']} and {p['t2']} for {f['metric']}.",
            f"# Let me check: when m > {p['t2']}, does the {p['r2']} surcharge replace {p['r1']} or stack on top?",
            f"# Actually, the prompt says 'In addition, if {f['metric']} > {p['t2']}', let me check both interpretations.",
            f"# Hold on, also check {f['count']} >= {p['min_bulk']} bulk fee of {p['bulk_flat']} when {f['flag']} is true.",
        ]
        if mutually_exclusive_bug:
            lines += [
                "# Wait, maybe use elif so we don't double-charge units above t2.",
                f"if m > {p['t2']}:",
                f"    total += (m - {p['t2']}) * {p['r2']}",
                f"elif m > {p['t1']}:",
                f"    total += (m - {p['t1']}) * {p['r1']}",
                f'if case["{f["count"]}"] >= {p["min_bulk"]} and not fl:',
                f"    total += {p['bulk_flat']}",
            ]
        else:
            lines += [
                "# Let me check: apply both marginal surcharges, then add bulk_flat before capping.",
                f"if m > {p['t1']}:",
                f"    total += (m - {p['t1']}) * {p['r1']}",
                f"if m > {p['t2']}:",
                f"    total += (m - {p['t2']}) * {p['r2']}",
                f"# Wait, does {f['flag']} waive {p['bulk_flat']} or only apply the cap at {p['flag_cap']}?",
                f'if case["{f["count"]}"] >= {p["min_bulk"]}:',
                f"    total += {p['bulk_flat']}",
            ]
        lines += [
            f"# Actually, cap at {p['flag_cap']} if {f['flag']} is true, then subtract optional {f['opt']}.",
            "if fl:",
            f"    total = min(total, {p['flag_cap']})",
            f'cred = case.get("{f["opt"]}")',
            "if cred is not None and cred > 0:",
            "    total = max(0, total - cred)",
            "return total",
        ]
        return _decide(lines)

    def rejected_truncated_reply(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> str:
        setup = [
            f'm = case["{f["metric"]}"]',
            f'fl = case["{f["flag"]}"]',
            f"total = {p['base']}",
        ]
        cycles = [
            [
                f"# Wait, let me check whether the surcharge above {p['t2']} stacks on top of the surcharge above {p['t1']}.",
                f"# If m = {p['t2'] + 2}, then (m - {p['t1']}) * {p['r1']} charges for all units above {p['t1']}.",
                f"# Actually, 'In addition, if {f['metric']} > {p['t2']}, add an extra ({f['metric']} - {p['t2']}) * {p['r2']}' means both apply!",
                f"# Hold on, let me verify m == {p['t1']}: strictly greater means 0 surcharge at {p['t1']}.",
                f"# Wait, what about m == {p['t2']}? First surcharge is ({p['t2'] - p['t1']}) * {p['r1']}, second is 0.",
            ],
            [
                f"# Let me check the bulk surcharge: {f['count']} >= {p['min_bulk']} and {f['flag']} is false.",
                f"# Wait, if {f['count']} == {p['min_bulk']}, '>=' means the flat {p['bulk_flat']} fee DOES apply.",
                f"# Actually, if {f['flag']} is true and {f['count']} >= {p['min_bulk']}, the bulk fee is skipped AND the subtotal is capped at {p['flag_cap']}.",
                f"# Hold on, what if {f['flag']} is false and subtotal exceeds {p['flag_cap']}? No cap applies when {f['flag']} is false!",
                f"# Let me re-read carefully: 'If {f['flag']} is true, cap the subtotal at {p['flag_cap']}'. Yes, only when true.",
            ],
            [
                f"# Wait, does {f['opt']} come BEFORE or AFTER the {p['flag_cap']} cap when {f['flag']} is true?",
                f"# Let me check the wording: 'Finally, if {f['opt']} is present, non-null, and positive, subtract {f['opt']}'.",
                f"# Actually, if total = {p['flag_cap'] + 20}, flag = True, cred = 5: cap first gives {p['flag_cap']} - 5 = {p['flag_cap'] - 5}.",
                f"# Subtracting first would give min({p['flag_cap'] + 15}, {p['flag_cap']}) = {p['flag_cap']}. So order matters!",
                f"# Hold on, let me verify the exact sentence order in the policy one more time.",
            ],
            [
                f"# Wait, what if {f['opt']} > total? Floor at 0 using max(0, total - cred).",
                f"# Let me check: if {f['opt']} is negative or 0, ignore it completely.",
                f"# Actually, what if {f['metric']} is negative? Then m > {p['t1']} and m > {p['t2']} are both False, so total stays {p['base']}.",
                f"# Hold on, could base fee {p['base']} ever be waived by {f['flag']}? No, only bulk_flat is conditional on not {f['flag']}.",
                f"# Wait, let me trace an example with m = {p['t2'] + 5}, count = {p['min_bulk']}, flag = False.",
            ],
        ]
        target = rng.randint(MIN_TRUNCATED_REJECTED_TOKENS + 30, MAX_TRUNCATED_REJECTED_TOKENS - 60)
        return _build_truncated_comment_loop(setup, cycles, rng, target)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> int:
        m = case[f["metric"]]
        fl = case[f["flag"]]
        total = p["base"]
        if m > p["t1"]:
            total += (m - p["t1"]) * p["r1"]
        if m > p["t2"]:
            total += (m - p["t2"]) * p["r2"]
        if case[f["count"]] >= p["min_bulk"] and not fl:
            total += p["bulk_flat"]
        if fl:
            total = min(total, p["flag_cap"])
        cred = case.get(f["opt"])
        if cred is not None and cred > 0:
            total = max(0, total - cred)
        return total

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        t1, t2, mb = p["t1"], p["t2"], p["min_bulk"]
        cases: list[dict[str, Any]] = [
            # Above t2 without flag (separates mutually_exclusive_bug)
            {f["metric"]: t2 + 4, f["count"]: mb - 1, f["flag"]: False},
            # Below t1 with bulk >= min_bulk and flag=True (separates bulk-not-waived bug)
            {f["metric"]: t1 - 2, f["count"]: mb, f["flag"]: True},
            # Exact threshold boundaries
            {f["metric"]: t1, f["count"]: mb - 1, f["flag"]: False},
            {f["metric"]: t1 + 1, f["count"]: mb, f["flag"]: False},
            {f["metric"]: t2, f["count"]: mb, f["flag"]: False},
            # High metric with flag=True and credit (tests cap BEFORE credit)
            {f["metric"]: t2 + 25, f["count"]: mb + 2, f["flag"]: True, f["opt"]: 7},
            # Credit larger than base floors at 0
            {f["metric"]: 0, f["count"]: 0, f["flag"]: False, f["opt"]: p["base"] + 20},
            # Negative credit ignored
            {f["metric"]: t1 + 3, f["count"]: mb, f["flag"]: False, f["opt"]: -5},
        ]
        while len(cases) < MIN_WITNESSES:
            c: dict[str, Any] = {
                f["metric"]: rng.randint(max(0, t1 - 15), t2 + 25),
                f["count"]: rng.randint(0, mb + 5),
                f["flag"]: rng.random() < 0.35,
            }
            _maybe_opt(rng, c, f["opt"], rng.randint(-3, 25))
            cases.append(c)
        return cases


TEMPLATES: tuple[_Template, ...] = (
    _MultibandStartedVsComplete(),
    _PeriodicBlackoutPhaseAlign(),
    _MultitierOverrideChain(),
    _CompoundThresholdSurcharge(),
)


def _verify_one(entry: dict[str, Any]) -> dict[str, Any]:
    """Verify strict zero-comment concise C1 chosen and failing inline-comment-loop rejected."""
    chosen_reply = entry["chosen"][0]["content"]
    rejected_reply = entry["rejected"][0]["content"]
    rejected_mode = entry["rejected_mode"]

    violations = validate_chosen_code_reply(chosen_reply, allow_reasoning=False)
    if violations:
        raise AntiCommentLoopVerificationError(f"{entry['id']}: chosen hygiene failed: {violations}")

    chosen_code = extract_program(chosen_reply)
    if not chosen_code:
        raise AntiCommentLoopVerificationError(f"{entry['id']}: failed to extract chosen code fence")

    chosen_comments = count_python_comments(chosen_code)
    if chosen_comments != 0:
        raise AntiCommentLoopVerificationError(
            f"{entry['id']}: chosen has {chosen_comments} Python comment(s) (must be strictly 0)"
        )

    chosen_feats = ast_features(chosen_code)
    if chosen_feats["while"]:
        raise AntiCommentLoopVerificationError(f"{entry['id']}: chosen contains banned while loop")

    chosen_tok = proxy_tokens(chosen_reply)
    if chosen_tok >= MAX_CHOSEN_PROXY_TOKENS:
        raise AntiCommentLoopVerificationError(
            f"{entry['id']}: chosen proxy_tokens={chosen_tok} >= {MAX_CHOSEN_PROXY_TOKENS}"
        )

    cases = entry["witness"]["cases"]
    truth = entry["witness"]["truth"]
    if len(cases) < MIN_WITNESSES:
        raise AntiCommentLoopVerificationError(
            f"{entry['id']}: insufficient witnesses ({len(cases)} < {MIN_WITNESSES})"
        )

    good = run_rule(chosen_code, cases)
    if not good.ok:
        raise AntiCommentLoopVerificationError(f"{entry['id']}: chosen failed C1 sandbox: {good.error}")
    good_matches = sum(same_output(o, t) for o, t in zip(good.outputs, truth, strict=True))
    if good_matches != len(truth):
        raise AntiCommentLoopVerificationError(
            f"{entry['id']}: chosen matched only {good_matches}/{len(truth)} witnesses"
        )

    rejected_tok = proxy_tokens(rejected_reply)
    if rejected_mode == "truncated_comment_loop":
        if not (MIN_TRUNCATED_REJECTED_TOKENS <= rejected_tok <= MAX_TRUNCATED_REJECTED_TOKENS):
            raise AntiCommentLoopVerificationError(
                f"{entry['id']}: truncated rejected proxy_tokens={rejected_tok} outside "
                f"[{MIN_TRUNCATED_REJECTED_TOKENS}, {MAX_TRUNCATED_REJECTED_TOKENS}]"
            )
        if rejected_reply.rstrip().endswith("```"):
            raise AntiCommentLoopVerificationError(f"{entry['id']}: truncated rejected unexpectedly closed fence")
        rejected_comments = count_python_comments(rejected_reply)
        if rejected_comments < 10:
            raise AntiCommentLoopVerificationError(
                f"{entry['id']}: truncated rejected has too few comment lines ({rejected_comments})"
            )
        extracted_bad = extract_program(rejected_reply)
        if extracted_bad is not None:
            bad = run_rule(extracted_bad, cases)
            if bad.ok:
                raise AntiCommentLoopVerificationError(
                    f"{entry['id']}: truncated rejected unexpectedly executed cleanly in C1"
                )
        rejected_b1 = 0.0
        rejected_failure = "unclosed_comment_loop"
    else:
        rejected_code = extract_program(rejected_reply)
        if not rejected_code:
            raise AntiCommentLoopVerificationError(f"{entry['id']}: comment_ramble_bug failed fence extraction")
        if rejected_code == chosen_code:
            raise AntiCommentLoopVerificationError(f"{entry['id']}: chosen and rejected code are identical")
        rejected_comments = count_python_comments(rejected_code)
        if rejected_comments < 6:
            raise AntiCommentLoopVerificationError(
                f"{entry['id']}: comment_ramble_bug has too few comment tokens ({rejected_comments})"
            )
        bad = run_rule(rejected_code, cases)
        if bad.ok:
            bad_matches = sum(same_output(o, t) for o, t in zip(bad.outputs, truth, strict=True))
            if bad_matches == len(truth):
                raise AntiCommentLoopVerificationError(
                    f"{entry['id']}: comment_ramble_bug passed all {len(truth)} witnesses"
                )
            rejected_b1 = round(bad_matches / len(truth), 4)
            rejected_failure = "comment_ramble_wrong_output"
        else:
            rejected_b1 = 0.0
            rejected_failure = "comment_ramble_c1_error"

    entry["ast"] = {"chosen": chosen_feats}
    entry["comment_counts"] = {"chosen": chosen_comments, "rejected": rejected_comments}
    entry["verification"] = {
        "witnesses": len(cases),
        "chosen_b1": 1.0,
        "rejected_b1": rejected_b1,
        "rejected_failed": True,
        "rejected_failure": rejected_failure,
    }
    return entry


def build_anti_comment_loop_pairs(
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    firewall: Firewall,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Generate `count` (default 96) deterministic, C1-verified, firewalled anti-comment-loop pairs."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if missing := _REQUIRED_SUITES.difference(firewall.receipt):
        raise ValueError("missing firewall suites: " + ", ".join(sorted(missing)))

    rng = Random(seed)
    candidates: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for idx in range(count):
        template = TEMPLATES[idx % len(TEMPLATES)]
        rejected_mode = REJECTED_MODES[(idx // len(TEMPLATES)) % len(REJECTED_MODES)]
        domain = DOMAINS[(idx + (idx // len(DOMAINS))) % len(DOMAINS)]
        f = template.fields(domain)
        schema = template.schema(domain, f)
        outputs = template.outputs(domain)

        for _attempt in range(32):
            params = template.sample_params(rng)
            text = template.policy_text(domain, f, params)
            chosen_code = template.chosen_code(domain, f, params)
            view = PolicyVersion(text=text, schema=schema, outputs=outputs, reference=chosen_code).compiler_view()
            prompt_text = compiler_prompt(view)
            if prompt_text not in seen_prompts:
                seen_prompts.add(prompt_text)
                break
        else:
            raise AntiCommentLoopVerificationError(f"could not sample unique prompt for idx={idx}")

        chosen_reply = _fence(chosen_code)
        if rejected_mode == "truncated_comment_loop":
            rejected_reply = template.rejected_truncated_reply(domain, f, params, rng)
        else:
            rejected_reply = _fence(template.rejected_bug_code(domain, f, params, rng))

        cases = template.sample_cases(domain, f, params, rng)
        truth = [template.truth(domain, f, params, c) for c in cases]

        row_id = f"anti-comment-loop-v3/{seed}/{idx:03d}/{domain.slug}/{template.name}/{rejected_mode}"
        check_firewall(
            firewall,
            row_id,
            domain.slug,
            text,
            prompt_text,
            chosen_reply,
            rejected_reply,
            *f.values(),
            *outputs,
        )

        candidates.append({
            "id": row_id,
            "split": "train",
            "license": "CC0-1.0",
            "generated_with": [GENERATOR_ID],
            "family": domain.slug,
            "domain": domain.slug,
            "template": template.name,
            "rejected_mode": rejected_mode,
            "outputs_kind": "numeric" if template.numeric else "categorical",
            "fields": [fld.name for fld in schema],
            "prompt": [{"role": "user", "content": prompt_text}],
            "chosen": [{"role": "assistant", "content": chosen_reply}],
            "rejected": [{"role": "assistant", "content": rejected_reply}],
            "proxy_tokens": {
                "prompt": proxy_tokens(prompt_text),
                "chosen": proxy_tokens(chosen_reply),
                "rejected": proxy_tokens(rejected_reply),
            },
            "witness": {
                "cases": cases,
                "truth": truth,
                "outputs": outputs,
                "optional_field": f["opt"],
            },
        })

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verified = list(pool.map(_verify_one, candidates))
    else:
        verified = [_verify_one(row) for row in candidates]

    return verified


def halo_pair(row: dict[str, Any]) -> dict[str, Any]:
    """Strip auditing metadata to emit a clean 3-key Halo SMPO preference row."""
    return {
        "prompt": row["prompt"],
        "chosen": row["chosen"],
        "rejected": row["rejected"],
    }


def all_field_names() -> set[str]:
    """Return the exact set of all field names emitted across all domains and templates."""
    names: set[str] = set()
    for d in DOMAINS:
        for t in TEMPLATES:
            names.update(t.fields(d).values())
    return names


def summarize_pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return deterministic summary metrics for manifests and tests."""
    chosen_toks = [r["proxy_tokens"]["chosen"] for r in rows]
    rejected_toks = [r["proxy_tokens"]["rejected"] for r in rows]
    modes: dict[str, int] = {}
    templates: dict[str, int] = {}
    domains: dict[str, int] = {}
    for r in rows:
        modes[r["rejected_mode"]] = modes.get(r["rejected_mode"], 0) + 1
        templates[r["template"]] = templates.get(r["template"], 0) + 1
        domains[r["domain"]] = domains.get(r["domain"], 0) + 1
    return {
        "count": len(rows),
        "generated_with": [GENERATOR_ID],
        "license": "CC0-1.0",
        "rejected_modes": dict(sorted(modes.items())),
        "templates": dict(sorted(templates.items())),
        "domains": dict(sorted(domains.items())),
        "chosen_comment_total": sum(r["comment_counts"]["chosen"] for r in rows),
        "rejected_comment_min": min(r["comment_counts"]["rejected"] for r in rows) if rows else 0,
        "chosen_while_count": sum(1 for r in rows if r["ast"]["chosen"]["while"]),
        "chosen_b1_min": min(r["verification"]["chosen_b1"] for r in rows) if rows else 0.0,
        "rejected_pass_count": sum(1 for r in rows if not r["verification"]["rejected_failed"]),
        "chosen_proxy_tokens": {
            "min": min(chosen_toks) if chosen_toks else 0,
            "max": max(chosen_toks) if chosen_toks else 0,
            "mean": round(sum(chosen_toks) / len(chosen_toks), 2) if chosen_toks else 0.0,
        },
        "rejected_proxy_tokens": {
            "min": min(rejected_toks) if rejected_toks else 0,
            "max": max(rejected_toks) if rejected_toks else 0,
            "mean": round(sum(rejected_toks) / len(rejected_toks), 2) if rejected_toks else 0.0,
        },
        "canonical_sha256_inputs": len(json_text(rows)),
    }
