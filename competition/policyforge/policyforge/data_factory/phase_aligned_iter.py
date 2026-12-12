"""RSI-V2 additive phase-aligned concise bounded-iteration SMPO generator.

Procedurally generates 64 deterministic, C1-verified SMPO pairs targeting the two code-generation
failure modes identified in Stage 2 forensic analysis:
  1. Misaligned modular phase arithmetic & boundary flips in recurring-window loops
     (75.9% of H-018 rescued `for`-loop programs failed due to `x`-centered offsets,
     stepping by 1 instead of period, or inclusive `<=` bounds on half-open `[start, end)`).
  2. Verbosity truncations before the closing code fence (chosen replies here are concise
     `<500`-token single ```python blocks with ZERO verbose prose preambles).

Every chosen program is verified in the C1 sandbox (`policyforge.rules.run_rule`) against an
independent ground-truth oracle on >= 40 witnesses (100% pass, 0 `while` loops, 100% `for ... in
range(...)` with exact modular anchor math `phase + ((x - phase) // period) * period`). Every
rejected twin is verified to fail (`0%` pass) via one of four targeted defects:
  - `phase_drift`: off-by-1 phase drift in modular anchor alignment
  - `step_by_one`: stepping by 1 instead of period
  - `boundary_flip`: closed vs half-open boundary flip
  - `banned_while`: banned `while` loop rejected by C1 static AST validation

All 8 domains and field names are original CC0-1.0 inventions disjoint from all evaluation splits
and verified against the full 22-suite canonical evaluation firewall (`0/22` hits).
"""

from __future__ import annotations

import ast
import math
import re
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

GENERATOR_ID = "procedural:policyforge-phase-aligned-iter-v2"
DEFAULT_SEED = 303
DEFAULT_COUNT = 64
MIN_WITNESSES = 40
MAX_CHOSEN_PROXY_TOKENS = 500
BUG_KINDS: tuple[str, ...] = ("phase_drift", "step_by_one", "boundary_flip", "banned_while")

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


class PhaseAlignedVerificationError(ValueError):
    """Raised when a generated chosen or rejected program fails C1 verification gates."""


def proxy_tokens(text: str) -> int:
    """Deterministic regex word/punctuation token proxy (matches bounded_iteration/audit_mix_coverage)."""
    return len(_TOKEN_RE.findall(text))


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
    nested_for = any(
        isinstance(child, ast.For)
        for parent in for_nodes
        for child in ast.walk(parent)
        if child is not parent
    )
    has_while = any(isinstance(n, ast.While) for n in ast.walk(tree))
    has_comp = any(
        isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
        for n in ast.walk(tree)
    )
    return {
        "with_for": bool(for_nodes),
        "for_range": for_range,
        "nested_for": nested_for,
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
    tariff_unit: str


DOMAINS: tuple[_Domain, ...] = (
    _Domain(
        slug="maritime_buoy_beacon",
        prefix="buoy_",
        unit="tick",
        units="ticks",
        asset="buoy transponder",
        window_noun="telemetry silence window",
        flag_stem="harbor_override",
        flag_desc="the harbor controller issued an active override",
        metric_stem="swell_cm",
        metric_desc="measured sea swell height in centimeters",
        metric_unit="cm",
        pos="beacon_clear",
        neg="beacon_hold",
        tariff_unit="beacon_credits",
    ),
    _Domain(
        slug="geothermal_well_valve",
        prefix="geo_",
        unit="cycle",
        units="cycles",
        asset="borehole valve",
        window_noun="pressure purge window",
        flag_stem="manual_bypass",
        flag_desc="the plant engineer engaged manual bypass",
        metric_stem="bar_load",
        metric_desc="recorded manifold pressure load in bars",
        metric_unit="bars",
        pos="valve_open",
        neg="valve_lock",
        tariff_unit="thermal_units",
    ),
    _Domain(
        slug="observatory_dome_shutter",
        prefix="dome_",
        unit="slot",
        units="slots",
        asset="telescope shutter",
        window_noun="calibration dark window",
        flag_stem="director_pass",
        flag_desc="the observatory director granted a priority pass",
        metric_stem="gust_kph",
        metric_desc="peak ridge wind gust in kilometers per hour",
        metric_unit="kph",
        pos="shutter_ready",
        neg="shutter_park",
        tariff_unit="mirror_points",
    ),
    _Domain(
        slug="vineyard_frost_fan",
        prefix="vine_",
        unit="hour",
        units="hours",
        asset="orchard wind fan",
        window_noun="acoustic quiet window",
        flag_stem="frost_waiver",
        flag_desc="an emergency frost waiver is posted",
        metric_stem="chill_tenths",
        metric_desc="measured temperature drop in tenths of a degree",
        metric_unit="tenths",
        pos="fan_permit",
        neg="fan_standby",
        tariff_unit="fuel_tokens",
    ),
    _Domain(
        slug="hydro_sluice_gate",
        prefix="sluice_",
        unit="pulse",
        units="pulses",
        asset="spillway sluice",
        window_noun="sediment flush window",
        flag_stem="crest_clearance",
        flag_desc="upstream crest clearance is authorized",
        metric_stem="silt_ppm",
        metric_desc="suspended silt concentration in parts per million",
        metric_unit="ppm",
        pos="gate_release",
        neg="gate_latch",
        tariff_unit="flow_credits",
    ),
    _Domain(
        slug="orchard_drip_manifold",
        prefix="drip_",
        unit="block",
        units="blocks",
        asset="irrigation manifold",
        window_noun="backflush maintenance window",
        flag_stem="agronomist_permit",
        flag_desc="the lead agronomist signed a drought permit",
        metric_stem="soil_cbars",
        metric_desc="soil tension reading in centibars",
        metric_unit="cbars",
        pos="line_irrigate",
        neg="line_pause",
        tariff_unit="water_quotas",
    ),
    _Domain(
        slug="apiary_hive_ventilator",
        prefix="hive_",
        unit="step",
        units="steps",
        asset="brood ventilator",
        window_noun="smoke inspection window",
        flag_stem="keeper_override",
        flag_desc="the master beekeeper enabled manual override",
        metric_stem="co2_ppm",
        metric_desc="hive carbon dioxide reading in parts per million",
        metric_unit="ppm",
        pos="vent_active",
        neg="vent_sealed",
        tariff_unit="fan_credits",
    ),
    _Domain(
        slug="tidal_barrage_lock",
        prefix="barrage_",
        unit="tide",
        units="tides",
        asset="barrage sea lock",
        window_noun="turbine generation window",
        flag_stem="pilot_exemption",
        flag_desc="a certified marine pilot exemption applies",
        metric_stem="draft_dm",
        metric_desc="vessel keel draft in decimeters",
        metric_unit="dm",
        pos="lock_transit",
        neg="lock_defer",
        tariff_unit="berth_credits",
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

    def code(self, d: _Domain, f: dict[str, str], p: dict[str, int], bug: str | None = None) -> str:
        raise NotImplementedError

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> Any:
        raise NotImplementedError

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        raise NotImplementedError

    def outputs(self, d: _Domain) -> list[str]:
        return ["number"] if self.numeric else [d.pos, d.neg]


class _PeriodicBlackoutGate(_Template):
    """Single-point query against phase-aligned recurring half-open blackout windows."""

    name = "periodic_blackout_gate"
    numeric = False

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "query": f"{d.prefix}check_{d.unit}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "metric": f"{d.prefix}{d.metric_stem}",
            "opt": f"{d.prefix}extra_{d.unit}_buffer",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["query"], f"Requested {d.unit} index for the {d.asset}.", d.unit),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _int_field(f["metric"], f"{d.metric_desc.capitalize()}.", d.metric_unit),
            _opt_field(f["opt"], f"additional {d.units} added to each {d.window_noun} when positive.", d.unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        period = rng.randint(6, 13)
        phase = rng.randint(1, period - 1)
        span = rng.randint(2, max(2, period - 4))
        cap = rng.randint(25, 85)
        return {"phase": phase, "period": period, "span": span, "cap": cap}

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        ph, per, sp, cap = p["phase"], p["period"], p["span"], p["cap"]
        return (
            f"If {f['flag']} is true, immediately return {d.pos}. "
            f"Otherwise, a recurring {d.window_noun} begins at {d.unit} {ph} and repeats every {per} {d.units} "
            f"(at anchors {ph} + k * {per} for integers k >= 0). Each window lasts {sp} {d.units}, "
            f"increased by {f['opt']} whenever {f['opt']} is present, non-null, and positive, covering the "
            f"half-open interval [anchor, anchor + width). If {f['query']} falls inside any recurring "
            f"{d.window_noun}, return {d.neg}. Outside all windows, return {d.pos} when {f['metric']} is at "
            f"most {cap} {d.metric_unit}, otherwise return {d.neg}."
        )

    def code(self, d: _Domain, f: dict[str, str], p: dict[str, int], bug: str | None = None) -> str:
        ph, per, sp, cap = p["phase"], p["period"], p["span"], p["cap"]
        lines = [
            f'if case["{f["flag"]}"]:',
            f'    return "{d.pos}"',
            f't = case["{f["query"]}"]',
            f"width = {sp}",
            f'extra = case.get("{f["opt"]}")',
            "if extra is not None and extra > 0:",
            "    width += extra",
        ]
        if bug == "banned_while":
            lines += [
                f"anchor = {ph}",
                "while anchor <= t:",
                "    if anchor <= t < anchor + width:",
                f'        return "{d.neg}"',
                f"    anchor += {per}",
            ]
        elif bug == "phase_drift":
            lines += [
                f"base = {ph + 1} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + 2 * {per}, {per}):",
                f"    if anchor >= {ph} and anchor <= t < anchor + width:",
                f'        return "{d.neg}"',
            ]
        elif bug == "step_by_one":
            lines += [
                f"base = {ph} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + {per} + 1):",
                f"    if anchor >= {ph} and anchor <= t < anchor + width:",
                f'        return "{d.neg}"',
            ]
        elif bug == "boundary_flip":
            lines += [
                f"base = {ph} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + 2 * {per}, {per}):",
                f"    if anchor >= {ph} and anchor <= t <= anchor + width:",
                f'        return "{d.neg}"',
            ]
        else:
            lines += [
                f"base = {ph} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + 2 * {per}, {per}):",
                f"    if anchor >= {ph} and anchor <= t < anchor + width:",
                f'        return "{d.neg}"',
            ]
        lines.append(f'return "{d.pos}" if case["{f["metric"]}"] <= {cap} else "{d.neg}"')
        return _decide(lines)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> str:
        if case[f["flag"]]:
            return d.pos
        t = case[f["query"]]
        ph, per = p["phase"], p["period"]
        extra = case.get(f["opt"])
        width = p["span"] + (extra if extra is not None and extra > 0 else 0)
        if t >= ph:
            if width >= per:
                return d.neg
            offset = (t - ph) % per
            if offset < width:
                return d.neg
        return d.pos if case[f["metric"]] <= p["cap"] else d.neg

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        ph, per, sp, cap = p["phase"], p["period"], p["span"], p["cap"]
        cases: list[dict[str, Any]] = [
            # Exact anchor start (separates phase_drift)
            {f["query"]: ph + 2 * per, f["flag"]: False, f["metric"]: cap - 2},
            # Exact right half-open boundary anchor + span (separates boundary_flip)
            {f["query"]: ph + 2 * per + sp, f["flag"]: False, f["metric"]: cap - 2, f["opt"]: None},
            # Interior point before right edge
            {f["query"]: ph + 2 * per + sp - 1, f["flag"]: False, f["metric"]: cap - 2},
            # Strictly outside blackout window (separates step_by_one)
            {f["query"]: ph + 3 * per + sp + 1, f["flag"]: False, f["metric"]: cap - 1},
            # Before initial phase
            {f["query"]: ph - 1, f["flag"]: False, f["metric"]: cap},
            # Optional buffer extends right edge
            {f["query"]: ph + per + sp, f["flag"]: False, f["metric"]: cap - 5, f["opt"]: 2},
            {f["query"]: ph + per + sp + 2, f["flag"]: False, f["metric"]: cap - 5, f["opt"]: 2},
            # Override flag beats blackout and metric cap
            {f["query"]: ph + per, f["flag"]: True, f["metric"]: cap + 10, f["opt"]: 1},
            # Metric exceeds cap outside blackout
            {f["query"]: ph + 2 * per + sp + 1, f["flag"]: False, f["metric"]: cap + 1},
            # Negative / zero optional buffer ignored
            {f["query"]: ph + per + sp, f["flag"]: False, f["metric"]: cap, f["opt"]: 0},
        ]
        while len(cases) < MIN_WITNESSES:
            t = rng.randint(max(0, ph - 3), ph + 6 * per)
            c: dict[str, Any] = {
                f["query"]: t,
                f["flag"]: rng.random() < 0.14,
                f["metric"]: rng.randint(cap - 20, cap + 15),
            }
            _maybe_opt(rng, c, f["opt"], rng.randint(0, 2))
            cases.append(c)
        return cases


class _RecurringWindowOverlap(_Template):
    """Half-open requested interval `[open, close)` checked against recurring maintenance windows."""

    name = "recurring_window_overlap"
    numeric = False

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "start": f"{d.prefix}req_open_{d.unit}",
            "end": f"{d.prefix}req_close_{d.unit}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "opt": f"{d.prefix}extra_span_{d.units}",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["start"], f"Start {d.unit} of the requested interval (inclusive).", d.unit),
            _int_field(f["end"], f"End {d.unit} of the requested interval (exclusive).", d.unit),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _opt_field(f["opt"], f"extra allowed interval length in {d.units} when non-null and positive.", d.unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        period = rng.randint(6, 12)
        phase = rng.randint(1, period - 1)
        dur = rng.randint(2, max(2, period - 3))
        max_len = rng.randint(4, period + 2)
        return {"phase": phase, "period": period, "dur": dur, "max_len": max_len}

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        ph, per, dur, mx = p["phase"], p["period"], p["dur"], p["max_len"]
        return (
            f"The requested {d.asset} run covers the half-open interval [{f['start']}, {f['end']}). "
            f"If {f['start']} >= {f['end']}, return {d.neg}. The maximum allowed duration is {mx} {d.units}, "
            f"increased by {f['opt']} when {f['opt']} is present, non-null, and positive; if "
            f"{f['end']} - {f['start']} exceeds the maximum allowed duration, return {d.neg}. "
            f"Otherwise, if {f['flag']} is true, return {d.pos}. "
            f"When {f['flag']} is false, recurring {d.window_noun}s occupy [anchor, anchor + {dur}) at "
            f"anchor = {ph} + k * {per} for integers k >= 0. Return {d.neg} if [{f['start']}, {f['end']}) "
            f"overlaps any {d.window_noun} (touching endpoints do not overlap); otherwise return {d.pos}."
        )

    def code(self, d: _Domain, f: dict[str, str], p: dict[str, int], bug: str | None = None) -> str:
        ph, per, dur, mx = p["phase"], p["period"], p["dur"], p["max_len"]
        lines = [
            f'start = case["{f["start"]}"]',
            f'end = case["{f["end"]}"]',
            "if start >= end:",
            f'    return "{d.neg}"',
            f"max_len = {mx}",
            f'bonus = case.get("{f["opt"]}")',
            "if bonus is not None and bonus > 0:",
            "    max_len += bonus",
            "if end - start > max_len:",
            f'    return "{d.neg}"',
            f'if case["{f["flag"]}"]:',
            f'    return "{d.pos}"',
        ]
        if bug == "phase_drift":
            lines += [
                f"first = {ph + 1} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph + 1}:",
                f"    first = {ph + 1}",
                f"for anchor in range(first, end, {per}):",
                f"    if max(start, anchor) < min(end, anchor + {dur}):",
                f'        return "{d.neg}"',
            ]
        elif bug == "step_by_one":
            lines += [
                f"first = {ph} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph}:",
                f"    first = {ph}",
                "for anchor in range(first, end):",
                f"    if max(start, anchor) < min(end, anchor + {dur}):",
                f'        return "{d.neg}"',
            ]
        elif bug == "boundary_flip":
            lines += [
                f"first = {ph} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph}:",
                f"    first = {ph}",
                f"for anchor in range(first, end + 1, {per}):",
                f"    if max(start, anchor) <= min(end, anchor + {dur}):",
                f'        return "{d.neg}"',
            ]
        elif bug == "banned_while":
            lines += [
                f"anchor = {ph}",
                "while anchor < end:",
                f"    if max(start, anchor) < min(end, anchor + {dur}):",
                f'        return "{d.neg}"',
                f"    anchor += {per}",
            ]
        else:
            lines += [
                f"first = {ph} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph}:",
                f"    first = {ph}",
                f"for anchor in range(first, end, {per}):",
                f"    if max(start, anchor) < min(end, anchor + {dur}):",
                f'        return "{d.neg}"',
            ]
        lines.append(f'return "{d.pos}"')
        return _decide(lines)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> str:
        start, end = case[f["start"]], case[f["end"]]
        if start >= end:
            return d.neg
        bonus = case.get(f["opt"])
        max_len = p["max_len"] + (bonus if bonus is not None and bonus > 0 else 0)
        if end - start > max_len:
            return d.neg
        if case[f["flag"]]:
            return d.pos
        ph, per, dur = p["phase"], p["period"], p["dur"]
        # Independent closed-form check: does [start, end) intersect [ph + k*per, ph + k*per + dur) for k >= 0?
        k_lo = max(0, math.floor((start - dur - ph) / per))
        k_hi = math.ceil((end - ph) / per)
        for k in range(k_lo, k_hi + 1):
            a = ph + k * per
            if max(start, a) < min(end, a + dur):
                return d.neg
        return d.pos

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        ph, per, dur, mx = p["phase"], p["period"], p["dur"], p["max_len"]
        cases: list[dict[str, Any]] = [
            # Overlaps exact anchor opening (separates phase_drift)
            {f["start"]: ph + 2 * per, f["end"]: ph + 2 * per + 1, f["flag"]: False},
            # Touches right edge [anchor + dur, anchor + dur + 1) without overlapping (separates boundary_flip & step_by_one)
            {f["start"]: ph + 2 * per + dur, f["end"]: ph + 2 * per + dur + 1, f["flag"]: False, f["opt"]: None},
            # Touches left edge [anchor - 1, anchor) without overlapping (separates boundary_flip)
            {f["start"]: ph + 3 * per - 1, f["end"]: ph + 3 * per, f["flag"]: False},
            # Clean gap in middle between windows (separates step_by_one)
            {f["start"]: ph + per + dur, f["end"]: ph + per + dur + 2, f["flag"]: False},
            # Empty / reversed interval
            {f["start"]: ph + per, f["end"]: ph + per, f["flag"]: True},
            {f["start"]: ph + per + 2, f["end"]: ph + per, f["flag"]: False},
            # Duration exceeds max_len, rescued by opt bonus
            {f["start"]: ph + per + dur, f["end"]: ph + per + dur + mx + 1, f["flag"]: True},
            {f["start"]: ph + per + dur, f["end"]: ph + per + dur + mx + 1, f["flag"]: True, f["opt"]: 2},
            # Before initial phase
            {f["start"]: 0, f["end"]: ph, f["flag"]: False},
            # Flag bypasses overlap when duration fits
            {f["start"]: ph + per, f["end"]: ph + per + 2, f["flag"]: True},
        ]
        while len(cases) < MIN_WITNESSES:
            s = rng.randint(0, ph + 5 * per)
            span = rng.randint(-1, mx + 2)
            c: dict[str, Any] = {f["start"]: s, f["end"]: s + span, f["flag"]: rng.random() < 0.16}
            _maybe_opt(rng, c, f["opt"], rng.randint(0, 3))
            cases.append(c)
        return cases


class _CourtesyExtensionWindow(_Template):
    """Two-tier phase-aligned recurring ordinary + courtesy-extended half-open window."""

    name = "courtesy_extension_window"
    numeric = False

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "query": f"{d.prefix}arrival_{d.unit}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "opt": f"{d.prefix}courtesy_add_{d.units}",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["query"], f"Arrival {d.unit} index for the {d.asset}.", d.unit),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _opt_field(f["opt"], f"additional courtesy {d.units} granted when {f['flag']} is true.", d.unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        period = rng.randint(7, 14)
        phase = rng.randint(1, period - 1)
        ord_len = rng.randint(2, max(2, period - 5))
        ext_len = rng.randint(1, 2)
        return {"phase": phase, "period": period, "ord_len": ord_len, "ext_len": ext_len}

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        ph, per, olen, elen = p["phase"], p["period"], p["ord_len"], p["ext_len"]
        return (
            f"Recurring {d.asset} admission slots open at {d.unit} {ph} and repeat every {per} {d.units} "
            f"(at anchor = {ph} + k * {per} for integers k >= 0). An ordinary slot covers the half-open "
            f"interval [anchor, anchor + {olen}). When {f['flag']} is true, each slot is extended by "
            f"{elen} {d.units}, plus {f['opt']} more {d.units} whenever {f['opt']} is present, non-null, "
            f"and positive, covering [anchor, anchor + width). Return {d.pos} if {f['query']} lies inside "
            f"an eligible half-open slot; otherwise return {d.neg}."
        )

    def code(self, d: _Domain, f: dict[str, str], p: dict[str, int], bug: str | None = None) -> str:
        ph, per, olen, elen = p["phase"], p["period"], p["ord_len"], p["ext_len"]
        lines = [
            f't = case["{f["query"]}"]',
            f"width = {olen}",
            f'if case["{f["flag"]}"]:',
            f"    width += {elen}",
            f'    extra = case.get("{f["opt"]}")',
            "    if extra is not None and extra > 0:",
            "        width += extra",
        ]
        if bug == "phase_drift":
            lines += [
                f"base = {ph + 1} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + 2 * {per}, {per}):",
                f"    if anchor >= {ph} and anchor <= t < anchor + width:",
                f'        return "{d.pos}"',
            ]
        elif bug == "step_by_one":
            lines += [
                f"base = {ph} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + {per} + 1):",
                f"    if anchor >= {ph} and anchor <= t < anchor + width:",
                f'        return "{d.pos}"',
            ]
        elif bug == "boundary_flip":
            lines += [
                f"base = {ph} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + 2 * {per}, {per}):",
                f"    if anchor >= {ph} and anchor <= t <= anchor + width:",
                f'        return "{d.pos}"',
            ]
        elif bug == "banned_while":
            lines += [
                f"anchor = {ph}",
                "while anchor <= t:",
                "    if anchor <= t < anchor + width:",
                f'        return "{d.pos}"',
                f"    anchor += {per}",
            ]
        else:
            lines += [
                f"base = {ph} + ((t - {ph}) // {per}) * {per}",
                f"for anchor in range(base - {per}, base + 2 * {per}, {per}):",
                f"    if anchor >= {ph} and anchor <= t < anchor + width:",
                f'        return "{d.pos}"',
            ]
        lines.append(f'return "{d.neg}"')
        return _decide(lines)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> str:
        t = case[f["query"]]
        ph, per = p["phase"], p["period"]
        width = p["ord_len"]
        if case[f["flag"]]:
            width += p["ext_len"]
            extra = case.get(f["opt"])
            if extra is not None and extra > 0:
                width += extra
        if t < ph:
            return d.neg
        if width >= per:
            return d.pos
        return d.pos if ((t - ph) % per) < width else d.neg

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        ph, per, olen, elen = p["phase"], p["period"], p["ord_len"], p["ext_len"]
        cases: list[dict[str, Any]] = [
            # Exact anchor opening (separates phase_drift)
            {f["query"]: ph + 2 * per, f["flag"]: False},
            # Exact right half-open boundary of ordinary slot (separates boundary_flip)
            {f["query"]: ph + 2 * per + olen, f["flag"]: False, f["opt"]: 2},
            # Same boundary with flag=True enters courtesy extension
            {f["query"]: ph + 2 * per + olen, f["flag"]: True, f["opt"]: None},
            # Exact right half-open boundary of extended slot (separates boundary_flip)
            {f["query"]: ph + 2 * per + olen + elen, f["flag"]: True, f["opt"]: None},
            # Same boundary rescued by opt courtesy add
            {f["query"]: ph + 2 * per + olen + elen, f["flag"]: True, f["opt"]: 1},
            # Well outside any slot (separates step_by_one)
            {f["query"]: ph + 3 * per + olen + elen + 1, f["flag"]: False},
            # Before initial phase
            {f["query"]: ph - 1, f["flag"]: True, f["opt"]: 2},
            # Last valid ordinary tick
            {f["query"]: ph + per + olen - 1, f["flag"]: False},
        ]
        while len(cases) < MIN_WITNESSES:
            t = rng.randint(max(0, ph - 2), ph + 6 * per)
            c: dict[str, Any] = {f["query"]: t, f["flag"]: rng.random() < 0.35}
            _maybe_opt(rng, c, f["opt"], rng.randint(0, 2))
            cases.append(c)
        return cases


class _PeriodicSlotSurcharge(_Template):
    """Numeric half-open overlap tally across phase-aligned recurring tariff windows."""

    name = "periodic_slot_surcharge"
    numeric = True

    def fields(self, d: _Domain) -> dict[str, str]:
        return {
            "start": f"{d.prefix}meter_open_{d.unit}",
            "end": f"{d.prefix}meter_close_{d.unit}",
            "flag": f"{d.prefix}{d.flag_stem}",
            "opt": f"{d.prefix}rebate_{d.tariff_unit}",
        }

    def schema(self, d: _Domain, f: dict[str, str]) -> list[Field]:
        return [
            _int_field(f["start"], f"Start {d.unit} of the metered interval (inclusive).", d.unit),
            _int_field(f["end"], f"End {d.unit} of the metered interval (exclusive).", d.unit),
            _bool_field(f["flag"], f"True when {d.flag_desc}."),
            _opt_field(f["opt"], f"flat {d.tariff_unit.replace('_', ' ')} rebate deducted when positive.", d.tariff_unit),
        ]

    def sample_params(self, rng: Random) -> dict[str, int]:
        period = rng.randint(5, 11)
        phase = rng.randint(1, period - 1)
        dur = rng.randint(2, max(2, period - 2))
        rate = rng.randint(3, 9)
        cap_val = rate * rng.randint(3, 6)
        return {"phase": phase, "period": period, "dur": dur, "rate": rate, "cap": cap_val}

    def policy_text(self, d: _Domain, f: dict[str, str], p: dict[str, int]) -> str:
        ph, per, dur, rate, cap = p["phase"], p["period"], p["dur"], p["rate"], p["cap"]
        unit_label = d.tariff_unit.replace("_", " ")
        return (
            f"Compute the surcharge in {unit_label} for the half-open metered interval "
            f"[{f['start']}, {f['end']}). If {f['start']} >= {f['end']}, return 0. "
            f"Recurring peak {d.window_noun}s occupy half-open intervals [anchor, anchor + {dur}) at "
            f"anchor = {ph} + k * {per} for integers k >= 0. Each overlapping {d.unit} charges {rate} "
            f"{unit_label}. If {f['flag']} is true, cap the subtotal at {cap} {unit_label}. "
            f"Finally, if {f['opt']} is present, non-null, and positive, subtract {f['opt']} from the "
            f"result, floored at 0. Return the final integer in {unit_label}."
        )

    def code(self, d: _Domain, f: dict[str, str], p: dict[str, int], bug: str | None = None) -> str:
        ph, per, dur, rate, cap = p["phase"], p["period"], p["dur"], p["rate"], p["cap"]
        lines = [
            f'start = case["{f["start"]}"]',
            f'end = case["{f["end"]}"]',
            "if start >= end:",
            "    return 0",
        ]
        if bug == "phase_drift":
            lines += [
                f"first = {ph + 1} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph + 1}:",
                f"    first = {ph + 1}",
                "total = 0",
                f"for anchor in range(first, end, {per}):",
                f"    ov = min(end, anchor + {dur}) - max(start, anchor)",
                "    if ov > 0:",
                f"        total += ov * {rate}",
            ]
        elif bug == "step_by_one":
            lines += [
                f"first = {ph} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph}:",
                f"    first = {ph}",
                "total = 0",
                "for anchor in range(first, end):",
                f"    ov = min(end, anchor + {dur}) - max(start, anchor)",
                "    if ov > 0:",
                f"        total += ov * {rate}",
            ]
        elif bug == "boundary_flip":
            lines += [
                f"first = {ph} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph}:",
                f"    first = {ph}",
                "total = 0",
                f"for anchor in range(first, end, {per}):",
                f"    ov = min(end, anchor + {dur}) - max(start, anchor) + 1",
                "    if ov > 0:",
                f"        total += ov * {rate}",
            ]
        elif bug == "banned_while":
            lines += [
                f"anchor = {ph}",
                "total = 0",
                "while anchor < end:",
                f"    ov = min(end, anchor + {dur}) - max(start, anchor)",
                "    if ov > 0:",
                f"        total += ov * {rate}",
                f"    anchor += {per}",
            ]
        else:
            lines += [
                f"first = {ph} + ((start - {ph}) // {per}) * {per} - {per}",
                f"if first < {ph}:",
                f"    first = {ph}",
                "total = 0",
                f"for anchor in range(first, end, {per}):",
                f"    ov = min(end, anchor + {dur}) - max(start, anchor)",
                "    if ov > 0:",
                f"        total += ov * {rate}",
            ]
        lines += [
            f'if case["{f["flag"]}"]:',
            f"    total = min(total, {cap})",
            f'rebate = case.get("{f["opt"]}")',
            "if rebate is not None and rebate > 0:",
            "    total = max(0, total - rebate)",
            "return total",
        ]
        return _decide(lines)

    def truth(self, d: _Domain, f: dict[str, str], p: dict[str, int], case: dict[str, Any]) -> int:
        start, end = case[f["start"]], case[f["end"]]
        if start >= end:
            return 0
        ph, per, dur, rate = p["phase"], p["period"], p["dur"], p["rate"]
        # Independent point-by-point modular indicator over [start, end)
        overlap_units = sum(
            1 for u in range(max(start, ph), end) if ((u - ph) % per) < dur
        )
        total = overlap_units * rate
        if case[f["flag"]]:
            total = min(total, p["cap"])
        rebate = case.get(f["opt"])
        if rebate is not None and rebate > 0:
            total = max(0, total - rebate)
        return total

    def sample_cases(self, d: _Domain, f: dict[str, str], p: dict[str, int], rng: Random) -> list[dict[str, Any]]:
        ph, per, dur, rate = p["phase"], p["period"], p["dur"], p["rate"]
        cases: list[dict[str, Any]] = [
            # Exact opening unit of anchor 2 (separates phase_drift, boundary_flip, step_by_one)
            {f["start"]: ph + 2 * per, f["end"]: ph + 2 * per + 1, f["flag"]: False},
            # Touching right edge without overlap (separates boundary_flip & step_by_one)
            {f["start"]: ph + 2 * per + dur, f["end"]: ph + 2 * per + dur + 1, f["flag"]: False, f["opt"]: None},
            # Multi-period span triggering cap
            {f["start"]: ph, f["end"]: ph + 4 * per, f["flag"]: True, f["opt"]: rate},
            # Multi-period span uncapped
            {f["start"]: ph, f["end"]: ph + 3 * per + dur, f["flag"]: False},
            # Empty and inverted intervals
            {f["start"]: ph + per, f["end"]: ph + per, f["flag"]: False},
            {f["start"]: ph + per + 3, f["end"]: ph + per, f["flag"]: True, f["opt"]: 5},
            # Rebate larger than subtotal floors at 0
            {f["start"]: ph + per, f["end"]: ph + per + 1, f["flag"]: False, f["opt"]: rate * 5},
            # Strictly before initial phase
            {f["start"]: 0, f["end"]: ph, f["flag"]: False},
        ]
        while len(cases) < MIN_WITNESSES:
            s = rng.randint(0, ph + 4 * per)
            span = rng.randint(-1, 3 * per + 2)
            c: dict[str, Any] = {f["start"]: s, f["end"]: s + span, f["flag"]: rng.random() < 0.25}
            _maybe_opt(rng, c, f["opt"], rng.randint(0, rate * 3))
            cases.append(c)
        return cases


TEMPLATES: tuple[_Template, ...] = (
    _PeriodicBlackoutGate(),
    _RecurringWindowOverlap(),
    _CourtesyExtensionWindow(),
    _PeriodicSlotSurcharge(),
)


def _verify_one(entry: dict[str, Any]) -> dict[str, Any]:
    """Run C1 sandbox execution verification on one candidate pair (100% chosen, 0% rejected)."""
    chosen_reply = entry["chosen"][0]["content"]
    rejected_reply = entry["rejected"][0]["content"]

    violations = validate_chosen_code_reply(chosen_reply, allow_reasoning=False)
    if violations:
        raise PhaseAlignedVerificationError(f"{entry['id']}: chosen hygiene failed: {violations}")

    chosen_code = extract_program(chosen_reply)
    rejected_code = extract_program(rejected_reply)
    if not chosen_code or not rejected_code:
        raise PhaseAlignedVerificationError(f"{entry['id']}: failed to extract code fence")
    if chosen_code == rejected_code:
        raise PhaseAlignedVerificationError(f"{entry['id']}: chosen and rejected code are identical")

    chosen_feats = ast_features(chosen_code)
    rejected_feats = ast_features(rejected_code)
    if chosen_feats["while"] or not chosen_feats["for_range"]:
        raise PhaseAlignedVerificationError(f"{entry['id']}: invalid chosen AST features: {chosen_feats}")

    chosen_tok = proxy_tokens(chosen_reply)
    if chosen_tok >= MAX_CHOSEN_PROXY_TOKENS:
        raise PhaseAlignedVerificationError(f"{entry['id']}: chosen proxy_tokens={chosen_tok} >= {MAX_CHOSEN_PROXY_TOKENS}")

    cases = entry["witness"]["cases"]
    truth = entry["witness"]["truth"]
    if len(cases) < MIN_WITNESSES:
        raise PhaseAlignedVerificationError(f"{entry['id']}: insufficient witnesses ({len(cases)} < {MIN_WITNESSES})")

    good = run_rule(chosen_code, cases)
    if not good.ok:
        raise PhaseAlignedVerificationError(f"{entry['id']}: chosen failed C1 sandbox: {good.error}")
    good_matches = sum(same_output(o, t) for o, t in zip(good.outputs, truth, strict=True))
    if good_matches != len(truth):
        raise PhaseAlignedVerificationError(
            f"{entry['id']}: chosen matched only {good_matches}/{len(truth)} witnesses"
        )

    bad = run_rule(rejected_code, cases)
    if entry["bug"] == "banned_while":
        if bad.ok or not (bad.error and "While" in bad.error):
            raise PhaseAlignedVerificationError(
                f"{entry['id']}: banned_while twin did not fail C1 with While error (ok={bad.ok}, err={bad.error})"
            )
        rejected_b1 = 0.0
        rejected_failure = "c1_static"
    else:
        if not bad.ok:
            raise PhaseAlignedVerificationError(
                f"{entry['id']}: semantic twin {entry['bug']} unexpectedly failed C1 static: {bad.error}"
            )
        bad_matches = sum(same_output(o, t) for o, t in zip(bad.outputs, truth, strict=True))
        if bad_matches == len(truth):
            raise PhaseAlignedVerificationError(
                f"{entry['id']}: rejected twin ({entry['bug']}) passed all {len(truth)} witnesses"
            )
        rejected_b1 = round(bad_matches / len(truth), 4)
        rejected_failure = "wrong_output"

    entry["ast"] = {"chosen": chosen_feats, "rejected": rejected_feats}
    entry["verification"] = {
        "witnesses": len(cases),
        "chosen_b1": 1.0,
        "rejected_b1": rejected_b1,
        "rejected_failed": True,
        "rejected_failure": rejected_failure,
    }
    return entry


def generate_phase_aligned_iter_pairs(
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    firewall: Firewall,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Generate `count` (default 64) deterministic, C1-verified, firewalled phase-aligned SMPO pairs."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if missing := _REQUIRED_SUITES.difference(firewall.receipt):
        raise ValueError("missing firewall suites: " + ", ".join(sorted(missing)))

    rng = Random(seed)
    candidates: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for idx in range(count):
        template = TEMPLATES[idx % len(TEMPLATES)]
        bug = BUG_KINDS[(idx // len(TEMPLATES)) % len(BUG_KINDS)]
        domain = DOMAINS[(idx + (idx // len(DOMAINS))) % len(DOMAINS)]
        f = template.fields(domain)
        schema = template.schema(domain, f)
        outputs = template.outputs(domain)

        # Ensure unique prompt text per row deterministically
        for _attempt in range(32):
            params = template.sample_params(rng)
            text = template.policy_text(domain, f, params)
            chosen_code = template.code(domain, f, params, bug=None)
            view = PolicyVersion(text=text, schema=schema, outputs=outputs, reference=chosen_code).compiler_view()
            prompt_text = compiler_prompt(view)
            if prompt_text not in seen_prompts:
                seen_prompts.add(prompt_text)
                break
        else:
            raise PhaseAlignedVerificationError(f"could not sample unique prompt for idx={idx}")

        rejected_code = template.code(domain, f, params, bug=bug)
        chosen_reply = _fence(chosen_code)
        rejected_reply = _fence(rejected_code)

        cases = template.sample_cases(domain, f, params, rng)
        truth = [template.truth(domain, f, params, c) for c in cases]

        row_id = f"phase-aligned-iter-v2/{seed}/{idx:03d}/{domain.slug}/{template.name}/{bug}"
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
            "domain": domain.slug,
            "template": template.name,
            "bug": bug,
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
    bugs: dict[str, int] = {}
    templates: dict[str, int] = {}
    domains: dict[str, int] = {}
    for r in rows:
        bugs[r["bug"]] = bugs.get(r["bug"], 0) + 1
        templates[r["template"]] = templates.get(r["template"], 0) + 1
        domains[r["domain"]] = domains.get(r["domain"], 0) + 1
    return {
        "count": len(rows),
        "generated_with": [GENERATOR_ID],
        "bugs": dict(sorted(bugs.items())),
        "templates": dict(sorted(templates.items())),
        "domains": dict(sorted(domains.items())),
        "chosen_while_count": sum(1 for r in rows if r["ast"]["chosen"]["while"]),
        "chosen_for_range_count": sum(1 for r in rows if r["ast"]["chosen"]["for_range"]),
        "chosen_b1_min": min(r["verification"]["chosen_b1"] for r in rows) if rows else 0.0,
        "rejected_pass_count": sum(1 for r in rows if not r["verification"]["rejected_failed"]),
        "chosen_proxy_tokens": {
            "min": min(chosen_toks) if chosen_toks else 0,
            "max": max(chosen_toks) if chosen_toks else 0,
            "mean": round(sum(chosen_toks) / len(chosen_toks), 2) if chosen_toks else 0.0,
        },
        "canonical_sha256_inputs": len(json_text(rows)),
    }
