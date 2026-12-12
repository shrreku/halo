"""Bounded-iteration study: treatment pairs, matched arithmetic control, internal probe and RL prompts.

Glimmer R4 failed recurring-window policies by emitting `while` loops: none of its chosen programs used nested
`for` or `for ... in range`. This module authors, procedurally and from scratch, a train-only study that isolates
that skill:

* **Treatment** (`single_for`, `nested_for`, `closed_form` buckets): SMPO pairs whose chosen program iterates with a
  bounded `for ... in range(...)` (single or nested) or, where iteration is not needed, uses closed-form arithmetic.
  Each rejected twin is a natural mistake (prohibited `while`, off-by-one window, missing cap or reset, ignored
  exception or optional field) with its own `Clauses:` preamble that diverges from the first clause.
* **Matched control** (`control_arithmetic`): the same row count over the same domains, matched per row on output
  kind and proxy token length (within 10%), with zero loops anywhere: non-periodic multi-step arithmetic and
  precedence repairs.
* **Internal probe**: amendments over four probe-only domains, a separate seed and separately worded policy text,
  with changed/unchanged witness pairs for B1 scoring. It never touches dev-hard, held-out or external suites.
  Probe amendments carry `split="train_dev_probe"`, which no trainer, `check_training_split` or wake-pool
  preflight accepts, and `build_rl_pool` refuses them explicitly.
* **RL prompts**: `online_grpo.prompt_rows` payloads over the treatment amendments, bucketed by template.

Execution is the label: every reference is run in the C1 sandbox (`policyforge.rules.run_rule`) on >= 40
deterministic witnesses and compared with an independently written ground-truth evaluator; every rejected twin must
fail C1 validation or disagree with ground truth on at least one witness. No eval split, held-out file or world
template is read here; the strict firewall is applied to the output by the caller.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from random import Random
from typing import Any, Callable

from policyforge.data_factory.sources import (FirewallError, amendment_texts, check_firewall, grams, json_text,
                                              words)
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules import run_rule, same_output
from policyforge.world.types import Amendment, CasePair, Field, PolicyVersion

GENERATOR_ID = "procedural:policyforge-bounded-iter-v1"
TRAIN_SEED = 20261212
PROBE_SEED = 90417
TRAIN_LINEAGE = "pf-bounded-iter-train-v1"
PROBE_LINEAGE = "pf-bounded-iter-probe-v1"
# Not in `TRAINABLE_SPLITS`: every trainer, `check_training_split` and wake-pool preflight refuse probe rows.
PROBE_SPLIT = "train_dev_probe"
WITNESS_PAIRS = 20
MIN_WITNESSES = 2 * WITNESS_PAIRS
MAX_ATTEMPTS = 60
POOL_DRAWS = 4000
MATCH_TOLERANCE = 0.10


class VerificationError(ValueError):
    pass


# ---------------------------------------------------------------- domains


@dataclass(frozen=True)
class Domain:
    slug: str
    unit: str
    units: str
    item: str
    event: str
    group: str
    flag: str
    flag_text: str
    pos: str
    neg: str
    amount: str
    measure: str
    measure2: str

    @property
    def ev(self) -> str:
        return self.event.replace(" ", "_")

    @property
    def amount_words(self) -> str:
        return self.amount.replace("_", " ")


TRAIN_DOMAINS = (
    Domain("factory_pm_schedule", "day", "days", "press", "service", "line", "shutdown_exempt",
           "the press is in a planned shutdown", "release_press", "hold_press", "points",
           "runtime_hours", "vibration_alerts"),
    Domain("district_heat_billing", "cycle", "cycles", "account", "reading", "building", "hardship_waiver",
           "the account holds a hardship waiver", "bill_standard", "flag_review", "credits",
           "heat_units", "missed_payments"),
    Domain("hospital_shift_roster", "shift", "shifts", "nurse", "handover", "ward", "agency_cover",
           "agency cover is booked", "roster_ok", "roster_breach", "hours",
           "overtime_hours", "sick_calls"),
    Domain("cloud_snapshot_retention", "day", "days", "volume", "snapshot", "tier", "legal_hold",
           "the volume is under legal hold", "plan_ok", "plan_short", "gigabytes",
           "stored_gigabytes", "restore_requests"),
    Domain("pharma_coldchain_audit", "hour", "hours", "shipment", "log", "tote", "qualified_lane",
           "the shipment uses a qualified lane", "release_lot", "quarantine_lot", "minutes",
           "excursion_minutes", "probe_faults"),
    Domain("saas_rollover_quota", "month", "months", "subscription", "grant", "seat_pack", "enterprise_plan",
           "the subscription is on the enterprise plan", "grant_rollover", "expire_rollover", "seat_credits",
           "api_calls", "support_tickets"),
    Domain("lab_instrument_calib", "week", "weeks", "analyzer", "calibration", "bench", "vendor_serviced",
           "the vendor serviced the analyzer", "in_service", "pull_from_service", "tokens",
           "assay_runs", "drift_flags"),
    Domain("warehouse_pallet_cycle", "week", "weeks", "aisle", "count", "zone", "peak_season",
           "peak season rules are active", "count_complete", "count_overdue", "labor_points",
           "pallet_moves", "mismatch_reports"),
)
PROBE_DOMAINS = (
    Domain("solar_inverter_cycle", "day", "days", "inverter", "string test", "array", "storm_lockout",
           "a storm lockout is in force", "keep_online", "dispatch_tech", "watt_credits",
           "clipped_watts", "fault_codes"),
    Domain("fleet_tire_rotation", "trip", "trips", "truck", "rotation", "axle", "winter_route",
           "the truck runs a winter route", "cleared_to_drive", "send_to_bay", "tread_points",
           "odometer_miles", "puncture_reports"),
    Domain("datacenter_ups_test", "month", "months", "ups", "load test", "hall", "change_freeze",
           "a change freeze is declared", "test_passed", "test_due", "runtime_credits",
           "battery_cycles", "alarm_events"),
    Domain("aquaculture_water_check", "tide", "tides", "pen", "water sample", "raft", "algae_alert",
           "an algae alert is posted", "stock_ok", "hold_feeding", "feed_grams",
           "oxygen_dips", "mortality_counts"),
)
TRAIN_DOMAIN_SLUGS = tuple(d.slug for d in TRAIN_DOMAINS)
PROBE_DOMAIN_SLUGS = tuple(d.slug for d in PROBE_DOMAINS)


def role_fields(d: Domain, style: str) -> dict[str, str]:
    u, us, g = d.unit, d.units, d.group
    if style == "train":
        return {"start": f"from_{u}", "end": f"until_{u}", "first": f"first_{u}", "last": f"last_{u}",
                "horizon": f"{us}_planned", "prior": f"prior_{u}_run", "groups": f"{g}_count",
                "periods": f"{u}_count", "on": f"{u}_opened", "off": f"{u}_closed", "flag": d.flag}
    return {"start": f"{u}_open", "end": f"{u}_close", "first": f"{u}_begin", "last": f"{u}_finish",
            "horizon": f"span_in_{us}", "prior": f"carried_{u}_streak", "groups": f"num_{g}s",
            "periods": f"num_{us}", "on": f"onset_{u}", "off": f"clear_{u}", "flag": d.flag}


def _int(name: str, description: str, unit: str | None = None) -> Field:
    return Field(name, "int", description, unit=unit)


def _bool(name: str, description: str) -> Field:
    return Field(name, "bool", description)


def _opt(name: str, description: str, unit: str | None = None) -> Field:
    return Field(name, "int", f"Optional: {description} May be omitted or null.", unit=unit)


def _maybe(rng: Random, case: dict, name: str, value: int) -> None:
    roll = rng.random()
    if roll < 0.5:
        case[name] = value
    elif roll < 0.75:
        case[name] = None


def _vary(rng: Random, value: int, lo: int, hi: int, deltas: tuple[int, ...]) -> int:
    options = [value + s * k for k in deltas for s in (-1, 1) if lo <= value + s * k <= hi]
    return rng.choice(options)


# ---------------------------------------------------------------- templates


class Template:
    """One policy shape. `p` holds the version's constants; `f` the field names of its domain and style."""

    name = ""
    bucket = ""
    numeric = False
    bugs: tuple[str, ...] = ()
    order: tuple[str, ...] = ()
    bug_key: dict[str, str] = {}

    def opt_name(self, d: Domain, style: str) -> str:
        raise NotImplementedError

    def fields(self, d: Domain, style: str) -> dict[str, str]:
        return {**role_fields(d, style), "opt": self.opt_name(d, style)}

    def sample_params(self, rng: Random) -> tuple[dict, dict, str]:
        raise NotImplementedError

    def schema(self, d: Domain, f: dict, style: str) -> list[Field]:
        raise NotImplementedError

    def text(self, d: Domain, f: dict, p: dict, style: str) -> str:
        raise NotImplementedError

    def clause_map(self, d: Domain, f: dict, p: dict) -> dict[str, str]:
        raise NotImplementedError

    def bug_clause(self, d: Domain, f: dict, p: dict, bug: str) -> str:
        raise NotImplementedError

    def code(self, d: Domain, f: dict, p: dict, bug: str | None = None) -> str:
        raise NotImplementedError

    def truth(self, d: Domain, f: dict, p: dict, case: dict):
        raise NotImplementedError

    def sample_case(self, d: Domain, f: dict, p: dict, rng: Random) -> dict:
        raise NotImplementedError

    def version_schema(self, d: Domain, f: dict, style: str, p: dict) -> list[Field]:
        return self.schema(d, f, style)

    def outputs(self, d: Domain) -> list:
        return ["number"] if self.numeric else [d.pos, d.neg]

    def clauses(self, d: Domain, f: dict, p: dict, bug: str, rejected: bool) -> list[str]:
        cmap = self.clause_map(d, f, p)
        key = self.bug_key[bug]
        first = self.bug_clause(d, f, p, bug) if rejected else cmap[key]
        return [first, *(cmap[k] for k in self.order if k != key)]


def _decide(lines: list[str]) -> str:
    return "def decide(case):\n" + "\n".join("    " + line if line else "" for line in lines)


def _opt_code(name: str, var: str) -> list[str]:
    return [f'{var} = case.get("{name}")', f"if {var} is not None:"]


# -- (a) single bounded for: periodic event count over a half-open window


class PeriodicCount(Template):
    name, bucket = "periodic_count", "single_for"
    bugs = ("while", "off_by_one", "ignored_exception", "ignored_optional")
    order = ("iterate", "schedule", "exception", "optional", "threshold")
    bug_key = {"while": "iterate", "off_by_one": "iterate", "ignored_exception": "exception",
               "ignored_optional": "optional"}

    def opt_name(self, d, style):
        return f"extra_{d.ev}s" if style == "train" else f"credited_{d.ev}s"

    def sample_params(self, rng):
        p = {"a": rng.randint(0, 6), "P": rng.randint(3, 9), "K": rng.randint(2, 6)}
        q = dict(p)
        if rng.random() < 0.5:
            q["P"] = _vary(rng, p["P"], 2, 10, (1, 2))
            kind = "boundary"
        else:
            q["K"] = _vary(rng, p["K"], 1, 8, (1, 2))
            kind = "tighten" if q["K"] > p["K"] else "relax"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["start"], f"First {d.unit} of the review window (inclusive).", d.unit),
                    _int(f["end"], f"{d.unit.title()} the review window stops (exclusive).", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"{d.event} events credited by a supervisor.")]
        return [_int(f["start"], f"Opening {d.unit} index, counted.", d.unit),
                _int(f["end"], f"Closing {d.unit} index, not counted.", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"manually credited {d.event} events.")]

    def text(self, d, f, p, style):
        a, P, K = p["a"], p["P"], p["K"]
        if style == "train":
            return (f"Each {d.item} has a {d.event} on {d.unit} {a} and on every {P}th {d.unit} after that. "
                    f"For the review window from {f['start']} (inclusive) up to {f['end']} (exclusive), count "
                    f"the {d.event} {d.units} inside the window; a window whose start is not before its end "
                    f"holds none. When {f['opt']} is recorded, add it to the count. Return {d.pos} when the "
                    f"count is at least {K}, otherwise {d.neg}. If {f['flag']} is true, return {d.pos} "
                    f"regardless of the count.")
        return (f"Scheduled {d.event} slots: {d.unit} {a}, then {d.unit} {a}+{P}, {a}+{2 * P} and so on. "
                f"Tally slots with {f['start']} <= {d.unit} < {f['end']} (nothing when the open index is "
                f"not below the close index). A non-null {f['opt']} is added to the tally. "
                f"Outcome {d.pos} needs a tally of {K} or more; else {d.neg}. "
                f"{f['flag']} set means {d.pos} outright.")

    def clause_map(self, d, f, p):
        return {"iterate": f"- Walk {d.units} with a bounded `for {d.unit} in range({f['start']}, {f['end']})`;"
                           f" an empty window counts nothing.",
                "schedule": f"- A {d.unit} counts when it is at least {p['a']} and ({d.unit} - {p['a']}) is a "
                            f"multiple of {p['P']}.",
                "exception": f"- {f['flag']} wins first: return {d.pos}.",
                "optional": f"- Add {f['opt']} only when it is present and not null.",
                "threshold": f"- {d.pos} at a count of {p['K']} or more, else {d.neg}."}

    def bug_clause(self, d, f, p, bug):
        return {"while": f"- Step a {d.unit} counter from {f['start']} with a while loop until it reaches "
                         f"{f['end']}.",
                "off_by_one": f"- Walk {d.units} from {f['start']} through {f['end']}, treating the end "
                              f"{d.unit} as part of the window.",
                "ignored_exception": f"- No exemption applies; every {d.item} is judged on its count.",
                "ignored_optional": f"- Supervisor credits are informational and never change the count."}[bug]

    def code(self, d, f, p, bug=None):
        u, a, P = d.unit, p["a"], p["P"]
        lines = [] if bug == "ignored_exception" else [f'if case["{f["flag"]}"]:', f'    return "{d.pos}"']
        lines.append("count = 0")
        test = f"{u} >= {a} and ({u} - {a}) % {P} == 0"
        if bug == "while":
            lines += [f'{u} = case["{f["start"]}"]', f'while {u} < case["{f["end"]}"]:',
                      f"    if {test}:", "        count += 1", f"    {u} += 1"]
        else:
            stop = f'case["{f["end"]}"] + 1' if bug == "off_by_one" else f'case["{f["end"]}"]'
            lines += [f'for {u} in range(case["{f["start"]}"], {stop}):', f"    if {test}:", "        count += 1"]
        if bug != "ignored_optional":
            lines += [*_opt_code(f["opt"], "credit"), "    count += credit"]
        lines.append(f'return "{d.pos}" if count >= {p["K"]} else "{d.neg}"')
        return _decide(lines)

    def truth(self, d, f, p, case):
        if case[f["flag"]]:
            return d.pos
        a, P = p["a"], p["P"]
        lo, hi = max(case[f["start"]], a), case[f["end"]] - 1
        n = 0 if hi < lo else max(0, (hi - a) // P - math.ceil((lo - a) / P) + 1)
        n += case.get(f["opt"]) or 0
        return d.pos if n >= p["K"] else d.neg

    def sample_case(self, d, f, p, rng):
        start = rng.randint(0, 40)
        case = {f["start"]: start, f["end"]: max(0, start + rng.randint(-6, 8 * p["P"])),
                f["flag"]: rng.random() < 0.12}
        _maybe(rng, case, f["opt"], rng.randint(0, 3))
        return case


# -- (a) single bounded for with a periodic reset and a run limit


class StreakReset(Template):
    name, bucket = "streak_reset", "single_for"
    bugs = ("while", "missing_reset", "off_by_one", "ignored_exception")
    order = ("iterate", "reset", "limit", "exception", "optional")
    bug_key = {"while": "iterate", "missing_reset": "reset", "off_by_one": "iterate", "ignored_exception": "exception"}

    def opt_name(self, d, style):
        return f"approved_extra_{d.units}" if style == "train" else f"waived_{d.units}"

    def sample_params(self, rng):
        p = {"R": rng.randint(3, 8), "M": rng.randint(3, 7)}
        q = dict(p)
        if rng.random() < 0.5:
            q["M"] = _vary(rng, p["M"], 2, 9, (1, 2))
            kind = "relax" if q["M"] > p["M"] else "tighten"
        else:
            q["R"] = _vary(rng, p["R"], 2, 9, (1, 2))
            kind = "boundary"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["start"], f"First {d.unit} number in the plan.", d.unit),
                    _int(f["horizon"], f"How many consecutive {d.units} the plan covers.", d.unit),
                    _int(f["prior"], f"Consecutive working {d.units} already run before the plan starts.", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"extra consecutive {d.units} approved above the limit.", d.unit)]
        return [_int(f["start"], f"Opening {d.unit} index.", d.unit),
                _int(f["horizon"], f"Length of the stretch in {d.units}.", d.unit),
                _int(f["prior"], f"Streak carried into the stretch.", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"{d.units} of streak tolerance granted on top.", d.unit)]

    def text(self, d, f, p, style):
        R, M = p["R"], p["M"]
        if style == "train":
            return (f"A rest {d.unit} falls on every {d.unit} number that is a multiple of {R}. Go through the "
                    f"{f['horizon']} {d.units} that begin at {d.unit} {f['start']}. The run counter starts at "
                    f"{f['prior']}; a rest {d.unit} resets it to zero and any other {d.unit} adds one. The run "
                    f"limit is {M}, or {M + 2} when {f['flag']} is true, plus {f['opt']} when that is recorded. "
                    f"Return {d.neg} if the counter ever exceeds the limit, including its starting value; "
                    f"otherwise return {d.pos}.")
        return (f"Rest falls on {d.unit} indices divisible by {R}. Starting with a streak of {f['prior']}, scan "
                f"{d.units} {f['start']} .. {f['start']} + {f['horizon']} - 1; rest zeroes the streak, any other "
                f"{d.unit} bumps it by one. Tolerance is {M} ({M + 2} if {f['flag']} is set), raised by "
                f"{f['opt']} when non-null. Any streak value above tolerance, the carried one too, gives "
                f"{d.neg}; else {d.pos}.")

    def clause_map(self, d, f, p):
        return {"iterate": f"- Walk the plan with a bounded `for {d.unit} in range(start, start + "
                           f"{f['horizon']})`; a zero-length plan only checks the carried run.",
                "reset": f"- A {d.unit} divisible by {p['R']} resets the run to 0; otherwise the run grows by 1.",
                "limit": f"- {d.neg} when the run (carried value included) ever exceeds the limit {p['M']}.",
                "exception": f"- {f['flag']} raises the limit to {p['M'] + 2}.",
                "optional": f"- A recorded {f['opt']} is added to the limit."}

    def bug_clause(self, d, f, p, bug):
        return {"while": f"- Advance a {d.unit} counter with a while loop until the plan's last {d.unit}.",
                "missing_reset": f"- Count every {d.unit} in the plan as part of one continuous run.",
                "off_by_one": f"- Walk from the start {d.unit} through start + {f['horizon']} inclusive.",
                "ignored_exception": f"- The limit is always {p['M']}; booked cover does not change it."}[bug]

    def code(self, d, f, p, bug=None):
        u, R, M = d.unit, p["R"], p["M"]
        lines = [f"limit = {M}"]
        if bug != "ignored_exception":
            lines += [f'if case["{f["flag"]}"]:', f"    limit = {M + 2}"]
        lines += [*_opt_code(f["opt"], "extra"), "    limit += extra",
                  f'run = case["{f["prior"]}"]', "worst = run", f'start = case["{f["start"]}"]']
        body = ([f"    run += 1"] if bug == "missing_reset"
                else [f"    if {u} % {R} == 0:", "        run = 0", "    else:", "        run += 1"])
        if bug == "while":
            lines += [f"{u} = start", f'while {u} < start + case["{f["horizon"]}"]:', *body,
                      "    worst = max(worst, run)", f"    {u} += 1"]
        else:
            stop = f'start + case["{f["horizon"]}"]' + (" + 1" if bug == "off_by_one" else "")
            lines += [f"for {u} in range(start, {stop}):", *body, "    worst = max(worst, run)"]
        lines.append(f'return "{d.neg}" if worst > limit else "{d.pos}"')
        return _decide(lines)

    def truth(self, d, f, p, case):
        R, s, h, prior = p["R"], case[f["start"]], case[f["horizon"]], case[f["prior"]]
        limit = p["M"] + (2 if case[f["flag"]] else 0) + (case.get(f["opt"]) or 0)
        rests = [] if h <= 0 else list(range(s + (-s) % R, s + h, R))
        if not rests:
            worst = prior + max(0, h)
        else:
            before = prior + (rests[0] - s)
            gaps = R - 1 if len(rests) > 1 else 0
            after = (s + h - 1) - rests[-1]
            worst = max(prior, before, gaps, after)
        return d.neg if worst > limit else d.pos

    def sample_case(self, d, f, p, rng):
        case = {f["start"]: rng.randint(1, 50), f["horizon"]: rng.randint(0, 3 * p["R"] + 4),
                f["prior"]: rng.randint(0, 5), f["flag"]: rng.random() < 0.15}
        _maybe(rng, case, f["opt"], rng.randint(0, 2))
        return case


# -- (a) single bounded for with a cumulative cap (numeric)


class CappedCharge(Template):
    name, bucket, numeric = "capped_charge", "single_for", True
    bugs = ("while", "off_by_one", "missing_cap", "ignored_exception")
    order = ("iterate", "charge", "cap", "exception", "optional")
    bug_key = {"while": "iterate", "off_by_one": "iterate", "missing_cap": "cap", "ignored_exception": "exception"}

    def opt_name(self, d, style):
        return f"{d.amount}_credit" if style == "train" else f"rebate_{d.amount}"

    def sample_params(self, rng):
        p = {"B": rng.choice((10, 15, 20, 25, 30, 35, 40)), "S": rng.randint(5, 25), "Q": rng.randint(2, 5),
             "C": rng.randrange(150, 410, 10)}
        q = dict(p)
        if rng.random() < 0.6:
            q["C"] = _vary(rng, p["C"], 100, 500, (30, 50, 80))
            kind = "relax" if q["C"] > p["C"] else "tighten"
        else:
            q["S"] = _vary(rng, p["S"], 1, 40, (5, 10))
            kind = "override"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["first"], f"First billed {d.unit} number (inclusive).", d.unit),
                    _int(f["last"], f"Last billed {d.unit} number (inclusive).", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"credit in {d.amount_words} applied after the cap.", d.amount)]
        return [_int(f["first"], f"Opening {d.unit} index, billed.", d.unit),
                _int(f["last"], f"Closing {d.unit} index, billed.", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"rebate in {d.amount_words} taken off the capped sum.", d.amount)]

    def text(self, d, f, p, style):
        B, S, Q, C = p["B"], p["S"], p["Q"], p["C"]
        if style == "train":
            return (f"For each {d.unit} numbered {f['first']} through {f['last']} inclusive (none when "
                    f"{f['last']} is below {f['first']}), charge {B} {d.amount_words}, plus a surcharge of {S} "
                    f"{d.amount_words} on {d.units} whose number is a multiple of {Q}. The running total may never "
                    f"exceed {C} {d.amount_words}. When {f['flag']} is true, no surcharge is charged. If "
                    f"{f['opt']} is recorded, subtract it from the capped total, but not below zero. Return the "
                    f"total in {d.amount_words}.")
        return (f"Sum over billed {d.unit} indices {f['first']}..{f['last']} (an empty range sums to zero): "
                f"{B} {d.amount_words} apiece, with {S} more on indices divisible by {Q} unless {f['flag']} is "
                f"set. The sum is held at a ceiling of {C} {d.amount_words} throughout. Then a non-null "
                f"{f['opt']} is deducted, flooring at zero. Output the resulting {d.amount_words}.")

    def clause_map(self, d, f, p):
        return {"iterate": f"- Bill with a bounded `for {d.unit} in range({f['first']}, {f['last']} + 1)`, "
                           f"both ends inclusive; no {d.units} when last < first.",
                "charge": f"- Each {d.unit} costs {p['B']}, plus {p['S']} when the {d.unit} is a multiple of "
                          f"{p['Q']}.",
                "cap": f"- Hold the running total at no more than {p['C']}.",
                "exception": f"- {f['flag']} removes the surcharge.",
                "optional": f"- Subtract a recorded {f['opt']} after capping, never below 0."}

    def bug_clause(self, d, f, p, bug):
        return {"while": f"- Advance through the billed {d.units} with a while loop until passing {f['last']}.",
                "off_by_one": f"- Bill {d.units} from {f['first']} up to but not including {f['last']}.",
                "missing_cap": f"- Add every charge to the total without any ceiling.",
                "ignored_exception": f"- The surcharge applies to every account the same way."}[bug]

    def code(self, d, f, p, bug=None):
        u = d.unit
        stop = f'case["{f["last"]}"]' if bug == "off_by_one" else f'case["{f["last"]}"] + 1'
        sur = f"{u} % {p['Q']} == 0" + ("" if bug == "ignored_exception" else f' and not case["{f["flag"]}"]')
        acc = "total += charge" if bug == "missing_cap" else f"total = min({p['C']}, total + charge)"
        body = [f"    charge = {p['B']}", f"    if {sur}:", f"        charge += {p['S']}", f"    {acc}"]
        lines = ["total = 0"]
        if bug == "while":
            lines += [f'{u} = case["{f["first"]}"]', f'while {u} <= case["{f["last"]}"]:', *body, f"    {u} += 1"]
        else:
            lines += [f'for {u} in range(case["{f["first"]}"], {stop}):', *body]
        lines += [*_opt_code(f["opt"], "credit"), "    total = max(0, total - credit)", "return total"]
        return _decide(lines)

    def truth(self, d, f, p, case):
        lo, hi = case[f["first"]], case[f["last"]]
        n = max(0, hi - lo + 1)
        peaks = (hi // p["Q"] - (lo - 1) // p["Q"]) if n else 0
        total = min(p["C"], n * p["B"] + (0 if case[f["flag"]] else peaks * p["S"]))
        return max(0, total - (case.get(f["opt"]) or 0))

    def sample_case(self, d, f, p, rng):
        first = rng.randint(1, 20)
        span = max(3, p["C"] // p["B"] + 4)
        case = {f["first"]: first, f["last"]: first + rng.randint(-3, span), f["flag"]: rng.random() < 0.25}
        _maybe(rng, case, f["opt"], rng.randint(0, 60))
        return case


# -- (b) nested bounded for: per-group hits over sub-periods with a per-group cap and overrides


class NestedGroupCap(Template):
    name, bucket = "nested_group_cap", "nested_for"
    bugs = ("while", "missing_cap", "off_by_one", "ignored_exception")
    order = ("iterate", "hit", "cap", "exception", "threshold")
    bug_key = {"while": "iterate", "missing_cap": "cap", "off_by_one": "iterate", "ignored_exception": "exception"}

    def opt_name(self, d, style):
        return f"priority_{d.group}" if style == "train" else f"exempt_{d.group}_no"

    def sample_params(self, rng):
        p = {"K": rng.randint(2, 5), "C": rng.randint(1, 3), "T": rng.randint(4, 12)}
        q = dict(p)
        roll = rng.random()
        if roll < 0.4:
            q["C"] = _vary(rng, p["C"], 1, 4, (1,))
            kind = "relax" if q["C"] > p["C"] else "tighten"
        elif roll < 0.8:
            q["T"] = _vary(rng, p["T"], 2, 15, (1, 2, 3))
            kind = "tighten" if q["T"] > p["T"] else "relax"
        else:
            q["K"] = _vary(rng, p["K"], 2, 6, (1,))
            kind = "boundary"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["groups"], f"Number of {d.group}s, numbered from 1."),
                    _int(f["periods"], f"Number of {d.units} in the cycle, numbered from 1.", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"number of the {d.group} exempt from the cap.")]
        return [_int(f["groups"], f"How many {d.group}s (indices start at 1)."),
                _int(f["periods"], f"How many {d.units} (indices start at 1).", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"index of a {d.group} that is never capped.")]

    def text(self, d, f, p, style):
        K, C, T = p["K"], p["C"], p["T"]
        g = d.group.replace("_", " ")
        if style == "train":
            return (f"{g.capitalize()}s are numbered 1 to {f['groups']} and {d.units} 1 to {f['periods']}. "
                    f"{g.capitalize()} g gets a {d.event} in {d.unit} w when g + w is a multiple of {K}. Each "
                    f"{g} contributes at most {C} {d.event}s to the total. If {f['flag']} is true, no {g} is "
                    f"capped; if {f['opt']} names a {g} number, that {g} is not capped. Return {d.pos} when the "
                    f"total is at least {T}, otherwise {d.neg}.")
        return (f"For every {g} index g in 1..{f['groups']} and {d.unit} index w in 1..{f['periods']}, a "
                f"{d.event} happens exactly when (g + w) % {K} == 0. A {g} counts toward the sum with at most "
                f"{C} of its {d.event}s, except that {f['flag']} lifts this ceiling for all, and a non-null "
                f"{f['opt']} lifts it for that one {g}. A sum of {T} or more yields {d.pos}; below that, {d.neg}.")

    def clause_map(self, d, f, p):
        g = d.group
        return {"iterate": f"- Nest two bounded loops: `for {g} in range(1, {f['groups']} + 1)` around "
                           f"`for {d.unit} in range(1, {f['periods']} + 1)`.",
                "hit": f"- A {d.event} happens when ({g} + {d.unit}) is a multiple of {p['K']}.",
                "cap": f"- Each {g} adds at most {p['C']} {d.event}s to the total.",
                "exception": f"- {f['flag']} lifts the cap for every {g}; {f['opt']} lifts it for that {g}.",
                "threshold": f"- {d.pos} at a total of {p['T']} or more, else {d.neg}."}

    def bug_clause(self, d, f, p, bug):
        g = d.group
        return {"while": f"- Walk {g}s with a while loop, counting {d.units} inside each one.",
                "missing_cap": f"- Every {d.event} of every {g} goes straight into the total.",
                "off_by_one": f"- Count {d.units} 1 up to but not including {f['periods']} for each {g}.",
                "ignored_exception": f"- Every {g} is capped the same way; there are no cap overrides."}[bug]

    def code(self, d, f, p, bug=None):
        g, u = d.group, d.unit
        inner_stop = f'case["{f["periods"]}"]' + ("" if bug == "off_by_one" else " + 1")
        inner = [f"    hits = 0", f"    for {u} in range(1, {inner_stop}):",
                 f"        if ({g} + {u}) % {p['K']} == 0:", "            hits += 1"]
        if bug == "missing_cap":
            tail = ["    total += hits"]
        elif bug == "ignored_exception":
            tail = [f"    total += min(hits, {p['C']})"]
        else:
            tail = [f'    if case["{f["flag"]}"] or {g} == focus:', "        total += hits", "    else:",
                    f"        total += min(hits, {p['C']})"]
        lines = [] if bug == "ignored_exception" else [f'focus = case.get("{f["opt"]}")']
        lines.append("total = 0")
        if bug == "while":
            lines += [f"{g} = 1", f'while {g} <= case["{f["groups"]}"]:', *inner, *tail, f"    {g} += 1"]
        else:
            lines += [f'for {g} in range(1, case["{f["groups"]}"] + 1):', *inner, *tail]
        lines.append(f'return "{d.pos}" if total >= {p["T"]} else "{d.neg}"')
        return _decide(lines)

    def truth(self, d, f, p, case):
        K, W = p["K"], case[f["periods"]]
        total = 0
        for g in range(1, case[f["groups"]] + 1):
            r = (-g) % K or K
            hits = 0 if r > W else (W - r) // K + 1
            uncapped = case[f["flag"]] or case.get(f["opt"]) == g
            total += hits if uncapped else min(hits, p["C"])
        return d.pos if total >= p["T"] else d.neg

    def sample_case(self, d, f, p, rng):
        case = {f["groups"]: rng.randint(0, 7), f["periods"]: rng.randint(0, 3 * p["K"] + 3),
                f["flag"]: rng.random() < 0.12}
        _maybe(rng, case, f["opt"], rng.randint(1, 7))
        return case


# -- (b) nested bounded for: tiered retention, numeric total


class NestedTierKeep(Template):
    name, bucket, numeric = "nested_tier_keep", "nested_for", True
    bugs = ("while", "missing_cap", "off_by_one", "ignored_exception")
    order = ("iterate", "keep", "cap", "exception", "optional")
    bug_key = {"while": "iterate", "missing_cap": "cap", "off_by_one": "iterate", "ignored_exception": "exception"}

    def opt_name(self, d, style):
        return f"pinned_{d.ev}s" if style == "train" else f"held_{d.ev}s"

    def sample_params(self, rng):
        p = {"S": rng.randint(2, 4), "KEEP": rng.randint(2, 6)}
        q = dict(p)
        if rng.random() < 0.6:
            q["KEEP"] = _vary(rng, p["KEEP"], 1, 8, (1, 2))
            kind = "relax" if q["KEEP"] > p["KEEP"] else "tighten"
        else:
            q["S"] = _vary(rng, p["S"], 1, 5, (1,))
            kind = "boundary"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["groups"], f"Number of {d.group}s, numbered from 1."),
                    _int(f["horizon"], f"{d.units.title()} of history, ages 0 up to this value (exclusive).", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"{d.event} items pinned outside the schedule.")]
        return [_int(f["groups"], f"How many {d.group}s (index from 1)."),
                _int(f["horizon"], f"Age span in {d.units}; ages run from 0 and stop before it.", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"extra {d.event} items held by hand.")]

    def text(self, d, f, p, style):
        S, KEEP = p["S"], p["KEEP"]
        g = d.group.replace("_", " ")
        if style == "train":
            return (f"{g.capitalize()} t, for t from 1 to {f['groups']}, keeps the {d.event} of age a (ages 0 up to "
                    f"but not including {f['horizon']} {d.units}) when a is a multiple of t times {S}. Each {g} "
                    f"keeps at most {KEEP} {d.event}s, or {2 * KEEP} when {f['flag']} is true. If {f['opt']} is "
                    f"recorded, add it to the total. Return the total number of {d.event}s kept across all "
                    f"{g}s.")
        return (f"Across {g} indices t = 1..{f['groups']}: the {d.event} aged a {d.units}, for 0 <= a < "
                f"{f['horizon']}, is retained by {g} t if a % (t * {S}) == 0. Per-{g} retention is limited to "
                f"{KEEP} (that limit doubles under {f['flag']}). A non-null {f['opt']} adds to the sum. Output how "
                f"many {d.event}s are retained in all.")

    def clause_map(self, d, f, p):
        g = d.group
        return {"iterate": f"- Nest bounded loops: `for {g} in range(1, {f['groups']} + 1)` around "
                           f"`for age in range({f['horizon']})`.",
                "keep": f"- A {g} keeps age `age` when age is a multiple of {g} * {p['S']}.",
                "cap": f"- Each {g} keeps at most {p['KEEP']} {d.event}s.",
                "exception": f"- {f['flag']} doubles the per-{g} limit to {2 * p['KEEP']}.",
                "optional": f"- Add a recorded {f['opt']} to the total."}

    def bug_clause(self, d, f, p, bug):
        g = d.group
        return {"while": f"- Use a while loop over {g}s and step ages one at a time inside it.",
                "missing_cap": f"- Every matching age is kept; {g}s have no per-{g} limit.",
                "off_by_one": f"- Ages run from 0 through {f['horizon']} inclusive.",
                "ignored_exception": f"- The per-{g} limit is always {p['KEEP']}."}[bug]

    def code(self, d, f, p, bug=None):
        g = d.group
        lines = [f"keep = {p['KEEP']}"]
        if bug != "ignored_exception":
            lines += [f'if case["{f["flag"]}"]:', f"    keep = {2 * p['KEEP']}"]
        stop = f'case["{f["horizon"]}"]' + (" + 1" if bug == "off_by_one" else "")
        inner = ["    kept = 0", f"    for age in range({stop}):", f"        if age % ({g} * {p['S']}) == 0:",
                 "            kept += 1", "    total += kept" if bug == "missing_cap" else "    total += min(kept, keep)"]
        lines.append("total = 0")
        if bug == "while":
            lines += [f"{g} = 1", f'while {g} <= case["{f["groups"]}"]:', *inner, f"    {g} += 1"]
        else:
            lines += [f'for {g} in range(1, case["{f["groups"]}"] + 1):', *inner]
        lines += [*_opt_code(f["opt"], "pinned"), "    total += pinned", "return total"]
        return _decide(lines)

    def truth(self, d, f, p, case):
        H = case[f["horizon"]]
        keep = p["KEEP"] * (2 if case[f["flag"]] else 1)
        total = sum(min(0 if H <= 0 else (H - 1) // (t * p["S"]) + 1, keep) for t in range(1, case[f["groups"]] + 1))
        return total + (case.get(f["opt"]) or 0)

    def sample_case(self, d, f, p, rng):
        case = {f["groups"]: rng.randint(0, 4), f["horizon"]: rng.randint(0, 40), f["flag"]: rng.random() < 0.25}
        _maybe(rng, case, f["opt"], rng.randint(0, 5))
        return case


# -- (c) closed form: whole cycles in a window (numeric) -- no loop needed


class ClosedCycles(Template):
    name, bucket, numeric = "closed_cycles", "closed_form", True
    bugs = ("while", "off_by_one", "ignored_exception", "ignored_optional")
    order = ("arith", "rate", "exception", "optional")
    bug_key = {"while": "arith", "off_by_one": "arith", "ignored_exception": "exception", "ignored_optional": "optional"}

    def opt_name(self, d, style):
        return f"bonus_{d.amount}" if style == "train" else f"topup_{d.amount}"

    def sample_params(self, rng):
        p = {"L": rng.randint(3, 10), "R": rng.randrange(5, 35, 5)}
        q = dict(p)
        if rng.random() < 0.5:
            q["L"] = _vary(rng, p["L"], 2, 12, (1, 2))
            kind = "boundary"
        else:
            q["R"] = _vary(rng, p["R"], 5, 50, (5, 10))
            kind = "relax" if q["R"] > p["R"] else "tighten"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["start"], f"{d.unit.title()} the window opens.", d.unit),
                    _int(f["end"], f"{d.unit.title()} the window closes.", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"one-off bonus in {d.amount_words}.", d.amount)]
        return [_int(f["start"], f"Opening {d.unit} index.", d.unit),
                _int(f["end"], f"Closing {d.unit} index.", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"flat top-up in {d.amount_words}.", d.amount)]

    def text(self, d, f, p, style):
        L, R = p["L"], p["R"]
        if style == "train":
            return (f"A {d.event} cycle lasts {L} {d.units}. Count the complete cycles that fit between "
                    f"{f['start']} and {f['end']}: subtract the start from the end and divide by {L}, rounding "
                    f"down; a window whose end is not after its start has no cycles. When {f['flag']} is true, "
                    f"add one extra cycle. Each cycle earns {R} {d.amount_words}. If {f['opt']} is recorded, add "
                    f"it. Return the {d.amount_words} earned.")
        return (f"Whole {L}-{d.unit} {d.event} periods inside [{f['start']}, {f['end']}] are paid {R} "
                f"{d.amount_words} each; the number of periods is floor((close - open) / {L}), and zero for a "
                f"non-positive span. {f['flag']} grants a single bonus period. A non-null {f['opt']} is paid on "
                f"top. Output total {d.amount_words}.")

    def clause_map(self, d, f, p):
        return {"arith": f"- No loop is needed: cycles = ({f['end']} - {f['start']}) // {p['L']} when the span "
                         f"is positive, else 0.",
                "rate": f"- Each cycle earns {p['R']}.",
                "exception": f"- {f['flag']} adds one cycle.",
                "optional": f"- Add a recorded {f['opt']} to the earnings."}

    def bug_clause(self, d, f, p, bug):
        return {"while": f"- Count cycles by subtracting {p['L']} from the span in a while loop.",
                "off_by_one": f"- Count both window ends: cycles = (span + 1) // {p['L']}.",
                "ignored_exception": f"- Cycles come only from the window; no extra cycle is granted.",
                "ignored_optional": f"- Bonuses are tracked elsewhere and are not added."}[bug]

    def code(self, d, f, p, bug=None):
        L = p["L"]
        lines = [f'span = case["{f["end"]}"] - case["{f["start"]}"]']
        if bug == "while":
            lines += ["cycles = 0", f"while span >= {L}:", f"    span -= {L}", "    cycles += 1"]
        elif bug == "off_by_one":
            lines += [f"cycles = (span + 1) // {L} if span > 0 else 0"]
        else:
            lines += [f"cycles = span // {L} if span > 0 else 0"]
        if bug != "ignored_exception":
            lines += [f'if case["{f["flag"]}"]:', "    cycles += 1"]
        lines.append(f"earned = cycles * {p['R']}")
        if bug != "ignored_optional":
            lines += [*_opt_code(f["opt"], "bonus"), "    earned += bonus"]
        lines.append("return earned")
        return _decide(lines)

    def truth(self, d, f, p, case):
        s, e = case[f["start"]], case[f["end"]]
        cycles = sum(1 for k in range(1, 200) if s + k * p["L"] <= e)
        cycles += 1 if case[f["flag"]] else 0
        return cycles * p["R"] + (case.get(f["opt"]) or 0)

    def sample_case(self, d, f, p, rng):
        start = rng.randint(0, 40)
        case = {f["start"]: start, f["end"]: start + rng.randint(-5, 60), f["flag"]: rng.random() < 0.2}
        _maybe(rng, case, f["opt"], rng.randint(0, 20))
        return case


# -- (c) closed form: excursion length beyond a grace period (binary) -- no loop needed


class ClosedExcursion(Template):
    name, bucket = "closed_excursion", "closed_form"
    bugs = ("while", "off_by_one", "ignored_exception", "ignored_optional")
    order = ("arith", "exception", "optional", "limit")
    bug_key = {"while": "arith", "off_by_one": "limit", "ignored_exception": "exception", "ignored_optional": "optional"}

    def opt_name(self, d, style):
        return f"offset_{d.units}" if style == "train" else f"discount_{d.units}"

    def sample_params(self, rng):
        p = {"G": rng.randint(1, 6), "LIM": rng.randint(2, 10)}
        q = dict(p)
        if rng.random() < 0.6:
            q["LIM"] = _vary(rng, p["LIM"], 1, 14, (1, 2, 3))
            kind = "relax" if q["LIM"] > p["LIM"] else "tighten"
        else:
            q["G"] = _vary(rng, p["G"], 0, 8, (1, 2))
            kind = "boundary"
        return p, q, kind

    def schema(self, d, f, style):
        if style == "train":
            return [_int(f["on"], f"{d.unit.title()} the excursion began.", d.unit),
                    _int(f["off"], f"{d.unit.title()} the excursion ended.", d.unit),
                    _bool(f["flag"], f"True when {d.flag_text}."),
                    _opt(f["opt"], f"{d.units} deducted from the excursion length.", d.unit)]
        return [_int(f["on"], f"Onset {d.unit} index.", d.unit),
                _int(f["off"], f"Clearance {d.unit} index.", d.unit),
                _bool(f["flag"], f"Set if {d.flag_text}."),
                _opt(f["opt"], f"{d.units} excused from the length.", d.unit)]

    def text(self, d, f, p, style):
        G, LIM = p["G"], p["LIM"]
        if style == "train":
            return (f"An excursion runs from {f['on']} to {f['off']}; its length is {f['off']} minus {f['on']}, "
                    f"or zero when {f['off']} is not after {f['on']}. If {f['opt']} is recorded, subtract it from "
                    f"the length first, never going below zero. The first {G} {d.units} are tolerated. Return "
                    f"{d.neg} when the length beyond that grace exceeds {LIM} {d.units}; otherwise return "
                    f"{d.pos}. If {f['flag']} is true, always return {d.pos}.")
        return (f"{f['flag']} set: {d.pos}, full stop. Otherwise take max(0, {f['off']} - {f['on']}) {d.units}, "
                f"less any non-null {f['opt']} (floor zero), then less a grace of {G} (floor zero). A remainder "
                f"larger than {LIM} gives {d.neg}; a remainder of {LIM} or less gives {d.pos}.")

    def clause_map(self, d, f, p):
        return {"arith": f"- No loop is needed: length = max(0, {f['off']} - {f['on']}), computed directly.",
                "exception": f"- {f['flag']} wins first: return {d.pos}.",
                "optional": f"- Subtract a recorded {f['opt']} from the length, never below 0.",
                "limit": f"- {d.neg} only when the length beyond the {p['G']}-{d.unit} grace is strictly "
                         f"more than {p['LIM']}."}

    def bug_clause(self, d, f, p, bug):
        return {"while": f"- Shrink the length one {d.unit} at a time in a while loop until it is inside the grace.",
                "off_by_one": f"- {d.neg} once the length beyond grace reaches {p['LIM']}.",
                "ignored_exception": f"- Every {d.item} is judged on its excursion length alone.",
                "ignored_optional": f"- Use the raw excursion length; deductions are not applied."}[bug]

    def code(self, d, f, p, bug=None):
        G, LIM = p["G"], p["LIM"]
        lines = [] if bug == "ignored_exception" else [f'if case["{f["flag"]}"]:', f'    return "{d.pos}"']
        lines.append(f'length = max(0, case["{f["off"]}"] - case["{f["on"]}"])')
        if bug != "ignored_optional":
            lines += [*_opt_code(f["opt"], "offset"), "    length = max(0, length - offset)"]
        if bug == "while":
            lines += ["beyond = 0", f"while length > {G}:", "    beyond += 1", "    length -= 1"]
        else:
            lines.append(f"beyond = max(0, length - {G})")
        op = ">=" if bug == "off_by_one" else ">"
        lines.append(f'return "{d.neg}" if beyond {op} {LIM} else "{d.pos}"')
        return _decide(lines)

    def truth(self, d, f, p, case):
        if case[f["flag"]]:
            return d.pos
        raw = case[f["off"]] - case[f["on"]]
        length = raw if raw > 0 else 0
        offset = case.get(f["opt"])
        length = length - offset if offset is not None and length > offset else (0 if offset is not None else length)
        return d.neg if length - p["G"] > p["LIM"] else d.pos

    def sample_case(self, d, f, p, rng):
        on = rng.randint(0, 30)
        case = {f["on"]: on, f["off"]: on + rng.randint(-3, p["G"] + 2 * p["LIM"] + 4),
                f["flag"]: rng.random() < 0.12}
        _maybe(rng, case, f["opt"], rng.randint(0, 6))
        return case


# ---------------------------------------------------------------- control templates (no loops, non-periodic)


class ControlTemplate(Template):
    """Non-periodic arithmetic/precedence policy. `LEVEL` (0-2) prepends up to two eligibility gates so the
    control can be length-matched to treatment rows without adding any loop."""

    bucket = "control_arithmetic"

    def gate_fields(self, d: Domain) -> tuple[str, str]:
        return f"{d.item}_suspended", f"{d.item}_age_{d.units}"

    def sample_params(self, rng):
        p, q, kind = self.base_sample_params(rng)
        level, minimum = rng.choice((0, 1, 1, 2, 2)), rng.randint(2, 9)
        return {**p, "LEVEL": level, "MIN": minimum}, {**q, "LEVEL": level, "MIN": minimum}, kind

    def _stop(self, d: Domain):
        return 0 if self.numeric else d.neg

    def version_schema(self, d, f, style, p):
        g1, g2 = self.gate_fields(d)
        level = p["LEVEL"]
        return [*([_bool(g1, f"True when the {d.item} is suspended.")] if level >= 1 else []),
                *([_int(g2, f"Age of the {d.item} in {d.units}.", d.unit)] if level >= 2 else []),
                *self.base_schema(d, f, style)]

    def text(self, d, f, p, style):
        g1, g2 = self.gate_fields(d)
        stop = "0" if self.numeric else d.neg
        gates = []
        if p["LEVEL"] >= 1:
            gates.append(f"Before any other rule, a {d.item} with {g1} true gets {stop}.")
        if p["LEVEL"] >= 2:
            gates.append(f"Next, a {d.item} whose {g2} is below {p['MIN']} also gets {stop}.")
        return " ".join([*gates, self.base_text(d, f, p, style)])

    def clause_map(self, d, f, p):
        g1, g2 = self.gate_fields(d)
        stop = "0" if self.numeric else d.neg
        cmap = self.base_clause_map(d, f, p)
        if p["LEVEL"] >= 1:
            cmap["gate1"] = f"- Gate first: {g1} gives {stop}."
        if p["LEVEL"] >= 2:
            cmap["gate2"] = f"- Then {g2} below {p['MIN']} gives {stop}."
        return cmap

    def clauses(self, d, f, p, bug, rejected):
        cmap = self.clause_map(d, f, p)
        key = self.bug_key[bug]
        first = self.bug_clause(d, f, p, bug) if rejected else cmap[key]
        rest = [k for k in ("gate1", "gate2") if k in cmap] + [k for k in self.order if k != key]
        return [first, *(cmap[k] for k in rest)]

    def code(self, d, f, p, bug=None):
        g1, g2 = self.gate_fields(d)
        stop = "return 0" if self.numeric else f'return "{d.neg}"'
        gates = []
        if p["LEVEL"] >= 1:
            gates += [f'if case["{g1}"]:', f"    {stop}"]
        if p["LEVEL"] >= 2:
            gates += [f'if case["{g2}"] < {p["MIN"]}:', f"    {stop}"]
        body = self.base_code(d, f, p, bug)
        if not gates:
            return body
        head, rest = body.split("\n", 1)
        return head + "\n" + "\n".join("    " + g for g in gates) + "\n" + rest

    def truth(self, d, f, p, case):
        g1, g2 = self.gate_fields(d)
        if p["LEVEL"] >= 1 and case[g1]:
            return self._stop(d)
        if p["LEVEL"] >= 2 and case[g2] < p["MIN"]:
            return self._stop(d)
        return self.base_truth(d, f, p, case)

    def sample_case(self, d, f, p, rng):
        g1, g2 = self.gate_fields(d)
        case = {}
        if p["LEVEL"] >= 1:
            case[g1] = rng.random() < 0.1
        if p["LEVEL"] >= 2:
            case[g2] = p["MIN"] - 1 - rng.randint(0, 1) if rng.random() < 0.1 else p["MIN"] + rng.randint(0, 30)
        case.update(self.base_sample_case(d, f, p, rng))
        return case


class TieredFee(ControlTemplate):
    name, numeric = "tiered_fee", True
    bugs = ("off_by_one", "missing_cap", "ignored_exception", "precedence")
    order = ("allowance", "tier2", "cap", "exception", "optional")
    bug_key = {"off_by_one": "allowance", "missing_cap": "cap", "ignored_exception": "exception",
               "precedence": "cap"}

    def opt_name(self, d, style):
        return f"{d.amount}_waiver"

    def base_sample_params(self, rng):
        allow = rng.randint(10, 40)
        rate = rng.randint(1, 4)
        p = {"BASE": rng.randrange(20, 65, 5), "ALLOW": allow, "HIGH": allow + rng.randint(10, 40), "RATE": rate,
             "RATE2": rate + rng.randint(1, 3), "CAP": rng.randrange(150, 410, 10), "DISC": rng.randrange(10, 45, 5)}
        q = dict(p)
        roll = rng.random()
        if roll < 0.4:
            q["CAP"] = _vary(rng, p["CAP"], 100, 500, (30, 50))
            kind = "relax" if q["CAP"] > p["CAP"] else "tighten"
        elif roll < 0.7:
            q["RATE2"] = _vary(rng, p["RATE2"], p["RATE"] + 1, 9, (1, 2))
            kind = "override"
        else:
            q["ALLOW"] = _vary(rng, p["ALLOW"], 5, p["HIGH"] - 5, (3, 5))
            kind = "boundary"
        return p, q, kind

    def base_schema(self, d, f, style):
        return [_int(d.measure, f"{d.measure.replace('_', ' ').capitalize()} used in the period."),
                _bool(f["flag"], f"True when {d.flag_text}."),
                _opt(f["opt"], f"waiver in {d.amount_words} taken off the final fee.", d.amount)]

    def base_text(self, d, f, p, style):
        m = d.measure
        return (f"The {d.item} fee starts at {p['BASE']} {d.amount_words}. Each unit of {m} above {p['ALLOW']} and up "
                f"to {p['HIGH']} adds {p['RATE']} {d.amount_words}; each unit above {p['HIGH']} adds {p['RATE2']} "
                f"{d.amount_words}. The fee is then capped at {p['CAP']} {d.amount_words}. After the cap, when "
                f"{f['flag']} is true, take off {p['DISC']} {d.amount_words}. If {f['opt']} is recorded, take it "
                f"off as well. The fee never goes below zero. Return the fee in {d.amount_words}.")

    def base_clause_map(self, d, f, p):
        m = d.measure
        return {"allowance": f"- Units of {m} from {p['ALLOW']} + 1 up to {p['HIGH']} cost {p['RATE']} each.",
                "tier2": f"- Units above {p['HIGH']} cost {p['RATE2']} each, on top of the base {p['BASE']}.",
                "cap": f"- Cap the fee at {p['CAP']} before any discount is taken off.",
                "exception": f"- {f['flag']} takes {p['DISC']} off after the cap, never below 0.",
                "optional": f"- A recorded {f['opt']} also comes off, never below 0."}

    def bug_clause(self, d, f, p, bug):
        m = d.measure
        return {"off_by_one": f"- Charge from unit {p['ALLOW']} itself: units {p['ALLOW']} through {p['HIGH']} "
                              f"cost {p['RATE']} each.",
                "missing_cap": f"- The fee is the sum of its parts; it has no ceiling.",
                "ignored_exception": f"- Discount flags do not change the fee.",
                "precedence": f"- Take the discount off first, then cap the result at {p['CAP']}."}[bug]

    def base_code(self, d, f, p, bug=None):
        m = d.measure
        extra = " + 1" if bug == "off_by_one" else ""
        cmp = ">=" if bug == "off_by_one" else ">"
        lines = [f'qty = case["{m}"]', f"fee = {p['BASE']}", f"if qty {cmp} {p['ALLOW']}:",
                 f"    fee += (min(qty, {p['HIGH']}) - {p['ALLOW']}{extra}) * {p['RATE']}",
                 f"if qty > {p['HIGH']}:", f"    fee += (qty - {p['HIGH']}) * {p['RATE2']}"]
        cap = [] if bug == "missing_cap" else [f"fee = min(fee, {p['CAP']})"]
        disc = [] if bug == "ignored_exception" else [f'if case["{f["flag"]}"]:', f"    fee = max(0, fee - {p['DISC']})"]
        lines += disc + cap if bug == "precedence" else cap + disc
        lines += [*_opt_code(f["opt"], "waiver"), "    fee = max(0, fee - waiver)", "return fee"]
        return _decide(lines)

    def base_truth(self, d, f, p, case):
        q = case[d.measure]
        tier1 = max(0, min(q, p["HIGH"]) - p["ALLOW"])
        tier2 = max(0, q - p["HIGH"])
        fee = min(p["CAP"], p["BASE"] + tier1 * p["RATE"] + tier2 * p["RATE2"])
        fee -= p["DISC"] if case[f["flag"]] else 0
        fee = fee if fee > 0 else 0
        fee -= case.get(f["opt"]) or 0
        return fee if fee > 0 else 0

    def base_sample_case(self, d, f, p, rng):
        case = {d.measure: rng.randint(0, p["HIGH"] + 60), f["flag"]: rng.random() < 0.3}
        _maybe(rng, case, f["opt"], rng.randint(0, 40))
        return case


class PrecedenceLadder(ControlTemplate):
    name = "precedence_ladder"
    bugs = ("precedence", "off_by_one", "ignored_optional", "wrong_join")
    order = ("block", "review", "joint", "default")
    bug_key = {"precedence": "block", "off_by_one": "joint", "ignored_optional": "review", "wrong_join": "joint"}

    def opt_name(self, d, style):
        return "review_score"

    def base_sample_params(self, rng):
        p = {"T": rng.randrange(20, 85, 5), "A": rng.randint(1, 6), "V": rng.randrange(60, 95, 5)}
        q = dict(p)
        roll = rng.random()
        if roll < 0.4:
            q["T"] = _vary(rng, p["T"], 10, 95, (5, 10))
            kind = "tighten" if q["T"] > p["T"] else "relax"
        elif roll < 0.7:
            q["A"] = _vary(rng, p["A"], 0, 8, (1, 2))
            kind = "relax" if q["A"] > p["A"] else "tighten"
        else:
            q["V"] = _vary(rng, p["V"], 50, 99, (5,))
            kind = "override"
        return p, q, kind

    def base_schema(self, d, f, style):
        return [_int(d.measure, f"{d.measure.replace('_', ' ').capitalize()} recorded for the {d.item}."),
                _int(d.measure2, f"{d.measure2.replace('_', ' ').capitalize()} logged against the {d.item}."),
                _bool(f["flag"], f"True when {d.flag_text}."),
                _opt(f["opt"], "manual review score from 0 to 100.")]

    def base_text(self, d, f, p, style):
        return (f"Apply these rules in order. First, if {f['flag']} is true, return {d.neg}. Second, if "
                f"{f['opt']} is recorded and is at least {p['V']}, return {d.pos}. Third, return {d.pos} when "
                f"{d.measure} is at least {p['T']} and {d.measure2} is at most {p['A']}. Otherwise return "
                f"{d.neg}.")

    def base_clause_map(self, d, f, p):
        return {"block": f"- {f['flag']} comes first and forces {d.neg}, even over a high review score.",
                "review": f"- Next, a recorded {f['opt']} of {p['V']} or more gives {d.pos}.",
                "joint": f"- Then {d.pos} needs both {d.measure} >= {p['T']} and {d.measure2} <= {p['A']}.",
                "default": f"- Everything else is {d.neg}."}

    def bug_clause(self, d, f, p, bug):
        return {"precedence": f"- A high {f['opt']} is checked first and outranks {f['flag']}.",
                "off_by_one": f"- {d.pos} needs {d.measure} strictly above {p['T']} and {d.measure2} <= {p['A']}.",
                "ignored_optional": f"- Review scores are advisory only and never decide the case.",
                "wrong_join": f"- {d.pos} when either {d.measure} >= {p['T']} or {d.measure2} <= {p['A']}."}[bug]

    def base_code(self, d, f, p, bug=None):
        block = [f'if case["{f["flag"]}"]:', f'    return "{d.neg}"']
        review = [] if bug == "ignored_optional" else [
            f'review = case.get("{f["opt"]}")', f"if review is not None and review >= {p['V']}:", f'    return "{d.pos}"']
        lines = review + block if bug == "precedence" else block + review
        op = ">" if bug == "off_by_one" else ">="
        join = "or" if bug == "wrong_join" else "and"
        lines += [f'if case["{d.measure}"] {op} {p["T"]} {join} case["{d.measure2}"] <= {p["A"]}:',
                  f'    return "{d.pos}"', f'return "{d.neg}"']
        return _decide(lines)

    def base_truth(self, d, f, p, case):
        if case[f["flag"]]:
            return d.neg
        review = case.get(f["opt"])
        ok = (review is not None and review >= p["V"]) or (case[d.measure] >= p["T"] and case[d.measure2] <= p["A"])
        return d.pos if ok else d.neg

    def base_sample_case(self, d, f, p, rng):
        case = {d.measure: rng.randint(max(0, p["T"] - 25), p["T"] + 25), d.measure2: rng.randint(0, p["A"] + 4),
                f["flag"]: rng.random() < 0.15}
        _maybe(rng, case, f["opt"], rng.randint(40, 100))
        return case


class UtilizationBand(ControlTemplate):
    name = "utilization_band"
    bugs = ("off_by_one", "ignored_exception", "ignored_optional", "precedence")
    order = ("high", "adjust", "low", "middle")
    bug_key = {"off_by_one": "high", "ignored_exception": "middle", "ignored_optional": "adjust",
               "precedence": "high"}

    def opt_name(self, d, style):
        return f"pending_{d.measure}"

    def base_sample_params(self, rng):
        low = rng.randrange(40, 75, 5)
        p = {"LOW": low, "HIGH": low + rng.randrange(10, 35, 5)}
        q = dict(p)
        if rng.random() < 0.5:
            q["HIGH"] = _vary(rng, p["HIGH"], p["LOW"] + 5, 120, (5, 10))
            kind = "relax" if q["HIGH"] > p["HIGH"] else "tighten"
        else:
            q["LOW"] = _vary(rng, p["LOW"], 20, p["HIGH"] - 5, (5, 10))
            kind = "boundary"
        return p, q, kind

    def base_schema(self, d, f, style):
        return [_int(d.measure, f"{d.measure.replace('_', ' ').capitalize()} in use."),
                _int(f"{d.measure}_capacity", f"Capacity for {d.measure.replace('_', ' ')}; always positive."),
                _bool(f["flag"], f"True when {d.flag_text}."),
                _opt(f["opt"], f"{d.measure.replace('_', ' ')} already committed but not yet in use.")]

    def base_text(self, d, f, p, style):
        m = d.measure
        return (f"Add {f['opt']} to {m} when it is recorded. Utilization is that sum times 100, divided by "
                f"{m}_capacity and rounded down. At {p['HIGH']} or more, return {d.neg}, whatever else is true. "
                f"Below {p['LOW']}, return {d.pos}. In between, return {d.pos} only when {f['flag']} is true, "
                f"otherwise {d.neg}.")

    def base_clause_map(self, d, f, p):
        m = d.measure
        return {"high": f"- Utilization of {p['HIGH']} or more forces {d.neg} before {f['flag']} is looked at.",
                "adjust": f"- Utilization = ({m} + recorded {f['opt']}) * 100 // {m}_capacity.",
                "low": f"- Below {p['LOW']} is {d.pos}.",
                "middle": f"- From {p['LOW']} up to {p['HIGH']}: {d.pos} only with {f['flag']}, else {d.neg}."}

    def bug_clause(self, d, f, p, bug):
        return {"off_by_one": f"- Only utilization strictly above {p['HIGH']} forces {d.neg}.",
                "ignored_exception": f"- The middle band is always {d.neg}.",
                "ignored_optional": f"- Utilization = {d.measure} * 100 // capacity; pending amounts are ignored.",
                "precedence": f"- {f['flag']} is checked first and returns {d.pos} at any utilization."}[bug]

    def base_code(self, d, f, p, bug=None):
        m = d.measure
        lines = [f'used = case["{m}"]']
        if bug != "ignored_optional":
            lines += [*_opt_code(f["opt"], "pending"), "    used += pending"]
        lines.append(f'pct = used * 100 // case["{m}_capacity"]')
        flag_first = [f'if case["{f["flag"]}"]:', f'    return "{d.pos}"']
        if bug == "precedence":
            lines += flag_first
        op = ">" if bug == "off_by_one" else ">="
        lines += [f"if pct {op} {p['HIGH']}:", f'    return "{d.neg}"', f"if pct < {p['LOW']}:", f'    return "{d.pos}"']
        if bug == "ignored_exception":
            lines.append(f'return "{d.neg}"')
        else:
            lines.append(f'return "{d.pos}" if case["{f["flag"]}"] else "{d.neg}"')
        return _decide(lines)

    def base_truth(self, d, f, p, case):
        used = case[d.measure] + (case.get(f["opt"]) or 0)
        pct = math.floor(used * 100 / case[f"{d.measure}_capacity"] + 1e-9)
        if pct >= p["HIGH"]:
            return d.neg
        if pct < p["LOW"]:
            return d.pos
        return d.pos if case[f["flag"]] else d.neg

    def base_sample_case(self, d, f, p, rng):
        cap = rng.choice((20, 40, 50, 80, 100, 200))
        case = {d.measure: rng.randint(cap * (p["LOW"] - 25) // 100 if p["LOW"] > 25 else 0, cap * (p["HIGH"] + 15) // 100),
                f"{d.measure}_capacity": cap, f["flag"]: rng.random() < 0.3}
        _maybe(rng, case, f["opt"], rng.randint(0, max(1, cap // 5)))
        return case


class LatePenalty(ControlTemplate):
    name, numeric = "late_penalty", True
    bugs = ("off_by_one", "missing_cap", "precedence", "ignored_exception")
    order = ("late", "rate", "cap", "exception", "optional")
    bug_key = {"off_by_one": "late", "missing_cap": "cap", "precedence": "exception", "ignored_exception": "exception"}

    def opt_name(self, d, style):
        return f"deposit_{d.amount}"

    def base_sample_params(self, rng):
        p = {"FREE": rng.randint(0, 5), "RATE": rng.randrange(5, 25, 5), "CAP": rng.randrange(100, 310, 10)}
        q = dict(p)
        roll = rng.random()
        if roll < 0.4:
            q["CAP"] = _vary(rng, p["CAP"], 60, 400, (20, 40))
            kind = "relax" if q["CAP"] > p["CAP"] else "tighten"
        elif roll < 0.7:
            q["RATE"] = _vary(rng, p["RATE"], 5, 40, (5,))
            kind = "override"
        else:
            q["FREE"] = _vary(rng, p["FREE"], 0, 8, (1, 2))
            kind = "boundary"
        return p, q, kind

    def base_schema(self, d, f, style):
        return [_int(f"target_{d.unit}", f"{d.unit.title()} the {d.event} was due.", d.unit),
                _int(f"completed_{d.unit}", f"{d.unit.title()} the {d.event} was completed.", d.unit),
                _bool(f["flag"], f"True when {d.flag_text}."),
                _opt(f["opt"], f"deposit in {d.amount_words} held against penalties.", d.amount)]

    def base_text(self, d, f, p, style):
        u = d.unit
        return (f"Lateness is completed_{u} minus target_{u}, or zero when the {d.event} was not late. The first "
                f"{p['FREE']} late {d.units} are free; each further late {u} costs {p['RATE']} {d.amount_words}. "
                f"The penalty is capped at {p['CAP']} {d.amount_words}, and only after capping is it halved "
                f"(rounding down) when {f['flag']} is true. If {f['opt']} is recorded, subtract it, never going "
                f"below zero. Return the penalty in {d.amount_words}.")

    def base_clause_map(self, d, f, p):
        u = d.unit
        return {"late": f"- Billable {d.units} = max(0, completed_{u} - target_{u} - {p['FREE']}).",
                "rate": f"- Each billable {u} costs {p['RATE']}.",
                "cap": f"- Cap the penalty at {p['CAP']}.",
                "exception": f"- {f['flag']} halves the penalty only after the cap is applied.",
                "optional": f"- Subtract a recorded {f['opt']}, never below 0."}

    def bug_clause(self, d, f, p, bug):
        u = d.unit
        return {"off_by_one": f"- Billable {d.units} = max(0, completed_{u} - target_{u} - {p['FREE']} + 1), counting "
                              f"the due {u} itself.",
                "missing_cap": f"- The penalty grows with every billable {u}; there is no ceiling.",
                "precedence": f"- Halve the raw penalty for {f['flag']} first, then apply the cap.",
                "ignored_exception": f"- No reduction applies for {f['flag']}."}[bug]

    def base_code(self, d, f, p, bug=None):
        u = d.unit
        plus = " + 1" if bug == "off_by_one" else ""
        lines = [f'late = case["completed_{u}"] - case["target_{u}"]',
                 f"billable = max(0, late - {p['FREE']}{plus}) if late > 0 else 0",
                 f"penalty = billable * {p['RATE']}"]
        cap = [] if bug == "missing_cap" else [f"penalty = min(penalty, {p['CAP']})"]
        half = [] if bug == "ignored_exception" else [f'if case["{f["flag"]}"]:', "    penalty = penalty // 2"]
        lines += half + cap if bug == "precedence" else cap + half
        lines += [*_opt_code(f["opt"], "deposit"), "    penalty = max(0, penalty - deposit)", "return penalty"]
        return _decide(lines)

    def base_truth(self, d, f, p, case):
        late = case[f"completed_{d.unit}"] - case[f"target_{d.unit}"]
        billable = late - p["FREE"] if late > p["FREE"] else 0
        penalty = min(p["CAP"], billable * p["RATE"])
        if case[f["flag"]]:
            penalty = penalty // 2
        deposit = case.get(f["opt"]) or 0
        return penalty - deposit if penalty > deposit else 0

    def base_sample_case(self, d, f, p, rng):
        due = rng.randint(0, 30)
        reach = p["FREE"] + p["CAP"] // p["RATE"] + 6
        case = {f"target_{d.unit}": due, f"completed_{d.unit}": due + rng.randint(-5, reach),
                f["flag"]: rng.random() < 0.3}
        _maybe(rng, case, f["opt"], rng.randint(0, 50))
        return case


class WeightedScore(ControlTemplate):
    name = "weighted_score"
    bugs = ("precedence", "off_by_one", "ignored_exception", "ignored_optional")
    order = ("score", "bonus", "block", "threshold")
    bug_key = {"precedence": "score", "off_by_one": "threshold", "ignored_exception": "block",
               "ignored_optional": "bonus"}

    def opt_name(self, d, style):
        return f"bonus_{d.measure}"

    def base_sample_params(self, rng):
        p = {"W": rng.randint(2, 4), "T": rng.randrange(30, 95, 5)}
        q = dict(p)
        if rng.random() < 0.7:
            q["T"] = _vary(rng, p["T"], 20, 110, (5, 10))
            kind = "tighten" if q["T"] > p["T"] else "relax"
        else:
            q["W"] = _vary(rng, p["W"], 1, 5, (1,))
            kind = "override"
        return p, q, kind

    def base_schema(self, d, f, style):
        return [_int(d.measure, f"{d.measure.replace('_', ' ').capitalize()} for the {d.item}."),
                _int(d.measure2, f"{d.measure2.replace('_', ' ').capitalize()} for the {d.item}."),
                _bool(f["flag"], f"True when {d.flag_text}."),
                _opt(f["opt"], f"bonus points added to the score.")]

    def base_text(self, d, f, p, style):
        return (f"The score is {d.measure} plus {p['W']} times {d.measure2}. If {f['opt']} is recorded, add it to "
                f"the score. If {f['flag']} is true, return {d.neg} no matter the score. Otherwise return "
                f"{d.pos} when the score is at least {p['T']}, and {d.neg} when it is lower.")

    def base_clause_map(self, d, f, p):
        return {"score": f"- score = {d.measure} + {p['W']} * {d.measure2}; only {d.measure2} is weighted.",
                "bonus": f"- Add a recorded {f['opt']} to the score.",
                "block": f"- {f['flag']} forces {d.neg} regardless of the score.",
                "threshold": f"- {d.pos} at a score of {p['T']} or more, else {d.neg}."}

    def bug_clause(self, d, f, p, bug):
        return {"precedence": f"- score = ({d.measure} + {d.measure2}) * {p['W']}; the weight applies to the sum.",
                "off_by_one": f"- {d.pos} only when the score is strictly above {p['T']}.",
                "ignored_exception": f"- The score alone decides the case.",
                "ignored_optional": f"- Bonus points are not part of the score."}[bug]

    def base_code(self, d, f, p, bug=None):
        score = (f'score = (case["{d.measure}"] + case["{d.measure2}"]) * {p["W"]}' if bug == "precedence"
                 else f'score = case["{d.measure}"] + {p["W"]} * case["{d.measure2}"]')
        lines = [score]
        if bug != "ignored_optional":
            lines += [*_opt_code(f["opt"], "bonus"), "    score += bonus"]
        if bug != "ignored_exception":
            lines += [f'if case["{f["flag"]}"]:', f'    return "{d.neg}"']
        op = ">" if bug == "off_by_one" else ">="
        lines.append(f'return "{d.pos}" if score {op} {p["T"]} else "{d.neg}"')
        return _decide(lines)

    def base_truth(self, d, f, p, case):
        if case[f["flag"]]:
            return d.neg
        score = case[d.measure] + case[d.measure2] * p["W"] + (case.get(f["opt"]) or 0)
        return d.neg if score < p["T"] else d.pos

    def base_sample_case(self, d, f, p, rng):
        case = {d.measure: rng.randint(0, p["T"]), d.measure2: rng.randint(0, p["T"] // p["W"] + 3),
                f["flag"]: rng.random() < 0.15}
        _maybe(rng, case, f["opt"], rng.randint(0, 15))
        return case


TREATMENT = {t.name: t for t in (PeriodicCount(), StreakReset(), CappedCharge(), NestedGroupCap(),
                                 NestedTierKeep(), ClosedCycles(), ClosedExcursion())}
CONTROL = {t.name: t for t in (TieredFee(), PrecedenceLadder(), UtilizationBand(), LatePenalty(), WeightedScore())}
TREATMENT_TEMPLATES = tuple(TREATMENT)
CONTROL_TEMPLATES = tuple(CONTROL)


def all_field_names() -> set[str]:
    """Every case-field identifier any template can emit, for eval-schema collision audits."""
    names: set[str] = set()
    for table, domains, style in ((TREATMENT, TRAIN_DOMAINS, "train"), (CONTROL, TRAIN_DOMAINS, "train"),
                                  (TREATMENT, PROBE_DOMAINS, "probe")):
        for tpl in table.values():
            for d in domains:
                f = tpl.fields(d, style)
                # LEVEL 2 is the widest control schema (both eligibility gates); treatment ignores it.
                names |= {fld.name for fld in tpl.version_schema(d, f, style, {"LEVEL": 2})}
    return names
# Treatment share per template (sums to 192 at the default size): 88 single, 64 nested, 40 closed-form.
TREATMENT_WEIGHTS = {"periodic_count": 32, "streak_reset": 28, "capped_charge": 28, "nested_group_cap": 32,
                     "nested_tier_keep": 32, "closed_cycles": 20, "closed_excursion": 20}


# ---------------------------------------------------------------- items


@dataclass(frozen=True)
class Item:
    kind: str  # treatment | control | probe
    index: int
    key: str
    template: str
    bucket: str
    domain: str
    style: str
    amendment: Amendment
    version: str
    positive: str | None
    optional_field: str
    bug: str
    chosen_code: str
    chosen_clauses: tuple[str, ...]
    rejected_code: str
    rejected_clauses: tuple[str, ...]
    truth: dict = field(default_factory=dict)  # version -> list of ground-truth outputs on witness cases

    @property
    def cases(self) -> list[dict]:
        return [c for pair in self.amendment.pairs for c in (pair.changed, pair.unchanged)]

    @property
    def outputs(self) -> list:
        return getattr(self.amendment, self.version).outputs

    @property
    def prompt(self) -> str:
        return compiler_prompt(getattr(self.amendment, self.version).compiler_view())


def replace_rejected(item: Item, code: str, clauses) -> Item:
    return replace(item, rejected_code=code, rejected_clauses=tuple(clauses))


def replace_chosen(item: Item, code: str, clauses) -> Item:
    return replace(item, chosen_code=code, chosen_clauses=tuple(clauses))


def _schedule(n: int, weights: dict[str, int]) -> list[str]:
    """Smooth proportional schedule so any prefix keeps each template's share."""
    total = sum(weights.values())
    counts = Counter()
    out = []
    for step in range(1, n + 1):
        name = max(weights, key=lambda k: (weights[k] / total * step - counts[k], weights[k], k))
        counts[name] += 1
        out.append(name)
    return out


def _local_outputs(code: str, cases: list[dict]) -> list | None:
    """Fast pre-check of our own generated code (trusted). C1 sandbox verification is authoritative."""
    from policyforge.rules.sandbox import SAFE_BUILTINS
    import builtins

    namespace: dict = {"__builtins__": {name: getattr(builtins, name) for name in SAFE_BUILTINS}}
    exec(compile(code, "<rule>", "exec"), namespace)  # noqa: S102 - generator-authored code only
    try:
        return [namespace["decide"](dict(case)) for case in cases]
    except Exception:  # noqa: BLE001
        return None


def _agrees(outputs, truth) -> bool:
    return outputs is not None and len(outputs) == len(truth) and all(same_output(o, t) for o, t in zip(outputs, truth))


def _allocate(caps: dict, slots: int) -> dict | None:
    """Spread `slots` round-robin over combos, each limited by its capacity."""
    alloc = dict.fromkeys(caps, 0)
    live = sorted(caps, key=str)
    while slots and live:
        for combo in list(live):
            if not slots:
                break
            if alloc[combo] < caps[combo]:
                alloc[combo] += 1
                slots -= 1
            else:
                live.remove(combo)
    return None if slots else alloc


def _select_witnesses(tpl: Template, d: Domain, f: dict, old: dict, new: dict, rng: Random) -> list[CasePair] | None:
    """20 changed + 20 unchanged cases with identical label mixes when the optional field is present or absent.

    Within each role and each (old, new) label combination, present and absent cases are drawn in equal numbers, so
    P(label | optional present) == P(label | optional absent) for both versions and no default is tied to absence.
    Unchanged cases must cover both labels so each version's witnesses contain both outcomes.
    """
    opt, half = f["opt"], WITNESS_PAIRS // 2
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    seen: set[str] = set()
    for _ in range(POOL_DRAWS):
        case = tpl.sample_case(d, f, new, rng)
        key = json_text(case)
        if key in seen:
            continue
        seen.add(key)
        o, n = tpl.truth(d, f, old, case), tpl.truth(d, f, new, case)
        role = "unchanged" if same_output(o, n) else "changed"
        combo = None if tpl.numeric else (o == d.pos, n == d.pos)
        bucket = (role, combo, case.get(opt) is not None)
        if len(buckets[bucket]) < half:
            buckets[bucket].append(case)
    chosen: dict[str, list[dict]] = {}
    for role in ("changed", "unchanged"):
        combos = {b[1] for b in buckets if b[0] == role}
        caps = {c: min(len(buckets[(role, c, True)]), len(buckets[(role, c, False)])) for c in combos}
        caps = {c: k for c, k in caps.items() if k}
        if role == "unchanged" and not tpl.numeric and set(caps) != {(True, True), (False, False)}:
            return None
        alloc = _allocate(caps, half)
        if alloc is None:
            return None
        lanes = [buckets[(role, c, present)][:k] for c, k in sorted(alloc.items(), key=lambda kv: str(kv[0]))
                 for present in (True, False)]
        order = []
        for i in range(max(map(len, lanes))):  # interleave so every prefix stays mixed
            order.extend(lane[i] for lane in lanes if i < len(lane))
        chosen[role] = order
    return [CasePair(changed=c, unchanged=u, stratum="optional_present" if c.get(opt) is not None else "optional_absent")
            for c, u in zip(chosen["changed"], chosen["unchanged"])]


def _make_item(kind: str, index: int, tpl: Template, d: Domain, style: str, seed: int) -> Item:
    rng = Random(f"{GENERATOR_ID}/{kind}/{seed}/{index}/{tpl.name}/{d.slug}")
    f = tpl.fields(d, style)
    lineage = PROBE_LINEAGE if kind == "probe" else TRAIN_LINEAGE
    for _attempt in range(MAX_ATTEMPTS):
        old, new, edit_kind = tpl.sample_params(rng)
        pairs = _select_witnesses(tpl, d, f, old, new, rng)
        if pairs is None:
            continue
        cases = [c for pair in pairs for c in (pair.changed, pair.unchanged)]
        version = "new" if index % 2 == 0 else "old"
        params = {"old": old, "new": new}
        truth = {v: [tpl.truth(d, f, params[v], c) for c in cases] for v in ("old", "new")}
        p = params[version]
        bugs = list(tpl.bugs[index % len(tpl.bugs):] + tpl.bugs[:index % len(tpl.bugs)])
        bug = next((b for b in bugs if b == "while" or not _agrees(_local_outputs(tpl.code(d, f, p, b), cases),
                                                                     truth[version])), None)
        if bug is None:
            continue
        schema = tpl.version_schema(d, f, style, new)
        versions = {v: PolicyVersion(text=tpl.text(d, f, params[v], style), schema=schema,
                                     outputs=tpl.outputs(d), reference=tpl.code(d, f, params[v]))
                    for v in ("old", "new")}
        am_id = f"pf-bi-{kind}-{seed}-{index:04d}-{d.slug}-{tpl.name}"
        amendment = Amendment(id=am_id, family=f"bi_{d.slug}_{tpl.name}", edit_kind=edit_kind,
                              old=versions["old"], new=versions["new"],
                              split=PROBE_SPLIT if kind == "probe" else "train", lineage=lineage,
                              pairs=pairs, note=("INTERNAL TRAIN-DEV PROBE: score only, never train"
                                                 if kind == "probe" else f"{GENERATOR_ID} {kind}"))
        return Item(kind=kind, index=index, key=f"{am_id}/{version}", template=tpl.name, bucket=tpl.bucket,
                    domain=d.slug, style=style, amendment=amendment, version=version,
                    positive=None if tpl.numeric else d.pos, optional_field=f["opt"], bug=bug,
                    chosen_code=versions[version].reference,
                    chosen_clauses=tuple(tpl.clauses(d, f, p, bug, rejected=False)),
                    rejected_code=tpl.code(d, f, p, bug),
                    rejected_clauses=tuple(tpl.clauses(d, f, p, bug, rejected=True)), truth=truth)
    raise RuntimeError(f"could not build a balanced, verifiable {kind} item {index} ({tpl.name}/{d.slug})")


def generate_items(kind: str, n: int, seed: int = TRAIN_SEED, *, start: int = 0,
                   templates: tuple[str, ...] | None = None) -> list[Item]:
    """Deterministic items for `treatment`, `control` (candidates) or `probe`."""
    if kind == "treatment":
        names = _schedule(start + n, TREATMENT_WEIGHTS)[start:]
        table, domains, style = TREATMENT, TRAIN_DOMAINS, "train"
    elif kind == "control":
        pick = templates or CONTROL_TEMPLATES
        names = [pick[i % len(pick)] for i in range(start, start + n)]
        table, domains, style = CONTROL, TRAIN_DOMAINS, "train"
    elif kind == "probe":
        names = _schedule(start + n, TREATMENT_WEIGHTS)[start:]
        table, domains, style = TREATMENT, PROBE_DOMAINS, "probe"
    else:
        raise ValueError(f"unknown item kind {kind!r}")
    items = []
    for offset, name in enumerate(names):
        index = start + offset
        domain = domains[(index * 3 + index // len(domains)) % len(domains)]
        items.append(_make_item(kind, index, table[name], domain, style, seed))
    return items


# ---------------------------------------------------------------- rows, text helpers


def format_reply(clauses, code: str) -> str:
    return "Clauses:\n" + "\n".join(clauses) + f"\n\n```python\n{code.strip()}\n```"


def completion_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return str(value.get("content") or "")
    if isinstance(value, list):
        return "\n".join(str(m.get("content") or "") for m in value
                         if isinstance(m, dict) and m.get("role") == "assistant")
    return ""


def extract_code(text: str) -> str | None:
    return extract_program(text)


_TOKEN = re.compile(r"\w+|[^\w\s]")


def proxy_tokens(text: str) -> int:
    """Tokenizer-free length proxy (word and punctuation pieces)."""
    return len(_TOKEN.findall(text))


def ast_features(code: str | None) -> dict[str, bool]:
    keys = ("parse", "with_for", "for_range", "nested_for", "while", "comprehension")
    if not code:
        return dict.fromkeys(keys, False)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return dict.fromkeys(keys, False)
    fors = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
    return {
        "parse": True,
        "with_for": bool(fors),
        "for_range": any(isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name)
                         and n.iter.func.id == "range" for n in fors),
        "nested_for": any(isinstance(m, ast.For) for n in fors for m in ast.walk(n) if m is not n),
        "while": any(isinstance(n, ast.While) for n in ast.walk(tree)),
        "comprehension": any(isinstance(n, ast.comprehension) for n in ast.walk(tree)),
    }


def item_row(item: Item) -> dict[str, Any]:
    prompt = item.prompt
    chosen = format_reply(item.chosen_clauses, item.chosen_code)
    rejected = format_reply(item.rejected_clauses, item.rejected_code)
    lengths = {"prompt": proxy_tokens(prompt), "chosen": proxy_tokens(chosen), "rejected": proxy_tokens(rejected)}
    lengths["total"] = lengths["prompt"] + max(lengths["chosen"], lengths["rejected"])
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
        "split": "train",
        "key": item.key,
        "study_arm": item.kind,
        "family": item.amendment.family,
        "template": item.template,
        "bucket": item.bucket,
        "domain": item.domain,
        "version": item.version,
        "edit_kind": item.amendment.edit_kind,
        "rejected_bug": item.bug,
        "outputs_kind": "numeric" if item.positive is None else "binary",
        "has_optional_fields": True,
        "proxy_tokens": lengths,
        "witness": {"cases": item.cases, "truth": item.truth[item.version], "outputs": item.outputs,
                    "optional_field": item.optional_field, "positive_output": item.positive},
        "amendment": item.amendment.to_dict(),
        "generated_with": [GENERATOR_ID],
    }


# ---------------------------------------------------------------- C1 verification


def _verify_one(item: Item) -> dict[str, Any]:
    cases = item.cases
    if len(cases) < MIN_WITNESSES:
        raise VerificationError(f"{item.key}: only {len(cases)} witnesses (< {MIN_WITNESSES})")
    refs = {}
    for version in ("old", "new"):
        ref = getattr(item.amendment, version).reference
        result = run_rule(ref, cases)
        if not result.ok or any(result.case_errors) or not _agrees(result.outputs, item.truth[version]):
            raise VerificationError(f"{item.key}: chosen/reference {version} disagrees with ground truth on C1")
        refs[version] = result.outputs
    for i, (o, n) in enumerate(zip(refs["old"], refs["new"])):
        if same_output(o, n) != (i % 2 == 1):
            raise VerificationError(f"{item.key}: witness role mismatch at case {i}")
    if item.chosen_code != getattr(item.amendment, item.version).reference:
        chosen = run_rule(item.chosen_code, cases)
        if not chosen.ok or not _agrees(chosen.outputs, item.truth[item.version]):
            raise VerificationError(f"{item.key}: chosen fails C1 or ground truth")
    bad = run_rule(item.rejected_code, cases)
    truth = item.truth[item.version]
    if bad.ok and not any(bad.case_errors) and _agrees(bad.outputs, truth):
        raise VerificationError(f"{item.key}: rejected twin passes every witness")
    correct = 0 if not bad.ok else sum(same_output(o, t) for o, t in zip(bad.outputs, truth))
    return {"key": item.key, "chosen_b1": 1.0, "witnesses": len(cases), "rejected_failed": True,
            "rejected_failure": "c1_static" if not bad.ok else "wrong_output",
            "rejected_error": bad.error, "rejected_accuracy": round(correct / len(cases), 4)}


def verify_items(items: list[Item], workers: int = 8) -> list[dict[str, Any]]:
    """Run every reference/chosen and rejected program in the C1 sandbox against ground truth. Raises on failure."""
    for item in items:  # cheap static checks first
        from policyforge.rules.sandbox import RuleError, validate
        try:
            validate(item.chosen_code)
        except RuleError as error:
            raise VerificationError(f"{item.key}: chosen fails C1 validation ({error})") from None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(_verify_one, items))


# ---------------------------------------------------------------- control matching


def match_control(treatment_rows: list[dict], seed: int, *, tolerance: float = MATCH_TOLERANCE,
                  max_rounds: int = 8) -> tuple[list[Item], dict[str, Any]]:
    """Pick one control item per treatment row: same output kind, proxy length within `tolerance`."""
    n = len(treatment_rows)
    binary = [t for t in CONTROL_TEMPLATES if not CONTROL[t].numeric]
    numeric = [t for t in CONTROL_TEMPLATES if CONTROL[t].numeric]
    pool: dict[str, list[tuple[Item, dict]]] = {"binary": [], "numeric": []}
    made = {"binary": 0, "numeric": 0}
    used: set[str] = set()
    template_use: Counter = Counter()
    chosen: list[Item | None] = [None] * n

    def grow(kind: str, count: int) -> None:
        names = tuple(binary if kind == "binary" else numeric)
        start = made[kind]
        for item in generate_items("control", count, seed, start=start + (0 if kind == "binary" else 100_000),
                                   templates=names):
            pool[kind].append((item, item_row(item)))
        made[kind] += count

    need = Counter(r["outputs_kind"] for r in treatment_rows)
    for kind in ("binary", "numeric"):
        if need[kind]:
            grow(kind, 3 * need[kind] + 12)
    for _round in range(max_rounds):
        missing = []
        for i, trow in enumerate(treatment_rows):
            if chosen[i] is not None:
                continue
            target = trow["proxy_tokens"]["total"]
            best = None
            for item, row in pool[trow["outputs_kind"]]:
                if item.key in used:
                    continue
                total = row["proxy_tokens"]["total"]
                gap = abs(total - target) / target
                if gap > tolerance * 0.8:
                    continue
                score = (template_use[item.template], gap)
                if best is None or score < best[0]:
                    best = (score, item)
            if best is None:
                missing.append(trow["outputs_kind"])
                continue
            chosen[i] = best[1]
            used.add(best[1].key)
            template_use[best[1].template] += 1
        if not missing:
            break
        for kind, count in Counter(missing).items():
            grow(kind, 4 * count + 12)
    if any(c is None for c in chosen):
        raise RuntimeError("could not length-match every treatment row with a control row")
    return [c for c in chosen if c is not None], {"candidates": made, "template_use": dict(template_use)}


# ---------------------------------------------------------------- balance, overlap, RL pool


def conditional_balance(rows: list[dict]) -> dict[str, Any]:
    """P(positive output | optional field present) vs absent, over every witness case of binary rows."""
    tally = {True: [0, 0], False: [0, 0]}
    per_bucket: dict[str, dict] = defaultdict(lambda: {True: [0, 0], False: [0, 0]})
    binary_rows = 0
    for row in rows:
        w = row.get("witness") or {}
        pos = w.get("positive_output")
        if pos is None or not w.get("optional_field"):
            continue
        binary_rows += 1
        for case, truth in zip(w["cases"], w["truth"]):
            present = case.get(w["optional_field"]) is not None
            hit = int(truth == pos)
            tally[present][0] += hit
            tally[present][1] += 1
            per_bucket[row.get("bucket", "?")][present][0] += hit
            per_bucket[row.get("bucket", "?")][present][1] += 1

    def frac(pair):
        return round(pair[0] / pair[1], 4) if pair[1] else None

    return {"binary_rows": binary_rows,
            "p_pos_given_opt_present": frac(tally[True]), "p_pos_given_opt_absent": frac(tally[False]),
            "cases_opt_present": tally[True][1], "cases_opt_absent": tally[False][1],
            "by_bucket": {b: {"p_pos_given_opt_present": frac(t[True]), "p_pos_given_opt_absent": frac(t[False])}
                          for b, t in sorted(per_bucket.items())}}


def amendment_anchor_texts(am: Amendment) -> list[str]:
    return [t for v in (am.old, am.new) for t in (v.text, compiler_prompt(v.compiler_view()))]


def row_texts(row: dict) -> list[str]:
    texts = []
    for key in ("prompt", "chosen", "rejected"):
        value = row.get(key)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts.extend(m["content"] for m in value if isinstance(m, dict) and isinstance(m.get("content"), str))
    return texts


def train_probe_overlap(train_rows: list[dict], probe: list[Amendment]) -> dict[str, Any]:
    """Repository overlap rule (exact, 5-gram containment >= 0.8, Jaccard >= 0.5) between train text and probe."""
    exact: dict[tuple, int] = {}
    inverted: dict[tuple, list[int]] = defaultdict(list)
    sizes: list[int] = []
    for am in probe:
        for text in amendment_anchor_texts(am):
            idx = len(sizes)
            tokens = words(text)
            exact[tokens] = idx
            shingles = grams(tokens)
            sizes.append(len(shingles))
            for s in shingles:
                inverted[s].append(idx)
    hits, peak = [], 0.0
    for row in train_rows:
        texts = row_texts(row) + amendment_anchor_texts(Amendment.from_dict(row["amendment"]))
        for text in texts:
            tokens = words(text)
            shingles = grams(tokens)
            hit = tokens in exact
            shared = Counter(k for s in shingles for k in inverted.get(s, ()))
            for k, c in shared.items():
                contain = c / max(1, min(len(shingles), sizes[k]))
                jacc = c / (len(shingles) + sizes[k] - c)
                peak = max(peak, contain)
                hit = hit or contain >= 0.8 or jacc >= 0.5
            if hit:
                hits.append(row["key"])
                break
    return {"hits": len(hits), "hit_keys": hits[:10], "peak_containment": round(peak, 4),
            "probe_texts": len(sizes), "train_rows": len(train_rows)}


def build_rl_pool(amendments: list[Amendment], items: list[Item], seed: int) -> tuple[list[dict], dict]:
    from policyforge.rl.online_grpo import prompt_rows
    from policyforge.rsi.preflight import interleave_stratified_pool

    refused = [am.id for am in amendments if am.split != "train" or am.lineage == PROBE_LINEAGE]
    if refused:
        raise VerificationError(f"RL pool accepts train amendments only; refused probe/non-train: {refused[:5]}")
    meta = {it.amendment.id: it for it in items}
    rows, report = prompt_rows(amendments, seed, track="glimmer", use_generated_pairs=True)
    out = []
    for r in rows:
        it = meta[r["amendment_id"]]
        out.append({**r, "split": "train", "wake_bucket": f"bounded_iter/{it.template}", "bucket": it.bucket,
                    "kind": "categorical" if it.positive is not None else "numeric", "template": it.template,
                    "domain": it.domain, "generated_with": [GENERATOR_ID], "has_optional_fields": True,
                    "on_policy": True})
    return interleave_stratified_pool(out), report


def firewall_hits(fw, study: dict) -> dict[str, str]:
    """Run `check_firewall` (overlap, blocked domains, benchmark identifiers) over every emitted text."""
    hits: dict[str, str] = {}

    def check(key: str, texts: list[str], am: Amendment | None) -> None:
        try:
            check_firewall(fw, *texts, amendment=am)
        except FirewallError as error:
            hits[key] = str(error)

    for row in study["treatment"] + study["control"]:
        check(row["key"], row_texts(row), Amendment.from_dict(row["amendment"]))
    for raw in study["probe"]:
        # Probe amendments are not train split, so `check_firewall(amendment=...)` would refuse them outright;
        # audit their family and every text they carry directly instead.
        am = Amendment.from_dict(raw)
        if words(am.family.replace("_", " ")) in fw._blocked_families:
            hits[am.id] = "evaluation family"
            continue
        check(am.id, [am.id, am.family, am.lineage, am.note, am.old.reference, am.new.reference,
                      *amendment_texts(am)], None)
    for row in study["rl_pool"]:
        check(f"rl:{row['key']}", [m["content"] for m in row["prompt"]], None)
    return hits


def subset_indices(rows: list[dict], n: int) -> list[int]:
    """Stratified 'crisp' subset: each template keeps its share, preferring the shortest rows."""
    by_template: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_template[r["template"]].append(i)
    total = len(rows)
    quota = {t: max(1, round(len(ix) * n / total)) for t, ix in by_template.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=lambda t: (quota[t], t))] -= 1
    while sum(quota.values()) < n:
        quota[max(quota, key=lambda t: (len(by_template[t]) - quota[t], t))] += 1
    picked = []
    for t, ix in by_template.items():
        ranked = sorted(ix, key=lambda i: (rows[i]["proxy_tokens"]["total"], i))
        picked.extend(ranked[:quota[t]])
    return sorted(picked)


def length_summary(rows: list[dict]) -> dict[str, Any]:
    out = {}
    for part in ("prompt", "chosen", "rejected", "total"):
        vals = sorted(r["proxy_tokens"][part] for r in rows)
        if not vals:
            continue
        pct = lambda q: vals[min(len(vals) - 1, int(q * (len(vals) - 1) + 0.5))]  # noqa: E731
        out[part] = {"mean": round(sum(vals) / len(vals), 2), "p10": pct(0.1), "p50": pct(0.5), "p90": pct(0.9),
                     "max": vals[-1]}
    return out


def ast_breakdown(rows: list[dict]) -> dict[str, Any]:
    out = {}
    for side in ("chosen", "rejected"):
        feats = [ast_features(extract_code(completion_text(r[side]))) for r in rows]
        out[side] = {k: sum(f[k] for f in feats) for k in ("with_for", "for_range", "nested_for", "while",
                                                           "comprehension")}
    out["buckets"] = dict(sorted(Counter(r["bucket"] for r in rows).items()))
    out["templates"] = dict(sorted(Counter(r["template"] for r in rows).items()))
    out["rejected_bugs"] = dict(sorted(Counter(r["rejected_bug"] for r in rows).items()))
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- study


def build_study(*, n_treatment: int = 192, n_subset: int = 96, n_probe: int = 48, seed: int = TRAIN_SEED,
                probe_seed: int = PROBE_SEED, firewall=None, firewall_receipt: dict | None = None,
                workers: int = 8, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Build and verify all four artifacts in memory. Raises if any execution, firewall or overlap gate fails."""
    if probe_seed == seed:
        raise ValueError("the internal probe needs a seed separate from the training seed")
    say = log or (lambda _msg: None)
    treat_items = generate_items("treatment", n_treatment, seed)
    treatment = [item_row(i) for i in treat_items]
    say(f"treatment items: {len(treat_items)}")
    control_items, match_report = match_control(treatment, seed)
    control = [item_row(i) for i in control_items]
    for t, c in zip(treatment, control):
        c["matched_treatment_key"] = t["key"]
    say(f"control items: {len(control_items)} (candidates {match_report['candidates']})")
    probe_items = generate_items("probe", n_probe, probe_seed)

    receipts = verify_items(treat_items + control_items + probe_items, workers=workers)
    by_key = {r["key"]: r for r in receipts}
    for row in treatment + control:
        row["verification"] = by_key[row["key"]]
    say(f"C1 verified: {len(receipts)} items")

    probe = [{**it.amendment.to_dict(), "domain": it.domain, "template": it.template, "bucket": it.bucket,
              "probe": "internal-train-dev", "generated_with": [GENERATOR_ID]} for it in probe_items]
    treatment_amendments = [it.amendment for it in treat_items]
    rl_pool, rl_report = build_rl_pool(treatment_amendments, treat_items, seed)
    if rl_report["skipped_unbalanced"] or rl_report["skipped_rewrite"]:
        raise VerificationError(f"RL pool dropped amendments: {rl_report}")

    sub = subset_indices(treatment, n_subset)
    study: dict[str, Any] = {
        "treatment": treatment, "control": control,
        "treatment_subset": [treatment[i] for i in sub], "control_subset": [control[i] for i in sub],
        "probe": probe, "rl_pool": rl_pool, "treatment_amendments": treatment_amendments,
        "match_report": match_report, "rl_report": rl_report,
    }
    overlap = train_probe_overlap(treatment + control, [it.amendment for it in probe_items])
    study["train_probe_overlap"] = overlap
    if overlap["hits"]:
        raise VerificationError(f"train rows overlap the internal probe: {overlap['hit_keys']}")
    if firewall is not None:
        hits = firewall_hits(firewall, study)
        study["firewall"] = {"suite_count": len(firewall.receipt), "suites": sorted(firewall.receipt),
                             "emitted_hits": len(hits), "checked_rows": len(treatment) + len(control),
                             "checked_probe": len(probe), "checked_rl": len(rl_pool),
                             "receipt": (firewall_receipt or {}).get("receipt", firewall.receipt)}
        if hits:
            raise VerificationError(f"strict firewall hits: {dict(list(hits.items())[:5])}")
    else:
        study["firewall"] = {"suite_count": 0, "emitted_hits": None, "note": "firewall not run"}
    study["balance"] = {"treatment": conditional_balance(treatment), "control": conditional_balance(control)}
    study["ast"] = {"treatment": ast_breakdown(treatment), "control": ast_breakdown(control)}
    study["lengths"] = {"treatment": length_summary(treatment), "control": length_summary(control),
                        "tokenizer": "proxy: regex word/punctuation pieces (no model tokenizer)"}
    return study
