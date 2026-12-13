"""Train-only priority rules with independently labelled one-field counterfactuals.

Each policy has three ordered exceptions and two inclusive ordinary conditions.
The witness distribution deliberately stresses one bug. B1 here measures the
contrast on this set, not accuracy under a natural population distribution.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import product
from random import Random

from policyforge.eval.compile import compiler_prompt
from policyforge.eval.report_benchmarks import STRICT_SUITES
from policyforge.rules import agreement, run_rule

from . import sources

GENERATOR_ID = "procedural:policyforge-counterfactual-overrides-v4"
SEED = 724619
SUITES = {*sources.EVAL_SPLITS, *(s for s, _ in sources.FRESH_ECFR_SUITES), *STRICT_SUITES,
          "real-statutes-eval", "b6-ifeval", "b6-gsm8k", "b6-mmlu_pro", "deonticbench-whole",
          "deonticbench-hard", "fresh-blind-v3", "tool_use"}
BUGS = ("omit_override", "omit_exception", "invert_top_priority", "invert_lower_priority",
        "exclude_cutoff_day", "exclude_threshold")
# Activity, unit count, explicit grant, prohibition, review flag.
_DOMAINS = (
    ("marionette rehearsal", "puppet_count", "director_pass", "rig_closed", "cast_dispute"),
    ("origami exhibition", "folded_sheets", "curator_invite", "display_frozen", "paper_uncertain"),
    ("tapestry mounting", "woven_panels", "gallery_permit", "loom_lock", "dye_unverified"),
    ("sundial engraving", "dial_marks", "guild_stamp", "stone_cracked", "layout_disputed"),
    ("chime recital", "bell_count", "soloist_pass", "tower_closed", "pitch_disputed"),
    ("terrarium showcase", "moss_trays", "judge_invite", "glass_damaged", "labels_pending"),
    ("mosaic framing", "tile_rows", "artist_grant", "frame_warped", "pattern_disputed"),
    ("lantern procession", "lantern_count", "marshal_pass", "route_closed", "design_pending"),
    ("calligraphy display", "ink_scrolls", "scribe_permit", "rack_closed", "script_unverified"),
    ("diorama staging", "model_trees", "patron_grant", "base_cracked", "scale_disputed"),
    ("quilt exhibition", "quilt_squares", "steward_pass", "hall_closed", "stitch_disputed"),
    ("shadow theatre", "scene_count", "troupe_pass", "screen_torn", "credits_pending"),
)


@dataclass(frozen=True)
class World:
    activity: str
    quantity: str
    date: str
    flags: tuple[str, ...]
    outcomes: tuple[str, ...]
    limit: int
    cutoff: int
    minimum: bool
    opening: bool
    bug: str


def world(index: int, seed: int = SEED) -> World:
    domain, mutation = divmod(index, len(BUGS))
    activity, qty, *flags = _DOMAINS[domain]
    rng = Random(f"{seed}/{index}")
    order = rng.sample(range(3), 3)
    return World(activity, qty, activity.split()[0] + "_day", tuple(flags[i] for i in order),
                 tuple(("allow", "deny", "escalate")[i] for i in order),
                 rng.randint(120, 210), rng.randint(120, 240),
                 rng.choice([True, False]), rng.choice([True, False]), BUGS[mutation])


def truth(w: World, case: dict) -> str:
    # A priority table, independent of the emitted Python and its mutation.
    active = [case[k] for k in w.flags]
    if any(active):
        return w.outcomes[active.index(True)]
    quantity_margin = (case[w.quantity] - w.limit) * (1 if w.minimum else -1)
    day_margin = (case[w.date] - w.cutoff) * (1 if w.opening else -1)
    return "deny" if min(quantity_margin, day_margin) < 0 else "allow"


def program(w: World, rejected: bool = False) -> str:
    bug = w.bug if rejected else None
    order = {"omit_override": (1, 2), "omit_exception": (0, 2),
             "invert_top_priority": (1, 0, 2), "invert_lower_priority": (0, 2, 1)}.get(bug, (0, 1, 2))
    lines = ["def decide(case):"]
    for i in order:
        lines.extend([f"    if case['{w.flags[i]}']:", f"        return '{w.outcomes[i]}'"])
    day = (">" if w.opening else "<") + ("" if bug == "exclude_cutoff_day" else "=")
    qty = (">" if w.minimum else "<") + ("" if bug == "exclude_threshold" else "=")
    lines += [f"    if case['{w.date}'] {day} {w.cutoff} and case['{w.quantity}'] {qty} {w.limit}:",
              "        return 'allow'", "    return 'deny'"]
    return "\n".join(lines)


def witnesses(w: World) -> list[dict]:
    """96 targeted pairs followed by all 8 flag states × 3 days × 3 quantities."""
    def case(flags, day, qty):
        return {**dict(zip(w.flags, flags, strict=True)), w.date: w.cutoff + day * (1 if w.opening else -1),
                w.quantity: w.limit + qty * (1 if w.minimum else -1)}

    cases = []
    for offset in range(2, 98):
        if w.bug in ("exclude_cutoff_day", "exclude_threshold"):
            for delta in (0, -1):
                margins = (delta, offset) if w.bug == "exclude_cutoff_day" else (offset, delta)
                cases.append(case((False,) * 3, *margins))
        else:
            # The lower priority flag is a competing decision. Removing the
            # higher one changes the oracle and restores the buggy program.
            high = int(w.bug in ("omit_exception", "invert_lower_priority"))
            for enabled in (True, False):
                flags = [False] * 3
                flags[high], flags[high + 1] = enabled, True
                cases.append(case(flags, offset - 50, offset))
    cases.extend(case(flags, day, qty) for flags in product((False, True), repeat=3)
                 for day, qty in product((-1, 0, 1), repeat=2))
    return cases


def verify(w: World, chosen: str, rejected: str) -> dict:
    cases = witnesses(w)
    if len({sources.json_text(c) for c in cases}) != len(cases) or len(cases) < 200:
        raise ValueError("insufficient distinct cases")
    expected = [truth(w, c) for c in cases]
    outputs = []
    for code in (chosen, rejected):
        # Replay in reverse order in the same isolated interpreter.
        result = run_rule(code, cases + cases[::-1])
        if (not result.ok or any(result.case_errors) or len(result.outputs) != 2 * len(cases)
                or result.outputs != result.outputs[::-1] or any(v not in w.outcomes for v in result.outputs)):
            raise ValueError("invalid, unstable or non-executable program")
        outputs.append(result.outputs[:len(cases)])
    good, bad = outputs
    b1 = agreement(bad, expected)
    if good != expected or b1 > .65:
        raise ValueError("semantic separation failed")
    for i in range(0, 192, 2):
        if good[i] == good[i + 1] or bad[i] != good[i + 1] or bad[i + 1] != good[i + 1]:
            raise ValueError("counterfactual or unchanged control failed")
    # Independently specify where the mutation can have an effect. All
    # other cases, including masked boundaries, must remain unchanged.
    controls = 0
    for case, correct, actual in zip(cases, expected, bad, strict=True):
        first, second, third = (case[k] for k in w.flags)
        ordinary = not (first or second or third)
        affected = {
            "omit_override": first,
            "omit_exception": not first and second,
            "invert_top_priority": first and second,
            "invert_lower_priority": not first and second and third,
            "exclude_cutoff_day": ordinary and correct == "allow" and case[w.date] == w.cutoff,
            "exclude_threshold": ordinary and correct == "allow" and case[w.quantity] == w.limit,
        }[w.bug]
        if not affected:
            controls += 1
            if actual != correct:
                raise ValueError("collateral change on control case")
    return {"chosen_b1": agreement(good, expected), "rejected_b1": b1, "witnesses": len(cases),
            "counterfactual_pairs": 96, "unchanged_controls": controls, "boundary_grid": 72,
            "witness_truth_sha256": hashlib.sha256(sources.json_text([cases, expected]).encode()).hexdigest()}


def generate(*, firewall: sources.Firewall, seed: int = SEED) -> list[tuple[dict, dict]]:
    if missing := SUITES.difference(firewall.receipt):
        raise ValueError(f"missing firewall suites {sorted(missing)}")
    pairs = []
    for i in range(len(_DOMAINS) * len(BUGS)):
        w = world(i, seed)
        family = w.activity.replace(" ", "_")
        key = f"counterfactual-v4/{seed}/{i}/{family}"
        priority = list(zip(w.flags, w.outcomes, strict=True))
        qty = "at least" if w.minimum else "at most"
        day = "on or after" if w.opening else "on or before"
        policy = (f"For {w.activity}, the first applicable exception below controls, regardless of day or count. "
                  + " ".join(f"If {k} is true, {v}." for k, v in priority)
                  + f" Otherwise allow only if {w.date} is {day} day {w.cutoff} and {w.quantity} is {qty} "
                    f"{w.limit}. Deny all other requests.")
        fields = [{"name": k, "type": "bool", "description": k.replace("_", " ")} for k in sorted(w.flags)]
        fields.extend([{"name": w.date, "type": "int", "description": "Day of year (1 to 365)."},
                       {"name": w.quantity, "type": "int", "description": w.quantity.replace("_", " ")}])
        prompt = compiler_prompt({"policy": policy, "fields": fields, "outputs": ["allow", "deny", "escalate"]})
        summary = ("Clauses in priority order\n" + "".join(f"- {k} overrides lower rules: {v}.\n" for k, v in priority)
                   + f"- Otherwise allow {day} day {w.cutoff} with {qty} {w.limit} {w.quantity.replace('_', ' ')}."
                     " Deny otherwise.")
        good, bad = program(w), program(w, rejected=True)
        row = {"prompt": [{"role": "user", "content": prompt}]}
        for side, code in (("chosen", good), ("rejected", bad)):
            row[side] = [{"role": "assistant", "content": f"{summary}\n\n```python\n{code}\n```"}]
        sources.check_firewall(firewall, prompt, summary, good, bad, *w.flags, w.quantity, w.date,
                               row["chosen"][0]["content"], row["rejected"][0]["content"],
                               source=sources.Source(key, family, "blueprint", policy, "CC0-1.0"))
        pairs.append((row, {"source": key, "split": "train", "license": "CC0-1.0", "role": "code",
                            "generated_with": [GENERATOR_ID], "study_role": "counterfactual_overrides_v4",
                            "bug": w.bug, "c1_verification": verify(w, good, bad)}))
    return pairs
