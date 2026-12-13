"""Held-out administrative service rules. Never use these items for training or tuning."""
from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import fresh_blind_v3 as shared
from .fresh_blind_v3 import (
    DEFAULT_SEEDS, PAIRS_PER_AMENDMENT, Field, _canonical, _sha, _score_baselines, prompt_texts,
)

SUITE = "fresh-blind-hard-v4"
GENERATOR_VERSION = "fresh_blind_hard_v4/1"
STRATA = ("progressive_boolean_scoping", "periodic_cycle_windows", "ceiling_blocks_and_units",
          "stacked_exception_precedence", "optional_field_invariance_hard")
AMENDMENTS_PER_FAMILY = 4
SHORTCUT_CEILING = 0.55


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    certification: str
    defect: str


FAMILIES = (
    Family("container_yard", "Container demurrage review", "release order signed", "seal mismatch"),
    Family("bond_desk", "Municipal bond underwriting review", "prospectus filed", "rating withdrawn"),
    Family("spillway", "Dam spillway inspection", "gauge calibrated", "gate jam recorded"),
    Family("runway_slot", "Runway slot coordination", "slot swap confirmed", "tow clearance missing"),
    Family("triage_billing", "Triage invoice arbitration", "referral validated", "duplicate encounter"),
    Family("timber_scale", "Timber royalty scaling", "log book certified", "species disputed"),
    Family("salvage_lien", "Salvage lien registration", "wreck inventoried", "title contested"),
    Family("wagon_exchange", "Freight wagon interchange", "brakes tested", "coupler damaged"),
    Family("recharge_bank", "Aquifer recharge reconciliation", "inflow verified", "sediment alert"),
    Family("mast_sharing", "Broadcast mast co-location survey", "load study approved", "anchor corrosion"),
    Family("parking_relief", "Parking abatement hearing", "receipt verified", "plate discrepancy"),
    Family("blood_dispatch", "Blood bank dispatch review", "lot released", "custody gap"),
    Family("heavy_escort", "Oversize convoy escort", "axle chart filed", "detour unresolved"),
    Family("solar_export", "Solar export settlement audit", "inverter certified", "telemetry gap"),
    Family("ferry_hire", "Island ferry charter dispatch", "crew roster cleared", "ramp fault"),
    Family("grain_bin", "Grain elevator unloading", "grade agreed", "moisture dispute"),
    Family("waste_manifest", "Waste manifest reconciliation", "receiver signed", "weight variance"),
    Family("fiber_cut", "Municipal fiber trench supervision", "utilities marked", "pavement damage"),
    Family("arena_cleanup", "Stadium cleanup inspection", "aisles cleared", "debris outstanding"),
    Family("vaccine_courier", "Vaccine cold-chain handoff", "logger certified", "temperature excursion"),
    Family("quarry_dust", "Quarry dust monitoring", "sampler calibrated", "filter overdue"),
    Family("drydock", "Drydock hull examination", "keel exposed", "coating failure"),
    Family("snow_impound", "Snow emergency impound release", "owner identified", "tow dispute"),
    Family("apprentice_hours", "Apprenticeship wage audit", "mentor attested", "timecard discrepancy"),
)


def _rule(kind, new, k, rate):
    """Return prose and a decision body. k is a family-specific time allowance."""
    if kind == 0:
        middle = rate + (7 if new else 3)
        return (
            f"Return cents. Price the first {k} minutes at {rate} each, the next {k} at {middle} "
            f"each and all further minutes at {rate+13} each. Deduct {k*rate} only for certified "
            "files with either a sponsor or no defect. Clamp the resulting subtotal between "
            f"{rate*4} and {k*rate*3} inclusive. Then add 317 for a defect and another 119 "
            "for emergency handling, even if the maximum is exceeded.",
            f"""fee = min(m, {k}) * {rate} + min(max(m - {k}, 0), {k}) * {middle}
fee += max(0, m - {2*k}) * {rate+13}
if c and (s or not d):
    fee -= {k*rate}
return min({k*rate*3}, max({rate*4}, fee)) + (317 if d else 0) + (119 if e else 0)""")
    if kind == 1:
        end = 3 if new else 1
        return (
            f"Return premium cents for a continuous service starting at signed minute offset start "
            "from Monday midnight. Sample the beginning of each minute, including the first. "
            f"Each night starting at 21:00 through just before 0{end}:00 next day earns {rate} "
            "per sampled minute. Double that rate if the night STARTS on Saturday or Sunday. "
            f"For certified service ignore the first {k} elapsed minutes entirely. Emergency "
            "adds 5 per counted night minute after doubling. Repeat weekly in both directions.",
            f"""total = 0
for i in range(m):
    t = case['start'] + i
    night = (t - 1260) // 1440
    if (t - 1260) % 1440 < {(3+end)*60} and (not c or i >= {k}):
        total += {rate} * (2 if night % 7 >= 5 else 1) + (5 if e else 0)
return total""")
    if kind == 2:
        block = k + (5 if new else 0)
        return (
            f"Return cents. Remove {k} free minutes if certified without a defect. Never bill "
            f"negative time. Round each started {block}-minute block up to a full block at "
            f"{rate} dollars per block. Sponsors receive a 17% discount on the block charge. "
            "Then add 137 cents per started hour of original time. Unless emergency handling "
            "applies, subtract 9% of this combined amount. Round each discount down separately "
            "to whole cents before subtraction.",
            f"""bill = max(0, m - ({k} if c and not d else 0))
fee = ((bill + {block-1}) // {block}) * {rate*100}
if s:
    fee -= fee * 17 // 100
fee += ((m + 59) // 60) * 137
if not e:
    fee -= fee * 9 // 100
return fee""")
    if kind == 3:
        rules = [
            ("deny a defective file without certification", "d and not c", "deny"),
            (f"allow emergency work lasting at most {3*k} minutes", f"e and m <= {3*k}", "allow"),
            ("deny any defect or lack of sponsorship", "d or not s", "deny"),
            (f"allow certification or a duration below {k} minutes", f"c or m < {k}", "allow")]
        if new:
            rules[1], rules[2] = rules[2], rules[1]
        return ("Apply the first matching instruction in this order. " +
                ". Then ".join(r[0] for r in rules) + ". Otherwise deny.",
                "".join(f"if {cond}:\n    return '{out}'\n" for _, cond, out in rules) + "return 'deny'")
    flag, label = ("s", "sponsored") if new else ("c", "certified")
    return (
        f"Ignore any filing memo. Start with {2*k} minutes of authorization. Add {k} if "
        f"{label} and either defect-free or on emergency duty. Independently subtract "
        f"{k//2} for a defect. For an emergency cap the resulting allowance at {2*k+5}. "
        "Round actual service up to a multiple of five minutes. Allow if that rounded "
        "duration fits the final allowance, including equality. Otherwise deny.",
        f"""limit = {2*k}
if {flag} and (not d or e):
    limit += {k}
if d:
    limit -= {k//2}
if e:
    limit = min(limit, {2*k+5})
return 'allow' if ((m + 4) // 5) * 5 <= limit else 'deny'""")


def _witnesses(rng, kind, k, programs):
    decide = [shared._local(source) for source in programs]
    pairs, seen = [], set()
    optional = kind == 4
    for attempt in range(20000):
        index = len(pairs) // (2 if optional else 1)
        case = {key: bool(rng.randrange(2)) for key in ("certified", "emergency")}
        if kind == 1:
            case["start"] = rng.randint(-14, 14) * 1440 + rng.randint(-300, 180)
        else:
            case.update(sponsored=bool(rng.randrange(2)), defect=bool(rng.randrange(2)))
        case["minutes"] = rng.randint(0, 3000 if kind == 1 else 4*k)
        old, new = (fn(case) for fn in decide)
        if old == new or (optional and new != ("allow" if index % 2 else "deny")):
            continue
        keys = list(case)
        rng.shuffle(keys)
        for key in keys:
            other = case.copy()
            if key == "minutes":
                other[key] = rng.randint(0, 3000 if kind == 1 else 4*k)
            elif key == "start":
                other[key] += rng.choice([-240, 240, 720])
            else:
                other[key] = not case[key]
            before, after = (fn(other) for fn in decide)
            if before != after or (optional and after != ("allow" if index % 4 < 2 else "deny")):
                continue
            identities = {_canonical(case), _canonical(other)}
            if identities & seen:
                continue
            seen.update(identities)
            for present in ([False, True] if optional else [False]):
                extra = {"memo": rng.choice(["pending", "approved", "returned"])} if present else {}
                pairs.append(dict(changed=case | extra, unchanged=other | extra, changed_old=old,
                                  changed_new=new, unchanged_old=before, unchanged_new=after))
            break
        if len(pairs) == PAIRS_PER_AMENDMENT:
            rng.shuffle(pairs)
            return pairs
    raise ValueError(f"Insufficient witnesses for {kind}, allowance {k}")


def generate_fresh_blind_suite(seed):
    items = []
    for i, family in enumerate(FAMILIES):
        for slot in range(AMENDMENTS_PER_FAMILY):
            kind = (i + slot + seed) % len(STRATA)
            uid = f"fbh4-{seed}-{family.key}-{kind}"
            rng = random.Random(uid)
            # Disjoint allowance grids prevent repeat prompts across the registered seeds.
            k = (4 + seed % 3 + 3 * rng.randrange(3)) * 5
            rate = rng.randint(7, 32)
            fields = [Field("minutes", "int", f"Elapsed service minutes, 0 to {3000 if kind == 1 else 4*k} inclusive."),
                      Field("certified", "bool", family.certification),
                      Field("emergency", "bool", "Emergency handling applies.")]
            if kind == 1:
                fields.append(Field("start", "int", "Signed start offset in minutes."))
            else:
                fields.extend([Field("defect", "bool", family.defect),
                               Field("sponsored", "bool", "Agency sponsorship confirmed.")])
            if kind == 4:
                fields.append(Field("memo", "str", "Optional filing memo, without legal effect."))
            item = dict(id=uid, seed=seed, suite=SUITE, generator_version=GENERATOR_VERSION,
                        family=family.key, family_title=family.title, split="heldout", stratum=STRATA[kind],
                        variant=f"{family.key}-{slot}", edit_kind=("rate", "window", "block", "priority", "credit")[kind],
                        input_schema=[asdict(f) for f in fields], balance_field="memo" if kind == 4 else None,
                        outputs=["number"] if kind < 3 else ["allow", "deny"])
            for version in ("old", "new"):
                prose, body = _rule(kind, version == "new", k, rate)
                item[version+"_policy_text"] = family.title + ". " + prose
                bindings = [f"{f.name[0]} = case['{f.name}']" for f in fields if f.name not in ("memo", "start")]
                item[version+"_reference_code"] = shared._code(*bindings, *body.splitlines())
            item["witness_pairs"] = _witnesses(rng, kind, k, [item[v+"_reference_code"] for v in ("old", "new")])
            items.append(item)
    return items


def generate_fresh_blind_seeds(seeds=DEFAULT_SEEDS):
    return {seed: generate_fresh_blind_suite(seed) for seed in seeds}


def to_b1_amendment(item):
    return replace(shared.to_b1_amendment(item), lineage=f"{SUITE}:{item['family']}")


def _structure_problems(item):
    if item.get("split") != "heldout" or item.get("stratum") not in STRATA:
        return ["wrong split or stratum"]
    if len(item.get("witness_pairs", [])) != PAIRS_PER_AMENDMENT:
        return ["wrong pair count"]
    # Use the common schema validator with its legacy stratum vocabulary.
    return shared._structure_problems(dict(item, stratum=shared.STRATA[0]))


def _verify_one(item: Mapping):
    """Return (prepared amendment or None, problems)."""
    from .b1 import prepare_amendment

    problems = _structure_problems(item)
    if problems and problems[0].startswith("missing keys"):
        return None, problems
    try:
        prepared = prepare_amendment(to_b1_amendment(item))
    except (ValueError, KeyError, TypeError) as error:
        return None, problems + [f"C1/B1 reference check failed: {error}"]
    old_truth = prepared.references["old"].decisions
    new_truth = prepared.references["new"].decisions
    for index, pair in enumerate(item["witness_pairs"]):
        for offset, role in enumerate(("changed", "unchanged")):
            position = 2 * index + offset
            if not (shared.same_output(old_truth[position], pair[f"{role}_old"])
                    and shared.same_output(new_truth[position], pair[f"{role}_new"])):
                problems.append(f"pair {index} {role}: declared decision disagrees with sandbox execution")
    return prepared, problems


def prepare_suite(items: Sequence[Mapping], workers: int = 8) -> list[tuple]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_verify_one, items))


def _counterbalance_report(items):
    optional = [item for item in items if item["stratum"] == STRATA[4]]
    report = shared._counterbalance_report([dict(item, stratum="optional_field_invariance") for item in optional])
    for item in optional:
        for role in ("changed", "unchanged"):
            twins = Counter()
            for pair in item["witness_pairs"]:
                case = pair[role].copy()
                present = "memo" in case
                case.pop("memo", None)
                twins[_canonical(case), pair[role+"_old"], pair[role+"_new"], present] += 1
            if len(twins) != PAIRS_PER_AMENDMENT or any(
                (case, old, new, not present) not in twins for case, old, new, present in twins
            ):
                report["ok"] = False
                report["unbalanced"].append(item["id"])
    return report


def verify_fresh_blind_hard_v4_suite(items: Sequence[Mapping], *, require_full_suite: bool = True,
                             workers: int = 8) -> dict:
    """C1 execution of every reference, witness truth, non-degeneracy and counterbalance checks."""
    checked = prepare_suite(items, workers)
    failures = [{"id": item["id"], "problems": problems[:5]}
                for item, (_, problems) in zip(items, checked, strict=True) if problems]
    valid = [(item, ready) for item, (ready, problems) in zip(items, checked, strict=True)
             if ready is not None and not problems]
    families = Counter(item["family"] for item in items)
    report = {
        "suite": SUITE, "generator_version": GENERATOR_VERSION,
        "seeds": sorted({item["seed"] for item in items}),
        "amendments": len(items), "families": len(families),
        "strata": dict(Counter(item["stratum"] for item in items)),
        "witness_pairs": sum(len(item["witness_pairs"]) for item in items),
        "sandbox_valid": len(valid),
        "sandbox_valid_rate": len(valid) / len(items) if items else 0.0,
        "failures": failures,
    }
    report["baselines"] = _score_baselines([item for item, _ in valid], [ready for _, ready in valid]) if valid \
        else {}
    report["counterbalance"] = _counterbalance_report(items)
    shortcuts_ok = bool(valid) and all(
        report["baselines"][name][metric] < SHORTCUT_CEILING
        for name in shared.BASELINES if name != "gold" for metric in ("b1", "macro_b1_by_stratum"))
    structure_ok = not require_full_suite or (
        len(families) == len(FAMILIES) and set(report["strata"]) == set(STRATA)
        and set(families.values()) == {AMENDMENTS_PER_FAMILY * len(report["seeds"])})
    report["ok"] = (not failures and report["sandbox_valid_rate"] == 1.0 and shortcuts_ok and structure_ok
                    and report["baselines"]["gold"]["b1"] == 1
                    and (report["counterbalance"]["ok"] or not require_full_suite))
    return report


# --------------------------------------------------------------------------------------------------------
# Seal, firewall fingerprints, overlap
# --------------------------------------------------------------------------------------------------------

def generator_sha256() -> str:
    return _sha(Path(__file__).read_bytes())


def seal_suite(suites: Mapping[int, Sequence[Mapping]]) -> dict:
    """SHA-256 over generator source, compiler prompts, references, witnesses and the seed manifest."""
    manifest = {"suite": SUITE, "generator_version": GENERATOR_VERSION, "seeds": sorted(suites),
                "amendments": {str(seed): len(items) for seed, items in sorted(suites.items())},
                "families": [fam.key for fam in FAMILIES], "strata": list(STRATA),
                "pairs_per_amendment": PAIRS_PER_AMENDMENT}
    entries = []
    for seed in sorted(suites):
        for item in sorted(suites[seed], key=lambda row: row["id"]):
            prompts = prompt_texts(item)
            entries.append({"id": item["id"],
                            "prompt_sha256": {v: _sha(text) for v, text in prompts.items()},
                            "reference_sha256": {"old": _sha(item["old_reference_code"]),
                                                 "new": _sha(item["new_reference_code"])},
                            "witness_sha256": _sha(_canonical(item["witness_pairs"]))})
    source = generator_sha256()
    body = {"generator_sha256": source, "manifest": manifest, "entries": entries}
    return {"suite_sha256": _sha(_canonical(body)), "generator_sha256": source, "manifest": manifest,
            "prompt_set_sha256": _sha(_canonical([e["prompt_sha256"] for e in entries])),
            "witness_set_sha256": _sha(_canonical([e["witness_sha256"] for e in entries]))}


def get_fresh_blind_hard_v4_fingerprints(seeds: Sequence[int] = DEFAULT_SEEDS) -> dict:
    """Anchors for the overlap firewall (`load_firewall(extra_anchors=...)`) plus hashes and family names.

    The family templates are shared across seeds, so anchoring the registered seeds also guards text a
    hidden seed would produce.
    """
    suites = generate_fresh_blind_seeds(seeds)
    texts, hashes = [], []
    for seed in sorted(suites):
        for item in suites[seed]:
            prompts = prompt_texts(item)
            texts += [item["old_policy_text"], item["new_policy_text"], prompts["old"], prompts["new"]]
            hashes += [_sha(prompts["old"]), _sha(prompts["new"])]
    seal = seal_suite(suites)
    return {"suite": SUITE, "generator_version": GENERATOR_VERSION, "seeds": sorted(suites),
            "anchors": {SUITE: list(dict.fromkeys(texts))},
            "families": [fam.key for fam in FAMILIES], "prompt_sha256": hashes,
            "suite_sha256": seal["suite_sha256"]}


def overlap_report(anchors: Mapping[str, list[str]], seeds: Sequence[int] = DEFAULT_SEEDS) -> dict:
    """Aggregate-only overlap of this suite's policy texts and prompts against other eval anchors.

    Uses `experiments/e1b/overlap.py` (normalized exact match, 5-gram containment >= 0.8, Jaccard >= 0.5).
    Only counts and maxima are returned; no anchor or suite text leaves this function.
    """
    from experiments.e1b.overlap import audit

    texts = []
    for seed, items in generate_fresh_blind_seeds(seeds).items():
        for item in items:
            prompts = prompt_texts(item)
            for text in (item["old_policy_text"], item["new_policy_text"], prompts["old"], prompts["new"]):
                texts.append((f"{item['id']}", text))
    result = audit(texts, dict(anchors))
    return {"texts_checked": len(texts), "conflicts": len(result["conflicts"]),
            "by_benchmark": {name: dict(stats) for name, stats in result["results"].items()},
            "method": "experiments/e1b/overlap.py: normalized exact, 5-gram containment>=0.8 or Jaccard>=0.5"}
