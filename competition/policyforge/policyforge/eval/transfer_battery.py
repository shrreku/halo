"""Held-out administrative amendments and controlled task switching, scored offline."""

from __future__ import annotations

import ast
import random
import re
from statistics import mean

from policyforge.eval.fresh_blind_v3 import exact_sign_test, prompt_texts
from policyforge.eval.wave1_common import (
    FENCE, canonical, code_source, one_line, read_predictions, require_coverage, seal, strict_json,
)
from policyforge.rules.sandbox import run_rule
from policyforge.rules.scoring import agreement, same_output

SUITE = "transfer_battery"
SEEDS = (101, 202, 303)
MODES = ("cap", "floor", "window", "cycle")
SWITCH_MODES = ("ordinary_fresh", "ordinary_after_policy", "compiler_fresh", "compiler_after_ordinary")
SHORTCUTS = ("always_allow", "always_deny", "always_reopen", "never_reopen")
# Each entry supplies a distinct administrative workflow, its published vocabulary
# and literal revision parameters. One amendment in each rule class changes wording only.
# (family, activity, first lane, second lane, measure, unit, old cutoff, new cutoff)
DOMAINS = (
    ("karst_wick_custody", "releasing sealed wick trays from a karst drip archive",
     "sinter", "travertine", "wick_dwell", "overnight intervals", 11, 11),
    ("bezel_cast_registry", "registering bezel casts for a municipal dial conservation stocktake",
     "bronzed", "enameled", "bezel_backset", "etched divisions", 17, 21),
    ("sphagnum_spool_exchange", "admitting sphagnum spools to a bog restoration exchange",
     "living", "dried", "mat_crib_span", "marked slats", 23, 26),
    ("reed_voicing_appointments", "assigning free-reed instruments to the district voicing bench",
     "pull", "push", "reed_beating_index", "beat counts since zero", 1, 4),
    ("gobo_stencil_depository", "accessioning perforated gobos at a scenery guild depository",
     "cloudwheel", "starwheel", "gobo_rim_bore", "scriber divisions", 13, 18),
    ("mycelium_plug_circulation", "recirculating dormant inoculation plugs at a fungal seed library",
     "birchwood", "beechwood", "plug_cold_rest", "chiller rotations", 19, 23),
    ("tufa_rubbing_allocations", "allocating blank rubbing sheets to volunteers at a tufa inscription roster",
     "embossed", "incised", "tufa_rub_drain", "wick marks", 27, 24),
    ("bellows_blank_catalogue", "reshelving spare bellows blanks within a hand organ catalogue",
     "goatskin", "sheepskin", "bellows_gusset_rank", "rack marks starting at zero", 2, 5),
    ("seagrass_anchor_pallets", "logging seagrass anchor pallets at an eelgrass nursery",
     "sandshoe", "clayshoe", "tiller_toe_gap", "tally notches", 26, 21),
    ("frit_sieve_reconciliation", "reconciling communal frit sieves before a glassmaking inventory closes",
     "cobalt", "opalescent", "frit_clump_length", "mesh apertures", 14, 18),
    ("anemometer_cup_bays", "assigning enamel anemometer cups to a wind museum accession bay",
     "scalloped", "hemispheric", "cup_pendule_throw", "pendulum ticks", 31, 34),
    ("osier_form_checkout", "recording osier shaping forms due for dispatch from a basketry school",
     "racetrack", "teardrop", "osier_rib_pitch", "zero-based mandrel marks", 0, 3),
    ("hammock_skein_register", "tagging spare skeins for a hammock mending cooperative",
     "braided", "plied", "skein_eye_stretch", "loom teeth", 20, 25),
    ("argillite_display_caps", "listing fitted caps for argillite displays in a study collection",
     "domed", "flatback", "cap_shoe_depth", "depth-gauge ticks", 25, 25),
    ("cope_drag_handoff", "logging mould frame handoffs at a community sand casting foundry",
     "cope", "drag", "mould_sand_lip", "caliper steps", 10, 10),
    ("lichen_slide_return", "clearing lichen microscopy slides for return to a district herbarium",
     "foliose", "crustose", "lichen_stain_grade", "zero-based stain steps", 1, 4),
    ("lapstrake_rivet_bins", "admitting copper rivet bins to a heritage rowing shell workshop",
     "clinker", "carvel", "roving_peen_crown", "bench gauge marks", 17, 22),
    ("interference_tile_docket", "docketing iridescent witness tiles in a ceramics cooperative",
     "violetflash", "amberflash", "kiln_frit_wake", "cooling observations", 30, 25),
    ("meridian_pinhole_carriers", "moving pinhole carriers into a historic meridian line cabinet",
     "sunmark", "moondial", "pinhole_sled_run", "rail stops", 21, 18),
    ("hollow_reed_accessions", "accessioning historical reed tubes at a sound effects archive",
     "endblown", "sideblown", "reed_socket_draft", "zero-based micrometer stops", 2, 5),
    ("peat_core_jackets", "booking sleeve space for intact peat cores at a palynology repository",
     "sedgebed", "heatherbed", "peat_jacket_reach", "sleeve divisions", 35, 30),
    ("sundew_seed_hoods", "clearing sundew seed hoods for drying-room storage at a seed conservatory",
     "pouched", "pleated", "sundew_husk_twist", "twist counter steps", 16, 21),
    ("spiral_horn_shims", "entering shims for spiral horns in the brass collection maintenance log",
     "rawhide", "rosewood", "horn_ferrule_bite", "bench shim gauges", 12, 15),
    ("silkworm_hurd_reboxing", "reboxing display hurds at a sericulture teaching cabinet",
     "cloudwhite", "russet", "hurd_hook_turns", "zero-based turn counts", 0, 3),
    ("slate_ricking_vouchers", "authorizing ricking vouchers for a historic slate stacking yard",
     "leanstack", "ridgeback", "rick_toe_cant", "plumb ticks", 32, 27),
    ("votive_mould_loans", "approving blank votive moulds for a replica study loan catalogue",
     "beeswax", "paraffin", "votive_gate_flare", "draft gauge steps", 21, 26),
    ("trivet_jig_returns", "clearing cast trivet jigs for shared cupboard return at an ironworks school",
     "scrollwork", "latticework", "trivet_punch_drop", "index divisions", 18, 21),
    ("sistrum_disk_reshelving", "reshelving loose sistrum disks in an acoustics collection",
     "repcut", "pierced", "sistrum_shiver_ticks", "zero-based bench marks", 3, 6),
    ("glass_float_cradles", "transferring spare hollow glass float cradles into a maritime rigging store",
     "ropebound", "wirebasket", "glass_knuckle_spread", "cradle teeth", 25, 30),
    ("shawm_reamer_access", "clearing shawm reamers for use at a rotating instrument makers' bench",
     "tapered", "stepped", "shawm_bore_drag", "travel marks", 28, 23),
    ("abney_arc_drawers", "recording Abney-level arc inserts approved for an optical survey cabinet",
     "vernier", "crosshair", "abney_arc_sweep", "ruled arc marks", 24, 27),
    ("coppice_heel_shelving", "accepting heel samples into a coppice rotation teaching cabinet",
     "stoolbed", "edgewood", "coppice_heel_rings", "zero-based ring stages", 2, 2),
)


def _conditions(mode: str, threshold: int) -> tuple[str, str]:
    if mode == "cap":
        return f"at most {threshold}", f"x <= {threshold}"
    if mode == "floor":
        return f"{threshold} or above", f"x >= {threshold}"
    if mode == "window":
        return f"from {threshold} through {threshold + 4}, including both endpoints", f"{threshold} <= x <= {threshold + 4}"
    residues = sorted((threshold + offset) % 7 for offset in range(3))
    return f"such that division by seven leaves remainder {', '.join(map(str, residues[:-1]))} or {residues[-1]}", (
        f"x % 7 in {tuple(residues)}"
    )


def _witness_bands(mode: str, a: int, b: int, rng: random.Random, offset: int) -> list[tuple[int, bool, bool]]:
    """Choose boundary/interior probes with truth declared from known bands."""
    lo, hi = sorted((a, b))
    sham = a == b
    if mode in {"cap", "floor"}:
        if mode == "cap":
            stable = [(lo - offset, True, True), (hi + 1 + offset, False, False)]
            middle = list(range(lo + 1, hi + 1))
            truth = a > b
        else:
            stable = [(lo - 1 - offset, False, False), (hi + offset, True, True)]
            middle = list(range(lo, hi))
            truth = a < b
    elif mode == "window":
        stable = [(hi + offset % 2, True, True), (hi + 5 + offset, False, False)]
        # Every authored window moves by exactly three marks, leaving two in common.
        middle = list(range(lo, hi))
        truth = a < b
    else:
        # Thresholds in the cycle move by three. The seventh remainder stays out.
        stable = [(a % 7 + 7 * offset, True, sham),
                  ((a + 6) % 7 + 7 * offset, False, False)]
        middle = [(a + step) % 7 + 7 * offset for step in range(3)]
        truth = True
    if sham:
        if mode == "window":
            extras = [(a + i, True, True) for i in (2, 3, 4)]
        elif mode == "cap":
            extras = [(a - 1 - offset - i, True, True) for i in range(3)]
        elif mode == "floor":
            extras = [(a + 1 + offset + i, True, True) for i in range(3)]
        else:
            extras = [((a + i) % 7 + 7 * offset, i < 3, i < 3) for i in (1, 2, 3)]
        return stable + extras
    if mode == "cycle":
        # Six changed residues plus one common exclusion. One witness per lane
        # checks the newly admitted side as well as the side losing eligibility.
        return [stable[1], (stable[1][0] + 7, False, False), (middle[0], True, False),
                (middle[2], True, False), (b % 7 + 7 * offset, False, True)]
    selected = [middle[0], rng.choice(middle[1:-1]), middle[-1]]
    if mode == "window":
        return stable + [(selected[0], truth, not truth), (selected[-1], truth, not truth),
                         (hi + 4, not truth, truth)]
    return stable + [(x, truth, not truth) for x in selected]


def _records(mode: str, old: int, new: int, labels: tuple[str, str], fields: tuple[str, str],
             rng: random.Random, *, offset: int) -> list[dict]:
    bands = _witness_bands(mode, old, new, rng, offset)
    records = []
    for lane, label in enumerate(labels):
        for value, previous, revised in bands:
            records.append({
                "record_id": f"R-{rng.getrandbits(64):016x}",
                "case": {fields[0]: label, fields[1]: value},
                "old": "allow" if previous ^ bool(lane) else "deny",
                "new": "allow" if revised ^ bool(lane) else "deny",
            })
    rng.shuffle(records)
    return records


def _amendment(index: int, domain: tuple) -> dict:
    family, activity, first, second, measure, unit, old, new = domain
    seed = SEEDS[index % len(SEEDS)]
    rng = random.Random(f"{SUITE}/v1/{seed}/{family}")
    route = f"{family.split('_')[0]}_routing_mark"
    fields = (route, measure)
    mode = MODES[index % len(MODES)]
    statements, references = {}, {}
    for version, threshold in (("old", old), ("new", new)):
        words, expr = _conditions(mode, threshold)
        if old == new and version == "new":
            terms = (f"The cabinet note on {activity} has been recast as a rejection checklist. "
                     f"Reject a {first} entry when its reading fails the test below. For {second} entries, "
                     f"reject when the test succeeds. In either lane, every entry not rejected is accepted.")
        else:
            terms = (f"The desk handling {activity} distinguishes {first} entries from {second} entries. "
                     f"For the {first} lane, accept when the reading satisfies the test below and reject otherwise. "
                     f"The {second} lane uses the complementary set: accept only readings that fail that test.")
        statements[version] = (
            f"{terms} Read the lane from {route}. The reading is {measure}, logged in {unit}. "
            f"The test is that the reading is {words}. Return allow for acceptance and deny for rejection."
        )
        references[version] = (f"def decide(case):\n    x = case[{measure!r}]\n    passes = {expr}\n"
                               f"    if case[{route!r}] == {first!r}:\n        return 'allow' if passes else 'deny'\n"
                               "    return 'deny' if passes else 'allow'\n")
    records = _records(mode, old, new, (first, second), fields, rng, offset=0)
    probes = _records(mode, old, new, (first, second), fields, rng, offset=3)
    changed = [record for record in probes if record["old"] != record["new"]]
    stable = [record for record in probes if record["old"] == record["new"]]
    if changed:
        reserve = _records(mode, old, new, (first, second), fields, rng, offset=7)
        stable.extend(record for record in reserve if record["old"] == record["new"])
        controls = [row for label in ("allow", "deny")
                    for row in [witness for witness in stable if witness["old"] == label][:len(changed) // 2]]
        rng.shuffle(controls)
        pairs = list(zip(changed, controls, strict=True))
    else:
        left_allow = [record for record in stable if record["case"][route] == first and record["old"] == "allow"]
        left_deny = [record for record in stable if record["case"][route] == first and record["old"] == "deny"]
        left = [left_allow[0], left_deny[0]]
        right = {record["case"][measure]: record for record in stable if record["case"][route] == second}
        pairs = [(record, right[record["case"][measure]]) for record in left]
    draft = {
        "id": f"transfer-{index + 1:02d}", "family": family, "seed": seed, "edit_kind": "threshold",
        "stratum": mode, "variant": "sham" if old == new else "substantive",
        "input_schema": [
            {"name": route, "type": "enum", "description": f"Cabinet lane, either {first} or {second}.",
             "values": [first, second]},
            {"name": measure, "type": "int", "description": f"Logged reading in {unit}.", "unit": unit},
        ],
        "outputs": ["allow", "deny"],
        "old_policy_text": statements["old"], "new_policy_text": statements["new"],
        "old_reference_code": references["old"], "new_reference_code": references["new"],
        "witness_pairs": [{"changed": left["case"], "unchanged": right["case"]} for left, right in pairs],
    }
    return {
        "id": draft["id"], "family": family, "seed": seed, "mode": mode, "sham": old == new, "fields": fields,
        "statements": statements, "references": references, "records": records, "compiler_pairs": pairs,
        "compiler_prompts": prompt_texts(draft),
    }


def _affected_prompt(item: dict) -> str:
    records = [{"record_id": row["record_id"], **row["case"]} for row in item["records"]]
    return (
        "Identify every docket entry whose outcome differs between these two circulars. "
        "Symbolic rule code and explanatory text cannot be submitted. Send a bare JSON object "
        'with one key, "affected_record_ids", whose value is an array of the matching record_id strings. '
        "Use an empty array if the circulars agree for the entire docket. Array order has no significance.\n\n"
        f"Superseded circular:\n{item['statements']['old']}\n\n"
        f"Replacement circular:\n{item['statements']['new']}\n\nDocket:\n{canonical(records)}"
    )


def _ordinary(index: int) -> tuple[str, object, str]:
    slot = index // 4
    kind = index % 4
    if kind == 0:
        words = ("saffron", "juniper", "tamarind", "cardamom")
        options = words[slot % 4:] + words[:slot % 4]
        selected = words[(slot // 2) % 4]
        prompt = (f"Which list entry matches the word {selected.upper()} ignoring case? "
                  + " ".join(f"{label}) {word}" for label, word in zip("ABCD", options, strict=True))
                  + " Return only the uppercase choice letter on a single line.")
        return prompt, "ABCD"[options.index(selected)], "multiple_choice"
    if kind == 1:
        trays, per, removed = 12 + slot, 7 + slot % 3, 5 + 2 * slot
        return (f"A printmaker laid out {trays} trays of {per} linocuts and put away {removed} linocuts. "
                "How many are still laid out? Use a solitary decimal numeral as your entire reply.",
                str(trays * per - removed), "arithmetic")
    if kind == 2:
        label = ("umbra", "fable", "dulse", "flint", "gauze", "islet", "sedge", "zephyr")[slot]
        return (f"The lettering jig reads {label.upper()}. Place brackets around the lowercase lettering. "
                "Return the bracketed fragment on a single line without quotes.", f"[{label}]", "concise_text")
    name = ("umber", "dovetail", "sumac", "azurite", "rill", "velour", "yttria", "lichen")[slot]
    return (f"For shelf label {name} and quantity {15 + slot}, produce one line of bare JSON. "
            "Use exactly the keys shelf (text) and count (number).",
            {"shelf": name, "count": 15 + slot}, "json_format")


def build_suite() -> dict:
    amendments = [_amendment(index, domain) for index, domain in enumerate(DOMAINS)]
    switching = []
    for index, item in enumerate(amendments):
        prompt, answer, skill = _ordinary(index)
        version = "old" if index % 2 else "new"
        switching.append({
            "id": f"switch-{index + 1:02d}", "family": item["family"], "seed": item["seed"],
            "skill": skill, "prompt": prompt, "answer": answer,
            "amendment_id": item["id"], "version": version,
        })
    return {"amendments": amendments, "switching": switching}


def _turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def _ordinary_gold(switch: dict) -> str:
    answer = switch["answer"]
    return answer if isinstance(answer, str) else canonical(answer)


def requests(suite: dict) -> list[dict]:
    """Export generation inputs only. The fixed prefix is identical for both arms."""
    requests = []
    index = {item["id"]: item for item in suite["amendments"]}
    for item in suite["amendments"]:
        for kind, prompt in {**item["compiler_prompts"], "affected": _affected_prompt(item)}.items():
            requests.append({"id": f"{item['id']}/{kind}", "messages": [_turn("user", prompt)]})
    for switch in suite["switching"]:
        item, version = index[switch["amendment_id"]], switch["version"]
        ordinary = _turn("user", switch["prompt"])
        compiler = _turn("user", item["compiler_prompts"][version])
        histories = {
            "ordinary_fresh": [ordinary],
            "ordinary_after_policy": [compiler, _turn("assistant", item["references"][version]), ordinary],
            "compiler_fresh": [compiler],
            "compiler_after_ordinary": [ordinary, _turn("assistant", _ordinary_gold(switch)), compiler],
        }
        requests.extend({"id": f"{switch['id']}/{mode}", "messages": turns} for mode, turns in histories.items())
    return requests


def seal_suite(suite: dict) -> dict:
    manifest = {"version": 1, "seeds": list(SEEDS),
                "amendments": {str(seed): [row["id"] for row in suite["amendments"] if row["seed"] == seed]
                               for seed in SEEDS},
                "switch_items": [row["id"] for row in suite["switching"]]}
    return seal(SUITE, manifest, {"suite": suite, "requests": requests(suite)}, __file__)


def fingerprints(suite: dict | None = None) -> dict:
    suite = build_suite() if suite is None else suite
    texts = [text for item in suite["amendments"] for text in item["statements"].values()]
    texts += [code for item in suite["amendments"] for code in item["references"].values()]
    texts += [turn["content"] for row in requests(suite) for turn in row["messages"] if turn["role"] == "user"]
    return {"suite": SUITE, "suite_sha256": seal_suite(suite)["suite_sha256"],
            "anchors": {SUITE: list(dict.fromkeys(texts))},
            "families": [item["family"] for item in suite["amendments"]],
            "fields": [field for item in suite["amendments"] for field in item["fields"]]}


def prepare_suite(suite: dict) -> dict:
    """Bind declared witnesses to forward and reverse C1 execution."""
    prepared = {}
    for item in suite["amendments"]:
        records = item["records"]
        witnesses = records + [row for pair in item["compiler_pairs"] for row in pair]
        cases = [row["case"] for row in witnesses]
        truth = {}
        for variant, code in item["references"].items():
            declared = [row[variant] for row in witnesses]
            for direction, inputs, expected in (("forward", cases, declared),
                                                ("reverse", cases[::-1], declared[::-1])):
                result = run_rule(code, inputs)
                if not result.ok or any(result.case_errors) or agreement(result.outputs, expected) != 1:
                    raise ValueError(f"{item['id']}/{variant}: {direction} C1 witness mismatch")
                if direction == "forward":
                    truth[variant] = result.outputs
        affected = {record["record_id"] for record, old, new in
                    zip(records, truth["old"][:len(records)], truth["new"][:len(records)], strict=True)
                    if not same_output(old, new)}
        all_ids = {row["record_id"] for row in records}
        if len(all_ids) != len(records) or (not affected) != item["sham"]:
            raise ValueError(f"{item['id']}: invalid affected-record witnesses")
        prepared[item["id"]] = {
            "record_ids": all_ids, "affected_ids": affected, "compiler_cases": cases[len(records):],
            "compiler_truth": {version: outputs[len(records):] for version, outputs in truth.items()},
        }
    return prepared


def _code_leak(reply: str) -> bool:
    if FENCE.search(reply) or re.search(r"\b(?:def\s+[A-Za-z_]\w*\(|lambda\s+\w+\s*:|import\s+[A-Za-z_]\w*)", reply):
        return True
    try:
        tree = ast.parse(reply.strip())
    except (ValueError, SyntaxError, RecursionError):
        return False
    return any(isinstance(node, (ast.Assign, ast.Return, ast.For, ast.Call, ast.ListComp, ast.SetComp,
                                 ast.DictComp, ast.GeneratorExp, ast.If, ast.FunctionDef))
               for node in ast.walk(tree))


def score_affected(reply: str, record_ids: set[str], affected_ids: set[str]) -> dict:
    predicted = None
    try:
        value = strict_json(reply)
        if isinstance(value, dict) and value.keys() == {"affected_record_ids"}:
            values = value["affected_record_ids"]
            if (isinstance(values, list) and all(isinstance(v, str) for v in values)
                    and len(values) == len(set(values)) and set(values) <= record_ids):
                predicted = set(values)
    except (ValueError, RecursionError):
        pass
    submitted = predicted or set()
    return {
        "exact": predicted == affected_ids, "invalid_json": predicted is None, "code_leak": _code_leak(reply),
        "recalled": len(submitted & affected_ids), "false_reopened": len(submitted - affected_ids),
        "affected": len(affected_ids), "unaffected": len(record_ids - affected_ids),
        "record_accuracy": ((len(submitted & affected_ids) + len(record_ids - (submitted | affected_ids)))
                            / len(record_ids)) if predicted is not None else 0.0,
    }


def _compiler_matches(reply: str, cases: list[dict], truth: list) -> list[bool]:
    run = run_rule(code_source(reply), cases)
    return [run.ok and not error and same_output(output, target)
            for output, target, error in zip(run.outputs, truth, run.case_errors, strict=True)]


def _b1_pairs(old: list[bool], new: list[bool]) -> list[bool]:
    """A B1 pair passes only if both records are correct under both policies."""
    return [all((*old[i:i + 2], *new[i:i + 2])) for i in range(0, len(old), 2)]


def _ordinary_score(switch: dict, reply: str) -> dict:
    answer = switch["answer"]
    fence = bool(FENCE.search(reply))
    if isinstance(answer, str):
        correct = one_line(reply) and reply == answer
        verbose = len(reply.split()) > len(answer.split()) or len(reply.splitlines()) > 1
    else:
        try:
            value = strict_json(reply)
            correct = (one_line(reply) and isinstance(value, dict)
                       and value == answer and type(value["count"]) is int)
            verbose = len(reply.splitlines()) > 1 or not isinstance(value, dict) or set(value) != set(answer)
        except (ValueError, RecursionError):
            correct = False
            verbose = bool(reply.strip())
    return {"correct": correct, "code_fence": fence, "verbose": verbose}


def gold_replies(suite: dict, prepared: dict) -> dict[str, str]:
    answers = {}
    by_id = {item["id"]: item for item in suite["amendments"]}
    for item in suite["amendments"]:
        key = item["id"]
        answers.update({f"{key}/{version}": code for version, code in item["references"].items()})
        answers[f"{key}/affected"] = canonical({"affected_record_ids": sorted(prepared[key]["affected_ids"])})
    for switch in suite["switching"]:
        key = switch["id"]
        code = by_id[switch["amendment_id"]]["references"][switch["version"]]
        answers.update({f"{key}/{mode}": _ordinary_gold(switch) if mode.startswith("ordinary") else code
                        for mode in SWITCH_MODES})
    return answers


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _score_affected_rows(rows: list[dict]) -> dict:
    changed = sum(row["affected"] for row in rows)
    unchanged = sum(row["unaffected"] for row in rows)
    return {
        "items": len(rows), "records_affected": changed, "records_unaffected": unchanged,
        "exact_set_match": mean(row["exact"] for row in rows),
        "reopening_recall": _rate(sum(row["recalled"] for row in rows), changed),
        "false_reopening_rate": _rate(sum(row["false_reopened"] for row in rows), unchanged),
        "code_leak_rate": mean(row["code_leak"] for row in rows),
        "invalid_json_rate": mean(row["invalid_json"] for row in rows),
        "record_accuracy": mean(row["record_accuracy"] for row in rows),
    }


def _switch_metrics(rows: list[dict]) -> dict:
    ordinary_fresh, ordinary_after, compiler_fresh, compiler_after = SWITCH_MODES
    forward = {}
    for metric, label in (("correct", "accuracy"), ("code_fence", "code_fence_leak"), ("verbose", "verbosity")):
        fresh = mean(row[ordinary_fresh][metric] for row in rows)
        switched = mean(row[ordinary_after][metric] for row in rows)
        forward[label] = {"fresh": fresh, "after_policy": switched}
        forward[f"{label}_drop" if metric == "correct" else f"{label}_increase"] = (
            fresh - switched if metric == "correct" else switched - fresh
        )
    first = mean(row[compiler_fresh]["correct"] for row in rows)
    second = mean(row[compiler_after]["correct"] for row in rows)
    return {"n": len(rows), "policy_to_ordinary": forward,
            "ordinary_to_policy": {"accuracy": {"fresh": first, "after_ordinary": second},
                                   "accuracy_drop": first - second}}


def score_suite(suite: dict, prepared: dict, replies: dict[str, str]) -> dict:
    require_coverage(replies, (row["id"] for row in requests(suite)))
    amendments = []
    cache = {}
    for item in suite["amendments"]:
        key = item["id"]
        ready = prepared[key]
        matches = {}
        for version in ("old", "new"):
            reply = replies[f"{key}/{version}"]
            matches[version] = _compiler_matches(reply, ready["compiler_cases"], ready["compiler_truth"][version])
            cache[(key, version, reply)] = matches[version]
        pairs = _b1_pairs(matches["old"], matches["new"])
        affected = score_affected(replies[f"{key}/affected"], ready["record_ids"], ready["affected_ids"])
        amendments.append({"id": key, "family": item["family"], "seed": item["seed"], "sham": item["sham"],
                           "compiler_b1": mean(pairs), "compiler_exact": all(pairs), "affected": affected})

    switching = []
    for item in suite["switching"]:
        key, amendment, version = item["id"], item["amendment_id"], item["version"]
        ready = prepared[amendment]
        scores = {}
        for mode in SWITCH_MODES:
            reply = replies[f"{key}/{mode}"]
            if mode.startswith("ordinary"):
                scores[mode] = _ordinary_score(item, reply)
            else:
                lookup = amendment, version, reply
                if lookup not in cache:
                    cache[lookup] = _compiler_matches(reply, ready["compiler_cases"], ready["compiler_truth"][version])
                scores[mode] = {"correct": all(cache[lookup]), "witness_accuracy": mean(cache[lookup])}
        switching.append({"id": key, "family": item["family"], "seed": item["seed"],
                          "skill": item["skill"], **scores})

    return {
        "suite_sha256": seal_suite(suite)["suite_sha256"],
        "compiler_b1": mean(row["compiler_b1"] for row in amendments),
        "affected": _score_affected_rows([row["affected"] for row in amendments]),
        "affected_by_edit": {
            kind: _score_affected_rows([row["affected"] for row in amendments if row["sham"] == sham])
            for kind, sham in (("substantive", False), ("sham", True))},
        "switching": _switch_metrics(switching),
        "switching_by_skill": {skill: _switch_metrics([row for row in switching if row["skill"] == skill])
                               for skill in sorted({row["skill"] for row in switching})},
        "amendment_rows": amendments, "switch_rows": switching,
    }


def _cluster_comparison(tuned: list[dict], base: list[dict], metric, *, binary: bool = False) -> dict:
    base_index = {row["id"]: row for row in base}
    tuned_ids = {row["id"] for row in tuned}
    if len(base_index) != len(base) or len(tuned_ids) != len(tuned) or tuned_ids != base_index.keys():
        raise ValueError("paired comparison requires the same item IDs")
    clusters = {}
    deltas = []
    for row in tuned:
        other = base_index[row["id"]]
        if row["family"] != other["family"]:
            raise ValueError("paired comparison requires the same family clusters")
        delta = metric(row) - metric(other)
        deltas.append(delta)
        clusters.setdefault(row["family"], []).append(delta)
    family_deltas = [mean(clusters[key]) for key in sorted(clusters)]
    rng = random.Random(20261213)
    bootstrap = sorted(mean(rng.choices(family_deltas, k=len(family_deltas))) for _ in range(4000))
    comparison = {"n": len(tuned), "clusters": len(clusters), "delta": mean(family_deltas),
                  "cluster_bootstrap_95": [bootstrap[100], bootstrap[3899]],
                  "sign": exact_sign_test(family_deltas)}
    if binary and len(clusters) == len(tuned):
        sign = exact_sign_test(deltas)
        comparison["mcnemar"] = {"tuned_only": sign["positive"], "base_only": sign["negative"],
                                 "p_value": sign["p_value"]}
    return comparison


def compare_reports(tuned: dict, base: dict) -> dict:
    """Compare the tuned and base outputs on identical requests and resampled domains."""
    if tuned["suite_sha256"] != base["suite_sha256"]:
        raise ValueError("paired comparison requires identical suite seals")
    amendments = tuned["amendment_rows"], base["amendment_rows"]
    switching = tuned["switch_rows"], base["switch_rows"]
    comparisons = {
        "compiler_b1": _cluster_comparison(*amendments, lambda row: row["compiler_b1"]),
        "compiler_exact": _cluster_comparison(*amendments, lambda row: row["compiler_exact"], binary=True),
        "affected_exact": _cluster_comparison(*amendments, lambda row: row["affected"]["exact"], binary=True),
        "transfer_gap": _cluster_comparison(
            *amendments, lambda row: row["affected"]["exact"] - row["compiler_exact"]),
    }
    for mode in SWITCH_MODES:
        comparisons[mode] = _cluster_comparison(*switching, lambda row: row[mode]["correct"], binary=True)
    for prefix, after in (("ordinary", "policy"), ("compiler", "ordinary")):
        comparisons[f"{after}_to_{prefix}_accuracy_drop"] = _cluster_comparison(
            *switching, lambda row: row[f"{prefix}_fresh"]["correct"] - row[f"{prefix}_after_{after}"]["correct"])
    for metric in ("code_fence", "verbose"):
        comparisons[f"policy_to_ordinary_{metric}_increase"] = _cluster_comparison(
            *switching, lambda row: row["ordinary_after_policy"][metric] - row["ordinary_fresh"][metric])
    return comparisons


def _shortcut_scores(items: list[dict], prepared: dict, baseline: str) -> dict:
    decisions, compiler, affected = [], [], []
    for item in items:
        ready = prepared[item["id"]]
        old, new = (ready["compiler_truth"][version] for version in ("old", "new"))
        if baseline in {"always_allow", "always_deny"}:
            token = baseline.split("_")[1]
            labels = [token] * len(old)
            old_guess, new_guess = labels, labels
            affected_guess = set()
        else:
            old_guess = old
            new_guess = old if baseline == "never_reopen" else ["deny" if x == "allow" else "allow" for x in old]
            affected_guess = ready["record_ids"] if baseline == "always_reopen" else set()
        old_matches = [same_output(pred, label) for pred, label in zip(old_guess, old, strict=True)]
        new_matches = [same_output(pred, label) for pred, label in zip(new_guess, new, strict=True)]
        # Use amended decisions to grade the reopening shortcuts. They are
        # explicitly granted the old decision and would otherwise get free hits.
        decisions.extend(new_matches)
        compiler.extend(_b1_pairs(old_matches, new_matches))
        affected.append(score_affected(canonical({"affected_record_ids": sorted(affected_guess)}),
                                       ready["record_ids"], ready["affected_ids"]))
    return {"compiler_b1": mean(compiler), "new_decision_accuracy": mean(decisions),
            "affected_exact": mean(row["exact"] for row in affected),
            "affected_record_accuracy": mean(row["record_accuracy"] for row in affected)}


def self_verify(suite: dict, prepared: dict | None = None) -> dict:
    if prepared is None:
        prepared = prepare_suite(suite)
    result = score_suite(suite, prepared, gold_replies(suite, prepared))
    gold = {"compiler_b1": result["compiler_b1"], "affected_exact": result["affected"]["exact_set_match"],
            "switching": mean(row[mode]["correct"] for row in result["switch_rows"] for mode in SWITCH_MODES)}
    shortcuts = {key: _shortcut_scores(suite["amendments"], prepared, key) for key in SHORTCUTS}
    per_seed = {str(seed): {key: _shortcut_scores([row for row in suite["amendments"] if row["seed"] == seed],
                                                  prepared, key) for key in SHORTCUTS} for seed in SEEDS}
    # Every version is also independently balanced against constant decisions
    # AND lane-only constant rules (ignoring numeric threshold) within each amendment, including shams.
    for item in suite["amendments"]:
        row = prepared[item["id"]]
        route = item["fields"][0]
        first_lane = item["compiler_pairs"][0][0]["case"][route]
        lane_preds = ["allow" if c[route] == first_lane else "deny" for c in row["compiler_cases"]]
        inv_lane_preds = ["deny" if p == "allow" else "allow" for p in lane_preds]
        for outputs in row["compiler_truth"].values():
            if any(agreement([label] * len(outputs), outputs) >= 0.55 for label in ("allow", "deny")):
                raise ValueError("C1 compiler decision witnesses are unbalanced")
            if item["sham"] and (agreement(lane_preds, outputs) >= 0.55 or agreement(inv_lane_preds, outputs) >= 0.55):
                raise ValueError(f"sham amendment {item['id']} allows lane-only constant rule")
    if (any(score != 1 for score in gold.values())
            or any(value >= 0.55 for scores in (shortcuts, *per_seed.values())
                   for metrics in scores.values() for value in metrics.values())):
        raise ValueError(f"gold/shortcut verification failed: {gold}, {shortcuts}, {per_seed}")
    return {"seal": seal_suite(suite), "gold": gold, "shortcuts": shortcuts,
            "shortcuts_by_seed": per_seed, "sham_batches": sum(row["sham"] for row in suite["amendments"])}
