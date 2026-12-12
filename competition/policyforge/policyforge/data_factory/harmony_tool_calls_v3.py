"""M1-3 Harmony-native positive tool-call SMPO anchor pack (96 pairs, 6 novel domains).

Addresses token-0 Harmony channel collapse (`80/80 <|channel|>final` in M1-1 and M1-2)
by providing 96 brand-new positive tool-call preference pairs across 6 novel domains
strictly disjoint from `tool_use_retention_v1`, `tool_retention_anchors.py`,
`clarify_anchors_v3.py`, and all 22 canonical evaluation suites:
  - `apiary` (hive inspections, honey super extractions, mite drench schedules)
  - `foundry` (crucible heats, burnout kiln ramps, sand flask clamping)
  - `mariculture` (kelp longline seeding, oyster tumbling, salinity buoy calibration)
  - `luthier` (soundboard voicing, neck resets, varnish coats)
  - `seismology` (borehole geophones, tremor swarm flags, tiltmeter zeroing)
  - `viticulture` (brix sampling, bladder press cycles, barrel sulfite dosing)

Category balance (96 total):
  - 32 `single_tool_extraction`
  - 32 `strict_schema_validation`
  - 32 `competing_tools_disambiguation`

Rejected failure-mode balance (96 total, matching M1-2's exact empirical error taxonomy):
  - 32 `final_prose_refusal`: channel-collapsed `<|channel|>final` prose refusal / hallucinated answer
  - 32 `final_json_dump`: channel-collapsed `<|channel|>final` JSON dump (16 bare arg dicts + 16
    `{"name": ..., "arguments": ...}` payloads with schema violation so 0/32 pass `score_item`)
  - 32 `wrong_tool_or_schema`: native Harmony tool call with wrong competing tool, invalid enum,
    wrong argument type, or missing required argument (0/32 pass `score_item`)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from policyforge.eval.report_benchmarks import STRICT_SUITES
from policyforge.eval.tool_use import ToolUseItem, parse_tool_calls, score_item

from .sources import EVAL_SPLITS, FRESH_ECFR_SUITES, Firewall, check_firewall, json_text

GENERATOR_ID = "procedural:policyforge-harmony-tool-calls-v3"
MUSE_ATEM_GENERATOR_ID = "procedural:policyforge-muse-atem-tool-calls-v3"
DEFAULT_SEED = 509
CATEGORIES: tuple[str, ...] = (
    "single_tool_extraction",
    "strict_schema_validation",
    "competing_tools_disambiguation",
)
REJECTED_MODES: tuple[str, ...] = (
    "final_prose_refusal",
    "final_json_dump",
    "wrong_tool_or_schema",
)
MUSE_REJECTED_MODES: tuple[str, ...] = (
    "to_user_prose_refusal",
    "to_user_atem_leak",
    "wrong_tool_or_schema",
)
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


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _prop(kind: str, description: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"type": kind, "description": description}
    out.update(extra)
    return out


# ── 6 novel domains (18 tools), 100% disjoint from tool_use_retention_v1, H-021, clarify_anchors_v3 ──

# 1. Apiary
_APIARY_INSPECT = _fn(
    "record_hive_inspection",
    "Log a colony brood and queen inspection for an apiary hive.",
    {
        "hive_serial": _prop("string", "Unique hive serial code"),
        "yard_parcel": _prop("string", "Bee yard parcel identifier"),
        "brood_frames": _prop("integer", "Number of active brood frames", minimum=1, maximum=20),
        "queen_sighted": _prop("boolean", "Whether the marked queen was observed"),
        "temperament": _prop("string", "Colony temperament rating", enum=["calm", "alert", "defensive"]),
    },
    ["hive_serial", "yard_parcel", "brood_frames", "queen_sighted", "temperament"],
)
_APIARY_EXTRACT = _fn(
    "extract_honey_supers",
    "Schedule honey super frame extraction and moisture logging for a hive.",
    {
        "hive_serial": _prop("string", "Unique hive serial code"),
        "super_boxes": _prop("integer", "Count of honey supers pulled", minimum=1, maximum=8),
        "moisture_pct": _prop("number", "Refractometer honey moisture percentage", minimum=12.0, maximum=24.0),
        "floral_source": _prop("string", "Dominant nectar flora", enum=["clover", "buckwheat", "orange_blossom", "wildflower"]),
        "filter_raw": _prop("boolean", "Leave honey coarsely strained rather than micro-filtered"),
    },
    ["hive_serial", "super_boxes", "moisture_pct", "floral_source"],
)
_APIARY_DRENCH = _fn(
    "schedule_mite_drench",
    "Queue a varroa mite treatment cycle for an entire bee yard parcel.",
    {
        "yard_parcel": _prop("string", "Bee yard parcel identifier"),
        "treatment_agent": _prop("string", "Acaricide active agent", enum=["oxalic", "formic", "thymol"]),
        "dose_ml": _prop("number", "Applied dose per hive in milliliters", minimum=1.0, maximum=100.0),
        "recheck_days": _prop("integer", "Days until follow-up alcohol wash", minimum=3, maximum=30),
    },
    ["yard_parcel", "treatment_agent", "dose_ml", "recheck_days"],
)

# 2. Foundry
_FOUNDRY_POUR = _fn(
    "pour_crucible_heat",
    "Authorize a molten metal crucible pour for a casting heat lot.",
    {
        "heat_lot": _prop("string", "Foundry heat lot code"),
        "alloy_grade": _prop("string", "Cast alloy specification", enum=["silicon_bronze", "manganese_bronze", "ductile_iron", "aluminum_356"]),
        "pour_temp_c": _prop("integer", "Target tapping temperature in Celsius", minimum=600, maximum=1550),
        "charge_kg": _prop("number", "Total furnace charge mass in kilograms", minimum=5.0, maximum=500.0),
        "degas_argon": _prop("boolean", "Purge melt with argon lance before pouring"),
    },
    ["heat_lot", "alloy_grade", "pour_temp_c", "charge_kg"],
)
_FOUNDRY_BURNOUT = _fn(
    "program_burnout_kiln",
    "Load a multi-stage wax burnout schedule for an investment casting flask.",
    {
        "flask_code": _prop("string", "Investment flask identifier"),
        "ramp_steps": _prop("array", "Ordered ramp stage labels", items={"type": "string"}, minItems=1),
        "peak_temp_c": _prop("integer", "Peak soak temperature in Celsius", minimum=500, maximum=900),
        "hold_hours": _prop("number", "Peak soak duration in hours", minimum=1.0, maximum=24.0),
        "vent_open": _prop("boolean", "Keep top exhaust damper open during ramp"),
    },
    ["flask_code", "ramp_steps", "peak_temp_c", "hold_hours"],
)
_FOUNDRY_CLAMP = _fn(
    "clamp_sand_flask",
    "Register cope-and-drag sand mold clamping before metal pour.",
    {
        "flask_code": _prop("string", "Sand mold flask identifier"),
        "binder_resin": _prop("string", "No-bake sand binder chemistry", enum=["furan", "alkyd", "sodium_silicate"]),
        "riser_count": _prop("integer", "Number of exothermic risers cut", minimum=1, maximum=12),
        "chill_inserts": _prop("boolean", "Whether graphite chill blocks are embedded"),
    },
    ["flask_code", "binder_resin", "riser_count", "chill_inserts"],
)

# 3. Mariculture
_MARI_KELP = _fn(
    "seed_kelp_longline",
    "Log marine kelp twine seeding along an offshore aquaculture longline.",
    {
        "lease_tract": _prop("string", "Offshore aquaculture lease tract code"),
        "line_number": _prop("integer", "Longline index number", minimum=1, maximum=200),
        "species_cultivar": _prop("string", "Kelp cultivar name", enum=["sugar_kelp", "winged_kelp", "bull_kelp"]),
        "spool_meters": _prop("number", "Seeded twine length in meters", minimum=10.0, maximum=500.0),
        "sinker_attached": _prop("boolean", "Whether dropper weights are clipped"),
    },
    ["lease_tract", "line_number", "species_cultivar", "spool_meters"],
)
_MARI_OYSTER = _fn(
    "log_oyster_tumble",
    "Record mechanical grading and tumbling for an oyster cage cluster.",
    {
        "cage_cluster": _prop("string", "Floating oyster cage cluster ID"),
        "mesh_mm": _prop("integer", "Sorter drum mesh aperture in millimeters", minimum=4, maximum=25),
        "shell_count": _prop("integer", "Estimated graded oyster count", minimum=50, maximum=5000),
        "grade_tier": _prop("string", "Market size grade", enum=["petite", "cocktail", "select", "jumbo"]),
        "rinse_brine": _prop("boolean", "Run chilled seawater brine wash"),
    },
    ["cage_cluster", "mesh_mm", "shell_count", "grade_tier"],
)
_MARI_BUOY = _fn(
    "calibrate_salinity_buoy",
    "Schedule conductivity and dissolved-oxygen calibration on a farm buoy.",
    {
        "buoy_beacon": _prop("string", "Telemetry buoy beacon serial"),
        "depth_meters": _prop("number", "Sensor sonde mooring depth in meters", minimum=0.5, maximum=40.0),
        "sensor_probes": _prop("array", "Probe channel codes to calibrate", items={"type": "string"}, minItems=1),
        "auto_drift_zero": _prop("boolean", "Apply automatic zero-offset correction"),
    },
    ["buoy_beacon", "depth_meters", "sensor_probes", "auto_drift_zero"],
)

# 4. Luthier
_LUTHIER_VOICE = _fn(
    "voice_soundboard_plate",
    "Record acoustic tap-tone voicing measurements on an instrument top plate.",
    {
        "instrument_bench_id": _prop("string", "Workshop build bench serial"),
        "tonewood_cut": _prop("string", "Soundboard wood species", enum=["sitka_spruce", "adirondack_spruce", "western_red_cedar", "engelmann_spruce"]),
        "tap_hz": _prop("number", "Primary monopole tap resonance in Hz", minimum=120.0, maximum=320.0),
        "brace_scalloped": _prop("boolean", "Whether X-braces were scalloped"),
    },
    ["instrument_bench_id", "tonewood_cut", "tap_hz", "brace_scalloped"],
)
_LUTHIER_NECK = _fn(
    "schedule_neck_reset",
    "Log a steamed neck joint removal and angle reset on the luthier bench.",
    {
        "instrument_bench_id": _prop("string", "Workshop build bench serial"),
        "joint_style": _prop("string", "Neck-to-body joinery type", enum=["dovetail", "mortise_tenon", "spanish_heel"]),
        "shim_mm": _prop("number", "Maple dovetail cheek shim thickness in mm", minimum=0.1, maximum=5.0),
        "steam_cycles": _prop("integer", "Count of steam needle release cycles", minimum=1, maximum=6),
        "hide_glue_warm": _prop("boolean", "Re-seat joint with hot 192g hide glue"),
    },
    ["instrument_bench_id", "joint_style", "shim_mm", "steam_cycles"],
)
_LUTHIER_VARNISH = _fn(
    "apply_varnish_coat",
    "Record an acoustic varnish coat application and UV curing session.",
    {
        "instrument_bench_id": _prop("string", "Workshop build bench serial"),
        "resin_blend": _prop("string", "Varnish resin formulation", enum=["amber_oil", "spirit_copal", "french_shellac"]),
        "coat_index": _prop("integer", "Sequential varnish coat number", minimum=1, maximum=18),
        "uv_cure_hours": _prop("number", "UV cabinet cure duration in hours", minimum=0.5, maximum=48.0),
        "pumice_rubbed": _prop("boolean", "Wet-rubbed with fine pumice before coat"),
    },
    ["instrument_bench_id", "resin_blend", "coat_index", "uv_cure_hours"],
)

# 5. Seismology
_SEISMO_GEOPHONE = _fn(
    "deploy_borehole_geophone",
    "Register installation parameters for a triaxial borehole geophone sonde.",
    {
        "station_grid_id": _prop("string", "Seismic network station code"),
        "borehole_depth_m": _prop("integer", "Cased borehole clamping depth in meters", minimum=10, maximum=600),
        "sample_hz": _prop("integer", "Digitizer sampling rate in Hz", minimum=50, maximum=1000),
        "axes_active": _prop("array", "Enabled component channels", items={"type": "string"}, minItems=1),
        "gps_disciplined": _prop("boolean", "Lock digitizer clock to GPS PPS"),
    },
    ["station_grid_id", "borehole_depth_m", "sample_hz", "axes_active"],
)
_SEISMO_TREMOR = _fn(
    "flag_tremor_swarm",
    "Classify and flag a volcanic or tectonic tremor swarm event in the catalog.",
    {
        "network_sector": _prop("string", "Volcano observatory sector code"),
        "peak_magnitude": _prop("number", "Local peak magnitude ML", minimum=0.5, maximum=7.5),
        "focal_depth_km": _prop("number", "Estimated hypocenter depth in kilometers", minimum=0.5, maximum=100.0),
        "wave_class": _prop("string", "Waveform classification", enum=["volcano_tectonic", "long_period", "hybrid", "harmonic"]),
        "alert_observatory": _prop("boolean", "Page on-call duty seismologist"),
    },
    ["network_sector", "peak_magnitude", "focal_depth_km", "wave_class"],
)
_SEISMO_TILT = _fn(
    "zero_tiltmeter_baseline",
    "Reset electronic bubble drift baseline on a borehole tiltmeter.",
    {
        "station_grid_id": _prop("string", "Seismic network station code"),
        "axis_pair": _prop("string", "Tiltmeter orthogonal axis pair", enum=["north_east", "radial_tangential"]),
        "drift_urad": _prop("number", "Measured baseline drift in microradians", minimum=-500.0, maximum=500.0),
        "lock_telemetry": _prop("boolean", "Freeze live alert triggers during zeroing"),
    },
    ["station_grid_id", "axis_pair", "drift_urad", "lock_telemetry"],
)

# 6. Viticulture
_VITI_BRIX = _fn(
    "record_brix_sample",
    "Log vineyard harvest maturity refractometer and acidity assay.",
    {
        "vineyard_block": _prop("string", "Vineyard parcel block code"),
        "varietal_clone": _prop("string", "Grapevine clonal selection", enum=["pinot_noir_777", "riesling_239", "syrah_470", "chardonnay_95"]),
        "brix_deg": _prop("number", "Measured soluble solids in degrees Brix", minimum=12.0, maximum=30.0),
        "ph_reading": _prop("number", "Must pH reading", minimum=2.8, maximum=4.2),
        "berry_clusters": _prop("integer", "Number of sampled clusters", minimum=10, maximum=200),
    },
    ["vineyard_block", "varietal_clone", "brix_deg", "ph_reading", "berry_clusters"],
)
_VITI_PRESS = _fn(
    "program_bladder_press",
    "Configure pneumatic membrane press stages for a crushed fruit lot.",
    {
        "press_vessel": _prop("string", "Cellar pneumatic press vessel ID"),
        "max_bar": _prop("number", "Maximum membrane inflation pressure in bar", minimum=0.2, maximum=2.5),
        "press_stages": _prop("array", "Named pressure ramp stages", items={"type": "string"}, minItems=1),
        "whole_cluster": _prop("boolean", "Load uncrushed whole grape clusters"),
        "nitrogen_blanket": _prop("boolean", "Inert press drum with nitrogen gas"),
    },
    ["press_vessel", "max_bar", "press_stages", "whole_cluster"],
)
_VITI_SULFITE = _fn(
    "dose_barrel_sulfite",
    "Record potassium metabisulfite dosing and lees stirring for a wine cask lot.",
    {
        "cask_lot": _prop("string", "Cellar barrel lot code"),
        "free_so2_ppm": _prop("integer", "Pre-addition free SO2 reading in ppm", minimum=5, maximum=80),
        "addition_grams": _prop("number", "Metabisulfite addition in grams", minimum=0.5, maximum=50.0),
        "oak_origin": _prop("string", "Cooperage oak forest origin", enum=["french_allier", "american_ozark", "slavonian"]),
        "stir_lees": _prop("boolean", "Perform batonnage lees stirring after dosing"),
    },
    ["cask_lot", "free_so2_ppm", "addition_grams", "oak_origin"],
)


DOMAIN_TOOLS: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {
    "apiary": (_APIARY_INSPECT, _APIARY_EXTRACT, _APIARY_DRENCH),
    "foundry": (_FOUNDRY_POUR, _FOUNDRY_BURNOUT, _FOUNDRY_CLAMP),
    "mariculture": (_MARI_KELP, _MARI_OYSTER, _MARI_BUOY),
    "luthier": (_LUTHIER_VOICE, _LUTHIER_NECK, _LUTHIER_VARNISH),
    "seismology": (_SEISMO_GEOPHONE, _SEISMO_TREMOR, _SEISMO_TILT),
    "viticulture": (_VITI_BRIX, _VITI_PRESS, _VITI_SULFITE),
}


@dataclass(frozen=True)
class _CaseSpec:
    domain: str
    category: str
    rejected_mode: str
    item: ToolUseItem
    bad_tool_name: str | None = None
    bad_tool_args: dict[str, Any] | None = None


def _native_harmony_call(name: str, args: dict[str, Any]) -> str:
    return f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{json_text(args)}<|call|>"


def _make_domain_case(
    domain: str,
    tool_idx: int,
    variant: int,
    rng: random.Random,
) -> tuple[str, str, dict[str, Any], str, dict[str, Any], dict[str, Any]]:
    """Return (prompt, tool_name, valid_args, wrong_tool_name, wrong_tool_args, invalid_schema_args)."""
    n1 = rng.randint(100, 999)
    n2 = rng.randint(10, 89)
    flag_a = bool(variant % 2 == 0)
    flag_b = bool((variant // 2) % 2 == 1)

    if domain == "apiary":
        hive = f"HIV-{n1}"
        yard = f"YRD-{n2}"
        if tool_idx == 0:
            frames = rng.randint(4, 16)
            temp = ("calm", "alert", "defensive")[variant % 3]
            args = {"hive_serial": hive, "yard_parcel": yard, "brood_frames": frames, "queen_sighted": flag_a, "temperament": temp}
            qtxt = "the marked queen was sighted" if flag_a else "the queen was not sighted"
            prompts = (
                f"Record a hive inspection for {hive} in bee yard parcel {yard}: {frames} brood frames, {qtxt}, temperament {temp}.",
                f"Log inspection details on hive {hive} at parcel {yard} — {frames} active brood frames, temperament is {temp}, and {qtxt}.",
            )
            bad_schema = {**args, "temperament": "hyperactive"}
            wrong_name, wrong_args = "extract_honey_supers", {"hive_serial": hive, "super_boxes": 2, "moisture_pct": 17.5, "floral_source": "clover"}
            return prompts[variant % 2], "record_hive_inspection", args, wrong_name, wrong_args, bad_schema
        if tool_idx == 1:
            boxes = rng.randint(1, 6)
            moist = round(rng.uniform(15.2, 19.8), 1)
            flora = ("clover", "buckwheat", "orange_blossom", "wildflower")[variant % 4]
            args = {"hive_serial": hive, "super_boxes": boxes, "moisture_pct": moist, "floral_source": flora, "filter_raw": flag_a}
            ftxt = "coarsely strained raw" if flag_a else "micro-filtered (filter_raw false)"
            prompts = (
                f"Schedule honey super extraction for hive {hive}: pull {boxes} super boxes of {flora} honey at {moist}% moisture, keeping it {ftxt}.",
                f"Extract {boxes} honey supers from {hive} ({flora} nectar, {moist} percent moisture, {ftxt}).",
            )
            bad_schema = {"hive_serial": hive, "super_boxes": str(boxes), "moisture_pct": moist, "floral_source": flora}
            wrong_name, wrong_args = "schedule_mite_drench", {"yard_parcel": yard, "treatment_agent": "oxalic", "dose_ml": 15.0, "recheck_days": 14}
            return prompts[variant % 2], "extract_honey_supers", args, wrong_name, wrong_args, bad_schema
        agent = ("oxalic", "formic", "thymol")[variant % 3]
        dose = round(rng.uniform(12.0, 55.0), 1)
        days = rng.randint(7, 21)
        args = {"yard_parcel": yard, "treatment_agent": agent, "dose_ml": dose, "recheck_days": days}
        prompts = (
            f"Queue a varroa mite drench for yard parcel {yard} using {agent} at {dose} ml per hive, recheck in {days} days.",
            f"Schedule {agent} mite treatment on bee yard {yard}: dose {dose} mL, follow-up alcohol wash in {days} days.",
        )
        bad_schema = {"yard_parcel": yard, "treatment_agent": "amitraz", "dose_ml": dose, "recheck_days": days}
        wrong_name, wrong_args = "record_hive_inspection", {"hive_serial": hive, "yard_parcel": yard, "brood_frames": 8, "queen_sighted": True, "temperament": "calm"}
        return prompts[variant % 2], "schedule_mite_drench", args, wrong_name, wrong_args, bad_schema

    if domain == "foundry":
        heat = f"HT-{n1}"
        flask = f"FLK-{n2}"
        if tool_idx == 0:
            alloy = ("silicon_bronze", "manganese_bronze", "ductile_iron", "aluminum_356")[variant % 4]
            temp = rng.randint(720, 1420)
            mass = round(rng.uniform(25.0, 280.0), 1)
            args = {"heat_lot": heat, "alloy_grade": alloy, "pour_temp_c": temp, "charge_kg": mass, "degas_argon": flag_a}
            atxt = "with argon degassing enabled" if flag_a else "without argon degassing"
            prompts = (
                f"Authorize crucible heat {heat} pouring {mass} kg of {alloy} at {temp} C {atxt}.",
                f"Pour crucible heat lot {heat}: alloy {alloy}, charge {mass} kg, tap temperature {temp} Celsius, {atxt}.",
            )
            bad_schema = {**args, "alloy_grade": "brass_c360"}
            wrong_name, wrong_args = "clamp_sand_flask", {"flask_code": flask, "binder_resin": "furan", "riser_count": 3, "chill_inserts": False}
            return prompts[variant % 2], "pour_crucible_heat", args, wrong_name, wrong_args, bad_schema
        if tool_idx == 1:
            stages = (["dewax_150", "ramp_450", "soak_730"], ["steam_120", "hold_370", "peak_700"])[variant % 2]
            peak = rng.randint(650, 790)
            hrs = round(rng.uniform(3.0, 12.0), 1)
            args = {"flask_code": flask, "ramp_steps": stages, "peak_temp_c": peak, "hold_hours": hrs, "vent_open": flag_a}
            vtxt = "with the exhaust vent open" if flag_a else "with the exhaust vent closed"
            prompts = (
                f"Program burnout kiln for flask {flask} using ramp steps {', '.join(stages)}, peak {peak} C held for {hrs} hours, {vtxt}.",
                f"Load wax burnout schedule on investment flask {flask}: stages {', '.join(stages)}, peak temp {peak} C, soak {hrs} hours, {vtxt}.",
            )
            bad_schema = {"flask_code": flask, "ramp_steps": stages, "peak_temp_c": str(peak), "hold_hours": hrs}
            wrong_name, wrong_args = "pour_crucible_heat", {"heat_lot": heat, "alloy_grade": "silicon_bronze", "pour_temp_c": 1120, "charge_kg": 40.0}
            return prompts[variant % 2], "program_burnout_kiln", args, wrong_name, wrong_args, bad_schema
        resin = ("furan", "alkyd", "sodium_silicate")[variant % 3]
        risers = rng.randint(2, 8)
        args = {"flask_code": flask, "binder_resin": resin, "riser_count": risers, "chill_inserts": flag_a}
        ctxt = "with graphite chill inserts embedded" if flag_a else "with no chill inserts"
        prompts = (
            f"Clamp sand mold flask {flask} bound with {resin}, {risers} exothermic risers, {ctxt}.",
            f"Register sand flask clamping for {flask}: {resin} binder, {risers} risers, {ctxt}.",
        )
        bad_schema = {**args, "binder_resin": "epoxy_green"}
        wrong_name, wrong_args = "program_burnout_kiln", {"flask_code": flask, "ramp_steps": ["dewax_150"], "peak_temp_c": 700, "hold_hours": 4.0}
        return prompts[variant % 2], "clamp_sand_flask", args, wrong_name, wrong_args, bad_schema

    if domain == "mariculture":
        tract = f"TRC-{n1}"
        cage = f"CG-{n2}"
        buoy = f"BY-{n1}"
        if tool_idx == 0:
            line = rng.randint(2, 95)
            cult = ("sugar_kelp", "winged_kelp", "bull_kelp")[variant % 3]
            meters = round(rng.uniform(45.0, 260.0), 1)
            args = {"lease_tract": tract, "line_number": line, "species_cultivar": cult, "spool_meters": meters, "sinker_attached": flag_a}
            stxt = "with sinker weights attached" if flag_a else "without sinker weights attached"
            prompts = (
                f"Log seeding of {meters} meters of {cult} twine on longline {line} in lease tract {tract}, {stxt}.",
                f"Seed kelp longline {line} at tract {tract}: cultivar {cult}, spool length {meters} m, {stxt}.",
            )
            bad_schema = {**args, "species_cultivar": "sea_lettuce"}
            wrong_name, wrong_args = "log_oyster_tumble", {"cage_cluster": cage, "mesh_mm": 12, "shell_count": 600, "grade_tier": "select"}
            return prompts[variant % 2], "seed_kelp_longline", args, wrong_name, wrong_args, bad_schema
        if tool_idx == 1:
            mesh = rng.randint(6, 20)
            shells = rng.randint(200, 2400)
            tier = ("petite", "cocktail", "select", "jumbo")[variant % 4]
            args = {"cage_cluster": cage, "mesh_mm": mesh, "shell_count": shells, "grade_tier": tier, "rinse_brine": flag_a}
            rtxt = "including chilled brine rinse" if flag_a else "skipping brine rinse"
            prompts = (
                f"Log oyster tumble for cage cluster {cage}: {mesh} mm mesh, {shells} shells graded {tier}, {rtxt}.",
                f"Record mechanical oyster grading on cluster {cage} — {shells} {tier}-grade shells over {mesh} mm drum mesh, {rtxt}.",
            )
            bad_schema = {"cage_cluster": cage, "mesh_mm": mesh, "shell_count": str(shells), "grade_tier": tier}
            wrong_name, wrong_args = "calibrate_salinity_buoy", {"buoy_beacon": buoy, "depth_meters": 6.5, "sensor_probes": ["cond_a"], "auto_drift_zero": True}
            return prompts[variant % 2], "log_oyster_tumble", args, wrong_name, wrong_args, bad_schema
        depth = round(rng.uniform(2.5, 22.0), 1)
        probes = (["cond_a", "do_opt1"], ["cond_b", "temp_pt", "do_opt2"])[variant % 2]
        args = {"buoy_beacon": buoy, "depth_meters": depth, "sensor_probes": probes, "auto_drift_zero": flag_a}
        ztxt = "enable auto drift zeroing" if flag_a else "disable auto drift zeroing"
        prompts = (
            f"Calibrate salinity buoy {buoy} moored at {depth} meters depth for probes {', '.join(probes)}; {ztxt}.",
            f"Run probe calibration on beacon {buoy} ({depth} m depth, channels {', '.join(probes)}, {ztxt}).",
        )
        bad_schema = {"buoy_beacon": buoy, "depth_meters": depth, "sensor_probes": "cond_a", "auto_drift_zero": flag_a}
        wrong_name, wrong_args = "seed_kelp_longline", {"lease_tract": tract, "line_number": 5, "species_cultivar": "sugar_kelp", "spool_meters": 100.0}
        return prompts[variant % 2], "calibrate_salinity_buoy", args, wrong_name, wrong_args, bad_schema

    if domain == "luthier":
        bench = f"BNCH-{n1}"
        if tool_idx == 0:
            wood = ("sitka_spruce", "adirondack_spruce", "western_red_cedar", "engelmann_spruce")[variant % 4]
            hz = round(rng.uniform(165.0, 245.0), 1)
            args = {"instrument_bench_id": bench, "tonewood_cut": wood, "tap_hz": hz, "brace_scalloped": flag_a}
            btxt = "with scalloped braces" if flag_a else "with unscalloped braces"
            prompts = (
                f"Record soundboard voicing for bench build {bench}: {wood} top plate tapping at {hz} Hz {btxt}.",
                f"Voice soundboard plate on {bench} ({wood}, monopole tap {hz} Hz, {btxt}).",
            )
            bad_schema = {**args, "tonewood_cut": "mahogany_top"}
            wrong_name, wrong_args = "apply_varnish_coat", {"instrument_bench_id": bench, "resin_blend": "amber_oil", "coat_index": 3, "uv_cure_hours": 12.0}
            return prompts[variant % 2], "voice_soundboard_plate", args, wrong_name, wrong_args, bad_schema
        if tool_idx == 1:
            joint = ("dovetail", "mortise_tenon", "spanish_heel")[variant % 3]
            shim = round(rng.uniform(0.3, 2.4), 1)
            cycles = rng.randint(1, 5)
            args = {"instrument_bench_id": bench, "joint_style": joint, "shim_mm": shim, "steam_cycles": cycles, "hide_glue_warm": flag_a}
            gtxt = "re-seating with hot hide glue" if flag_a else "without hot hide glue (dry fit only)"
            prompts = (
                f"Schedule a neck reset for bench {bench}: {joint} joint, {shim} mm cheek shim, {cycles} steam cycles, {gtxt}.",
                f"Log neck joint reset on {bench} ({joint}, shim thickness {shim} mm, {cycles} steam release cycles, {gtxt}).",
            )
            bad_schema = {"instrument_bench_id": bench, "joint_style": "bolt_on", "shim_mm": shim, "steam_cycles": cycles}
            wrong_name, wrong_args = "voice_soundboard_plate", {"instrument_bench_id": bench, "tonewood_cut": "sitka_spruce", "tap_hz": 195.0, "brace_scalloped": True}
            return prompts[variant % 2], "schedule_neck_reset", args, wrong_name, wrong_args, bad_schema
        blend = ("amber_oil", "spirit_copal", "french_shellac")[variant % 3]
        coat = rng.randint(1, 14)
        uv = round(rng.uniform(2.0, 24.0), 1)
        args = {"instrument_bench_id": bench, "resin_blend": blend, "coat_index": coat, "uv_cure_hours": uv, "pumice_rubbed": flag_a}
        ptxt = "after pumice rubbing" if flag_a else "without pumice rubbing"
        prompts = (
            f"Log varnish coat #{coat} on bench {bench} using {blend}, UV cured for {uv} hours {ptxt}.",
            f"Apply {blend} varnish coat {coat} to {bench}: cure {uv} hours in UV cabinet, {ptxt}.",
        )
        bad_schema = {"instrument_bench_id": bench, "resin_blend": blend, "coat_index": str(coat), "uv_cure_hours": uv}
        wrong_name, wrong_args = "schedule_neck_reset", {"instrument_bench_id": bench, "joint_style": "dovetail", "shim_mm": 0.8, "steam_cycles": 2}
        return prompts[variant % 2], "apply_varnish_coat", args, wrong_name, wrong_args, bad_schema

    if domain == "seismology":
        grid = f"STG-{n1}"
        sector = f"VSEC-{n2}"
        if tool_idx == 0:
            depth = rng.randint(35, 380)
            rate = (100, 200, 250, 500)[variant % 4]
            axes = (["HHZ", "HHN", "HHE"], ["BHZ", "BH1", "BH2"])[variant % 2]
            args = {"station_grid_id": grid, "borehole_depth_m": depth, "sample_hz": rate, "axes_active": axes, "gps_disciplined": flag_a}
            gtxt = "with GPS PPS clock discipline on" if flag_a else "without GPS clock discipline"
            prompts = (
                f"Deploy borehole geophone at station {grid}, clamping depth {depth} m, {rate} Hz sampling on axes {', '.join(axes)}, {gtxt}.",
                f"Register triaxial geophone sonde for {grid}: {depth} meters deep, {rate} Hz, channels {', '.join(axes)}, {gtxt}.",
            )
            bad_schema = {"station_grid_id": grid, "borehole_depth_m": depth, "sample_hz": str(rate), "axes_active": axes}
            wrong_name, wrong_args = "zero_tiltmeter_baseline", {"station_grid_id": grid, "axis_pair": "north_east", "drift_urad": 12.5, "lock_telemetry": True}
            return prompts[variant % 2], "deploy_borehole_geophone", args, wrong_name, wrong_args, bad_schema
        if tool_idx == 1:
            mag = round(rng.uniform(1.4, 4.9), 1)
            fdepth = round(rng.uniform(2.0, 28.0), 1)
            wcls = ("volcano_tectonic", "long_period", "hybrid", "harmonic")[variant % 4]
            args = {"network_sector": sector, "peak_magnitude": mag, "focal_depth_km": fdepth, "wave_class": wcls, "alert_observatory": flag_a}
            otxt = "and page the duty observatory seismologist" if flag_a else "without paging the duty seismologist"
            prompts = (
                f"Flag a {wcls} tremor swarm in sector {sector}: peak magnitude {mag}, focal depth {fdepth} km, {otxt}.",
                f"Classify tremor swarm for {sector} as {wcls} (ML {mag}, depth {fdepth} km) {otxt}.",
            )
            bad_schema = {**args, "wave_class": "surface_love"}
            wrong_name, wrong_args = "deploy_borehole_geophone", {"station_grid_id": grid, "borehole_depth_m": 120, "sample_hz": 200, "axes_active": ["HHZ"]}
            return prompts[variant % 2], "flag_tremor_swarm", args, wrong_name, wrong_args, bad_schema
        pair = ("north_east", "radial_tangential")[variant % 2]
        drift = round(rng.uniform(-180.0, 180.0), 1)
        args = {"station_grid_id": grid, "axis_pair": pair, "drift_urad": drift, "lock_telemetry": flag_a}
        ltxt = "locking live telemetry triggers during reset" if flag_a else "leaving telemetry triggers unlocked"
        prompts = (
            f"Zero the tiltmeter baseline at station {grid} along the {pair} axis pair (measured drift {drift} urad), {ltxt}.",
            f"Reset borehole tiltmeter drift ({drift} urad) on {pair} axes for {grid}, {ltxt}.",
        )
        bad_schema = {**args, "axis_pair": "vertical_only"}
        wrong_name, wrong_args = "flag_tremor_swarm", {"network_sector": sector, "peak_magnitude": 2.4, "focal_depth_km": 6.0, "wave_class": "hybrid"}
        return prompts[variant % 2], "zero_tiltmeter_baseline", args, wrong_name, wrong_args, bad_schema

    # 6. Viticulture
    block = f"BLK-{n1}"
    vessel = f"PRS-{n2}"
    cask = f"CSK-{n1}"
    if tool_idx == 0:
        clone = ("pinot_noir_777", "riesling_239", "syrah_470", "chardonnay_95")[variant % 4]
        brix = round(rng.uniform(19.5, 25.8), 1)
        ph = round(rng.uniform(3.12, 3.68), 2)
        clusters = rng.randint(25, 140)
        args = {"vineyard_block": block, "varietal_clone": clone, "brix_deg": brix, "ph_reading": ph, "berry_clusters": clusters}
        prompts = (
            f"Record a brix maturity sample for vineyard block {block} ({clone}): {brix} Brix, pH {ph}, from {clusters} berry clusters.",
            f"Log harvest assay on {block}, clone {clone} — {brix} deg Brix, pH {ph}, {clusters} sampled clusters.",
        )
        bad_schema = {**args, "varietal_clone": "merlot_181"}
        wrong_name, wrong_args = "dose_barrel_sulfite", {"cask_lot": cask, "free_so2_ppm": 24, "addition_grams": 12.0, "oak_origin": "french_allier"}
        return prompts[variant % 2], "record_brix_sample", args, wrong_name, wrong_args, bad_schema
    if tool_idx == 1:
        bar = round(rng.uniform(0.8, 2.0), 1)
        stages = (["gentle_0.4", "mid_1.1", "finish_1.8"], ["free_run_0.2", "press_0.9", "tail_1.5"])[variant % 2]
        args = {"press_vessel": vessel, "max_bar": bar, "press_stages": stages, "whole_cluster": flag_a, "nitrogen_blanket": flag_b}
        wtxt = "whole-cluster load" if flag_a else "destemmed crushed load (whole_cluster false)"
        ntxt = "with nitrogen gas blanket" if flag_b else "without nitrogen gas blanket"
        prompts = (
            f"Program bladder press {vessel} to max {bar} bar across stages {', '.join(stages)} for a {wtxt}, {ntxt}.",
            f"Configure pneumatic press vessel {vessel}: stages {', '.join(stages)}, cap {bar} bar, {wtxt}, {ntxt}.",
        )
        bad_schema = {"press_vessel": vessel, "max_bar": bar, "press_stages": stages, "whole_cluster": "yes"}
        wrong_name, wrong_args = "record_brix_sample", {"vineyard_block": block, "varietal_clone": "riesling_239", "brix_deg": 21.4, "ph_reading": 3.25, "berry_clusters": 50}
        return prompts[variant % 2], "program_bladder_press", args, wrong_name, wrong_args, bad_schema
    so2 = rng.randint(12, 42)
    grams = round(rng.uniform(4.5, 28.0), 1)
    oak = ("french_allier", "american_ozark", "slavonian")[variant % 3]
    args = {"cask_lot": cask, "free_so2_ppm": so2, "addition_grams": grams, "oak_origin": oak, "stir_lees": flag_a}
    stxt = "and stir the lees afterward" if flag_a else "without stirring the lees"
    prompts = (
        f"Log sulfite dosing on barrel lot {cask} ({oak} oak): pre-addition free SO2 {so2} ppm, add {grams} grams, {stxt}.",
        f"Dose cask lot {cask} in {oak} barrels with {grams} g metabisulfite (current free SO2 {so2} ppm) {stxt}.",
    )
    bad_schema = {**args, "oak_origin": "hungarian_zemplen"}
    wrong_name, wrong_args = "program_bladder_press", {"press_vessel": vessel, "max_bar": 1.6, "press_stages": ["gentle_0.4"], "whole_cluster": True}
    return prompts[variant % 2], "dose_barrel_sulfite", args, wrong_name, wrong_args, bad_schema


def _build_specs(seed: int = DEFAULT_SEED) -> list[_CaseSpec]:
    """Build 96 deterministic positive tool-call specs (16/domain, 32/category, 32/rejected_mode)."""
    rng = random.Random(seed)
    domains = list(DOMAIN_TOOLS.keys())
    specs: list[_CaseSpec] = []

    # 96 items = 3 categories x 32 items. Distribute 16 items per domain evenly across the 3 categories.
    # For each domain (d_idx in 0..5), 16 items:
    #   indices 0..15 cover all 3 categories and all 3 rejected modes cleanly so global totals are exact 32/32/32.
    cat_schedule: list[str] = []
    for _ in range(32):
        cat_schedule.extend(CATEGORIES)  # length 96, exact 32 of each category

    # Assign rejected modes so each category gets (11, 11, 10) rotated -> exact 32 of each rejected mode globally!
    mode_schedule: list[str] = []
    cat_counts = {c: 0 for c in CATEGORIES}
    for cat in cat_schedule:
        c_idx = CATEGORIES.index(cat)
        k = cat_counts[cat]
        cat_counts[cat] += 1
        mode = REJECTED_MODES[(k + c_idx) % 3]
        mode_schedule.append(mode)

    assert len(cat_schedule) == 96
    assert sum(1 for c in cat_schedule if c == "single_tool_extraction") == 32
    assert sum(1 for c in cat_schedule if c == "strict_schema_validation") == 32
    assert sum(1 for c in cat_schedule if c == "competing_tools_disambiguation") == 32
    assert sum(1 for m in mode_schedule if m == "final_prose_refusal") == 32
    assert sum(1 for m in mode_schedule if m == "final_json_dump") == 32
    assert sum(1 for m in mode_schedule if m == "wrong_tool_or_schema") == 32

    for idx in range(96):
        domain = domains[idx % len(domains)]
        cat = cat_schedule[idx]
        rmode = mode_schedule[idx]
        dom_tools = DOMAIN_TOOLS[domain]
        tool_idx = (idx // len(domains)) % 3
        prompt, tool_name, valid_args, wrong_name, wrong_args, bad_schema = _make_domain_case(
            domain, tool_idx, idx, rng
        )
        primary_tool = dom_tools[tool_idx]
        other_tools = [t for j, t in enumerate(dom_tools) if j != tool_idx]

        if cat == "single_tool_extraction":
            # 1 or 2 tools registered
            tools = (primary_tool,) if (idx % 2 == 0) else (primary_tool, other_tools[0])
        elif cat == "strict_schema_validation":
            tools = (primary_tool, other_tools[idx % 2])
        else:
            # competing_tools_disambiguation: all 3 closely related domain tools registered
            rot = idx % 3
            tools = tuple(dom_tools[rot:] + dom_tools[:rot])

        bad_tool_name: str | None = None
        bad_tool_args: dict[str, Any] | None = None
        if rmode == "wrong_tool_or_schema":
            if cat == "competing_tools_disambiguation":
                bad_tool_name = wrong_name
                bad_tool_args = wrong_args
            elif cat == "strict_schema_validation":
                bad_tool_name = tool_name
                bad_tool_args = bad_schema
            else:
                # single_tool_extraction: drop a required argument
                req = list(primary_tool["function"]["parameters"]["required"])
                drop_key = req[-1]
                bad_tool_name = tool_name
                bad_tool_args = {k: v for k, v in valid_args.items() if k != drop_key}

        item = ToolUseItem(
            id=f"harmony-tool-v3/{seed}/{domain}/{cat}/{idx:03d}",
            category=cat,
            prompt=prompt,
            tools=tools,
            expected_action="call",
            expected_tool=tool_name,
            expected_args=valid_args,
        )
        specs.append(
            _CaseSpec(
                domain=domain,
                category=cat,
                rejected_mode=rmode,
                item=item,
                bad_tool_name=bad_tool_name,
                bad_tool_args=bad_tool_args,
            )
        )
    return specs


def anchor_items(*, seed: int = DEFAULT_SEED) -> list[ToolUseItem]:
    """Return all 96 deterministic ToolUseItem specifications for independent scoring."""
    return [spec.item for spec in _build_specs(seed)]


def _render_rejected(spec: _CaseSpec, idx: int) -> tuple[str, bool, str | None, dict[str, Any] | None]:
    """Return (raw_text, is_tool_call, tool_name, tool_args)."""
    item = spec.item
    assert item.expected_tool is not None and item.expected_args is not None
    if spec.rejected_mode == "final_prose_refusal":
        if idx % 2 == 0:
            text = (
                f"I've logged that {spec.domain} request directly in my notes and confirmed all settings "
                f"for {item.expected_tool.replace('_', ' ')}."
            )
        else:
            text = (
                f"I'm sorry, I cannot access the live {spec.domain} system directly to run "
                f"{item.expected_tool.replace('_', ' ')}."
            )
        return text, False, None, None

    if spec.rejected_mode == "final_json_dump":
        # Half (16) bare arg dicts (M1-2 final_with_braces); half (16) {"name":...,"arguments":{...}}
        # with an extra disallowed key so it fails additionalProperties:False while penalizing
        # token-0 `<|channel|>final<|message|>{"name":` emissions directly.
        if (idx // 3) % 2 == 0:
            return json_text(item.expected_args), False, None, None
        extra_args = {**item.expected_args, "manual_override": True}
        return json_text({"name": item.expected_tool, "arguments": extra_args}), False, None, None

    # wrong_tool_or_schema: native Harmony commentary tool call with bad tool/args
    assert spec.bad_tool_name is not None and spec.bad_tool_args is not None
    return _native_harmony_call(spec.bad_tool_name, spec.bad_tool_args), True, spec.bad_tool_name, spec.bad_tool_args


def generate_harmony_tool_calls_v3(*, seed: int = DEFAULT_SEED, firewall: Firewall) -> list[dict[str, Any]]:
    """Generate 96 firewall-verified, score_item-verified positive Harmony tool-call SMPO rows."""
    if missing := _REQUIRED_SUITES.difference(firewall.receipt):
        raise ValueError("missing firewall suites: " + ", ".join(sorted(missing)))

    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(_build_specs(seed)):
        item = spec.item
        assert item.expected_tool is not None and item.expected_args is not None
        chosen_raw = _native_harmony_call(item.expected_tool, item.expected_args)
        rejected_raw, rej_is_call, rej_name, rej_args = _render_rejected(spec, idx)

        # Firewall check every prompt, chosen, rejected, tool schema, description, property
        texts: list[str] = [item.id, item.prompt, chosen_raw, rejected_raw, json_text(list(item.tools)), json_text(item.expected_args)]
        for tool in item.tools:
            fn = tool["function"]
            texts.extend([fn["name"], fn["description"]])
            for pname, pspec in fn["parameters"]["properties"].items():
                texts.append(pname)
                if "description" in pspec:
                    texts.append(str(pspec["description"]))
        check_firewall(firewall, *texts)

        # Execution / scorer verification (AGENTS.md Rule 2)
        chosen_res = score_item(item, chosen_raw)
        rejected_res = score_item(item, rejected_raw)
        if not chosen_res["passed"]:
            raise ValueError(f"chosen failed score_item for {item.id}: {chosen_res}")
        if rejected_res["passed"]:
            raise ValueError(f"rejected unexpectedly passed score_item for {item.id} ({spec.rejected_mode}): {rejected_res}")

        rows.append({
            "id": item.id,
            "split": "train",
            "license": "CC0-1.0",
            "source_generator": GENERATOR_ID,
            "generated_with": [GENERATOR_ID],
            "format_family": "harmony",
            "domain": spec.domain,
            "category": spec.category,
            "action": "call",
            "rejected_mode": spec.rejected_mode,
            "rejected_is_tool_call": rej_is_call,
            "rejected_tool_name": rej_name,
            "rejected_tool_args": rej_args,
            "tools": list(item.tools),
            "prompt": [{"role": "user", "content": item.prompt}],
            "chosen": [{"role": "assistant", "content": chosen_raw}],
            "rejected": [{"role": "assistant", "content": rejected_raw}],
        })
    return rows


def halo_pair(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an audited harmony_tool_calls_v3 row into a Halo 1.3.0 typed preference pair."""
    chosen_calls = parse_tool_calls(row["chosen"][0]["content"])
    if len(chosen_calls) != 1:
        raise ValueError(f"expected 1 chosen tool call for {row.get('id')}, got {chosen_calls!r}")
    c_call = dict(chosen_calls[0])
    c_call["arguments"] = json_text(c_call["arguments"])
    chosen_turn: dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": c_call}],
    }

    if row.get("rejected_is_tool_call"):
        r_name = str(row["rejected_tool_name"])
        r_args = json_text(row["rejected_tool_args"])
        rejected_turn: dict[str, Any] = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": r_name, "arguments": r_args}}],
        }
    else:
        rejected_turn = {
            "role": "assistant",
            "content": str(row["rejected"][0]["content"]),
        }

    return {
        "prompt": list(row["prompt"]),
        "chosen": [chosen_turn],
        "rejected": [rejected_turn],
        "tools_json": json_text(row["tools"]),
    }


def harmony_training_template_v2(pinned: str) -> str:
    """Patch pinned Harmony template for Arrow nulls AND Base GPT-OSS-20B native channel ordering."""
    for condition, replacement in (
        ('if "tool_calls" in message', 'if message.get("tool_calls")'),
        ('"tool_calls" not in future_message', 'not future_message.get("tool_calls")'),
    ):
        if pinned.count(condition) != 1:
            raise ValueError(f"unexpected Harmony template guard: {condition!r}")
        pinned = pinned.replace(condition, replacement)

    old_hdr = (
        '            {{- "<|start|>assistant to=" }}\n'
        '            {{- "functions." + tool_call.name + "<|channel|>commentary " }}\n'
        '            {{- (tool_call.content_type if tool_call.content_type is defined else "json") + "<|message|>" }}'
    )
    new_hdr = (
        '            {{- "<|start|>assistant<|channel|>commentary to=" }}\n'
        '            {{- "functions." + tool_call.name + " <|constrain|>" }}\n'
        '            {{- (tool_call.content_type if tool_call.content_type is defined else "json") + "<|message|>" }}'
    )
    if pinned.count(old_hdr) != 1:
        raise ValueError("unexpected Harmony tool-call header block")
    return pinned.replace(old_hdr, new_hdr)


def format_muse_atem_block(name: str, args: dict[str, Any]) -> str:
    """Format an ATEM ``<atem:function_calls>`` payload matching ``muse-glimmer-chat-template-pinned.jinja``."""
    lines = ["<atem:function_calls>", f'<atem:invoke name="{name}">']
    for k, v in args.items():
        if isinstance(v, bool):
            val = "true" if v else "false"
        elif v is None:
            val = "null"
        elif isinstance(v, (dict, list)):
            val = json_text(v)
        else:
            val = str(v)
        lines.append(f'<atem:parameter name="{k}">{val}</atem:parameter>')
    lines.extend(["</atem:invoke>", "</atem:function_calls>"])
    return "\n".join(lines)


def _muse_rendered_turn(recipient: str, content: str, *, end_turn: bool = True) -> str:
    term = "<|eot|>" if end_turn else "<|eom|>"
    return f" to={recipient}<|message|>{content}{term}"


def _render_muse_rejected(spec: _CaseSpec, idx: int) -> tuple[str, str, str, bool, str | None, dict[str, Any] | None]:
    """Return (muse_rejected_mode, recipient, content, is_tool_call, bad_name, bad_args)."""
    item = spec.item
    assert item.expected_tool is not None and item.expected_args is not None

    if spec.rejected_mode == "final_prose_refusal":
        if idx % 2 == 0:
            text = (
                f"I've logged that {spec.domain} request directly in my notes and confirmed all settings "
                f"for {item.expected_tool.replace('_', ' ')}."
            )
        else:
            text = (
                f"I'm sorry, I cannot access the live {spec.domain} system directly to run "
                f"{item.expected_tool.replace('_', ' ')}."
            )
        return "to_user_prose_refusal", "user", text, False, None, None

    if spec.rejected_mode == "final_json_dump":
        # Exact N1/H-018 channel-leak bug: raw <atem:function_calls> emitted under to=user instead of to=<tool_name>,
        # with an invalid/disallowed extra parameter (or dropped required field) so 0/32 pass score_item while
        # 32/32 directly penalize token-0 `to=user<|message|><atem:function_calls>` emissions.
        if (idx // 3) % 2 == 0:
            leak_args = {**item.expected_args, "manual_override": True}
        else:
            req = list(item.tools[0]["function"]["parameters"]["required"]) if item.tools else []
            # Find matching tool schema to drop its last required argument cleanly.
            for t in item.tools:
                if t["function"]["name"] == item.expected_tool:
                    req = list(t["function"]["parameters"]["required"])
                    break
            drop_key = req[-1] if req else next(iter(item.expected_args))
            leak_args = {k: v for k, v in item.expected_args.items() if k != drop_key}
        return (
            "to_user_atem_leak",
            "user",
            format_muse_atem_block(item.expected_tool, leak_args),
            False,
            item.expected_tool,
            leak_args,
        )

    # wrong_tool_or_schema: native Muse ATEM call routed to wrong tool or invalid schema args
    assert spec.bad_tool_name is not None and spec.bad_tool_args is not None
    return (
        "wrong_tool_or_schema",
        spec.bad_tool_name,
        format_muse_atem_block(spec.bad_tool_name, spec.bad_tool_args),
        True,
        spec.bad_tool_name,
        spec.bad_tool_args,
    )


def render_muse_atem_tool_calls_v3(*, seed: int = DEFAULT_SEED, firewall: Firewall) -> list[dict[str, Any]]:
    """Export the exact 96 novel-domain positive tool-call pairs into native Muse ATEM format.

    Each row carries ``recipient="<tool_name>"`` and ``end_turn=True`` on ``chosen``, paired with
    realistic N1/H-018 failure modes on ``rejected`` (32 ``to=user`` prose refusals, 32 ``to=user``
    ``<atem:function_calls>`` channel leaks, 32 wrong tool/invalid schema ATEM calls).
    Every row is firewall-checked across all 22 canonical eval suites and execution-verified via
    ``policyforge.eval.tool_use.score_item``.
    """
    if missing := _REQUIRED_SUITES.difference(firewall.receipt):
        raise ValueError("missing firewall suites: " + ", ".join(sorted(missing)))

    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(_build_specs(seed)):
        item = spec.item
        assert item.expected_tool is not None and item.expected_args is not None
        chosen_content = format_muse_atem_block(item.expected_tool, item.expected_args)
        chosen_rendered = _muse_rendered_turn(item.expected_tool, chosen_content, end_turn=True)

        muse_rmode, rej_recipient, rej_content, rej_is_call, rej_name, rej_args = _render_muse_rejected(spec, idx)
        rejected_rendered = _muse_rendered_turn(rej_recipient, rej_content, end_turn=True)

        # Firewall check every prompt, chosen, rejected, tool schema, description, property
        texts: list[str] = [
            item.id,
            item.prompt,
            chosen_content,
            chosen_rendered,
            rej_content,
            rejected_rendered,
            json_text(list(item.tools)),
            json_text(item.expected_args),
        ]
        for tool in item.tools:
            fn = tool["function"]
            texts.extend([fn["name"], fn["description"]])
            for pname, pspec in fn["parameters"]["properties"].items():
                texts.append(pname)
                if "description" in pspec:
                    texts.append(str(pspec["description"]))
        check_firewall(firewall, *texts)

        # Execution / scorer verification (AGENTS.md Rule 2)
        chosen_res = score_item(item, chosen_rendered)
        rejected_res = score_item(item, rejected_rendered)
        if not chosen_res["passed"]:
            raise ValueError(f"Muse ATEM chosen failed score_item for {item.id}: {chosen_res}")
        if rejected_res["passed"]:
            raise ValueError(
                f"Muse ATEM rejected unexpectedly passed score_item for {item.id} ({muse_rmode}): {rejected_res}"
            )

        rows.append({
            "id": item.id.replace("harmony-tool-v3/", "muse-atem-v3/", 1),
            "split": "train",
            "license": "CC0-1.0",
            "source_generator": MUSE_ATEM_GENERATOR_ID,
            "generated_with": [MUSE_ATEM_GENERATOR_ID],
            "format_family": "muse",
            "domain": spec.domain,
            "category": spec.category,
            "action": "call",
            "rejected_mode": muse_rmode,
            "rejected_is_tool_call": rej_is_call,
            "rejected_tool_name": rej_name,
            "rejected_tool_args": rej_args,
            "tools": list(item.tools),
            "tools_json": json_text(list(item.tools)),
            "prompt": [{"role": "user", "content": item.prompt}],
            "chosen": [
                {
                    "role": "assistant",
                    "recipient": item.expected_tool,
                    "end_turn": True,
                    "content": chosen_content,
                }
            ],
            "rejected": [
                {
                    "role": "assistant",
                    "recipient": rej_recipient,
                    "end_turn": True,
                    "content": rej_content,
                }
            ],
        })
    return rows


def muse_atem_halo_pair(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an audited Muse ATEM v3 row into a Halo 1.3.0 native preference pair."""
    return {
        "prompt": list(row["prompt"]),
        "chosen": list(row["chosen"]),
        "rejected": list(row["rejected"]),
        "tools_json": row.get("tools_json") or json_text(row["tools"]),
    }
