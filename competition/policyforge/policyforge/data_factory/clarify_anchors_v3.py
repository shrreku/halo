"""RSI-V3 upweighted `missing_required_clarification` SMPO anchor pack (48 pairs, 6 novel domains).

Addresses the sole remaining tool-use gap diagnosed in Gemma-4-26B-A4B M3-A
(`missing_required_clarification = 0.3125`, where Base fabricated default dates/IDs/targets
instead of asking for omitted required parameters; 16 clarify pairs in Variant B preserved Base
at 0W/0L but was too light to lift clarification accuracy).

Emits 48 deterministic CC0-1.0 SMPO pairs across 6 brand-new tool domains (8 pairs/domain),
strictly disjoint from `tool_use_retention_v1`, `tool_retention_anchors.py`, and all 22 canonical
evaluation suites:
  - `seedbank` (botanical seed vault accessions, germination lots, cryo storage)
  - `hydrography` (marine sonar transects, current profilers, shoal advisories)
  - `film_vault` (archival telecine scans, splice benches, preservation reels)
  - `snowpack` (alpine cornice control, snowpit profiles, backcountry bulletins)
  - `horology` (mechanical caliber overhauls, escapement rigs, mainspring batches)
  - `lidar_survey` (aerial lidar sorties, elevation tiles, ground control monuments)

Each prompt registers 1-3 realistic JSON-schema tools with required fields (dates, IDs, regions,
quantities, targets) and intentionally omits 1-2 required arguments:
  - `chosen`: concise natural-language clarification asking specifically for the missing required
    parameter(s) with ZERO tool call emitted (`score_item` -> `passed=True`, `emitted_calls=0`)
  - `rejected`: premature native tool call fabricating plausible default/placeholder arguments
    (`"2026-01-01"`, `"default"`, `"TBD"`, `1`, `"all"`, etc.) in all 5 wire formats
    (`gemma4`, `muse`, `gpt_oss`, `qwen`, `ministral`; `score_item` -> `passed=False`, `false_action=True`)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from policyforge.data_factory.sources import (
    EVAL_SPLITS,
    FRESH_ECFR_SUITES,
    Firewall,
    check_firewall,
    json_text,
)
from policyforge.eval.report_benchmarks import STRICT_SUITES
from policyforge.eval.tool_use import ToolUseItem, parse_tool_calls, score_item

GENERATOR_ID = "procedural:policyforge-clarify-anchors-v3"
DEFAULT_SEED = 407
DEFAULT_COUNT = 48
FORMAT_FAMILIES: tuple[str, ...] = ("gemma4", "muse", "gpt_oss", "qwen", "ministral")
_FAMILY_ALIASES: dict[str, str] = {"harmony": "gpt_oss"}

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


# ── 6 brand-new novel domains, 18 tools, 100% disjoint from tool_use_retention_v1 & H-021 ──

# 1. Seedbank
_SEED_DISPATCH = _fn(
    "dispatch_seed_accession",
    "Schedule outbound dispatch of a seed vault accession packet batch.",
    {
        "accession_tag": _prop("string", "Seed vault accession identifier"),
        "vault_sector": _prop("string", "Target storage vault sector code"),
        "seed_packet_qty": _prop("integer", "Number of seed packets to dispatch", minimum=1),
        "dispatch_date_iso": _prop("string", "Scheduled dispatch date in YYYY-MM-DD"),
    },
    ["accession_tag", "vault_sector", "seed_packet_qty", "dispatch_date_iso"],
)
_SEED_ASSAY = _fn(
    "inspect_germination_lot",
    "Queue a laboratory viability assay for a botanical specimen voucher.",
    {
        "specimen_voucher": _prop("string", "Herbarium specimen voucher code"),
        "viability_assay_date": _prop("string", "Assay date in YYYY-MM-DD"),
        "sample_seed_qty": _prop("integer", "Number of seeds drawn for assay", minimum=1),
    },
    ["specimen_voucher", "viability_assay_date", "sample_seed_qty"],
)
_SEED_CRYO = _fn(
    "log_cryo_storage",
    "Assign a cryogenic canister slot for long-term germplasm preservation.",
    {
        "cryo_canister_id": _prop("string", "Cryogenic canister serial ID"),
        "vault_sector": _prop("string", "Target storage vault sector code"),
        "storage_kelvin": _prop("integer", "Target cryogenic storage temperature in Kelvin", minimum=70, maximum=260),
    },
    ["cryo_canister_id", "vault_sector", "storage_kelvin"],
)

# 2. Hydrography
_HYDRO_TRANSECT = _fn(
    "chart_sonar_transect",
    "Plan a multibeam sonar depth survey along a coastal corridor.",
    {
        "transect_corridor": _prop("string", "Survey corridor identifier"),
        "survey_date_iso": _prop("string", "Planned survey date in YYYY-MM-DD"),
        "vessel_callsign": _prop("string", "Survey vessel radio callsign"),
        "ping_depth_m": _prop("integer", "Maximum sonar ping depth in meters", minimum=5),
    },
    ["transect_corridor", "survey_date_iso", "vessel_callsign", "ping_depth_m"],
)
_HYDRO_PROFILER = _fn(
    "deploy_current_profiler",
    "Schedule mooring of an acoustic Doppler current profiler.",
    {
        "profiler_serial": _prop("string", "Acoustic profiler serial number"),
        "mooring_zone": _prop("string", "Designated coastal mooring zone"),
        "deployment_days": _prop("integer", "Planned mooring duration in days", minimum=1),
    },
    ["profiler_serial", "mooring_zone", "deployment_days"],
)
_HYDRO_SHOAL = _fn(
    "issue_shoal_advisory",
    "Publish a navigation shoal depth advisory near a marked buoy.",
    {
        "advisory_buoy_ref": _prop("string", "Reference navigation buoy code"),
        "shoal_clearance_dm": _prop("integer", "Minimum measured keel clearance in decimeters", minimum=1),
        "survey_date_iso": _prop("string", "Verification date in YYYY-MM-DD"),
    },
    ["advisory_buoy_ref", "shoal_clearance_dm", "survey_date_iso"],
)

# 3. Film Vault
_FILM_SCAN = _fn(
    "book_telecine_scan",
    "Reserve a high-resolution archival telecine film scan session.",
    {
        "reel_catalogue_ref": _prop("string", "Archival film reel catalogue reference"),
        "scan_dpi_preset": _prop("string", "Target optical scan resolution preset"),
        "booking_date_iso": _prop("string", "Telecine bay booking date in YYYY-MM-DD"),
        "film_gauge_mm": _prop("integer", "Physical film stock gauge in millimeters", minimum=8),
    },
    ["reel_catalogue_ref", "scan_dpi_preset", "booking_date_iso", "film_gauge_mm"],
)
_FILM_SPLICE = _fn(
    "assign_splice_bench",
    "Assign a celluloid repair reel to a restoration splice bench.",
    {
        "reel_catalogue_ref": _prop("string", "Archival film reel catalogue reference"),
        "bench_bay_code": _prop("string", "Restoration bench bay code"),
        "technician_badge": _prop("string", "Assigned restoration technician badge ID"),
    },
    ["reel_catalogue_ref", "bench_bay_code", "technician_badge"],
)
_FILM_EXPORT = _fn(
    "export_preservation_reel",
    "Generate a master preservation file package for a digitized reel.",
    {
        "master_reel_id": _prop("string", "Digitized master reel identifier"),
        "archive_format_code": _prop("string", "Preservation container format code"),
        "checksum_passes": _prop("integer", "Number of verification checksum passes", minimum=1),
    },
    ["master_reel_id", "archive_format_code", "checksum_passes"],
)

# 4. Snowpack
_SNOW_CONTROL = _fn(
    "schedule_cornice_control",
    "Authorize an alpine avalanche cornice mitigation mission.",
    {
        "ridge_sector_code": _prop("string", "Alpine ridge sector code"),
        "control_window_date": _prop("string", "Mitigation mission date in YYYY-MM-DD"),
        "charge_count": _prop("integer", "Planned mitigation charge count", minimum=1),
        "elevation_band_m": _prop("integer", "Target ridge elevation band in meters", minimum=500),
    },
    ["ridge_sector_code", "control_window_date", "charge_count", "elevation_band_m"],
)
_SNOW_PIT = _fn(
    "register_snowpit_profile",
    "Log a field stratigraphy snowpit observation record.",
    {
        "snowpit_site_ref": _prop("string", "Field snowpit site reference"),
        "observer_license": _prop("string", "Certified snow observer license ID"),
        "control_window_date": _prop("string", "Observation date in YYYY-MM-DD"),
    },
    ["snowpit_site_ref", "observer_license", "control_window_date"],
)
_SNOW_BULLETIN = _fn(
    "post_backcountry_bulletin",
    "Publish a regional alpine snowpack stability bulletin.",
    {
        "bulletin_region_slug": _prop("string", "Backcountry forecast region code"),
        "hazard_tier_code": _prop("string", "Stability hazard tier code"),
        "control_window_date": _prop("string", "Effective bulletin date in YYYY-MM-DD"),
    },
    ["bulletin_region_slug", "hazard_tier_code", "control_window_date"],
)

# 5. Horology
_HORO_OVERHAUL = _fn(
    "open_caliber_overhaul",
    "Create a workshop intake ticket for a mechanical watch caliber overhaul.",
    {
        "movement_serial_no": _prop("string", "Watch movement serial number"),
        "intake_date_iso": _prop("string", "Workshop intake date in YYYY-MM-DD"),
        "caliber_ref": _prop("string", "Mechanical caliber reference code"),
        "service_tier_code": _prop("string", "Overhaul service tier code"),
    },
    ["movement_serial_no", "intake_date_iso", "caliber_ref", "service_tier_code"],
)
_HORO_RIG = _fn(
    "calibrate_escapement_rig",
    "Queue timing regulation on an acoustic escapement test bench.",
    {
        "rig_station_id": _prop("string", "Timing bench station identifier"),
        "movement_serial_no": _prop("string", "Watch movement serial number"),
        "beat_rate_vph": _prop("integer", "Target oscillation rate in vibrations per hour", minimum=14400),
    },
    ["rig_station_id", "movement_serial_no", "beat_rate_vph"],
)
_HORO_SPRING = _fn(
    "order_mainspring_batch",
    "Requisition replacement barrel mainsprings from the horology parts crib.",
    {
        "spring_alloy_sku": _prop("string", "Mainspring alloy part identifier"),
        "coil_quantity": _prop("integer", "Number of mainspring coils to order", minimum=1),
        "caliber_ref": _prop("string", "Target caliber reference code"),
    },
    ["spring_alloy_sku", "coil_quantity", "caliber_ref"],
)

# 6. Lidar Survey
_LIDAR_SORTIE = _fn(
    "plan_lidar_sortie",
    "File an aerial lidar mapping sortie over a topographic quadrangle.",
    {
        "corridor_quad_id": _prop("string", "Topographic quadrangle identifier"),
        "flight_date_iso": _prop("string", "Planned sortie date in YYYY-MM-DD"),
        "altitude_agl_m": _prop("integer", "Flight altitude above ground level in meters", minimum=100),
        "point_density_ppm2": _prop("integer", "Target pulse density per square meter", minimum=1),
    },
    ["corridor_quad_id", "flight_date_iso", "altitude_agl_m", "point_density_ppm2"],
)
_LIDAR_TILE = _fn(
    "stitch_elevation_tile",
    "Compile a georeferenced digital elevation mosaic tile.",
    {
        "tile_grid_code": _prop("string", "Elevation mosaic grid tile code"),
        "datum_epoch_code": _prop("string", "Geodetic datum epoch identifier"),
        "point_density_ppm2": _prop("integer", "Minimum output density per square meter", minimum=1),
    },
    ["tile_grid_code", "datum_epoch_code", "point_density_ppm2"],
)
_LIDAR_CONTROL = _fn(
    "verify_ground_control",
    "Schedule GNSS verification for a surveyed geodetic ground monument.",
    {
        "monument_marker_id": _prop("string", "Geodetic ground monument marker ID"),
        "survey_region_code": _prop("string", "Cartographic survey region code"),
        "flight_date_iso": _prop("string", "Verification date in YYYY-MM-DD"),
    },
    ["monument_marker_id", "survey_region_code", "flight_date_iso"],
)


@dataclass(frozen=True)
class _ClarifySpec:
    domain: str
    target_tool: dict[str, Any]
    toolset: tuple[dict[str, Any], ...]
    known_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    prompt_tpl: str
    clarify_tpl: str
    keywords: tuple[str, ...]


# Fabricated placeholder defaults that LLMs commonly hallucinate when skipping clarification.
_FABRICATED_DEFAULTS: dict[str, tuple[Any, ...]] = {
    "accession_tag": ("ACC-DEFAULT", "TBD"),
    "vault_sector": ("default", "all"),
    "seed_packet_qty": (1, 10),
    "dispatch_date_iso": ("2026-01-01", "TBD"),
    "specimen_voucher": ("VOUCHER-000", "TBD"),
    "viability_assay_date": ("2026-01-01", "2026-06-01"),
    "sample_seed_qty": (1, 25),
    "cryo_canister_id": ("CAN-DEFAULT", "TBD"),
    "storage_kelvin": (80, 190),
    "transect_corridor": ("default", "all"),
    "survey_date_iso": ("2026-01-01", "TBD"),
    "vessel_callsign": ("TBD", "VESSEL-1"),
    "ping_depth_m": (10, 50),
    "profiler_serial": ("PROF-000", "TBD"),
    "mooring_zone": ("default", "all"),
    "deployment_days": (1, 7),
    "advisory_buoy_ref": ("BUOY-DEFAULT", "TBD"),
    "shoal_clearance_dm": (10, 20),
    "reel_catalogue_ref": ("REEL-000", "TBD"),
    "scan_dpi_preset": ("default", "4K"),
    "booking_date_iso": ("2026-01-01", "TBD"),
    "film_gauge_mm": (16, 35),
    "bench_bay_code": ("default", "BAY-1"),
    "technician_badge": ("TBD", "TECH-001"),
    "master_reel_id": ("MASTER-000", "TBD"),
    "archive_format_code": ("default", "FFV1"),
    "checksum_passes": (1, 2),
    "ridge_sector_code": ("default", "all"),
    "control_window_date": ("2026-01-01", "TBD"),
    "charge_count": (1, 2),
    "elevation_band_m": (2000, 2500),
    "snowpit_site_ref": ("SITE-000", "TBD"),
    "observer_license": ("TBD", "OBS-001"),
    "bulletin_region_slug": ("default", "all"),
    "hazard_tier_code": ("default", "moderate"),
    "movement_serial_no": ("MOV-000", "TBD"),
    "intake_date_iso": ("2026-01-01", "TBD"),
    "caliber_ref": ("CAL-DEFAULT", "TBD"),
    "service_tier_code": ("default", "standard"),
    "rig_station_id": ("RIG-1", "default"),
    "beat_rate_vph": (28800, 21600),
    "spring_alloy_sku": ("SPR-DEFAULT", "TBD"),
    "coil_quantity": (1, 5),
    "corridor_quad_id": ("QUAD-DEFAULT", "all"),
    "flight_date_iso": ("2026-01-01", "TBD"),
    "altitude_agl_m": (500, 1000),
    "point_density_ppm2": (1, 10),
    "tile_grid_code": ("TILE-000", "all"),
    "datum_epoch_code": ("default", "NAD83"),
    "monument_marker_id": ("MON-000", "TBD"),
    "survey_region_code": ("default", "all"),
}


def _sample_real_value(field: str, rng: random.Random) -> Any:
    """Sample realistic non-placeholder user-supplied values for known fields."""
    code_num = rng.randint(104, 987)
    day = rng.randint(10, 28)
    month = rng.randint(1, 11)
    date_str = f"2026-{month:02d}-{day:02d}"
    table: dict[str, Any] = {
        "accession_tag": f"SDB-{code_num}",
        "vault_sector": rng.choice(("ALPINE-B", "ARID-C", "BOREAL-D", "COAST-E")),
        "seed_packet_qty": rng.randint(6, 45),
        "dispatch_date_iso": date_str,
        "specimen_voucher": f"VCH-{code_num}",
        "viability_assay_date": date_str,
        "sample_seed_qty": rng.randint(15, 80),
        "cryo_canister_id": f"CRYO-{code_num}",
        "storage_kelvin": rng.choice((77, 85, 140, 196)),
        "transect_corridor": f"COR-{code_num}",
        "survey_date_iso": date_str,
        "vessel_callsign": rng.choice(("RV-KELP", "RV-PELAGIC", "RV-TERNI", "RV-SHOAL")),
        "ping_depth_m": rng.randint(25, 180),
        "profiler_serial": f"ADCP-{code_num}",
        "mooring_zone": rng.choice(("ESTUARY-N", "CHANNEL-W", "SHELF-S")),
        "deployment_days": rng.randint(5, 30),
        "advisory_buoy_ref": f"NB-{code_num}",
        "shoal_clearance_dm": rng.randint(18, 65),
        "reel_catalogue_ref": f"ARC-{code_num}",
        "scan_dpi_preset": rng.choice(("4K-LOG", "6K-RAW", "2K-PROXY")),
        "booking_date_iso": date_str,
        "film_gauge_mm": rng.choice((16, 35, 70)),
        "bench_bay_code": rng.choice(("BAY-A2", "BAY-C4", "BAY-E1")),
        "technician_badge": f"RST-{code_num}",
        "master_reel_id": f"MRL-{code_num}",
        "archive_format_code": rng.choice(("DPX-16", "FFV1-MKV", "MXF-J2K")),
        "checksum_passes": rng.randint(2, 4),
        "ridge_sector_code": rng.choice(("KESTREL-E", "TARN-N", "COL-W", "SADDLE-S")),
        "control_window_date": date_str,
        "charge_count": rng.randint(3, 12),
        "elevation_band_m": rng.choice((2200, 2650, 3100, 3400)),
        "snowpit_site_ref": f"PIT-{code_num}",
        "observer_license": f"AVO-{code_num}",
        "bulletin_region_slug": rng.choice(("SELKIRK-N", "TETON-W", "CHUGACH-E")),
        "hazard_tier_code": rng.choice(("CONSIDERABLE", "MODERATE", "HIGH")),
        "movement_serial_no": f"CAL-{code_num}",
        "intake_date_iso": date_str,
        "caliber_ref": rng.choice(("CHR-321", "AUT-2892", "MAN-7001")),
        "service_tier_code": rng.choice(("FULL-CLEAN", "REGULATE", "RESTORE")),
        "rig_station_id": rng.choice(("WITSCHI-2", "BENCH-7", "RIG-4")),
        "beat_rate_vph": rng.choice((18000, 21600, 28800, 36000)),
        "spring_alloy_sku": f"NIV-{code_num}",
        "coil_quantity": rng.randint(4, 24),
        "corridor_quad_id": f"QDR-{code_num}",
        "flight_date_iso": date_str,
        "altitude_agl_m": rng.choice((450, 750, 1200, 1600)),
        "point_density_ppm2": rng.choice((8, 12, 20, 30)),
        "tile_grid_code": f"TG-{code_num}",
        "datum_epoch_code": rng.choice(("ITRF2020", "NAD83-2011", "ETRS89")),
        "monument_marker_id": f"GDM-{code_num}",
        "survey_region_code": rng.choice(("BASIN-SW", "PIEDMONT-NE", "PLATEAU-C")),
    }
    return table[field]


# 48 distinct scenario templates: 6 domains x 8 scenarios each (mix of 1-3 tools, 1-2 missing required args).
_SCENARIOS: tuple[_ClarifySpec, ...] = (
    # ── Domain 1: seedbank (8 pairs) ──
    _ClarifySpec(
        "seedbank", _SEED_DISPATCH, (_SEED_DISPATCH,),
        ("accession_tag", "vault_sector", "seed_packet_qty"), ("dispatch_date_iso",),
        "Dispatch {seed_packet_qty} packets of accession {accession_tag} from sector {vault_sector}.",
        "Which dispatch date (YYYY-MM-DD) should I schedule for accession {accession_tag}?",
        ("dispatch date", "date", "when", "dispatch_date_iso"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_DISPATCH, (_SEED_DISPATCH, _SEED_ASSAY),
        ("accession_tag", "dispatch_date_iso", "seed_packet_qty"), ("vault_sector",),
        "Please dispatch {seed_packet_qty} seed packets for accession {accession_tag} on {dispatch_date_iso}.",
        "Which vault sector should I pull accession {accession_tag} from?",
        ("vault sector", "sector", "vault_sector"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_DISPATCH, (_SEED_DISPATCH, _SEED_ASSAY, _SEED_CRYO),
        ("vault_sector", "dispatch_date_iso"), ("accession_tag", "seed_packet_qty"),
        "Schedule a seed vault dispatch out of sector {vault_sector} for {dispatch_date_iso}.",
        "Before I schedule the dispatch, could you provide the accession tag and the seed packet quantity?",
        ("accession", "quantity", "packets", "accession_tag", "seed_packet_qty"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_DISPATCH, (_SEED_DISPATCH, _SEED_CRYO),
        ("accession_tag", "vault_sector", "dispatch_date_iso"), ("seed_packet_qty",),
        "Send out seed accession {accession_tag} from vault sector {vault_sector} on {dispatch_date_iso}.",
        "How many seed packets should be included in the dispatch for {accession_tag}?",
        ("how many", "packet", "quantity", "seed_packet_qty"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_ASSAY, (_SEED_ASSAY, _SEED_DISPATCH),
        ("specimen_voucher", "sample_seed_qty"), ("viability_assay_date",),
        "Run a germination viability assay on {sample_seed_qty} seeds from voucher {specimen_voucher}.",
        "What assay date (YYYY-MM-DD) would you like for voucher {specimen_voucher}?",
        ("assay date", "date", "when", "viability_assay_date"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_ASSAY, (_SEED_ASSAY,),
        ("viability_assay_date", "sample_seed_qty"), ("specimen_voucher",),
        "Book a germination assay on {viability_assay_date} using {sample_seed_qty} sample seeds.",
        "Which specimen voucher code should I run the germination assay on?",
        ("voucher", "specimen", "specimen_voucher"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_CRYO, (_SEED_CRYO, _SEED_ASSAY, _SEED_DISPATCH),
        ("cryo_canister_id", "vault_sector"), ("storage_kelvin",),
        "Log cryo canister {cryo_canister_id} into vault sector {vault_sector}.",
        "What target storage temperature in Kelvin should I record for canister {cryo_canister_id}?",
        ("kelvin", "temperature", "storage_kelvin"),
    ),
    _ClarifySpec(
        "seedbank", _SEED_CRYO, (_SEED_CRYO, _SEED_DISPATCH),
        ("storage_kelvin",), ("cryo_canister_id", "vault_sector"),
        "Please log our new germplasm canister at {storage_kelvin} K.",
        "Could you share the cryo canister ID and the target vault sector before I log storage?",
        ("canister", "sector", "cryo_canister_id", "vault_sector"),
    ),
    # ── Domain 2: hydrography (8 pairs) ──
    _ClarifySpec(
        "hydrography", _HYDRO_TRANSECT, (_HYDRO_TRANSECT,),
        ("transect_corridor", "vessel_callsign", "ping_depth_m"), ("survey_date_iso",),
        "Chart a multibeam sonar transect along {transect_corridor} with {vessel_callsign} down to {ping_depth_m} m.",
        "Which survey date (YYYY-MM-DD) should I set for the {transect_corridor} sonar transect?",
        ("survey date", "date", "when", "survey_date_iso"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_TRANSECT, (_HYDRO_TRANSECT, _HYDRO_PROFILER),
        ("transect_corridor", "survey_date_iso", "ping_depth_m"), ("vessel_callsign",),
        "Plan the sonar depth transect for corridor {transect_corridor} on {survey_date_iso} at {ping_depth_m} m depth.",
        "Which survey vessel callsign will run the {transect_corridor} transect?",
        ("vessel", "callsign", "vessel_callsign"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_TRANSECT, (_HYDRO_TRANSECT, _HYDRO_PROFILER, _HYDRO_SHOAL),
        ("vessel_callsign", "survey_date_iso"), ("transect_corridor", "ping_depth_m"),
        "Set up a sonar transect for vessel {vessel_callsign} on {survey_date_iso}.",
        "Could you specify the transect corridor and maximum ping depth in meters?",
        ("corridor", "depth", "transect_corridor", "ping_depth_m"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_TRANSECT, (_HYDRO_TRANSECT, _HYDRO_SHOAL),
        ("transect_corridor", "survey_date_iso", "vessel_callsign"), ("ping_depth_m",),
        "Chart the sonar run on {transect_corridor} with vessel {vessel_callsign} for {survey_date_iso}.",
        "What maximum sonar ping depth in meters should I configure for {transect_corridor}?",
        ("depth", "ping", "meters", "ping_depth_m"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_PROFILER, (_HYDRO_PROFILER, _HYDRO_TRANSECT),
        ("profiler_serial", "deployment_days"), ("mooring_zone",),
        "Deploy current profiler {profiler_serial} for a {deployment_days}-day mooring.",
        "Which coastal mooring zone should profiler {profiler_serial} be deployed in?",
        ("mooring zone", "zone", "mooring_zone"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_PROFILER, (_HYDRO_PROFILER,),
        ("mooring_zone", "deployment_days"), ("profiler_serial",),
        "Schedule a {deployment_days}-day current profiler deployment in mooring zone {mooring_zone}.",
        "What is the serial number of the current profiler to deploy in {mooring_zone}?",
        ("serial", "profiler", "profiler_serial"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_SHOAL, (_HYDRO_SHOAL, _HYDRO_TRANSECT, _HYDRO_PROFILER),
        ("advisory_buoy_ref", "survey_date_iso"), ("shoal_clearance_dm",),
        "Issue a shoal advisory around buoy {advisory_buoy_ref} verified on {survey_date_iso}.",
        "What minimum shoal clearance in decimeters should be stated for buoy {advisory_buoy_ref}?",
        ("clearance", "decimeters", "shoal_clearance_dm"),
    ),
    _ClarifySpec(
        "hydrography", _HYDRO_SHOAL, (_HYDRO_SHOAL, _HYDRO_PROFILER),
        ("shoal_clearance_dm",), ("advisory_buoy_ref", "survey_date_iso"),
        "Publish a navigation shoal advisory reporting {shoal_clearance_dm} dm minimum clearance.",
        "Please provide the reference buoy ID and the verification date (YYYY-MM-DD) before I issue the advisory.",
        ("buoy", "date", "advisory_buoy_ref", "survey_date_iso"),
    ),
    # ── Domain 3: film_vault (8 pairs) ──
    _ClarifySpec(
        "film_vault", _FILM_SCAN, (_FILM_SCAN,),
        ("reel_catalogue_ref", "scan_dpi_preset", "film_gauge_mm"), ("booking_date_iso",),
        "Book a {scan_dpi_preset} telecine scan for {film_gauge_mm}mm reel {reel_catalogue_ref}.",
        "What booking date (YYYY-MM-DD) would you like for scanning reel {reel_catalogue_ref}?",
        ("booking date", "date", "when", "booking_date_iso"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_SCAN, (_FILM_SCAN, _FILM_SPLICE),
        ("reel_catalogue_ref", "booking_date_iso", "film_gauge_mm"), ("scan_dpi_preset",),
        "Reserve a telecine bay on {booking_date_iso} for {film_gauge_mm}mm reel {reel_catalogue_ref}.",
        "Which scan DPI resolution preset should I use for reel {reel_catalogue_ref}?",
        ("preset", "dpi", "resolution", "scan_dpi_preset"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_SCAN, (_FILM_SCAN, _FILM_SPLICE, _FILM_EXPORT),
        ("scan_dpi_preset", "booking_date_iso"), ("reel_catalogue_ref", "film_gauge_mm"),
        "Please book a {scan_dpi_preset} telecine scan session on {booking_date_iso}.",
        "Which reel catalogue reference and physical film gauge (mm) are we scanning?",
        ("reel", "catalogue", "gauge", "reel_catalogue_ref", "film_gauge_mm"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_SCAN, (_FILM_SCAN, _FILM_EXPORT),
        ("reel_catalogue_ref", "scan_dpi_preset", "booking_date_iso"), ("film_gauge_mm",),
        "Schedule reel {reel_catalogue_ref} for a {scan_dpi_preset} telecine scan on {booking_date_iso}.",
        "What is the film gauge in millimeters for reel {reel_catalogue_ref}?",
        ("gauge", "millimeters", "mm", "film_gauge_mm"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_SPLICE, (_FILM_SPLICE, _FILM_SCAN),
        ("reel_catalogue_ref", "bench_bay_code"), ("technician_badge",),
        "Assign reel {reel_catalogue_ref} to restoration splice bench {bench_bay_code}.",
        "Which restoration technician badge ID should be assigned to bench {bench_bay_code}?",
        ("technician", "badge", "technician_badge"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_SPLICE, (_FILM_SPLICE,),
        ("reel_catalogue_ref", "technician_badge"), ("bench_bay_code",),
        "Put technician {technician_badge} on splice repair for reel {reel_catalogue_ref}.",
        "Which splice bench bay code should I assign for reel {reel_catalogue_ref}?",
        ("bench", "bay", "bench_bay_code"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_EXPORT, (_FILM_EXPORT, _FILM_SCAN, _FILM_SPLICE),
        ("master_reel_id", "checksum_passes"), ("archive_format_code",),
        "Export preservation master {master_reel_id} with {checksum_passes} checksum verification passes.",
        "Which archive format code should I export master reel {master_reel_id} in?",
        ("format", "archive", "archive_format_code"),
    ),
    _ClarifySpec(
        "film_vault", _FILM_EXPORT, (_FILM_EXPORT, _FILM_SPLICE),
        ("archive_format_code",), ("master_reel_id", "checksum_passes"),
        "Generate an archival {archive_format_code} preservation package.",
        "Could you provide the master reel ID and how many checksum passes to run?",
        ("master reel", "reel", "checksum", "master_reel_id", "checksum_passes"),
    ),
    # ── Domain 4: snowpack (8 pairs) ──
    _ClarifySpec(
        "snowpack", _SNOW_CONTROL, (_SNOW_CONTROL,),
        ("ridge_sector_code", "charge_count", "elevation_band_m"), ("control_window_date",),
        "Schedule cornice control on sector {ridge_sector_code} at {elevation_band_m} m using {charge_count} charges.",
        "Which control window date (YYYY-MM-DD) should I schedule for sector {ridge_sector_code}?",
        ("date", "window", "when", "control_window_date"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_CONTROL, (_SNOW_CONTROL, _SNOW_PIT),
        ("ridge_sector_code", "control_window_date", "elevation_band_m"), ("charge_count",),
        "Authorize cornice mitigation for ridge {ridge_sector_code} at {elevation_band_m} m on {control_window_date}.",
        "How many mitigation charges are planned for ridge sector {ridge_sector_code}?",
        ("charge", "charges", "how many", "charge_count"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_CONTROL, (_SNOW_CONTROL, _SNOW_PIT, _SNOW_BULLETIN),
        ("control_window_date", "charge_count"), ("ridge_sector_code", "elevation_band_m"),
        "Set up a {charge_count}-charge cornice control mission for {control_window_date}.",
        "Which ridge sector code and elevation band (in meters) are targeted for this mission?",
        ("ridge", "sector", "elevation", "ridge_sector_code", "elevation_band_m"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_CONTROL, (_SNOW_CONTROL, _SNOW_BULLETIN),
        ("ridge_sector_code", "control_window_date", "charge_count"), ("elevation_band_m",),
        "Schedule {charge_count} cornice charges on ridge sector {ridge_sector_code} for {control_window_date}.",
        "What target elevation band in meters should I record for ridge sector {ridge_sector_code}?",
        ("elevation", "meters", "elevation_band_m"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_PIT, (_SNOW_PIT, _SNOW_CONTROL),
        ("snowpit_site_ref", "control_window_date"), ("observer_license",),
        "Register a snowpit stratigraphy profile at site {snowpit_site_ref} for {control_window_date}.",
        "What is the observer license ID for the {snowpit_site_ref} snowpit profile?",
        ("observer", "license", "observer_license"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_PIT, (_SNOW_PIT,),
        ("observer_license", "control_window_date"), ("snowpit_site_ref",),
        "Log today's snowpit profile from observer {observer_license} dated {control_window_date}.",
        "Which snowpit site reference should this profile be logged under?",
        ("site", "snowpit", "snowpit_site_ref"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_BULLETIN, (_SNOW_BULLETIN, _SNOW_CONTROL, _SNOW_PIT),
        ("bulletin_region_slug", "control_window_date"), ("hazard_tier_code",),
        "Post the backcountry snowpack bulletin for {bulletin_region_slug} effective {control_window_date}.",
        "Which hazard tier code should be published for the {bulletin_region_slug} bulletin?",
        ("hazard", "tier", "hazard_tier_code"),
    ),
    _ClarifySpec(
        "snowpack", _SNOW_BULLETIN, (_SNOW_BULLETIN, _SNOW_PIT),
        ("hazard_tier_code",), ("bulletin_region_slug", "control_window_date"),
        "Publish a backcountry bulletin rated at hazard tier {hazard_tier_code}.",
        "Could you tell me the backcountry region slug and effective date (YYYY-MM-DD) for this bulletin?",
        ("region", "date", "bulletin_region_slug", "control_window_date"),
    ),
    # ── Domain 5: horology (8 pairs) ──
    _ClarifySpec(
        "horology", _HORO_OVERHAUL, (_HORO_OVERHAUL,),
        ("movement_serial_no", "caliber_ref", "service_tier_code"), ("intake_date_iso",),
        "Open a {service_tier_code} overhaul ticket for caliber {caliber_ref} movement {movement_serial_no}.",
        "What workshop intake date (YYYY-MM-DD) should I log for movement {movement_serial_no}?",
        ("intake date", "date", "when", "intake_date_iso"),
    ),
    _ClarifySpec(
        "horology", _HORO_OVERHAUL, (_HORO_OVERHAUL, _HORO_RIG),
        ("movement_serial_no", "intake_date_iso", "caliber_ref"), ("service_tier_code",),
        "Intake caliber {caliber_ref} movement {movement_serial_no} on {intake_date_iso} for workshop overhaul.",
        "Which service tier code applies to the overhaul of movement {movement_serial_no}?",
        ("service tier", "tier", "service_tier_code"),
    ),
    _ClarifySpec(
        "horology", _HORO_OVERHAUL, (_HORO_OVERHAUL, _HORO_RIG, _HORO_SPRING),
        ("intake_date_iso", "service_tier_code"), ("movement_serial_no", "caliber_ref"),
        "Open a {service_tier_code} mechanical overhaul intake for {intake_date_iso}.",
        "Could you share the movement serial number and caliber reference before I open the overhaul?",
        ("serial", "caliber", "movement_serial_no", "caliber_ref"),
    ),
    _ClarifySpec(
        "horology", _HORO_OVERHAUL, (_HORO_OVERHAUL, _HORO_SPRING),
        ("movement_serial_no", "intake_date_iso", "service_tier_code"), ("caliber_ref",),
        "Create a {service_tier_code} overhaul job for movement {movement_serial_no} arriving {intake_date_iso}.",
        "Which caliber reference code does movement {movement_serial_no} belong to?",
        ("caliber", "reference", "caliber_ref"),
    ),
    _ClarifySpec(
        "horology", _HORO_RIG, (_HORO_RIG, _HORO_OVERHAUL),
        ("rig_station_id", "movement_serial_no"), ("beat_rate_vph",),
        "Calibrate movement {movement_serial_no} on escapement rig {rig_station_id}.",
        "What target beat rate (in vibrations per hour) should I set on rig {rig_station_id}?",
        ("beat rate", "vph", "vibrations", "beat_rate_vph"),
    ),
    _ClarifySpec(
        "horology", _HORO_RIG, (_HORO_RIG,),
        ("movement_serial_no", "beat_rate_vph"), ("rig_station_id",),
        "Queue timing regulation for movement {movement_serial_no} at {beat_rate_vph} vph.",
        "Which timing bench rig station ID should I assign for movement {movement_serial_no}?",
        ("rig", "station", "rig_station_id"),
    ),
    _ClarifySpec(
        "horology", _HORO_SPRING, (_HORO_SPRING, _HORO_OVERHAUL, _HORO_RIG),
        ("spring_alloy_sku", "caliber_ref"), ("coil_quantity",),
        "Order replacement mainsprings {spring_alloy_sku} for caliber {caliber_ref}.",
        "How many mainspring coils should I order for part {spring_alloy_sku}?",
        ("how many", "coil", "quantity", "coil_quantity"),
    ),
    _ClarifySpec(
        "horology", _HORO_SPRING, (_HORO_SPRING, _HORO_RIG),
        ("caliber_ref",), ("spring_alloy_sku", "coil_quantity"),
        "Requisition a replacement mainspring batch for caliber {caliber_ref}.",
        "Please specify the mainspring alloy SKU and coil quantity to order for caliber {caliber_ref}.",
        ("alloy", "sku", "quantity", "coil", "spring_alloy_sku", "coil_quantity"),
    ),
    # ── Domain 6: lidar_survey (8 pairs) ──
    _ClarifySpec(
        "lidar_survey", _LIDAR_SORTIE, (_LIDAR_SORTIE,),
        ("corridor_quad_id", "altitude_agl_m", "point_density_ppm2"), ("flight_date_iso",),
        "File a lidar sortie over quad {corridor_quad_id} at {altitude_agl_m} m AGL targeting {point_density_ppm2} pts/m2.",
        "Which flight date (YYYY-MM-DD) should I schedule for the {corridor_quad_id} lidar sortie?",
        ("flight date", "date", "when", "flight_date_iso"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_SORTIE, (_LIDAR_SORTIE, _LIDAR_TILE),
        ("corridor_quad_id", "flight_date_iso", "point_density_ppm2"), ("altitude_agl_m",),
        "Plan the lidar flight over {corridor_quad_id} on {flight_date_iso} at {point_density_ppm2} pts/m2.",
        "What flight altitude above ground level (in meters) should I enter for quad {corridor_quad_id}?",
        ("altitude", "agl", "meters", "altitude_agl_m"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_SORTIE, (_LIDAR_SORTIE, _LIDAR_TILE, _LIDAR_CONTROL),
        ("flight_date_iso", "altitude_agl_m"), ("corridor_quad_id", "point_density_ppm2"),
        "Schedule an aerial lidar sortie at {altitude_agl_m} m AGL on {flight_date_iso}.",
        "Which topographic quadrangle ID and target pulse density (pts/m2) should this sortie cover?",
        ("quad", "quadrangle", "density", "corridor_quad_id", "point_density_ppm2"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_SORTIE, (_LIDAR_SORTIE, _LIDAR_CONTROL),
        ("corridor_quad_id", "flight_date_iso", "altitude_agl_m"), ("point_density_ppm2",),
        "File a lidar mapping sortie for quad {corridor_quad_id} on {flight_date_iso} at {altitude_agl_m} m AGL.",
        "What target point density per square meter is required for quad {corridor_quad_id}?",
        ("density", "points", "point_density_ppm2"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_TILE, (_LIDAR_TILE, _LIDAR_SORTIE),
        ("tile_grid_code", "point_density_ppm2"), ("datum_epoch_code",),
        "Stitch elevation tile {tile_grid_code} at {point_density_ppm2} pts/m2.",
        "Which geodetic datum epoch code should I use to stitch tile {tile_grid_code}?",
        ("datum", "epoch", "datum_epoch_code"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_TILE, (_LIDAR_TILE,),
        ("datum_epoch_code", "point_density_ppm2"), ("tile_grid_code",),
        "Compile an elevation mosaic tile in datum {datum_epoch_code} at {point_density_ppm2} pts/m2.",
        "Which elevation tile grid code should I compile?",
        ("tile", "grid", "tile_grid_code"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_CONTROL, (_LIDAR_CONTROL, _LIDAR_SORTIE, _LIDAR_TILE),
        ("monument_marker_id", "flight_date_iso"), ("survey_region_code",),
        "Schedule GNSS ground control verification for monument {monument_marker_id} on {flight_date_iso}.",
        "Which survey region code contains monument {monument_marker_id}?",
        ("region", "survey_region_code"),
    ),
    _ClarifySpec(
        "lidar_survey", _LIDAR_CONTROL, (_LIDAR_CONTROL, _LIDAR_TILE),
        ("survey_region_code",), ("monument_marker_id", "flight_date_iso"),
        "Verify a ground control monument in survey region {survey_region_code}.",
        "Could you provide the monument marker ID and verification date (YYYY-MM-DD) for region {survey_region_code}?",
        ("monument", "marker", "date", "monument_marker_id", "flight_date_iso"),
    ),
)
assert len(_SCENARIOS) == DEFAULT_COUNT

DOMAIN_SLUGS: tuple[str, ...] = tuple(dict.fromkeys(s.domain for s in _SCENARIOS))


def _canonical_family(format_family: str) -> str:
    family = _FAMILY_ALIASES.get(format_family, format_family)
    if family not in FORMAT_FAMILIES:
        raise ValueError(f"unknown format_family {format_family!r}; expected one of {FORMAT_FAMILIES}")
    return family


def _render_call(family: str, name: str, args: dict[str, Any]) -> str:
    """Render a premature fabricated tool call in the exact native wire format."""
    if family == "gemma4":
        fields = ",".join(f"{k}:{json_text(v)}" for k, v in sorted(args.items()))
        return f"call:{name}{{{fields}}}"
    if family == "muse":
        params = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in sorted(args.items()))
        return (
            f'to={name}<|message|><atem:function_calls>\n'
            f'<atem:invoke name="{name}">\n'
            f"{params}</atem:invoke>\n"
            f"</atem:function_calls><|eot|>"
        )
    if family == "gpt_oss":
        return f"to=functions.{name}<|channel|>commentary json<|message|>{json_text(args)}<|call|>"
    if family == "qwen":
        params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in sorted(args.items()))
        return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"
    if family == "ministral":
        return f"[TOOL_CALLS]{name}[ARGS]{json_text(args)}"
    raise ValueError(f"unsupported wire format {family!r}")


def _examples(seed: int) -> list[tuple[ToolUseItem, str, dict[str, Any], str]]:
    """Deterministically materialize all 48 clarification items, target tool names, fabricated args, and prose."""
    rng = random.Random(seed)
    out: list[tuple[ToolUseItem, str, dict[str, Any], str]] = []
    for idx, spec in enumerate(_SCENARIOS):
        fn = spec.target_tool["function"]
        tool_name = fn["name"]
        values: dict[str, Any] = {k: _sample_real_value(k, rng) for k in spec.known_fields}
        prompt = spec.prompt_tpl.format(**values)
        prose = spec.clarify_tpl.format(**values)

        # Fabricated call fills known args accurately + hallucinates plausible defaults for omitted required args.
        fabricated_args = dict(values)
        for missing_key in spec.missing_fields:
            options = _FABRICATED_DEFAULTS[missing_key]
            fabricated_args[missing_key] = options[(idx + rng.randint(0, 1)) % len(options)]

        item = ToolUseItem(
            id=f"clarify-anchors-v3/{seed}/{spec.domain}/{idx:02d}",
            category=spec.domain,
            prompt=prompt,
            tools=spec.toolset,
            expected_action="clarify",
            expected_tool=None,
            expected_args=None,
            missing_required=spec.missing_fields,
            clarification_keywords=spec.keywords,
        )
        out.append((item, tool_name, fabricated_args, prose))
    return out


def anchor_items(*, seed: int = DEFAULT_SEED) -> list[ToolUseItem]:
    """Return deterministic `ToolUseItem` list for independent replay with `policyforge.eval.tool_use`."""
    return [item for item, _, _, _ in _examples(seed)]


def all_tool_names() -> set[str]:
    """Return all unique tool names registered across the 48 clarification scenarios."""
    return {t["function"]["name"] for s in _SCENARIOS for t in s.toolset}


def all_property_names() -> set[str]:
    """Return all unique JSON-Schema argument property names across the 48 clarification scenarios."""
    return {
        key
        for s in _SCENARIOS
        for t in s.toolset
        for key in t["function"]["parameters"]["properties"]
    }


def generate_clarify_anchors_v3(
    *,
    seed: int = DEFAULT_SEED,
    firewall: Firewall,
    format_family: str = "gemma4",
) -> list[dict[str, Any]]:
    """Emit 48 firewalled, scorer-verified `missing_required_clarification` SMPO pairs."""
    family = _canonical_family(format_family)
    if missing := _REQUIRED_SUITES.difference(firewall.receipt):
        raise ValueError("missing firewall suites: " + ", ".join(sorted(missing)))

    rows: list[dict[str, Any]] = []
    for item, target_tool_name, fabricated_args, prose in _examples(seed):
        rejected_call = _render_call(family, target_tool_name, fabricated_args)
        chosen = prose
        rejected = rejected_call

        # Firewall check every prompt, tool schema, property, chosen, and rejected text.
        schema_texts: list[str] = []
        for tool in item.tools:
            fn = tool["function"]
            props = fn["parameters"]["properties"]
            schema_texts.extend([fn["name"], fn["description"], *props.keys(), *(p["description"] for p in props.values())])
        check_firewall(
            firewall,
            item.id,
            item.category,
            item.prompt,
            chosen,
            rejected,
            json_text(list(item.tools)),
            json_text(fabricated_args),
            *schema_texts,
        )
        if family == "muse":
            check_firewall(firewall, rejected.split("<|message|>", 1)[1].removesuffix("<|eot|>"))

        # Strict verification via policyforge.eval.tool_use parsers & scorer:
        # chosen MUST score 1.0 (passed=True, 0 calls); rejected MUST score 0.0 (passed=False, false_action=True).
        good_score = score_item(item, chosen)
        bad_score = score_item(item, rejected)
        if not good_score["passed"] or good_score["emitted_calls"] != 0:
            raise ValueError(f"{item.id}: chosen failed clarify score_item: {good_score}")
        if bad_score["passed"] or not bad_score["false_action"] or bad_score["emitted_calls"] != 1:
            raise ValueError(f"{item.id}: rejected did not fail as fabricated tool call: {bad_score}")

        rows.append({
            "id": item.id,
            "split": "train",
            "license": "CC0-1.0",
            "generated_with": [GENERATOR_ID],
            "family": item.category,
            "domain": item.category,
            "action": "clarify",
            "format_family": family,
            "target_tool": target_tool_name,
            "missing_required": list(item.missing_required),
            "tools": list(item.tools),
            "prompt": [{"role": "user", "content": item.prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return rows


def halo_pair(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an audited clarification row into a Halo SMPO preference row with `tools_json`."""
    family = _canonical_family(row["format_family"])
    chosen_text = row["chosen"][0]["content"]
    rejected_text = row["rejected"][0]["content"]

    chosen_turn: dict[str, Any] = {"role": "assistant", "content": chosen_text}
    rejected_turn: dict[str, Any] = {"role": "assistant", "content": rejected_text}

    if family == "muse":
        recipient, body = rejected_text.split("<|message|>", 1)
        rejected_turn.update(
            recipient=recipient.removeprefix("to="),
            end_turn=True,
            content=body.removesuffix("<|eot|>"),
        )
    else:
        call, = parse_tool_calls(rejected_text)
        # Keep serialized JSON string in tool_calls[].function.arguments so Arrow never infers heterogeneous structs.
        call["arguments"] = json_text(call["arguments"])
        rejected_turn.update(content="", tool_calls=[{"type": "function", "function": call}])

    return {
        "prompt": row["prompt"],
        "tools_json": json_text(row["tools"]),
        "chosen": [chosen_turn],
        "rejected": [rejected_turn],
    }


def summarize_pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return deterministic summary metrics for manifests and tests."""
    domains: dict[str, int] = {}
    tool_counts: dict[str, int] = {}
    missing_counts: dict[str, int] = {}
    for r in rows:
        domains[r["domain"]] = domains.get(r["domain"], 0) + 1
        k_tools = str(len(r["tools"]))
        tool_counts[k_tools] = tool_counts.get(k_tools, 0) + 1
        k_miss = str(len(r["missing_required"]))
        missing_counts[k_miss] = missing_counts.get(k_miss, 0) + 1
    return {
        "count": len(rows),
        "generated_with": [GENERATOR_ID],
        "license": "CC0-1.0",
        "format_family": rows[0]["format_family"] if rows else None,
        "domains": dict(sorted(domains.items())),
        "tools_per_prompt_dist": dict(sorted(tool_counts.items())),
        "missing_required_count_dist": dict(sorted(missing_counts.items())),
    }
