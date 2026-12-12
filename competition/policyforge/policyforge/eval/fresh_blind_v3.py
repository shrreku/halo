"""fresh_blind_v3: an independently authored, seed-parameterised, offline blind B1 benchmark.

Twenty-four original administrative and regulatory process families, each issued four amendments per seed,
give 96 amendments per seed. Every amendment belongs to one of five strata (equal weight in the primary
endpoint, `macro_b1_by_stratum`):

1. ``routine_eligibility``       threshold, inclusivity, status-set and document-requirement edits;
2. ``numeric_units_bands``       marginal brackets, unit conversion, per-started vs pro-rata, prorated fees;
3. ``periodic_windows``          rolling windows, fixed-period resets, cooldowns, rotations (bounded loops);
4. ``exception_precedence``      waivers, disqualifiers, nested overrides and precedence flips;
5. ``optional_field_invariance`` optional fields present or absent, with ALLOW/DENY strictly counterbalanced
                                 against the presence of an irrelevant optional field.

Each family rotates out one stratum per seed (``(family_index + seed) % 5``), so a seed holds 19 or 20
amendments per stratum. Variants, limits, rates, windows and status sets are drawn from a
``random.Random`` keyed by suite, seed, family and slot, so any seed (101/202/303 or a hidden one)
regenerates deterministically, offline, with no model or API in the loop.

Ground truth is execution: witness cases are selected by running the authored reference programs, and
``verify_fresh_blind_suite`` re-executes every reference inside the C1 sandbox through the B1 scorer
(forward and reversed case order) and checks every declared witness decision. The suite is sealed by
SHA-256 over this generator's source, every compiler prompt, every reference program, every witness set
and the seed manifest. Amendments use split ``heldout`` so training builders refuse them.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from policyforge.rules import same_output
from policyforge.rules.sandbox import SAFE_BUILTINS
from policyforge.world.types import Amendment, CasePair, Field, PolicyVersion

SUITE = "fresh-blind-v3"
GENERATOR_VERSION = "fresh_blind_v3/1"
DEFAULT_SEEDS = (101, 202, 303)
STRATA = ("routine_eligibility", "numeric_units_bands", "periodic_windows", "exception_precedence",
          "optional_field_invariance")
PAIRS_PER_AMENDMENT = 24
AMENDMENTS_PER_FAMILY = 4
SHORTCUT_CEILING = 0.55
BINARY = ["allow", "deny"]
NUMBER = ["number"]
_MAX_SAMPLES = 20000
_ABSENT = object()


# --------------------------------------------------------------------------------------------------------
# Families: 24 original process domains. Each tuple names the public fields one family's policies use.
# --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Family:
    key: str
    title: str
    authority: str
    request: str
    metric: tuple   # (field, description, unit, lo, hi, step, "max" | "min")
    status: tuple   # (field, description, five values)
    doc: tuple      # (field, clause that is true when the flag is set)
    qty: tuple      # (field, description, small unit, big unit, small units per big unit, charge noun)
    event: tuple    # (noun, field slug)
    waiver: tuple   # (field, clause)
    disq: tuple     # (field, clause)
    note: tuple     # optional, irrelevant (field, description, sample values)
    count: tuple    # optional, absent means zero (field, description)


FAMILIES: tuple[Family, ...] = (
    Family("municipal_zoning_permits", "Municipal zoning variance permits", "The zoning board",
           "variance application",
           ("lot_coverage_pct", "lot coverage", "percent", 20, 90, 1, "max"),
           ("zone_class", "zone class", ["R1", "R2", "R3", "C1", "M1"]),
           ("has_site_survey", "a stamped site survey is on file"),
           ("parcel_area_m2", "parcel area", "square metres", "hectare", 10000, "review fee"),
           ("pre-application meeting", "meeting"),
           ("disaster_rebuild", "the structure is being rebuilt after a declared disaster"),
           ("open_code_violation", "the parcel has an open code violation"),
           ("architect_phone", "Architect's phone number", ["+1-555-0101", "+1-555-0177", "+1-555-0190"]),
           ("prior_variance_denials", "Number of earlier variance denials for the parcel")),
    Family("maritime_port_berthing", "Harbour berth assignment", "The harbour master", "berthing request",
           ("vessel_length_m", "vessel length overall", "metres", 60, 400, 5, "max"),
           ("vessel_type", "vessel type", ["container", "bulk", "tanker", "ro_ro", "cruise"]),
           ("pilot_booked", "a licensed pilot is booked"),
           ("cargo_mass_kg", "declared cargo mass", "kilograms", "tonne", 1000, "wharfage charge"),
           ("berth slot", "berth_slot"),
           ("storm_refuge", "the vessel is seeking refuge from a declared storm"),
           ("unpaid_port_dues", "the operator owes overdue port dues"),
           ("agent_email", "Shipping agent's e-mail address", ["ops@agent-a.example", "berths@agent-b.example"]),
           ("prior_berth_incidents", "Number of recorded berthing incidents for the vessel")),
    Family("clinical_trial_enrollment", "Clinical trial enrollment screening", "The trial coordinator",
           "enrollment request",
           ("egfr_ml_min", "estimated glomerular filtration rate", "mL/min", 15, 120, 1, "min"),
           ("referral_source", "referral source",
            ["primary_care", "specialist", "self_referral", "registry", "community_clinic"]),
           ("consent_signed", "signed informed consent is on file"),
           ("travel_distance_m", "round-trip travel distance", "metres", "kilometre", 1000,
            "travel reimbursement"),
           ("screening visit", "screening_visit"),
           ("compassionate_use", "an approved compassionate-use protocol covers the participant"),
           ("in_other_trial", "the participant is enrolled in another interventional trial"),
           ("preferred_contact_time", "Preferred time of day for contact", ["morning", "afternoon", "evening"]),
           ("prior_serious_adverse_events", "Number of serious adverse events reported for the participant")),
    Family("library_interloan_quotas", "Interlibrary loan quotas", "The interlibrary loan desk", "loan request",
           ("outstanding_fines_usd", "outstanding fines", "USD", 0, 80, 1, "max"),
           ("patron_type", "patron type", ["undergraduate", "graduate", "faculty", "alumni", "community"]),
           ("card_valid", "the patron's library card is valid"),
           ("parcel_weight_g", "shipping parcel weight", "grams", "kilogram", 1000, "courier charge"),
           ("interlibrary loan", "loan"),
           ("research_exemption", "a dean's research exemption is on file"),
           ("lost_item_on_record", "the patron has an unreplaced lost item on record"),
           ("pickup_note", "Free-text note for the pickup desk",
            ["call on arrival", "hold at front desk", "no preference"]),
           ("prior_late_returns", "Number of late returns in the patron's history")),
    Family("agricultural_subsidy_claims", "Agricultural conservation subsidy claims", "The farm subsidy office",
           "subsidy claim",
           ("soil_erosion_index", "soil erosion index", "points", 0, 100, 1, "max"),
           ("crop_group", "crop group", ["cereal", "oilseed", "pulse", "horticulture", "fodder"]),
           ("land_title_verified", "the land title has been verified"),
           ("cover_crop_area_m2", "cover-crop area", "square metres", "hectare", 10000, "conservation payment"),
           ("conservation claim", "claim"),
           ("drought_declared", "a regional drought declaration is active"),
           ("fraud_finding", "the farm has an upheld subsidy-fraud finding"),
           ("cooperative_id", "Farm cooperative membership number", ["COOP-118", "COOP-402", "COOP-977"]),
           ("prior_inspection_failures", "Number of failed field inspections")),
    Family("commercial_drone_airspace", "Commercial drone airspace authorizations", "The airspace authority",
           "flight authorization request",
           ("max_altitude_m", "planned maximum altitude", "metres", 30, 150, 1, "max"),
           ("airspace_class", "airspace class", ["class_g", "class_e", "class_d", "class_c", "heliport_buffer"]),
           ("pilot_certified", "the remote pilot holds a valid certificate"),
           ("flight_minutes", "planned flight time", "minutes", "hour", 60, "airspace usage fee"),
           ("authorized flight", "flight"),
           ("public_safety_mission", "the flight is a public-safety mission"),
           ("temporary_restriction_active", "a temporary flight restriction covers the area"),
           ("operator_callsign", "Operator radio callsign", ["SKY-12", "DRN-40", "AERO-7"]),
           ("prior_airspace_incursions", "Number of recorded airspace incursions by the operator")),
    Family("museum_artifact_loans", "Museum artifact loans", "The collections committee", "loan request",
           ("venue_humidity_pct", "venue relative humidity", "percent", 30, 80, 1, "max"),
           ("borrower_type", "borrower type",
            ["national_museum", "university_gallery", "private_foundation", "touring_exhibition",
             "municipal_archive"]),
           ("condition_report_filed", "a signed condition report is filed"),
           ("crate_mass_kg", "packed crate mass", "kilograms", "tonne", 1000, "handling charge"),
           ("artifact loan", "artifact_loan"),
           ("cultural_exchange_waiver", "the director has granted a cultural-exchange waiver"),
           ("unresolved_damage_claim", "the borrower has an unresolved damage claim"),
           ("exhibition_title", "Working title of the exhibition",
            ["Rivers of Bronze", "Paper Cities", "Night Gardens"]),
           ("prior_condition_disputes", "Number of earlier condition disputes with the borrower")),
    Family("customs_tariff_exemptions", "Customs tariff exemption claims", "The customs office", "exemption claim",
           ("declared_value_usd", "declared consignment value", "USD", 100, 5000, 50, "max"),
           ("origin_regime", "origin preference regime",
            ["fta_partner", "gsp_beneficiary", "mfn_only", "ldc_preference", "customs_union"]),
           ("origin_certificate", "a certificate of origin is attached"),
           ("gross_mass_kg", "gross shipment mass", "kilograms", "tonne", 1000, "inspection levy"),
           ("exemption filing", "exemption_filing"),
           ("humanitarian_consignment", "the consignment is a registered humanitarian shipment"),
           ("antidumping_order", "the goods fall under an anti-dumping order"),
           ("broker_reference", "Customs broker's internal reference", ["BRK-2210", "BRK-0937", "BRK-7781"]),
           ("prior_misdeclarations", "Number of misdeclaration findings against the importer")),
    Family("municipal_water_rationing", "Municipal water rationing", "The water utility", "irrigation request",
           ("daily_use_litres", "average daily household water use", "litres", 100, 600, 10, "max"),
           ("property_type", "property type",
            ["single_family", "multi_unit", "commercial", "institutional", "allotment"]),
           ("smart_meter", "a smart meter is installed"),
           ("tank_refill_litres", "requested tanker refill volume", "litres", "cubic metre", 1000,
            "delivery charge"),
           ("irrigation slot", "irrigation_slot"),
           ("medical_need", "a medical-need certificate is registered"),
           ("leak_violation", "the property has an open leak violation"),
           ("meter_serial", "Serial number of the water meter", ["WM-55120", "WM-88301", "WM-10293"]),
           ("prior_rationing_warnings", "Number of rationing warnings issued to the property")),
    Family("university_grant_overhead", "University grant overhead approvals", "The research finance office",
           "budget request",
           ("indirect_rate_pct", "requested indirect-cost rate", "percent", 10, 70, 1, "max"),
           ("sponsor_type", "sponsor type", ["federal", "state", "foundation", "industry", "international"]),
           ("compliance_training_current", "the principal investigator's compliance training is current"),
           ("instrument_minutes", "shared-instrument time", "minutes", "hour", 60, "instrument recharge"),
           ("budget revision", "budget_revision"),
           ("provost_cost_share", "the provost has approved a cost-share waiver"),
           ("open_audit_finding", "the project has an open audit finding"),
           ("department_code", "Administrative department code", ["CHEM-02", "BIO-11", "PHYS-07"]),
           ("prior_late_reports", "Number of late financial reports on the investigator's record")),
    Family("energy_demand_response", "Grid demand-response enrollment", "The grid operator", "enrollment request",
           ("curtailable_kw", "curtailable load", "kW", 50, 2000, 10, "min"),
           ("customer_segment", "customer segment",
            ["industrial", "commercial", "municipal", "agricultural", "aggregator"]),
           ("interval_meter", "an interval meter is installed"),
           ("curtailed_kwh", "energy curtailed during the event", "kWh", "MWh", 1000, "incentive payment"),
           ("curtailment event", "curtailment"),
           ("grid_emergency", "a grid emergency has been declared"),
           ("meter_tamper_flag", "the site carries a meter-tampering flag"),
           ("account_manager", "Name of the assigned account manager", ["R. Okafor", "L. Brandt", "S. Iyer"]),
           ("prior_nonperformance", "Number of earlier events where the site failed to curtail")),
    Family("railway_hazmat_routing", "Railway hazardous-freight routing", "The rail dispatch office",
           "routing request",
           ("tank_pressure_kpa", "tank car test pressure", "kPa", 100, 900, 10, "max"),
           ("hazard_class", "hazard class", ["gas", "flammable_liquid", "toxic", "corrosive", "miscellaneous"]),
           ("emergency_guide_onboard", "an emergency response guide is on board"),
           ("consignment_mass_kg", "consignment mass", "kilograms", "tonne", 1000, "hazmat surcharge"),
           ("routed shipment", "routed_shipment"),
           ("national_security_shipment", "the shipment is designated a national-security movement"),
           ("tunnel_restriction", "the route passes a restricted tunnel"),
           ("shipper_contact", "Shipper's 24-hour contact line", ["+1-555-0142", "+1-555-0108", "+1-555-0163"]),
           ("prior_placard_violations", "Number of placarding violations by the shipper")),
    Family("food_truck_vending", "Food truck vending permits", "The street vending office",
           "vending permit request",
           ("inspection_score", "latest health inspection score", "points", 60, 100, 1, "min"),
           ("vending_zone", "vending zone",
            ["downtown_core", "waterfront", "university_district", "industrial_park", "suburban_market"]),
           ("food_handler_card", "the operator holds a food handler card"),
           ("generator_minutes", "generator run time", "minutes", "hour", 60, "power hookup charge"),
           ("vending day", "vending_day"),
           ("festival_permit", "the truck is part of a permitted festival"),
           ("health_suspension", "the truck is under a health-code suspension"),
           ("social_handle", "Social media handle of the truck", ["@tacotrail", "@dumplingdash", "@grillgo"]),
           ("prior_noise_complaints", "Number of noise complaints against the truck")),
    Family("wildlife_hunting_tags", "Wildlife hunting tag allocation", "The wildlife agency", "tag application",
           ("education_hours", "completed hunter-education hours", "hours", 4, 40, 1, "min"),
           ("management_unit", "game management unit",
            ["northern_forest", "river_valley", "high_plateau", "coastal_marsh", "southern_range"]),
           ("safety_card", "the applicant holds a firearm safety card"),
           ("carcass_mass_g", "carcass mass at check-in", "grams", "kilogram", 1000, "processing fee"),
           ("tag draw entry", "tag_draw"),
           ("landowner_preference", "the applicant qualifies for a landowner preference tag"),
           ("wildlife_conviction", "the applicant has a wildlife-law conviction within the bar period"),
           ("guide_license", "Licence number of the hunting guide", ["GL-3301", "GL-0715", "GL-9024"]),
           ("prior_tag_forfeitures", "Number of tags previously forfeited by the applicant")),
    Family("telehealth_licensing", "Cross-border telehealth practice licences", "The licensing board",
           "practice request",
           ("supervised_months", "months of supervised practice", "months", 6, 60, 1, "min"),
           ("compact_status", "home jurisdiction's compact status",
            ["full_member", "partial_member", "reciprocity_only", "non_member", "pending_member"]),
           ("malpractice_cover", "malpractice insurance is in force"),
           ("consult_minutes", "billed consultation time", "minutes", "hour", 60, "licence surcharge"),
           ("cross-border consultation", "consultation"),
           ("public_health_emergency", "a public-health emergency is declared"),
           ("board_discipline", "the clinician is under board disciplinary action"),
           ("preferred_language", "Clinician's preferred correspondence language", ["en", "es", "fr"]),
           ("prior_patient_complaints", "Number of substantiated patient complaints")),
    Family("public_housing_transfers", "Public housing transfer requests", "The housing authority",
           "transfer request",
           ("income_pct_ami", "household income as a share of area median income", "percent", 20, 120, 1, "max"),
           ("household_category", "household category",
            ["senior", "disability", "family", "single_adult", "veteran"]),
           ("income_verified", "household income has been verified"),
           ("ramp_length_cm", "requested accessibility ramp length", "centimetres", "metre", 100,
            "modification subsidy"),
           ("unit transfer", "transfer"),
           ("displacement_emergency", "the household is displaced by an emergency"),
           ("eviction_for_cause", "the household has a for-cause eviction on record"),
           ("caseworker_note", "Caseworker's free-text remark",
            ["prefers ground floor", "call before visit", "no remarks"]),
           ("prior_lease_violations", "Number of recorded lease violations")),
    Family("film_location_permits", "Film location permits", "The film office", "location permit request",
           ("crew_size", "crew size on location", "people", 5, 150, 1, "max"),
           ("location_type", "location type",
            ["public_park", "city_street", "historic_district", "transit_station", "waterfront_pier"]),
           ("liability_insurance", "liability insurance is on file"),
           ("closure_minutes", "street closure time", "minutes", "hour", 60, "closure fee"),
           ("shoot day", "shoot_day"),
           ("mayoral_priority", "the production has mayoral priority status"),
           ("unpaid_permit_fees", "the production company owes unpaid permit fees"),
           ("production_title", "Working title of the production",
            ["Harbor Lights", "The Ninth Floor", "Glass Orchard"]),
           ("prior_neighbor_complaints", "Number of neighbour complaints from earlier shoots")),
    Family("pharmacy_refill_controls", "Pharmacy controlled-refill checks", "The pharmacy", "refill request",
           ("days_since_fill", "days since the last fill", "days", 5, 60, 1, "min"),
           ("drug_schedule", "drug schedule",
            ["schedule_ii", "schedule_iii", "schedule_iv", "schedule_v", "unscheduled"]),
           ("prescription_valid", "a valid prescription is on file"),
           ("dispensed_mg", "total dispensed amount", "milligrams", "gram", 1000, "compounding fee"),
           ("refill pickup", "refill"),
           ("hospice_patient", "the patient is enrolled in hospice care"),
           ("monitoring_alert", "the prescription monitoring program shows an active alert"),
           ("insurance_group", "Insurance group code", ["GRP-110", "GRP-547", "GRP-902"]),
           ("prior_early_refills", "Number of earlier early-refill requests")),
    Family("school_transport_eligibility", "School transport eligibility", "The district transport office",
           "transport request",
           ("walk_distance_m", "walking distance from home to school", "metres", 400, 5000, 50, "min"),
           ("grade_band", "grade band", ["pre_k", "elementary", "middle", "high", "special_program"]),
           ("residency_proof", "proof of residency is on file"),
           ("route_extension_m", "requested route extension", "metres", "kilometre", 1000,
            "route extension cost"),
           ("route change", "route_change"),
           ("hazardous_route", "the walking route is designated hazardous"),
           ("transport_suspension", "the student is suspended from district transport"),
           ("guardian_email", "Guardian's e-mail address", ["guardian1@mail.example", "parent@home.example"]),
           ("prior_conduct_reports", "Number of bus conduct reports for the student")),
    Family("airport_noise_curfew", "Airport night-curfew movements", "The airport operator",
           "night movement request",
           ("noise_epndb", "certified noise level", "EPNdB", 80, 105, 1, "max"),
           ("aircraft_category", "aircraft category",
            ["narrowbody", "widebody", "regional_jet", "turboprop", "freighter"]),
           ("slot_confirmed", "a night slot is confirmed"),
           ("landing_mass_kg", "maximum landing mass", "kilograms", "tonne", 1000, "landing charge"),
           ("night movement", "night_movement"),
           ("medical_evacuation", "the flight is a medical evacuation"),
           ("curfew_sanction", "the operator is under a repeat-curfew-breach sanction"),
           ("ground_handler", "Ground handling company", ["Apron One", "SkyServ", "Ramp Partners"]),
           ("prior_curfew_breaches", "Number of curfew breaches by the operator this year")),
    Family("groundwater_well_permits", "Groundwater extraction permits", "The water resources board",
           "extraction request",
           ("well_depth_m", "well depth", "metres", 20, 300, 5, "max"),
           ("aquifer_zone", "aquifer zone", ["recharge_area", "confined", "alluvial", "coastal", "karst"]),
           ("hydrogeology_report", "a hydrogeology report is filed"),
           ("extraction_litres", "requested extraction volume", "litres", "cubic metre", 1000, "extraction levy"),
           ("extraction allocation", "allocation"),
           ("municipal_supply_need", "the water serves a municipal supply shortfall"),
           ("saltwater_alert", "a saltwater-intrusion alert is active for the zone"),
           ("driller_license", "Licence number of the well driller", ["DR-4410", "DR-1287", "DR-6603"]),
           ("prior_meter_faults", "Number of reported flow-meter faults")),
    Family("event_crowd_safety", "Public event crowd-safety permits", "The events safety unit",
           "event permit request",
           ("expected_attendance", "expected attendance", "people", 500, 40000, 100, "max"),
           ("venue_type", "venue type", ["stadium", "open_field", "convention_hall", "street_festival", "beach"]),
           ("crowd_plan_approved", "a crowd management plan is approved"),
           ("fencing_m", "temporary fencing length", "metres", "kilometre", 1000, "barrier rental charge"),
           ("event date booking", "event_date"),
           ("national_celebration", "the event is a designated national celebration"),
           ("prior_crush_incident", "the organizer had a crowd-crush incident"),
           ("promoter_website", "Promoter's website", ["https://promo-a.example", "https://live-b.example"]),
           ("prior_capacity_breaches", "Number of earlier capacity breaches by the organizer")),
    Family("coastal_fishing_trips", "Coastal fishing trip declarations", "The fisheries authority",
           "trip declaration",
           ("engine_power_kw", "vessel engine power", "kW", 20, 600, 5, "max"),
           ("gear_type", "fishing gear", ["longline", "trawl", "gillnet", "pot_trap", "handline"]),
           ("vms_active", "the vessel monitoring system is active"),
           ("landed_catch_kg", "landed catch", "kilograms", "tonne", 1000, "landing levy"),
           ("fishing trip", "fishing_trip"),
           ("research_charter", "the trip is chartered for fisheries research"),
           ("iuu_listed", "the vessel is on an illegal-fishing list"),
           ("skipper_nickname", "Skipper's radio nickname", ["Gull", "Anchor", "Breeze"]),
           ("prior_bycatch_reports", "Number of bycatch reports against the vessel")),
    Family("spectrum_temporary_assignments", "Temporary radio spectrum assignments", "The spectrum regulator",
           "assignment request",
           ("transmit_power_dbm", "transmit power", "dBm", 10, 60, 1, "max"),
           ("band_segment", "band segment", ["uhf_lower", "uhf_upper", "l_band", "s_band", "c_band"]),
           ("interference_study", "an interference study is filed"),
           ("bandwidth_khz", "occupied bandwidth", "kHz", "MHz", 1000, "assignment fee"),
           ("temporary assignment", "assignment"),
           ("disaster_relief_network", "the network supports disaster relief"),
           ("harmful_interference_finding", "the applicant has an upheld harmful-interference finding"),
           ("site_contact", "On-site technical contact", ["N. Haddad", "P. Lindqvist", "T. Moreau"]),
           ("prior_interference_complaints", "Number of interference complaints on record")),
)

_PLURAL = {"MWh": "MWh", "MHz": "MHz", "cubic metre": "cubic metres", "mL/min": "mL/min"}


def _plural(word: str) -> str:
    return _PLURAL.get(word, word + "s")


def _a(phrase: str, capital: bool = False) -> str:
    article = "an" if phrase[:1].lower() in "aeiou" else "a"
    return f"{article.capitalize() if capital else article} {phrase}"


def _fewer(k: int, plural: str) -> str:
    return f"no approved {plural}" if k == 1 else f"fewer than {k} approved {plural}"


def _ticks(values: Iterable) -> str:
    items = [f"`{value}`" for value in values]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


# --------------------------------------------------------------------------------------------------------
# Draft: one amendment before witness selection.
# --------------------------------------------------------------------------------------------------------

@dataclass
class _Draft:
    variant: str
    edit_kind: str
    old_text: str
    new_text: str
    fields: list[Field]
    outputs: list
    old_code: str
    new_code: str
    generators: dict          # field -> callable(rng) -> value or _ABSENT
    balance_field: str | None = None
    balance_values: tuple = ()


class _Fields:
    """Field declarations and samplers for one family."""

    def __init__(self, fam: Family):
        self.fam = fam

    def metric(self, focus: Sequence[int]):
        name, desc, unit, lo, hi, step, _ = self.fam.metric
        values = list(range(lo, hi + 1, step))

        def draw(rng):
            if focus and rng.random() < 0.65:
                anchor = rng.choice(list(focus))
                return min(hi, max(lo, anchor + step * rng.randint(-6, 6)))
            return rng.choice(values)
        return Field(name, "int", f"{desc[0].upper()}{desc[1:]}, in {unit}.", unit=unit), draw

    def status(self):
        name, desc, values = self.fam.status
        return Field(name, "enum", f"{desc[0].upper()}{desc[1:]}.", values=list(values)), \
            (lambda rng: rng.choice(values))

    def flag(self, spec: tuple, p_true: float = 0.6):
        name, clause = spec
        return Field(name, "bool", f"True when {clause}."), (lambda rng: rng.random() < p_true)

    def qty(self, focus: Sequence[int] = ()):
        name, desc, small, big, factor, _ = self.fam.qty
        step = factor // 100 if factor % 100 == 0 else factor // 10
        top = factor * 12

        def draw(rng):
            if focus and rng.random() < 0.6:
                anchor = rng.choice(list(focus))
                value = anchor + step * rng.randint(-40, 40)
                return min(top, max(step, value - value % step))
            return step * rng.randint(1, top // step)
        return Field(name, "int", f"{desc[0].upper()}{desc[1:]}, in {small}.", unit=small), draw, step

    def day(self):
        noun = self.fam.event[0]
        return Field("request_day", "int",
                     f"Day number of the requested {noun}, counted from day 0 of the programme year."), \
            (lambda rng: rng.randint(120, 364))

    def note(self):
        name, desc, values = self.fam.note
        return Field(name, "str", f"{desc}. Optional; may be absent."), tuple(values)

    def count(self, p_present: float = 0.65):
        name, desc = self.fam.count

        def draw(rng):
            return rng.randint(0, 5) if rng.random() < p_present else _ABSENT
        return Field(name, "int", f"{desc}. Optional; may be absent."), draw


def _metric_cond(fam: Family, limit: int, inclusive: bool = True) -> tuple[str, str]:
    name, desc, unit, *_, direction = fam.metric
    if direction == "max":
        word, op = ("at most", "<=") if inclusive else ("below", "<")
    else:
        word, op = ("at least", ">=") if inclusive else ("above", ">")
    return f"the {desc} (`{name}`) is {word} {limit} {unit}", f'case["{name}"] {op} {limit}'


def _mid_limit(fam: Family, rng: random.Random, low: float = 0.35, high: float = 0.65) -> int:
    _, _, _, lo, hi, step, _ = fam.metric
    span = (hi - lo) // step
    return lo + step * rng.randint(int(span * low), int(span * high))


def _shift(fam: Family, limit: int, steps: int, relax: bool) -> int:
    """Move a metric limit `steps` grid steps in the relaxing or tightening direction."""
    _, _, _, lo, hi, step, direction = fam.metric
    sign = 1 if (direction == "max") == relax else -1
    return min(hi - step, max(lo + step, limit + sign * steps * step))


def _subset(values: Sequence, rng: random.Random, size: int) -> list:
    """`size` distinct values, kept in declaration order."""
    chosen = set(rng.sample(list(values), size))
    return [value for value in values if value in chosen]


def _code(*lines: str) -> str:
    return "def decide(case):\n" + "\n".join("    " + line for line in lines) + "\n"


# ---------------------------------- stratum 1: routine eligibility ----------------------------------------

def _routine(fam: Family, rng: random.Random) -> _Draft:
    fields = _Fields(fam)
    status_name, status_desc, values = fam.status
    doc_name, doc_clause = fam.doc
    limit = _mid_limit(fam, rng)
    allowed = _subset(values, rng, 3)
    variant = rng.choice(["threshold", "status_set", "document"])
    relax = rng.random() < 0.5
    old = {"limit": limit, "inclusive": True, "allowed": allowed, "doc": True}
    new = dict(old)
    if variant == "threshold":
        new["limit"] = _shift(fam, limit, rng.randint(3, 7), relax)
        new["inclusive"] = rng.random() < 0.7
    elif variant == "status_set":
        if relax:
            added = rng.choice([value for value in values if value not in allowed])
            new["allowed"] = [value for value in values if value in allowed or value == added]
        else:
            drop = rng.choice(allowed)
            new["allowed"] = [v for v in allowed if v != drop]
    else:
        old["doc"], new["doc"] = (True, False) if relax else (False, True)

    def render(spec):
        cond_text, cond_code = _metric_cond(fam, spec["limit"], spec["inclusive"])
        clauses = [cond_text, f"the {status_desc} (`{status_name}`) is {_ticks(spec['allowed'])}"]
        if spec["doc"]:
            clauses.append(f"{doc_clause} (`{doc_name}`)")
        text = (f"{fam.title}. {fam.authority} allows {_a(fam.request)} only if all of the following hold: "
                + "; ".join(clauses[:-1]) + "; and " + clauses[-1]
                + f". Otherwise the {fam.request} is denied.")
        lines = [f"if not ({cond_code}):", '    return "deny"',
                 f'if case["{status_name}"] not in {spec["allowed"]!r}:', '    return "deny"']
        if spec["doc"]:
            lines += [f'if not case["{doc_name}"]:', '    return "deny"']
        return text, _code(*lines, 'return "allow"')

    (old_text, old_code), (new_text, new_code) = render(old), render(new)
    metric_field, metric_draw = fields.metric([old["limit"], new["limit"]])
    status_field, status_draw = fields.status()
    doc_field, doc_draw = fields.flag(fam.doc, 0.7)
    edit = "boundary" if variant == "threshold" and old["limit"] == new["limit"] else (
        "relax" if relax else "tighten")
    return _Draft(variant, edit, old_text, new_text, [metric_field, status_field, doc_field], BINARY,
                  old_code, new_code, {metric_field.name: metric_draw, status_field.name: status_draw,
                                       doc_field.name: doc_draw})


# ---------------------------------- stratum 2: numeric, units, bands --------------------------------------

def _numeric(fam: Family, rng: random.Random) -> _Draft:
    fields = _Fields(fam)
    q_name, q_desc, small, big, factor, charge = fam.qty
    status_name, status_desc, values = fam.status
    exempt = rng.choice(values)
    variant = rng.choice(["brackets", "started_vs_prorata", "proration", "converted_limit"])
    unit_note = f"recorded in {small}; 1 {big} = {factor} {small}"
    exempt_text = f" {_a(fam.request, True)} whose {status_desc} (`{status_name}`) is `{exempt}` is exempt and pays 0."
    exempt_lines = [f'if case["{status_name}"] == {exempt!r}:', "    return 0"]
    status_field, status_draw = fields.status()
    generators = {status_field.name: status_draw}
    outputs = NUMBER

    if variant == "brackets":
        bands_old = sorted(rng.sample(range(2, 9), 1))
        rates_old = [rng.randint(20, 60), rng.randint(61, 120)]
        change = rng.choice(["boundary", "rate", "third_band"])
        if change == "boundary":
            bands_new = [bands_old[0] + rng.choice([-1, 1, 2])]
            rates_new = list(rates_old)
        elif change == "rate":
            bands_new, rates_new = list(bands_old), [rates_old[0], rates_old[1] + rng.choice([-15, -10, 10, 20])]
        else:
            bands_new = bands_old + [bands_old[0] + rng.randint(2, 3)]
            rates_new = rates_old + [rates_old[1] + rng.randint(15, 40)]

        def render(bands, rates):
            parts = [f"the first {bands[0]} {_plural(big)} at {rates[0]} USD per {big}"]
            if len(bands) == 2:
                parts.append(f"the next {bands[1] - bands[0]} {_plural(big)} at {rates[1]} USD per {big}")
                parts.append(f"every {big} beyond {bands[1]} at {rates[2]} USD per {big}")
            else:
                parts.append(f"every {big} beyond {bands[0]} at {rates[1]} USD per {big}")
            text = (f"{fam.title}. {fam.authority} computes the {charge} in USD from the {q_desc} (`{q_name}`, "
                    f"{unit_note}). Each {big} is charged at the rate of the band it falls in: "
                    + "; ".join(parts[:-1]) + "; and " + parts[-1]
                    + f". Part {_plural(big)} are charged proportionally and the total is rounded to the cent."
                    + exempt_text)
            lines = exempt_lines + [f'units = case["{q_name}"] / {factor}',
                                    f"fee = min(units, {bands[0]}) * {rates[0]}"]
            if len(bands) == 2:
                lines += [f"fee += min(max(units - {bands[0]}, 0), {bands[1] - bands[0]}) * {rates[1]}",
                          f"fee += max(units - {bands[1]}, 0) * {rates[2]}"]
            else:
                lines.append(f"fee += max(units - {bands[0]}, 0) * {rates[1]}")
            return text, _code(*lines, "return round(fee, 2)")

        old, new = render(bands_old, rates_old), render(bands_new, rates_new)
        focus = [b * factor for b in bands_old + bands_new]
        edit = "boundary" if change == "boundary" else "override"
    elif variant == "started_vs_prorata":
        rate = rng.randint(15, 90)
        started = (f"The {charge} is {rate} USD for each started {big} of {q_desc} (`{q_name}`, {unit_note}); "
                   f"a part {big} counts as a whole {big}.", f'-(-case["{q_name}"] // {factor}) * {rate}')
        prorata = (f"The {charge} is {rate} USD per {big} of {q_desc} (`{q_name}`, {unit_note}), charged "
                   f"proportionally for part {_plural(big)} and rounded to the cent.",
                   f'round(case["{q_name}"] * {rate} / {factor}, 2)')
        first, second = (started, prorata) if rng.random() < 0.5 else (prorata, started)

        def render(rule):
            return (f"{fam.title}. {fam.authority} sets the {charge} in USD. {rule[0]}{exempt_text}",
                    _code(*exempt_lines, f"return {rule[1]}"))
        old, new = render(first), render(second)
        focus = [factor * k for k in range(1, 12)]
        edit = "override"
    elif variant == "proration":
        annual = 12 * rng.randint(10, 60)
        minimum = rng.randint(4, 6)
        change = rng.choice(["minimum", "cap"])
        months_field = Field("months_in_service", "int",
                             f"Whole months of the billing year in which the {fam.request} is active (1-12).")
        generators[months_field.name] = lambda r: r.randint(1, 12)

        def render(minimum_months, cap_months):
            text = (f"{fam.title}. {fam.authority} bills an annual {charge} of {annual} USD, prorated by whole "
                    f"months: {_a(fam.request)} active for m months (`months_in_service`) pays "
                    f"{annual} × m / 12 USD")
            lines = list(exempt_lines) + ['months = case["months_in_service"]']
            if minimum_months:
                text += f"; at least {minimum_months} months are always billed"
                lines.append(f"months = max(months, {minimum_months})")
            if cap_months:
                text += f"; no more than {cap_months} months are ever billed"
                lines.append(f"months = min(months, {cap_months})")
            return text + "." + exempt_text, _code(*lines, f"return round({annual} * months / 12, 2)")

        cap = rng.randint(7, 10)
        first, second = ((0, 0), (minimum, 0)) if change == "minimum" else ((0, 0), (0, cap))
        if rng.random() < 0.5:
            first, second = second, first
        old, new = render(*first), render(*second)
        focus = []
        edit = "override"
    else:
        outputs = BINARY
        doc_name, doc_clause = fam.doc
        limit_old = rng.randint(4, 16) / 2
        limit_new = limit_old + rng.choice([-2.0, -1.5, -1.0, 1.0, 1.5, 2.0])
        limit_new = limit_new if limit_new > 0.5 else limit_old + 1.5

        def render(limit):
            text = (f"{fam.title}. {fam.authority} allows {_a(fam.request)} only if the {q_desc} (`{q_name}`, "
                    f"{unit_note}) does not exceed {limit:g} {_plural(big)} and {doc_clause} (`{doc_name}`). "
                    f"Otherwise the {fam.request} is denied.")
            return text, _code(f'if case["{q_name}"] > {int(limit * factor)}:', '    return "deny"',
                               f'return "allow" if case["{doc_name}"] else "deny"')
        old, new = render(limit_old), render(limit_new)
        focus = [int(limit_old * factor), int(limit_new * factor)]
        doc_field, doc_draw = fields.flag(fam.doc, 0.7)
        generators[doc_field.name] = doc_draw
        edit = "relax" if limit_new > limit_old else "tighten"

    schema = [status_field]
    if variant == "proration":
        schema.append(months_field)
    else:
        q_field, q_draw, _ = fields.qty(focus)
        schema.insert(0, q_field)
        generators[q_field.name] = q_draw
    if variant == "converted_limit":
        schema.append(doc_field)
        schema.remove(status_field)
        generators.pop(status_field.name)
    return _Draft(variant, edit, old[0], new[0], schema, outputs, old[1], new[1], generators)


# ---------------------------------- stratum 3: periodic windows -------------------------------------------

def _periodic(fam: Family, rng: random.Random) -> _Draft:
    fields = _Fields(fam)
    noun, slug = fam.event
    plural = _plural(noun)
    doc_name, doc_clause = fam.doc
    prior = f"prior_{slug}_days"
    variant = rng.choice(["rolling_cap", "period_reset", "cooldown", "rotation"])
    day_field, day_draw = fields.day()
    doc_field, doc_draw = fields.flag(fam.doc, 0.75)
    head = f"{fam.title}. {fam.authority} allows {_a(noun)} request only if {doc_clause} (`{doc_name}`) and "
    doc_lines = [f'if not case["{doc_name}"]:', '    return "deny"']
    span = 60

    if variant == "rolling_cap":
        cap = rng.randint(1, 3)
        window = rng.choice([14, 21, 28, 30, 45, 60, 90])
        if rng.random() < 0.6:
            old_p, new_p = (cap, window), (cap, rng.choice([w for w in (14, 21, 28, 30, 45, 60, 90) if w != window]))
        else:
            old_p, new_p = (cap, window), (cap + rng.choice([-1, 1]) if cap > 1 else cap + 1, window)

        def render(params):
            k, w = params
            text = (head + f"the applicant had {_fewer(k, plural)} in the {w} days before the "
                    f"requested day, that is, on days `request_day` - {w} through `request_day` - 1 "
                    f"(`{prior}` lists earlier approved {plural}). Otherwise the request is denied.")
            return text, _code(*doc_lines, "recent = 0", f'for day in case["{prior}"]:',
                               f'    if case["request_day"] - {w} <= day < case["request_day"]:',
                               "        recent += 1", f'return "allow" if recent < {k} else "deny"')
        span = max(old_p[1], new_p[1]) + 20
    elif variant == "period_reset":
        cap = rng.randint(1, 3)
        length = rng.choice([7, 10, 14, 28, 30, 60])
        if rng.random() < 0.6:
            old_p, new_p = (cap, length), (cap, rng.choice([x for x in (7, 10, 14, 28, 30, 60) if x != length]))
        else:
            old_p, new_p = (cap, length), (cap + 1, length)

        def render(params):
            k, r = params
            text = (f"{fam.title}. The programme year is divided into consecutive {r}-day periods starting on "
                    f"day 0 (days 0-{r - 1} form the first period, days {r}-{2 * r - 1} the second, and so on). "
                    f"{fam.authority} allows {_a(noun)} request only if {doc_clause} (`{doc_name}`) and the "
                    f"applicant has {_fewer(k, plural)} earlier in the same period as `request_day` "
                    f"(`{prior}` lists earlier approved {plural}). Otherwise the request is denied.")
            return text, _code(*doc_lines, f'period = case["request_day"] // {r}', "used = 0",
                               f'for day in case["{prior}"]:', f"    if day // {r} == period:",
                               "        used += 1", f'return "allow" if used < {k} else "deny"')
        span = max(old_p[1], new_p[1]) * 2
    elif variant == "cooldown":
        gap = rng.randint(5, 40)
        old_p, new_p = gap, max(2, gap + rng.choice([-7, -5, -3, 3, 5, 7, 10]))

        def render(g):
            text = (head + f"at least {g} days have passed since the applicant's most recent approved {noun}, "
                    f"that is, `request_day` minus the latest day in `{prior}` is {g} or more. Applicants with "
                    f"no earlier approved {plural} qualify. Otherwise the request is denied.")
            return text, _code(*doc_lines, f'if not case["{prior}"]:', '    return "allow"',
                               f'gap = case["request_day"] - max(case["{prior}"])',
                               f'return "allow" if gap >= {g} else "deny"')
        span = max(old_p, new_p) + 25
    else:
        groups = rng.choice([2, 3, 4, 5, 7])
        old_p, new_p = groups, rng.choice([x for x in (2, 3, 4, 5, 6, 7) if x != groups])

        def render(n):
            text = (head + f"the request falls on the applicant's rotation day: {plural} rotate across {n} groups, "
                    f"and a request is allowed only when `request_day` and `rotation_group` leave the same "
                    f"remainder when divided by {n}. Otherwise the request is denied.")
            return text, _code(*doc_lines,
                               f'return "allow" if case["request_day"] % {n} == case["rotation_group"] % {n} '
                               f'else "deny"')

    (old_text, old_code), (new_text, new_code) = render(old_p), render(new_p)
    generators = {"request_day": day_draw, doc_name: doc_draw}
    schema = [day_field, doc_field]
    if variant == "rotation":
        schema.append(Field("rotation_group", "int", "Rotation group number assigned to the applicant (0-20)."))
        generators["rotation_group"] = lambda r: r.randint(0, 20)
    else:
        schema.append(Field(prior, "list[int]",
                            f"Day numbers of the applicant's earlier approved {plural}, each before "
                            f"`request_day`; may be empty."))
        generators[prior] = ("prior", span)
    return _Draft(variant, "boundary", old_text, new_text, schema, BINARY, old_code, new_code, generators)


# ---------------------------------- stratum 4: exceptions and precedence ----------------------------------

def _exception(fam: Family, rng: random.Random) -> _Draft:
    fields = _Fields(fam)
    doc_name, doc_clause = fam.doc
    waiver, waiver_clause = fam.waiver
    disq, disq_clause = fam.disq
    status_name, status_desc, values = fam.status
    limit = _mid_limit(fam, rng)
    cond_text, cond_code = _metric_cond(fam, limit)
    base = f"{fam.title}. {fam.authority} allows {_a(fam.request)} when {cond_text} and {doc_clause} (`{doc_name}`)."
    deny = f" Otherwise the {fam.request} is denied."
    variant = rng.choice(["add_waiver", "precedence_flip", "nested_condition", "disqualifier_added"])
    metric_line = f'return "allow" if {cond_code} else "deny"'
    doc_lines = [f'if not case["{doc_name}"]:', '    return "deny"']
    waiver_lines = [f'if case["{waiver}"]:', '    return "allow"']
    disq_lines = [f'if case["{disq}"]:', '    return "deny"']
    w_text = f" If {waiver_clause} (`{waiver}`), the {fam.metric[1]} limit does not apply"
    schema_extra = []

    if variant == "add_waiver":
        old = (base + f" If {disq_clause} (`{disq}`), the {fam.request} is always denied." + deny,
               _code(*disq_lines, *doc_lines, metric_line))
        new = (base + w_text + f", but the document requirement still does. If {disq_clause} (`{disq}`), the "
               f"{fam.request} is denied; this disqualifier takes precedence over the waiver." + deny,
               _code(*disq_lines, *doc_lines, *waiver_lines, metric_line))
        edit = "exception"
    elif variant == "precedence_flip":
        waiver_first = (base + w_text + f" and the waiver also sets aside the disqualifier that applies when "
                        f"{disq_clause} (`{disq}`). Without the waiver, that disqualifier means denial."
                        f" The document requirement always applies." + deny,
                        _code(*doc_lines, *waiver_lines, *disq_lines, metric_line))
        disq_first = (base + w_text + f". If {disq_clause} (`{disq}`), the {fam.request} is denied even when "
                      f"the waiver applies. The document requirement always applies." + deny,
                      _code(*doc_lines, *disq_lines, *waiver_lines, metric_line))
        old, new = (waiver_first, disq_first) if rng.random() < 0.5 else (disq_first, waiver_first)
        edit = "override"
    elif variant == "nested_condition":
        eligible = _subset(values, rng, 2)
        old = (base + w_text + f". If {disq_clause} (`{disq}`), the {fam.request} is denied, whatever else "
               f"applies. The document requirement always applies." + deny,
               _code(*disq_lines, *doc_lines, *waiver_lines, metric_line))
        new = (base + w_text + f", but only when the {status_desc} (`{status_name}`) is {_ticks(eligible)}; for "
               f"any other {status_desc} the waiver has no effect. If {disq_clause} (`{disq}`), the "
               f"{fam.request} is denied, whatever else applies. The document requirement always applies." + deny,
               _code(*disq_lines, *doc_lines, f'if case["{waiver}"] and case["{status_name}"] in {eligible!r}:',
                     '    return "allow"', metric_line))
        status_field, status_draw = fields.status()
        schema_extra.append((status_field, status_draw))
        edit = "exception"
    else:
        old = (base + w_text + ". The document requirement always applies." + deny,
               _code(*doc_lines, *waiver_lines, metric_line))
        new = (base + w_text + f". The document requirement always applies. If {disq_clause} (`{disq}`), the "
               f"{fam.request} is denied unless the waiver applies, in which case the disqualifier is set "
               f"aside." + deny,
               _code(*doc_lines, f'if case["{disq}"] and not case["{waiver}"]:', '    return "deny"',
                     *waiver_lines, metric_line))
        edit = "tighten"

    metric_field, metric_draw = fields.metric([limit])
    doc_field, doc_draw = fields.flag(fam.doc, 0.75)
    waiver_field, waiver_draw = fields.flag(fam.waiver, 0.45)
    disq_field, disq_draw = fields.flag(fam.disq, 0.4)
    pairs = [(metric_field, metric_draw), (doc_field, doc_draw), (waiver_field, waiver_draw),
             (disq_field, disq_draw), *schema_extra]
    return _Draft(variant, edit, old[0], new[0], [f for f, _ in pairs], BINARY, old[1], new[1],
                  {f.name: draw for f, draw in pairs})


# ---------------------------------- stratum 5: optional-field invariance ----------------------------------

def _optional(fam: Family, rng: random.Random) -> _Draft:
    fields = _Fields(fam)
    doc_name, doc_clause = fam.doc
    status_name, status_desc, values = fam.status
    count_name, count_desc = fam.count
    note_field, note_values = fields.note()
    limit = _mid_limit(fam, rng, 0.4, 0.6)
    variant = rng.choice(["irrelevant_optional", "absent_default"])
    mention = rng.random() < 0.5
    note_text = (f" The optional `{note_field.name}` field may be present or absent; it is administrative only "
                 f"and never affects the decision." if mention else "")
    tail = f" Otherwise the {fam.request} is denied." + note_text
    doc_lines = [f'if not case["{doc_name}"]:', '    return "deny"']
    metric_field, metric_draw = fields.metric([limit])
    doc_field, doc_draw = fields.flag(fam.doc, 0.75)
    generators = {metric_field.name: metric_draw, doc_name: doc_draw}

    if variant == "irrelevant_optional":
        group = _subset(values, rng, 2)
        up = _shift(fam, limit, rng.randint(5, 10), relax=True)
        down = _shift(fam, limit, rng.randint(5, 10), relax=False)
        cond_text, cond_code = _metric_cond(fam, limit)
        old = (f"{fam.title}. {fam.authority} allows {_a(fam.request)} only if {cond_text} and {doc_clause} "
               f"(`{doc_name}`)." + tail, _code(*doc_lines, f'return "allow" if {cond_code} else "deny"'))
        up_text, up_code = _metric_cond(fam, up)
        down_text, down_code = _metric_cond(fam, down)
        new = (f"{fam.title}. {fam.authority} allows {_a(fam.request)} only if {doc_clause} (`{doc_name}`) and the "
               f"{fam.metric[1]} limit for its {status_desc} is met: when the {status_desc} (`{status_name}`) is "
               f"{_ticks(group)}, {up_text}; for every other {status_desc}, {down_text}." + tail,
               _code(*doc_lines, f'if case["{status_name}"] in {group!r}:',
                     f'    return "allow" if {up_code} else "deny"', f'return "allow" if {down_code} else "deny"'))
        status_field, status_draw = fields.status()
        generators[status_name] = status_draw
        metric_field, metric_draw = fields.metric([limit, up, down])
        generators[metric_field.name] = metric_draw
        schema = [metric_field, status_field, doc_field, note_field]
        edit = "override"
    else:
        cap = rng.randint(2, 4)
        relaxed = _shift(fam, limit, rng.randint(6, 12), relax=True)
        count_field, count_draw = fields.count()
        generators[count_name] = count_draw

        def render(cond, k):
            cond_text, cond_code = cond
            text = (f"{fam.title}. {fam.authority} allows {_a(fam.request)} only if {cond_text}, {doc_clause} "
                    f"(`{doc_name}`), and the {count_desc[0].lower()}{count_desc[1:]} (`{count_name}`) is below "
                    f"{k}. When `{count_name}` is absent, treat it as 0." + tail)
            return text, _code(*doc_lines, f'if case.get("{count_name}", 0) >= {k}:', '    return "deny"',
                               f'return "allow" if {cond_code} else "deny"')
        old = render(_metric_cond(fam, limit), cap)
        new = render(_metric_cond(fam, relaxed), cap - 1)
        metric_field, metric_draw = fields.metric([limit, relaxed])
        generators[metric_field.name] = metric_draw
        schema = [metric_field, doc_field, count_field, note_field]
        edit = "override"
    return _Draft(variant, edit, old[0], new[0], schema, BINARY, old[1], new[1], generators,
                  balance_field=note_field.name, balance_values=note_values)


_STRATUM_BUILDERS: dict[str, Callable[[Family, random.Random], _Draft]] = {
    "routine_eligibility": _routine,
    "numeric_units_bands": _numeric,
    "periodic_windows": _periodic,
    "exception_precedence": _exception,
    "optional_field_invariance": _optional,
}


# --------------------------------------------------------------------------------------------------------
# Witness selection by execution
# --------------------------------------------------------------------------------------------------------

def _local(source: str):
    """Execute an authored reference in-process for selection only; the sandbox re-checks every decision."""
    namespace = {"__builtins__": {name: getattr(builtins, name) for name in SAFE_BUILTINS}}
    exec(compile(source, "<fresh-blind-v3 reference>", "exec"), namespace)  # noqa: S102 - authored here
    return namespace["decide"]


def _case_id(fam: Family, rng: random.Random) -> str:
    prefix = "".join(part[0] for part in fam.key.split("_")).upper()
    return f"{prefix}-{rng.randrange(10000, 100000)}"


def _draw(draft: _Draft, name: str, rng: random.Random, case: dict):
    generator = draft.generators[name]
    if isinstance(generator, tuple):  # prior-day list, depends on request_day
        span = generator[1]
        day = case["request_day"]
        count = rng.randint(0, 5)
        days = sorted(rng.sample(range(max(0, day - span), day), min(count, day - max(0, day - span))))
        return days
    return generator(rng)


def _sample(draft: _Draft, fam: Family, rng: random.Random) -> dict:
    case = {"case_id": _case_id(fam, rng)}
    for name in draft.generators:
        if name == "request_day" or not isinstance(draft.generators[name], tuple):
            value = _draw(draft, name, rng, case)
            if value is not _ABSENT:
                case[name] = value
    for name, generator in draft.generators.items():
        if isinstance(generator, tuple):
            case[name] = _draw(draft, name, rng, case)
    return case


def _mutate(draft: _Draft, fam: Family, rng: random.Random, case: dict, count: int) -> tuple[dict, list[str]]:
    mutable = list(draft.generators)
    chosen = rng.sample(mutable, min(count, len(mutable)))
    out = json.loads(json.dumps(case))
    out["case_id"] = _case_id(fam, rng)
    for name in chosen:
        value = _draw(draft, name, rng, out)
        if value is _ABSENT:
            out.pop(name, None)
        else:
            out[name] = value
    for name, generator in draft.generators.items():  # keep prior days consistent with a moved request_day
        if isinstance(generator, tuple) and "request_day" in chosen and name not in chosen:
            out[name] = [day for day in out[name] if day < out["request_day"]]
    return out, sorted(chosen)


def _key(case: dict, balance_field: str | None) -> str:
    return json.dumps({k: v for k, v in case.items() if k not in ("case_id", balance_field)}, sort_keys=True)


def _select_witnesses(draft: _Draft, fam: Family, rng: random.Random, n: int = PAIRS_PER_AMENDMENT) -> list[dict]:
    old_fn, new_fn = _local(draft.old_code), _local(draft.new_code)
    categorical = draft.outputs == BINARY
    strict = draft.balance_field is not None
    pool: dict[str, tuple] = {}
    directions = Counter()
    for _ in range(_MAX_SAMPLES):
        case = _sample(draft, fam, rng)
        old, new = old_fn(case), new_fn(case)
        if same_output(old, new):
            continue
        key = _key(case, draft.balance_field)
        if key in pool:
            continue
        pool[key] = (case, old, new)
        directions[new if categorical else None] += 1
        if len(pool) >= 8 * n and (not strict or min(directions[d] for d in BINARY) >= 2 * n):
            break
    if not pool:
        raise RuntimeError(f"{fam.key}/{draft.variant}: no changed cases found")
    candidates = list(pool.values())
    rng.shuffle(candidates)
    if categorical:
        groups = {decision: [c for c in candidates if c[2] == decision] for decision in BINARY}
        if strict:
            if not all(groups.values()):
                raise RuntimeError(f"{fam.key}/{draft.variant}: changed cases move in one direction only")
            for decision, group in groups.items():  # narrow band: repeat values under fresh references
                distinct = list(group)
                while len(group) < n // 2:
                    case, old, new = distinct[len(group) % len(distinct)]
                    group.append(({**case, "case_id": _case_id(fam, rng)}, old, new))
        selected = []
        for index in range(n):
            want = BINARY[index % 2]
            source = groups[want] or groups[BINARY[1 - index % 2]]
            if not source:
                break
            selected.append(source.pop())
    else:
        selected = candidates[:n]
    while len(selected) < n:  # narrow bands: repeat decisive values under a fresh reference number
        case, old, new = selected[len(selected) % len(selected)]
        selected.append(({**case, "case_id": _case_id(fam, rng)}, old, new))

    used = {_key(case, draft.balance_field) for case, _, _ in selected}
    pairs = []
    for index, (case, old, new) in enumerate(selected):
        wants = [BINARY[index % 2]] if categorical else [None]
        if categorical and not strict:
            wants.append(BINARY[1 - index % 2])
        found = None
        for want in wants:
            for attempt in range(4000):
                size = 1 if attempt < 1200 else (2 if attempt < 2400 else 3)
                neighbor, mutated = _mutate(draft, fam, rng, case, size)
                key = _key(neighbor, draft.balance_field)
                if key in used and attempt < 3000:  # small domains: reuse decisive values at the end
                    continue
                n_old, n_new = old_fn(neighbor), new_fn(neighbor)
                if not same_output(n_old, n_new) or (want is not None and n_new != want):
                    continue
                found = (neighbor, n_old, n_new, mutated)
                used.add(key)
                break
            if found:
                break
        if found is None:
            raise RuntimeError(f"{fam.key}/{draft.variant}: no unchanged neighbour for witness {index}")
        neighbor, n_old, n_new, mutated = found
        pairs.append({"changed": case, "unchanged": neighbor, "changed_old": old, "changed_new": new,
                      "unchanged_old": n_old, "unchanged_new": n_new, "neighbor_mutated_fields": mutated})

    if strict:
        _counterbalance(pairs, draft, rng)
        for pair in pairs:  # presence of the irrelevant field must not move any decision
            for role in ("changed", "unchanged"):
                assert same_output(old_fn(pair[role]), pair[f"{role}_old"])
                assert same_output(new_fn(pair[role]), pair[f"{role}_new"])
    return pairs


def _counterbalance(pairs: list[dict], draft: _Draft, rng: random.Random) -> None:
    """Within each (role, new decision) cell, exactly half the cases carry the irrelevant optional field."""
    cells = defaultdict(list)
    for index, pair in enumerate(pairs):
        for role in ("changed", "unchanged"):
            cells[(role, pair[f"{role}_new"])].append((index, role))
    sizes = {len(members) for members in cells.values()}
    if len(cells) != 4 or len(sizes) != 1 or sizes.pop() % 2:
        raise RuntimeError(f"{draft.variant}: decision cells are not balanced: "
                           f"{ {cell: len(m) for cell, m in cells.items()} }")
    for members in cells.values():
        order = list(range(len(members)))
        rng.shuffle(order)
        for rank, position in enumerate(order):
            index, role = members[position]
            if rank % 2 == 0:
                pairs[index][role][draft.balance_field] = rng.choice(draft.balance_values)
            else:
                pairs[index][role].pop(draft.balance_field, None)


# --------------------------------------------------------------------------------------------------------
# Public generator
# --------------------------------------------------------------------------------------------------------

def family_strata(family_index: int, seed: int) -> list[str]:
    """The four strata a family carries under a seed: one stratum rotates out."""
    skipped = STRATA[(family_index + seed) % len(STRATA)]
    return [stratum for stratum in STRATA if stratum != skipped]


def generate_fresh_blind_suite(seed: int) -> list[dict]:
    """96 amendments (24 families x 4) for one seed, deterministic, offline. Returns a fresh copy."""
    if type(seed) is not int:
        raise TypeError("seed must be an int")
    return json.loads(_generate_json(seed))


@lru_cache(maxsize=16)
def _generate_json(seed: int) -> str:
    items = []
    for family_index, fam in enumerate(FAMILIES):
        for slot, stratum in enumerate(family_strata(family_index, seed)):
            rng = random.Random(f"{SUITE}|{GENERATOR_VERSION}|{seed}|{fam.key}|{slot}|{stratum}")
            draft = _STRATUM_BUILDERS[stratum](fam, rng)
            pairs = _select_witnesses(draft, fam, rng)
            items.append({
                "id": f"fbv3-s{seed}-f{family_index:02d}-{'abcd'[slot]}-{stratum}",
                "suite": SUITE,
                "generator_version": GENERATOR_VERSION,
                "family": fam.key,
                "family_title": fam.title,
                "stratum": stratum,
                "variant": draft.variant,
                "edit_kind": draft.edit_kind,
                "seed": seed,
                "old_policy_text": draft.old_text,
                "new_policy_text": draft.new_text,
                "input_schema": [asdict(field) for field in draft.fields],
                "outputs": list(draft.outputs),
                "old_reference_code": draft.old_code,
                "new_reference_code": draft.new_code,
                "balance_field": draft.balance_field,
                "witness_pairs": pairs,
            })
    return json.dumps(items, allow_nan=False)


def generate_fresh_blind_seeds(seeds: Iterable[int] = DEFAULT_SEEDS) -> dict[int, list[dict]]:
    return {seed: generate_fresh_blind_suite(seed) for seed in seeds}


def to_b1_amendment(item: Mapping) -> Amendment:
    """The B1 scorer's view. Split `heldout` keeps every training builder from admitting it."""
    schema = [Field(**field) for field in item["input_schema"]]
    version = lambda text, code: PolicyVersion(text=text, schema=schema, outputs=list(item["outputs"]),  # noqa: E731
                                               reference=code)
    return Amendment(id=item["id"], family=item["family"], edit_kind=item["edit_kind"],
                     old=version(item["old_policy_text"], item["old_reference_code"]),
                     new=version(item["new_policy_text"], item["new_reference_code"]),
                     split="heldout", lineage=f"{SUITE}:{item['family']}",
                     pairs=[CasePair(changed=pair["changed"], unchanged=pair["unchanged"], stratum=item["stratum"])
                            for pair in item["witness_pairs"]],
                     note=f"{item['stratum']}/{item['variant']}")


# --------------------------------------------------------------------------------------------------------
# Metrics and statistics
# --------------------------------------------------------------------------------------------------------

def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def macro_b1_by_family(records: Sequence[Mapping]) -> float | None:
    """Mean over families of the pair pass rate pooled within each family. Records: family, stratum, passed."""
    by = defaultdict(list)
    for record in records:
        by[record["family"]].append(bool(record["passed"]))
    return _mean(_mean(values) for values in by.values())


def macro_b1_by_stratum(records: Sequence[Mapping]) -> float | None:
    """Equal-weight mean over strata of the pair pass rate pooled within each stratum (primary endpoint)."""
    by = defaultdict(list)
    for record in records:
        by[record["stratum"]].append(bool(record["passed"]))
    return _mean(_mean(values) for values in by.values())


def breakdown(records: Sequence[Mapping], key: str) -> dict[str, dict]:
    by = defaultdict(list)
    for record in records:
        by[record[key]].append(bool(record["passed"]))
    return {name: {"pairs": len(values), "b1": _mean(values)} for name, values in sorted(by.items())}


def family_bootstrap_ci(records: Sequence[Mapping], statistic: Callable[[Sequence[Mapping]], float | None],
                        draws: int = 2000, seed: int = 0, level: float = 0.95) -> list[float]:
    """Percentile CI from resampling whole families with replacement (family-clustered bootstrap)."""
    clusters = defaultdict(list)
    for record in records:
        clusters[record["family"]].append(record)
    names = sorted(clusters)
    if not names:
        return [math.nan, math.nan]
    rng = random.Random(f"{SUITE}|bootstrap|{seed}")
    values = []
    for draw in range(draws):
        sample = []
        for position in range(len(names)):
            name = rng.choice(names)
            sample.extend({**record, "family": f"{name}#{position}"} for record in clusters[name])
        value = statistic(sample)
        if value is not None:
            values.append(value)
    values.sort()
    low = values[int(math.floor((1 - level) / 2 * (len(values) - 1)))]
    high = values[int(math.ceil((1 + level) / 2 * (len(values) - 1)))]
    return [low, high]


def exact_sign_test(deltas: Iterable[float], tolerance: float = 1e-12) -> dict:
    """Two-sided exact binomial sign test on paired family deltas; ties are dropped."""
    deltas = list(deltas)
    positive = sum(delta > tolerance for delta in deltas)
    negative = sum(delta < -tolerance for delta in deltas)
    trials = positive + negative
    if trials == 0:
        return {"positive": 0, "negative": 0, "ties": len(deltas), "p_value": 1.0}
    tail = sum(math.comb(trials, k) for k in range(min(positive, negative) + 1)) / 2 ** trials
    return {"positive": positive, "negative": negative, "ties": len(deltas) - trials,
            "p_value": min(1.0, 2 * tail)}


# --------------------------------------------------------------------------------------------------------
# Self-verification
# --------------------------------------------------------------------------------------------------------

_FIELD_TYPES = {"int": (int,), "bool": (bool,), "str": (str,), "enum": (str,), "list[int]": (list,),
                "float": (int, float)}


def _structure_problems(item: Mapping) -> list[str]:
    problems = []
    required = {"id", "family", "stratum", "seed", "old_policy_text", "new_policy_text", "input_schema",
                "old_reference_code", "new_reference_code", "witness_pairs"}
    if missing := required - item.keys():
        return [f"missing keys {sorted(missing)}"]
    if item["stratum"] not in STRATA:
        problems.append("unknown stratum")
    pairs = item["witness_pairs"]
    if len(pairs) < PAIRS_PER_AMENDMENT:
        problems.append(f"only {len(pairs)} witness pairs")
    schema = {field["name"]: field for field in item["input_schema"]}
    optional = {name for name, field in schema.items() if "Optional" in field["description"]}
    for index, pair in enumerate(pairs):
        if same_output(pair["changed_old"], pair["changed_new"]):
            problems.append(f"pair {index}: changed case does not change")
        if not same_output(pair["unchanged_old"], pair["unchanged_new"]):
            problems.append(f"pair {index}: unchanged neighbour changes")
        for role in ("changed", "unchanged"):
            case = pair[role]
            extra = set(case) - set(schema) - {"case_id"}
            absent = set(schema) - set(case) - optional
            if extra or absent:
                problems.append(f"pair {index} {role}: schema mismatch")
            for name, value in case.items():
                if name in schema and (not isinstance(value, _FIELD_TYPES[schema[name]["type"]]) or (
                        schema[name]["type"] == "int" and isinstance(value, bool))):
                    problems.append(f"pair {index} {role}: {name} has the wrong type")
                if name in schema and schema[name].get("values") and value not in schema[name]["values"]:
                    problems.append(f"pair {index} {role}: {name} outside enum")
    return problems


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
            if not (same_output(old_truth[position], pair[f"{role}_old"])
                    and same_output(new_truth[position], pair[f"{role}_new"])):
                problems.append(f"pair {index} {role}: declared decision disagrees with sandbox execution")
    return prepared, problems


def prepare_suite(items: Sequence[Mapping], workers: int = 8) -> list[tuple]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_verify_one, items))


def _flip(value):
    if value == "allow":
        return "deny"
    if value == "deny":
        return "allow"
    return float(value) + 1.0 if isinstance(value, (int, float)) else value


def _baseline_decisions(name: str, prepared, item: Mapping) -> dict[str, list]:
    cases = prepared.cases
    old_truth = prepared.references["old"].decisions
    if name == "gold":
        return {version: list(prepared.references[version].decisions) for version in ("old", "new")}
    if name in ("always_allow", "always_deny"):
        constant = name.split("_")[1]
        return {"old": [constant] * len(cases), "new": [constant] * len(cases)}
    if name == "never_reopen":
        return {"old": list(old_truth), "new": list(old_truth)}
    if name == "always_reopen":
        return {"old": list(old_truth), "new": [_flip(value) for value in old_truth]}
    if name == "optional_presence":
        field = item.get("balance_field") or ""
        decisions = ["allow" if field and field in case else "deny" for case in cases]
        return {"old": decisions, "new": list(decisions)}
    raise ValueError(name)


BASELINES = ("always_allow", "always_deny", "always_reopen", "never_reopen", "optional_presence", "gold")


def pair_records(rows: Sequence[Mapping], strata: Mapping[str, str]) -> list[dict]:
    return [{"id": row["id"], "seed": row["seed"], "family": row["family"], "stratum": strata[row["id"]],
             "passed": pair["passed"]} for row in rows for pair in row["pairs"]]


def _score_baselines(items: Sequence[Mapping], prepared: Sequence) -> dict:
    from .b1 import score_prepared, summarize

    strata = {item["id"]: item["stratum"] for item in items}
    out = {}
    for name in BASELINES:
        rows, hits = [], defaultdict(list)
        for item, ready in zip(items, prepared, strict=True):
            submissions = _baseline_decisions(name, ready, item)
            row = score_prepared(ready, None, item["seed"], submissions=submissions)
            rows.append(row)
            for version in ("old", "new"):
                hits[item["stratum"]].extend(row["versions"][version]["matches"])
        records = pair_records(rows, strata)
        summary = summarize(rows)
        out[name] = {"b1": summary["b1"], "macro_b1_by_family": macro_b1_by_family(records),
                     "macro_b1_by_stratum": macro_b1_by_stratum(records),
                     "case_accuracy_by_stratum": {stratum: _mean(values) for stratum, values in sorted(hits.items())}}
    return out


def _counterbalance_report(items: Sequence[Mapping]) -> dict:
    problems, count, presence = [], 0, Counter()
    for item in items:
        if item["stratum"] != "optional_field_invariance":
            continue
        count += 1
        field = item.get("balance_field")
        cells = Counter()
        for pair in item["witness_pairs"]:
            for role in ("changed", "unchanged"):
                present = bool(field) and field in pair[role]
                cells[(role, present, pair[f"{role}_new"])] += 1
                for version in ("old", "new"):
                    presence[(present, pair[f"{role}_{version}"])] += 1
        if not field or len(cells) != 8 or len(set(cells.values())) != 1:
            problems.append(item["id"])
    rates = {present: _mean([1.0] * presence[(present, "allow")] + [0.0] * presence[(present, "deny")])
             for present in (True, False)}
    ok = not problems and count > 0 and rates[True] == rates[False] == 0.5
    return {"ok": ok, "amendments": count, "unbalanced": problems,
            "allow_rate_when_present": rates[True], "allow_rate_when_absent": rates[False]}


def verify_fresh_blind_suite(items: Sequence[Mapping], *, require_full_suite: bool = True,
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
        for name in BASELINES if name != "gold" for metric in ("b1", "macro_b1_by_stratum"))
    structure_ok = not require_full_suite or (
        len(families) == len(FAMILIES) and set(report["strata"]) == set(STRATA)
        and set(families.values()) == {AMENDMENTS_PER_FAMILY * len(report["seeds"])})
    report["ok"] = (not failures and report["sandbox_valid_rate"] == 1.0 and shortcuts_ok and structure_ok
                    and (report["counterbalance"]["ok"] or not require_full_suite))
    return report


# --------------------------------------------------------------------------------------------------------
# Seal, firewall fingerprints, overlap
# --------------------------------------------------------------------------------------------------------

def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def prompt_texts(item: Mapping, prompt_mode: str = "zero_shot") -> dict[str, str]:
    from .compile import compiler_prompt

    amendment = to_b1_amendment(item)
    return {version: compiler_prompt(getattr(amendment, version).compiler_view(), prompt_mode)
            for version in ("old", "new")}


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


def get_fresh_blind_v3_fingerprints(seeds: Sequence[int] = DEFAULT_SEEDS) -> dict:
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
