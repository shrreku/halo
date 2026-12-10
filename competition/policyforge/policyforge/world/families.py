"""Authored policy families and their bounded domains of complete, typed cases."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from typing import Literal

from .tree import Case, Fee, Output, Test
from .types import Field


@dataclass(frozen=True)
class Family:
    name: str
    title: str
    split: str
    metric: str
    description: str
    unit: str
    center: int
    direction: Literal["upper", "lower"]
    category: str
    values: tuple[str, ...]
    flag: str
    flag_description: str
    # Standard match, default, preferred category, flagged exception.
    outcomes: tuple[Output, Output, Output, Output]
    fee_unit: str | None = None

    shape: str = "threshold"
    policy_unit: str | None = None
    scale: int = 1
    wording: tuple[str, str, str] = ()
    fee_multiplier: int = 1

    def schema(self) -> list[Field]:
        return [
            Field(self.metric, "int", self.description, unit=self.unit),
            Field(self.category, "enum", f"Recorded {self.category.replace('_', ' ')}.", list(self.values)),
            Field(self.flag, "bool", self.flag_description),
        ]

    def fees(self) -> tuple[Fee, ...]:
        """Named schedules in standard, fallback, preferred and exception order."""
        factor = self.fee_multiplier
        surcharge = (Test(self.flag, "==", True), 19 * factor)
        protected = (Test(self.category, "==", self.values[0]), 7 * factor)
        return tuple(Fee(base * factor, surcharge, discount * factor, 3 * factor, 18 * factor, protected)
                     for base, discount in zip(self.outcomes, (15, 10, 2, 11)))

    def admissible_outputs(self) -> list[Output]:
        if self.shape == "additive":
            return sorted({fee.evaluate({self.category: category, self.flag: flag})
                           for fee, category, flag in product(self.fees(), self.values, (False, True))})
        outputs = list(dict.fromkeys(self.outcomes))
        if self.shape == "bands":
            outputs.append("review")
        return outputs

    def cases(self) -> Iterator[Case]:
        points = range(self.center + 12)
        if self.scale > 1:
            # Cover policy-unit landmarks, adjacent raw units, and the small values
            # where a compiler that drops the conversion would place its cutoff.
            landmarks = {self.scale * value + step for value in points for step in (-1, 0, 1)
                         if self.scale * value + step >= 0}
            points = sorted(landmarks.union(points))
        for value, category, flagged in product(points, self.values, (False, True)):
            yield {self.metric: value, self.category: category, self.flag: flagged}


# The previously explored RuleShift domains belong to development.
FAMILIES = (
    Family("baggage_fee", "Checked-bag fee", "train", "bag_weight", "Weight of the checked bag.", "kg", 23,
           "upper", "fare_tier", ("economy", "flex"), "mobility_equipment",
           "The bag is registered as mobility equipment.", (12, 45, 6, 0), "USD"),
    Family("expense_approval", "Expense approval", "train", "claim_total", "Amount of the submitted claim.", "USD",
           42, "upper", "submitter_role", ("employee", "contractor"), "duplicate_receipt",
           "Finance flagged the receipt as a duplicate.", ("allow", "escalate", "allow", "deny")),
    Family("access_role", "Temporary access", "train", "access_duration", "Requested duration of access.", "hours",
           16, "upper", "account_role", ("operator", "auditor"), "security_hold",
           "Security placed a hold on the request.", ("allow", "deny", "escalate", "deny")),
    Family("subscription", "Subscription pause", "train", "paid_months", "Completed paid months on the plan.",
           "months", 12, "lower", "plan_tier", ("starter", "annual"), "billing_dispute",
           "The account has an open billing dispute.", ("allow", "deny", "allow", "escalate")),
    Family("refund", "Merchandise refund", "dev", "days_since_delivery", "Elapsed whole days since delivery.", "days",
           30, "upper", "customer_tier", ("standard", "plus"), "final_sale",
           "The item was marked final sale at checkout.", ("refund", "store_credit", "refund", "deny")),
    Family("class_cancellation", "Class cancellation", "dev", "notice_hours", "Whole hours until the class starts.",
           "hours", 24, "lower", "enrollment_type", ("individual", "group"), "medical_note",
           "The studio has verified a medical note.", ("refund", "deny", "escalate", "refund")),
    Family("booking_change", "Booking change fee", "dev", "hours_to_arrival",
           "Whole hours until scheduled arrival.", "hours", 20, "lower", "booking_tier", ("basic", "flexible"),
           "operator_disruption", "The operator recorded a service disruption.", (15, 40, 5, 0), "USD"),
    Family("shipping", "Shipment address change", "dev", "order_value", "Value of the order as placed.", "USD",
           28, "upper", "delivery_tier", ("standard", "insured"), "label_printed",
           "The fulfillment system has printed the label.", ("allow", "escalate", "allow", "deny")),
    Family("bike_rental", "Bicycle hire fee", "heldout", "hire_hours", "Booked duration of the bicycle hire.",
           "hours", 14, "upper", "bike_class", ("city", "cargo", "electric"), "service_recovery",
           "The shop recorded a service recovery credit.", (8, 30, 18, 0), "EUR"),
    Family("lab_reservation", "Lab reservation", "heldout", "reservation_hours", "Requested bench booking length.",
           "hours", 16, "upper", "lab_role", ("student", "technician", "instructor"), "supervised_session",
           "A supervisor is assigned to the session.", ("allow", "deny", "escalate", "allow")),
    Family("record_retention", "Record disposal", "heldout", "record_age", "Completed months since the record closed.",
           "months", 18, "lower", "record_class", ("routine", "regulated", "archival"), "pending_disposal_review",
           "A routine disposal review is pending for the record.",
           ("dispose", "retain", "refer_to_archivist", "hold_for_review")),
    Family("parking_fee", "Garage fee", "heldout", "parking_hours", "Whole hours parked in the garage.",
           "hours", 12, "upper", "permit_class", ("visitor", "resident", "staff"), "event_validation",
           "The ticket has been validated by the event organizer.", (6, 22, 10, 0), "EUR"),
)


def _authored(split, shape, name, title, metric, nouns, unit, center, category, values, flag,
              flag_noun, outcomes, *, policy_unit=None, scale=1, fee_unit=None, fee_multiplier=1):
    metric_noun, category_noun = nouns
    return Family(name, title, split, metric, f"Recorded {metric_noun}.", unit, center, "upper",
                  category, values, flag, f"Whether {flag_noun} applies.", outcomes, fee_unit,
                  shape, policy_unit, scale, (metric_noun, category_noun, flag_noun), fee_multiplier)


_REVIEW = ("approve", "decline", "refer", "defer")
_FEES = (12, 22, 6, 3)
FAMILIES += (
    _authored("train", "bands", "telecom", "Mobile data plan review", "usage_gb",
              ("mobile data usage", "plan type"), "GB", 22,
              "plan_class", ("personal", "business"), "roaming_alert", "a roaming alert", _REVIEW),
    _authored("train", "bands", "payroll", "Payroll overtime review", "overtime_hours",
              ("overtime worked", "payroll group"), "hours", 18,
              "pay_group", ("hourly", "shift"), "timecard_dispute", "a timecard dispute", _REVIEW),
    _authored("train", "bands", "grants", "Grant expense review", "expense_dollars",
              ("eligible expenditure", "award type"), "USD", 33,
              "award_type", ("project", "fellowship"), "audit_hold", "an audit hold", _REVIEW),
    _authored("train", "conversion", "library", "Library loan renewal", "elapsed_days",
              ("time since checkout", "loan class"), "days", 16,
              "loan_class", ("circulating", "research"), "recall_notice", "a recall notice", _REVIEW,
              policy_unit="weeks", scale=7),
    _authored("train", "conversion", "school", "School absence review", "absence_hours",
              ("time missed", "attendance track"), "hours", 15,
              "attendance_track", ("regular", "remote"), "absence_alert", "an attendance alert", _REVIEW,
              policy_unit="days", scale=24),
    _authored("train", "conversion", "insurance", "Insurance claim authorization", "claim_cents",
              ("claimed amount", "coverage class"), "cents", 29,
              "coverage_class", ("contents", "building"), "adjuster_hold", "an adjuster hold", _REVIEW,
              policy_unit="USD", scale=100),
    _authored("train", "additive", "hotel", "Hotel late checkout fee", "extra_hours",
              ("time past checkout", "room class"), "hours", 19,
              "room_class", ("standard", "suite"), "staff_callout", "a staff callout", _FEES, fee_unit="USD"),
    _authored("train", "additive", "rental_deposit", "Rental deposit deduction", "delay_hours",
              ("time past the drop-off deadline", "rental class"), "hours", 21,
              "rental_class", ("household", "commercial"), "recovery_visit", "a recovery visit", _FEES, fee_unit="USD",
              fee_multiplier=3),
    _authored("train", "additive", "licence_return", "Software licence surrender fee", "active_days",
              ("time the licence was active", "licence class"), "days", 24,
              "licence_class", ("single user", "sitewide"), "manual_deactivation", "a manual deactivation", _FEES,
              fee_unit="USD", fee_multiplier=2),
    _authored("train", "scoped", "warranty", "Warranty authorization", "product_age",
              ("product age", "coverage level"), "months", 19,
              "coverage_level", ("basic", "extended"), "service_bulletin", "a service bulletin", _REVIEW),
    _authored("train", "scoped", "museum", "Museum group booking review", "party_size",
              ("group size", "visit class"), "people", 25,
              "visit_class", ("public", "education"), "access_request", "an accessibility request", _REVIEW),
    _authored("train", "scoped", "transit", "Transit pass replacement", "days_since_issue",
              ("time since pass issue", "pass class"), "days", 28,
              "pass_class", ("commuter", "student"), "identity_alert", "an identity alert", _REVIEW),
    _authored("dev", "bands", "cold_storage", "Cold storage dispatch review", "pallet_count",
              ("shipment size", "dispatch class"), "pallets", 28,
              "dispatch_class", ("local", "interstate"), "seal_alert", "a seal alert", _REVIEW),
    _authored("dev", "conversion", "equipment_service", "Equipment service booking", "notice_hours",
              ("advance notice", "service class"), "hours", 17,
              "service_class", ("routine", "specialist"), "site_hold", "a site hold", _REVIEW,
              policy_unit="days", scale=24),
    _authored("dev", "additive", "courier", "Courier redelivery charge", "distance_km",
              ("route length", "address class"), "km", 20,
              "address_class", ("household", "warehouse"), "weekend_delivery", "a weekend delivery", _FEES, fee_unit="EUR"),
    _authored("dev", "scoped", "archive", "Archive reproduction review", "requested_pages",
              ("copy volume", "material class"), "pages", 30,
              "material_class", ("published", "manuscript"), "conservation_alert", "a conservation alert", _REVIEW),
    _authored("heldout", "bands", "water_supply", "Water supply account review", "usage_litres",
              ("water consumption", "connection class"), "litres", 29,
              "connection_class", ("residential", "shared"), "meter_alert", "a meter alert", _REVIEW),
    _authored("heldout", "conversion", "venue", "Venue reservation amendment", "advance_days",
              ("advance notice", "event class"), "days", 16,
              "event_class", ("performance", "rehearsal"), "licensing_review", "a licensing review", _REVIEW,
              policy_unit="weeks", scale=7),
    _authored("heldout", "additive", "marina", "Marina berthing charge", "berth_hours",
              ("berthing duration", "vessel class"), "hours", 23,
              "vessel_class", ("sailboat", "motorboat"), "tow_assist", "a towing assist", _FEES, fee_unit="EUR",
              fee_multiplier=2),
    _authored("heldout", "scoped", "print", "Print production approval", "sheet_count",
              ("print run size", "stock class"), "sheets", 27,
              "stock_class", ("plain", "coated"), "proof_alert", "a proof alert", _REVIEW),
)
