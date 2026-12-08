"""Authoring source for fixtures/screen/amendments.jsonl (the 12 compiler-screen development amendments).

Run from the repo root to regenerate the JSONL:

    .venv/bin/python fixtures/screen/build_amendments.py

Every amendment carries both policy versions in full (a compiler reads each version on its own), one public schema
shared by both versions, a hand-written reference decide(case) per version, and labelled case pairs. Truth labels are
written by hand next to each case and checked against the references by tests/test_screen_fixtures.py.

Numeric policies declare outputs == ["number"]; the unit is stated in the policy text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from policyforge.world import Amendment, CasePair, Field, PolicyVersion  # noqa: E402

OUT = Path(__file__).with_name("amendments.jsonl")
NUMBER = ["number"]


def pair(stratum: str, changed: dict, changed_truth: tuple, unchanged: dict, unchanged_truth) -> dict:
    """A labelled pair. changed_truth is (old, new); unchanged_truth holds for both versions."""
    return {"stratum": stratum, "changed": changed, "changed_truth": changed_truth,
            "unchanged": unchanged, "unchanged_truth": unchanged_truth}


# --------------------------------------------------------------------------------------------------------------------
# Family: retail_returns
# --------------------------------------------------------------------------------------------------------------------

NORTHWIND_FIELDS = [
    Field("days_since_delivery", "int", "Whole calendar days between the delivery date and the date the return "
          "request was opened. A request opened on the delivery date itself is 0.", unit="days"),
    Field("category", "enum", "Product category on the order line.", values=["general", "electronics", "final_sale"]),
    Field("opened", "bool", "The customer has opened the product's packaging."),
    Field("arrived_damaged", "bool", "The item arrived damaged and the customer has supplied photos."),
    Field("order_total", "float", "Total paid for the whole order.", unit="USD"),
]

NORTHWIND_OLD = """Northwind Home — returns, for customer care (rev. 7)

We would rather take a return than lose a customer, but resale costs matter, so please apply these rules the same way every time.

If an item arrived damaged, refund it to the original card. This applies whatever the category and however long ago it was delivered; just make sure the photos are attached to the ticket.

Final-sale items are not returnable unless they arrived damaged.

Any other item can be returned if the request is opened within 30 days of delivery. We count the delivery date as day 0, and the window closes at the start of day 30: a request opened on day 30 is already too late. Inside the window, refund to the original card, with one exception: electronics whose packaging has been opened are refunded as store credit instead. Requests opened after the window has closed are declined.

Orders over $500 ship with a prepaid return label in the box; for smaller orders the customer pays return postage. Postage has no bearing on any of the above."""

NORTHWIND_NEW = """Northwind Home — returns, for customer care (rev. 8)

We would rather take a return than lose a customer, but resale costs matter, so please apply these rules the same way every time.

If an item arrived damaged, refund it to the original card. This applies whatever the category and however long ago it was delivered; just make sure the photos are attached to the ticket.

Final-sale items are not returnable unless they arrived damaged.

Any other item can be returned if the request is opened no later than day 30 after delivery. We count the delivery date as day 0, so a request opened on day 30 is still accepted and one opened on day 31 is too late. Inside the window, refund to the original card, with one exception: electronics whose packaging has been opened are refunded as store credit instead. Requests opened after the window has closed are declined.

Orders over $500 ship with a prepaid return label in the box; for smaller orders the customer pays return postage. Postage has no bearing on any of the above."""

NORTHWIND_REF = """def decide(case):
    if case["arrived_damaged"]:
        return "refund_to_card"
    if case["category"] == "final_sale":
        return "decline"
    if case["days_since_delivery"] {cmp} 30:
        return "decline"
    if case["category"] == "electronics" and case["opened"]:
        return "store_credit"
    return "refund_to_card"
"""


def nw(days, category="general", opened=False, damaged=False, total=84.0):
    return {"days_since_delivery": days, "category": category, "opened": opened, "arrived_damaged": damaged,
            "order_total": total}


KESTREL_FIELDS = [
    Field("days_since_purchase", "int", "Days from the purchase date (day 0) to the day the customer brings the "
          "item back or starts an online return.", unit="days"),
    Field("category", "enum", "Product category.", values=["apparel", "footwear", "equipment", "gift_card"]),
    Field("club_member", "bool", "The customer is a Kestrel Club member at the time of the return."),
    Field("has_receipt", "bool", "The customer presents a receipt or an order number."),
    Field("worn_outdoors", "bool", "Staff judge that the item has been used outdoors (dirt on soles, wear marks)."),
]

KESTREL_OLD = """Kestrel Outdoor — in-store and online returns

Gift cards are never refunded or exchanged.

Our return window is 45 days from the date of purchase, and the 45th day still counts. Outside the window we can't refund or exchange anything.

Inside the window:
- Footwear that has been worn outdoors can be exchanged for another size or model but not refunded. Any other item that has been used outdoors can't be returned at all, receipt or not.
- Without a receipt or an order number, we can offer an exchange only.
- Otherwise, refund to the original payment method.

Kestrel Club members earn points on everything they buy, and returned items have their points reversed. Please mention this at the till."""

KESTREL_NEW = """Kestrel Outdoor — in-store and online returns

Gift cards are never refunded or exchanged.

Our return window is 45 days from the date of purchase, and the 45th day still counts. Kestrel Club members get a longer window of 90 days (the 90th day still counts) on apparel and footwear; equipment stays on the 45-day window for everyone. Outside the applicable window we can't refund or exchange anything.

Inside the window:
- Footwear that has been worn outdoors can be exchanged for another size or model but not refunded. Any other item that has been used outdoors can't be returned at all, receipt or not.
- Without a receipt or an order number, we can offer an exchange only.
- Otherwise, refund to the original payment method.

Kestrel Club members earn points on everything they buy, and returned items have their points reversed. Please mention this at the till."""

KESTREL_REF_OLD = """def decide(case):
    if case["category"] == "gift_card":
        return "decline"
    if case["days_since_purchase"] > 45:
        return "decline"
    if case["worn_outdoors"]:
        if case["category"] == "footwear":
            return "exchange_only"
        return "decline"
    if not case["has_receipt"]:
        return "exchange_only"
    return "refund"
"""

KESTREL_REF_NEW = """def decide(case):
    if case["category"] == "gift_card":
        return "decline"
    window = 45
    if case["club_member"] and case["category"] in ("apparel", "footwear"):
        window = 90
    if case["days_since_purchase"] > window:
        return "decline"
    if case["worn_outdoors"]:
        if case["category"] == "footwear":
            return "exchange_only"
        return "decline"
    if not case["has_receipt"]:
        return "exchange_only"
    return "refund"
"""


def ks(days, category="apparel", member=False, receipt=True, worn=False):
    return {"days_since_purchase": days, "category": category, "club_member": member, "has_receipt": receipt,
            "worn_outdoors": worn}


# --------------------------------------------------------------------------------------------------------------------
# Family: airline_fees
# --------------------------------------------------------------------------------------------------------------------

BAG_FIELDS = [
    Field("fare", "enum", "Fare brand on the ticket.", values=["light", "classic", "flex"]),
    Field("route", "enum", "Whether the journey is within one country or crosses a border.",
          values=["domestic", "international"]),
    Field("bag_index", "int", "Position of this bag among the passenger's checked bags on this booking: 1 for the "
          "first bag, 2 for the second, and so on."),
    Field("weight_kg", "float", "Weight of this bag at drop-off. Never above 32.", unit="kg"),
    Field("elite_status", "enum", "Passenger's frequent-flyer status.", values=["none", "silver", "gold"]),
    Field("paid_online", "bool", "The charge is paid during online check-in rather than at the airport desk."),
]

BAG_OLD = """Aurel Air — checked baggage charges

Each checked bag is priced on its own. Quote the total charge for the one bag in question, in euros, as a number (0 if nothing is due).

Included allowance. Classic fares include one checked bag at no charge and Flex fares include two. Light fares include no checked bags. Gold members get one extra free bag on top of their fare's allowance, whatever the fare. Silver status carries no baggage benefit at the moment.

Bags beyond the allowance cost €40 each on domestic routes and €60 each on international routes. Paying during online check-in takes €10 off that charge; there is no discount at the airport desk.

Weight. Every bag weighing more than 23 kg also attracts an overweight surcharge of €50, which is added whether or not the bag itself was free. The online discount never applies to the overweight surcharge. Bags over 32 kg are not accepted as checked baggage and go through cargo, which is outside this note.

Cabin bags and sports equipment are covered in separate notes."""

BAG_NEW = """Aurel Air — checked baggage charges (revised for the summer schedule)

Each checked bag is priced on its own. Quote the total charge for the one bag in question, in euros, as a number (0 if nothing is due).

Included allowance. Classic fares include one checked bag at no charge and Flex fares include two. Light fares include no checked bags. Gold members get one extra free bag on top of their fare's allowance, whatever the fare. Silver status carries no baggage benefit at the moment.

Bags beyond the allowance cost €40 each on domestic routes and €60 each on international routes. Paying during online check-in takes €10 off that charge; there is no discount at the airport desk.

Weight. The overweight threshold has come down. Every bag weighing more than 20 kg now attracts an overweight surcharge of €50, rising to €75 for a bag weighing more than 28 kg (the €75 replaces the €50, it is not added to it). The surcharge is added whether or not the bag itself was free, and the online discount never applies to it. Bags over 32 kg are not accepted as checked baggage and go through cargo, which is outside this note.

Cabin bags and sports equipment are covered in separate notes."""

BAG_REF = """def decide(case):
    allowance = {"light": 0, "classic": 1, "flex": 2}[case["fare"]]
    if case["elite_status"] == "gold":
        allowance += 1
    charge = 0
    if case["bag_index"] > allowance:
        charge = 40 if case["route"] == "domestic" else 60
        if case["paid_online"]:
            charge -= 10
    w = case["weight_kg"]
{weight}    return charge
"""
BAG_WEIGHT_OLD = """    if w > 23:
        charge += 50
"""
BAG_WEIGHT_NEW = """    if w > 28:
        charge += 75
    elif w > 20:
        charge += 50
"""


def bag(fare, route, index, kg, status="none", online=False):
    return {"fare": fare, "route": route, "bag_index": index, "weight_kg": kg, "elite_status": status,
            "paid_online": online}


CHANGE_FIELDS = [
    Field("fare", "enum", "Fare brand on the ticket.", values=["light", "classic", "flex"]),
    Field("hours_before_departure", "float", "Time from the change request to the scheduled departure of the "
          "original flight. Always positive.", unit="hours"),
    Field("airline_disruption", "bool", "Aurel Air cancelled the original flight or moved its departure by more "
          "than three hours."),
    Field("fare_difference_eur", "float", "Fare of the new flight minus fare of the original; negative when the "
          "new flight is cheaper.", unit="EUR"),
]

CHANGE_OLD = """Voluntary flight changes — contact-centre guidance

This note covers moving a passenger to a different flight on the same route.

If we cancelled the original flight or moved its departure by more than three hours, the passenger can switch to any of our flights on the route free of charge, and nothing else in this note applies.

Otherwise it depends on the fare:
• Light tickets cannot be changed.
• Flex tickets can be changed free of charge at any time before departure.
• Classic tickets can be changed for a change fee if the request comes in at least 3 days before departure. Closer to departure than that, a Classic ticket can no longer be changed.

Any fare difference is collected (or, for Flex only, refunded) on top of the change itself. The size of the fare difference never affects whether a change is allowed or which kind of change it is.

Agents should offer the passenger the cheapest same-day alternative first."""

CHANGE_NEW = """Voluntary flight changes — contact-centre guidance

This note covers moving a passenger to a different flight on the same route.

If we cancelled the original flight or moved its departure by more than three hours, the passenger can switch to any of our flights on the route free of charge, and nothing else in this note applies.

Otherwise it depends on the fare:
• Light tickets cannot be changed.
• Flex tickets can be changed free of charge at any time before departure.
• Classic tickets can be changed free of charge if the request comes in 14 days (336 hours) or more before departure. If it comes in less than 14 days but at least 24 hours before departure, the change costs a change fee. With less than 24 hours to go, a Classic ticket can no longer be changed.

Any fare difference is collected (or, for Flex only, refunded) on top of the change itself. The size of the fare difference never affects whether a change is allowed or which kind of change it is.

Agents should offer the passenger the cheapest same-day alternative first."""

CHANGE_REF_OLD = """def decide(case):
    if case["airline_disruption"]:
        return "free_change"
    if case["fare"] == "light":
        return "not_changeable"
    if case["fare"] == "flex":
        return "free_change"
    if case["hours_before_departure"] >= 72:
        return "change_with_fee"
    return "not_changeable"
"""

CHANGE_REF_NEW = """def decide(case):
    if case["airline_disruption"]:
        return "free_change"
    if case["fare"] == "light":
        return "not_changeable"
    if case["fare"] == "flex":
        return "free_change"
    hours = case["hours_before_departure"]
    if hours >= 336:
        return "free_change"
    if hours >= 24:
        return "change_with_fee"
    return "not_changeable"
"""


def chg(fare, hours, disruption=False, diff=0.0):
    return {"fare": fare, "hours_before_departure": hours, "airline_disruption": disruption,
            "fare_difference_eur": diff}


# --------------------------------------------------------------------------------------------------------------------
# Family: fitness_classes
# --------------------------------------------------------------------------------------------------------------------

STUDIO_FIELDS = [
    Field("status", "enum", "What happened to the booking: the member cancelled it, or did not cancel and did not "
          "attend.", values=["cancelled", "no_show"]),
    Field("minutes_before_start", "int", "For cancelled bookings, minutes between the cancellation and the "
          "scheduled class start. 0 for no-shows.", unit="minutes"),
    Field("class_type", "enum", "Kind of class booked.", values=["group", "reformer"]),
    Field("membership", "enum", "Member's plan.", values=["standard", "premium"]),
    Field("late_cancels_this_month", "int", "Earlier late cancellations of group classes by this member in the "
          "current calendar month, not counting this booking. Reformer cancellations are not counted."),
]

STUDIO_OLD = """Studio Nine — class cancellations (front desk reference)

Members can cancel a booking free of charge up to 12 hours before the class starts. A cancellation made less than 12 hours before the start is a late cancellation. Not turning up without cancelling is a no-show.

Group classes: a member's first late cancellation of a group class in a calendar month gets a warning only; any further late group-class cancellation that month is charged the late-cancel fee. No-shows are always charged.

Reformer classes have limited beds and a waitlist, so there is no warning: every late cancellation and every no-show is charged.

Premium members are never charged for a late cancellation, reformer classes included; they get a warning instead. They are charged for no-shows like everyone else.

The app sends members a reminder 24 hours before each class."""

STUDIO_NEW = """Studio Nine — class cancellations (front desk reference)

Members can cancel a group class free of charge up to 4 hours before it starts. Reformer classes keep the 12-hour cut-off: they can be cancelled free of charge up to 12 hours before the start. A cancellation made after the cut-off for that class is a late cancellation. Not turning up without cancelling is a no-show.

Group classes: a member's first late cancellation of a group class in a calendar month gets a warning only; any further late group-class cancellation that month is charged the late-cancel fee. No-shows are always charged.

Reformer classes have limited beds and a waitlist, so there is no warning: every late cancellation and every no-show is charged.

Premium members are never charged for a late cancellation, reformer classes included; they get a warning instead. They are charged for no-shows like everyone else.

The app sends members a reminder 24 hours before each class."""

STUDIO_REF = """def decide(case):
    if case["status"] == "no_show":
        return "charge_fee"
{cutoff}    if case["minutes_before_start"] >= cutoff:
        return "no_charge"
    if case["membership"] == "premium":
        return "warning"
    if case["class_type"] == "reformer":
        return "charge_fee"
    if case["late_cancels_this_month"] == 0:
        return "warning"
    return "charge_fee"
"""
STUDIO_CUTOFF_OLD = "    cutoff = 720\n"
STUDIO_CUTOFF_NEW = "    cutoff = 720 if case[\"class_type\"] == \"reformer\" else 240\n"


def st(minutes, class_type="group", membership="standard", prior=0, status="cancelled"):
    return {"status": status, "minutes_before_start": minutes, "class_type": class_type, "membership": membership,
            "late_cancels_this_month": prior}


CLIMB_FIELDS = [
    Field("cancelled_by", "enum", "Who cancelled the coaching session.", values=["client", "coach"]),
    Field("hours_notice", "float", "Hours between the cancellation and the session start.", unit="hours"),
    Field("package", "enum", "How the client pays for coaching.", values=["single", "pack_of_10", "unlimited"]),
    Field("doctors_note", "bool", "The client has supplied a doctor's note covering the session date."),
    Field("forfeits_last_90_days", "int", "Sessions this client has forfeited in the 90 days before this "
          "cancellation, not counting this one."),
]

CLIMB_OLD = """Harbor Climb — cancelling a coaching session

If the coach cancels, the client always gets the session back.

A client who cancels with at least 24 hours' notice has the session credit restored. With less notice than that, the session is forfeited.

Unlimited-plan clients don't pay per session, but the same notice rule applies to them so that coaches' time is protected.

We don't accept medical notes as grounds for a late cancellation; we ask clients to book with care instead."""

CLIMB_NEW = """Harbor Climb — cancelling a coaching session

If the coach cancels, the client always gets the session back.

A client who cancels with at least 24 hours' notice has the session credit restored. With less notice than that, the session is forfeited.

Unlimited-plan clients don't pay per session, but the same notice rule applies to them so that coaches' time is protected.

Medical override: a client who provides a doctor's note covering the session date has the session restored however short the notice, and this takes precedence over the notice rule above. The override is not available to a client who has already forfeited two or more sessions in the previous 90 days; for them the notice rule applies as normal."""

CLIMB_REF_OLD = """def decide(case):
    if case["cancelled_by"] == "coach":
        return "restore_session"
    if case["hours_notice"] >= 24:
        return "restore_session"
    return "forfeit_session"
"""

CLIMB_REF_NEW = """def decide(case):
    if case["cancelled_by"] == "coach":
        return "restore_session"
    if case["doctors_note"] and case["forfeits_last_90_days"] < 2:
        return "restore_session"
    if case["hours_notice"] >= 24:
        return "restore_session"
    return "forfeit_session"
"""


def cl(hours, note=False, forfeits=0, package="single", by="client"):
    return {"cancelled_by": by, "hours_notice": hours, "package": package, "doctors_note": note,
            "forfeits_last_90_days": forfeits}


# --------------------------------------------------------------------------------------------------------------------
# Family: expense_approval
# --------------------------------------------------------------------------------------------------------------------

EXPENSE_FIELDS = [
    Field("amount_usd", "float", "Amount claimed.", unit="USD"),
    Field("category", "enum", "Expense category chosen by the submitter.",
          values=["meals", "travel", "software", "equipment", "client_entertainment"]),
    Field("has_receipt", "bool", "An itemised receipt is attached."),
    Field("submitter_level", "enum", "Job level of the person submitting.", values=["ic", "manager", "director"]),
    Field("days_since_expense", "int", "Days between the date the expense was incurred and the date the claim "
          "was submitted.", unit="days"),
    Field("preapproved", "bool", "A pre-approval ticket is linked to the claim."),
]

EXPENSE_OLD = """Expense claims — routing rules for the reimbursement tool

1. Claims submitted more than 90 days after the expense was incurred are rejected.
2. A claim of $75 or more must have a receipt. A claim of $75 or more without one is rejected; below $75 a receipt is optional.
3. Client entertainment always goes to finance review, whatever the amount.
4. Equipment over $1,000 goes to finance review unless it was pre-approved.
5. Otherwise, claims up to $500 are approved automatically and anything above $500 goes to the submitter's manager. For directors the automatic-approval limit is $2,000 instead of $500.

Rules are applied in the order listed; the first one that matches decides the claim.

Per-diem rates for international travel are published separately by the travel desk."""

EXPENSE_NEW = """Expense claims — routing rules for the reimbursement tool

Finance has tightened two limits this quarter (rules 1 and 2).

1. Claims submitted more than 60 days after the expense was incurred are rejected.
2. A claim of $25 or more must have a receipt. A claim of $25 or more without one is rejected; below $25 a receipt is optional.
3. Client entertainment always goes to finance review, whatever the amount.
4. Equipment over $1,000 goes to finance review unless it was pre-approved.
5. Otherwise, claims up to $500 are approved automatically and anything above $500 goes to the submitter's manager. For directors the automatic-approval limit is $2,000 instead of $500.

Rules are applied in the order listed; the first one that matches decides the claim.

Per-diem rates for international travel are published separately by the travel desk."""

EXPENSE_REF = """def decide(case):
    amount = case["amount_usd"]
    if case["days_since_expense"] > {days}:
        return "reject"
    if amount >= {receipt} and not case["has_receipt"]:
        return "reject"
    if case["category"] == "client_entertainment":
        return "finance_review"
    if case["category"] == "equipment" and amount > 1000 and not case["preapproved"]:
        return "finance_review"
    limit = 2000 if case["submitter_level"] == "director" else 500
    if amount <= limit:
        return "auto_approve"
    return "manager_review"
"""


def ex(amount, category="meals", receipt=True, level="ic", days=5, pre=False):
    return {"amount_usd": amount, "category": category, "has_receipt": receipt, "submitter_level": level,
            "days_since_expense": days, "preapproved": pre}


TRAVEL_FIELDS = [
    Field("trip_cost_usd", "float", "Total booked cost of the trip (flights, hotel, rail).", unit="USD"),
    Field("destination", "enum", "Domestic or international trip.", values=["domestic", "international"]),
    Field("days_until_departure", "int", "Days between booking and the outbound departure.", unit="days"),
    Field("cabin", "enum", "Requested flight cabin.", values=["economy", "premium_economy", "business"]),
    Field("longest_segment_hours", "float", "Scheduled duration of the longest single flight segment.",
          unit="hours"),
    Field("traveller_role", "enum", "Traveller's role.", values=["employee", "executive"]),
    Field("client_funded", "bool", "The client has contractually agreed to reimburse this trip."),
]

TRAVEL_OLD = """Travel approvals — rules for the booking assistant

Check the cabin first. A request for a cabin that isn't allowed is denied, whatever else applies.
- Business class is allowed only when the longest flight segment is longer than 6 hours. Executives may book business class on any flight.
- Premium economy is allowed when the longest segment is longer than 4 hours.
- Economy is always allowed.

If the cabin is allowed, two things send a request to a VP for sign-off: a trip costing more than $4,000, or an international trip booked fewer than 14 days before departure.

Everything else is approved.

Please book refundable hotel rates where the difference is under 10%."""

TRAVEL_NEW = """Travel approvals — rules for the booking assistant

Check the cabin first. A request for a cabin that isn't allowed is denied, whatever else applies.
- Business class is allowed only when the longest flight segment is longer than 6 hours. Executives may book business class on any flight.
- Premium economy is allowed when the longest segment is longer than 4 hours.
- Economy is always allowed.

If the cabin is allowed, two things send a request to a VP for sign-off: a trip costing more than $4,000, or an international trip booked fewer than 14 days before departure.

Client-funded trips: where the client has contractually agreed to reimburse the trip, the VP sign-off rules above do not apply and the trip is approved without sign-off. The cabin rules still apply in full.

Everything else is approved.

Please book refundable hotel rates where the difference is under 10%."""

TRAVEL_REF = """def decide(case):
    cabin = case["cabin"]
    segment = case["longest_segment_hours"]
    if cabin == "business" and case["traveller_role"] != "executive" and not segment > 6:
        return "deny"
    if cabin == "premium_economy" and not segment > 4:
        return "deny"
{override}    if case["trip_cost_usd"] > 4000:
        return "needs_vp"
    if case["destination"] == "international" and case["days_until_departure"] < 14:
        return "needs_vp"
    return "approve"
"""
TRAVEL_OVERRIDE = """    if case["client_funded"]:
        return "approve"
"""


def tr(cost, cabin="economy", segment=2.0, destination="domestic", days=30, role="employee", funded=False):
    return {"trip_cost_usd": cost, "destination": destination, "days_until_departure": days, "cabin": cabin,
            "longest_segment_hours": segment, "traveller_role": role, "client_funded": funded}


# --------------------------------------------------------------------------------------------------------------------
# Family: account_access
# --------------------------------------------------------------------------------------------------------------------

SIGNIN_FIELDS = [
    Field("failed_attempts", "int", "Failed sign-in attempts since the last successful sign-in, before this one."),
    Field("second_factor", "enum", "Second factor the user has set up, if any.",
          values=["none", "sms", "authenticator_app", "hardware_key"]),
    Field("new_device", "bool", "The device has not signed in to this account before."),
    Field("country_matches_profile", "bool", "The sign-in country matches the country on the user's profile."),
    Field("account_type", "enum", "Kind of account.", values=["personal", "business_admin"]),
]

SIGNIN_OLD = """Sign-in risk rules (identity team, v3)

These rules decide what happens when someone enters the correct password.

- If there have been 5 or more failed attempts since the last successful sign-in, the account is locked and the user has to go through account recovery.
- Otherwise, a sign-in from a new device, or from a country other than the one on the profile, needs a second factor.
- Business admin accounts need a second factor on every sign-in.
- If a second factor is needed but the user has none set up (no SMS, app or key), the account is locked.
- Everything else is allowed.

We'll revisit SMS as a factor next year; for now it counts the same as the others."""

SIGNIN_NEW = """Sign-in risk rules (identity team, v4)

These rules decide what happens when someone enters the correct password.

- If there have been 5 or more failed attempts since the last successful sign-in, the account is locked and the user has to go through account recovery. Exception: users whose second factor is a hardware security key are not locked; they must complete the second factor instead, even on a known device. Users with SMS or an authenticator app are still locked.
- Otherwise, a sign-in from a new device, or from a country other than the one on the profile, needs a second factor.
- Business admin accounts need a second factor on every sign-in.
- If a second factor is needed but the user has none set up (no SMS, app or key), the account is locked.
- Everything else is allowed.

We'll revisit SMS as a factor next year; for now it counts the same as the others."""

SIGNIN_REF = """def decide(case):
    if case["failed_attempts"] >= 5:
{lockout}    needed = case["new_device"] or not case["country_matches_profile"] or case["account_type"] == "business_admin"
    if needed:
        if case["second_factor"] == "none":
            return "lock"
        return "require_second_factor"
    return "allow"
"""
SIGNIN_LOCK_OLD = "        return \"lock\"\n"
SIGNIN_LOCK_NEW = """        if case["second_factor"] == "hardware_key":
            return "require_second_factor"
        return "lock"
"""


def si(failed, factor="hardware_key", new_device=False, country=True, account="personal"):
    return {"failed_attempts": failed, "second_factor": factor, "new_device": new_device,
            "country_matches_profile": country, "account_type": account}


STEPUP_FIELDS = [
    Field("action", "enum", "Dashboard action being attempted.",
          values=["view_billing", "invite_user", "export_data", "change_payout_account"]),
    Field("role", "enum", "User's role in the workspace.", values=["member", "admin", "owner"]),
    Field("minutes_since_auth", "int", "Minutes since the user last entered their password or completed a second "
          "factor.", unit="minutes"),
    Field("on_office_network", "bool", "The request comes from the company's office network."),
]

STEPUP_OLD = """Sensitive actions in the dashboard

Members can view billing but none of the other actions below; those are forbidden for them. Admins can do everything except change the payout account. Owners can do everything, and only owners can change the payout account.

For permitted actions, we ask the user to sign in again when their last authentication is too old:
- changing the payout account: re-authenticate if it has been more than 2 hours;
- exporting data: re-authenticate if it has been more than 12 hours;
- inviting a user or viewing billing: no re-authentication needed.

Being on the office network doesn't change any of this."""

STEPUP_NEW = """Sensitive actions in the dashboard

Members can view billing but none of the other actions below; those are forbidden for them. Admins can do everything except change the payout account. Owners can do everything, and only owners can change the payout account.

For permitted actions, we ask the user to sign in again when their last authentication is too old. Following the security review, the limits are now much shorter:
- changing the payout account: re-authenticate if it has been more than 15 minutes;
- exporting data: re-authenticate if it has been more than 1 hour;
- inviting a user or viewing billing: no re-authentication needed.

Being on the office network doesn't change any of this."""

STEPUP_REF = """def decide(case):
    action = case["action"]
    role = case["role"]
    if role == "member" and action != "view_billing":
        return "forbid"
    if action == "change_payout_account" and role != "owner":
        return "forbid"
    age = case["minutes_since_auth"]
    if action == "change_payout_account" and age > {payout}:
        return "reauthenticate"
    if action == "export_data" and age > {export}:
        return "reauthenticate"
    return "proceed"
"""


def su(action, role, minutes, office=False):
    return {"action": action, "role": role, "minutes_since_auth": minutes, "on_office_network": office}


# --------------------------------------------------------------------------------------------------------------------
# Family: subscription_billing
# --------------------------------------------------------------------------------------------------------------------

REFUND_FIELDS = [
    Field("plan", "enum", "Billing cycle of the subscription.", values=["monthly", "annual"]),
    Field("price_cents", "int", "Price paid for the current billing period.", unit="cents"),
    Field("days_into_period", "int", "Days since the current billing period began; the payment date is day 0.",
          unit="days"),
    Field("first_period", "bool", "The current period is the customer's first ever paid period."),
    Field("reason", "enum", "Why the customer is cancelling.", values=["customer_choice", "acknowledged_outage"]),
]

REFUND_OLD = """Ledgerly — refunds on cancellation (billing operations)

Give the refund for the current billing period as a whole number of cents (0 when nothing is refunded).

If the customer is cancelling because of an outage we have acknowledged on the status page, refund the full price of the current period, whatever the plan or timing.

Monthly plans: no refund once the month has started, except that a customer cancelling within 7 days of their very first payment (day 7 included) gets the full price back.

Annual plans:
- days 0 to 29 of the billing year: full refund;
- from day 30 up to and including day 179: refund half of the price, rounded down to a whole cent, minus a $25 processing fee (never below 0);
- from day 180: no refund.

Refunds go back to the card on file and take 5–10 business days to appear."""

REFUND_NEW = """Ledgerly — refunds on cancellation (billing operations)

Give the refund for the current billing period as a whole number of cents (0 when nothing is refunded).

If the customer is cancelling because of an outage we have acknowledged on the status page, refund the full price of the current period, whatever the plan or timing.

Monthly plans: no refund once the month has started, except that a customer cancelling within 7 days of their very first payment (day 7 included) gets the full price back.

Annual plans:
- days 0 to 29 of the billing year: full refund;
- from day 30 up to and including day 179: refund 75% of the price, rounded down to a whole cent, minus a $25 processing fee (never below 0);
- from day 180: no refund.

Refunds go back to the card on file and take 5–10 business days to appear."""

REFUND_REF = """def decide(case):
    price = case["price_cents"]
    days = case["days_into_period"]
    if case["reason"] == "acknowledged_outage":
        return price
    if case["plan"] == "monthly":
        if case["first_period"] and days <= 7:
            return price
        return 0
    if days < 30:
        return price
    if days < 180:
        return max(0, {partial} - 2500)
    return 0
"""


def rf(plan, price, days, first=False, reason="customer_choice"):
    return {"plan": plan, "price_cents": price, "days_into_period": days, "first_period": first, "reason": reason}


DUNNING_FIELDS = [
    Field("days_past_due", "int", "Whole days since the renewal payment failed or the invoice fell due; 0 on that "
          "day itself.", unit="days"),
    Field("plan", "enum", "Subscription plan.", values=["starter", "team", "enterprise"]),
    Field("invoice_terms", "bool", "The customer pays by invoice under a signed contract instead of by card."),
    Field("failed_retries", "int", "Automatic card retries that have also failed so far."),
]

DUNNING_OLD = """Failed renewals — account status (billing runbook §4)

When a card renewal fails, the account stays fully active while fewer than 7 days have passed since the failed charge. After that the account is read-only, and once the payment is more than 21 days overdue the account is suspended.

Enterprise accounts follow the same active and read-only rules but are never suspended automatically: where another account would be suspended, an enterprise account stays read-only until its account manager steps in.

Customers on invoice terms are outside the card rules above: their accounts stay fully active up to and including day 30 past due and are read-only after that. They are never suspended automatically.

We retry the card automatically on days 1, 3 and 5. Retries don't change the status rules."""

DUNNING_NEW = """Failed renewals — account status (billing runbook §4, revised)

When a card renewal fails, the account stays fully active up to and including day 7 after the failed charge. After that the account is read-only, and once the payment is 21 or more days overdue the account is suspended.

Enterprise accounts follow the same active and read-only rules but are never suspended automatically: where another account would be suspended, an enterprise account stays read-only until its account manager steps in.

Customers on invoice terms are outside the card rules above: their accounts stay fully active up to and including day 30 past due and are read-only after that. They are never suspended automatically.

We retry the card automatically on days 1, 3 and 5. Retries don't change the status rules."""

DUNNING_REF = """def decide(case):
    days = case["days_past_due"]
    if case["invoice_terms"]:
        if days <= 30:
            return "active"
        return "read_only"
    if days {active_cmp} 7:
        return "active"
    if case["plan"] != "enterprise" and days {suspend_cmp} 21:
        return "suspended"
    return "read_only"
"""


def dn(days, plan="starter", invoice=False, retries=3):
    return {"days_past_due": days, "plan": plan, "invoice_terms": invoice, "failed_retries": retries}


# --------------------------------------------------------------------------------------------------------------------
# The twelve amendments
# --------------------------------------------------------------------------------------------------------------------

SPECS = [
    dict(
        id="screen-retail-01", family="retail_returns", edit_kind="boundary",
        fields=NORTHWIND_FIELDS, outputs=["refund_to_card", "store_credit", "decline"],
        old=(NORTHWIND_OLD, NORTHWIND_REF.replace("{cmp}", ">=")),
        new=(NORTHWIND_NEW, NORTHWIND_REF.replace("{cmp}", ">")),
        note="Exclusive day-30 cut-off becomes inclusive. Day 30 moves; day 29 and day 31 do not. Damaged and "
             "final-sale precedence is untouched; opened electronics at day 30 move to store credit, not to a card "
             "refund. order_total and postage are distractors.",
        pairs=[
            pair("boundary", nw(30), ("decline", "refund_to_card"), nw(31), "decline"),
            pair("boundary", nw(30, "electronics", opened=True), ("decline", "store_credit"),
                 nw(29, "electronics", opened=True), "store_credit"),
            pair("exception", nw(30, "electronics"), ("decline", "refund_to_card"),
                 nw(30, "final_sale"), "decline"),
            pair("exception", nw(30, opened=True, total=640.0), ("decline", "refund_to_card"),
                 nw(45, "final_sale", damaged=True), "refund_to_card"),
            pair("ordinary", nw(30, total=19.99), ("decline", "refund_to_card"), nw(12, total=19.99),
                 "refund_to_card"),
        ],
    ),
    dict(
        id="screen-retail-02", family="retail_returns", edit_kind="exception",
        fields=KESTREL_FIELDS, outputs=["refund", "exchange_only", "decline"],
        old=(KESTREL_OLD, KESTREL_REF_OLD), new=(KESTREL_NEW, KESTREL_REF_NEW),
        note="Members-only window extension to 90 days, and only for apparel and footwear. Tempting "
             "over-generalisations: non-members at day 60, members buying equipment at day 60. The extension "
             "changes only the window; worn and receipt rules still apply inside it. The points paragraph mentions "
             "members but decides nothing.",
        pairs=[
            pair("ordinary", ks(60, member=True), ("decline", "refund"), ks(60, member=False), "decline"),
            pair("exception", ks(70, "footwear", member=True, worn=True), ("decline", "exchange_only"),
                 ks(60, "equipment", member=True), "decline"),
            pair("boundary", ks(90, member=True), ("decline", "refund"), ks(91, member=True), "decline"),
            pair("exception", ks(50, member=True, receipt=False), ("decline", "exchange_only"),
                 ks(50, member=True, worn=True), "decline"),
            pair("boundary", ks(46, "footwear", member=True), ("decline", "refund"),
                 ks(45, "footwear", member=False), "refund"),
        ],
    ),
    dict(
        id="screen-airline-01", family="airline_fees", edit_kind="tighten",
        fields=BAG_FIELDS, outputs=NUMBER,
        old=(BAG_OLD, BAG_REF.replace("{weight}", BAG_WEIGHT_OLD)),
        new=(BAG_NEW, BAG_REF.replace("{weight}", BAG_WEIGHT_NEW)),
        note="Numeric fee in EUR. Overweight threshold drops from >23 kg to >20 kg and a second tier (>28 kg, EUR 75, "
             "replacing not adding) appears. Traps: exactly 20/23/28 kg are not 'more than'; the surcharge applies to "
             "free bags; the online discount never touches the surcharge; Gold adds a free bag but Silver does not.",
        pairs=[
            pair("boundary", bag("classic", "domestic", 1, 22.0), (0, 50), bag("classic", "domestic", 1, 20.0), 0),
            pair("ordinary", bag("light", "international", 1, 29.0, online=True), (100, 125),
                 bag("light", "international", 1, 18.0, online=True), 50),
            pair("exception", bag("flex", "domestic", 3, 21.5, status="gold"), (0, 50),
                 bag("flex", "domestic", 3, 19.0, status="silver"), 40),
            pair("boundary", bag("classic", "international", 2, 28.5, online=True), (100, 125),
                 bag("classic", "international", 2, 28.0, online=True), 100),
            pair("ordinary", bag("light", "domestic", 1, 23.0, status="gold"), (0, 50),
                 bag("light", "domestic", 2, 19.0, status="gold"), 40),
        ],
    ),
    dict(
        id="screen-airline-02", family="airline_fees", edit_kind="relax",
        fields=CHANGE_FIELDS, outputs=["free_change", "change_with_fee", "not_changeable"],
        old=(CHANGE_OLD, CHANGE_REF_OLD), new=(CHANGE_NEW, CHANGE_REF_NEW),
        note="Classic change deadline relaxes from 3 days (72 h) to 24 h, and changes 14 days (336 h) or more ahead "
             "become free. The field is in hours while the prose speaks in days. Light stays unchangeable at any "
             "notice; disruption still makes every change free; fare difference is a distractor.",
        pairs=[
            pair("ordinary", chg("classic", 48.0), ("not_changeable", "change_with_fee"), chg("light", 48.0),
                 "not_changeable"),
            pair("boundary", chg("classic", 24.0), ("not_changeable", "change_with_fee"), chg("classic", 23.5),
                 "not_changeable"),
            pair("boundary", chg("classic", 336.0), ("change_with_fee", "free_change"), chg("classic", 335.0),
                 "change_with_fee"),
            pair("exception", chg("classic", 30.0, diff=-40.0), ("not_changeable", "change_with_fee"),
                 chg("classic", 10.0, disruption=True), "free_change"),
            pair("ordinary", chg("classic", 400.0, diff=85.0), ("change_with_fee", "free_change"),
                 chg("light", 400.0), "not_changeable"),
        ],
    ),
    dict(
        id="screen-fitness-01", family="fitness_classes", edit_kind="relax",
        fields=STUDIO_FIELDS, outputs=["no_charge", "warning", "charge_fee"],
        old=(STUDIO_OLD, STUDIO_REF.replace("{cutoff}", STUDIO_CUTOFF_OLD)),
        new=(STUDIO_NEW, STUDIO_REF.replace("{cutoff}", STUDIO_CUTOFF_NEW)),
        note="Free-cancellation cut-off for group classes relaxes from 12 h to 4 h; reformer stays at 12 h. The field "
             "is in minutes (240 / 720). Premium precedence over the reformer charge and the no-show charge are "
             "unchanged.",
        pairs=[
            pair("ordinary", st(300, prior=1), ("charge_fee", "no_charge"), st(300, "reformer"), "charge_fee"),
            pair("boundary", st(240, prior=2), ("charge_fee", "no_charge"), st(239, prior=2), "charge_fee"),
            pair("exception", st(600, membership="premium"), ("warning", "no_charge"),
                 st(600, "reformer", membership="premium"), "warning"),
            pair("ordinary", st(480), ("warning", "no_charge"), st(0, status="no_show"), "charge_fee"),
        ],
    ),
    dict(
        id="screen-fitness-02", family="fitness_classes", edit_kind="override",
        fields=CLIMB_FIELDS, outputs=["restore_session", "forfeit_session"],
        old=(CLIMB_OLD, CLIMB_REF_OLD), new=(CLIMB_NEW, CLIMB_REF_NEW),
        note="A medical override takes precedence over the notice rule, but is withdrawn for clients with two or more "
             "forfeits in 90 days. Those clients fall back to the notice rule (so with 24 h+ notice they still get the "
             "session back). The old text explicitly says notes don't count; a compiler reading the new text must not "
             "carry that sentence over.",
        pairs=[
            pair("exception", cl(5.0, note=True), ("forfeit_session", "restore_session"), cl(5.0, note=False),
                 "forfeit_session"),
            pair("boundary", cl(2.0, note=True, forfeits=1, package="pack_of_10"),
                 ("forfeit_session", "restore_session"), cl(2.0, note=True, forfeits=2, package="pack_of_10"),
                 "forfeit_session"),
            pair("ordinary", cl(12.0, note=True, package="unlimited"), ("forfeit_session", "restore_session"),
                 cl(30.0, note=True, forfeits=3, package="unlimited"), "restore_session"),
            pair("exception", cl(23.5, note=True, forfeits=1), ("forfeit_session", "restore_session"),
                 cl(1.0, forfeits=4, by="coach"), "restore_session"),
        ],
    ),
    dict(
        id="screen-expense-01", family="expense_approval", edit_kind="tighten",
        fields=EXPENSE_FIELDS, outputs=["auto_approve", "manager_review", "finance_review", "reject"],
        old=(EXPENSE_OLD, EXPENSE_REF.replace("{days}", "90").replace("{receipt}", "75")),
        new=(EXPENSE_NEW, EXPENSE_REF.replace("{days}", "60").replace("{receipt}", "25")),
        note="Two thresholds tighten: submission age 90 -> 60 days ('more than', so day 60 is fine) and receipt "
             "threshold $75 -> $25 ('$25 or more', so $25.00 needs one). First-match ordering means the new "
             "rejections pre-empt finance review and the director limit.",
        pairs=[
            pair("ordinary", ex(40.0, receipt=False), ("auto_approve", "reject"), ex(20.0, receipt=False),
                 "auto_approve"),
            pair("boundary", ex(25.0, "travel", receipt=False), ("auto_approve", "reject"),
                 ex(24.99, "travel", receipt=False), "auto_approve"),
            pair("boundary", ex(120.0, "software", days=61), ("auto_approve", "reject"),
                 ex(120.0, "software", days=60), "auto_approve"),
            pair("exception", ex(50.0, "client_entertainment", receipt=False), ("finance_review", "reject"),
                 ex(3000.0, "client_entertainment", days=30), "finance_review"),
            pair("exception", ex(1500.0, "travel", level="director", days=75), ("auto_approve", "reject"),
                 ex(1500.0, "travel", level="director", days=45), "auto_approve"),
        ],
    ),
    dict(
        id="screen-expense-02", family="expense_approval", edit_kind="override",
        fields=TRAVEL_FIELDS, outputs=["approve", "needs_vp", "deny"],
        old=(TRAVEL_OLD, TRAVEL_REF.replace("{override}", "")),
        new=(TRAVEL_NEW, TRAVEL_REF.replace("{override}", TRAVEL_OVERRIDE)),
        note="Client funding overrides the VP sign-off rules but explicitly not the cabin rules. Traps: approving a "
             "disallowed cabin because the client pays; segment exactly 6 h (or 4 h) is not 'longer than'.",
        pairs=[
            pair("ordinary", tr(5200.0, funded=True), ("needs_vp", "approve"), tr(5200.0), "needs_vp"),
            pair("exception", tr(2000.0, destination="international", days=7, funded=True), ("needs_vp", "approve"),
                 tr(2000.0, "business", 3.0, "international", 7, funded=True), "deny"),
            pair("boundary", tr(4500.0, "business", 6.5, funded=True), ("needs_vp", "approve"),
                 tr(4500.0, "business", 6.0, funded=True), "deny"),
            pair("exception", tr(8000.0, "business", 2.0, "international", 5, "executive", True),
                 ("needs_vp", "approve"), tr(1000.0, "premium_economy", 4.0, funded=True), "deny"),
        ],
    ),
    dict(
        id="screen-access-01", family="account_access", edit_kind="exception",
        fields=SIGNIN_FIELDS, outputs=["allow", "require_second_factor", "lock"],
        old=(SIGNIN_OLD, SIGNIN_REF.replace("{lockout}", SIGNIN_LOCK_OLD)),
        new=(SIGNIN_NEW, SIGNIN_REF.replace("{lockout}", SIGNIN_LOCK_NEW)),
        note="Lockout exception for hardware-key users only. Tempting over-generalisation to authenticator apps or SMS "
             "(they still lock). Under the exception a key user on a known device in the right country still needs "
             "the second factor; 4 failures stays below the lockout and is unchanged.",
        pairs=[
            pair("exception", si(6), ("lock", "require_second_factor"), si(6, "authenticator_app"), "lock"),
            pair("boundary", si(5), ("lock", "require_second_factor"), si(4), "allow"),
            pair("ordinary", si(9, new_device=True, account="business_admin"), ("lock", "require_second_factor"),
                 si(5, "sms", account="business_admin"), "lock"),
            pair("exception", si(5, country=False), ("lock", "require_second_factor"),
                 si(2, "none", new_device=True), "lock"),
        ],
    ),
    dict(
        id="screen-access-02", family="account_access", edit_kind="tighten",
        fields=STEPUP_FIELDS, outputs=["proceed", "reauthenticate", "forbid"],
        old=(STEPUP_OLD, STEPUP_REF.replace("{payout}", "120").replace("{export}", "720")),
        new=(STEPUP_NEW, STEPUP_REF.replace("{payout}", "15").replace("{export}", "60")),
        note="Re-authentication limits shorten from 2 h / 12 h to 15 min / 1 h; the field is in minutes. 'More than' "
             "makes 15 and 60 minutes still fine. Permissions take precedence: an admin changing the payout account is "
             "forbidden, never asked to re-authenticate. Office network and invite/billing are untouched.",
        pairs=[
            pair("ordinary", su("change_payout_account", "owner", 60), ("proceed", "reauthenticate"),
                 su("change_payout_account", "owner", 150), "reauthenticate"),
            pair("boundary", su("export_data", "admin", 61), ("proceed", "reauthenticate"),
                 su("export_data", "admin", 60), "proceed"),
            pair("boundary", su("change_payout_account", "owner", 16), ("proceed", "reauthenticate"),
                 su("change_payout_account", "owner", 15), "proceed"),
            pair("exception", su("export_data", "owner", 600, office=True), ("proceed", "reauthenticate"),
                 su("change_payout_account", "admin", 5), "forbid"),
            pair("ordinary", su("export_data", "admin", 720), ("proceed", "reauthenticate"),
                 su("invite_user", "admin", 5000), "proceed"),
        ],
    ),
    dict(
        id="screen-billing-01", family="subscription_billing", edit_kind="relax",
        fields=REFUND_FIELDS, outputs=NUMBER,
        old=(REFUND_OLD, REFUND_REF.replace("{partial}", "price // 2")),
        new=(REFUND_NEW, REFUND_REF.replace("{partial}", "price * 3 // 4")),
        note="Numeric refund in cents. The annual partial refund rises from 50% to 75%; the $25 fee (2500 cents) still "
             "comes off. Traps: dollars vs cents for the fee; day 30 and day 179 are in the partial band, day 180 is "
             "not; monthly plans and outage refunds are untouched.",
        pairs=[
            pair("ordinary", rf("annual", 12000, 90), (3500, 6500), rf("annual", 12000, 200), 0),
            pair("boundary", rf("annual", 23900, 30), (9450, 15425), rf("annual", 23900, 29), 23900),
            pair("boundary", rf("annual", 23900, 179), (9450, 15425), rf("annual", 23900, 180), 0),
            pair("exception", rf("annual", 9900, 45, first=True), (2450, 4925),
                 rf("annual", 9900, 45, reason="acknowledged_outage"), 9900),
            pair("ordinary", rf("annual", 30000, 100), (12500, 20000), rf("monthly", 1500, 20), 0),
        ],
    ),
    dict(
        id="screen-billing-02", family="subscription_billing", edit_kind="boundary",
        fields=DUNNING_FIELDS, outputs=["active", "read_only", "suspended"],
        old=(DUNNING_OLD, DUNNING_REF.replace("{active_cmp}", "<").replace("{suspend_cmp}", ">")),
        new=(DUNNING_NEW, DUNNING_REF.replace("{active_cmp}", "<=").replace("{suspend_cmp}", ">=")),
        note="Two boundaries move in opposite directions: grace becomes inclusive of day 7 (looser) and suspension "
             "starts at day 21 instead of day 22 (stricter). Enterprise is never suspended; invoice-terms customers "
             "follow their own 30-day rule. failed_retries is a distractor.",
        pairs=[
            pair("boundary", dn(7), ("read_only", "active"), dn(8), "read_only"),
            pair("boundary", dn(21, "team"), ("read_only", "suspended"), dn(20, "team"), "read_only"),
            pair("exception", dn(7, "enterprise"), ("read_only", "active"), dn(21, "enterprise"), "read_only"),
            pair("exception", dn(21, retries=1), ("read_only", "suspended"), dn(21, "team", invoice=True), "active"),
            pair("ordinary", dn(7, retries=2), ("read_only", "active"), dn(3, retries=2), "active"),
        ],
    ),
]


def build() -> tuple[list[Amendment], dict]:
    """Return the amendments and the hand-written truth labels keyed by amendment id."""
    amendments, labels = [], {}
    for spec in SPECS:
        pairs = [CasePair(changed=p["changed"], unchanged=p["unchanged"], stratum=p["stratum"]) for p in spec["pairs"]]
        labels[spec["id"]] = [{"changed": list(p["changed_truth"]), "unchanged": p["unchanged_truth"]}
                              for p in spec["pairs"]]
        amendments.append(Amendment(
            id=spec["id"], family=spec["family"], edit_kind=spec["edit_kind"],
            old=PolicyVersion(text=spec["old"][0], schema=spec["fields"], outputs=spec["outputs"],
                              reference=spec["old"][1]),
            new=PolicyVersion(text=spec["new"][0], schema=spec["fields"], outputs=spec["outputs"],
                              reference=spec["new"][1]),
            split="screen", lineage=f"screen-dec4-{spec['id']}", pairs=pairs, note=spec["note"],
        ))
    return amendments, labels


def main() -> None:
    amendments, _ = build()
    with OUT.open("w") as handle:
        for amendment in amendments:
            handle.write(json.dumps(amendment.to_dict(), ensure_ascii=False) + "\n")
    print(f"wrote {len(amendments)} amendments to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
