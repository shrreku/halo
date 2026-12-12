"""Natural operator-style prose for any rule tree, meaning-preserving by construction.

Each renderer is a hand-written function that walks the ordered decision list and states every
branch, its output and the fallback. Precedence is made explicit in words: an ordered list
("the first rule that fits decides"), later-stated overrides ("this overrides every rule above
it"), "regardless of", "unless an earlier rule applies", or exceptions listed after the general
rule with their own order of precedence. Numeric bounds always say whether the stated value
itself is included. Field names, comparison operators and code syntax never appear.

Renderers are split-owned lineages, like the controlled templates in `prose.py`: train and dev
each own three, and the held-out split owns three written separately (different wording and
structure). Families carry a small lexicon (natural field phrases, operator actions per output
token, decision-irrelevant clauses).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from .families import FAMILIES, Family
from .tree import AnyOf, Branch, Decision, Fee, Output, RuleTree, Test

_UNITS = {"kg": ("kilogram", "kilograms"), "USD": ("US dollar", "US dollars"), "EUR": ("euro", "euros"),
          "hours": ("hour", "hours"), "days": ("day", "days"), "months": ("month", "months"),
          "weeks": ("week", "weeks"), "cents": ("cent", "cents"), "GB": ("gigabyte", "gigabytes"),
          "km": ("kilometre", "kilometres"), "people": ("person", "people"), "pallets": ("pallet", "pallets"),
          "pages": ("page", "pages"), "litres": ("litre", "litres"), "sheets": ("sheet", "sheets")}


@dataclass(frozen=True)
class Lexicon:
    metric: str                  # noun phrase for the numeric field
    category: str                # clause; {a} = value with article, {v} = bare value(s)
    flag_yes: str
    flag_no: str
    actions: dict[str, str]      # imperative operator phrase per non-numeric output token
    fillers: tuple[str, ...]     # clauses that decide nothing


LEXICONS = {
    "baggage_fee": Lexicon(
        "the bag's weight", "the passenger is travelling on {a} fare",
        "the bag is registered as mobility equipment", "the bag is not registered as mobility equipment", {},
        ("Bag tags must show the passenger's surname.",
         "Oversized items are checked in at the special baggage counter.",
         "Staff weigh every bag on the calibrated belt scale.")),
    "expense_approval": Lexicon(
        "the claim total", "the claim was submitted by {a}",
        "finance has flagged the receipt as a duplicate", "finance has not flagged the receipt as a duplicate",
        {"allow": "allow the claim", "escalate": "escalate the claim to a finance reviewer", "deny": "deny the claim"},
        ("Claims should be filed in the same quarter as the expense where possible.",
         "Mileage is reimbursed under a separate policy.",
         "Attach the itinerary when the claim relates to travel.")),
    "access_role": Lexicon(
        "the requested access duration", "the requester holds {a} role",
        "security has placed a hold on the request", "security has not placed a hold on the request",
        {"allow": "allow the access", "deny": "deny the request", "escalate": "escalate the request to the security desk"},
        ("All access grants are logged for the quarterly audit.",
         "Requesters should name the system they need in the ticket.",
         "Access ends automatically at the close of the granted period.")),
    "subscription": Lexicon(
        "the number of completed paid months", "the subscriber is on {a} plan",
        "the account has an open billing dispute", "the account has no open billing dispute",
        {"allow": "allow the pause", "deny": "deny the pause", "escalate": "escalate the request to the billing team"},
        ("A paused plan keeps its saved settings.",
         "Customers get an email confirming any change to their plan.",
         "Support should note the customer's reason in the account log.")),
    "refund": Lexicon(
        "the time since delivery", "the customer is on the {v} tier",
        "the item was marked final sale at checkout", "the item was not marked final sale at checkout",
        {"refund": "refund the item", "store_credit": "issue store credit", "deny": "deny the request"},
        ("Prepaid shipping labels are emailed to the customer.",
         "Gift receipts are treated like ordinary receipts.",
         "Processing usually takes three to five business days.")),
    "class_cancellation": Lexicon(
        "the notice given before the class starts", "the booking is {a} enrollment",
        "the studio has verified a medical note", "the studio has not verified a medical note",
        {"refund": "refund the class", "deny": "deny the request", "escalate": "escalate the request to the studio manager"},
        ("Class schedules are published every Sunday evening.",
         "Mats and towels are available at the front desk.",
         "Instructors are copied on every cancellation for their records.")),
    "booking_change": Lexicon(
        "the time until scheduled arrival", "the booking was made on {a} fare",
        "the operator has recorded a service disruption", "the operator has not recorded a service disruption", {},
        ("Seat selections carry over to the changed booking.",
         "Changes are confirmed to the traveller by text message.",
         "Pets travel under a separate policy.")),
    "shipping": Lexicon(
        "the order value", "the order was placed with {v} delivery",
        "the shipping label has already been printed", "the shipping label has not been printed yet",
        {"allow": "allow the address change", "escalate": "escalate the change to the fulfillment lead",
         "deny": "deny the address change"},
        ("Gift wrapping cannot be added once an order is placed.",
         "Customers are emailed once their address is updated.",
         "International orders also follow the customs guide.")),
    "bike_rental": Lexicon(
        "the booked hire duration", "the bike is {a} bike",
        "the shop has recorded a service recovery credit", "the shop has not recorded a service recovery credit", {},
        ("Helmets are lent free of charge.",
         "The hire starts when the bike leaves the rack.",
         "Lost locks are handled under the damage policy.")),
    "lab_reservation": Lexicon(
        "the requested reservation length", "the person booking is {a}",
        "a supervisor is assigned to the session", "no supervisor is assigned to the session",
        {"allow": "allow the reservation", "deny": "deny the reservation",
         "escalate": "escalate the booking to the lab manager"},
        ("Bench bookings appear on the shared lab calendar.",
         "Please leave benches clean at the end of a session.",
         "Chemical orders go through the stores desk.")),
    "record_retention": Lexicon(
        "the time since the record closed", "the record is classed as {v}",
        "a routine disposal review is pending for the record", "no disposal review is pending for the record",
        {"dispose": "dispose of the record", "retain": "retain the record",
         "refer_to_archivist": "refer the record to the archivist", "hold_for_review": "hold the record for review"},
        ("Disposal certificates are filed with the records office.",
         "Paper and digital records are treated alike.",
         "Shredding is done by the approved contractor.")),
    "parking_fee": Lexicon(
        "the time parked", "the driver holds {a} permit",
        "the event organizer has validated the ticket", "the event organizer has not validated the ticket", {},
        ("The garage closes for cleaning on the first Monday of each month.",
         "Lost tickets are handled at the office.",
         "Charging bays are signposted on level two.")),
}


for _family in FAMILIES:
    if _family.wording:
        metric, category, flag = _family.wording
        LEXICONS[_family.name] = Lexicon(
            f"the {metric}", f"the recorded {category} is {{v}}",
            f"the case has {flag}", f"the case has no {flag.split(' ', 1)[1]}",
            {"approve": "approve the request", "decline": "decline the request",
             "refer": "refer the request to a specialist", "defer": "defer the decision",
             "review": "review the request"},
            ("File the handling notes with the original request.",
             "The operations desk maintains the case log.",
             "Use the designated form to file the decision."),
        )


LEXICON_VARIANTS = 4


def _lexicon(family: Family, variant: int) -> Lexicon:
    original = LEXICONS[family.name]
    if not variant:
        return original
    markers = {
        "train": ("as documented", "as entered on the form", "as shown in the file"),
        "dev": ("according to the case notes", "as shown in the intake entry", "as recorded by the team"),
        "heldout": ("per the case record", "per the submitted details", "per the handling log"),
    }
    marker = markers[family.split][variant - 1]
    if family.wording:
        metric, category, flag = family.wording
        flag_name = flag.split(" ", 1)[1]
        return replace(
            original,
            metric=(f"the reported {metric}", f"the recorded {metric}", f"the {metric} on the form")[variant - 1],
            category=(f"the file lists {{v}} as the {category}",
                      f"the {category} on file is {{v}}",
                      f"the case falls under the {{v}} {category}")[variant - 1],
            flag_yes=(f"{flag} applies to the case", f"the {flag_name} is on file",
                      f"the case record shows {flag}")[variant - 1],
            flag_no=(f"the file shows no {flag_name}", f"there is no {flag_name} on file",
                     f"the case record lacks {flag}")[variant - 1],
        )
    metric = (f"the recorded value for {original.metric}", f"the entry for {original.metric}",
              f"the reported figure for {original.metric}")[variant - 1]
    return replace(original, metric=metric, category=f"{original.category} {marker}",
                   flag_yes=f"{original.flag_yes} {marker}", flag_no=f"{original.flag_no} {marker}")


def _article(text: str) -> str:
    return ("an " if text[0] in "aeiou" else "a ") + text


def quantity(amount: int, unit: str) -> str:
    singular, plural = _UNITS[unit]
    return f"{amount} {singular if amount == 1 else plural}"


def label(family: Family, output: Output) -> str:
    """Operator name of an output token: the token in natural form."""
    return str(output).replace("_", " ")


def action(family: Family, output: Decision, variant: int = 0, bounds: dict[str, str] | None = None) -> str:
    if isinstance(output, Fee):
        def amount(number: int) -> str:
            return quantity(number, family.fee_unit)

        surcharge, extra = output.surcharge
        protected, retained = output.protected
        surcharge_when = condition(family, surcharge, bounds or {}, variant)
        protected_when = condition(family, protected, bounds or {}, variant)
        verb = ("calculate the fee by starting", "set the fee by starting",
                "work out the charge by starting", "determine the fee by starting")[variant]
        return (f"{verb} at {amount(output.base)}, adding {amount(extra)} if {surcharge_when}, "
                f"and subtracting a discount of {amount(output.discount)}. "
                f"Clamp the subtotal to the range from {amount(output.floor)} to {amount(output.cap)}. "
                f"Then add a surcharge of {amount(retained)} if {protected_when}. "
                "The cap applies only to the subtotal")
    if family.fee_unit:
        if variant:
            verb = ("set the fee at", "assess a charge of", "apply a fee of")[variant - 1]
            return f"{verb} {quantity(output, family.fee_unit)}"
        if output == 0:
            return f"waive the fee (a fee of 0 {_UNITS[family.fee_unit][1]})"
        return f"charge a fee of {quantity(output, family.fee_unit)}"
    if variant:
        verbs = {
            "train": ("record the decision as", "mark the request as", "use the outcome"),
            "dev": ("log the outcome as", "use", "record as"),
            "heldout": ("enter the disposition as", "assign the case the outcome", "select the decision"),
        }
        verb = verbs[family.split][variant - 1]
        return f"{verb} {label(family, output)}"
    return LEXICONS[family.name].actions[output]


def outcome_note(family: Family, form: str) -> str:
    """How decisions are recorded, in a renderer-chosen form."""
    if family.fee_unit:
        return f"Record the fee as a number in {_UNITS[family.fee_unit][1]}."
    outcomes = [label(family, output) for output in dict.fromkeys(family.outcomes)]
    if family.shape == "bands":
        outcomes.append("review")
    return form.format(codes=", ".join(outcomes[:-1]) + " or " + outcomes[-1])


def condition(family: Family, test: Test | AnyOf, bounds: dict[str, str], variant: int = 0) -> str:
    if isinstance(test, AnyOf):
        clauses = " or ".join(condition(family, leaf, bounds, variant) for leaf in test.tests)
        return f"at least one of the following is true ({clauses})"
    lexicon = _lexicon(family, variant)
    if test.field == family.metric:
        if test.op == ">" and test.value == 0:
            return f"{lexicon.metric} is greater than zero"
        amount, unit = test.value, family.unit
        if family.policy_unit and amount % family.scale == 0:
            amount, unit = amount // family.scale, family.policy_unit
        return f"{lexicon.metric} is " + bounds[test.op].format(q=quantity(amount, unit))
    if test.field == family.category:
        values = (test.value,) if test.op == "==" else tuple(test.value)
        joined = " or ".join(values)
        return lexicon.category.format(a=_article(joined), v=joined)
    if test.field == family.flag:
        return lexicon.flag_yes if test.value is True else lexicon.flag_no
    raise ValueError(f"no natural phrase for {test.field}")


def _tightest(tests: list[Test]) -> list[Test]:
    """Keep the strictest lower and upper bound on an integer field (same meaning over integers)."""
    lower = [test for test in tests if test.op in (">", ">=")]
    upper = [test for test in tests if test.op in ("<", "<=")]
    kept = []
    if lower:
        kept.append(max(lower, key=lambda test: test.value + (test.op == ">")))
    if upper:
        kept.append(min(upper, key=lambda test: test.value - (test.op == "<")))
    return kept


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


@dataclass(frozen=True)
class Context:
    family: Family
    tree: RuleTree
    fillers: tuple[str, ...]
    bounds: dict[str, str]

    variant: int = 0

    def when(self, branch: Branch) -> str:
        """Join a branch's conditions, naming the numeric field once as a range where possible."""
        metric = self.family.metric
        numeric = _tightest([test for test in branch.tests if isinstance(test, Test) and test.field == metric])
        parts, said = [], False
        for test in branch.tests:
            if isinstance(test, AnyOf) or test.field != metric:
                parts.append(condition(self.family, test, self.bounds, self.variant))
            elif not said:
                said = True
                bounds = [condition(self.family, item, self.bounds, self.variant) for item in numeric]
                prefix = f"{_lexicon(self.family, self.variant).metric} is "
                parts.append(prefix + " and ".join(bound.removeprefix(prefix) for bound in bounds))
        return " and ".join(parts)

    def act(self, output: Decision) -> str:
        if isinstance(output, Fee):
            return f"apply the {self.fee_name(output)} fee schedule"
        return action(self.family, output, self.variant, self.bounds)

    def fee_name(self, output: Fee) -> str:
        index = self.family.outcomes.index(output.base // self.family.fee_multiplier)
        return ("standard", "extended", "preferred", "exception")[index]

    def fee_schedules(self) -> list[str]:
        fees = dict.fromkeys(branch.output for branch in self.tree.branches)
        fees[self.tree.fallback] = None
        schedules = sorted((fee for fee in fees if isinstance(fee, Fee)), key=self.fee_name)
        return [f"{_cap(self.fee_name(fee))} fee schedule. "
                f"{_cap(action(self.family, fee, self.variant, self.bounds))}." for fee in schedules]

    def conversion_note(self) -> str:
        family = self.family
        recorded = _UNITS[family.unit][1]
        return (f"For the {_lexicon(family, self.variant).metric.removeprefix('the ')}, "
                f"{quantity(1, family.policy_unit)} equals {quantity(family.scale, family.unit)}. "
                f"Convert each limit to {recorded} and compare it with the recorded value "
                "without rounding.")

    @property
    def extra(self) -> str:
        return " ".join(self.fillers)


Renderer = Callable[[Context], list[str]]


# Train lineage -----------------------------------------------------------------------------

def _train_numbered(c: Context) -> list[str]:
    lines = [f"{c.family.title}: handling guide", ""]
    if c.family.fee_unit:
        lines += [f"All fees in this guide are in {_UNITS[c.family.fee_unit][1]}.", ""]
    lines += ["Go through the rules below in order. The first rule that fits decides the outcome; "
              "ignore the rules after it.", ""]
    for number, branch in enumerate(c.tree.branches, 1):
        lines.append(f"{number}. If {c.when(branch)}, {c.act(branch.output)}.")
    lines.append(f"{len(c.tree.branches) + 1}. If none of the rules above fits, {c.act(c.tree.fallback)}.")
    if c.fillers:
        lines += ["", c.extra]
    return lines


def _train_layered(c: Context) -> list[str]:
    *overrides, standard = c.tree.branches
    lines = [f"{c.family.title} policy", ""]
    if c.extra:
        lines += [c.extra, ""]
    lines.append(f"Standard rule: if {c.when(standard)}, {c.act(standard.output)}. "
                 f"Otherwise, {c.act(c.tree.fallback)}.")
    for branch in reversed(overrides):
        lines.append(f"Override: if {c.when(branch)}, {c.act(branch.output)} instead. "
                     "This overrides every rule stated above it.")
    lines += ["", outcome_note(c.family, "Record each decision as {codes}.")]
    return lines


def _train_unless(c: Context) -> list[str]:
    first, *rest = c.tree.branches
    lines = [f"{c.family.title} — desk notes", ""]
    lines.append(f"{_cap(c.act(first.output))} if {c.when(first)}, regardless of anything else in these notes.")
    for branch in rest:
        lines.append(f"Unless an earlier rule in these notes already applies, {c.act(branch.output)} "
                     f"if {c.when(branch)}.")
    lines.append(f"In all other cases, {c.act(c.tree.fallback)}.")
    lines += ["", outcome_note(c.family, "Outcomes are logged as {codes}.")]
    if c.fillers:
        lines += ["", c.extra]
    return lines


# Dev lineage -------------------------------------------------------------------------------

def _dev_priority(c: Context) -> list[str]:
    lines = [f"{c.family.title} — team playbook", ""]
    if c.fillers:
        lines += [c.fillers[0], ""]
    lines += ["The situations below are listed from highest to lowest priority. When more than one "
              "describes a case, the higher one wins.", ""]
    for branch in c.tree.branches:
        lines.append(f"- When {c.when(branch)}: {c.act(branch.output)}.")
    lines.append(f"- Anything not covered above: {c.act(c.tree.fallback)}.")
    lines += ["", outcome_note(c.family, "Outcome codes: {codes}.")]
    if len(c.fillers) > 1:
        lines += ["", c.fillers[1]]
    return lines


def _dev_exceptions(c: Context) -> list[str]:
    *exceptions, general = c.tree.branches
    lines = [c.family.title, ""]
    if c.family.fee_unit:
        lines += [f"Amounts are stated in {_UNITS[c.family.fee_unit][1]}.", ""]
    lines.append(f"General rule: {c.act(general.output)} when {c.when(general)}; "
                 f"otherwise {c.act(c.tree.fallback)}.")
    if exceptions:
        lines += ["", "Use the first matching exception below. If none applies, follow the general rule."]
        for letter, branch in zip("abcdefgh", exceptions):
            lines.append(f"({letter}) {_cap(c.act(branch.output))} when {c.when(branch)}.")
    if c.fillers:
        lines += ["", "Notes: " + c.extra]
    return lines


def _dev_steps(c: Context) -> list[str]:
    lines = [f"How to decide: {c.family.title.lower()}", ""]
    for step, branch in enumerate(c.tree.branches, 1):
        lines.append(f"Step {step}. Check whether {c.when(branch)}. If so, {c.act(branch.output)} and stop here.")
    lines.append(f"Step {len(c.tree.branches) + 1}. If you reach this step, {c.act(c.tree.fallback)}.")
    lines += ["", outcome_note(c.family, "Enter the result as {codes}.")]
    if c.fillers:
        lines += [c.extra]
    return lines


# Held-out lineage (authored separately) ----------------------------------------------------

def _heldout_ranked(c: Context) -> list[str]:
    lines = [f"{c.family.title} — ranked conditions", "",
             "Rank 1 is the strongest. Find the best-ranked condition that describes the case and apply "
             "its outcome; lower ranks are then irrelevant.", ""]
    for rank, branch in enumerate(c.tree.branches, 1):
        lines.append(f"Rank {rank} — {_cap(c.when(branch))}. Outcome: {c.act(branch.output)}.")
    lines.append(f"Unranked (no condition describes the case) — Outcome: {c.act(c.tree.fallback)}.")
    lines += ["", outcome_note(c.family, "Recorded outcomes: {codes}.")]
    if c.fillers:
        lines += [c.extra]
    return lines


def _heldout_regardless(c: Context) -> list[str]:
    *top, base = c.tree.branches
    lines = [f"{c.family.title}: what we do", ""]
    if c.extra:
        lines += [c.extra, ""]
    lines.append(f"By default, {c.act(c.tree.fallback)}.")
    lines.append(f"If {c.when(base)}, {c.act(base.output)} instead.")
    for branch in reversed(top):
        lines.append(f"Regardless of the paragraphs above, if {c.when(branch)}, {c.act(branch.output)}.")
    lines += ["", outcome_note(c.family, "The system accepts {codes}.")]
    return lines


def _heldout_memo(c: Context) -> list[str]:
    *special, usual = c.tree.branches
    lines = [f"Memo: {c.family.title.lower()}", ""]
    if c.family.fee_unit:
        lines += [f"Figures are in {_UNITS[c.family.fee_unit][1]}.", ""]
    lines.append(f"Our usual practice is to {c.act(usual.output)} when {c.when(usual)}, and otherwise to "
                 f"{c.act(c.tree.fallback)}.")
    if special:
        lines.append("The points below take precedence over the usual practice, and over each other in the "
                     "order listed:")
        ordinals = ("First", "Second", "Third", "Fourth", "Fifth")
        for ordinal, branch in zip(ordinals, special):
            lines.append(f"{ordinal}, if {c.when(branch)}, {c.act(branch.output)}.")
    if c.fillers:
        lines += ["", c.extra]
    return lines


@dataclass(frozen=True)
class NaturalRenderer:
    name: str
    split: str
    bounds: dict[str, str]
    render: Renderer


def _bounds(lt: str, le: str, gt: str, ge: str) -> dict[str, str]:
    return {"<": lt, "<=": le, ">": gt, ">=": ge}


RENDERERS: dict[str, tuple[NaturalRenderer, ...]] = {
    "train": (
        NaturalRenderer("numbered", "train", _bounds(
            "under {q} (exactly {q} does not count)", "{q} or less",
            "over {q} (exactly {q} does not count)", "{q} or more"), _train_numbered),
        NaturalRenderer("layered", "train", _bounds(
            "strictly less than {q}", "no more than {q} (exactly {q} counts)",
            "strictly more than {q}", "at least {q} (exactly {q} counts)"), _train_layered),
        NaturalRenderer("unless", "train", _bounds(
            "below {q} ({q} itself is excluded)", "up to and including {q}",
            "above {q} ({q} itself is excluded)", "{q} or above"), _train_unless),
    ),
    "dev": (
        NaturalRenderer("priority", "dev", _bounds(
            "lower than {q} (excluding equality)", "at most {q}",
            "higher than {q} (excluding equality)", "a minimum of {q}"), _dev_priority),
        NaturalRenderer("exceptions", "dev", _bounds(
            "less than {q}", "{q} or under", "greater than {q}", "{q} or over"), _dev_exceptions),
        NaturalRenderer("steps", "dev", _bounds(
            "less than {q} (not equal to it)", "not above {q}",
            "more than {q} (not equal to it)", "not below {q}"), _dev_steps),
    ),
    "heldout": (
        NaturalRenderer("ranked", "heldout", _bounds(
            "below {q} (excluding {q})", "at or below {q}",
            "beyond {q} (excluding {q})", "at or above {q}"), _heldout_ranked),
        NaturalRenderer("regardless", "heldout", _bounds(
            "strictly below {q}", "within a maximum of {q}", "strictly above {q}", "no lower than {q}"), _heldout_regardless),
        NaturalRenderer("memo", "heldout", _bounds(
            "under {q} (strictly)", "within {q} (inclusive)",
            "over {q} (strictly)", "at least {q}"), _heldout_memo),
    ),
}


def choose_fillers(family: Family, draw: int) -> tuple[str, ...]:
    """Pick 0-2 decision-irrelevant clauses from a nonnegative integer draw."""
    pool = LEXICONS[family.name].fillers
    count = draw % 3
    start = (draw // 3) % len(pool)
    return tuple(pool[(start + i) % len(pool)] for i in range(count))


def render_natural(family: Family, tree: RuleTree, renderer: int, fillers: Sequence[str] = (),
                   variant: int = 0) -> str:
    chosen = RENDERERS[family.split][renderer]
    context = Context(family, tree, tuple(fillers), chosen.bounds, variant)
    lines = chosen.render(context)
    if family.policy_unit:
        lines[1:1] = ["", context.conversion_note()]
    schedules = context.fee_schedules()
    if schedules:
        lines.extend(("", "Fee calculations for the schedules named above", *schedules))
    return "\n".join(lines)
