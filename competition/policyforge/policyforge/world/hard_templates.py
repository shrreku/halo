"""Independent fee oracles and source renderers for dev-hard's composed templates."""

from dataclasses import dataclass
from textwrap import dedent

from .tree import Case


def _started_blocks(size: int, block: int) -> int:
    whole, remainder = divmod(size, block)
    return whole + bool(remainder)


@dataclass(frozen=True)
class ProgressiveFee:
    metric: str
    category: str
    premium: str
    flag: str
    manual: str
    scale: int
    free: int
    width: int
    relief: int
    credit: int
    middle_rate: int
    upper_rate: int
    handling: int
    cap: int

    def evaluate(self, case: Case) -> int:
        recorded = int(case[self.metric])
        premium, flagged, manual = case[self.category] == self.premium, case[self.flag], case[self.manual]
        billable = max(0, recorded - self.relief) if flagged and (premium or not manual) else recorded
        excess = max(0, billable - self.free)
        middle, upper = min(excess, self.width), max(0, excess - self.width)
        middle_fee = _started_blocks(middle, self.scale) * self.middle_rate
        upper_blocks, remainder = divmod(upper, self.scale)
        upper_fee = upper_blocks * self.upper_rate
        if premium:
            unused_credit = self.credit - min(self.credit, middle_fee)
            middle_fee = max(0, middle_fee - self.credit)
            if flagged and not manual:
                upper_fee = max(0, upper_fee - unused_credit)
        handling_fee = self.handling if recorded > self.free + self.width else 0
        protected = self.upper_rate if manual and remainder else 0
        return min(self.cap, middle_fee + upper_fee + handling_fee) + protected

    def source(self) -> str:
        return dedent(f"""\
            recorded = case[{self.metric!r}]
            premium = case[{self.category!r}] == {self.premium!r}
            flagged = case[{self.flag!r}]
            manual = case[{self.manual!r}]
            relief = {self.relief} if flagged and (premium or not manual) else 0
            excess = max(0, recorded - relief - {self.free})
            middle = min({self.width}, excess)
            upper = excess - middle
            middle_fee = ((middle + {self.scale - 1}) // {self.scale}) * {self.middle_rate}
            upper_fee = (upper // {self.scale}) * {self.upper_rate}
            credit = min(middle_fee, {self.credit}) if premium else 0
            carry = {self.credit} - credit if premium and flagged and not manual else 0
            handling = {self.handling} if recorded > {self.free + self.width} else 0
            protected = {self.upper_rate} if manual and upper % {self.scale} else 0
            return min({self.cap}, middle_fee - credit + max(0, upper_fee - carry) + handling) + protected
            """)

    def text(self, title: str, unit: str) -> str:
        return (
            f"{title} | Progressive billing\n"
            f"Use the exact recorded quantity in `{self.metric}` ({unit}). A billing block contains "
            f"{self.scale} {unit}. Treat `{self.category}` equal to {self.premium!r} as premium.\n"
            f"1. If `{self.flag}` is true, deduct {self.relief} {unit} from the recorded quantity, "
            f"stopping at zero. For manual processing (`{self.manual}` true), apply this deduction "
            "only to premium cases. The result is the billable quantity.\n"
            f"2. The first {self.free} {unit} of billable quantity are free. Of the excess over that "
            f"allowance, the next {self.width} {unit} cost {self.middle_rate} per started block. "
            f"Any quantity beyond that middle band costs {self.upper_rate} per complete block. "
            "Measure blocks separately within each band.\n"
            f"3. Premium cases receive up to {self.credit} in credit against the middle-band charge, "
            "stopping when that charge reaches zero. If those cases also had the deduction in "
            "section 1 and did not need manual processing, apply the unused part of that same "
            "credit to the upper-band charge, stopping at zero. The credit never reduces handling.\n"
            f"4. Add a handling fee of {self.handling} if the original recorded quantity exceeds "
            f"{self.free + self.width} {unit}. Cap the resulting sum of both charges after credit "
            f"and handling at {self.cap}. For manual cases, if any upper-band quantity remains "
            f"after counting complete upper blocks, add {self.upper_rate} after the cap. "
            "Return the total fee in billing units."
        )


@dataclass(frozen=True)
class CycleFee:
    category: str
    premium: str
    flag: str
    manual: str
    origin: int
    period: int
    ordinary_start: int
    ordinary_days: int
    courtesy_days: int
    blackout: int
    ordinary_rate: int
    courtesy_rate: int
    cap: int
    credit: int

    def evaluate(self, case: Case) -> int:
        start = int(case["submitted_day"])
        stop = start + int(case["service_days"])
        allow_courtesy = case[self.category] == self.premium and case[self.flag]
        first_cycle = self.origin + ((start - self.origin) // self.period) * self.period
        total = 0
        for anchor in range(first_cycle - self.period, stop, self.period):
            ordinary = range(anchor + self.ordinary_start, anchor + self.ordinary_start + self.ordinary_days)
            courtesy = range(anchor + self.ordinary_start - 1,
                             anchor + self.ordinary_start - 1 + self.courtesy_days)
            ordinary_billed = courtesy_billed = 0
            for day in range(max(start, courtesy.start), min(stop, max(ordinary.stop, courtesy.stop))):
                blackout = day == anchor + self.blackout
                if day in ordinary and not blackout:
                    ordinary_billed += 1
                elif allow_courtesy and day in courtesy and (not blackout or case[self.manual]):
                    courtesy_billed += 1
            debit = ordinary_billed * self.ordinary_rate + courtesy_billed * self.courtesy_rate
            rebate = self.credit if ordinary_billed and courtesy_billed else 0
            total += max(0, min(self.cap, debit) - rebate)
        return total

    def source(self) -> str:
        return dedent(f"""\
            start = case["submitted_day"]
            stop = start + case["service_days"]
            courtesy_allowed = case[{self.category!r}] == {self.premium!r} and case[{self.flag!r}]
            first = (start - {self.origin} - {self.ordinary_start - 1}) // {self.period}
            last = (stop - 1 - {self.origin} - {self.ordinary_start - 1}) // {self.period}
            total = 0
            for index in range(first, last + 1):
                anchor = {self.origin} + index * {self.period}
                cycle_start = anchor + {self.ordinary_start - 1}
                ordinary_amount = 0
                courtesy_amount = 0
                for day in range(max(start, cycle_start), min(stop, cycle_start + {self.period})):
                    offset = day - anchor
                    if {self.ordinary_start} <= offset < {self.ordinary_start + self.ordinary_days} and offset != {self.blackout}:
                        ordinary_amount += {self.ordinary_rate}
                    elif courtesy_allowed and offset < {self.ordinary_start - 1 + self.courtesy_days}:
                        if offset != {self.blackout} or case[{self.manual!r}]:
                            courtesy_amount += {self.courtesy_rate}
                billed = min({self.cap}, ordinary_amount + courtesy_amount)
                if ordinary_amount and courtesy_amount:
                    billed = max(0, billed - {self.credit})
                total += billed
            return total
            """)

    def text(self, title: str, _unit: str) -> str:
        return (
            f"{title} | Recurring service windows\n"
            "Bill consecutive service days starting with `submitted_day` itself. "
            "For example, a request submitted on day 2 for three service days covers days 2, 3 and 4. "
            "Day numbers may be negative.\n"
            f"1. Use anchors every {self.period} days before and after day {self.origin}, which is itself an anchor. "
            f"The ordinary window assigned to each anchor starts {self.ordinary_start} days after "
            f"that anchor and lasts {self.ordinary_days} days, counting its first day. Charge "
            f"{self.ordinary_rate} per service day in an ordinary window, subject to section 3.\n"
            f"2. For cases with `{self.category}` equal to {self.premium!r} and `{self.flag}` true, "
            "there is also a courtesy window for each anchor. It starts one day before the corresponding "
            f"ordinary window and lasts {self.courtesy_days} days, counting its first day. "
            f"Charge {self.courtesy_rate} per service day in that window if section 1, as limited "
            "by section 3, does not charge for the day.\n"
            f"3. The blackout for each pair of windows is the day {self.blackout} days after their anchor. "
            f"On that day suspend both charges, except that a case with `{self.manual}` true can "
            "still incur the courtesy charge if it meets section 2. Days beyond the next anchor "
            "stay with the anchor of the window they fall in.\n"
            f"4. Combine the charges from the two windows of each anchor, even when a window crosses "
            f"the next anchor. Cap each such subtotal at {self.cap}. Subtract {self.credit} after "
            "the cap for each subtotal that contains at least one day charged at each rate, "
            "stopping at zero. Add the resulting subtotals and return the total fee in billing units."
        )
