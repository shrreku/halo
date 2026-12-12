"""An ordered rule tree, with a direct oracle and a separate C1 source renderer."""

from __future__ import annotations

from dataclasses import dataclass
from operator import eq, ge, gt, le, lt
from textwrap import indent
from typing import Protocol

Output = str | int
Literal = str | int | bool | tuple[str, ...]
Case = dict[str, str | int | bool]

_COMPARISONS = {"==": eq, "<": lt, "<=": le, ">": gt, ">=": ge}


@dataclass(frozen=True)
class Test:
    field: str
    op: str
    value: Literal

    def matches(self, case: Case) -> bool:
        actual = case[self.field]
        if self.op == "in":
            return actual in self.value
        return _COMPARISONS[self.op](actual, self.value)

    def source(self) -> str:
        return f"case[{self.field!r}] {self.op} {self.value!r}"


@dataclass(frozen=True)
class AnyOf:
    tests: tuple[Test, ...]

    def matches(self, case: Case) -> bool:
        return any(test.matches(case) for test in self.tests)

    def source(self) -> str:
        return "(" + " or ".join(test.source() for test in self.tests) + ")"


@dataclass(frozen=True)
class Fee:
    """Clamp the discountable subtotal before adding a protected surcharge."""

    base: int
    surcharge: tuple[Test, int]
    discount: int
    floor: int
    cap: int
    protected: tuple[Test, int]

    def evaluate(self, case: Case) -> int:
        test, amount = self.surcharge
        subtotal = self.base + (amount if test.matches(case) else 0) - self.discount
        bounded = sorted((self.floor, subtotal, self.cap))[1]
        test, amount = self.protected
        return bounded + (amount if test.matches(case) else 0)

    def source(self) -> str:
        test, amount = self.surcharge
        subtotal = f"{self.base} + ({amount} if {test.source()} else 0) - {self.discount}"
        test, amount = self.protected
        return f"min({self.cap}, max({self.floor}, {subtotal})) + ({amount} if {test.source()} else 0)"


class Formula(Protocol):
    def evaluate(self, case: Case) -> int: ...

    def source(self) -> str: ...


Decision = Output | Fee | Formula


@dataclass(frozen=True)
class Branch:
    tests: tuple[Test | AnyOf, ...]
    output: Decision


@dataclass(frozen=True)
class RuleTree:
    branches: tuple[Branch, ...]
    fallback: Decision

    def branch_index(self, case: Case) -> int:
        """Return the first matching index, using the final slot for the fallback."""
        return next((index for index, branch in enumerate(self.branches)
                     if all(test.matches(case) for test in branch.tests)), len(self.branches))

    def decide(self, case: Case) -> Output:
        """Evaluate the decision table in priority order using public facts."""
        index = self.branch_index(case)
        decision = self.branches[index].output if index < len(self.branches) else self.fallback
        return decision if isinstance(decision, (str, int)) else decision.evaluate(case)

    def source(self) -> str:
        def body(output: Decision) -> str:
            if isinstance(output, (str, int)):
                return f"return {output!r}\n"
            if isinstance(output, Fee):
                return f"return {output.source()}\n"
            return output.source()

        lines = ["def decide(case):\n"]
        for branch in self.branches:
            condition = " and ".join(test.source() for test in branch.tests)
            lines.extend((f"    if {condition}:\n", indent(body(branch.output), "        ")))
        lines.append(indent(body(self.fallback), "    "))
        return "".join(lines)
