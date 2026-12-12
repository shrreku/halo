"""C1: the rule language and its sandbox.

A rule is Python source defining `decide(case) -> str | number`. `case` is a dict of facts. The allowed subset is
small (no imports, attributes, while loops, dunders or I/O) and is checked statically before anything runs. Rules
execute in a separate, isolated interpreter with per-case and total time limits, so a bad rule can't hang or touch the
host. See docs/policyforge-plan.md#c1.
"""

from .sandbox import RuleError, RuleResult, run_rule, validate
from .scoring import DECISIONS, agreement, same_output

__all__ = ["DECISIONS", "RuleError", "RuleResult", "agreement", "run_rule", "same_output", "validate"]
