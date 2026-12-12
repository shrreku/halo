"""Controlled-English renderings (style="controlled"), two per split-owned template lineage."""

from dataclasses import dataclass

from .families import Family
from .natural import Context, RENDERERS
from .tree import RuleTree, Test


@dataclass(frozen=True)
class Template:
    start: str
    clause: str
    fallback: str
    joins: str
    comparisons: dict[str, str]
    flag: str
    category: str
    membership: str

    def condition(self, test: Test) -> str:
        field = f"`{test.field}`"
        if test.op == "in":
            values = " or ".join(f"`{value}`" for value in test.value)
            return self.membership.format(field=field, value=values)
        if type(test.value) is bool:
            return self.flag.format(field=field, value=str(test.value).lower())
        if test.op == "==":
            return self.category.format(field=field, value=f"`{test.value}`")
        return self.comparisons[test.op].format(field=field, value=test.value)


TEMPLATES = {
    "train": (
        Template("Read the rules in order and use the first match.",
                 "If {condition}, return {output}.", "If nothing matches, return {output}.", " and ",
                 {"<": "{field} is below {value}", "<=": "{field} is at most {value}",
                  ">": "{field} exceeds {value}", ">=": "{field} is at least {value}"},
                 "{field} is {value}", "{field} is {value}", "{field} is either {value}"),
        Template("Apply only the earliest applicable rule.",
                 "Return {output} when {condition}.", "For all remaining cases, return {output}.", ", and ",
                 {"<": "{field} is less than {value}", "<=": "{field} does not exceed {value}",
                  ">": "{field} is greater than {value}", ">=": "{field} is no less than {value}"},
                 "{field} is set to {value}", "{field} has the value {value}", "{field} has either value {value}"),
    ),
    "dev": (
        Template("Start at the top. Stop as soon as a condition holds.",
                 "Use {output} if {condition}.", "Use {output} for any case left over.", " and ",
                 {"<": "{field} falls short of {value}", "<=": "{field} is no higher than {value}",
                  ">": "{field} is above {value}", ">=": "{field} reaches or exceeds {value}"},
                 "the recorded value of {field} is {value}", "the record gives {field} as {value}",
                 "the recorded {field} is one of {value}"),
        Template("Earlier lines take priority over later lines. Select a single result.",
                 "When {condition}, the result is {output}.", "Cases outside those conditions get {output}.", ", and ",
                 {"<": "{field} is strictly under {value}", "<=": "{field} is {value} or lower",
                  ">": "{field} is strictly over {value}", ">=": "{field} is {value} or higher"},
                 "{field} has the recorded state {value}", "{field} matches {value}", "{field} matches {value}"),
    ),
    "heldout": (
        Template("The conditions below are ranked from highest to lowest priority. Take the highest match.",
                 "A case where {condition} qualifies for {output}.", "With no qualifying condition, the result is {output}.", " and ",
                 {"<": "{field} is under {value} with equality excluded", "<=": "{field} is less than or equal to {value}",
                  ">": "{field} is over {value} with equality excluded", ">=": "{field} is greater than or equal to {value}"},
                 "{field} has state {value}", "{field} equals {value}", "{field} belongs to the set {value}"),
        Template("Consider each line from top to bottom, ending at the first matching outcome.",
                 "{output} applies provided that {condition}.", "When every condition fails, choose {output}.", ", and ",
                 {"<": "{field} is below the exclusive cap of {value}", "<=": "{field} is within the inclusive cap of {value}",
                  ">": "{field} is above the exclusive minimum of {value}", ">=": "{field} satisfies the inclusive minimum of {value}"},
                 "the {field} flag reads {value}", "{field} is recorded as {value}", "{field} is any of {value}"),
    ),
}


def render_policy(family: Family, tree: RuleTree, phrasing: int) -> str:
    template = TEMPLATES[family.split][phrasing]
    if family.shape != "threshold":
        renderer = RENDERERS[family.split][phrasing]
        context = Context(family, tree, (), renderer.bounds)
        lines = [f"{family.title}. {template.start} Use the recorded `{family.metric}` field."]
        if family.policy_unit:
            lines.append(context.conversion_note())
        lines.extend(template.clause.format(condition=context.when(branch), output=context.act(branch.output))
                     for branch in tree.branches)
        lines.append(template.fallback.format(output=context.act(tree.fallback)))
        return "\n".join((*lines, *context.fee_schedules()))
    title = family.title
    if family.fee_unit:
        title += f" (return the numeric fee in {family.fee_unit})"
    lines = [f"{title}. {template.start}"]
    for branch in tree.branches:
        condition = template.joins.join(template.condition(test) for test in branch.tests)
        lines.append(template.clause.format(condition=condition, output=f"`{branch.output}`"))
    lines.append(template.fallback.format(output=f"`{tree.fallback}`"))
    return "\n".join(lines)
