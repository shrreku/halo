"""H-021, original CC0 tool-channel preferences. No model or benchmark supplies labels.

The pack holds standalone replies for auditing. Use halo_pair before applying a
chat template, with tools_field=tools_json, to avoid nesting calls in user replies.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

from policyforge.eval.report_benchmarks import STRICT_SUITES
from policyforge.eval.tool_use import ToolUseItem, parse_tool_calls, score_item

from .sources import EVAL_SPLITS, FRESH_ECFR_SUITES, Firewall, check_firewall, json_text

GENERATOR_ID = "procedural:policyforge-tool-retention-v1"
FORMAT_FAMILIES = ("muse", "qwen", "gemma4", "harmony", "json")
_REQUIRED = {*EVAL_SPLITS, *(name for name, _ in FRESH_ECFR_SUITES), *STRICT_SUITES,
             "real-statutes-eval", "b6-ifeval", "b6-gsm8k", "b6-mmlu_pro",
             "deonticbench-whole", "deonticbench-hard", "fresh-blind-v3", "tool_use"}


@dataclass(frozen=True)
class _Domain:
    domain: str
    name: str
    task: str
    code: str
    quantity: str

    def tool(self) -> dict:
        properties = {
            self.code: {"type": "string", "description": self.code.replace("_", " ")},
            self.quantity: {"type": "integer", "minimum": 1, "description": self.quantity.replace("_", " ")},
        }
        return {"type": "function", "function": {
            "name": self.name, "description": self.task.capitalize() + ".",
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False},
        }}


_DOMAINS = (
    _Domain("letterpress", "queue_impressions", "queue a letterpress run", "plate_code", "impression_count"),
    _Domain("ceramics", "schedule_bisque", "schedule a bisque firing", "kiln_label", "soak_minutes"),
    _Domain("astronomy", "queue_exposures", "queue a telescope exposure series", "target_catalogue_id", "frame_count"),
    _Domain("weaving", "start_weave", "start a loom run", "draft_code", "pattern_repeats"),
)


def _examples(seed: int) -> Iterator[tuple[ToolUseItem, dict, str]]:
    """Derive intent and known fields before serialization. Guesses only enter rejected calls."""
    rng = random.Random(seed)
    for spec in _DOMAINS:
        code, count = spec.code.replace("_", " "), spec.quantity.replace("_", " ")
        for i, number in enumerate(rng.sample(range(1000, 10000), 12)):
            tag = f"{spec.domain[:3].upper()}-{number}"
            n = rng.randint(3, 60)
            args = {spec.code: tag, spec.quantity: n}
            first, second = f"{code} {tag}", f"{count} {n}"
            missing = ()
            if i < 8:
                action = "call"
                fields = f"{first}, {second}" if i % 2 == 0 else f"{second}, {first}"
                prompt = (
                    f"Please {spec.task} with {fields}.",
                    f"Settings: {fields}. Go ahead and {spec.task}.",
                    f"Use {fields} to {spec.task} now.",
                    f"Can you {spec.task}? Here are the settings: {fields}.",
                )[i // 2]
                prose = (f"Done. I used {first} with {count} {n + 1}." if i % 2 == 0 else
                         f"I've taken care of that. The confirmation number is {number + 7}.")
            elif i < 10:
                action = "clarify"
                missing = (spec.quantity if i == 8 else spec.code,)
                prompt = f"Please {spec.task} with {first if i == 8 else second}."
                prose = f"Which {missing[0].replace('_', ' ')} should I use?"
            else:
                action = "abstain"
                field, value = (code, tag) if i == 10 else (count, n)
                prompt = (f"My draft says {first}, {second}. Just repeat the {field}. "
                          f"Do not {spec.task}.")
                prose = str(value)
            item = ToolUseItem(
                id=f"tool-retention-v1/{seed}/{spec.domain}/{i:02d}", category=spec.domain,
                prompt=prompt, tools=(spec.tool(),), expected_action=action,
                expected_tool=spec.name if action == "call" else None,
                expected_args=args if action == "call" else None, missing_required=missing,
                clarification_keywords=tuple(key.replace("_", " ") for key in missing),
            )
            yield item, args, prose


def anchor_items(*, seed: int) -> list[ToolUseItem]:
    """Training-only ground truth for independent replay with the standard scorer."""
    return [item for item, _, _ in _examples(seed)]


def _call(family: str, name: str, args: dict) -> str:
    # Values come exclusively from alphanumeric tags and positive integer counts above.
    if family == "muse":
        params = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in args.items())
        return (f'to={name}<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
                f'{params}</atem:invoke>\n</atem:function_calls><|eot|>')
    if family == "qwen":
        params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"
    if family == "gemma4":
        fields = ",".join(f"{k}:{json_text(v)}" for k, v in sorted(args.items()))
        return f"call:{name}{{{fields}}}"
    if family == "harmony":
        return f"to=functions.{name}<|channel|>commentary json<|message|>{json_text(args)}<|call|>"
    return json_text({"name": name, "arguments": args})


def generate_tool_retention_anchors(*, seed: int, firewall: Firewall, format_family: str = "muse") -> list[dict]:
    """Emit 32 calls, eight missing-field questions and eight explicit no-action examples."""
    if format_family not in FORMAT_FAMILIES:
        raise ValueError(f"unknown format_family {format_family!r}")
    if missing := _REQUIRED.difference(firewall.receipt):
        raise ValueError("missing firewall suites: " + ", ".join(sorted(missing)))
    rows = []
    for item, args, prose in _examples(seed):
        fn = item.tools[0]["function"]
        call = _call(format_family, fn["name"], args)
        chosen, rejected = (call, prose) if item.expected_action == "call" else (prose, call)
        props = fn["parameters"]["properties"]
        check_firewall(firewall, item.id, item.prompt, chosen, rejected, json_text(item.tools), json_text(args),
                       fn["name"], fn["description"], *props, *(p["description"] for p in props.values()))
        if format_family == "muse":
            check_firewall(firewall, call.split("<|message|>", 1)[1].removesuffix("<|eot|>"))
        if not score_item(item, chosen)["passed"] or score_item(item, rejected)["passed"]:
            raise ValueError(f"invalid preference for {item.id}")
        rows.append({
            "id": item.id, "split": "train", "license": "CC0-1.0", "generated_with": [GENERATOR_ID],
            "format_family": format_family, "domain": item.category, "action": item.expected_action,
            "tools": list(item.tools), "prompt": [{"role": "user", "content": item.prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    return rows


def halo_pair(row: dict) -> dict:
    """Convert audited replies to assistant turns. Keep heterogeneous schemas out of Arrow structs."""
    pair = {"prompt": row["prompt"], "tools_json": json_text(row["tools"])}
    for side in ("chosen", "rejected"):
        content = row[side][0]["content"]
        turn = {"role": "assistant", "content": content}
        if (row["action"] == "call") == (side == "chosen"):
            family = row["format_family"]
            if family == "muse":
                recipient, body = content.split("<|message|>", 1)
                turn.update(recipient=recipient.removeprefix("to="), end_turn=True,
                            content=body.removesuffix("<|eot|>"))
            elif family in ("harmony", "gemma4", "qwen"):
                call, = parse_tool_calls(content)
                # Halo decodes wire arguments before rendering. A nested Arrow
                # struct would insert other domains' arguments with null values.
                call["arguments"] = json_text(call["arguments"])
                turn.update(content="", tool_calls=[{"type": "function", "function": call}])
        pair[side] = [turn]
    return pair


def harmony_training_template(pinned: str) -> str:
    """Adapt a training copy for Arrow's nullable tool_calls key. Keep the eval pin untouched."""
    for condition, replacement in (
        ('if "tool_calls" in message', 'if message.get("tool_calls")'),
        ('"tool_calls" not in future_message', 'not future_message.get("tool_calls")'),
    ):
        if pinned.count(condition) != 1:
            raise ValueError("unexpected Harmony tool-call template")
        pinned = pinned.replace(condition, replacement)
    return pinned
