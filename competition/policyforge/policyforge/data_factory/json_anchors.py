"""Synthetic CC0 preference anchors for retaining strict JSON & statutory-format output."""

from __future__ import annotations

import random

from .sources import Firewall, check_firewall, json_text

GENERATOR = "deterministic: PolicyForge strict-JSON format anchors v1"
INSTRUCTION = "Respond with ONLY a valid JSON object and no other text."


def _build_anchor_item(index: int, tag: int, rng: random.Random) -> tuple[str, dict]:
    """Construct one deterministic CC0 strict-JSON or statutory-format prompt and target object.

    Indices 0..29 preserve the original 3 workshop/inventory/specimen templates verbatim
    for full backwards compatibility with generate_json_anchors(seed=..., count=30).
    Indices 30+ cycle through 7 additional statutory/administrative structured-JSON templates
    designed to stay strictly disjoint from all 20 evaluation suites.
    """
    reading = rng.randrange(1, 20)
    if index < 30:
        kind = index % 3
        if kind == 0:
            prompt = (
                f"Workshop gauge G{tag} reads {reading} ticks. Readings of 10 or higher are saturated. "
                'Return the keys "verdict" (saturated or nominal) and "ticks" (integer).'
            )
            result = {"verdict": "saturated" if reading >= 10 else "nominal", "ticks": reading}
        elif kind == 1:
            prompt = (
                f"Inventory slip: bin B{tag}; {reading} spools. Extract the bin and spool count. "
                'Return "verdict" as inventoried, "bin" as a string, and "spools" as an integer.'
            )
            result = {"verdict": "inventoried", "bin": f"B{tag}", "spools": reading}
        else:
            prompt = (
                f"Specimen slide S{tag} has {reading} bands. Odd band counts are striped; even counts are paired. "
                'Return "verdict" (striped or paired) and "slide" (the slide label).'
            )
            result = {"verdict": "striped" if reading % 2 else "paired", "slide": f"S{tag}"}
        return prompt, result

    # 7 deterministic statutory-format & administrative-record JSON templates (indices 30..99+)
    extra_kind = (index - 30) % 7
    aux = rng.randrange(1, 15)
    if extra_kind == 0:
        # Harbor berth clearance rule (dual condition: draft + notice hours)
        prompt = (
            f"Harbor Ordinance Sec. 4.2: vessel V{tag} reports draft {reading} decimeters and "
            f"{aux} hours advance notice. Vessels with draft <= 12 and notice >= 4 receive "
            '"berth_clear", otherwise "hold_outer". '
            'Return keys "answer" (berth_clear or hold_outer) and "vessel" (string).'
        )
        verdict = "berth_clear" if (reading <= 12 and aux >= 4) else "hold_outer"
        result = {"answer": verdict, "vessel": f"V{tag}"}
    elif extra_kind == 1:
        # Foundry batch certification (grade threshold + alloy code)
        prompt = (
            f"Foundry Bulletin K{tag}: ingot lot measured hardness {reading} Rockwell units with "
            f"{aux} impurity specks. Lots with hardness >= 11 and specks <= 6 are certified; "
            "others are re-smelted. "
            'Return keys "verdict" (certified or resmelt) and "lot" (string).'
        )
        verdict = "certified" if (reading >= 11 and aux <= 6) else "resmelt"
        result = {"verdict": verdict, "lot": f"K{tag}"}
    elif extra_kind == 2:
        # Canal lock transit priority (statutory exemption override)
        exempt = (aux % 3 == 0)
        exempt_word = "yes" if exempt else "no"
        prompt = (
            f"Canal Statute Art. 9: barge C{tag} carries {reading} tons; grain_relief={exempt_word}. "
            "Normally barges over 14 tons wait for slack tide, except grain_relief=yes barges "
            "always transit immediately. "
            'Return keys "answer" (immediate or wait) and "barge" (string).'
        )
        verdict = "immediate" if (exempt or reading <= 14) else "wait"
        result = {"answer": verdict, "barge": f"C{tag}"}
    elif extra_kind == 3:
        # Archival ledger filing fee calculation (integer arithmetic)
        base_fee = 25
        surcharge = 10 if reading > 10 else 0
        prompt = (
            f"Archival Charter Cl. 7: docket D{tag} contains {reading} folios. "
            "Filing costs 25 credits plus a 10-credit surcharge when folio count exceeds 10. "
            'Return keys "docket" (string) and "fee" (integer).'
        )
        result = {"docket": f"D{tag}", "fee": base_fee + surcharge}
    elif extra_kind == 4:
        # Committee quorum statutory determination
        present = reading
        required = 8 + (aux % 5)
        prompt = (
            f"Bylaw 12.1: committee session M{tag} recorded {present} seated delegates against a "
            f"statutory quorum of {required}. Sessions meeting or exceeding quorum are valid. "
            'Return keys "answer" (yes or no) and "session" (string).'
        )
        result = {"answer": "yes" if present >= required else "no", "session": f"M{tag}"}
    elif extra_kind == 5:
        # Botanical greenhouse quarantine notice (tiered classification)
        prompt = (
            f"Botanical Directive P{tag}: crate holds {reading} cuttings from zone {aux}. "
            'Crates with zone >= 10 are "quarantine"; else crates with > 12 cuttings are "inspect"; '
            'all others are "release". Return keys "disposition" and "crate" (string).'
        )
        if aux >= 10:
            disp = "quarantine"
        elif reading > 12:
            disp = "inspect"
        else:
            disp = "release"
        result = {"crate": f"P{tag}", "disposition": disp}
    else:
        # Lighthouse beacon maintenance interval (statutory compliance flag)
        prompt = (
            f"Beacon Regulation R{tag}: lamp ran {reading} nights since last wick trim; "
            f"spare lenses on hand={aux}. Compliance requires nights <= 15 and spare lenses >= 2. "
            'Return keys "status" (compliant or overdue) and "beacon" (string).'
        )
        status = "compliant" if (reading <= 15 and aux >= 2) else "overdue"
        result = {"beacon": f"R{tag}", "status": status}
    return prompt, result


def generate_json_anchors(*, seed: int, firewall: Firewall, count: int = 30) -> list[dict]:
    """Build deterministic CC0 strict-JSON & statutory-format preference pairs and fail closed on overlap.

    Default ``count=30`` preserves exact backwards compatibility; pass ``count=100`` for the
    expanded 100-anchor strict-JSON + statutory-format set.
    """
    if count < 1 or count > 90000:
        raise ValueError(f"count must be between 1 and 90000, got {count}")

    rng = random.Random(seed)
    # Draw initial 30 tags identically to v1 so count=30 is byte-for-byte backwards compatible.
    if count <= 30:
        tags = rng.sample(range(10000, 100000), 30)[:count]
    else:
        first_30 = rng.sample(range(10000, 100000), 30)
        used = set(first_30)
        pool = [t for t in range(10000, 100000) if t not in used]
        extra = rng.sample(pool, count - 30)
        tags = first_30 + extra

    rows = []
    width = 2 if count <= 100 else len(str(count - 1))
    for index, tag in enumerate(tags):
        body_prompt, result = _build_anchor_item(index, tag, rng)
        prompt = f"{INSTRUCTION}\n{body_prompt}"
        chosen = json_text(result)
        rejected = (
            f"The label follows from the recorded observation.\n{chosen}",
            f"```json\n{chosen}\n```",
            f"{chosen}\nThis is the result for the supplied record.",
        )[(index + index // 3) % 3]
        row_id = f"json-anchor-v1/{seed}/{index:0{width}d}"
        check_firewall(firewall, row_id, prompt, chosen, rejected)
        rows.append({
            "id": row_id,
            "split": "train",
            "license": "CC0-1.0",
            "prompt": [{"role": "user", "content": prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "generated_with": [GENERATOR],
        })
    return rows
