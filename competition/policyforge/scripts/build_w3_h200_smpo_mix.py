#!/usr/bin/env python3
"""Build the Wave 3 Halo SMPO mix using local, canonical firewall assets only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e1b.overlap import audit, composite_suite_minimums, wave1_identifiers, words
from policyforge.data_factory.clarify_anchors_v3 import GENERATOR_ID as CLARIFY_GENERATOR
from policyforge.data_factory.consensus import verified_outputs
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.eval.report_benchmarks import has_benchmark_identifier
from policyforge.eval.wave1_common import strict_json
from policyforge.rsi.composite_dream import (
    CONTROL_FLOW_TEMPLATES,
    GENERATOR,
    CompositePolicy,
    generate_pool,
    verify_policy,
)

DEFAULT_CLARIFY = Path("runs/20261213-data-v6-and-clarify-v4/clarify_v4.jsonl")
CLARIFY_V4_SHA = "7c6f38a3fc0448c7d7c8b4b060319b7296409bee92410f01cf92f9d5438c98bc"
H018_SHA = "c1fdd696b4d65d8102a9a34b353f26665cb600d9649bd72e1d945a0d5f389e3e"
H018_RECEIPTS_SHA = "b57b7d71b6db3f69944ebded12bc9f517c50cf06b20e613e8b4d334cd3448c7b"
FIREWALL_SCHEMA = "policyforge-w3-h200-firewall/v1"
QUARANTINE = re.compile(r"data[-_\s]*v7[-_\s]*real", re.IGNORECASE)
SHA256 = re.compile(r"[0-9a-f]{64}")
MIN_SUITES = 28
ROW_FIELDS = {"id", "split", "mix_source", "generated_with", "opposite_pair_group_id",
              "prompt", "chosen", "rejected", "tools_json"}


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sidecars(dataset: Path) -> tuple[Path, Path]:
    return dataset.with_suffix(".firewall.json"), dataset.with_suffix(".manifest.json")


def reject_quarantine(value: str) -> None:
    if QUARANTINE.search(unquote(value)):
        raise ValueError("DATA-V7-REAL quarantine marker in training input")


def check_path(path: Path) -> None:
    reject_quarantine(str(path))
    reject_quarantine(str(path.resolve()))


def decode_rows(raw: bytes) -> list[dict]:
    reject_quarantine(raw.decode())
    rows = [strict_json(line.decode()) for line in raw.splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("expected nonempty JSONL of training row objects")
    for row in rows:
        # Inspect decoded content as well, including JSON-escaped quarantine markers.
        reject_quarantine(json.dumps(row, ensure_ascii=False))
    return rows


def read_source(path: Path) -> tuple[list[dict], str]:
    check_path(path)
    raw = path.read_bytes()
    return decode_rows(raw), sha256(raw)


def normalize_tools(value) -> str | None:
    # Halo's resolve_row_tools calls json.loads on strings and passes every non-None result to Jinja.
    if isinstance(value, str):
        value = strict_json(value) if value.strip() else None
    if value is None or value == []:
        return None
    if not isinstance(value, list):
        raise ValueError("tools_json must encode a list of tool declarations")
    names = set()
    for tool in value:
        function = tool.get("function") if isinstance(tool, dict) and tool.get("type") == "function" else None
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str) or not name or name in names or not isinstance(function.get("parameters"), dict):
            raise ValueError("invalid or duplicate tools_json function declaration")
        names.add(name)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def conversation(value, role: str) -> list[dict]:
    turns = [{"role": role, "content": value}] if isinstance(value, str) else value
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"expected a nonempty {role} conversation")
    normalized = []
    for turn in turns:
        if (not isinstance(turn, dict) or turn.get("role") not in ("system", "user", "assistant", "tool")
                or not isinstance(turn.get("content"), str)):
            raise ValueError("expected text conversation messages with roles")
        calls = turn.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise ValueError("tool_calls must be a list")
            normalized_calls = []
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                    raise ValueError("invalid conversation tool call")
                args = function.get("arguments")
                args = strict_json(args) if isinstance(args, str) else args
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must encode a JSON object")
                arguments = json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False)
                reject_quarantine(arguments)
                normalized_calls.append({**call, "function": {**function, "arguments": arguments}})
            turn = {**turn, "tool_calls": normalized_calls}
        normalized.append(turn)
    return normalized


def normalize(row: dict, source: str, group: str | None = None) -> dict:
    if row.get("split") != "train" or not isinstance(row.get("id"), str) or not row["id"].strip():
        raise ValueError("expected a train-only source row with an ID")
    generators = row.get("generated_with")
    if not isinstance(generators, list) or not generators or any(
        not isinstance(gen, str) or not gen.strip() for gen in generators
    ):
        raise ValueError("missing generated_with attribution")
    prompt = conversation(row.get("prompt"), "user")
    if prompt[-1]["role"] != "user":
        raise ValueError("SMPO prompt must end in a user message")
    replies = {}
    for side in ("chosen", "rejected"):
        reply = conversation(row.get(side), "assistant")
        if reply[:len(prompt)] == prompt:
            reply = reply[len(prompt):]
        if not reply or reply[-1]["role"] != "assistant" or not (
            reply[-1]["content"].strip() or reply[-1].get("tool_calls")
        ):
            raise ValueError(f"{side} must end with a nonempty assistant message")
        replies[side] = reply
    if replies["chosen"] == replies["rejected"]:
        raise ValueError("identical SMPO chosen and rejected")
    tools = normalize_tools(row.get("tools_json", row.get("tools")))
    declared = {tool["function"]["name"] for tool in json.loads(tools or "[]")}
    calls = {call["function"]["name"] for turn in (*prompt, *replies["chosen"], *replies["rejected"])
             for call in turn.get("tool_calls") or []}
    if not calls <= declared:
        raise ValueError("conversation calls an undeclared tool")
    return {"id": row["id"], "split": "train", "mix_source": source, "generated_with": generators,
            "opposite_pair_group_id": group, "prompt": prompt, **replies, "tools_json": tools}


def brief_reply(policy: CompositePolicy, amended: bool) -> str:
    version = policy.version(amended)
    text = version.text
    for component in policy.components:
        if component.category == "exception_precedence":
            # Equivalent, compact wording offsets the one-character difference between Python's and/or.
            clause = ("Accept either a rescue permit or" if amended else "Demand both a rescue permit and")
            text = text.replace(component.version(amended).text,
                                f"{clause} a rating of at least {component.parameter}.", 1)
    text = re.sub(r" (?=Gate [1-3](?:\. | adds )|Allow if the final adjusted total)", "\n- ", text)
    return f"Clauses:\n- {text}\n\n```python\n{version.reference}\n```"


def composite_pairs(count: int, seed: int) -> Iterator[tuple[CompositePolicy, list[dict]]]:
    if type(count) is not int or count < 6 or count % 2:
        raise ValueError("--num-multiclause must be even and at least 6 to cover all three templates")
    groups = count // 2
    quotas = {name: groups // 3 + (index < groups % 3)
              for index, name in enumerate(CONTROL_FLOW_TEMPLATES)}
    # Draw more than needed to skip decimal-width boundaries without inserting padding.
    for pool_size in (groups * 2, groups * 12):
        for policy in generate_pool(pool_size, seed=seed):
            if not quotas[policy.template]:
                continue
            old, new = (brief_reply(policy, amended) for amended in (False, True))
            if len(old) != len(new) or len(old.split()) != len(new.split()):
                continue
            rows = [
                normalize({
                    "id": f"{policy.id}-{name}", "split": "train", "generated_with": [f"procedural:{GENERATOR}"],
                    "prompt": compiler_prompt(policy.version(amended).compiler_view(), "zero_shot"),
                    "chosen": chosen, "rejected": rejected,
                }, f"composite:{policy.template}", policy.id)
                for name, amended, chosen, rejected in (("old", False, old, new), ("new", True, new, old))
            ]
            quotas[policy.template] -= 1
            yield policy, rows
            if not any(quotas.values()):
                return
    raise ValueError("insufficient exact-length composite pairs for the requested template quotas")


def clarify_rows(raw: list[dict], *, canonical: bool) -> list[dict]:
    rows = [normalize(row, "clarify_v4") for row in raw]
    for row in rows:
        chosen, rejected = row["chosen"][-1], row["rejected"][-1]
        if (row["generated_with"] != [CLARIFY_GENERATOR] or row["tools_json"] is None
                or bool(chosen.get("tool_calls")) == bool(rejected.get("tool_calls"))
                or not (rejected if chosen.get("tool_calls") else chosen)["content"].strip().endswith("?")):
            raise ValueError("expected procedural tool-clarification versus premature-call preference")
        if not canonical:
            # Custom inputs must exhibit a checkable omitted required argument. The pinned v4 pack
            # also covers schema-invalid values and valid-but-premature sibling calls.
            if chosen.get("tool_calls"):
                raise ValueError("custom clarification rows must prefer asking for the missing argument")
            tools = {t["function"]["name"]: t["function"]["parameters"] for t in json.loads(row["tools_json"])}
            for call in rejected["tool_calls"]:
                function = call["function"]
                arguments = function["arguments"]
                args = strict_json(arguments) if isinstance(arguments, str) else arguments
                if not set(tools[function["name"]].get("required", [])).difference(args):
                    raise ValueError("custom clarification negative must omit a required tool argument")
    return rows


def real_prose_rows(raw: list[dict], path: Path, digest: str) -> tuple[list[dict], dict]:
    if digest == H018_SHA:
        from scripts.build_mix import row_identity

        receipts, receipt_sha = read_source(path.with_suffix(".receipts.jsonl"))
        if receipt_sha != H018_RECEIPTS_SHA:
            raise ValueError("H-018 C1 and provenance sidecar SHA-256 mismatch")
        by_id = {r["row_sha256"]: r for r in receipts}
        rows = []
        for item in raw:
            identity = row_identity(item)
            meta = by_id[identity]
            # Retention rows have other ground-truth checks and are outside the optional policy supplement.
            if meta["study_role"] == "policy_compilation" or meta.get("c1_verification", {}).get("chosen_b1") == 1.0:
                rows.append(normalize({**item, "id": identity, "split": "train",
                                       "generated_with": meta["generated_with"]}, "real_prose"))
        return rows, {"verification": "inherited H-018 policy lineage", "receipts_sha256": receipt_sha,
                      "retention_rows_excluded": len(raw) - len(rows)}

    from policyforge.data_factory.partner_pipeline import validate_open_weight_model_spec

    rows = []
    for item in raw:
        row = normalize(item, "real_prose")
        for generator in row["generated_with"]:
            validate_open_weight_model_spec(generator)
        cases, expected, outputs = (item.get(key) for key in ("c1_cases", "c1_expected", "c1_outputs"))
        if (not isinstance(cases, list) or not cases or not isinstance(expected, list)
                or len(cases) != len(expected) or not isinstance(outputs, list) or not outputs):
            raise ValueError("optional real prose requires explicit C1 witnesses and oracle outputs")
        chosen, rejected = (extract_program(row[side][-1]["content"]) for side in ("chosen", "rejected"))
        if (not chosen or not rejected or verified_outputs(chosen, cases, outputs) != expected
                or verified_outputs(rejected, cases, outputs) == expected):
            raise ValueError("optional real prose preference failed C1 verification")
        rows.append(row)
    return rows, {"verification": "C1 execution against supplied oracle witnesses"}


def canonical_anchors(data_root: Path, hf_cache: Path) -> tuple[dict, dict]:
    from policyforge.data_factory.sources import collect_firewall_inputs
    from scripts.stage_dataset_release import collect_release_firewall_extras

    extras, hashes = collect_release_firewall_extras(data_root, hf_cache, full_release=True)
    anchors, _, _, _, _ = collect_firewall_inputs(
        data_root, data_root / "data/heldout/policycompiler", extra_anchors=extras,
    )
    return anchors, hashes


def auditable_texts(rows: list[dict]):
    for row in rows:
        texts = [row["id"], *row["generated_with"]]
        if row["tools_json"] is not None:
            texts.extend((row["tools_json"], *(tool["function"].get("description", "")
                                               for tool in json.loads(row["tools_json"]))))
        for turn in (*row["prompt"], *row["chosen"], *row["rejected"]):
            content = turn["content"]
            texts.append(content)
            # Check standalone policy prose as well as the prompt that wraps it.
            if "\n{" in content:
                try:
                    policy = strict_json("{" + content.split("\n{", 1)[1])
                except ValueError:
                    policy = None
                if isinstance(policy, dict):
                    texts.extend(value for key, value in policy.items()
                                 if key in {"text", "policy", "policy_text"} and isinstance(value, str))
            for call in turn.get("tool_calls") or []:
                texts.append(json.dumps(call, sort_keys=True, ensure_ascii=False))
        for message in dict.fromkeys(texts):
            if words(message):
                yield row["id"], message


def firewall_receipt(raw: bytes, rows: list[dict], anchors: dict[str, list[str]], *,
                     collect_texts=auditable_texts) -> dict:
    minimums = composite_suite_minimums()
    if len(anchors) < MIN_SUITES or not minimums.keys() <= anchors.keys() or any(
        not isinstance(texts, list) or any(not isinstance(text, str) or not words(text) for text in texts)
        or len(set(texts)) < minimums.get(name, 1) for name, texts in anchors.items()
    ):
        raise ValueError("firewall requires populated anchors for all 28 canonical suites")
    texts = list(collect_texts(rows))
    result = audit(texts, anchors, identifiers=wave1_identifiers())
    marker_hits = len({row_id for row_id, message in texts if has_benchmark_identifier(message)})
    if result["conflicts"] or marker_hits:
        counts = Counter(suite for entry in result["conflicts"] for suite in entry["benchmarks"])
        raise ValueError(f"training overlap detected: {dict(counts)}; benchmark marker hits={marker_hits}")
    return {
        "schema": FIREWALL_SCHEMA, "dataset_sha256": sha256(raw), "rows": len(rows),
        "texts": len(texts), "suite_count": len(anchors), "conflicts": 0, "identifier_marker_hits": 0,
        "suites": {name: {**stats, "sha256": sha256(json.dumps(anchors[name], ensure_ascii=False).encode())}
                   for name, stats in result["results"].items()},
    }


def verify_firewall(raw: bytes, rows: list[dict], receipt: dict, *, collect_texts=auditable_texts) -> None:
    if (not isinstance(receipt, dict) or receipt.get("schema") != FIREWALL_SCHEMA
            or receipt.get("dataset_sha256") != sha256(raw)
            or type(receipt.get("rows")) is not int or receipt["rows"] != len(rows)
            or type(receipt.get("texts")) is not int or receipt["texts"] != sum(1 for _ in collect_texts(rows))):
        raise ValueError("firewall receipt is missing or fails dataset SHA-256 and row binding")
    minimums = composite_suite_minimums()
    suites = receipt.get("suites")
    if (not isinstance(suites, dict) or len(suites) < MIN_SUITES or not minimums.keys() <= suites.keys()
            or type(receipt.get("suite_count")) is not int or receipt["suite_count"] != len(suites)):
        raise ValueError("firewall receipt must cover all 28 canonical suites")
    counts = [receipt.get("conflicts"), receipt.get("identifier_marker_hits")]
    identifier_suites = wave1_identifiers()
    for name, stats in suites.items():
        if (not isinstance(stats, dict) or type(stats.get("prompts")) is not int
                or stats["prompts"] < minimums.get(name, 1)
                or not isinstance(stats.get("sha256"), str) or not SHA256.fullmatch(stats["sha256"])):
            raise ValueError(f"firewall receipt has invalid canonical suite evidence for {name}")
        counts.extend(stats.get(key) for key in ("exact_pairs", "near_pairs"))
        if name in identifier_suites or "identifier_hits" in stats:
            counts.append(stats.get("identifier_hits"))
        for key, maximum in (("max_containment", 0.8), ("max_jaccard", 0.5)):
            value = stats.get(key)
            if type(value) not in (float, int) or not isfinite(value) or not 0 <= value < maximum:
                raise ValueError(f"firewall receipt reports overlap or invalid score for {name}")
    if any(type(count) is not int or count != 0 for count in counts):
        raise ValueError("firewall receipt reports overlap or missing hit counts")


def build_mix(*, out: Path, clarify_jsonl: Path, anchors: dict[str, list[str]], num_multiclause: int = 320,
              seed: int = 303, real_prose_jsonl: Path | None = None, external_hashes: dict | None = None) -> dict:
    check_path(out)
    if out.suffix != ".jsonl":
        raise ValueError("--out must end with .jsonl")
    firewall_path, manifest_path = sidecars(out)
    if any(path.exists() or path.is_symlink() for path in (out, firewall_path, manifest_path)):
        raise FileExistsError("mix output or sidecar already exists")
    if real_prose_jsonl is not None:
        real_input, real_sha = read_source(real_prose_jsonl)
        real_rows, real_details = real_prose_rows(real_input, real_prose_jsonl, real_sha)
    else:
        real_rows = []
    clarify_input, clarify_sha = read_source(clarify_jsonl)
    clarifications = clarify_rows(clarify_input, canonical=clarify_sha == CLARIFY_V4_SHA)
    groups, proofs = [], []
    for policy, pair in composite_pairs(num_multiclause, seed):
        banks = verify_policy(policy)
        # Execute the exact extracted source, established here as the verified reference.
        for amended, row in zip((False, True), pair, strict=True):
            if extract_program(row["chosen"][0]["content"]) != policy.version(amended).reference:
                raise ValueError("emitted Wave 3 program differs from the C1-verified source")
        proofs.append({"group": policy.id, "template": policy.template, "banks": banks})
        groups.append(pair)
    groups.extend([row] for row in (*clarifications, *real_rows))
    Random(seed).shuffle(groups)
    rows = [row for group in groups for row in group]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate training IDs")
    raw = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()
    decode_rows(raw)
    receipt = firewall_receipt(raw, rows, anchors)
    verify_firewall(raw, rows, receipt)
    firewall_raw = (json.dumps(receipt, indent=2) + "\n").encode()
    generators = sorted({gen for row in rows for gen in row["generated_with"]})
    manifest = {
        "schema": "policyforge-w3-h200-mix/v1", "dataset_sha256": sha256(raw),
        "firewall_sha256": sha256(firewall_raw), "seed": seed, "rows": len(rows), "split": "train",
        "row_counts": dict(Counter(row["mix_source"] for row in rows)), "generated_with": generators,
        "clause_prefix_mode": "brief", "opposite_groups": len(proofs),
        "old_chosen": len(proofs), "new_chosen": len(proofs),
        "code_reply_length_parity": {"unit": "characters and whitespace-delimited words", "matched_groups": len(proofs)},
        "c1_witness_banks": proofs, "clarify_sha256": clarify_sha, "external_source_sha256": external_hashes or {},
    }
    if real_prose_jsonl is not None:
        from scripts.stage_dataset_release import PROVIDER_TERMS

        manifest["real_prose"] = {"input_sha256": real_sha, **real_details}
        manifest["provider_terms"] = {name: terms for name, terms in PROVIDER_TERMS.items()
                                      if any(gen.startswith(name + ":") for gen in generators)}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the dataset last. Exclusive link creation avoids clobbering another run's files.
    with TemporaryDirectory(dir=out.parent, prefix=".w3-mix-") as directory:
        made = []
        try:
            for dest, content in ((firewall_path, firewall_raw), (manifest_path, (json.dumps(manifest, indent=2) + "\n").encode()),
                                  (out, raw)):
                staged = Path(directory) / dest.name
                staged.write_bytes(content)
                os.link(staged, dest)
                made.append(dest)
        except OSError:
            for dest in made:
                dest.unlink()
            raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Checkout containing the staged evaluation assets")
    parser.add_argument("--hf-cache", type=Path, default=Path(os.getenv("HF_HUB_CACHE", "~/.cache/huggingface/hub")).expanduser())
    parser.add_argument("--clarify-jsonl", type=Path)
    parser.add_argument("--real-prose-jsonl", type=Path)
    parser.add_argument("--num-multiclause", type=int, default=320)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--clause-prefix-mode", choices=("brief",), default="brief")
    args = parser.parse_args()
    clarify = args.clarify_jsonl or args.data_root / DEFAULT_CLARIFY
    try:
        for path in (clarify, args.real_prose_jsonl, args.out):
            if path is not None:
                check_path(path)
        if args.clarify_jsonl is None and sha256(clarify.read_bytes()) != CLARIFY_V4_SHA:
            raise ValueError("default clarify v4 SHA-256 mismatch")
        anchors, external_hashes = canonical_anchors(args.data_root, args.hf_cache)
        manifest = build_mix(out=args.out, clarify_jsonl=clarify, real_prose_jsonl=args.real_prose_jsonl,
                             anchors=anchors, num_multiclause=args.num_multiclause, seed=args.seed,
                             external_hashes=external_hashes)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps({"rows": manifest["rows"], "sha256": manifest["dataset_sha256"], "suites": len(anchors)}))


if __name__ == "__main__":
    main()
