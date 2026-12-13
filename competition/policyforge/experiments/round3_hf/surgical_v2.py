"""Audited 200-witness C1 + fence-hygiene surgical-repair SMPO dataset builder for Ministral Arm 3.

Builds on `surgical_data.py` by closing the two root causes found in ROUND3-HF-d review:
1. Strict 200-witness stratified C1 verification on EVERY `chosen` (must pass 100%) and
   `rejected` (must fail) using the sandbox checker (`witnesses` + `classify_reply`).
2. Strict fence & preface hygiene on EVERY `chosen`:
   - Rejects any `chosen` containing 4+ backticks (including 6-backtick `` `````` ``).
   - Strips stray leading `` ``` `` directly before prose (e.g. `` ```Clauses:... ``)
     when doing so yields clean prose followed by one clean `` ```python ... ``` `` block.
   - Rejects bare-fence `chosen` (starting with `` ```python ``) and any malformed fence
     (`count("```") != 2` or missing `python` fence or missing `def decide`), so 100% of
     `chosen` begin with policy-specific clause reasoning and contain zero backtick bias
     at Token 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from experiments.round3_hf.data import (
    FirewallError,
    Index,
    MinistralRender,
    NYPL,
    _external_anchors,
    audited_pair,
    classify_reply,
    eval_anchors,
    extract_program,
    has_preface,
    is_open_weight_generator,
    load_firewall,
    read_jsonl,
    witnesses,
)
from policyforge.data_factory.consensus import Rejected
from policyforge.world.types import Amendment

MINISTRAL_MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
FENCE_PY = re.compile(r"^[ \t]*```python[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
STRAY_LEADING_FENCE = re.compile(r"^```(?!python\b|py\b|\s*\n)[^\n`]")


BARE_FENCE_PY = re.compile(r"^```python[ \t]*\r?\n(.*?)\r?\n```$", re.DOTALL)


def normalize_chosen_fence(
    text: str,
    *,
    min_preface_chars: int = 20,
    keep_bare_fence_chosen: bool = False,
) -> tuple[str | None, str]:
    """Validate and normalize `chosen` fence/preface structure.

    Returns `(normalized_text, status)` where `normalized_text` is None on rejection.
    """
    stripped_txt = text.strip()
    if not stripped_txt:
        return None, "drop_malformed_fence_chosen"
    if "````" in stripped_txt:
        return None, "drop_6tick_chosen"

    normalized = stripped_txt
    status = "clean"
    if STRAY_LEADING_FENCE.match(normalized):
        normalized = normalized[3:].lstrip()
        status = "stripped_stray_leading_fence"

    if normalized.startswith("```") or normalized.startswith("`"):
        if keep_bare_fence_chosen and normalized.count("```") == 2:
            bare_match = BARE_FENCE_PY.match(normalized)
            if bare_match and "def decide" in bare_match.group(1):
                prog = extract_program(normalized)
                if prog and "def decide" in prog:
                    return normalized, "bare_python_clean"
            return None, "drop_malformed_fence_chosen"
        return None, "drop_bare_fence_chosen"

    if normalized.count("```") != 2:
        return None, "drop_malformed_fence_chosen"

    py_blocks = FENCE_PY.findall(normalized)
    if len(py_blocks) != 1 or "def decide" not in py_blocks[0]:
        return None, "drop_malformed_fence_chosen"

    if not has_preface(normalized, min_chars=min_preface_chars):
        return None, "drop_malformed_fence_chosen"

    prog = extract_program(normalized)
    if not prog or "def decide" not in prog:
        return None, "drop_malformed_fence_chosen"

    return normalized, status


def _verify_group_worker(item: tuple[str, dict | None, list[tuple[int, str, str, str]]]) -> list[tuple[int, str, str]]:
    aid, amendment_dict, group = item
    if amendment_dict is None:
        return [(idx, "missing_amendment", "missing_amendment") for idx, _, _, _ in group]
    amendment = Amendment.from_dict(amendment_dict)
    try:
        cases, old, new = witnesses(amendment)
    except (Rejected, ValueError, RecursionError, UnicodeError):
        return [(idx, "witness_error", "witness_error") for idx, _, _, _ in group]
    out: list[tuple[int, str, str]] = []
    for idx, version, c_txt, r_txt in group:
        if version not in ("old", "new"):
            out.append((idx, "missing_amendment", "missing_amendment"))
            continue
        policy = getattr(amendment, version)
        checks = (cases, old, new, policy.outputs) if version == "old" else (cases, new, old, policy.outputs)
        c_cat = classify_reply(c_txt, *checks)
        r_cat = classify_reply(r_txt, *checks)
        out.append((idx, c_cat, r_cat))
    return out


def make_200w_verifier(
    amendments_by_id: dict[str, dict],
    *,
    workers: int = 8,
) -> Callable[[list[dict]], dict[int, tuple[str, str]]]:
    """Build a parallelized 200-witness stratified C1 verifier over candidate rows."""

    def _verify(candidates: list[dict]) -> dict[int, tuple[str, str]]:
        by_aid: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
        for item in candidates:
            by_aid[item["amendment_id"]].append((item["idx"], item["version"], item["chosen"], item["rejected"]))
        work = [(aid, amendments_by_id.get(aid), group) for aid, group in by_aid.items()]
        results: dict[int, tuple[str, str]] = {}
        if workers <= 1 or len(work) <= 1:
            for item in work:
                for idx, c_cat, r_cat in _verify_group_worker(item):
                    results[idx] = (c_cat, r_cat)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for batch in ex.map(_verify_group_worker, work):
                    for idx, c_cat, r_cat in batch:
                        results[idx] = (c_cat, r_cat)
        return results

    return _verify


def filter_surgical_v2_pairs(
    rows: Iterable[dict],
    *,
    render,
    firewall,
    rights,
    withheld_ids: set[str],
    verifier: Callable[[list[dict]], dict[int, tuple[str, str]]],
    max_prompt_length: int = 1792,
    max_chosen_tokens: int = 896,
    max_rejected_tokens: int = 1024,
    max_length: int = 2816,
    min_rejected_chars: int = 60,
    keep_bare_fence_chosen: bool = False,
) -> tuple[list[dict], Counter, dict]:
    stats: Counter = Counter()
    pre_c1: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    checked_ok: set[str] = set()

    # Stage 1: cheap structural, provenance, fence, firewall, dedup, and token-budget filters.
    for row in rows:
        stats["input"] += 1
        meta = row.get("meta") or {}
        aid = str(meta.get("amendment_id", ""))
        version = str(meta.get("version", ""))
        raw_gens = meta.get("generated_with") or []
        non_student = [g for g in raw_gens if g != MINISTRAL_MODEL_ID]
        if not is_open_weight_generator(non_student):
            stats["drop_closed_generator"] += 1
            continue
        if aid in withheld_ids or NYPL.search(json.dumps(row)):
            stats["drop_nypl"] += 1
            continue

        prompt_msgs = row["prompt"]
        prompt_txt = prompt_msgs[-1]["content"] if isinstance(prompt_msgs, list) else str(prompt_msgs)
        c_raw = row["chosen"][-1]["content"]
        r_txt = row["rejected"][-1]["content"]

        if len(r_txt.strip()) < min_rejected_chars or r_txt.strip().lower().startswith("function"):
            stats["drop_short_rejected"] += 1
            continue

        c_norm, fence_status = normalize_chosen_fence(c_raw, keep_bare_fence_chosen=keep_bare_fence_chosen)
        if c_norm is None:
            stats[fence_status] += 1
            continue

        c_prog = extract_program(c_norm)
        assert c_prog is not None
        dedup_key = (
            hashlib.sha256(prompt_txt.encode()).hexdigest(),
            hashlib.sha256(c_prog.encode()).hexdigest(),
            hashlib.sha256(r_txt.encode()).hexdigest(),
        )
        if dedup_key in seen_keys:
            stats["drop_duplicate"] += 1
            continue
        seen_keys.add(dedup_key)

        try:
            out_row = audited_pair(firewall, prompt_txt, c_norm, r_txt, rights, checked_ok)
        except FirewallError:
            stats["drop_firewall_or_nypl"] += 1
            continue

        try:
            ps = render.prompt(prompt_txt)
            p_tok = ps[2]
            c_tok = render.reply_length(ps, c_norm, is_chosen=True)
            r_tok = render.reply_length(ps, r_txt, is_chosen=False)
        except ValueError:
            stats["drop_over_token_budget"] += 1
            continue

        if (
            p_tok > max_prompt_length
            or c_tok > max_chosen_tokens
            or r_tok > max_rejected_tokens
            or (p_tok + max(c_tok, r_tok)) > max_length
        ):
            stats["drop_over_token_budget"] += 1
            continue

        pre_c1.append(
            {
                "idx": len(pre_c1),
                "amendment_id": aid,
                "version": version,
                "chosen": c_norm,
                "rejected": r_txt,
                "out_row": out_row,
                "fence_status": fence_status,
                "raw_gens": list(raw_gens),
                "p_tok": p_tok,
                "c_tok": c_tok,
                "r_tok": r_tok,
            }
        )

    # Stage 2: strict 200-witness stratified C1 verification on every surviving pair.
    verdicts = verifier(pre_c1) if pre_c1 else {}

    kept: list[dict] = []
    p_lens: list[int] = []
    c_lens: list[int] = []
    r_lens: list[int] = []
    tot_lens: list[int] = []
    gens: Counter = Counter()
    chosen_fail_cats: Counter = Counter()
    rejected_fail_cats: Counter = Counter()

    for item in pre_c1:
        c_cat, r_cat = verdicts.get(item["idx"], ("missing_amendment", "missing_amendment"))
        if c_cat in ("missing_amendment", "witness_error"):
            stats["drop_missing_amendment"] += 1
            continue
        if c_cat != "pass":
            stats["drop_weak_c1_chosen"] += 1
            chosen_fail_cats[c_cat] += 1
            continue
        if r_cat == "pass":
            stats["drop_passing_rejected"] += 1
            continue

        if item["fence_status"] == "stripped_stray_leading_fence":
            stats["normalized_stray_leading_fence"] += 1
        elif item["fence_status"] == "bare_python_clean":
            stats["kept_bare_python_chosen"] += 1
        rejected_fail_cats[r_cat] += 1
        if "``````" in item["rejected"]:
            stats["rejected_has_6tick"] += 1
        if has_preface(item["chosen"]):
            stats["chosen_with_preface"] += 1
        if has_preface(item["rejected"]):
            stats["rejected_with_preface"] += 1

        p_lens.append(item["p_tok"])
        c_lens.append(item["c_tok"])
        r_lens.append(item["r_tok"])
        tot_lens.append(item["p_tok"] + max(item["c_tok"], item["r_tok"]))
        for g in item["raw_gens"]:
            gens[g] += 1
        kept.append(item["out_row"])
        stats["kept"] += 1

    token_stats = (
        {
            "prompt_mean": round(sum(p_lens) / len(p_lens), 1),
            "prompt_max": max(p_lens),
            "chosen_mean": round(sum(c_lens) / len(c_lens), 1),
            "chosen_max": max(c_lens),
            "rejected_mean": round(sum(r_lens) / len(r_lens), 1),
            "rejected_max": max(r_lens),
            "total_max": max(tot_lens),
        }
        if p_lens
        else {}
    )
    fence_hygiene_verified = bool(kept) and all(
        "````" not in row["chosen"][0]["content"]
        and row["chosen"][0]["content"].count("```") == 2
        and (
            (not row["chosen"][0]["content"].startswith("`") and has_preface(row["chosen"][0]["content"]))
            or (keep_bare_fence_chosen and bool(BARE_FENCE_PY.match(row["chosen"][0]["content"])))
        )
        for row in kept
    )
    return kept, stats, {
        "generators": dict(gens),
        "token_stats": token_stats,
        "chosen_fail_cats": dict(chosen_fail_cats),
        "rejected_fail_cats": dict(rejected_fail_cats),
        "fence_hygiene_verified": fence_hygiene_verified,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    p.add_argument("--pinned-template", type=Path, default=Path("recipes/ministral3-chat-template-pinned.jinja"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep-bare-fence-chosen", action="store_true")
    args = p.parse_args()

    release_dir = args.project / "runs/20261209-submit-prep-dataset-r3"
    release_receipt = json.loads((release_dir / "receipt.json").read_text(encoding="utf-8"))
    withheld = set(release_receipt["source_rights"]["withheld_amendment_ids"])
    raw_file = args.project / "runs/20261208-pf-realworld-2k/amendments.jsonl"
    raw_amendments = list(read_jsonl(raw_file))
    amendments_by_id = {row["id"]: row for row in raw_amendments}
    withheld_texts = [
        row[version]["text"]
        for row in raw_amendments
        if row["id"] in withheld
        for version in ("old", "new")
    ]
    rights = Index({"withheld": withheld_texts})

    extras, _ = _external_anchors(args.hf_cache, args.project / "data/dev/b6")
    extras.update({k: v for k, v in eval_anchors().items() if k == "real-statutes-eval"})
    fw = load_firewall(args.project, args.project / "data/heldout/policycompiler", extra_anchors=extras)

    tok_dir = (
        args.hf_cache
        / "models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/fb3313d27dd71163eb24636a1845883489b542f2"
    )
    tok_sha = hashlib.sha256((tok_dir / "tokenizer.json").read_bytes()).hexdigest()
    rend = MinistralRender(tok_dir, tok_sha, args.pinned_template)

    raw_rows = [json.loads(line) for line in args.src.read_text(encoding="utf-8").splitlines() if line.strip()]
    verifier = make_200w_verifier(amendments_by_id, workers=args.workers)
    kept, stats, details = filter_surgical_v2_pairs(
        raw_rows,
        render=rend,
        firewall=fw,
        rights=rights,
        withheld_ids=withheld,
        verifier=verifier,
        keep_bare_fence_chosen=args.keep_bare_fence_chosen,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    limits = {"max_prompt_length": 1792, "max_chosen_tokens": 896, "max_rejected_tokens": 1024, "max_length": 2816}
    tok_stats = details["token_stats"]
    manifest = {
        "source": str(args.src),
        "output": str(args.out),
        "sha256": sha,
        "count": len(kept),
        "stats": dict(stats),
        "chosen_fail_cats": details["chosen_fail_cats"],
        "rejected_fail_cats": details["rejected_fail_cats"],
        "generators": details["generators"],
        "open_weight_only": all(
            g == MINISTRAL_MODEL_ID or is_open_weight_generator([g]) for g in details["generators"]
        ),
        "nypl_withheld": bool(withheld) and all(not NYPL.search(json.dumps(r)) for r in kept),
        "overlap_firewall_checked": bool(fw is not None),
        "overlap_suites_checked": sorted(set(extras.keys()) | {"dev", "dev-hard", "screen", "screen-v2", "heldout", "policycompiler", "fresh-dec2026"}),
        "keep_bare_fence_chosen": bool(args.keep_bare_fence_chosen),
        "c1_200w_verified": True,
        "fence_hygiene_verified": details["fence_hygiene_verified"],
        "zero_truncation_verified": bool(tok_stats)
        and tok_stats["prompt_max"] <= limits["max_prompt_length"]
        and tok_stats["chosen_max"] <= limits["max_chosen_tokens"]
        and tok_stats["rejected_max"] <= limits["max_rejected_tokens"]
        and tok_stats["total_max"] <= limits["max_length"],
        "limits": limits,
        "token_stats": tok_stats,
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"count": len(kept), "sha256": sha, "stats": dict(stats)}, indent=2))


if __name__ == "__main__":
    main()
