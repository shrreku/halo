"""Build audited, NYPL-free, open-weight, length-safe SMPO datasets for Qwen3-4B and Ministral-3-8B.

Every training row passes:
- Full overlap firewall against all PolicyForge, B6, DeonticBench and PolicyCompiler anchors.
- NYPL provenance and withheld-prose n-gram blocking.
- Open-weight generator filtering (no closed-API teachers in training data).
- Duplicate-program dropping (`duplicate_program == True` excluded).
- Live C1 sandbox verification against deterministic stratified witnesses (chosen passes, rejected fails).
- Exact local-tokenizer prompt + completion + joint-sequence length checking against Halo's SMPO limits,
  excluding any row that would silently truncate or exceed the length-safe completion caps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from random import Random
from urllib.parse import unquote

from experiments.glimmer.overlap_filter import Index, eval_anchors
from policyforge.data_factory.consensus import Rejected, stratified_cases, verified_outputs
from policyforge.data_factory.sources import Firewall, FirewallError, check_firewall, load_firewall, read_jsonl
from policyforge.eval.b1 import exact_value
from policyforge.eval.chat_template import PINNED_TEMPLATE_SHA256
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.world.types import Amendment
from scripts.export_pf_realworld import GENERATORS, _external_anchors, _strings
from scripts.submission_eval import digest, verify_statutes

NYPL = re.compile(r"\b(?:nypl|new[\W_]+york[\W_]+public[\W_]+library)\b", re.I)
OPEN_WEIGHT_PROVIDERS = frozenset({"nebius", "baseten"})
OPEN_WEIGHT_OPENROUTER_MODELS = frozenset({
    "openrouter:deepseek/deepseek-v4.1-flash",
    "openrouter:qwen/qwen4-35b-a3b",
    "openrouter:xiaomi/mimo-v2.6-flash",
})

MINISTRAL_DEFAULT_SYSTEM = (
    "You are Ministral-3-8B-Instruct-2512, a Large Language Model (LLM) created by Mistral AI, "
    "a French startup headquartered in Paris.\n"
    "You power an AI assistant called Le Chat.\n"
    "Your knowledge base was last updated on 2023-10-01.\n"
    "The current date is 2026-12-05.\n\n"
    "When you're not sure about some information or when the user's request requires up-to-date or specific data, "
    "you must use the available tools to fetch the information. Do not hesitate to use tools whenever they can "
    "provide a more accurate or complete response. If no relevant tools are available, then clearly state that "
    "you don't have the information and avoid making up anything.\n"
    "If the user's question is not clear, ambiguous, or does not provide enough context for you to accurately "
    "answer the question, you do not try to answer it right away and you rather ask the user to clarify their "
    "request (e.g. \"What are some good restaurants around me?\" => \"Where are you?\" or \"When is the next "
    "flight to Tokyo\" => \"Where do you travel from?\").\n"
    "You are always very attentive to dates, in particular you try to resolve dates (e.g. \"yesterday\" is "
    "2026-12-04) and when asked about information at specific dates, you discard information that is at another date.\n"
    "You follow these instructions in all languages, and always respond to the user in the language they use or "
    "request.\n"
    "Next sections describe the capabilities that you have.\n\n"
    "# WEB BROWSING INSTRUCTIONS\n\n"
    "You cannot perform any web search or access internet to open URLs, links etc. If it seems like the user is "
    "expecting you to do so, you clarify the situation and ask the user to copy paste the text directly in the chat.\n\n"
    "# MULTI-MODAL INSTRUCTIONS\n\n"
    "You have the ability to read images, but you cannot generate images. You also cannot read nor transcribe "
    "audio files or videos.\n\n"
    "# TOOL CALLING INSTRUCTIONS\n\n"
    "You may have access to tools that you can use to fetch information or perform actions. You must use these "
    "tools in the following situations:\n\n"
    "1. When the request requires up-to-date information.\n"
    "2. When the request requires specific data that you do not have in your knowledge base.\n"
    "3. When the request involves actions that you cannot perform without tools.\n\n"
    "Always prioritize using tools to provide the most accurate and helpful response. If tools are not available, "
    "inform the user that you cannot perform the requested action at the moment."
)


def is_open_weight_generator(generated_with: list[str] | tuple[str, ...]) -> bool:
    """Match scripts/stage_dataset_release.py open-weight allowlist 1:1."""
    if not generated_with:
        return False
    for raw in generated_with:
        spec = str(raw).strip()
        provider = spec.split(":", 1)[0] if ":" in spec else ""
        if provider in OPEN_WEIGHT_PROVIDERS:
            continue
        if spec in OPEN_WEIGHT_OPENROUTER_MODELS:
            continue
        return False
    return True


def released(row: dict, withheld: set[str]) -> bool:
    provenance = row.get("provenance", {})
    return (
        row["id"] not in withheld
        and row["split"] == "train"
        and bool(provenance.get("source_id"))
        and bool(provenance.get("source_kind"))
        and not provenance.get("requires_rights_review")
        and not any(NYPL.search(unquote(s)) for s in _strings(row))
    )


def answer(program: str) -> str:
    return f"```python\n{program.strip()}\n```"


def audited_pair(
    firewall: Firewall,
    prompt: str,
    chosen: str,
    rejected: str,
    withheld_prose: Index | None = None,
    checked_ok: set[str] | None = None,
) -> dict:
    for text in (prompt, chosen, rejected):
        if checked_ok is not None and text in checked_ok:
            continue
        check_firewall(firewall, text)
        if NYPL.search(unquote(text)) or (withheld_prose and withheld_prose.check(text)[0]):
            raise FirewallError("NYPL provenance or prose")
        if checked_ok is not None:
            checked_ok.add(text)
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def classify_reply(reply: str, cases: list, truth: list, other_truth: list, outputs: list) -> str:
    try:
        observed = verified_outputs(extract_program(reply), cases, outputs)
    except (Rejected, UnicodeError, RecursionError, ValueError):
        return "invalid_rule"
    failures = [not exact_value(got, expected) for got, expected in zip(observed, truth, strict=True)]
    changed = [not exact_value(a, b) for a, b in zip(truth, other_truth, strict=True)]
    missed_changes = any(fail and change for fail, change in zip(failures, changed, strict=True))
    false_reopens = any(fail and not change for fail, change in zip(failures, changed, strict=True))
    if missed_changes and false_reopens:
        return "wrong_both"
    if false_reopens:
        return "wrong_unchanged_only"
    return "wrong_changed_only" if missed_changes else "pass"


def witnesses(amendment: Amendment) -> tuple[list, list, list]:
    salt = f"teacher-pool-v1/{amendment.id}".encode()
    seed = int(hashlib.sha256(salt).hexdigest()[:8], 16)
    original = [case for pair in amendment.pairs for case in (pair.changed, pair.unchanged)]
    fresh, _ = stratified_cases(
        amendment.new.schema, original, (amendment.old.text, amendment.new.text), seed, 200
    )
    cases = list({json.dumps(case, sort_keys=True): case for case in [*fresh, *original]}.values())
    return (
        cases,
        verified_outputs(amendment.old.reference, cases, amendment.old.outputs),
        verified_outputs(amendment.new.reference, cases, amendment.new.outputs),
    )


def indexed(path: Path) -> dict[tuple[str, str], list[dict]]:
    entries = defaultdict(list)
    for row in read_jsonl(path):
        entries[row["amendment_id"], row["version"]].append(row)
    return entries


@dataclass(frozen=True)
class Candidate:
    reply: str
    generator: tuple[str, ...]
    identity: str
    teacher: str


def has_preface(text: str, min_chars: int = 20) -> bool:
    idx = text.find("```")
    return idx >= min_chars and text.count("```") == 2


def teachers(
    rows: list[dict],
    prompt: str,
    *,
    chosen: bool,
    open_only: bool = True,
    keep_preface: bool = False,
) -> list[Candidate]:
    candidates = []
    seen_replies: set[str] = set()
    for row in rows:
        if chosen and row.get("duplicate_program"):
            continue
        gw = tuple(row.get("generated_with") or ())
        if open_only and not is_open_weight_generator(gw):
            continue
        if not (row["messages"][0]["role"] == "user" and row["messages"][0]["content"] == prompt):
            continue
        raw_reply = row["messages"][-1]["content"].strip()
        if not raw_reply:
            continue
        extraction = extract_program(raw_reply)
        if chosen:
            if not extraction or extraction != row["program"].strip():
                continue
            if keep_preface:
                if raw_reply.count("```") != 2:
                    continue
                formatted = raw_reply
            else:
                formatted = answer(extraction)
        else:
            if keep_preface:
                formatted = raw_reply
            elif extraction:
                formatted = answer(extraction)
            else:
                formatted = raw_reply
        if formatted in seen_replies:
            continue
        seen_replies.add(formatted)
        candidates.append(Candidate(formatted, gw, row["job_id"], row["teacher"]))
    if chosen and keep_preface:
        prefaced = [c for c in candidates if has_preface(c.reply)]
        if prefaced:
            return prefaced
    return candidates


def own_replies(groups: list[dict], model_id: str, label: str, *, keep_preface: bool = False) -> list[Candidate]:
    candidates = []
    seen_replies: set[str] = set()
    for group in groups:
        for index, sample in enumerate(group["samples"]):
            text = sample["text"].strip()
            if not text:
                continue
            if keep_preface:
                formatted = text
            else:
                program = extract_program(text)
                formatted = answer(program) if program else text
            if formatted in seen_replies:
                continue
            seen_replies.add(formatted)
            candidates.append(Candidate(formatted, (model_id,), f"{group['group_id']}/{index}", label))
    return candidates


class _BaseRender:
    """Exact tokenizer-backed prompt & completion verifier matching Halo's joint-boundary SMPO tokenization."""

    def __init__(
        self,
        tokenizer_dir: Path,
        expected_tokenizer_sha: str,
        max_prompt_tokens: int,
        max_total_tokens: int,
        max_chosen_tokens: int = 896,
        max_rejected_tokens: int = 960,
    ):
        from tokenizers import Tokenizer

        tokenizer_path = tokenizer_dir / "tokenizer.json"
        if digest(tokenizer_path) != expected_tokenizer_sha:
            raise ValueError(
                f"local tokenizer differs from expected SHA {expected_tokenizer_sha[:12]}: {tokenizer_path}"
            )
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.max_prompt_tokens = max_prompt_tokens
        self.max_total_tokens = max_total_tokens
        self.max_completion_tokens = max_total_tokens - max_prompt_tokens
        self.max_chosen_tokens = min(max_chosen_tokens, self.max_completion_tokens)
        self.max_rejected_tokens = min(max_rejected_tokens, self.max_completion_tokens)

    def encode_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def render_prompt_plain(self, user_content: str) -> str:
        raise NotImplementedError

    def render_prompt_gen(self, user_content: str) -> str:
        raise NotImplementedError

    def render_full(self, user_content: str, assistant_content: str) -> str:
        raise NotImplementedError

    def forbidden_marker(self, reply: str) -> bool:
        raise NotImplementedError

    def prompt(self, user_content: str) -> tuple[str, list[int], int]:
        plain = self.render_prompt_plain(user_content)
        gen = self.render_prompt_gen(user_content)
        plain_ids = self.encode_ids(plain)
        gen_ids = self.encode_ids(gen)
        if len(plain_ids) > self.max_prompt_tokens or len(gen_ids) > self.max_prompt_tokens:
            raise ValueError("prompt exceeds Halo max_prompt_length")
        return user_content, plain_ids, len(plain_ids)

    def reply_length(self, prompt_state: tuple[str, list[int], int], reply: str, *, is_chosen: bool) -> int:
        user_content, plain_ids, _ = prompt_state
        if not reply or not reply.strip():
            raise ValueError("empty reply")
        if self.forbidden_marker(reply):
            raise ValueError("reply contains control token")
        plain = self.render_prompt_plain(user_content)
        full = self.render_full(user_content, reply)
        if not full.startswith(plain):
            raise ValueError("template prefix invariant broken")
        full_ids = self.encode_ids(full)
        split = len(plain_ids)
        if full_ids[:split] != plain_ids:
            split -= 1
        comp_len = len(full_ids) - split
        cap = self.max_chosen_tokens if is_chosen else self.max_rejected_tokens
        if comp_len <= 0 or comp_len > cap or len(full_ids) > self.max_total_tokens:
            raise ValueError(f"completion ({comp_len}) or total ({len(full_ids)}) exceeds budget")
        return comp_len


class QwenRender(_BaseRender):
    """Exact Qwen3-4B-Instruct-2507 template & tokenizer verifier (enable_thinking=False)."""

    def __init__(
        self,
        tokenizer_dir: Path,
        expected_tokenizer_sha: str,
        max_prompt_tokens: int = 1536,
        max_total_tokens: int = 2560,
        max_chosen_tokens: int = 896,
        max_rejected_tokens: int = 960,
    ):
        super().__init__(
            tokenizer_dir,
            expected_tokenizer_sha,
            max_prompt_tokens=max_prompt_tokens,
            max_total_tokens=max_total_tokens,
            max_chosen_tokens=max_chosen_tokens,
            max_rejected_tokens=max_rejected_tokens,
        )

    def render_prompt_plain(self, user_content: str) -> str:
        return f"<|im_start|>user\n{user_content}<|im_end|>\n"

    def render_prompt_gen(self, user_content: str) -> str:
        return f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"

    def render_full(self, user_content: str, assistant_content: str) -> str:
        return f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n{assistant_content}<|im_end|>\n"

    def forbidden_marker(self, reply: str) -> bool:
        return "<|im_start|>" in reply or "<|im_end|>" in reply


class MinistralRender(_BaseRender):
    """Exact Ministral-3-8B-Instruct-2512 pinned-clock native template & tokenizer verifier."""

    def __init__(
        self,
        tokenizer_dir: Path,
        expected_tokenizer_sha: str,
        pinned_template_path: Path,
        max_prompt_tokens: int = 1792,
        max_total_tokens: int = 2816,
        max_chosen_tokens: int = 896,
        max_rejected_tokens: int = 960,
    ):
        if digest(pinned_template_path) != PINNED_TEMPLATE_SHA256:
            raise ValueError("pinned Ministral template SHA-256 mismatch")
        super().__init__(
            tokenizer_dir,
            expected_tokenizer_sha,
            max_prompt_tokens=max_prompt_tokens,
            max_total_tokens=max_total_tokens,
            max_chosen_tokens=max_chosen_tokens,
            max_rejected_tokens=max_rejected_tokens,
        )

    def render_prompt_plain(self, user_content: str) -> str:
        return f"<s>[SYSTEM_PROMPT]{MINISTRAL_DEFAULT_SYSTEM}[/SYSTEM_PROMPT][INST]{user_content}[/INST]"

    def render_prompt_gen(self, user_content: str) -> str:
        return self.render_prompt_plain(user_content)

    def render_full(self, user_content: str, assistant_content: str) -> str:
        return f"{self.render_prompt_plain(user_content)}{assistant_content}</s>"

    def forbidden_marker(self, reply: str) -> bool:
        return any(tok in reply for tok in ("</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"))


def select_pairs_for_task(
    *,
    firewall: Firewall,
    withheld_prose: Index | None,
    checks: tuple,
    prompt: str,
    winners: list[Candidate],
    own: list[Candidate],
    teacher_wrong: list[Candidate],
    used: Counter,
    failures: Counter,
    reply_length,
    own_source: str,
    max_pairs: int = 1,
    max_chosen_minus_rejected: int = 160,
    checked_ok: set[str] | None = None,
) -> list[tuple[dict, dict]]:
    """Select up to `max_pairs` concise, length-safe, C1-verified preference pairs for one task."""
    category_order = {
        "wrong_unchanged_only": 0,
        "wrong_both": 1,
        "wrong_changed_only": 2,
        "invalid_rule": 3,
    }

    use_kw = _accepts_kw(reply_length)

    def _measure(reply: str, is_chosen: bool) -> int:
        return reply_length(reply, is_chosen=is_chosen) if use_kw else reply_length(reply)

    # Filter & sort winners by token length FIRST (cheap), then run C1 recheck lazily until we have max_pairs.
    sized_winners: list[tuple[int, Candidate]] = []
    for cand in winners:
        try:
            toks = _measure(cand.reply, True)
        except ValueError:
            failures["chosen_render"] += 1
            continue
        sized_winners.append((toks, cand))
    sized_winners.sort(key=lambda item: (item[0] // 24, used[item[1].teacher], item[0], item[1].identity))

    valid_winners: list[tuple[int, Candidate]] = []
    for toks, cand in sized_winners:
        if classify_reply(cand.reply, *checks) != "pass":
            failures["chosen_failed_recheck"] += 1
            continue
        valid_winners.append((toks, cand))
        if len(valid_winners) >= max_pairs + 1:
            break

    if not valid_winners:
        failures["no_valid_winner"] += 1
        return []

    def collect_rejects(cands: list[Candidate], needed: int) -> list[tuple[int, int, str, Candidate]]:
        sized = []
        for cand in cands:
            try:
                toks = _measure(cand.reply, False)
            except ValueError:
                failures["rejected_render"] += 1
                continue
            sized.append((toks, cand))
        sized.sort(key=lambda item: (item[0], item[1].identity))
        out = []
        best_tier_count = 0
        for toks, cand in sized:
            cat = classify_reply(cand.reply, *checks)
            if cat == "pass":
                continue
            tier = category_order[cat]
            out.append((tier, toks, cat, cand))
            if tier == 0:
                best_tier_count += 1
                if best_tier_count >= needed:
                    break
        return out

    own_rejects = collect_rejects(own, max_pairs)
    # Only touch teacher_wrong if own rollouts don't already cover max_pairs failures!
    teacher_rejects = collect_rejects(teacher_wrong, max_pairs - len(own_rejects)) if len(own_rejects) < max_pairs else []

    selected: list[tuple[dict, dict]] = []
    used_rejected_replies: set[str] = set()
    used_chosen_replies: set[str] = set()

    for pair_idx in range(max_pairs):
        # Prefer a fresh verified program when producing >1 pair on hard/disagreement tasks.
        winner_pool = [w for w in valid_winners if w[1].reply not in used_chosen_replies] or valid_winners
        picked = None
        for chosen_tokens, chosen_cand in winner_pool:
            for source, pool in ((own_source, own_rejects), ("teacher", teacher_rejects)):
                # Rank rejects: subtle failure category first, then length-safe (avoid chosen >> rejected), then concise.
                ranked = sorted(
                    (item for item in pool if item[3].reply not in used_rejected_replies),
                    key=lambda item: (
                        item[0],
                        0 if (chosen_tokens - item[1]) <= max_chosen_minus_rejected else 1,
                        abs(item[1] - chosen_tokens),
                        item[3].identity,
                    ),
                )
                for _, rejected_tokens, cat, reject_cand in ranked:
                    try:
                        row = audited_pair(firewall, prompt, chosen_cand.reply, reject_cand.reply, withheld_prose, checked_ok)
                    except FirewallError:
                        failures["message_firewall"] += 1
                        continue
                    meta = {
                        "chosen_tokens": chosen_tokens,
                        "rejected_tokens": rejected_tokens,
                        "chosen_job": chosen_cand.identity,
                        "chosen_teacher": chosen_cand.teacher,
                        "rejected_job": reject_cand.identity,
                        "rejected_source": source,
                        "failure": cat,
                        "generated_with": sorted(set(chosen_cand.generator + reject_cand.generator)),
                        "pair_rank_in_task": pair_idx,
                    }
                    picked = (row, meta, chosen_cand, reject_cand)
                    break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is None:
            break
        row, meta, chosen_cand, reject_cand = picked
        selected.append((row, meta))
        used[chosen_cand.teacher] += 1
        used_rejected_replies.add(reject_cand.reply)
        used_chosen_replies.add(chosen_cand.reply)

    if not selected:
        failures["no_audited_pair"] += 1
    return selected


def _accepts_kw(fn) -> bool:
    import inspect

    return "is_chosen" in inspect.signature(fn).parameters


def _verify_amendment_worker(item: tuple) -> tuple[str, int, dict[tuple[str, str], dict]]:
    """Run deterministic witness generation & C1 classification for both versions of one amendment."""
    aid, amendment_dict, version_payloads = item
    amendment = Amendment.from_dict(amendment_dict)
    try:
        cases, old, new = witnesses(amendment)
    except Rejected:
        return aid, -1, {}
    out: dict[tuple[str, str], dict] = {}
    for version, (win_cands, own_cands, wrong_cands, max_pairs) in version_payloads.items():
        policy = getattr(amendment, version)
        checks = (cases, old, new, policy.outputs) if version == "old" else (cases, new, old, policy.outputs)
        valid_winners = []
        failed_winners = 0
        for toks, cand in win_cands:
            if classify_reply(cand.reply, *checks) != "pass":
                failed_winners += 1
                continue
            valid_winners.append((toks, cand))
            if len(valid_winners) >= max_pairs + 2:
                break
        category_order = {
            "wrong_unchanged_only": 0,
            "wrong_both": 1,
            "wrong_changed_only": 2,
            "invalid_rule": 3,
        }
        def _cls(cands, needed):
            res = []
            best_n = 0
            for toks, cand in cands:
                cat = classify_reply(cand.reply, *checks)
                if cat == "pass":
                    continue
                tier = category_order[cat]
                res.append((tier, toks, cat, cand))
                if tier == 0:
                    best_n += 1
                    if best_n >= needed:
                        break
            return res
        own_rej = _cls(own_cands, max_pairs) if valid_winners else []
        wrong_rej = _cls(wrong_cands, max_pairs - len(own_rej)) if (valid_winners and len(own_rej) < max_pairs) else []
        out[aid, version] = {
            "valid_winners": valid_winners,
            "failed_winners": failed_winners,
            "own_rejects": own_rej,
            "teacher_rejects": wrong_rej,
        }
    return aid, len(cases), out


def build_dataset(args) -> dict:
    verify_statutes()
    runs = args.project / "runs"
    output = args.out
    release = runs / "20261209-submit-prep-dataset-r3"
    release_file = release / "amendments.jsonl"
    raw_file = runs / "20261208-pf-realworld-2k/amendments.jsonl"
    release_receipt = json.loads((release / "receipt.json").read_text())
    if digest(release_file) != release_receipt["configs"]["amendments"]["sha256"]:
        raise ValueError("release amendments differ from frozen receipt")

    if args.family == "qwen":
        sample_file = runs / "20261208-qwen-sample-rw656/samples/samples.jsonl"
        own_model = GENERATORS["qwen"]
        own_label = "qwen"
    elif args.family == "ministral":
        sample_file = runs / "20261208-ministral-sample-rw656-r2/samples/samples.jsonl"
        own_model = GENERATORS.get("ministral", "mistralai/Ministral-3-8B-Instruct-2512-BF16")
        own_label = "ministral"
    else:
        raise ValueError(f"unknown family: {args.family}")

    sample_receipt = json.loads(sample_file.with_name("sampling.json").read_text())
    if (
        digest(raw_file) != release_receipt["configs"]["amendments"]["input_sha256"]
        or digest(sample_file) != sample_receipt["samples_sha256"]
        or digest(raw_file) != sample_receipt["amendments_sha256"]
    ):
        raise ValueError("raw amendment or saved rollout bytes differ from frozen receipt")

    tok_sha = sample_receipt["tokenizer_file_sha256"]["tokenizer.json"]
    if args.family == "qwen":
        render: _BaseRender = QwenRender(
            args.tokenizer,
            tok_sha,
            max_prompt_tokens=args.max_prompt_length,
            max_total_tokens=args.max_length,
            max_chosen_tokens=args.max_chosen_tokens,
            max_rejected_tokens=args.max_rejected_tokens,
        )
        probe_sha = hashlib.sha256(render.render_prompt_gen("PolicyForge tokenizer fingerprint v1.").encode()).hexdigest()
        if probe_sha != sample_receipt["rendered_sha256"]:
            raise ValueError("Qwen rendered probe differs from frozen rollout receipt")
    else:
        pinned_path = Path(__file__).resolve().parents[2] / "recipes/ministral3-chat-template-pinned.jinja"
        render = MinistralRender(
            args.tokenizer,
            tok_sha,
            pinned_path,
            max_prompt_tokens=args.max_prompt_length,
            max_total_tokens=args.max_length,
            max_chosen_tokens=args.max_chosen_tokens,
            max_rejected_tokens=args.max_rejected_tokens,
        )
        probe_sha = hashlib.sha256(render.render_prompt_gen("PolicyForge tokenizer fingerprint v1.").encode()).hexdigest()

    withheld = set(release_receipt["source_rights"]["withheld_amendment_ids"])
    withheld_texts = [
        row[version]["text"]
        for row in read_jsonl(raw_file)
        if row["id"] in withheld
        for version in ("old", "new")
    ]
    if len(withheld_texts) != 2 * len(withheld) or not withheld_texts:
        raise ValueError("raw source does not cover frozen NYPL withholding list")
    rights = Index({"withheld": withheld_texts})

    extras, external_hashes = _external_anchors(args.hf_cache, args.project / "data/dev/b6")
    extras.update({key: texts for key, texts in eval_anchors().items() if key == "real-statutes-eval"})
    firewall = load_firewall(args.project, args.project / "data/heldout/policycompiler", extra_anchors=extras)
    if firewall.receipt != release_receipt["anchors"] or external_hashes != release_receipt["external_source_sha256"]:
        raise ValueError("eval anchor files differ from frozen release receipt")

    allowed = {}
    failures, teachers_used = Counter(), Counter()
    for row in read_jsonl(release_file):
        if not released(row, withheld):
            failures["withheld_or_unproven_amendment"] += 1
            continue
        amendment = Amendment.from_dict(row)
        try:
            check_firewall(firewall, amendment=amendment)
        except FirewallError:
            failures["amendment_firewall"] += 1
            continue
        allowed[amendment.id] = amendment, row["provenance"]

    pools = args.pool
    chosen_pool = indexed(pools / "verified.jsonl")
    wrong_pool = indexed(pools / "wrong.jsonl")
    own_pool = indexed(sample_file)
    hard_tasks = {row["task"] for row in read_jsonl(pools / "hard.jsonl")}
    disagreement_tasks = {row["task"] for row in read_jsonl(pools / "disagreement.jsonl")}

    has_rejects = wrong_pool.keys() | own_pool.keys()
    tasks = [
        (aid, version)
        for aid, version in sorted(chosen_pool)
        if aid in allowed and (aid, version) in has_rejects
    ]

    rows, provenance = [], []
    checked_ok: set[str] = set()
    print(f"[{args.family}] Firewall ready; preparing {len(tasks)} tasks for {args.workers}-way C1 verification...", flush=True)

    # Pre-filter prompts & candidate token lengths in main process (fast), then verify witnesses & C1 in parallel.
    by_amendment: dict[str, dict] = defaultdict(dict)
    task_meta: dict[tuple[str, str], tuple] = {}
    for aid, version in tasks:
        amendment, source = allowed[aid]
        policy = getattr(amendment, version)
        prompt = compiler_prompt(policy.compiler_view())
        try:
            prompt_state = render.prompt(prompt)
        except ValueError:
            failures["prompt_over_budget"] += 1
            continue
        key = (aid, version)
        task = f"{aid}/{version}"
        is_hard = task in hard_tasks
        is_dis = task in disagreement_tasks
        is_priority_edit = amendment.edit_kind == "override" or any(
            p.stratum == "noop_boundary" for p in amendment.pairs
        )
        max_pairs = 3 if is_hard else 2 if is_dis else 1
        if is_priority_edit and max_pairs < 3:
            max_pairs = min(3, max_pairs + 1)

        def _size_cands(cands: list[Candidate], is_chosen: bool) -> list[tuple[int, Candidate]]:
            sized = []
            for c in cands:
                try:
                    t = render.reply_length(prompt_state, c.reply, is_chosen=is_chosen)
                except ValueError:
                    failures["chosen_render" if is_chosen else "rejected_render"] += 1
                    continue
                sized.append((t, c))
            sized.sort(key=lambda item: (item[0], item[1].identity))
            return sized

        win_cands = _size_cands(
            teachers(chosen_pool[key], prompt, chosen=True, open_only=True, keep_preface=args.keep_preface), True
        )
        own_cands = _size_cands(own_replies(own_pool.get(key, []), own_model, own_label, keep_preface=args.keep_preface), False)
        wrong_cands = _size_cands(
            teachers(wrong_pool.get(key, []), prompt, chosen=False, open_only=True, keep_preface=args.keep_preface), False
        )
        if not win_cands or (not own_cands and not wrong_cands):
            failures["no_valid_winner" if not win_cands else "no_audited_pair"] += 1
            continue
        by_amendment[aid][version] = (win_cands, own_cands, wrong_cands, max_pairs)
        task_meta[key] = (amendment, source, prompt, prompt_state, is_hard, is_dis, is_priority_edit, max_pairs)

    work_items = [(aid, allowed[aid][0].to_dict(), payloads) for aid, payloads in sorted(by_amendment.items())]
    verified_results: dict[tuple[str, str], tuple[int, dict]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done_idx, (aid, n_cases, ver_map) in enumerate(pool.map(_verify_amendment_worker, work_items), 1):
            if n_cases < 0:
                failures["witness_generation"] += len(by_amendment[aid])
            else:
                for key, res in ver_map.items():
                    verified_results[key] = (n_cases, res)
            if done_idx % 100 == 0 or done_idx == len(work_items):
                print(f"[{args.family}] C1 verified {done_idx}/{len(work_items)} amendments", flush=True)

    for key in sorted(task_meta):
        if key not in verified_results:
            continue
        aid, version = key
        amendment, source, prompt, prompt_state, is_hard, is_dis, is_priority_edit, max_pairs = task_meta[key]
        n_cases, res = verified_results[key]
        failures["chosen_failed_recheck"] += res["failed_winners"]
        valid_winners = sorted(
            res["valid_winners"],
            key=lambda item: (item[0] // 24, teachers_used[item[1].teacher], item[0], item[1].identity),
        )
        if not valid_winners:
            failures["no_valid_winner"] += 1
            continue
        own_rejects = res["own_rejects"]
        teacher_rejects = res["teacher_rejects"]
        used_rejected: set[str] = set()
        used_chosen: set[str] = set()
        task_pairs = []
        for pair_idx in range(max_pairs):
            w_pool = [w for w in valid_winners if w[1].reply not in used_chosen] or valid_winners
            picked = None
            for chosen_tokens, chosen_cand in w_pool:
                for src_label, rej_pool in ((own_label, own_rejects), ("teacher", teacher_rejects)):
                    ranked = sorted(
                        (item for item in rej_pool if item[3].reply not in used_rejected),
                        key=lambda item: (
                            item[0],
                            0 if (chosen_tokens - item[1]) <= 160 else 1,
                            abs(item[1] - chosen_tokens),
                            item[3].identity,
                        ),
                    )
                    for _, rejected_tokens, cat, reject_cand in ranked:
                        try:
                            row = audited_pair(firewall, prompt, chosen_cand.reply, reject_cand.reply, rights, checked_ok)
                        except FirewallError:
                            failures["message_firewall"] += 1
                            continue
                        meta = {
                            "chosen_tokens": chosen_tokens,
                            "rejected_tokens": rejected_tokens,
                            "chosen_job": chosen_cand.identity,
                            "chosen_teacher": chosen_cand.teacher,
                            "rejected_job": reject_cand.identity,
                            "rejected_source": src_label,
                            "failure": cat,
                            "generated_with": sorted(set(chosen_cand.generator + reject_cand.generator)),
                            "pair_rank_in_task": pair_idx,
                        }
                        picked = (row, meta, chosen_cand, reject_cand)
                        break
                    if picked is not None:
                        break
                if picked is not None:
                    break
            if picked is None:
                break
            row, meta, chosen_cand, reject_cand = picked
            task_pairs.append((row, meta))
            teachers_used[chosen_cand.teacher] += 1
            used_rejected.add(reject_cand.reply)
            used_chosen.add(chosen_cand.reply)
        if not task_pairs:
            failures["no_audited_pair"] += 1
        for row, meta in task_pairs:
            rows.append(row)
            provenance.append(
                {
                    **meta,
                    "amendment_id": aid,
                    "version": version,
                    "edit_kind": amendment.edit_kind,
                    "hard": is_hard,
                    "disagreement": is_dis,
                    "priority_edit": is_priority_edit,
                    "witnesses": n_cases,
                    "source_provenance": source,
                    "prompt_tokens": prompt_state[2],
                    "total_chosen_tokens": prompt_state[2] + meta["chosen_tokens"],
                    "total_rejected_tokens": prompt_state[2] + meta["rejected_tokens"],
                    "generated_with": sorted(set(meta["generated_with"]) | set(source["generated_with"])),
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    combined = list(zip(rows, provenance, strict=True))
    Random(args.seed).shuffle(combined)

    data_path = output / f"{args.family}-smpo-pairs.jsonl"
    prov_path = output / f"{args.family}-smpo-provenance.jsonl"
    with data_path.open("w", encoding="utf-8") as data_f, prov_path.open("w", encoding="utf-8") as prov_f:
        for num, (row, info) in enumerate(combined):
            data_f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            prov_f.write(json.dumps({"row": num, **info}, ensure_ascii=False, sort_keys=True) + "\n")

    selected_info = [info for _, info in combined]
    input_files = [
        release_file,
        release / "receipt.json",
        raw_file,
        sample_file,
        sample_file.with_name("sampling.json"),
        *(pools / fn for fn in ("verified.jsonl", "wrong.jsonl", "hard.jsonl", "disagreement.jsonl")),
    ]
    manifest = {
        "family": args.family,
        "seed": args.seed,
        "rows": len(selected_info),
        "unique_tasks": len({(p["amendment_id"], p["version"]) for p in selected_info}),
        "amendments": len({p["amendment_id"] for p in selected_info}),
        "hard_rows": sum(p["hard"] for p in selected_info),
        "disagreement_rows": sum(p["disagreement"] for p in selected_info),
        "priority_edit_rows": sum(p["priority_edit"] for p in selected_info),
        "rejected_source": dict(Counter(p["rejected_source"] for p in selected_info)),
        "failure": dict(Counter(p["failure"] for p in selected_info)),
        "chosen_teacher": dict(Counter(p["chosen_teacher"] for p in selected_info)),
        "generated_with": sorted({m for p in selected_info for m in p["generated_with"]}),
        "open_weight_teachers_only": True,
        "duplicate_programs_dropped": True,
        "keep_preface": args.keep_preface,
        "chosen_with_preface": sum(has_preface(row["chosen"][0]["content"]) for row, _ in combined),
        "rejected_with_preface": sum(has_preface(row["rejected"][0]["content"]) for row, _ in combined),
        "excluded_checks": dict(failures),
        "nypl_withheld_amendments": len(withheld),
        "template_rendered_sha256": probe_sha,
        "tokenizer_sha256": tok_sha,
        "limits": {
            "max_prompt_length": render.max_prompt_tokens,
            "max_length": render.max_total_tokens,
            "max_chosen_tokens": render.max_chosen_tokens,
            "max_rejected_tokens": render.max_rejected_tokens,
        },
        "token_stats": {
            field: {
                "max": max(p[field] for p in selected_info),
                "mean": round(sum(p[field] for p in selected_info) / len(selected_info), 1),
                "p95": sorted(p[field] for p in selected_info)[int(0.95 * len(selected_info))],
            }
            for field in ("prompt_tokens", "chosen_tokens", "rejected_tokens", "total_chosen_tokens", "total_rejected_tokens")
        },
        "zero_truncation_verified": (
            max(p["prompt_tokens"] for p in selected_info) <= render.max_prompt_tokens
            and max(p["chosen_tokens"] for p in selected_info) <= render.max_chosen_tokens
            and max(p["rejected_tokens"] for p in selected_info) <= render.max_rejected_tokens
            and max(max(p["total_chosen_tokens"], p["total_rejected_tokens"]) for p in selected_info) <= render.max_total_tokens
        ),
        "external_source_sha256": external_hashes,
        "anchors": firewall.receipt,
        "inputs": {str(p): digest(p) for p in input_files},
        "pairs_sha256": digest(data_path),
        "provenance_sha256": digest(prov_path),
    }
    manifest_path = output / f"{args.family}-smpo-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[{args.family}] Staged {len(selected_info)} pairs -> {data_path} (sha={manifest['pairs_sha256'][:16]})")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("qwen", "ministral"), required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--max-prompt-length", type=int)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--max-chosen-tokens", type=int, default=896)
    parser.add_argument("--max-rejected-tokens", type=int, default=960)
    parser.add_argument("--keep-preface", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.max_prompt_length is None:
        args.max_prompt_length = 1536 if args.family == "qwen" else 1792
    if args.max_length is None:
        args.max_length = 2560 if args.family == "qwen" else 2816
    build_dataset(args)


if __name__ == "__main__":
    main()
