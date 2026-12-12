"""Run the data builders and score the pinned held-out PolicyCompiler benchmark."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path

from policyforge.eval.backends import (
    LOCAL_BATCH_SIZE, LOCAL_MAX_NEW_TOKENS, _offline_environment, add_max_new_tokens_argument, load_local_backend,
)
from policyforge.eval.command import _commit, _replies
from policyforge.world.types import Amendment

from .consensus import (DEFAULT_MODELS, FACTORY_VERSION, PROVIDERS, ApiLedger, BudgetLimit, OpenWeightChat, Rate,
                        append_jsonl, atomic_json, digest, journal_rows, model_list, model_parts,
                        run_jobs, synthesize)
from .eu_4lang import build_eu_4lang
from .policycompiler_eval import (
    DATA_SHA, EXPOSED_POLICY_IDS, gold_program, load_stage, policycompiler_prompt, score_policycompiler,
    stage_policycompiler,
)
from .sources import (ROOT, Firecrawl, FirewallError, RequestError, Source, check_firewall, fetch_ecfr,
                      fetch_ecfr_diff, fetch_eurlex, fetch_github, json_text, load_firewall, read_jsonl, request_bytes)
from .surgical_repair import repair_group

BENCHMARK = ROOT / "data/heldout/policycompiler"
PINNED_BENCHMARK = ROOT / "fixtures/ext-eval/policycompiler"
DEFAULT_RATES = {
    DEFAULT_MODELS[0]: Rate(Decimal("0.10"), Decimal("0.30")),
    DEFAULT_MODELS[1]: Rate(Decimal("0.15"), Decimal("0.60")),
    DEFAULT_MODELS[2]: Rate(Decimal("0.13"), Decimal("0.26"), Decimal("0.028")),
}
DEFAULT_CFR = {
    12: ("1005.11", "1024.17", "1026.32", "1026.52", "1002.9"),
    20: ("404.1574", "404.1560", "416.1124", "655.122", "404.320"),
    26: ("1.132-9", "1.125-4", "1.162-2", "1.274-5", "1.61-21"),
    29: ("541.600", "825.110", "785.19", "1910.151", "570.35"),
    42: ("405.940", "489.24", "482.24", "422.112", "423.153"),
    47: ("1.2105", "54.407", "54.409", "76.1602", "64.1200"),
}
CATALA_REVISION = "cf4c5ea4143f9f9c759628dd4bf94fd29bcdc4f0"
OPA_REVISION = "3bd01e21dc385f083a555572168125f15a72f9c8"
BLUEPRINTS = {
    "aquaculture_quota": "Apply progressive rates to successive volume brackets and a per-cycle cap. Add an exemption "
                         "that applies only to the final bracket, and specify rounding order.",
    "irrigation_cycle": "Use a sliding window spanning two reporting cycles. Define inclusivity at both ends, a "
                        "missing-reading path and a narrow override when a maintenance event crosses midnight.",
    "cooperative_dividend": "Apply three precedence stages: unconditional exclusions, a narrow reinstatement with "
                            "documented conditions, then a payment cap applied only after aggregating member units.",
    "energy_credit_cycle": "Compare duration and date fields measured in different units. Convert to a common unit "
                           "before comparison, and apply the per-certificate rule before the rolling limit.",
    "equipment_inspection": "Use a table keyed by equipment class and usage band, with a different schedule under a "
                            "documented exception. Include an explicit tie rule at tier boundaries.",
    "freight_tonnage_tiers": "Compute a progressive tiered freight surcharge across 4 successive tonnage brackets with "
                             "different per-ton rates, an intermodal discount on the base charge only, and an overall cap.",
    "cloud_egress_brackets": "Calculate monthly data-transfer charges using marginal progressive GB brackets, a free "
                             "research-grant allowance applied before bracketing, and an explicit floor and ceiling.",
    "timber_harvest_royalty": "Apply progressive stumpage royalty brackets over board-feet harvested, with a separate "
                              "conservation-certified rate schedule and an explicit precedence override for salvage lots.",
    "port_demurrage_window": "Track overdue container dwell days across a rolling 14-day cycle window with grace days "
                             "excluded, weekend-holiday suspension rules, and escalated daily rates past day 7.",
    "clinical_shift_window": "Enforce rolling 7-day duty-hour window limits and mandatory rest intervals between "
                             "shifts, with a narrow emergency-coverage exception capped at twice per 28-day cycle.",
    "reservoir_draw_window": "Enforce rolling 30-day cumulative water withdrawal caps across drought stages, tracking "
                             "recent cycle usage plus current request with strict boundary inclusivity.",
    "grain_silo_storage_table": "Lookup storage fees from a 2D schedule table by grain grade and duration band, plus "
                                "moisture-drying surcharges and an unconditional cooperative-member waiver exception.",
    "marina_slip_tariff_table": "Lookup seasonal slip rental fees from a multi-tier length-and-season table, applying "
                                "liveaboard surcharges before percentage discounts and a non-resident multiplier.",
    "aviation_hangar_schedule": "Lookup hangar lease rates from an aircraft-class and wing-span table, with an explicit "
                                "tie-breaker at exact span boundaries and a historic-aircraft exemption clause.",
    "broadcast_spectrum_fee": "Compute annual spectrum licensing fees from a power-class and population-tier matrix, "
                              "with an educational-station override and a fixed per-repeater surcharge cap.",
    "eu_rail_delay_fr": "Write BOTH old_text and new_text strictly in natural FRENCH (keep JSON keys and field names "
                        "in snake_case ASCII). Model a French regional rail delay refund policy with tiered delay "
                        "brackets (60-119 min, >=120 min), minimum payout threshold, and force-majeure exception.",
    "eu_consumer_return_fr": "Write BOTH old_text and new_text strictly in natural FRENCH (ASCII snake_case schema). "
                             "Model a French consumer statutory withdrawal-window policy (14 days, hygiene-seal "
                             "exception, bespoke-item exclusion, and late-disclosure extension).",
    "eu_labor_notice_de": "Write BOTH old_text and new_text strictly in natural GERMAN (ASCII snake_case schema). "
                          "Model a German statutory employment notice-period bracket table by tenure years, with a "
                          "probation-period override and small-employer exception.",
    "eu_rent_deposit_de": "Write BOTH old_text and new_text strictly in natural GERMAN (ASCII snake_case schema). "
                          "Model a German residential lease deposit cap, installment-schedule eligibility, and "
                          "energy-retrofit surcharge limits with explicit numeric rounding.",
    "eu_transit_voucher_es": "Write BOTH old_text and new_text strictly in natural SPANISH (ASCII snake_case schema). "
                             "Model a Spanish municipal transit subsidy / multi-ride pass eligibility & fare-bracket "
                             "schedule with youth/senior discounts and rolling 30-day usage caps.",
    "eu_solar_rebate_es": "Write BOTH old_text and new_text strictly in natural SPANISH (ASCII snake_case schema). "
                          "Model a Spanish residential solar self-consumption rebate with progressive kW capacity "
                          "brackets, rural-municipality bonus, and total subsidy cap.",
}


def _default_specs() -> list[dict]:
    specs = [{"kind": "ecfr", "title": title, "section": section, "on": "2025-01-01"}
             for title, sections in DEFAULT_CFR.items() for section in sections]
    specs.extend([
        {"kind": "ecfr", "title": 29, "section": "541.600", "old": "2024-06-30", "new": "2024-07-01"},
        {"kind": "ecfr", "title": 47, "section": "64.1200", "old": "2022-01-01", "new": "2025-01-01"},
    ])
    catala = "NSW_community_gaming"
    for name in ("art_union", "club_bingo", "draw_lottery", "progressive_lottery"):
        specs.append({"kind": "catala", "family": f"community_fundraising_{name}", "revision": CATALA_REVISION,
                      "path": f"{catala}/nsw_{name}.catala_en",
                      "test_paths": [f"{catala}/tests/test_nsw_{name}.catala_en"]})
    for repo, family in (("containerlimits", "workload_resource_limits"),
                         ("containerrequests", "workload_resource_requests"),
                         ("containerresourceratios", "workload_resource_ratios")):
        specs.append({"kind": "opa", "family": family, "revision": OPA_REVISION,
                      "path": f"src/general/{repo}/src.rego", "test_paths": [f"src/general/{repo}/src_test.rego"]})
    for name, text in BLUEPRINTS.items():
        specs.append({"kind": "blueprint", "id": f"composition-{name}", "family": name,
                      "text": text, "license": "CC0-1.0"})
    return specs


def _fetch(spec: dict, firecrawl: Firecrawl | None, ecfr_get=request_bytes) -> Source:
    fields = dict(spec)
    kind = fields.pop("kind")
    if kind == "ecfr":
        if "old" in fields:
            return fetch_ecfr_diff(**fields, get=ecfr_get)
        return fetch_ecfr(**fields, get=ecfr_get)
    if kind in ("opa", "catala"):
        return fetch_github(kind, **fields)
    if kind == "eurlex":
        return fetch_eurlex(**fields)
    if kind == "firecrawl":
        if firecrawl is None:
            raise ValueError("Firecrawl source specs require a Firecrawl credit reservation")
        return firecrawl.fetch(**fields)
    if kind == "blueprint":
        return Source(kind=kind, **fields)
    raise ValueError("unknown source kind")


def _write_jsonl(path: Path, rows) -> int:
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json_text(row) + "\n")
            count += 1
    tmp.replace(path)
    return count


@contextmanager
def _locked(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".factory.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another factory process owns this directory") from None
        yield


def _reservations(specs: list[str], providers: set[str], out: Path) -> tuple[dict, dict]:
    selected = {}
    for spec in specs:
        provider, separator, run = spec.partition("=")
        if not separator or not provider or not run or provider in selected:
            raise ValueError("reservations use one PROVIDER=RUN_ID entry per provider")
        selected[provider] = run
    if selected.keys() != providers:
        raise ValueError("active control/ctl.py budget reservations required for " + ", ".join(sorted(providers)))
    rows = read_jsonl(ROOT / "control/ledger.jsonl")
    limits = {}
    for provider, run in selected.items():
        matches = [row for row in rows if row["run"] == run]
        unit = "credits" if provider == "firecrawl" else "usd"
        if (len(matches) != 1 or matches[0]["kind"] != "reserve" or matches[0]["provider"] != provider
                or matches[0]["unit"] != unit):
            raise ValueError(f"{provider} does not have an active {unit} reservation for this run")
        limit = Decimal(str(matches[0]["amount"]))
        if not limit.is_finite() or limit <= 0:
            raise ValueError("reservation amount must be finite and positive")
        limits[provider] = limit
    claims = ROOT / "runs/.data-factory-reservations"
    with _locked(claims):
        for run in selected.values():
            path = claims / (digest(run) + ".json")
            if path.exists() and json.loads(path.read_text())["out"] != str(out.resolve()):
                raise ValueError("budget reservation belongs to another factory output directory")
        for run in selected.values():
            atomic_json(claims / (digest(run) + ".json"), {"out": str(out.resolve())})
    return limits, selected


def _time_limit(args) -> float:
    if args.timeout is None or args.timeout <= 0 or not math.isfinite(args.timeout):
        raise ValueError("paid commands require a positive --timeout in seconds")
    return args.timeout


def _prepare_sources(args, firewall) -> dict:
    specs = read_jsonl(args.source_specs) if args.source_specs else _default_specs()
    conditional = any(spec.get("kind") == "firecrawl" for spec in specs)
    firecrawl = None
    spent = []
    if conditional:
        timeout = _time_limit(args)
        limits, runs = _reservations(args.reservation, {"firecrawl"}, args.out)
        fire_log = args.out / "firecrawl-credits.jsonl"
        spent = journal_rows(fire_log)
        deadline = time.monotonic() + timeout

        def charge(url):
            if time.monotonic() >= deadline:
                raise BudgetLimit("Firecrawl batch reached its deadline")
            key = digest(url)
            if any(row["url_hash"] == key for row in spent):
                raise RequestError("previous Firecrawl request recorded; replay refused")
            if sum(row["run"] == runs["firecrawl"] for row in spent) >= limits["firecrawl"]:
                raise BudgetLimit("Firecrawl reached its reserved credit limit")
            row = {"url_hash": key, "run": runs["firecrawl"], "reserved_credits": 1}
            append_jsonl(fire_log, row)
            spent.append(row)
            return deadline - time.monotonic()

        firecrawl = Firecrawl(charge, timeout=min(timeout, 30))

    ecfr_lock = threading.Lock()
    next_ecfr = 0.0

    def ecfr_get(url):
        nonlocal next_ecfr
        with ecfr_lock:
            time.sleep(max(0, next_ecfr - time.monotonic()))
            next_ecfr = time.monotonic() + 3.2
        return request_bytes(url)

    def load(spec):
        key = digest(spec)
        try:
            check_firewall(firewall, *(str(spec[field]) for field in ("id", "source_id", "family", "url")
                                       if field in spec))
            if spec.get("split", "train") != "train":
                raise FirewallError("ineligible source split")
            source = _fetch(spec, firecrawl, ecfr_get)
            check_firewall(firewall, source=source)
            return {"spec_id": key, "source": asdict(source)}
        except FirewallError as error:
            return {"spec_id": key, "error": str(error), "blocked": True}
        except (ValueError, TypeError, KeyError, RequestError, BudgetLimit, SyntaxError) as error:
            return {"spec_id": key, "error": str(error) if isinstance(error, (RequestError, BudgetLimit))
                    else type(error).__name__}

    journal = args.out / "source_status.jsonl"
    cached = {row["spec_id"]: row for row in journal_rows(journal)}
    pending = [spec for spec in specs if digest(spec) not in cached]
    if len({digest(spec) for spec in specs}) != len(specs):
        raise ValueError("duplicate source specifications")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(load, spec) for spec in pending]):
            row = future.result()
            if "source" in row or row.get("blocked"):
                append_jsonl(journal, row)
            cached[row["spec_id"]] = row
    rows = [cached[digest(spec)] for spec in specs]
    sources = [row["source"] for row in rows if "source" in row]
    _write_jsonl(args.out / "sources.jsonl", sources)
    _write_jsonl(args.out / "source_failures.jsonl", (row for row in rows if "error" in row))
    receipt = {"sources": len(sources), "unavailable_or_blocked": len(specs) - len(sources),
               "firecrawl_reserved_credits": len(spent), "overlap_anchors": firewall.receipt}
    atomic_json(args.out / "sources_summary.json", receipt)
    if not sources:
        raise ValueError("no eligible sources were staged")
    return receipt


def _backend(args, specs):
    providers = {model_parts(spec)[0] for spec in specs}
    limits, reservations = _reservations(args.reservation, providers, args.out)
    rates = DEFAULT_RATES.copy()
    for rate in args.rate:
        spec, separator, values = rate.partition("=")
        if not separator or spec not in specs:
            raise ValueError("rates must target a selected model and use PROVIDER:MODEL=INPUT,OUTPUT")
        prices = tuple(map(Decimal, values.split(",")))
        if len(prices) not in (2, 3):
            raise ValueError("provide input, output, and optionally cached input rates")
        rates[spec] = Rate(*prices)
    if any(spec not in rates for spec in specs):
        raise ValueError("supply explicit token rates for non-default models")
    ledger = ApiLedger(args.out / "api_calls.jsonl", limits, reservations, _time_limit(args))
    return ledger, [OpenWeightChat(spec, rates[spec], ledger, max_tokens=args.max_tokens) for spec in specs]


def _freeze(path: Path, config: dict) -> None:
    config = {**config, "generator_version": FACTORY_VERSION}
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError("resume configuration differs from the original run")
        return
    atomic_json(path, config)


def _real_train(args) -> dict:
    firewall = load_firewall(ROOT, args.benchmark)
    if args.prepare_sources:
        return _prepare_sources(args, firewall)
    source_path = args.sources or args.out / "sources.jsonl"
    raw = read_jsonl(source_path)
    sources = [Source(**item) for item in raw]
    if not sources or len({source.id for source in sources}) != len(sources):
        raise ValueError("stage a nonempty source file with unique source IDs first")
    for source in sources:
        check_firewall(firewall, source=source)
    specs = [args.teacher, args.compiler_one, args.compiler_two]
    if model_parts(specs[1])[2] == model_parts(specs[2])[2]:
        raise ValueError("blind compilers must come from different open-weight model families")
    if args.target < 1 or args.variants < 1 or not 200 <= args.case_count <= 2_000:
        raise ValueError("positive target and variants, and a case count from 200 to 2000, are required")
    _freeze(args.out / "run.json", {"source_sha256": digest(raw), "models": specs, "seed": args.seed,
                                   "case_count": args.case_count, "max_tokens": args.max_tokens,
                                   "overlap_anchors": firewall.receipt})
    ledger, (teacher, first, second) = _backend(args, specs)
    status = args.out / "status.jsonl"
    jobs = [(digest([source.id, variant]), (source, variant))
            for variant in range(args.variants) for source in sources]

    def work(job):
        source, variant = job
        return synthesize(source, teacher, first, second, firewall, seed=args.seed + variant,
                          count=args.case_count, variant=variant)

    try:
        count = run_jobs(jobs, work, status, args.workers, args.target, unique_amendments=True)
    finally:
        atomic_json(args.out / "cost.json", ledger.summary())
        accepted_rows = {row["job_id"]: row["data"] for row in journal_rows(status) if row["status"] == "accepted"}
        _write_jsonl(args.out / "amendments.jsonl",
                     (accepted_rows[job_id] for job_id, _ in jobs if job_id in accepted_rows))
    receipt = {"accepted": count, "target": args.target, "completed_jobs": len(journal_rows(status)),
               "total_jobs": len(jobs)}
    atomic_json(args.out / "summary.json", receipt)
    return receipt


def _repair(args) -> dict:
    firewall = load_firewall(ROOT, args.benchmark)
    amendments = {}
    for row in read_jsonl(args.amendments):
        amendment = Amendment.from_dict(row)
        if amendment.id in amendments:
            raise ValueError("duplicate amendment ID")
        amendments[amendment.id] = (amendment, row.get("provenance", {}))
    samples = read_jsonl(args.samples)
    if not samples:
        raise ValueError("surgical repair requires rollout samples")
    for sample in samples:
        if sample["amendment_id"] not in amendments:
            raise ValueError("rollouts must reference the supplied amendments")
    _freeze(args.out / "run.json", {"samples_sha256": digest(samples),
                                   "amendments_sha256": digest(read_jsonl(args.amendments)),
                                   "model": args.teacher, "seed": args.seed, "max_lines": args.max_lines,
                                   "max_pairs": args.max_pairs, "max_tokens": args.max_tokens, "overlap_anchors": firewall.receipt})
    ledger, (teacher,) = _backend(args, [args.teacher])
    jobs = [(digest([sample["amendment_id"], sample["version"], sample.get("prompt") or sample.get("group_id") or ""]),
             sample) for sample in samples]
    status = args.out / "status.jsonl"

    def work(sample):
        amendment, provenance = amendments[sample["amendment_id"]]
        return repair_group(sample, amendment, teacher, firewall, source_provenance=provenance,
                            seed=args.seed, max_lines=args.max_lines, max_pairs=args.max_pairs)

    try:
        run_jobs(jobs, work, status, args.workers)
    finally:
        atomic_json(args.out / "cost.json", ledger.summary())
        accepted = {row["job_id"]: row["data"] for row in journal_rows(status) if row["status"] == "accepted"}
        rows = [accepted[job_id] for job_id, _ in jobs if job_id in accepted]
        pref_count = _write_jsonl(args.out / "dpo_smpo_pairs.jsonl",
                                  (item for row in rows for item in row["preferences"]))
        distill_count = _write_jsonl(args.out / "self_distill_rows.jsonl",
                                     (item for row in rows for item in row["self_distill"]))
    return {"dpo_smpo_pairs": pref_count, "self_distill_rows": distill_count,
            "completed_groups": len(journal_rows(status)), "total_groups": len(jobs)}


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys in saved evaluation receipt")
    return result


def _load_policycompiler_replay(
    path: Path, data: dict, expected: list[str], expected_metrics_sha: str,
) -> tuple[dict[str, str], dict]:
    source_raw = path.with_name("metrics.json").read_bytes()
    source_sha = hashlib.sha256(source_raw).hexdigest()
    if source_sha != expected_metrics_sha.lower():
        raise ValueError("source metrics SHA-256 mismatch")
    source = json.loads(source_raw, object_pairs_hook=_unique_json_object)
    raw = path.read_bytes()
    rows_sha = hashlib.sha256(raw).hexdigest()
    if (not isinstance(source, dict) or source.get("fixture_sha256") != DATA_SHA
            or source.get("policies_sha256") != rows_sha or not isinstance(source.get("commit"), str)
            or not source["commit"]):
        raise ValueError("saved replies must match the source metrics receipt and pinned fixture")

    method = source.get("method")
    if method not in ("gold_adapter_self_test", "local_checkpoint"):
        raise ValueError("saved replies require a known source evaluation method")
    if method == "local_checkpoint" and (not isinstance(source.get("model"), str) or not source["model"]):
        raise ValueError("saved model replies require a source model identity")

    prompt_hashes = {
        policy["policy_index"]: hashlib.sha256(policycompiler_prompt(policy, data["ontology"]).encode()).hexdigest()
        for policy in data["policies"]
    }
    replies = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=_unique_json_object)
        if (not isinstance(row, dict) or not isinstance(row.get("policy_id"), str)
                or not isinstance(row.get("reply"), str) or row["policy_id"] in replies):
            raise ValueError("saved replies require unique policy_id strings and reply strings")
        policy_id = row["policy_id"]
        if policy_id not in prompt_hashes or row.get("prompt_sha256") != prompt_hashes[policy_id]:
            raise ValueError("saved reply does not match a pinned policy prompt")
        replies[policy_id] = row["reply"]
    full_gold = method == "gold_adapter_self_test" and source.get("excluded_policy_ids") == []
    expected_ids = prompt_hashes.keys() if full_gold else expected
    expected_exclusions = [] if full_gold else list(EXPOSED_POLICY_IDS)
    if (set(replies) != set(expected_ids) or source.get("policy_count") != len(replies)
            or source.get("excluded_policy_ids") != expected_exclusions):
        raise ValueError(f"saved replies must match the {method} policy population and exclusions")

    identity_fields = (
        "model", "resolved_model_path", "adapter", "adapter_sha256", "generation", "template_sha256",
        "template_compat_sha256", "template_verification", "rendered_sha256", "tokenizer_file_sha256",
    )
    provenance = {
        "method": method,
        "replay": {
            "source_commit": source["commit"],
            "metrics_sha256": source_sha,
            "replies_sha256": rows_sha,
        },
    }
    if method == "local_checkpoint":
        provenance.update({key: source[key] for key in identity_fields if key in source})
    return replies, provenance


def _eval(args) -> dict:
    artifacts = ("policies.jsonl", "predictions.jsonl", "metrics.json")
    if any((args.out / name).exists() for name in artifacts):
        raise ValueError("--out already contains evaluation artifacts")
    benchmark = load_stage(args.benchmark)
    excluded = () if args.gold else EXPOSED_POLICY_IDS
    data = {**benchmark, "policies": [p for p in benchmark["policies"] if p["policy_index"] not in excluded]}
    expected = [policy["policy_index"] for policy in data["policies"]]
    config = {"fixture_sha256": DATA_SHA, "commit": _commit(), "excluded_policy_ids": list(excluded)}
    if args.gold:
        def generate(_):
            return ("\n```python\n" + gold_program(policy) + "\n```" for policy in data["policies"])

        config["method"] = "gold_adapter_self_test"
    elif args.replies:
        replies, provenance = _load_policycompiler_replay(
            args.replies, benchmark, expected, args.expect_source_metrics_sha256,
        )

        def generate(_):
            return (replies[policy_id] for policy_id in expected)

        config.update(provenance)
    else:
        _offline_environment()
        max_new_tokens = getattr(args, "max_new_tokens", LOCAL_MAX_NEW_TOKENS)
        backend = load_local_backend(args.model, args.adapter, args.engine,
                                     expect_template_sha=args.expect_template_sha, max_new_tokens=max_new_tokens)
        batch_size = getattr(args, "batch_size", LOCAL_BATCH_SIZE)
        generate = partial(_replies, backend, batch_size=batch_size)
        config.update(method="local_checkpoint", model=args.model,
                      resolved_model_path=getattr(backend, "model_path", None),
                      adapter=str(args.adapter.resolve()) if args.adapter else None,
                      generation={"engine": backend.engine, "do_sample": False,
                                  "max_new_tokens": max_new_tokens, "batch_size": batch_size,
                                  "enable_thinking": False}, **backend.template_fingerprint)
        if args.adapter:
            with (args.adapter / "adapter_model.safetensors").open("rb") as weights:
                config["adapter_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
    policies = []
    metrics, predictions = score_policycompiler(data, generate, policy_receipts=policies)
    metrics.update(config)
    if args.model:
        metrics["generation"]["replies_at_token_limit"] = backend.replies_at_token_limit
    policy_receipts = args.out / "policies.jsonl"
    _write_jsonl(policy_receipts, policies)
    with policy_receipts.open("rb") as stream:
        metrics["policies_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    _write_jsonl(args.out / "predictions.jsonl", predictions)
    atomic_json(args.out / "metrics.json", metrics)
    return metrics


def _probe(provider: str) -> dict:
    endpoint = PROVIDERS[provider][0] + "/models"
    try:
        available = model_list(provider)
    except RequestError as error:
        return {"endpoint": endpoint, "error": str(error)}
    supported = []
    for model in available:
        try:
            model_parts(f"{provider}:{model}")
        except ValueError:
            continue
        supported.append(model)
    return {"endpoint": endpoint, "open_weight_chat_model_ids": supported}


def _batch(parser):
    parser.add_argument("--reservation", action="append", default=[], metavar="PROVIDER=RUN_ID")
    parser.add_argument("--rate", action="append", default=[], metavar="PROVIDER:MODEL=INPUT,OUTPUT")
    parser.add_argument("--timeout", type=float, help="batch wall-clock seconds for new paid calls")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=303)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe-apis", help="perform read-only model discovery")
    real = commands.add_parser("build-real-train")
    real.add_argument("--prepare-sources", action="store_true", help="stage source snapshots, then exit")
    real.add_argument("--source-specs", type=Path, help="optional source recipes JSONL for --prepare-sources")
    real.add_argument("--sources", type=Path, help="existing Source JSONL, defaults to OUT/sources.jsonl")
    real.add_argument("--target", type=int, default=2000)
    real.add_argument("--variants", type=int, default=100, help="maximum attempts per source")
    real.add_argument("--case-count", type=int, default=224)
    real.add_argument("--teacher", default=DEFAULT_MODELS[0])
    real.add_argument("--compiler-one", default=DEFAULT_MODELS[1])
    real.add_argument("--compiler-two", default=DEFAULT_MODELS[2])
    _batch(real)
    eu = commands.add_parser("build-eu-4lang")
    repair = commands.add_parser("build-surgical-datasets")
    repair.add_argument("--samples", type=Path, required=True)
    repair.add_argument("--amendments", type=Path, required=True)
    repair.add_argument("--teacher", default=DEFAULT_MODELS[1])
    repair.add_argument("--max-lines", type=int, default=8)
    repair.add_argument("--max-pairs", type=int, default=3)
    _batch(repair)
    stage = commands.add_parser("stage-policycompiler")
    evaluate = commands.add_parser("eval-policycompiler")
    predictor = evaluate.add_mutually_exclusive_group(required=True)
    predictor.add_argument("--model", help="offline local checkpoint")
    predictor.add_argument("--replies", type=Path, help="policies.jsonl next to its source metrics.json")
    predictor.add_argument("--gold", action="store_true", help="verify the adapter against pinned annotations")
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--engine", choices=("transformers", "vllm"), default="transformers")
    evaluate.add_argument("--expect-template-sha", help="template SHA-256 from the matched base run")
    evaluate.add_argument("--expect-source-metrics-sha256",
                          help="trusted source metrics SHA-256 recorded separately, required with --replies")
    evaluate.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE, help="local prompts per batch (1..64)")
    add_max_new_tokens_argument(evaluate)
    for command in (real, eu, repair, evaluate):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--benchmark", type=Path,
                             default=PINNED_BENCHMARK if command is evaluate else BENCHMARK)
    stage.add_argument("--out", type=Path, default=BENCHMARK)
    args = parser.parse_args(argv)
    if args.command == "probe-apis":
        with ThreadPoolExecutor(max_workers=2) as pool:
            report = dict(zip(PROVIDERS, pool.map(_probe, PROVIDERS), strict=True))
        print(json_text(report))
        return int(any("error" in row for row in report.values()))
    try:
        if getattr(args, "workers", 1) < 1:
            raise ValueError("concurrency must be positive")
        if args.command == "eval-policycompiler":
            if args.replies and not args.expect_source_metrics_sha256:
                raise ValueError("--replies requires --expect-source-metrics-sha256")
            if args.expect_source_metrics_sha256 is not None and not args.replies:
                raise ValueError("--expect-source-metrics-sha256 requires --replies")
            if (args.adapter or args.expect_template_sha) and not args.model:
                raise ValueError("--adapter and --expect-template-sha require --model")
            if not 1 <= args.batch_size <= 64:
                raise ValueError("--batch-size must be in [1, 64]")
            if args.out.resolve().is_relative_to(args.benchmark.resolve()):
                raise ValueError("benchmark assets and outputs require separate directories")
        with _locked(args.out):
            if args.command == "stage-policycompiler":
                report = stage_policycompiler(args.out)
            elif args.command == "build-real-train":
                report = _real_train(args)
            elif args.command == "build-eu-4lang":
                rows = build_eu_4lang(load_firewall(ROOT, args.benchmark))
                report = {"rows": _write_jsonl(args.out / "amendments.jsonl", rows)}
            elif args.command == "build-surgical-datasets":
                report = _repair(args)
            else:
                report = _eval(args)
    except (OSError, ValueError, InvalidOperation, RequestError, BudgetLimit) as error:
        print(f"data factory: {error}", file=sys.stderr)
        return 2
    print(json_text(report))
    if args.command == "build-real-train" and not args.prepare_sources:
        return int(report["accepted"] < report["target"])
    if args.command == "build-surgical-datasets":
        return int(report["completed_groups"] < report["total_groups"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
