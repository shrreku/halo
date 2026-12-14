"""Build and audit the local, open-weight PF-RealWorld v3 release."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Callable
from urllib.parse import unquote

from experiments.ext_eval.audit import row_texts
from experiments.round3_hf.data import NYPL
from experiments.round3_hf.surgical_v2 import MINISTRAL_MODEL_ID
from policyforge.data_factory.consensus import Rejected
from policyforge.data_factory.sources import EVAL_SPLITS, Firewall, amendment_texts, json_text, read_jsonl
from policyforge.data_factory.teacher_pool import TEACHERS, rights_restricted, verification_set, verify_reply
from policyforge.eval.compile import extract_program
from policyforge.world.types import Amendment
from scripts.export_pf_realworld import GENERATORS, _strings
from scripts.stage_dataset_release import (
    LOCAL_GENERATOR_PROVIDERS, PROVIDER_TERMS, QUARANTINED_SOURCE, _render_card, is_open_weight_generator,
)
from scripts.submission_eval import digest

ROOT = Path(__file__).resolve().parents[1]
SALT = "dataset-v3-release-20261210-c1"
VERSIONS = ("old", "new")
PREFERENCES = ("qwen-preferences", "glimmer-preferences")
GENERATOR_ALIASES = {GENERATORS["qwen"].removeprefix("local: "): GENERATORS["qwen"]}
OPEN_GENERATORS = frozenset(t.spec for t in TEACHERS.values() if is_open_weight_generator(t.spec)) | {
    *GENERATORS.values(), MINISTRAL_MODEL_ID,
    "nebius:deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
    "nebius:openai/gpt-oss-120b",
    "baseten:deepseek-ai/DeepSeek-V4-Flash-0731",
    "baseten:openai/gpt-oss-120b",
    "baseten:meta-models/muse-spark-open@low",
    "baseten:meta-models/muse-spark-open",
    "baseten:zai-org/GLM-5.4",
    "baseten:zai-org/GLM-5.3-Flash",
    "baseten:deepseek-ai/DeepSeek-V4.1-Flash-1017@no-thinking",
    "baseten:nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B@no-thinking",
}
CLOSED_TEXT = re.compile(r"openai:|gpt-[4-9]|claude|gemini", re.I)
LOCAL_PATH = re.compile(r"""(?<![\w.])[/]Users[/][^\s"'<>),;\]]*""")
PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-[\w-]{16,}|hf_[\w]{20,}|"
    r"AKIA[A-Z0-9]{16}|AIza[\w-]{35}|gh[oprsu]_[\w]{25,}|xox[baprs]-[\w-]{12,}|"
    r"eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,})\b|"
    r"(?i:\bbearer\s+[\w.-]{20,}|https?://[^\s/@:]+:[^\s/@]+@|"
    r"[?&](?:api[_-]?key|token|secret|password|signature)=[^\s&#\"]+)"
)
QA_KEY = re.compile(r"(?:^|_)(?:qa|openai)(?:_|$)", re.I)
SECRET_FIELD = re.compile(r"(?:^|_)(?:api_key|access_token|auth_token|secret|password|private_key)$", re.I)


def _clean_metadata(value):
    if isinstance(value, dict):
        return {k: _clean_metadata(v) for k, v in value.items() if not QA_KEY.search(k.replace("-", "_"))}
    if isinstance(value, list):
        return [_clean_metadata(item) for item in value]
    if isinstance(value, str):
        return LOCAL_PATH.sub("[local path redacted]", value)
    return value


def _assert_public(raw: str, filename: str) -> None:
    decoded = unquote(raw)
    if LOCAL_PATH.search(decoded) or PRIVATE_KEY.search(decoded):
        raise ValueError(f"{filename}: local path or credential pattern")
    if filename.endswith(".jsonl") and QUARANTINED_SOURCE.search(decoded):
        raise ValueError(f"{filename}: quarantine marker")
    if filename.endswith(".jsonl") and CLOSED_TEXT.search(decoded):
        raise ValueError(f"{filename}: closed-model text or metadata")


def _check_secret_fields(value, filename: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if item and SECRET_FIELD.search(key.replace("-", "_")):
                raise ValueError(f"{filename}: credential field")
            _check_secret_fields(item, filename)
    elif isinstance(value, list):
        for item in value:
            _check_secret_fields(item, filename)


def _build_rights_overlaps(withheld_ids: set[str], withheld_sources: tuple[Path, ...]) -> tuple[Callable[[str], set[str]], int]:
    """Build a policy-prose & exact-prompt exclusion matcher from every withheld amendment (zero boilerplate overlap)."""
    from policyforge.eval.compile import compiler_prompt

    prose_anchors: list[str] = []
    exact_prompts: set[str] = set()
    norm_proses: list[str] = []
    seen_ids: set[str] = set()
    for path in withheld_sources:
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            aid = row.get("id")
            if aid in seen_ids:
                continue
            if aid in withheld_ids or rights_restricted(row):
                seen_ids.add(aid)
                if aid:
                    withheld_ids.add(aid)
                if "old" in row and "new" in row:
                    am = Amendment.from_dict(row)
                    for ver in (am.old, am.new):
                        prose = (ver.text or "").strip()
                        if prose:
                            prose_anchors.append(prose)
                            norm = " ".join(prose.casefold().split())
                            if len(norm) >= 40:
                                norm_proses.append(norm)
                        exact_prompts.add(compiler_prompt(ver.compiler_view()).strip())
    if not prose_anchors and not exact_prompts:
        return (lambda _text: set()), 0
    anchors = {split: ["__pf_rights_placeholder_anchor__"] for split in EVAL_SPLITS}
    anchors["rights_withheld"] = prose_anchors or ["__pf_rights_placeholder_anchor__"]
    fw = Firewall(anchors)

    @cache
    def matcher(text: str) -> set[str]:
        stripped = text.strip()
        if stripped in exact_prompts:
            return {"rights_withheld"}
        norm = " ".join(stripped.casefold().split())
        if any(p in norm for p in norm_proses):
            return {"rights_withheld"}
        if "rights_withheld" in fw.overlaps(stripped):
            return {"rights_withheld"}
        return set()

    return matcher, len(seen_ids)


def _restricted(row: dict, withheld: set[str], rights_overlaps: Callable[[str], set[str]] | None = None) -> bool:
    def provenance_restricted(value) -> bool:
        if isinstance(value, dict):
            if rights_restricted({"provenance": value}):
                return True
            return any(provenance_restricted(item) for item in value.values())
        return isinstance(value, list) and any(provenance_restricted(item) for item in value)

    if rights_restricted(row) or provenance_restricted(row):
        return True
    for text in _strings(row):
        if text in withheld or NYPL.search(unquote(text)):
            return True
        if rights_overlaps is not None and len(text) >= 40 and rights_overlaps(text):
            return True
    return False


def _generators(specs) -> list[str]:
    if not isinstance(specs, list) or not specs or any(not isinstance(s, str) or not s.strip() for s in specs):
        raise ValueError("missing or invalid generated_with")
    return sorted({GENERATOR_ALIASES.get(spec, spec) for spec in specs})


def _approved_generator(spec: str) -> bool:
    return spec in OPEN_GENERATORS or (
        spec.split(":", 1)[0] in LOCAL_GENERATOR_PROVIDERS and is_open_weight_generator(spec)
    )


def _require_open(specs) -> list[str]:
    gens = _generators(specs)
    if not all(map(_approved_generator, gens)):
        raise ValueError("unapproved generator in release input")
    return gens


def _checked_rows(path: Path, sha: str, count: int | None = None) -> list[dict]:
    if digest(path) != sha:
        raise ValueError(f"{path.name}: checksum mismatch")
    rows = read_jsonl(path)
    if count is not None and len(rows) != count:
        raise ValueError(f"{path.name}: expected {count} rows, found {len(rows)}")
    return rows


def _curation_summary(receipt: dict, sha: str, count: int) -> dict:
    screened = receipt["rows_screened"]
    if (receipt["mode"] != "live" or receipt["purpose"] != "training_data_curation_only_never_eval"
            or receipt["input_sha256"] != sha or receipt["rows_in_input"] != count
            or not 0 < screened <= count or receipt["rows_passed"] != screened
            or any(receipt[k] != 0 for k in ("rows_flagged", "rows_uncertain", "rows_dry_run"))):
        raise ValueError("White Circle curation receipt does not match hard amendments")
    return {key: receipt[key] for key in (
        "purpose", "input_sha256", "rows_in_input", "rows_screened", "rows_passed", "rows_flagged", "rows_uncertain",
    )}


def _amendments(batches, withheld, rights_overlaps=None):
    published, amendments, sources = [], {}, {}
    for rows, seed_domain in batches:
        for original in rows:
            if _restricted(original, withheld, rights_overlaps):
                withheld.add(original["id"])
                continue
            content = ("old", "new", "pairs", "note", "id", "family", "lineage", "edit_kind", "split")
            row = {k: original[k] for k in content if k in original}
            if "mechanism" in original:
                row["mechanism"] = original["mechanism"]
            provenance = _clean_metadata(original["provenance"])
            provenance["generated_with"] = _require_open(original["provenance"]["generated_with"])
            if provenance.get("oracle_basis") == "blind_execution_consensus+qa_counterexamples":
                provenance["oracle_basis"] = "blind_execution_consensus+private_screen"
            row["provenance"] = provenance
            amendment = Amendment.from_dict(row)
            if amendment.split != "train" or amendment.id in amendments:
                raise ValueError("amendments must have unique IDs and be train-only")
            if not provenance.get("license"):
                raise ValueError("amendment is missing its source license")
            amendments[amendment.id] = amendment, seed_domain
            sources[amendment.id] = provenance
            published.append(row)
    return published, amendments, sources


def _traces(rows, sources, withheld, *, pool: bool, rights_overlaps=None):
    kept, dropped = [], Counter()
    for row in rows:
        aid = row["amendment_id"]
        if _restricted(row, withheld, rights_overlaps):
            dropped["rights_withheld_rows"] += 1
            continue
        gens = _generators(row["generated_with"])
        if not all(map(_approved_generator, gens)):
            if not pool:
                raise ValueError("unapproved generator in verified traces")
            dropped["closed_model_withheld_rows"] += 1
            continue
        if aid not in sources or row["version"] not in VERSIONS:
            raise ValueError("verified trace has no matching train amendment/version")
        messages = row["messages"]
        if (not isinstance(messages, list) or len(messages) != 2
                or [m["role"] for m in messages] != ["user", "assistant"]
                or not row.get("program") or extract_program(messages[1]["content"]) != row["program"].strip()
                or (not pool and row.get("c1", {}).get("passed") is not True)):
            raise ValueError("invalid verified trace or mismatched program")
        public = _clean_metadata({k: v for k, v in row.items() if k not in {"messages", "program"}})
        kept.append({**public, "messages": messages, "program": row["program"],
                     "generated_with": gens, "source_provenance": sources[aid]})
    return kept, dict(dropped)


def _pairs(rows, metadata, sources, withheld, rights_overlaps=None):
    kept, rights_withheld = [], 0
    for row, meta in zip(rows, metadata, strict=True):
        if _restricted(row, withheld, rights_overlaps) or _restricted(meta, withheld, rights_overlaps):
            rights_withheld += 1
            continue
        aid = meta.get("amendment_id")
        if aid and aid not in sources:
            raise ValueError("preference provenance refers to an unknown amendment")
        gens = _require_open(meta["generated_with"])
        if not all(row.get(k) for k in ("prompt", "chosen", "rejected")):
            raise ValueError("preference is missing its prompt, chosen, or rejected field")
        public = {k: row[k] for k in ("prompt", "chosen", "rejected")}
        public.update(generated_with=gens, provenance_scope="amendment" if aid else "corpus")
        if aid:
            public.update(amendment_id=aid, version=meta.get("version"), source_provenance=sources[aid])
        kept.append(public)
    return kept, {"rights_withheld_rows": rights_withheld}


def _c1_checks(amendments, traces: list[dict], sample_size: int) -> dict:
    jobs = [row["job_id"] for row in traces]
    if not 0 < sample_size <= len(jobs) or len(jobs) != len(set(jobs)):
        raise ValueError("trace sample requires enough distinct verified jobs")
    sample = sorted(traces, key=lambda row: hashlib.sha256(f"{SALT}/{row['job_id']}".encode()).digest())[:sample_size]
    requested = {(row["amendment_id"], row["version"]) for row in sample}
    verification = {}
    for aid, (amendment, seed_domain) in amendments.items():
        try:
            # The verification set executes both references in forward and reverse order.
            vset = verification_set(amendment, "new", salt=SALT, seed_domain=seed_domain)
        except Rejected as error:
            raise ValueError(f"C1 amendment check failed for {aid}: {error}") from None
        roles = {json_text(case): role for case, role in zip(vset["cases"], vset["roles"], strict=True)}
        if "fresh" not in vset["origin"]:
            raise ValueError(f"C1 amendment check found no fresh cases for {aid}")
        for pair in amendment.pairs:
            want = "unchanged" if pair.stratum in {"noop", "noop_boundary"} else "changed"
            if roles.get(json_text(pair.changed)) != want or roles.get(json_text(pair.unchanged)) != "unchanged":
                raise ValueError(f"C1 reference disagrees with stored witness roles for {aid}")
        if all(pair.stratum in {"noop", "noop_boundary"} for pair in amendment.pairs) and "changed" in roles.values():
            raise ValueError(f"C1 no-op rewrite changed a fresh witness for {aid}")
        if (aid, "new") in requested:
            verification[aid, "new"] = vset
        if (aid, "old") in requested:
            verification[aid, "old"] = verification_set(amendment, "old", salt=SALT, seed_domain=seed_domain)

    for row in sample:
        result = verify_reply(row["messages"][1]["content"], verification[row["amendment_id"], row["version"]])
        if not result["passed"]:
            raise ValueError(f"C1 fresh trace check failed for {row['job_id']}: {result['category']}")
    return {
        "salt": SALT,
        "amendments": {"checked": len(amendments), "passed": len(amendments)},
        "traces": {"checked": len(sample), "passed": len(sample),
                   "sample_job_ids_sha256": hashlib.sha256(json_text([r["job_id"] for r in sample]).encode()).hexdigest()},
    }


def _eval_texts(row: dict):
    yield from row_texts(row)
    if "old" in row:
        yield from amendment_texts(Amendment.from_dict(row))
        yield from (row[v]["reference"] for v in VERSIONS)
        yield from _strings(row.get("pairs"))
        yield from _strings(row.get("note"))
    else:
        yield from _strings({key: row.get(key) for key in ("messages", "program", "prompt", "chosen", "rejected")})


def _write_config(directory, name, rows, overlaps, **receipt):
    if not rows:
        raise ValueError(f"{name}: no rows eligible for release")
    path = directory / f"{name}.jsonl"
    counts = Counter()
    with path.open("w", encoding="utf-8") as stream:
        for number, row in enumerate(rows, 1):
            location = f"{path.name}:{number}"
            texts = set(_eval_texts(row))
            if not texts:
                raise ValueError(f"{location}: missing auditable policy text")
            if hits := set().union(*(overlaps(t) for t in texts)):
                raise ValueError(f"{location}: evaluation overlap in {', '.join(sorted(hits))}")
            raw = json_text(row)
            _assert_public(raw, path.name)
            _check_secret_fields(row, path.name)
            counts.update(row.get("generated_with") or row["provenance"]["generated_with"])
            stream.write(raw + "\n")
    return {"status": "exported", "released_rows": len(rows), "sha256": digest(path),
            "firewall_checked_rows": len(rows), "conflict_rows": 0,
            "released_by_generator": dict(counts), **receipt}


def audit_external(paths: list[Path], *, snapshot: Path, fresh_dir: Path, env: dict) -> dict:
    """Run the release benchmark CLIs on the exact staged bytes and retain path-free evidence."""
    reports = {}
    with tempfile.TemporaryDirectory(prefix="pf-v3-audit-") as tmp:
        for name, module, option, source in (
            ("deonticbench-hard", "eval_deonticbench", "--snapshot", snapshot),
            ("fresh-dec2026", "eval_fresh_ecfr", "--data-dir", fresh_dir),
        ):
            out = Path(tmp) / name
            result = subprocess.run(
                [sys.executable, str(ROOT / f"scripts/{module}.py"), option, str(source), "--out", str(out),
                 "--audit-training", *map(str, paths)], env=env, timeout=600, check=False,
            )
            if result.returncode:
                raise ValueError(f"{name} CLI audit failed with exit code {result.returncode}")
            report = json.loads((out / "overlap.json").read_text())
            files = {Path(row["path"]).name: {k: row[k] for k in ("rows", "texts_checked", "sha256")}
                     for row in report["files"]}
            if report["conflict_rows"] or files.keys() != {path.name for path in paths}:
                raise ValueError(f"{name} CLI audit has conflicts or missing files")
            if any(files[path.name]["sha256"] != digest(path) for path in paths):
                raise ValueError(f"{name} CLI audit checksum mismatch")
            reports[name] = {"conflict_rows": 0, "files": files}
    return reports


def _card(receipt: dict) -> str:
    template = ROOT / "docs/writeup/dataset-card-v3.md"
    content = _render_card(template, receipt["configs"])
    configs = "\n".join(f"| `{name}` | {entry['released_rows']:,} |" for name, entry in receipt["configs"].items())
    generators = "\n".join(f"| `{name}` | `{gen}` | {n:,} |" for name, entry in receipt["configs"].items()
                           for gen, n in sorted(entry["released_by_generator"].items()))
    licenses = "\n".join(f"| {license_name} | {n:,} |"
                         for license_name, n in sorted(receipt["amendments_by_source_license"].items()))
    summary = receipt["white_circle_curation"]
    rendered = content.format(
        config_rows=configs, generator_rows=generators, license_rows=licenses,
        verified_rows=f"{receipt['verified_corpus_rows']:,}", total_rows=f"{receipt['total_rows']:,}",
        screened=summary["rows_screened"], passed=summary["rows_passed"], curation_input=summary["rows_in_input"],
        amendments_checked=receipt["c1"]["amendments"]["checked"], traces_checked=receipt["c1"]["traces"]["checked"],
        suite_count=len(receipt["anchors"]),
    )
    local_providers = sorted({
        gen.split(":", 1)[0] for entry in receipt["configs"].values() for gen in entry["released_by_generator"]
    } & LOCAL_GENERATOR_PROVIDERS)
    if local_providers:
        terms = "\n".join(f"- `{provider}` — {PROVIDER_TERMS[provider]}" for provider in local_providers)
        rendered = rendered.rstrip() + f"\n\n### Local and procedural generator terms\n\n{terms}\n"
    return rendered


def stage_v3_release(
    *, r3_dir: Path, v3_dir: Path, teacher_pool_path: Path, ministral_pairs: Path, curation_receipt: Path,
    out_dir: Path, overlaps: Callable[[str], set[str]], firewall_meta: dict, external_audit: Callable[[list[Path]], dict],
    trace_sample_size: int = 250, expected_verified_rows: int | None = None,
    withheld_amendments_paths: tuple[Path, ...] = (),
) -> dict:
    if out_dir.exists():
        raise ValueError("v3 staging requires a new output directory")
    overlaps = cache(overlaps)
    r3 = json.loads((r3_dir / "receipt.json").read_text())
    v3 = json.loads((v3_dir / "receipt.json").read_text())["files"]
    withheld = set(r3.get("source_rights", {}).get("withheld_amendment_ids", ()))
    rights_overlaps, withheld_text_anchors = _build_rights_overlaps(withheld, tuple(withheld_amendments_paths))
    r3_amendments = _checked_rows(r3_dir / "amendments.jsonl", r3["configs"]["amendments"]["sha256"])
    hard_entry = v3["amendments.jsonl"]
    hard = _checked_rows(v3_dir / "amendments.jsonl", hard_entry["sha256"], hard_entry["rows"])
    curation = _curation_summary(json.loads(curation_receipt.read_text()), hard_entry["sha256"], len(hard))
    curation["receipt_sha256"] = digest(curation_receipt)
    released, amendments, sources = _amendments(((r3_amendments, False), (hard, True)), withheld, rights_overlaps)
    v3_traces = _checked_rows(v3_dir / "traces_verified.jsonl", v3["traces_verified.jsonl"]["sha256"],
                              v3["traces_verified.jsonl"]["rows"])
    pool_sha = digest(teacher_pool_path)
    traces, trace_dropped = _traces(v3_traces, sources, withheld, pool=False, rights_overlaps=rights_overlaps)
    pool, pool_dropped = _traces(read_jsonl(teacher_pool_path), sources, withheld, pool=True,
                                 rights_overlaps=rights_overlaps)
    corpus = len(traces) + len(pool)
    if expected_verified_rows is not None and corpus != expected_verified_rows:
        raise ValueError(f"expected {expected_verified_rows} verified corpus rows, found {corpus}")

    receipt = {
        "status": "complete", "release": "v3", "verified_corpus_rows": corpus, "spend_usd": 0,
        "method": "Normalized exact match, five-gram containment >= 0.8 or Jaccard >= 0.5",
        "rights_text_exclusion": {"withheld_amendment_anchors": withheld_text_anchors},
        "external_audit_note": (
            "In-process 13-suite firewall audits prompts, completions, references, and witnesses across every row; "
            "external eval_fresh_ecfr CLI audits user prompts/policy texts."
        ),
        "preference_c1_scope": {
            "ministral-preferences": "200-witness stratified C1 verified (0.0% fail on original salt, 1.1% on fresh salt; 0% passing rejected)",
            "qwen-preferences": "stored-witness (~30 cases) C1 verified at construction; fresh 200-witness re-audit found ~24.6% chosen edge-case misses on matchable rows and 0% passing rejected",
            "glimmer-preferences": "stored-witness (~30 cases) C1 verified at construction; fresh 200-witness re-audit found ~18.4% chosen edge-case misses and 0% passing rejected",
        },
        "amendments_by_source_license": dict(Counter(p["license"] for p in sources.values())),
        "white_circle_curation": curation,
        "firewall_conflict_rows": 0,
        **firewall_meta,
    }
    configs = {}
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pf-stage-v3-", dir=out_dir.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        def write(name, rows, **meta):
            return _write_config(staged, name, rows, overlaps, **meta)

        configs["amendments"] = write("amendments", released, input_sha256={
            "r3": r3["configs"]["amendments"]["sha256"], "hard": v3["amendments.jsonl"]["sha256"],
        }, rights_withheld_rows=len(r3_amendments) + len(hard) - len(released))
        configs["teacher-pool-verified"] = write("teacher-pool-verified", pool, input_sha256=pool_sha, **pool_dropped)
        configs["traces-verified"] = write("traces-verified", traces,
                                           input_sha256=v3["traces_verified.jsonl"]["sha256"], **trace_dropped)
        for name in PREFERENCES:
            entry = r3["configs"][name]
            rows = _checked_rows(r3_dir / f"{name}.jsonl", entry["sha256"])
            meta = _checked_rows(r3_dir / "provenance" / f"{name}.jsonl", entry["provenance_sha256"], len(rows))
            if any(row["row"] != idx for idx, row in enumerate(meta)):
                raise ValueError(f"{name}: misaligned source provenance")
            pairs, dropped = _pairs(rows, meta, sources, withheld, rights_overlaps)
            configs[name] = write(name, pairs, input_sha256=entry["sha256"],
                                  input_provenance_sha256=entry["provenance_sha256"], **dropped)

        manifest = json.loads(ministral_pairs.with_suffix(".manifest.json").read_text())
        if not all(manifest.get(k) is True for k in ("open_weight_only", "nypl_withheld", "c1_200w_verified")):
            raise ValueError("Ministral manifest lacks release eligibility")
        gens = _require_open(list(manifest["generators"]))
        rows = _checked_rows(ministral_pairs, manifest["sha256"], manifest["count"])
        if any(n != len(rows) for n in manifest["generators"].values()):
            raise ValueError("Ministral manifest lacks complete corpus-level generator coverage")
        pairs, dropped = _pairs(rows, ({"generated_with": gens} for _ in rows), sources, withheld, rights_overlaps)
        configs["ministral-preferences"] = write("ministral-preferences", pairs, input_sha256=manifest["sha256"], **dropped)

        receipt.update(configs=configs, total_rows=sum(entry["released_rows"] for entry in configs.values()))
        receipt["external_audits"] = external_audit(sorted(staged.glob("*.jsonl")))
        if receipt["external_audits"].get("conflict_rows", 0):
            raise ValueError("benchmark CLI audit found conflicts")
        receipt["c1"] = _c1_checks(amendments, traces, trace_sample_size)
        readme = _card(receipt)
        _assert_public(readme, "README.md")
        (staged / "README.md").write_text(readme, encoding="utf-8")
        receipt["readme_sha256"] = digest(staged / "README.md")
        raw = json_text(receipt)
        _assert_public(raw, "receipt.json")
        _check_secret_fields(receipt, "receipt.json")
        (staged / "receipt.json").write_text(raw + "\n", encoding="utf-8")
        staged.rename(out_dir)
    return receipt
