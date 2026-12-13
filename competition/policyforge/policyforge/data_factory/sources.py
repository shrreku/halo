"""Licensed source acquisition and a local-only training contamination check."""

from __future__ import annotations

import difflib
import functools
import gzip
import hashlib
import json
import os
import re
import shlex
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

try:
    from policyforge.eval.overlap import grams, words
except ModuleNotFoundError as error:
    if error.name != "policyforge.eval.overlap":
        raise
    try:
        from experiments.e1b.overlap import grams, words
    except ModuleNotFoundError as fallback_error:
        if fallback_error.name not in {"experiments", "experiments.e1b", "experiments.e1b.overlap"}:
            raise

        # A wheel or Halo sync may include only policyforge/. Match the repository audit.
        def words(text: str) -> tuple[str, ...]:
            return tuple(re.findall(r"\w+", text.casefold()))

        def grams(tokens: tuple[str, ...]) -> set[tuple[str, ...]]:
            return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))

from policyforge.world.types import Amendment

TRAIN_CFR_TITLES = (12, 20, 26, 29, 42, 47)
SEALED_EVAL_CFR_TITLES = (7, 14)
EVAL_SPLITS = ("dev", "dev-hard", "screen", "screen-v2", "heldout", "policycompiler")
SCREEN_V2_DOMAINS = (
    "bridge_toll", "building_permit", "childcare_subsidy", "court_filing",
    "electric_meter", "passport", "pet_licensing", "property_tax",
    "recreational_fishing", "tax_filing", "trademark", "waste_transfer",
)
BLOCKED_MARKERS = (
    *SCREEN_V2_DOMAINS, "screen_v1", "screen_v2", "dev_hard", "c2d_v3",
    "heldout", "policycompiler", "policy_compiler", "expense_management", "corporate_expense",
    "expense_approval", "expense_report", "employee_expense", "approve_expense_report",
    "issue_reimbursement", "increase_card_limit",
    "child_care_subsidy", "electricity_meter", "pet_license", "sport_fishing", "trade_mark",
    "bike_rental", "lab_reservation", "record_retention", "parking_fee",
)
REPOSITORIES = {"catala": "CatalaLang/catala-examples", "opa": "open-policy-agent/gatekeeper-library"}
LICENSES = {
    "ecfr": {"US-PD"},
    "eurlex": {"EU-reuse-2011/833/EU"},
    "catala": {"Apache-2.0"},
    "opa": {"Apache-2.0"},
    "firecrawl": {"US-PD", "CC0-1.0", "PDM-1.0", "OGL-UK-3.0", "Etalab-2.0", "EU-reuse-2011/833/EU"},
    "blueprint": {"CC0-1.0"},
}
ECFR = "https://www.ecfr.gov/api/versioner/v1"
ROOT = Path(__file__).resolve().parents[2]


class RequestError(RuntimeError):
    """Request failure with only a sanitized status, suitable for reports."""


class FirewallError(ValueError):
    pass


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def json_text(value) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True)


def get_secret(name: str, env_file: Path = ROOT / "private/.env") -> str | None:
    if value := os.environ.get(name):
        return value
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and key.strip() == name:
                try:
                    parts = shlex.split(value, comments=True)
                except ValueError:
                    raise ValueError(f"invalid dotenv entry for {name}") from None
                if len(parts) == 1:
                    return parts[0] or None
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_bytes(url: str, *, secret: str | None = None, payload: dict | None = None,
                  timeout: float = 30, max_bytes: int = 8_000_000) -> bytes:
    headers = {"User-Agent": "PolicyForge/1.0", "Accept": "*/*", "Accept-Encoding": "gzip"}
    if secret:
        headers["Authorization"] = f"Bearer {secret}"
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=json_text(payload).encode() if payload is not None else None,
                                 headers=headers)
    handlers = [_NoRedirect()] if secret else []
    ca_path = Path("/etc/ssl/cert.pem")
    if ssl.get_default_verify_paths().cafile is None and ca_path.is_file():
        handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(ca_path))))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=timeout) as response:
            content = gzip.GzipFile(fileobj=response) if response.headers.get("Content-Encoding") == "gzip" else response
            result = content.read(max_bytes + 1)
    except urllib.error.HTTPError as error:
        raise RequestError(f"HTTP {error.code}") from None
    except (OSError, ValueError, EOFError) as error:
        detail = type(getattr(error, "reason", error)).__name__
        raise RequestError(f"request failed ({detail})") from None
    if len(result) > max_bytes:
        raise RequestError("response exceeded byte limit")
    if secret and secret.encode() in result:
        raise RequestError("response contained a credential")
    return result


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Source:
    id: str
    family: str
    kind: str
    text: str
    license: str
    source_url: str | None = None
    fetched_at: str | None = None
    title: int | None = None
    split: str = "train"
    additional_urls: tuple[str, ...] = ()

    def provenance(self) -> dict:
        return {"source_id": self.id, "source_kind": self.kind, "source_url": self.source_url,
                "fetched_at": self.fetched_at, "license": self.license, "cfr_title": self.title,
                "additional_urls": list(self.additional_urls)}


class Firewall:
    """Index the repository overlap audit's normalized exact matches and five-grams."""

    def __init__(self, anchors: dict[str, list[str]], blocked_families=(), *,
                 blocked_identifiers: dict[str, list[str]] | None = None):
        if any(not anchors.get(split) for split in EVAL_SPLITS):
            raise ValueError("overlap anchors must cover every evaluation split")
        self.receipt = {split: {"texts": len(anchors[split]),
                                "sha256": hashlib.sha256(json_text(anchors[split]).encode()).hexdigest()}
                        for split in anchors}
        self._blocked_families = {words(family.replace("_", " ")) for family in blocked_families}
        self._identifiers = defaultdict(set)
        for split, identifiers in (blocked_identifiers or {}).items():
            if split not in anchors:
                raise ValueError(f"missing overlap suite for blocked identifiers: {split}")
            for identifier in identifiers:
                self._identifiers[identifier.casefold()].add(split)
        self._exact = defaultdict(set)
        self._inverted = defaultdict(list)
        self._sizes = {}
        for split in anchors:
            if not anchors[split] or any(not words(text) for text in anchors[split]):
                raise ValueError(f"invalid overlap anchors for {split}")
            for number, text in enumerate(anchors[split]):
                key = split, number
                tokens = words(text)
                self._exact[tokens].add(split)
                shingles = grams(tokens)
                self._sizes[key] = len(shingles)
                for shingle in shingles:
                    self._inverted[shingle].append(key)

    def overlaps(self, text: str) -> set[str]:
        tokens = words(text)
        shingles = grams(tokens)
        hits = set(self._exact.get(tokens, ()))
        if self._identifiers:
            hits.update(split for token in set(tokens) for split in self._identifiers.get(token, ()))
        overlaps = Counter(key for shingle in shingles for key in self._inverted.get(shingle, ()))
        for key, shared in overlaps.items():
            size = self._sizes[key]
            if shared / min(len(shingles), size) >= 0.8 or shared / (len(shingles) + size - shared) >= 0.5:
                hits.add(key[0])
        return hits


_BLOCKED = re.compile(r"\b(?:" + "|".join(
    r"[\W_]+".join(map(re.escape, marker.split("_"))) + r"(?:s|es)?"
    for marker in BLOCKED_MARKERS
) + r")\b", re.IGNORECASE)
_CFR_TITLE = re.compile(r"\b(?:title[-_ /]+(\d{1,2})\b|(\d{1,2})[\W_]+c\.?f\.?r\b)", re.I)


def check_firewall(firewall: Firewall, *texts: str, source: Source | None = None,
                   amendment: Amendment | None = None) -> None:
    if source is not None:
        if source.split != "train" or source.license not in LICENSES.get(source.kind, ()):
            raise FirewallError("ineligible source split or license")
        if source.kind == "ecfr" and source.title not in TRAIN_CFR_TITLES:
            raise FirewallError("CFR title is outside the training allowlist")
        if source.title in SEALED_EVAL_CFR_TITLES:
            raise FirewallError("sealed CFR title")
        if words(source.family.replace("_", " ")) in firewall._blocked_families:
            raise FirewallError("evaluation family")
        if source.kind == "firecrawl" and (not source.source_url or not public_source_url(source.source_url)
                                             or any(not public_source_url(url) for url in source.additional_urls)):
            raise FirewallError("Firecrawl provenance is outside the allowlist")
        texts = (*texts, source.id, source.family, source.text, source.source_url or "", *source.additional_urls)
    if amendment is not None:
        if amendment.split != "train":
            raise FirewallError("amendment split is outside training")
        if words(amendment.family.replace("_", " ")) in firewall._blocked_families:
            raise FirewallError("evaluation family")
        texts = (*texts, amendment.id, amendment.family, amendment.lineage, amendment.note,
                 amendment.old.reference, amendment.new.reference, *amendment_texts(amendment))
    from policyforge.eval.report_benchmarks import has_benchmark_identifier

    for text in texts:
        text = urllib.parse.unquote(text)
        if getattr(firewall, "_sealed_sources", None) and firewall._sealed_sources.search(text):
            raise FirewallError("fresh_dec12_realworld source")
        if _BLOCKED.search(text) or has_benchmark_identifier(text):
            raise FirewallError("blocked evaluation domain or benchmark marker")
        if any(int(a or b) in SEALED_EVAL_CFR_TITLES for a, b in _CFR_TITLE.findall(text)):
            raise FirewallError("sealed CFR title")
        if hits := firewall.overlaps(text):
            raise FirewallError("evaluation overlap: " + ", ".join(sorted(hits)))


def amendment_texts(amendment: Amendment) -> list[str]:
    from policyforge.eval.compile import compiler_prompt

    return [text for version in (amendment.old, amendment.new)
            for text in (version.text, compiler_prompt(version.compiler_view()))]


# Sealed post-cutoff Federal Register splits. Each is a separate firewall suite (Wave 2 is harder, same protocol).
FRESH_ECFR_SUITES = (
    ("fresh-dec2026", "data/fresh-dec2026"),
    ("fresh-dec2026-w2", "data/fresh-dec2026-w2"),
)


@functools.lru_cache(maxsize=4)
def _cached_fresh_blind_v3_fingerprints(seeds: tuple[int, ...]) -> dict:
    from policyforge.eval.fresh_blind_v3 import get_fresh_blind_v3_fingerprints

    return get_fresh_blind_v3_fingerprints(seeds=seeds)


@functools.lru_cache(maxsize=4)
def _cached_fresh_blind_hard_v4_fingerprints(seeds: tuple[int, ...]) -> dict:
    from policyforge.eval.fresh_blind_hard_v4 import get_fresh_blind_hard_v4_fingerprints

    return get_fresh_blind_hard_v4_fingerprints(seeds=seeds)


def _fresh_dec12(root: Path) -> list[dict]:
    rel = Path("data/heldout/fresh_dec12_realworld/amendments.jsonl")
    roots = [root.resolve()]
    for parent in (roots[0], *roots[0].parents):
        marker = parent / ".git"
        if marker.exists():
            roots.append(parent)
            if marker.is_file():
                gitdir = (parent / marker.read_text().strip().removeprefix("gitdir: ")).resolve()
                common = gitdir / "commondir"
                if common.is_file():
                    roots.append((gitdir / common.read_text().strip()).resolve().parent)
                elif gitdir.parent.name == "worktrees":
                    roots.append(gitdir.parents[2])
            break
    for base in roots:
        path = base / rel
        if path.is_file():
            pin = path.with_suffix(".sha256")
            if pin.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != pin.read_text().split()[0]:
                raise FirewallError("fresh_dec12_realworld checksum mismatch")
            rows = list(read_jsonl(path))
            if len(rows) != 32 or len({row["id"] for row in rows}) != 32:
                raise FirewallError("fresh_dec12_realworld requires 32 distinct records")
            return rows
    raise FirewallError(f"missing fresh_dec12_realworld firewall data: {rel}")


def _sealed_identifiers(rows):
    patterns = set()
    for row in rows:
        provenance = row["provenance"]
        sections = re.findall(r"(\d+) CFR (Part )?([\w.-]+)", provenance["cfr_citation"])
        if not sections or not provenance.get("source_url"):
            raise FirewallError("incomplete fresh_dec12_realworld provenance")
        for title, part, section in sections:
            kind = "part" if part else "section"
            patterns.add(rf"(?:\b{title}\s*C\.?F\.?R\.?\s*(?:§+|{kind})?\s*|"
                         rf"title[-/]{title}\b[^\s#]*?{kind}[-=]){re.escape(section)}(?![\w-]|\.\d)")
        for key in ("source_url", "html_url", "discovered_url"):
            if url := provenance.get(key):
                patterns.add(re.escape(urllib.parse.unquote(url).split("://")[-1].rstrip("/")))
    return re.compile("|".join(sorted(patterns)), re.I)


def load_firewall(root: Path, benchmark_path: Path, seeds: tuple[int, ...] = (101, 202, 303),
                  count: int = 120, *, extra_anchors: dict[str, list[str]] | None = None,
                  include_fresh_ecfr: bool = True,
                  include_fresh_blind_v3: bool = True,
                  include_fresh_blind_hard_v4: bool = True,
                  include_fresh_blind_v5: bool = True,
                  include_periodic_probe: bool = True,
                  include_tool_use: bool = True) -> Firewall:
    """Collect eval anchors locally. No anchor text is used in a provider request."""
    anchors, blocked_families, blocked_identifiers, sealed_sources, report_pin = collect_firewall_inputs(
        root, benchmark_path, seeds, count, extra_anchors=extra_anchors,
        include_fresh_ecfr=include_fresh_ecfr, include_fresh_blind_v3=include_fresh_blind_v3,
        include_fresh_blind_hard_v4=include_fresh_blind_hard_v4, include_fresh_blind_v5=include_fresh_blind_v5,
        include_periodic_probe=include_periodic_probe, include_tool_use=include_tool_use,
    )
    firewall = Firewall(anchors, blocked_families, blocked_identifiers=blocked_identifiers)
    if sealed_sources is not None:
        firewall._sealed_sources = sealed_sources
    firewall.report_benchmark_pin = report_pin
    return firewall


def collect_firewall_inputs(root: Path, benchmark_path: Path, seeds: tuple[int, ...] = (101, 202, 303),
                            count: int = 120, *, extra_anchors: dict[str, list[str]] | None = None,
                            include_fresh_ecfr: bool = True, include_fresh_blind_v3: bool = True,
                            include_fresh_blind_hard_v4: bool = True, include_fresh_blind_v5: bool = True,
                            include_periodic_probe: bool = True, include_tool_use: bool = True) -> tuple:
    """Collect canonical inputs for an offline overlap audit on the firewall side."""
    from policyforge.eval.compile import compiler_prompt
    from policyforge.eval.report_benchmarks import (
        ASSET_SUBDIR, STRICT_SUITES, asset_root, collect_anchors, load_assets,
    )
    from policyforge.eval.screen_v2 import load_screen_v2
    from policyforge.eval.wave1_common import firewall_fingerprints
    from policyforge.world.generator import generate_scenarios

    from .policycompiler_eval import load_stage

    report_files, report_pin = load_assets(asset_root(root))
    report_anchors = collect_anchors(report_files)
    anchors = {split: [] for split in EVAL_SPLITS}
    blocked_families = set()
    fresh_blind_v5_dir = root / "data/heldout/fresh_blind_v5"
    for split in ("dev", "dev-hard", "heldout"):
        split_seeds = seeds if split != "dev-hard" else tuple(dict.fromkeys((0, *seeds)))
        for seed in split_seeds:
            for scenario in generate_scenarios(split, count, seed, allow_heldout=split == "heldout"):
                blocked_families.add(scenario.family.name)
                for name in ("old", "new"):
                    version = scenario.version(name)
                    anchors[split].extend((version.text, compiler_prompt(version.compiler_view())))
        amendments = []
        for path in sorted((root / "data" / split).rglob("*.jsonl")):
            if path.is_relative_to(root / ASSET_SUBDIR) or path.is_relative_to(fresh_blind_v5_dir):
                continue
            for row in read_jsonl(path):
                if "old" in row and "new" in row and row.get("split") == split:
                    amendments.append(Amendment.from_dict(row))
                elif isinstance(row.get("prompt"), str):
                    anchors[split].append(row["prompt"])
                elif isinstance(row.get("prompt"), list):
                    anchors[split].extend(turn["content"] for turn in row["prompt"]
                                          if isinstance(turn.get("content"), str))
        blocked_families.update(amendment.family for amendment in amendments)
        anchors[split].extend(text for amendment in amendments for text in amendment_texts(amendment))
    screen = [Amendment.from_dict(row) for row in read_jsonl(root / "fixtures/screen/amendments.jsonl")]
    screen_v2, _ = load_screen_v2(root / "fixtures/screen-v2")
    for split, amendments in (("screen", screen), ("screen-v2", [item.amendment for item in screen_v2])):
        blocked_families.update(amendment.family for amendment in amendments)
        anchors[split].extend(text for amendment in amendments for text in amendment_texts(amendment))
    dataset = load_stage(benchmark_path)
    anchors["policycompiler"] = [row["policy_text"] for row in dataset["policies"]]
    sealed_sources = None
    if include_fresh_ecfr:
        sealed = _fresh_dec12(root)
        sealed_sources = _sealed_identifiers(sealed)
        blocked_families.update(row["family"] for row in sealed)
        anchors["fresh_dec12_realworld"] = [
            text for row in sealed for text in amendment_texts(Amendment.from_dict(row))
        ]
    for suite, rel in FRESH_ECFR_SUITES:
        fresh_ecfr_path = root / rel / "amendments.jsonl"
        if include_fresh_ecfr and fresh_ecfr_path.is_file():
            fresh_amendments = [Amendment.from_dict(row) for row in read_jsonl(fresh_ecfr_path)]
            blocked_families.update(amendment.family for amendment in fresh_amendments)
            anchors[suite] = [
                text for amendment in fresh_amendments for text in amendment_texts(amendment)
            ]
    if include_fresh_blind_v3:
        fb_fp = _cached_fresh_blind_v3_fingerprints(tuple(seeds))
        blocked_families.update(fb_fp["families"])
        anchors.update(fb_fp["anchors"])
    if include_fresh_blind_hard_v4:
        fb4_fp = _cached_fresh_blind_hard_v4_fingerprints(tuple(seeds))
        blocked_families.update(fb4_fp["families"])
        anchors.update(fb4_fp["anchors"])
    if include_fresh_blind_v5:
        from policyforge.eval.fresh_blind_v5 import get_fresh_blind_v5_fingerprints

        fb5_fp = get_fresh_blind_v5_fingerprints(fresh_blind_v5_dir if fresh_blind_v5_dir.exists() else None)
        blocked_families.update(fb5_fp["families"])
        anchors.update(fb5_fp["anchors"])
    if include_periodic_probe:
        probe_path = root / "runs/20261212-bounded-iter-study/internal_periodic_probe.jsonl"
        if probe_path.is_file():
            probe_amendments = [Amendment.from_dict(row) for row in read_jsonl(probe_path)]
            blocked_families.update(amendment.family for amendment in probe_amendments)
            anchors["periodic_probe_48"] = [
                text for amendment in probe_amendments for text in amendment_texts(amendment)
            ]
    if include_tool_use:
        from policyforge.eval.tool_use import tool_use_firewall_anchors

        anchors["tool_use"] = tool_use_firewall_anchors()
    if missing := [suite for suite in STRICT_SUITES if not report_anchors.get(suite)]:
        raise ValueError("missing strict firewall anchors: " + ", ".join(missing))
    anchors.update(report_anchors)
    blocked_identifiers = {}
    for fingerprints in firewall_fingerprints():
        anchors.update(fingerprints["anchors"])
        blocked_families.update(fingerprints["families"])
        identifiers = [*fingerprints["families"], *fingerprints.get("fields", ())]
        if identifiers:
            blocked_identifiers[fingerprints["suite"]] = identifiers
    if extra_anchors:
        if anchors.keys() & extra_anchors.keys():
            raise ValueError("additional anchors cannot replace canonical evaluation anchors")
        anchors.update(extra_anchors)
    return anchors, blocked_families, blocked_identifiers, sealed_sources, report_pin


def _ecfr_url(title: int, section: str, on: str, split: str) -> str:
    allowed = TRAIN_CFR_TITLES if split == "train" else SEALED_EVAL_CFR_TITLES if split == "heldout" else ()
    if title not in allowed:
        raise FirewallError("CFR title is outside the selected split")
    if not re.fullmatch(r"\d+[a-z]?\.\d+[a-z0-9.-]*", section, re.I):
        raise ValueError("expected a CFR section number, such as 1026.40")
    if date.fromisoformat(on).isoformat() != on:
        raise ValueError("expected an ISO date")
    return f"{ECFR}/full/{on}/title-{title}.xml?{urllib.parse.urlencode({'section': section})}"


def _section_text(raw: bytes, section: str) -> str:
    xml = ET.fromstring(raw)
    node = next((node for node in xml.iter()
                 if (node.get("TYPE") == "SECTION" and node.get("N") == section)
                 or (node.tag == "SECTION" and node.get("N") == section)), None)
    if node is None:
        raise ValueError(f"CFR section {section} missing from response")
    paragraphs = [" ".join(" ".join(child.itertext()).split()) for child in node]
    text = "\n".join(filter(None, paragraphs))
    if not text:
        raise ValueError("CFR section has no text")
    return text


def fetch_ecfr(title: int, section: str, on: str, *, split: str = "train",
               get: Callable = request_bytes) -> Source:
    url = _ecfr_url(title, section, on, split)
    return Source(f"ecfr-{title}-{section}-{on}", f"cfr_{title}_{section}", "ecfr",
                  _section_text(get(url), section), "US-PD", url, now(), title, split)


def fetch_ecfr_diff(title: int, section: str, old: str, new: str, *, split: str = "train",
                    get: Callable = request_bytes) -> Source:
    if date.fromisoformat(old) >= date.fromisoformat(new):
        raise ValueError("old CFR snapshot must precede the new snapshot")
    before = fetch_ecfr(title, section, old, split=split, get=get)
    after = fetch_ecfr(title, section, new, split=split, get=get)
    changes = "\n".join(difflib.unified_diff(before.text.splitlines(), after.text.splitlines(),
                                             fromfile=old, tofile=new, lineterm=""))
    if not changes:
        raise ValueError("CFR section has no textual changes between snapshots")
    return Source(f"{before.id}-to-{new}", before.family, "ecfr",
                  f"Snapshot {old}:\n{before.text}\n\nSnapshot {new}:\n{after.text}\n\nDiff:\n{changes}",
                  "US-PD", before.source_url, now(), title, split, (after.source_url,))


def fetch_github(kind: str, revision: str, path: str, *, family: str, test_paths: tuple[str, ...] = (),
                 get: Callable = request_bytes) -> Source:
    if kind not in REPOSITORIES or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected a supported repository and a full Git commit")
    urls = []
    texts = []
    for name in (path, *test_paths):
        parts = name.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("invalid repository-relative path")
        url = f"https://raw.githubusercontent.com/{REPOSITORIES[kind]}/{revision}/{urllib.parse.quote(name)}"
        text = get(url).decode("utf-8").strip()
        if not text:
            raise ValueError("empty GitHub source")
        urls.append(url)
        texts.append(f"{name}\n{text}")
    return Source(f"{kind}:{revision}:{path}", family, kind, "\n\n".join(texts), "Apache-2.0",
                  urls[0], now(), additional_urls=tuple(urls[1:]))


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines = []
        self._ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self._ignored += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head"}:
            self._ignored = max(0, self._ignored - 1)

    def handle_data(self, data):
        if not self._ignored and data.strip():
            self.lines.append(" ".join(data.split()))


_ARTICLE = {
    "EN": r"Article\s+{}", "FR": r"Article\s+{}", "DE": r"Artikel\s+{}", "ES": r"Art[ií]culo\s+{}",
}


def eurlex_url(celex: str, language: str) -> str:
    if language not in _ARTICLE or not re.fullmatch(r"3\d{4}[RL]\d{4}", celex):
        raise ValueError("expected an EU regulation or directive CELEX ID and EN, FR, DE or ES")
    return f"https://eur-lex.europa.eu/legal-content/{language}/TXT/HTML/?uri=CELEX:{celex}"


def fetch_eurlex(celex: str, language: str, article: int, *, family: str,
                 get: Callable = request_bytes) -> Source:
    url = eurlex_url(celex, language)
    parser = _HTMLText()
    parser.feed(get(url).decode("utf-8"))
    heading = _ARTICLE[language]
    for index, line in enumerate(parser.lines):
        if re.fullmatch(heading.format(article), line, re.I):
            end = next((j for j in range(index + 1, len(parser.lines))
                        if re.fullmatch(heading.format(r"\d+[a-z]?"), parser.lines[j], re.I)), len(parser.lines))
            text = "\n".join(parser.lines[index:end])
            if len(text) > 40:
                return Source(f"eurlex-{celex}-{language}-{article}", family, "eurlex", text,
                              "EU-reuse-2011/833/EU", url, now())
    raise ValueError(f"article {article} absent from EUR-Lex response")


def public_source_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
                or parsed.port not in (None, 443) or parsed.fragment or "\\" in url):
            return False
    except ValueError:
        return False
    if any(re.search(r"key|token|auth|secret|password|signature", key, re.I)
           for key, _ in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)):
        return False
    return (host.endswith((".gov", ".gouv.fr", ".gov.uk", ".europa.eu", ".edu")) or host == "europa.eu"
            or host in {"mta.info", "new.mta.info", "www.wmata.com", "www.nypl.org"})


class Firecrawl:
    def __init__(self, charge: Callable, *, secret: str | None = None, interval: float = 1,
                 timeout: float = 30, get: Callable = request_bytes):
        if not callable(charge) or interval <= 0 or timeout <= 0:
            raise ValueError("Firecrawl requires credit accounting, a positive interval and timeout")
        self._key = secret or get_secret("FIRECRAWL_API_KEY")
        if not self._key:
            raise ValueError("FIRECRAWL_API_KEY is missing")
        self._charge, self._interval, self._timeout, self._get = charge, interval, timeout, get
        self._lock, self._next = threading.Lock(), 0.0

    def fetch(self, url: str, *, source_id: str, family: str, license: str) -> Source:
        if not public_source_url(url) or license not in LICENSES["firecrawl"]:
            raise ValueError("Firecrawl requires a public allowlisted URL and an explicit reuse license")
        with self._lock:
            time.sleep(max(0, self._next - time.monotonic()))
            remaining = self._charge(url)
            timeout = min(self._timeout, remaining) if remaining is not None else self._timeout
            if timeout <= 0:
                raise RequestError("Firecrawl deadline elapsed")
            self._next = time.monotonic() + self._interval
        response = json.loads(self._get("https://api.firecrawl.dev/v2/scrape", secret=self._key,
                                       payload={"url": url, "formats": ["markdown"], "onlyMainContent": True,
                                                "timeout": int(timeout * 1000)},
                                       timeout=timeout))
        data = response.get("data", {})
        metadata = data.get("metadata", {})
        final_url = metadata.get("url") or metadata.get("sourceURL")
        if not response.get("success") or not final_url or not public_source_url(final_url):
            raise RequestError("Firecrawl returned no allowlisted source")
        text = data.get("markdown", "").strip()
        if not text:
            raise RequestError("Firecrawl returned empty Markdown")
        return Source(source_id, family, "firecrawl", text, license, final_url, now(),
                      additional_urls=(url,) if final_url != url else ())


def discover_tavily_urls(query: str, *, max_results: int = 10, secret: str | None = None,
                         timeout: float = 20, get: Callable = request_bytes) -> list[str]:
    """Use Tavily strictly for public-domain URL discovery; discard snippets immediately."""
    key = secret or get_secret("TAVILY_API_KEY")
    if not key:
        raise ValueError("TAVILY_API_KEY is missing")
    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": max(1, min(20, max_results)),
        "include_raw_content": False,
        "include_answer": False,
    }
    response = json.loads(get("https://api.tavily.com/search", secret=key, payload=payload, timeout=timeout))
    urls = []
    seen = set()
    for item in response.get("results", []):
        url = item.get("url")
        if isinstance(url, str) and public_source_url(url) and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls
