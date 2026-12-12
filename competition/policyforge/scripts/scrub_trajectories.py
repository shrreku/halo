#!/usr/bin/env python3
"""Scan or redact secrets, personal paths and private emails in trajectories, logs and reports.

    python scripts/scrub_trajectories.py PATH [PATH ...] --check-only
    python scripts/scrub_trajectories.py PATH [PATH ...] --scrub-to OUT_DIR [--private-terms-file FILE]

Scans `.jsonl`, `.json`, `.md`, `.txt` and `.log` files (other files are skipped and never copied) for:
API keys and tokens (`tvly-`, `LLM|`, `sk-`, `hf_`, `ghp_`/`github_pat_`, `wc_`, `fc-`, `dtn_`, `AKIA`,
Google `AIza`, Modal `ak-`, `Bearer ...`, private key blocks, high-entropy `api_key=`/`token:` style
assignments), local home paths (`/Users/<name>`, `/home/<name>`, `C:\\Users\\<name>`), private
emails and private hosts, plus optional literal terms from `--private-terms-file`.

`--check-only` exits 1 on any finding. `--scrub-to` writes redacted copies under OUT_DIR, replacing
each match with `[REDACTED:<TYPE>]`, and a deterministic `SCRUB_MANIFEST.json`. Output only ever
names the finding type, file and line: matched values are never printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "policyforge-scrub-v1"
TEXT_SUFFIXES = frozenset({".jsonl", ".json", ".md", ".txt", ".log"})
MANIFEST_NAME = "SCRUB_MANIFEST.json"

# Container and CI accounts that are not a person's machine ("/home/daytona/pf" is a sandbox path).
# Every other `/Users/<name>` or `/home/<name>` counts as personal, including made-up example names.
CONTAINER_USERS = frozenset({"daytona", "runner", "jovyan", "ubuntu", "vscode", "codespace"})
ALLOWED_EMAIL_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "anthropic.com", "users.noreply.github.com", "noreply.github.com",
})
ALLOWED_EMAIL_LOCALS = frozenset({"noreply", "no-reply", "support", "security", "privacy", "legal", "info"})

_KEYWORD_SECRET = r"(?:api[_-]?key|apikey|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|token|password|passwd|private[_-]?key|client[_-]?secret)"

SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PRIVATE_KEY_BLOCK",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
            r"(?:(?:[\s\S]*?|\\n(?:[^\"\\]|\\.)*?)-----END [A-Z0-9 ]*PRIVATE KEY-----|"
            r"(?:\r?\n[A-Za-z0-9+/=\s]{16,})+|"
            r"[^\r\n]*)"
        ),
    ),
    ("TAVILY_KEY", re.compile(r"\btvly-(?:dev-|prod-)?[A-Za-z0-9]{16,}")),
    ("META_LLAMA_KEY", re.compile(r"\bLLM\|[0-9]{6,}\|[A-Za-z0-9_-]{16,}")),
    ("API_KEY_SK", re.compile(r"\bsk-(?:proj-|ant-|or-v1-|live-)?(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{20,}")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("WHITECIRCLE_KEY", re.compile(r"\bwc_(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}\b")),
    ("FIRECRAWL_KEY", re.compile(r"\bfc-(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}\b")),
    ("DAYTONA_KEY", re.compile(r"\bdtn_(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("MODAL_TOKEN", re.compile(r"\b(?:ak|as)-(?=[A-Za-z]*[0-9])[A-Za-z0-9]{16,}\b")),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+(?=[A-Za-z0-9._~+/-]*[0-9])[A-Za-z0-9._~+/-]{20,}=*")),
)
_ASSIGNMENT_RE = re.compile(
    rf"(?i)[\"']?\b{_KEYWORD_SECRET}\b[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_\-./+=]{{20,}})[\"']?"
)
_HEX_DIGEST_RE = re.compile(r"[0-9a-fA-F]{32}|[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")
_LOCAL_PATH_RE = re.compile(
    r"(?<![\w.])(?:/(?:Users|home)/([A-Za-z0-9][A-Za-z0-9._-]*)|[A-Za-z]:\\\\?Users\\\\?([A-Za-z0-9][A-Za-z0-9._-]*))"
)
_EMAIL_RE = re.compile(r"(?<![\w.+-])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b")
_PRIVATE_HOST_RE = re.compile(
    r"\b(?:[A-Za-z0-9-]+\.)+(?:local|internal|lan|corp|home\.arpa)\b|"
    r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
)


@dataclass(frozen=True)
class Finding:
    type: str
    start: int
    end: int
    line: int


def _entropy(value: str) -> float:
    counts = Counter(value)
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts.values())


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def scan_text(text: str, *, private_terms: tuple[str, ...] = ()) -> list[Finding]:
    """Return non-overlapping findings sorted by position. Values are only ever referred to by offset."""
    spans: list[tuple[int, int, str]] = []
    for kind, pattern in SECRET_RULES:
        spans.extend((m.start(), m.end(), kind) for m in pattern.finditer(text))
    for m in _ASSIGNMENT_RE.finditer(text):
        value = m.group(1)
        if (_HEX_DIGEST_RE.fullmatch(value) or value.startswith(("$", "{")) or value.lower() in {"none", "null"}
                or re.fullmatch(r"[a-z0-9_.\-/]+", value) or _entropy(value) < 3.5):
            continue
        spans.append((m.start(1), m.end(1), "SECRET_ASSIGNMENT"))
    for m in _LOCAL_PATH_RE.finditer(text):
        user = (m.group(1) or m.group(2) or "").lower()
        if user and user not in CONTAINER_USERS:
            spans.append((m.start(), m.end(), "LOCAL_PATH"))
    for m in _EMAIL_RE.finditer(text):
        local, domain = m.group(1).lower(), m.group(2).lower()
        if domain in ALLOWED_EMAIL_DOMAINS or local in ALLOWED_EMAIL_LOCALS or domain.endswith(".example.com"):
            continue
        spans.append((m.start(), m.end(), "EMAIL"))
    spans.extend((m.start(), m.end(), "PRIVATE_HOST") for m in _PRIVATE_HOST_RE.finditer(text))
    for term in private_terms:
        if term:
            spans.extend((m.start(), m.end(), "PRIVATE_TERM") for m in re.finditer(re.escape(term), text))

    findings: list[Finding] = []
    last_end = -1
    for start, end, kind in sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]), s[2])):
        if start < last_end:
            continue
        findings.append(Finding(kind, start, end, _line_of(text, start)))
        last_end = end
    return findings


def redact_text(text: str, *, private_terms: tuple[str, ...] = ()) -> tuple[str, Counter]:
    findings = scan_text(text, private_terms=private_terms)
    parts: list[str] = []
    cursor = 0
    for f in findings:
        parts.append(text[cursor:f.start])
        parts.append(f"[REDACTED:{f.type}]")
        cursor = f.end
    parts.append(text[cursor:])
    return "".join(parts), Counter(f.type for f in findings)


def iter_files(paths: list[Path]) -> tuple[list[tuple[Path, Path]], int]:
    """Return sorted (absolute file, relative name) pairs for scannable files and a count of skipped files."""
    files: list[tuple[Path, Path]] = []
    skipped = 0
    for root in paths:
        if root.is_file():
            candidates = [(root, Path(root.name))]
        else:
            candidates = [(p, p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
            if len(paths) > 1:
                candidates = [(p, Path(root.name) / rel) for p, rel in candidates]
        for path, rel in candidates:
            if path.is_symlink():
                skipped += 1
            elif path.suffix.lower() in TEXT_SUFFIXES:
                files.append((path, rel))
            else:
                skipped += 1
    return sorted(files, key=lambda item: item[1].as_posix()), skipped


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_private_terms(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return ()
    return tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def check(paths: list[Path], *, private_terms: tuple[str, ...] = ()) -> dict:
    files, skipped = iter_files(paths)
    report_files = []
    totals: Counter = Counter()
    for path, rel in files:
        findings = scan_text(_read(path), private_terms=private_terms)
        if findings:
            counts = Counter(f.type for f in findings)
            totals.update(counts)
            report_files.append({"file": rel.as_posix(), "counts": dict(sorted(counts.items())),
                                 "lines": sorted({f.line for f in findings})[:50]})
    return {"schema": SCHEMA_VERSION, "scanned_files": len(files), "skipped_files": skipped,
            "findings": sum(totals.values()), "by_type": dict(sorted(totals.items())), "files": report_files}


def scrub_to(paths: list[Path], out_dir: Path, *, private_terms: tuple[str, ...] = ()) -> dict:
    files, skipped = iter_files(paths)
    entries = []
    totals: Counter = Counter()
    for path, rel in files:
        raw = path.read_bytes()
        redacted, counts = redact_text(raw.decode("utf-8", errors="replace"), private_terms=private_terms)
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = redacted.encode("utf-8")
        target.write_bytes(encoded)
        totals.update(counts)
        entries.append({"file": rel.as_posix(), "sha256_in": _sha(raw), "sha256_out": _sha(encoded),
                        "redactions": dict(sorted(counts.items()))})
    manifest = {"schema": SCHEMA_VERSION, "files": entries, "skipped_files": skipped,
                "redactions": dict(sorted(totals.items())), "total_redactions": sum(totals.values())}
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="files or directories to scan")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="exit 1 on any finding; write nothing")
    mode.add_argument("--scrub-to", type=Path, help="write redacted copies and SCRUB_MANIFEST.json here")
    parser.add_argument("--private-terms-file", type=Path, help="literal private strings to redact, one per line")
    parser.add_argument("--report-json", type=Path, help="with --check-only, also write the (value-free) report")
    args = parser.parse_args(argv)

    for path in args.paths:
        if not path.exists():
            print(f"missing input: {path.name}", file=sys.stderr)
            return 2
    terms = load_private_terms(args.private_terms_file)

    if args.check_only:
        report = check(args.paths, private_terms=terms)
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for item in report["files"]:
            counts = ", ".join(f"{k}={v}" for k, v in item["counts"].items())
            print(f"FINDING {item['file']}: {counts} (lines {', '.join(map(str, item['lines'][:10]))})")
        status = "FAIL" if report["findings"] else "PASS"
        print(f"{status}: {report['findings']} finding(s) in {report['scanned_files']} scanned file(s); "
              f"{report['skipped_files']} skipped")
        return 1 if report["findings"] else 0

    out_dir = args.scrub_to.resolve()
    for path in args.paths:
        root = path.resolve()
        if root.is_dir() and (out_dir == root or root in out_dir.parents):
            print("--scrub-to must be outside every input directory", file=sys.stderr)
            return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = scrub_to(args.paths, out_dir, private_terms=terms)
    print(f"scrubbed {len(manifest['files'])} file(s), {manifest['total_redactions']} redaction(s) "
          f"{manifest['redactions']}; manifest {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
