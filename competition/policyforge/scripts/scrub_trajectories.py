#!/usr/bin/env python3
"""Scan or redact secrets, personal paths and private emails in trajectories, logs and reports.

    python scripts/scrub_trajectories.py PATH [PATH ...] --check-only [--allowlist-file FILE]
    python scripts/scrub_trajectories.py PATH [PATH ...] --scrub-to OUT_DIR [--allowlist-file FILE] [--private-terms-file FILE]

Fail-closed policy:
- Only allowlisted text suffixes (`.jsonl`, `.json`, `.md`, `.txt`, `.log`) and regular non-symlink
  files are accepted. Any symlink (file, directory, or broken) or unsupported file suffix causes a
  hard failure (raises `RejectedInputError` / exits non-zero) instead of silently skipping.
- With `--allowlist-file FILE` (one relative POSIX path per line), ONLY those explicitly listed
  files are exported/scanned, and every allowlisted path must exist, be a regular non-symlink file
  (with non-symlink ancestors inside its root), and carry a supported suffix.
- Scans for API keys and tokens (`tvly-`, `LLM|`, `sk-`, `hf_`, `ghp_`/`github_pat_`, `wc_`, `fc-`,
  `dtn_`, `AKIA`/`ASIA`, Google `AIza`, Modal `ak-`/`as-`, Slack `xox*`, JWTs, `Bearer ...`,
  private key blocks, provider env assignments, high-entropy `api_key=`/`token:` assignments),
  local home paths (`/Users/<name>`, `/home/<name>`, `C:\\Users\\<name>`), private emails and
  private hosts, plus optional literal terms from `--private-terms-file`.

`--check-only` exits 1 on any finding and 2 on rejected inputs. `--scrub-to` writes redacted copies
under OUT_DIR, replacing each match with `[REDACTED:<TYPE>]`, writes a deterministic
`SCRUB_MANIFEST.json`, and then runs a mandatory post-scrub secret/hygiene verification pass across
the entire export directory (failing closed with `ResidualSecretError` / exit 1 if any finding
survives). Output only ever names the finding type, file and line: matched values are never printed
or written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SCHEMA_VERSION = "policyforge-scrub-v2"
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
    ("TAVILY_KEY", re.compile(r"\btvly-(?:dev-|prod-)?[A-Za-z0-9_-]{16,}")),
    ("META_LLAMA_KEY", re.compile(r"\bLLM\|[0-9]{6,}\|[A-Za-z0-9_-]{16,}")),
    ("API_KEY_SK", re.compile(r"\bsk-(?:proj-|svcacct-|admin-|ant-(?:api\d+-)?|or-v1-|live-)?(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{20,}")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("WHITECIRCLE_KEY", re.compile(r"\bwc_(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}\b")),
    ("FIRECRAWL_KEY", re.compile(r"\bfc-(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}\b")),
    ("DAYTONA_KEY", re.compile(r"\bdtn_(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("MODAL_TOKEN", re.compile(r"\b(?:ak|as)-(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{16,}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+(?=[A-Za-z0-9._~+/-]*[0-9])[A-Za-z0-9._~+/-]{20,}=*")),
)
_ENV_SECRET_RE = re.compile(
    r"\b(?:OPENAI|ANTHROPIC|OPENROUTER|NEBIUS|BASETEN|FIRECRAWL|TAVILY|DAYTONA|"
    r"WHITECIRCLE|MISTRAL|META|LLAMA|SUBQ|HF|HUGGINGFACE|MODAL|GITHUB|AWS)_[A-Z0-9_]*(?:KEY|TOKEN|SECRET)"
    r"\s*[:=]\s*[\"']?([A-Za-z0-9_\-./+|]{16,})[\"']?"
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


class RejectedInputError(ValueError):
    """Raised when inputs contain symlinks, unsupported suffixes, or invalid allowlist entries."""

    def __init__(self, rejected: list[dict[str, str]]):
        self.rejected = list(rejected)
        summary = ", ".join(f"{item['path']} ({item['reason']})" for item in self.rejected[:10])
        suffix = f" (+{len(self.rejected) - 10} more)" if len(self.rejected) > 10 else ""
        super().__init__(f"rejected {len(self.rejected)} unsafe/unsupported input(s): {summary}{suffix}")


class ResidualSecretError(RuntimeError):
    """Raised if a post-scrub export verification pass still detects any secret or hygiene finding."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__(
            f"post-scrub verification failed: {report['findings']} residual finding(s) "
            f"({report['by_type']}) across {len(report['files'])} file(s)"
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
    for m in _ENV_SECRET_RE.finditer(text):
        value = m.group(1)
        if (_HEX_DIGEST_RE.fullmatch(value) or value.startswith(("$", "{", "["))
                or value.lower() in {"none", "null", "true", "false", "placeholder"}
                or re.fullmatch(r"[a-z0-9_.\-/]+", value) or _entropy(value) < 3.2):
            continue
        spans.append((m.start(1), m.end(1), "ENV_SECRET"))
    for m in _ASSIGNMENT_RE.finditer(text):
        value = m.group(1)
        if (_HEX_DIGEST_RE.fullmatch(value) or value.startswith(("$", "{", "["))
                or value.lower() in {"none", "null"}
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


def _normalize_allowlist_entry(raw: str) -> str | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.startswith("#"):
        return None
    if cleaned.startswith("/") or "\\" in cleaned:
        raise RejectedInputError([{"path": cleaned, "reason": "unsafe_allowlist_path"}])
    norm = cleaned.removeprefix("./")
    parts = PurePosixPath(norm).parts
    if not parts or ".." in parts or "." in parts:
        raise RejectedInputError([{"path": cleaned, "reason": "unsafe_allowlist_path"}])
    return PurePosixPath(*parts).as_posix()


def load_allowlist(path: Path | None) -> tuple[str, ...] | None:
    if path is None:
        return None
    entries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = _normalize_allowlist_entry(line)
        if entry is not None:
            entries.append(entry)
    deduped = tuple(dict.fromkeys(entries))
    if not deduped:
        raise RejectedInputError([{"path": path.name, "reason": "empty_allowlist"}])
    return deduped


def _has_symlink_ancestor(root: Path, rel: Path) -> bool:
    cur = root
    if cur.is_symlink():
        return True
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _validate_candidate(path: Path, rel: Path, rejected: list[dict[str, str]]) -> bool:
    rel_posix = rel.as_posix()
    if path.is_symlink():
        rejected.append({"path": rel_posix, "reason": "symlink"})
        return False
    if not path.is_file():
        rejected.append({"path": rel_posix, "reason": "non_regular_file"})
        return False
    suffix = path.suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        rejected.append({"path": rel_posix, "reason": f"unsupported_suffix:{suffix or '<none>'}"})
        return False
    return True


def iter_files(
    paths: list[Path],
    *,
    allowlist: Collection[str] | None = None,
) -> tuple[list[tuple[Path, Path]], int]:
    """Return sorted (absolute file, relative name) pairs for scannable files; fail closed on any rejected object.

    Without `allowlist`: every entry under `paths` must be a regular non-symlink file with a suffix in
    `TEXT_SUFFIXES`. Any symlink (file, directory, or broken) or unsupported suffix raises `RejectedInputError`.
    With `allowlist`: ONLY explicitly allowlisted relative POSIX paths are resolved under `paths`, and every
    allowlisted entry must exist, have no symlink in its path, be a regular file, and have a suffix in `TEXT_SUFFIXES`.
    """
    files: list[tuple[Path, Path]] = []
    rejected: list[dict[str, str]] = []

    if allowlist is not None:
        normalized_allow: list[str] = []
        for raw in allowlist:
            entry = _normalize_allowlist_entry(raw)
            if entry is not None:
                normalized_allow.append(entry)
        normalized_allow = list(dict.fromkeys(normalized_allow))
        if not normalized_allow:
            raise RejectedInputError([{"path": "<allowlist>", "reason": "empty_allowlist"}])

        multi = len(paths) > 1
        root_map: dict[str, Path] = {}
        for root in paths:
            if root.is_symlink():
                rejected.append({"path": root.name, "reason": "symlink"})
            elif multi:
                root_map[root.name] = root

        for rel_posix in normalized_allow:
            rel_path = Path(*PurePosixPath(rel_posix).parts)
            if multi:
                top = rel_path.parts[0]
                if top not in root_map:
                    rejected.append({"path": rel_posix, "reason": "missing_allowlisted"})
                    continue
                root = root_map[top]
                sub_rel = Path(*rel_path.parts[1:]) if len(rel_path.parts) > 1 else Path()
                candidate = root if not sub_rel.parts else root / sub_rel
            else:
                root = paths[0]
                if root.is_file():
                    if rel_posix != root.name:
                        rejected.append({"path": rel_posix, "reason": "missing_allowlisted"})
                        continue
                    sub_rel = Path()
                    candidate = root
                else:
                    sub_rel = rel_path
                    candidate = root / sub_rel

            if _has_symlink_ancestor(root, sub_rel):
                rejected.append({"path": rel_posix, "reason": "symlink"})
                continue
            if not candidate.exists():
                rejected.append({"path": rel_posix, "reason": "missing_allowlisted"})
                continue
            if _validate_candidate(candidate, rel_path, rejected):
                files.append((candidate, rel_path))

        if rejected:
            raise RejectedInputError(sorted(rejected, key=lambda item: (item["path"], item["reason"])))
        return sorted(files, key=lambda item: item[1].as_posix()), 0

    for root in paths:
        if root.is_symlink():
            rejected.append({"path": root.name, "reason": "symlink"})
            continue
        if root.is_file():
            rel = Path(root.name)
            if _validate_candidate(root, rel, rejected):
                files.append((root, rel))
            continue
        if not root.is_dir():
            rejected.append({"path": root.name, "reason": "non_regular_file"})
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            dirnames.sort()
            filenames.sort()
            keep_dirs: list[str] = []
            for dname in dirnames:
                dpath = current / dname
                rel = dpath.relative_to(root)
                if len(paths) > 1:
                    rel = Path(root.name) / rel
                if dpath.is_symlink():
                    rejected.append({"path": rel.as_posix(), "reason": "symlink"})
                else:
                    keep_dirs.append(dname)
            dirnames[:] = keep_dirs
            for fname in filenames:
                fpath = current / fname
                rel = fpath.relative_to(root)
                if len(paths) > 1:
                    rel = Path(root.name) / rel
                if _validate_candidate(fpath, rel, rejected):
                    files.append((fpath, rel))

    if rejected:
        raise RejectedInputError(sorted(rejected, key=lambda item: (item["path"], item["reason"])))
    return sorted(files, key=lambda item: item[1].as_posix()), 0


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_private_terms(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return ()
    return tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def check(
    paths: list[Path],
    *,
    private_terms: tuple[str, ...] = (),
    allowlist: Collection[str] | None = None,
) -> dict:
    files, skipped = iter_files(paths, allowlist=allowlist)
    report_files = []
    totals: Counter = Counter()
    for path, rel in files:
        findings = scan_text(_read(path), private_terms=private_terms)
        if findings:
            counts = Counter(f.type for f in findings)
            totals.update(counts)
            report_files.append({"file": rel.as_posix(), "counts": dict(sorted(counts.items())),
                                 "lines": sorted({f.line for f in findings})[:50]})
    return {"schema": SCHEMA_VERSION, "allowlist_mode": allowlist is not None,
            "scanned_files": len(files), "skipped_files": skipped,
            "findings": sum(totals.values()), "by_type": dict(sorted(totals.items())), "files": report_files}


def verify_clean_export(out_dir: Path, *, private_terms: tuple[str, ...] = ()) -> dict:
    """Fail-closed post-scrub audit of the exact exported directory (no symlinks, no bad suffixes, zero findings)."""
    report = check([out_dir], private_terms=private_terms)
    if report["findings"] > 0:
        raise ResidualSecretError(report)
    return report


def scrub_to(
    paths: list[Path],
    out_dir: Path,
    *,
    private_terms: tuple[str, ...] = (),
    allowlist: Collection[str] | None = None,
) -> dict:
    files, skipped = iter_files(paths, allowlist=allowlist)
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
    manifest = {
        "schema": SCHEMA_VERSION,
        "allowlist_mode": allowlist is not None,
        "files": entries,
        "skipped_files": skipped,
        "redactions": dict(sorted(totals.items())),
        "total_redactions": sum(totals.values()),
        "post_scrub_clean": True,
        "post_scrub_findings": 0,
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verify_clean_export(out_dir, private_terms=private_terms)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="files or directories to scan")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="exit 1 on any finding, 2 on rejected input; write nothing")
    mode.add_argument("--scrub-to", type=Path, help="write redacted copies, SCRUB_MANIFEST.json, and verify clean export")
    parser.add_argument("--allowlist-file", type=Path,
                        help="newline-delimited relative POSIX file paths permitted for export/scan")
    parser.add_argument("--private-terms-file", type=Path, help="literal private strings to redact, one per line")
    parser.add_argument("--report-json", type=Path, help="with --check-only, also write the (value-free) report")
    args = parser.parse_args(argv)

    for path in args.paths:
        if not path.is_symlink() and not path.exists():
            print(f"missing input: {path.name}", file=sys.stderr)
            return 2
    terms = load_private_terms(args.private_terms_file)
    try:
        allowlist = load_allowlist(args.allowlist_file)
    except RejectedInputError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2

    if args.check_only:
        try:
            report = check(args.paths, private_terms=terms, allowlist=allowlist)
        except RejectedInputError as exc:
            if args.report_json is not None:
                args.report_json.parent.mkdir(parents=True, exist_ok=True)
                args.report_json.write_text(json.dumps({
                    "schema": SCHEMA_VERSION,
                    "status": "rejected",
                    "rejected_files": exc.rejected,
                }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"REJECTED: {exc}", file=sys.stderr)
            return 2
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
        if path.is_symlink():
            continue
        root = path.resolve()
        if root.is_dir() and (out_dir == root or root in out_dir.parents):
            print("--scrub-to must be outside every input directory", file=sys.stderr)
            return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest = scrub_to(args.paths, out_dir, private_terms=terms, allowlist=allowlist)
    except RejectedInputError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    except ResidualSecretError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"scrubbed {len(manifest['files'])} file(s), {manifest['total_redactions']} redaction(s) "
          f"{manifest['redactions']}; verified clean; manifest {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
