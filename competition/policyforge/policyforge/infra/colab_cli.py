"""Dual-account Google Colab CLI (`colab-ultra` / `colab-pro`) GPU orchestrator.

Wraps the official ``google-colab-cli`` wrappers with:
- Strict GPU allowlist enforcement (prevents Colab CLI's silent A100 fallback)
- Exclusive per-invocation ``--config`` session paths under ``private/colab/sessions/`` (mode 0700)
- Mandatory finite positive limits, conservative CU-rate caps, live CU balance checks,
  ``control/ctl.py budget preflight``, and automatic settlement on every outcome
- Minimal allowlisted child environment and secret-safe ``--env-key`` transfer with
  pre-serialization scrubbing of all non-empty secrets (including JSON-escaped forms)
- Single validated monotonic deadline across allocation/upload/exec/download steps
- Signal-shielded, exception-retrying VM teardown with assignment-identity verification
- Attributable billable CU accounting, SHA-256 download receipts, and repo-relative paths
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ALLOWED_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "H100", "A100"})
SINGLE_SHAPE_GPUS: frozenset[str] = frozenset({"L4", "G4", "H100"})
REQUIRED_ACCOUNTS: tuple[str, ...] = ("ultra", "pro")
OPTIONAL_ACCOUNTS: tuple[str, ...] = ("ultra2", "pro2", "pro3")
ALLOWED_ACCOUNTS: tuple[str, ...] = (*REQUIRED_ACCOUNTS, *OPTIONAL_ACCOUNTS)
ALLOWED_BUDGET_PROVIDERS: frozenset[str] = frozenset(
    {"colab_ultra", "colab_ultra2", "colab_pro", "colab_pro2", "colab_pro3", "colab"}
)

# Conservative worst-case CU/hr upper bounds enforced before allocation.
# If live telemetry reports a higher rate during execution, the deadline tightens dynamically.
CONSERVATIVE_CU_PER_HR: dict[str, float] = {
    "T4": 2.0,
    "L4": 3.5,
    "A100": 13.0,
    "G4": 15.0,
    "H100": 22.0,
}

# Reserved billable teardown headroom (3 x 30s stop retries) included in CU cap & dynamic clamps.
STOP_HEADROOM_SEC: float = 90.0

# Minimal allowlist inherited by child subprocesses (never inherit arbitrary API keys).
CHILD_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TERM",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "COLAB_CLI_REQUEST_TIMEOUT",
    "COLAB_CLI_ASSIGN_RETRIES",
)

REQUIRED_ADC_SCOPES: frozenset[str] = frozenset(
    {
        "openid",
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/colaboratory",
        "https://www.googleapis.com/auth/userinfo.email",
    }
)

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bak-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bya29\.[A-Za-z0-9._-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{16,}\b"),
)
_USER_HOME_PREFIX_RE = re.compile(r"/(?:Users|home)/[^/\s'\"]+")
_ADC_PATH_RE = re.compile(r"(?:[^\s'\":]*/)?(?:private/colab/[^\s'\":]*|[A-Za-z0-9._-]+-adc\.json)")

_TRUSTED_RECEIPT_FIELDS: frozenset[str] = frozenset(
    {
        "dry_run",
        "status",
        "returncode",
        "account",
        "gpu",
        "high_mem",
        "session_name",
        "run_id",
        "budget_provider",
        "timeout_sec",
        "effective_timeout_sec",
        "max_cu",
        "conservative_cu_per_hr",
        "projected_max_cu",
        "elapsed_sec",
        "billable_elapsed_sec",
        "started_at",
        "finished_at",
        "config_path",
        "out_dir",
        "script",
        "env_keys",
        "cu_balance_before",
        "cu_rate_per_hr",
        "cu_active_during_probe",
        "cu_balance_after",
        "cu_active_after_stop",
        "cu_consumed",
        "cu_estimated_from_rate",
        "cu_conservative_upper_bound",
        "cu_for_settlement",
        "cu_accounting_source",
        "reconcile_required",
        "cleanup_verified",
        "teardown_verified",
        "budget_record_cmd",
        "planned_commands",
    }
)

_PROBE_SCRIPT = r"""
import json, platform, shutil, subprocess

def _run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return p.stdout.strip()
    except Exception as exc:
        return f"<error: {exc}>"

info = {
    "nvidia_smi": _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader",
    ]),
    "lscpu": _run(["lscpu"]),
    "free_h": _run(["free", "-h"]),
    "df_h_content": _run(["df", "-h", "/content"]),
    "python_version": platform.python_version(),
    "torch_version": None,
    "torch_cuda_version": None,
    "cuda_available": False,
    "torch_device_name": None,
    "torch_compute_capability": None,
    "torch_total_memory_bytes": None,
}

parts = [x.strip() for x in info["nvidia_smi"].splitlines()[0].split(",")] if info["nvidia_smi"] else []
if len(parts) >= 4:
    info["gpu_name"] = parts[0]
    try:
        info["vram_mib"] = int(parts[1].split()[0])
    except Exception:
        info["vram_mib"] = None
    info["compute_cap"] = parts[2]
    info["driver_version"] = parts[3]

try:
    import torch
    info["torch_version"] = getattr(torch, "__version__", None)
    info["torch_cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        info["torch_device_name"] = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        info["torch_compute_capability"] = f"{cap[0]}.{cap[1]}"
        info["torch_total_memory_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
except Exception as exc:
    info["torch_error"] = str(exc)

print("PF_PROBE_JSON_START")
print(json.dumps(info, sort_keys=True))
print("PF_PROBE_JSON_END")
""".strip()


class ColabCliError(RuntimeError):
    """Raised when a Colab CLI operation fails."""


class InsufficientBalanceError(ColabCliError):
    """Raised when live account CU balance cannot cover --max-cu."""


class BudgetCapExceededError(ColabCliError):
    """Raised when worst-case conservative CU spend for --timeout exceeds --max-cu."""


class JobInterruptedError(ColabCliError):
    """Raised when SIGINT/SIGTERM interrupts an active Colab job."""


@dataclass(frozen=True)
class UsageInfo:
    account: str
    balance_cu: float | None
    usage_rate_per_hr: float | None
    active_assignments: int | None
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "account": self.account,
            "balance_cu": self.balance_cu,
            "usage_rate_per_hr": self.usage_rate_per_hr,
            "active_assignments": self.active_assignments,
        }


class SecretScrubber:
    """Redacts all non-empty forwarded secrets (including JSON-escaped forms) and token patterns."""

    def __init__(self, secrets_to_scrub: Sequence[str] = ()) -> None:
        all_forms: set[str] = set()
        long_forms: set[str] = set()
        for raw in secrets_to_scrub:
            if not raw:
                continue
            variants = {raw}
            escaped_ascii = json.dumps(raw)[1:-1]
            escaped_utf8 = json.dumps(raw, ensure_ascii=False)[1:-1]
            if escaped_ascii:
                variants.add(escaped_ascii)
            if escaped_utf8:
                variants.add(escaped_utf8)
            all_forms.update(variants)
            if len(raw) >= 4:
                long_forms.update(variants)
        self._all_literals = sorted(all_forms, key=len, reverse=True)
        self._long_literals = sorted(long_forms, key=len, reverse=True)

    def scrub(self, text: str) -> str:
        """Scrub ALL non-empty secrets (including <4 chars and JSON-escaped forms) + token patterns."""
        if not text:
            return text
        out = text
        for literal in self._all_literals:
            out = out.replace(literal, "[REDACTED]")
        for pattern in _TOKEN_PATTERNS:
            out = pattern.sub("[REDACTED]", out)
        return out

    def scrub_serialized(self, text: str) -> str:
        """Defense-in-depth post-serialization scrub (safe for JSON syntax and short enum tokens)."""
        if not text:
            return text
        out = text
        for literal in self._long_literals:
            out = out.replace(literal, "[REDACTED]")
        for pattern in _TOKEN_PATTERNS:
            out = pattern.sub("[REDACTED]", out)
        out = _USER_HOME_PREFIX_RE.sub("<home>", out)
        return out

    def scrub_value(self, value: Any) -> Any:
        """Recursively scrub untrusted structured values BEFORE JSON serialization."""
        if isinstance(value, str):
            return _USER_HOME_PREFIX_RE.sub("<home>", self.scrub(value))
        if isinstance(value, list):
            return [self.scrub_value(v) for v in value]
        if isinstance(value, tuple):
            return [self.scrub_value(v) for v in value]
        if isinstance(value, dict):
            return {k: self.scrub_value(v) for k, v in value.items()}
        return value

    def scrub_receipt_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Scrub all untrusted receipt fields pre-serialization while preserving structural enums."""
        cleaned: dict[str, Any] = {}
        for key, value in payload.items():
            if key in _TRUSTED_RECEIPT_FIELDS:
                cleaned[key] = self._scrub_trusted(value)
            elif key == "settlement" and isinstance(value, dict):
                cleaned[key] = {
                    sk: (self.scrub_value(sv) if sk in {"output", "error"} else self._scrub_trusted(sv))
                    for sk, sv in value.items()
                }
            elif key == "downloads" and isinstance(value, list):
                cleaned[key] = [
                    {
                        dk: (self.scrub_value(dv) if dk == "error" else self._scrub_trusted(dv))
                        for dk, dv in item.items()
                    }
                    if isinstance(item, dict)
                    else self.scrub_value(item)
                    for item in value
                ]
            else:
                cleaned[key] = self.scrub_value(value)
        return cleaned

    def _scrub_trusted(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.scrub_serialized(value)
        if isinstance(value, list):
            return [self._scrub_trusted(v) for v in value]
        if isinstance(value, dict):
            return {k: self._scrub_trusted(v) for k, v in value.items()}
        return value


def sanitize_diagnostic(
    text: str,
    scrubber: SecretScrubber | None = None,
    *,
    max_len: int = 240,
    redact_adc_paths: bool = True,
) -> str:
    """Sanitize error or diagnostic text before persisting or printing to stderr."""
    active_scrubber = scrubber if scrubber is not None else SecretScrubber()
    out = active_scrubber.scrub(text or "")
    out = _USER_HOME_PREFIX_RE.sub("<home>", out)
    if redact_adc_paths:
        out = _ADC_PATH_RE.sub("<redacted-adc-path>", out)
    out = " ".join(out.split())
    if len(out) > max_len:
        out = out[:max_len] + "..."
    return out


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _build_child_env(
    *,
    extra: Mapping[str, str] | None = None,
    source_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a minimal allowlisted environment for child subprocesses."""
    base = os.environ if source_env is None else source_env
    child_env: dict[str, str] = {}
    for key in CHILD_ENV_ALLOWLIST:
        val = base.get(key)
        if val is not None:
            child_env[key] = val
    child_env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "180")
    if extra:
        for key, val in extra.items():
            child_env[key] = str(val)
    return child_env


def _git_common_root(repo_root: Path) -> Path | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            env=_build_child_env(),
            check=False,
            timeout=5,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    common = Path(proc.stdout.strip())
    if not common.is_absolute():
        common = (repo_root / common).resolve()
    else:
        common = common.resolve()
    return common.parent if common.name == ".git" else common


def find_private_colab_dir(repo_root: Path | None = None) -> Path:
    """Locate ``private/colab`` dynamically relative to repo root or git common root."""
    root = (repo_root or default_repo_root()).resolve()
    local_dir = root / "private" / "colab"
    if local_dir.is_dir():
        return local_dir
    common_root = _git_common_root(root)
    if common_root is not None:
        common_dir = common_root / "private" / "colab"
        if common_dir.is_dir():
            return common_dir
    return local_dir


def resolve_binary(name: str) -> Path:
    """Resolve a CLI executable via PATH or ``~/.local/bin`` dynamically."""
    found = shutil.which(name)
    if found:
        return Path(found)
    candidate = Path.home() / ".local" / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    raise ColabCliError(f"Required binary not found on PATH or ~/.local/bin: {name}")


def resolve_wrapper(account: str) -> Path:
    acct = validate_account(account)
    return resolve_binary(f"colab-{acct}")


def validate_account(account: str) -> str:
    acct = account.strip().lower()
    if acct not in ALLOWED_ACCOUNTS:
        raise ValueError(f"Unsupported Colab account {account!r}; expected one of {ALLOWED_ACCOUNTS}")
    return acct


def validate_gpu(gpu: str) -> str:
    normalized = gpu.strip().upper()
    if normalized not in ALLOWED_GPUS:
        allowed = ", ".join(sorted(ALLOWED_GPUS))
        raise ValueError(
            f"Unsupported GPU {gpu!r}; allowed values are: {allowed} "
            "(refusing to pass unknown GPU to avoid Colab CLI's silent A100 fallback)"
        )
    return normalized


def validate_positive_finite(value: float | int, name: str) -> float:
    """Validate that a numeric parameter is finite and strictly positive (rejects bool/NaN/inf/<=0)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be a finite positive number (> 0), got {value!r}")
    return num


def validate_budget_provider(provider: str, *, account: str | None = None) -> str:
    """Restrict budget provider strictly to Colab providers (and matching account when specified)."""
    norm = provider.strip()
    if norm not in ALLOWED_BUDGET_PROVIDERS:
        allowed = ", ".join(sorted(ALLOWED_BUDGET_PROVIDERS))
        raise ValueError(f"Unsupported budget provider {provider!r}; allowed values are: {allowed}")
    if account is not None:
        acct = validate_account(account)
        allowed_for_acct = {f"colab_{acct}", "colab"}
        if norm not in allowed_for_acct:
            raise ValueError(
                f"Budget provider {norm!r} does not match account {acct!r}; "
                f"expected 'colab_{acct}' or 'colab'"
            )
    return norm


def enforce_conservative_cu_cap(
    gpu: str,
    timeout_sec: float,
    max_cu: float,
    *,
    stop_headroom_sec: float = STOP_HEADROOM_SEC,
) -> tuple[float, float]:
    """Enforce worst-case conservative GPU CU/hr cap including billable teardown headroom.

    Returns ``(conservative_rate_per_hr, projected_max_cu)``.
    Raises ``BudgetCapExceededError`` if ``(timeout_sec + stop_headroom_sec) * conservative_rate / 3600 > max_cu``.
    """
    gpu_norm = validate_gpu(gpu)
    t_sec = validate_positive_finite(timeout_sec, "--timeout")
    cu_cap = validate_positive_finite(max_cu, "--max-cu")
    headroom = max(0.0, float(stop_headroom_sec))
    conservative_rate = CONSERVATIVE_CU_PER_HR[gpu_norm]
    projected_max_cu = ((t_sec + headroom) * conservative_rate) / 3600.0
    if projected_max_cu > cu_cap + 1e-9:
        max_allowed_sec = max(0, int(math.floor((cu_cap / conservative_rate) * 3600.0 - headroom)))
        raise BudgetCapExceededError(
            f"Projected worst-case spend for {gpu_norm} over {t_sec:.0f}s (+{headroom:.0f}s stop headroom) "
            f"at conservative rate {conservative_rate:.2f} CU/hr is {projected_max_cu:.4f} CU > --max-cu {cu_cap:.4f} CU "
            f"(lower --timeout to <= {max_allowed_sec}s or raise --max-cu)"
        )
    return conservative_rate, round(projected_max_cu, 4)


def sanitize_job_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip())
    cleaned = re.sub(r"\.{2,}", "-", cleaned)
    cleaned = cleaned.strip("-._")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned:
        raise ValueError(f"Invalid job name {name!r}: empty after sanitization")
    return cleaned[:64]


def make_session_id(account: str, name: str) -> str:
    """Generate a unique per-invocation session ID: ``{account}-{sanitized_name}-{timestamp}-{uuid8}``."""
    acct = validate_account(account)
    sanitized = sanitize_job_name(name)
    label = sanitized[:32].rstrip("-._") or "job"
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    return f"{acct}-{label}-{stamp}-{suffix}"


def allocate_exclusive_config_path(
    account: str,
    job_name: str,
    *,
    repo_root: Path | None = None,
    private_colab_dir: Path | None = None,
    dry_run: bool = False,
) -> tuple[str, Path]:
    """Allocate an exclusive per-invocation session ID and config path under ``private/colab/sessions/``.

    Creates an exclusive mode-``0700`` per-invocation directory plus an ``O_CREAT | O_EXCL``
    lock file so concurrent runs or probes with identical labels launched in the same second
    can never collide or overwrite each other's session state.
    """
    base = private_colab_dir if private_colab_dir is not None else find_private_colab_dir(repo_root)
    sessions_dir = base / "sessions"
    if dry_run:
        session_id = make_session_id(account, job_name)
        return session_id, sessions_dir / session_id / f"{session_id}.json"

    sessions_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(sessions_dir, 0o700)
    except OSError:
        pass

    for _ in range(8):
        session_id = make_session_id(account, job_name)
        session_dir = sessions_dir / session_id
        try:
            os.mkdir(session_dir, 0o700)
        except FileExistsError:
            continue
        try:
            os.chmod(session_dir, 0o700)
        except OSError:
            pass
        lock_path = session_dir / ".exclusive.lock"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        except FileExistsError:
            continue
        return session_id, session_dir / f"{session_id}.json"

    raise ColabCliError(f"Failed to allocate exclusive session config path for {account}/{job_name!r}")


def job_config_path(
    job_name: str,
    *,
    account: str = "ultra",
    repo_root: Path | None = None,
    private_colab_dir: Path | None = None,
) -> Path:
    """Return an exclusive per-invocation session config path under ``private/colab/sessions/`` (mode 0700)."""
    _, cfg_path = allocate_exclusive_config_path(
        account,
        job_name,
        repo_root=repo_root,
        private_colab_dir=private_colab_dir,
    )
    return cfg_path


def sanitize_path_for_receipt(
    path: Path | str,
    *,
    repo_root: Path | None = None,
    alt_root: Path | None = None,
) -> str:
    """Convert paths to repo-relative POSIX strings with zero local home-dir leakage."""
    root = (repo_root or default_repo_root()).resolve()
    p = Path(path)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()

    candidates: list[Path] = [root]
    if alt_root is not None:
        candidates.append(alt_root.resolve())
    else:
        common = _git_common_root(root)
        if common is not None and common != root:
            candidates.append(common)

    for base in candidates:
        try:
            rel = resolved.relative_to(base).as_posix()
            if not _USER_HOME_PREFIX_RE.search(rel):
                return rel
        except ValueError:
            continue

    raw = p.as_posix()
    scrubbed = _USER_HOME_PREFIX_RE.sub("<home>", raw)
    return scrubbed


def _run_subprocess(
    cmd: Sequence[str],
    *,
    timeout: float | None = None,
    input: str | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    child_env = _build_child_env() if env is None else dict(env)
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout,
        input=input,
        cwd=str(cwd) if cwd is not None else None,
        env=child_env,
        check=False,
    )


def _colab_cmd(wrapper: Path, subcommand: Sequence[str], *, config_path: Path | None = None) -> list[str]:
    cmd = [str(wrapper)]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    cmd.extend(subcommand)
    return cmd


def _remaining_or_timeout(deadline: float, step: str, timeout_sec: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise subprocess.TimeoutExpired(cmd=step, timeout=timeout_sec)
    return remaining


def parse_usage_output(account: str, output: str) -> UsageInfo:
    acct = validate_account(account)
    balance_match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", output, re.IGNORECASE)
    rate_match = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", output, re.IGNORECASE)
    active_match = re.search(r"Active assignments:\s*(\d+)", output, re.IGNORECASE)
    return UsageInfo(
        account=acct,
        balance_cu=float(balance_match.group(1)) if balance_match else None,
        usage_rate_per_hr=float(rate_match.group(1)) if rate_match else None,
        active_assignments=int(active_match.group(1)) if active_match else None,
        raw=output.strip(),
    )


def parse_sessions_output(output: str) -> list[dict[str, str]]:
    text = output.strip()
    if not text or "No active sessions found" in text:
        return []
    entries: list[dict[str, str]] = []
    bracket_re = re.compile(r"^\[([^\]]+)\]\s+(\S+)(?:\s*\|\s*(.*))?$")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("[colab]", "╭", "╰", "├", "─", "━", "═")):
            continue
        bm = bracket_re.match(line)
        if bm:
            name, endpoint, meta = bm.group(1).strip(), bm.group(2).strip(), (bm.group(3) or "").strip()
            status = ""
            hardware = ""
            for part in [p.strip() for p in meta.split("|") if p.strip()]:
                if part.lower().startswith("status:"):
                    status = part.split(":", 1)[1].strip()
                elif part.lower().startswith("hardware:"):
                    hardware = part.split(":", 1)[1].strip()
            entries.append(
                {
                    "name": name,
                    "endpoint": endpoint,
                    "hardware": hardware,
                    "status": status,
                    "raw": line,
                }
            )
            continue
        if line.startswith("│") and line.endswith("│"):
            cols = [c.strip() for c in line.strip("│").split("│")]
        else:
            cols = line.split()
        if not cols:
            continue
        lower_first = cols[0].lower()
        if lower_first in {"session", "name", "id", "endpoint"}:
            continue
        entries.append(
            {
                "name": cols[0],
                "endpoint": cols[1] if len(cols) > 1 else "",
                "status": cols[2] if len(cols) > 2 else "",
                "raw": line,
            }
        )
    return entries


def parse_whoami_output(account: str, output: str) -> dict[str, Any]:
    acct = validate_account(account)
    provider = re.search(r"Auth provider:\s*(\S+)", output)
    email = re.search(r"Email:\s*(\S+)", output)
    expires = re.search(r"Expires in:\s*(.+)", output)
    scopes = [line.strip()[2:].strip() for line in output.splitlines() if line.strip().startswith("- ")]
    missing_scopes = sorted(REQUIRED_ADC_SCOPES - set(scopes))
    raw_provider = provider.group(1) if provider else None
    raw_email = email.group(1) if email else None
    raw_expires = expires.group(1).strip() if expires else None
    return {
        "account": acct,
        "auth_provider": sanitize_diagnostic(raw_provider, max_len=64) if raw_provider else None,
        "email": sanitize_diagnostic(raw_email, max_len=128) if raw_email else None,
        "expires_in": sanitize_diagnostic(raw_expires, max_len=64) if raw_expires else None,
        "scope_count": len(scopes),
        "has_required_scopes": len(missing_scopes) == 0,
        "missing_scopes": missing_scopes,
    }


def query_usage(
    account: str,
    *,
    config_path: Path | None = None,
    timeout: float = 30.0,
    scrubber: SecretScrubber | None = None,
) -> UsageInfo:
    wrapper = resolve_wrapper(account)
    proc = _run_subprocess(
        _colab_cmd(wrapper, ["usage"], config_path=config_path),
        timeout=timeout,
        env=_build_child_env(),
    )
    if proc.returncode != 0:
        detail = sanitize_diagnostic(proc.stderr or proc.stdout, scrubber=scrubber)
        raise ColabCliError(f"colab-{account} usage failed (rc={proc.returncode}): {detail}")
    return parse_usage_output(account, proc.stdout)


def query_sessions(
    account: str,
    *,
    config_path: Path | None = None,
    timeout: float = 30.0,
    scrubber: SecretScrubber | None = None,
) -> list[dict[str, str]]:
    wrapper = resolve_wrapper(account)
    proc = _run_subprocess(
        _colab_cmd(wrapper, ["sessions"], config_path=config_path),
        timeout=timeout,
        env=_build_child_env(),
    )
    if proc.returncode != 0:
        detail = sanitize_diagnostic(proc.stderr or proc.stdout, scrubber=scrubber)
        raise ColabCliError(f"colab-{account} sessions failed (rc={proc.returncode}): {detail}")
    return parse_sessions_output(proc.stdout)


def configured_accounts(*, repo_root: Path | None = None) -> tuple[str, ...]:
    """Return required accounts plus any optional accounts whose local ADC credential file is present."""
    priv_dir = find_private_colab_dir(repo_root)
    active: list[str] = list(REQUIRED_ACCOUNTS)
    for acct in OPTIONAL_ACCOUNTS:
        if (priv_dir / f"{acct}-adc.json").exists():
            active.append(acct)
    return tuple(active)


def query_status(accounts: Sequence[str] | None = None) -> dict[str, Any]:
    """Query usage and active sessions across configured Colab accounts."""
    target_accounts = configured_accounts() if accounts is None else tuple(accounts)
    account_reports: dict[str, Any] = {}
    any_active = False
    any_error = False

    for acct in target_accounts:
        norm = validate_account(acct)
        try:
            usage = query_usage(norm)
            sessions = query_sessions(norm)
            is_active = bool(
                (usage.active_assignments is not None and usage.active_assignments > 0)
                or (usage.usage_rate_per_hr is not None and usage.usage_rate_per_hr > 0.0)
                or len(sessions) > 0
            )
            if is_active:
                any_active = True
            account_reports[norm] = {
                **usage.to_dict(),
                "sessions": sessions,
                "active": is_active,
                "ok": True,
            }
        except Exception as exc:
            any_error = True
            account_reports[norm] = {
                "account": norm,
                "ok": False,
                "active": False,
                "error": sanitize_diagnostic(str(exc)),
            }

    return {
        "checked_at": utc_now_iso(),
        "any_active": any_active,
        "any_error": any_error,
        "accounts": account_reports,
    }


def stop_all_sessions(account: str = "all", *, verify_retries: int = 3) -> dict[str, Any]:
    """Stop all active sessions on a specific account or all configured accounts and verify 0 active assignments."""
    targets = list(configured_accounts()) if account == "all" else [validate_account(account)]
    results: dict[str, Any] = {}
    all_clean = True

    for acct in targets:
        wrapper = resolve_wrapper(acct)
        stop_rc: int | None = None
        notes: list[str] = []
        usage: UsageInfo | None = None
        sessions: list[dict[str, str]] = []
        clean = False
        for attempt in range(max(1, verify_retries)):
            try:
                stop_proc = _run_subprocess(
                    _colab_cmd(wrapper, ["stop", "--all"]),
                    timeout=30.0,
                    env=_build_child_env(),
                )
                stop_rc = stop_proc.returncode
                if stop_proc.returncode != 0:
                    notes.append(f"attempt {attempt + 1}: stop --all exited rc={stop_proc.returncode}")
            except subprocess.TimeoutExpired:
                notes.append(f"attempt {attempt + 1}: stop --all timed out")
            except Exception as exc:
                notes.append(f"attempt {attempt + 1}: stop --all raised {type(exc).__name__}")

            try:
                usage = query_usage(acct, timeout=15.0)
                sessions = query_sessions(acct, timeout=15.0)
                if (
                    usage.active_assignments == 0
                    and (usage.usage_rate_per_hr is None or usage.usage_rate_per_hr == 0.0)
                    and len(sessions) == 0
                ):
                    clean = True
                    break
            except Exception as exc:
                notes.append(f"attempt {attempt + 1}: verification raised {type(exc).__name__}")
            if attempt + 1 < verify_retries:
                time.sleep(2.0)

        if not clean:
            all_clean = False
        results[acct] = {
            "stop_returncode": stop_rc,
            "verified_clean": clean,
            "usage": usage.to_dict() if usage else None,
            "sessions": sessions,
            "notes": notes,
        }

    return {
        "checked_at": utc_now_iso(),
        "all_clean": all_clean,
        "accounts": results,
    }


def setup_check(*, repo_root: Path | None = None) -> dict[str, Any]:
    """Verify CLI binaries, 0600 ADC file permissions (never reading contents or emitting ADC paths), and whoami."""
    root = (repo_root or default_repo_root()).resolve()
    priv_dir = find_private_colab_dir(root)
    active_accounts = configured_accounts(repo_root=root)

    binaries: dict[str, Any] = {}
    all_ok = True
    for name in ("colab", *(f"colab-{acct}" for acct in active_accounts)):
        try:
            resolve_binary(name)
            binaries[name] = {"found": True}
        except ColabCliError as exc:
            all_ok = False
            binaries[name] = {"found": False, "error": sanitize_diagnostic(str(exc))}

    adc_files: dict[str, Any] = {}
    for acct in active_accounts:
        adc_path = priv_dir / f"{acct}-adc.json"
        if not adc_path.exists():
            all_ok = False
            adc_files[acct] = {
                "account": acct,
                "present": False,
                "mode_octal": None,
                "mode_ok": False,
            }
        else:
            mode = stat.S_IMODE(adc_path.stat().st_mode)
            mode_ok = mode == 0o600
            if not mode_ok:
                all_ok = False
            adc_files[acct] = {
                "account": acct,
                "present": True,
                "mode_octal": f"0o{mode:03o}",
                "mode_ok": mode_ok,
            }

    whoami_info: dict[str, Any] = {}
    for acct in active_accounts:
        try:
            wrapper = resolve_wrapper(acct)
            proc = _run_subprocess(_colab_cmd(wrapper, ["whoami"]), timeout=30.0, env=_build_child_env())
            if proc.returncode != 0:
                all_ok = False
                whoami_info[acct] = {
                    "account": acct,
                    "ok": False,
                    "error": sanitize_diagnostic(proc.stderr or proc.stdout),
                }
            else:
                parsed = parse_whoami_output(acct, proc.stdout)
                parsed["ok"] = bool(parsed["email"] and parsed["has_required_scopes"])
                if not parsed["ok"]:
                    all_ok = False
                whoami_info[acct] = parsed
        except Exception as exc:
            all_ok = False
            whoami_info[acct] = {
                "account": acct,
                "ok": False,
                "error": sanitize_diagnostic(str(exc)),
            }

    return {
        "checked_at": utc_now_iso(),
        "ok": all_ok,
        "binaries": binaries,
        "adc_files": adc_files,
        "whoami": whoami_info,
    }


def resolve_budget_provider(account: str, *, repo_root: Path | None = None, override: str | None = None) -> str:
    """Resolve the ``ctl.py`` budget provider name for any supported Colab account (ultra/ultra2/pro/pro2/pro3).

    Restricts provider selection strictly to ``ALLOWED_BUDGET_PROVIDERS``.
    Prefers ``colab_<account>`` when registered in ``control/budget.json``
    (or when no ``budget.json`` exists, e.g. in isolated tests), and falls back to the
    unified ``colab`` provider only when ``control/budget.json`` lacks the split key.
    """
    acct = validate_account(account)
    if override is not None:
        return validate_budget_provider(override, account=acct)
    preferred = f"colab_{acct}"
    root = (repo_root or default_repo_root()).resolve()
    budget_file = root / "control" / "budget.json"
    if budget_file.is_file():
        try:
            data = json.loads(budget_file.read_text(encoding="utf-8"))
            providers = data.get("providers", {})
            if preferred in providers:
                return preferred
            if "colab" in providers:
                return "colab"
        except Exception:
            pass
    return preferred


def _run_budget_preflight(
    *,
    run_id: str,
    provider: str,
    gpu: str,
    timeout_sec: float,
    max_cu: float,
    repo_root: Path,
    scrubber: SecretScrubber | None = None,
) -> str:
    validate_budget_provider(provider)
    t_sec = validate_positive_finite(timeout_sec, "--timeout")
    cu_cap = validate_positive_finite(max_cu, "--max-cu")
    ctl_path = repo_root / "control" / "ctl.py"
    hours = round(t_sec / 3600.0, 4)
    cmd = [
        sys.executable,
        str(ctl_path),
        "budget",
        "preflight",
        "--run",
        run_id,
        "--provider",
        provider,
        "--gpu",
        gpu,
        "--hours",
        f"{hours:.4f}",
        "--amount",
        f"{cu_cap:.4f}",
    ]
    proc = _run_subprocess(cmd, timeout=30.0, cwd=repo_root, env=_build_child_env())
    if proc.returncode != 0:
        detail = sanitize_diagnostic(proc.stderr or proc.stdout, scrubber=scrubber)
        raise ColabCliError(f"Budget preflight refused ({provider}, run={run_id}): {detail}")
    return sanitize_diagnostic(proc.stdout, scrubber=scrubber, max_len=400)


def _run_budget_record(
    *,
    run_id: str,
    provider: str,
    amount_cu: float,
    note: str,
    repo_root: Path,
    scrubber: SecretScrubber | None = None,
) -> str:
    validate_budget_provider(provider)
    if isinstance(amount_cu, bool) or not math.isfinite(float(amount_cu)) or float(amount_cu) < 0.0:
        raise ValueError(f"Invalid settlement amount: {amount_cu!r}")
    ctl_path = repo_root / "control" / "ctl.py"
    cmd = [
        sys.executable,
        str(ctl_path),
        "budget",
        "record",
        "--run",
        run_id,
        "--provider",
        provider,
        "--amount",
        f"{float(amount_cu):.4f}",
        "--note",
        sanitize_diagnostic(note, scrubber=scrubber, max_len=160),
    ]
    proc = _run_subprocess(cmd, timeout=30.0, cwd=repo_root, env=_build_child_env())
    if proc.returncode != 0:
        detail = sanitize_diagnostic(proc.stderr or proc.stdout, scrubber=scrubber)
        raise ColabCliError(f"Budget record failed ({provider}, run={run_id}): {detail}")
    return sanitize_diagnostic(proc.stdout, scrubber=scrubber, max_len=400)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _inject_env_keys(
    *,
    wrapper: Path,
    config_path: Path,
    session_name: str,
    env_values: dict[str, str],
    deadline: float,
    timeout_sec: float,
) -> None:
    """Transfer secret env vars via a mode-0600 temp file + upload + remote load & unlink."""
    if not env_values:
        return
    remote_tmp = f"/tmp/.pf_env_{secrets.token_hex(8)}.json"
    fd, local_tmp_str = tempfile.mkstemp(prefix="pf-colab-env-", suffix=".json")
    local_tmp = Path(local_tmp_str)
    try:
        os.chmod(local_tmp, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(env_values, fh)
        rem_upload = _remaining_or_timeout(deadline, "env_upload", timeout_sec)
        up = _run_subprocess(
            _colab_cmd(wrapper, ["upload", "-s", session_name, str(local_tmp), remote_tmp], config_path=config_path),
            timeout=min(rem_upload, 60.0),
            env=_build_child_env(),
        )
        if up.returncode != 0:
            raise ColabCliError(f"Failed to upload env payload (rc={up.returncode})")
    finally:
        try:
            local_tmp.unlink(missing_ok=True)
        except OSError:
            pass

    rem_exec = _remaining_or_timeout(deadline, "env_exec", timeout_sec)
    remote_exec_timeout = max(1, int(min(rem_exec, 30.0)))
    loader_code = (
        "import json, os\n"
        f"_p = {remote_tmp!r}\n"
        "try:\n"
        "    with open(_p, 'r', encoding='utf-8') as _f:\n"
        "        os.environ.update(json.load(_f))\n"
        "finally:\n"
        "    if os.path.exists(_p):\n"
        "        os.remove(_p)\n"
    )
    ex = _run_subprocess(
        _colab_cmd(wrapper, ["exec", "-s", session_name, "--timeout", str(remote_exec_timeout)], config_path=config_path),
        input=loader_code,
        timeout=min(rem_exec, 60.0),
        env=_build_child_env(),
    )
    if ex.returncode != 0:
        raise ColabCliError(f"Failed to load env payload into remote kernel (rc={ex.returncode})")


def _extract_endpoint_from_new_output(output: str) -> str | None:
    match = re.search(r"\b((?:gpu-[a-z0-9-]+-s-|m-s-)[A-Za-z0-9_-]+)\b", output or "")
    return match.group(1) if match else None


def _matches_pre_session(session: Mapping[str, str], pre_sessions: Sequence[Mapping[str, str]]) -> bool:
    name = (session.get("name") or "").strip()
    endpoint = (session.get("endpoint") or "").strip()
    for prior in pre_sessions:
        p_name = (prior.get("name") or "").strip()
        p_ep = (prior.get("endpoint") or "").strip()
        if endpoint and p_ep and endpoint == p_ep:
            return True
        if name and p_name and name == p_name and (not endpoint or not p_ep or endpoint == p_ep):
            return True
    return False


def _teardown_session(
    *,
    wrapper: Path,
    config_path: Path,
    session_name: str,
    account: str,
    pre_sessions: Sequence[Mapping[str, str]] | None = None,
    created_endpoint: str | None = None,
    alloc_succeeded: bool = True,
    retries: int = 3,
    stop_timeout: float = 30.0,
    verify_timeout: float = 15.0,
    scrubber: SecretScrubber | None = None,
) -> tuple[bool, list[str], float | None]:
    """Stop the session with exception-safe retries and assignment-identity verification.

    Returns ``(verified, notes, stop_ok_mono)`` where ``stop_ok_mono`` records the monotonic
    timestamp when ``stop`` succeeded (before post-stop verification polling).
    """
    notes: list[str] = []
    verified = False
    stop_ok_mono: float | None = None
    for attempt in range(1, max(1, retries) + 1):
        stop_rc: int | None = None
        try:
            stop_proc = _run_subprocess(
                _colab_cmd(wrapper, ["stop", "-s", session_name], config_path=config_path),
                timeout=stop_timeout,
                env=_build_child_env(),
            )
            stop_rc = stop_proc.returncode
            if stop_proc.returncode == 0:
                stop_ok_mono = time.monotonic()
            else:
                notes.append(f"attempt {attempt}: stop exited rc={stop_proc.returncode}")
        except subprocess.TimeoutExpired:
            notes.append(f"attempt {attempt}: stop timed out after {stop_timeout:.1f}s")
        except Exception as exc:
            notes.append(f"attempt {attempt}: stop raised {type(exc).__name__}")

        try:
            sessions = query_sessions(account, config_path=config_path, timeout=verify_timeout, scrubber=scrubber)
            our_name_present = any((s.get("name") or "").strip() == session_name for s in sessions)
            our_endpoint_present = bool(
                created_endpoint and any((s.get("endpoint") or "").strip() == created_endpoint for s in sessions)
            )
            if pre_sessions is None:
                # Without a pre-allocation snapshot, any remaining session has ambiguous ownership.
                unexpected_sessions = list(sessions)
            else:
                unexpected_sessions = [s for s in sessions if not _matches_pre_session(s, pre_sessions)]

            if our_name_present or our_endpoint_present:
                notes.append(f"attempt {attempt}: session {session_name} still present after stop")
            elif unexpected_sessions:
                names = [s.get("name") or s.get("endpoint") or "<unknown>" for s in unexpected_sessions]
                notes.append(
                    f"attempt {attempt}: unexpected active session(s) not present before allocation: "
                    f"{', '.join(names)}"
                )
            else:
                # Our session and endpoint are gone, and no unexpected sessions exist.
                if stop_rc == 0 or len(sessions) == 0 or (not alloc_succeeded and pre_sessions is not None):
                    verified = True
                    break
                notes.append(
                    f"attempt {attempt}: stop did not succeed (rc={stop_rc}) while pre-existing sessions remain"
                )
        except Exception as exc:
            notes.append(f"attempt {attempt}: sessions verification failed ({type(exc).__name__})")

        if attempt < retries:
            time.sleep(2.0)
    return verified, notes, stop_ok_mono


def _verify_post_stop_usage(
    *,
    teardown_verified: bool,
    teardown_notes: list[str],
    before_usage: UsageInfo | None,
    after_usage: UsageInfo | None,
    pre_sessions: Sequence[Mapping[str, str]] | None,
) -> bool:
    """Revoke verification if post-stop usage telemetry still reports unexpected active assignments."""
    if not teardown_verified or after_usage is None:
        return teardown_verified

    pre_active = before_usage.active_assignments if (before_usage and before_usage.active_assignments is not None) else (
        len(pre_sessions) if pre_sessions is not None else None
    )
    after_active = after_usage.active_assignments
    after_rate = after_usage.usage_rate_per_hr

    if pre_active == 0:
        if (after_active is not None and after_active > 0) or (after_rate is not None and after_rate > 0.0):
            teardown_notes.append(
                f"post-stop usage still reports active_assignments={after_active}, "
                f"usage_rate_per_hr={after_rate} (was 0 before allocation)"
            )
            return False
    elif pre_active is not None and after_active is not None and after_active > pre_active:
        teardown_notes.append(
            f"post-stop usage reports active_assignments={after_active} > pre-allocation {pre_active}"
        )
        return False

    return teardown_verified


def _compute_cu_accounting(
    *,
    before: UsageInfo | None,
    after: UsageInfo | None,
    running: UsageInfo | None,
    billable_elapsed_sec: float,
    conservative_rate_per_hr: float,
    max_cu: float,
    vm_allocated: bool,
    alloc_succeeded: bool,
    cleanup_verified: bool,
    pre_sessions: Sequence[Mapping[str, str]] | None,
) -> dict[str, Any]:
    """Compute attributable CU accounting, explicit source, and safe settlement amount."""
    if not vm_allocated:
        return {
            "cu_consumed": 0.0,
            "cu_estimated_from_rate": 0.0,
            "cu_conservative_upper_bound": 0.0,
            "cu_for_settlement": 0.0,
            "cu_accounting_source": "no_allocation",
            "reconcile_required": False,
        }

    balance_delta: float | None = None
    if before and after and before.balance_cu is not None and after.balance_cu is not None:
        balance_delta = round(max(0.0, before.balance_cu - after.balance_cu), 4)

    rate_estimate: float | None = None
    if running and running.usage_rate_per_hr is not None and running.usage_rate_per_hr > 0.0:
        rate_estimate = round(max(0.0, running.usage_rate_per_hr * billable_elapsed_sec / 3600.0), 4)

    # Conservative upper bound for billable runtime (never 0.0 when an allocation occurred and telemetry is missing)
    elapsed_upper = (conservative_rate_per_hr * max(0.0, billable_elapsed_sec)) / 3600.0
    if not cleanup_verified:
        conservative_upper = round(max_cu, 4)
    else:
        min_nonzero_floor = min(max_cu, max((conservative_rate_per_hr * 1.0) / 3600.0, 0.0001))
        conservative_upper = round(min(max_cu, max(elapsed_upper, min_nonzero_floor)), 4)

    pre_active = bool((before and (before.active_assignments or 0) > 0) or (pre_sessions and len(pre_sessions) > 0))
    during_multi = bool(running and running.active_assignments is not None and running.active_assignments > 1)
    after_active = bool(after and (after.active_assignments or 0) > 0)
    concurrent_activity = pre_active or during_multi or after_active

    if concurrent_activity:
        return {
            "cu_consumed": balance_delta,
            "cu_estimated_from_rate": rate_estimate,
            "cu_conservative_upper_bound": conservative_upper,
            "cu_for_settlement": conservative_upper,
            "cu_accounting_source": "concurrent_account_reconcile_required",
            "reconcile_required": True,
        }

    if balance_delta is not None and balance_delta > 0.0:
        reconcile = not cleanup_verified
        settlement_cu = round(max(balance_delta, conservative_upper), 4) if reconcile else balance_delta
        return {
            "cu_consumed": balance_delta,
            "cu_estimated_from_rate": rate_estimate,
            "cu_conservative_upper_bound": conservative_upper,
            "cu_for_settlement": settlement_cu,
            "cu_accounting_source": "observed_balance_delta",
            "reconcile_required": reconcile,
        }

    if rate_estimate is not None and rate_estimate > 0.0:
        reconcile = not cleanup_verified
        settlement_cu = round(max(rate_estimate, conservative_upper), 4) if reconcile else rate_estimate
        return {
            "cu_consumed": balance_delta,
            "cu_estimated_from_rate": rate_estimate,
            "cu_conservative_upper_bound": conservative_upper,
            "cu_for_settlement": settlement_cu,
            "cu_accounting_source": "rate_estimate",
            "reconcile_required": reconcile,
        }

    # If allocation definitively failed before creating a VM AND before/after balances agree at 0.0 delta AND cleanup verified:
    if (not alloc_succeeded) and cleanup_verified and balance_delta == 0.0:
        return {
            "cu_consumed": 0.0,
            "cu_estimated_from_rate": rate_estimate,
            "cu_conservative_upper_bound": 0.0,
            "cu_for_settlement": 0.0,
            "cu_accounting_source": "observed_balance_delta",
            "reconcile_required": False,
        }

    # Both balance delta and live rate are unavailable/uninformative for a live or uncertain allocation:
    # NEVER silently report 0.0 — flag reconcile_required and settle conservative upper bound.
    return {
        "cu_consumed": balance_delta,
        "cu_estimated_from_rate": rate_estimate,
        "cu_conservative_upper_bound": conservative_upper,
        "cu_for_settlement": conservative_upper,
        "cu_accounting_source": "unknown_reconcile_required",
        "reconcile_required": True,
    }


def _install_signal_handlers() -> dict[int, Any]:
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous: dict[int, Any] = {}

    def _handler(signum: int, _frame: Any) -> None:
        sig_name = signal.Signals(signum).name
        raise JobInterruptedError(f"Interrupted by {sig_name}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.getsignal(sig)
        signal.signal(sig, _handler)
    return previous


def _shield_signals() -> list[int]:
    """Defer SIGINT/SIGTERM without raising while uninterruptible teardown/settlement runs."""
    deferred: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        return deferred

    def _defer(signum: int, _frame: Any) -> None:
        deferred.append(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _defer)
    return deferred


def _restore_signal_handlers(previous: dict[int, Any]) -> None:
    if not previous or threading.current_thread() is not threading.main_thread():
        return
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def _settle_budget(
    *,
    preflight_reserved: bool,
    auto_settle: bool,
    run_id: str,
    provider: str,
    amount_cu: float,
    accounting_source: str,
    reconcile_required: bool,
    status: str,
    repo_root: Path,
    scrubber: SecretScrubber,
    record_runner: Callable[..., str] | None = None,
) -> tuple[str, dict[str, Any]]:
    note = f"status={status};source={accounting_source};reconcile={reconcile_required}"
    record_cmd = (
        f"python3 control/ctl.py budget record --run {run_id} "
        f"--provider {provider} --amount {amount_cu:.4f} --note {note}"
    )
    settlement: dict[str, Any] = {
        "attempted": False,
        "settled": False,
        "auto_settle": bool(auto_settle),
        "run_id": run_id,
        "provider": provider,
        "amount_cu": round(float(amount_cu), 4),
        "accounting_source": accounting_source,
        "reconcile_required": bool(reconcile_required),
        "command": record_cmd,
        "output": None,
        "error": None,
    }
    if preflight_reserved and auto_settle:
        settlement["attempted"] = True
        try:
            if record_runner is not None:
                out = record_runner(
                    run_id=run_id,
                    provider=provider,
                    amount_cu=amount_cu,
                    note=note,
                    repo_root=repo_root,
                )
            else:
                out = _run_budget_record(
                    run_id=run_id,
                    provider=provider,
                    amount_cu=amount_cu,
                    note=note,
                    repo_root=repo_root,
                    scrubber=scrubber,
                )
            settlement["settled"] = True
            settlement["output"] = sanitize_diagnostic(str(out or ""), scrubber=scrubber, max_len=400)
        except Exception as exc:
            settlement["settled"] = False
            settlement["error"] = sanitize_diagnostic(str(exc), scrubber=scrubber, max_len=300)
    return record_cmd, settlement


def _scrub_receipt_in_memory(payload: dict[str, Any], scrubber: SecretScrubber) -> dict[str, Any]:
    scrubbed_payload = scrubber.scrub_receipt_payload(payload)
    raw_json = json.dumps(scrubbed_payload, indent=2, sort_keys=False) + "\n"
    cleaned_json = scrubber.scrub_serialized(raw_json)
    return json.loads(cleaned_json)


def _write_receipt(out_dir: Path, filename: str, payload: dict[str, Any], scrubber: SecretScrubber) -> tuple[Path, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / filename
    scrubbed_payload = scrubber.scrub_receipt_payload(payload)
    raw_json = json.dumps(scrubbed_payload, indent=2, sort_keys=False) + "\n"
    cleaned_json = scrubber.scrub_serialized(raw_json)
    receipt_path.write_text(cleaned_json, encoding="utf-8")
    return receipt_path, json.loads(cleaned_json)


def run_job(
    *,
    account: str,
    gpu: str,
    name: str,
    timeout_sec: int | float,
    max_cu: float,
    high_mem: bool = False,
    script: Path | None = None,
    cmd: str | None = None,
    script_args: Sequence[str] = (),
    uploads: Sequence[tuple[Path, str]] = (),
    downloads: Sequence[tuple[str, Path]] = (),
    env_keys: Sequence[str] = (),
    out_dir: Path | None = None,
    dry_run: bool = False,
    auto_settle: bool = True,
    budget_provider: str | None = None,
    repo_root: Path | None = None,
    preflight_runner: Callable[..., str] | None = None,
    record_runner: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Provision a Colab GPU VM, execute a script or command, download artifacts, and stop the VM."""
    acct = validate_account(account)
    gpu_norm = validate_gpu(gpu)
    timeout_val = validate_positive_finite(timeout_sec, "--timeout")
    max_cu_val = validate_positive_finite(max_cu, "--max-cu")
    sanitize_job_name(name)

    if (script is None) == (cmd is None):
        raise ValueError("Provide exactly one of --script or --cmd")
    if script is not None and not Path(script).is_file():
        raise FileNotFoundError(f"Script not found: {script}")

    for local_src, remote_dst in uploads:
        if not Path(local_src).is_file():
            raise FileNotFoundError(f"Upload source file not found: {local_src}")
        if not remote_dst.strip():
            raise ValueError("Upload remote path must not be empty")

    env_values: dict[str, str] = {}
    for key in env_keys:
        if key not in os.environ:
            raise ValueError(f"Required --env-key {key!r} is not set in local environment")
        env_values[key] = os.environ[key]

    scrubber = SecretScrubber(list(env_values.values()))
    root = (repo_root or default_repo_root()).resolve()
    provider = resolve_budget_provider(acct, repo_root=root, override=budget_provider)

    # Fail fast before balance check, preflight, or VM allocation if conservative worst-case spend > max_cu
    conservative_rate, projected_max_cu = enforce_conservative_cu_cap(gpu_norm, timeout_val, max_cu_val)

    session_name, cfg_path = allocate_exclusive_config_path(acct, name, repo_root=root, dry_run=dry_run)
    resolved_out_dir = (out_dir if out_dir is not None else root / "runs" / f"colab-{session_name}").resolve()
    run_id = f"colab-{session_name}"
    effective_high_mem = bool(high_mem and gpu_norm not in SINGLE_SHAPE_GPUS)

    if dry_run:
        wrapper_display = f"colab-{acct}"
        rel_cfg = sanitize_path_for_receipt(cfg_path, repo_root=root)
        new_cmd = [wrapper_display, "--config", rel_cfg, "new", "-s", session_name, "--gpu", gpu_norm]
        if effective_high_mem:
            new_cmd.append("--high-mem")
        receipt: dict[str, Any] = {
            "dry_run": True,
            "status": "dry_run",
            "account": acct,
            "gpu": gpu_norm,
            "high_mem": high_mem,
            "session_name": session_name,
            "run_id": run_id,
            "budget_provider": provider,
            "timeout_sec": timeout_val,
            "effective_timeout_sec": timeout_val,
            "max_cu": max_cu_val,
            "conservative_cu_per_hr": conservative_rate,
            "projected_max_cu": projected_max_cu,
            "config_path": rel_cfg,
            "out_dir": sanitize_path_for_receipt(resolved_out_dir, repo_root=root),
            "env_keys": list(env_keys),
            "planned_commands": {
                "new": new_cmd,
                "stop": [wrapper_display, "--config", rel_cfg, "stop", "-s", session_name],
            },
            "budget_record_cmd": f"python3 control/ctl.py budget record --run {run_id} --provider {provider} --amount <ACTUAL_CU>",
            "settlement": {
                "attempted": False,
                "settled": False,
                "auto_settle": bool(auto_settle),
                "run_id": run_id,
                "provider": provider,
                "amount_cu": None,
                "accounting_source": "dry_run",
                "reconcile_required": False,
                "command": f"python3 control/ctl.py budget record --run {run_id} --provider {provider} --amount <ACTUAL_CU>",
                "output": None,
                "error": None,
            },
            "started_at": utc_now_iso(),
        }
        return _scrub_receipt_in_memory(receipt, scrubber)

    wrapper = resolve_wrapper(acct)

    # 1. Check live CU balance before preflight or VM allocation
    before_usage = query_usage(acct, config_path=cfg_path, timeout=min(30.0, timeout_val), scrubber=scrubber)
    if before_usage.balance_cu is not None and before_usage.balance_cu < max_cu_val:
        raise InsufficientBalanceError(
            f"Insufficient CU balance on colab-{acct}: {before_usage.balance_cu:.2f} CU < --max-cu {max_cu_val:.2f} CU"
        )

    # 2. Mandatory budget preflight (cannot be skipped on non-dry-run invocations)
    if preflight_runner is not None:
        preflight_output = sanitize_diagnostic(
            str(
                preflight_runner(
                    run_id=run_id,
                    provider=provider,
                    gpu=gpu_norm,
                    timeout_sec=timeout_val,
                    max_cu=max_cu_val,
                    repo_root=root,
                )
                or ""
            ),
            scrubber=scrubber,
            max_len=400,
        )
    else:
        preflight_output = _run_budget_preflight(
            run_id=run_id,
            provider=provider,
            gpu=gpu_norm,
            timeout_sec=timeout_val,
            max_cu=max_cu_val,
            repo_root=root,
            scrubber=scrubber,
        )
    preflight_reserved = True

    started_at = utc_now_iso()
    alloc_t0 = time.monotonic()
    deadline = alloc_t0 + timeout_val
    effective_timeout_sec = timeout_val
    stop_done_mono: float | None = None

    pre_sessions: list[dict[str, str]] | None = None
    created_endpoint: str | None = None
    running_usage: UsageInfo | None = None
    after_usage: UsageInfo | None = None
    vm_allocated = False
    alloc_succeeded = False
    cleanup_verified = True
    teardown_verified = True
    teardown_notes: list[str] = []
    download_records: list[dict[str, Any]] = []
    pending_hashes: list[tuple[dict[str, Any], Path]] = []
    exec_stdout = ""
    exec_stderr = ""
    exec_rc: int | None = None
    status = "error"
    error_message: str | None = None

    prev_signals = _install_signal_handlers()
    try:
        # Snapshot pre-existing active sessions before allocation to preserve concurrent jobs
        try:
            pre_sessions = query_sessions(acct, config_path=cfg_path, timeout=min(30.0, timeout_val), scrubber=scrubber)
        except Exception:
            pre_sessions = None

        # Start billable runtime clock and single monotonic deadline right at allocation
        alloc_t0 = time.monotonic()
        deadline = alloc_t0 + timeout_val

        new_args = ["new", "-s", session_name, "--gpu", gpu_norm]
        if effective_high_mem:
            new_args.append("--high-mem")
        vm_allocated = True
        rem_new = _remaining_or_timeout(deadline, "new", timeout_val)
        new_proc = _run_subprocess(
            _colab_cmd(wrapper, new_args, config_path=cfg_path),
            timeout=min(180.0, rem_new),
            env=_build_child_env(),
        )
        if new_proc.returncode != 0:
            detail = sanitize_diagnostic(new_proc.stderr or new_proc.stdout, scrubber=scrubber)
            raise ColabCliError(f"colab-{acct} new failed (rc={new_proc.returncode}): {detail}")
        alloc_succeeded = True
        created_endpoint = _extract_endpoint_from_new_output(new_proc.stdout)

        # Capture live rate while running (strictly within remaining monotonic deadline)
        rem_usage = deadline - time.monotonic()
        if rem_usage > 0.0:
            try:
                running_usage = query_usage(
                    acct,
                    config_path=cfg_path,
                    timeout=min(30.0, rem_usage),
                    scrubber=scrubber,
                )
            except Exception:
                running_usage = None

        # Dynamically tighten deadline if live observed rate exceeds conservative worst-case bound
        if running_usage and running_usage.usage_rate_per_hr is not None and running_usage.usage_rate_per_hr > conservative_rate:
            effective_rate = max(conservative_rate, running_usage.usage_rate_per_hr)
            budget_window = max(0.0, (max_cu_val / effective_rate) * 3600.0 - STOP_HEADROOM_SEC)
            budget_deadline = alloc_t0 + budget_window
            if budget_deadline < deadline:
                deadline = budget_deadline
                effective_timeout_sec = round(budget_window, 2)

        # Uploads
        for local_src, remote_dst in uploads:
            remaining = _remaining_or_timeout(deadline, "upload", timeout_val)
            up_proc = _run_subprocess(
                _colab_cmd(wrapper, ["upload", "-s", session_name, str(local_src), remote_dst], config_path=cfg_path),
                timeout=remaining,
                env=_build_child_env(),
            )
            if up_proc.returncode != 0:
                detail = sanitize_diagnostic(up_proc.stderr or up_proc.stdout, scrubber=scrubber)
                raise ColabCliError(f"Upload {local_src.name} -> {remote_dst} failed (rc={up_proc.returncode}): {detail}")

        # Inject env keys safely (via temp file + upload + remote load & unlink, sharing monotonic deadline)
        if env_values:
            _inject_env_keys(
                wrapper=wrapper,
                config_path=cfg_path,
                session_name=session_name,
                env_values=env_values,
                deadline=deadline,
                timeout_sec=timeout_val,
            )

        # Build remote execution payload
        if script is not None:
            rem_script_up = _remaining_or_timeout(deadline, "upload_script", timeout_val)
            remote_script = f"/tmp/pf_script_{session_name}.py"
            up_script = _run_subprocess(
                _colab_cmd(wrapper, ["upload", "-s", session_name, str(script), remote_script], config_path=cfg_path),
                timeout=min(rem_script_up, 60.0),
                env=_build_child_env(),
            )
            if up_script.returncode != 0:
                detail = sanitize_diagnostic(up_script.stderr or up_script.stdout, scrubber=scrubber)
                raise ColabCliError(f"Failed to upload script (rc={up_script.returncode}): {detail}")
            exec_code = (
                "import subprocess, sys\n"
                f"_cmd = [sys.executable, '-u', {remote_script!r}] + {list(script_args)!r}\n"
                "_p = subprocess.Popen(_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "assert _p.stdout is not None\n"
                "for _line in _p.stdout:\n"
                "    sys.stdout.write(_line)\n"
                "    sys.stdout.flush()\n"
                "_rc = _p.wait()\n"
                "print(f'__PF_EXIT_CODE__={_rc}')\n"
                "if _rc != 0:\n"
                "    raise RuntimeError(f'Remote script exited with code {_rc}')\n"
            )
        else:
            exec_code = (
                "import subprocess, sys\n"
                f"_p = subprocess.Popen(['bash', '-lc', {cmd!r}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "assert _p.stdout is not None\n"
                "for _line in _p.stdout:\n"
                "    sys.stdout.write(_line)\n"
                "    sys.stdout.flush()\n"
                "_rc = _p.wait()\n"
                "print(f'__PF_EXIT_CODE__={_rc}')\n"
                "if _rc != 0:\n"
                "    raise RuntimeError(f'Remote command exited with code {_rc}')\n"
            )

        rem_exec = _remaining_or_timeout(deadline, "exec", timeout_val)
        exec_proc = _run_subprocess(
            _colab_cmd(wrapper, ["exec", "-s", session_name, "--timeout", "0"], config_path=cfg_path),
            input=exec_code,
            timeout=rem_exec,
            env=_build_child_env(),
        )
        raw_exec_stdout = exec_proc.stdout or ""
        marker = re.search(r"__PF_EXIT_CODE__=(\d+)", raw_exec_stdout)
        exec_rc = int(marker.group(1)) if marker else exec_proc.returncode
        if exec_proc.returncode != 0 and exec_rc == 0:
            exec_rc = exec_proc.returncode
        exec_stdout = scrubber.scrub(raw_exec_stdout)
        exec_stderr = scrubber.scrub(exec_proc.stderr)

        # Refresh live rate before stopping if earlier check read 0.00/hr and time remains
        if running_usage is None or (running_usage.usage_rate_per_hr or 0.0) == 0.0:
            rem_rate = deadline - time.monotonic()
            if rem_rate > 0.0:
                try:
                    running_usage = query_usage(
                        acct,
                        config_path=cfg_path,
                        timeout=min(30.0, rem_rate),
                        scrubber=scrubber,
                    )
                except Exception:
                    pass

        # Download requested artifacts BEFORE stopping VM (strictly within remaining monotonic deadline).
        # Defer local SHA-256 hashing until after VM teardown so zero GPU CU burns while hashing locally.
        pending_hashes: list[tuple[dict[str, Any], Path]] = []
        for remote_src, local_dst in downloads:
            rem_dl = _remaining_or_timeout(deadline, "download", timeout_val)
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            dl_proc = _run_subprocess(
                _colab_cmd(wrapper, ["download", "-s", session_name, remote_src, str(local_dst)], config_path=cfg_path),
                timeout=min(180.0, rem_dl),
                env=_build_child_env(),
            )
            if dl_proc.returncode == 0 and local_dst.is_file():
                rec: dict[str, Any] = {
                    "remote": remote_src,
                    "local": sanitize_path_for_receipt(local_dst, repo_root=root),
                    "bytes": local_dst.stat().st_size,
                    "sha256": None,
                    "ok": True,
                }
                download_records.append(rec)
                pending_hashes.append((rec, local_dst))
            else:
                download_records.append(
                    {
                        "remote": remote_src,
                        "local": sanitize_path_for_receipt(local_dst, repo_root=root),
                        "ok": False,
                        "error": sanitize_diagnostic(dl_proc.stderr or dl_proc.stdout, scrubber=scrubber),
                    }
                )

        any_download_failed = any(not rec.get("ok") for rec in download_records)
        if exec_rc != 0:
            status = "failed"
        elif any_download_failed:
            status = "download_failed"
            exec_rc = 1
            failed_remotes = [rec["remote"] for rec in download_records if not rec.get("ok")]
            error_message = f"Requested download(s) failed: {', '.join(failed_remotes)}"
        else:
            status = "ok"
    except subprocess.TimeoutExpired:
        status = "timeout"
        exec_rc = 124
        error_message = f"Hard wall-clock timeout ({effective_timeout_sec}s) exceeded"
    except JobInterruptedError as exc:
        status = "interrupted"
        exec_rc = 130
        error_message = sanitize_diagnostic(str(exc), scrubber=scrubber)
    except Exception as exc:
        status = "error"
        error_message = sanitize_diagnostic(str(exc), scrubber=scrubber)
        raise
    finally:
        # Keep SIGINT/SIGTERM shielded across teardown, verification, settlement, and receipt write
        _shield_signals()
        try:
            if vm_allocated:
                teardown_verified, teardown_notes, stop_ok_mono = _teardown_session(
                    wrapper=wrapper,
                    config_path=cfg_path,
                    session_name=session_name,
                    account=acct,
                    pre_sessions=pre_sessions,
                    created_endpoint=created_endpoint,
                    alloc_succeeded=alloc_succeeded,
                    scrubber=scrubber,
                )
                stop_done_mono = time.monotonic()
                try:
                    after_usage = query_usage(acct, config_path=cfg_path, timeout=15.0, scrubber=scrubber)
                except Exception:
                    after_usage = None

                teardown_verified = _verify_post_stop_usage(
                    teardown_verified=teardown_verified,
                    teardown_notes=teardown_notes,
                    before_usage=before_usage,
                    after_usage=after_usage,
                    pre_sessions=pre_sessions,
                )
                cleanup_verified = teardown_verified
                if not cleanup_verified:
                    status = "cleanup_unverified"
                    if exec_rc is None or exec_rc == 0:
                        exec_rc = 1
                    if not error_message:
                        error_message = "Teardown verification failed; assignment cleanup could not be confirmed"
            else:
                stop_ok_mono = alloc_t0
                stop_done_mono = alloc_t0
                cleanup_verified = True
                teardown_verified = True

            # Hash downloaded artifacts offline AFTER VM teardown (zero idle GPU burn)
            for rec, local_dst in pending_hashes:
                if local_dst.is_file():
                    rec["sha256"] = _sha256_file(local_dst)

            billable_end_mono = stop_ok_mono if (cleanup_verified and stop_ok_mono is not None) else stop_done_mono
            billable_elapsed_sec = round(max(0.0, (billable_end_mono - alloc_t0)), 2) if vm_allocated else 0.0
            accounting = _compute_cu_accounting(
                before=before_usage,
                after=after_usage,
                running=running_usage,
                billable_elapsed_sec=billable_elapsed_sec,
                conservative_rate_per_hr=conservative_rate,
                max_cu=max_cu_val,
                vm_allocated=vm_allocated,
                alloc_succeeded=alloc_succeeded,
                cleanup_verified=cleanup_verified,
                pre_sessions=pre_sessions,
            )

            budget_record_cmd, settlement = _settle_budget(
                preflight_reserved=preflight_reserved,
                auto_settle=auto_settle,
                run_id=run_id,
                provider=provider,
                amount_cu=accounting["cu_for_settlement"],
                accounting_source=accounting["cu_accounting_source"],
                reconcile_required=accounting["reconcile_required"],
                status=status,
                repo_root=root,
                scrubber=scrubber,
                record_runner=record_runner,
            )
            if preflight_reserved and auto_settle and not settlement.get("settled"):
                if status == "ok":
                    status = "settlement_failed"
                if exec_rc is None or exec_rc == 0:
                    exec_rc = 1
                if not error_message:
                    error_message = f"Budget settlement failed: {settlement.get('error') or 'unknown error'}"

            receipt_payload: dict[str, Any] = {
                "dry_run": False,
                "status": status,
                "returncode": exec_rc,
                "error": error_message,
                "account": acct,
                "gpu": gpu_norm,
                "high_mem": high_mem,
                "session_name": session_name,
                "run_id": run_id,
                "budget_provider": provider,
                "preflight_output": preflight_output,
                "timeout_sec": timeout_val,
                "effective_timeout_sec": effective_timeout_sec,
                "max_cu": max_cu_val,
                "conservative_cu_per_hr": conservative_rate,
                "projected_max_cu": projected_max_cu,
                "elapsed_sec": billable_elapsed_sec,
                "billable_elapsed_sec": billable_elapsed_sec,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "config_path": sanitize_path_for_receipt(cfg_path, repo_root=root),
                "out_dir": sanitize_path_for_receipt(resolved_out_dir, repo_root=root),
                "script": sanitize_path_for_receipt(script, repo_root=root) if script is not None else None,
                "env_keys": list(env_keys),
                "cu_balance_before": before_usage.balance_cu if before_usage else None,
                "cu_rate_per_hr": running_usage.usage_rate_per_hr if running_usage else None,
                "cu_balance_after": after_usage.balance_cu if after_usage else None,
                "cu_consumed": accounting["cu_consumed"],
                "cu_estimated_from_rate": accounting["cu_estimated_from_rate"],
                "cu_conservative_upper_bound": accounting["cu_conservative_upper_bound"],
                "cu_for_settlement": accounting["cu_for_settlement"],
                "cu_accounting_source": accounting["cu_accounting_source"],
                "reconcile_required": accounting["reconcile_required"],
                "cleanup_verified": cleanup_verified,
                "teardown_verified": teardown_verified,
                "teardown_notes": teardown_notes,
                "downloads": download_records,
                "budget_record_cmd": budget_record_cmd,
                "settlement": settlement,
                "stdout_tail": exec_stdout[-4000:],
                "stderr_tail": exec_stderr[-2000:],
            }
            _, receipt_payload = _write_receipt(resolved_out_dir, "colab_receipt.json", receipt_payload, scrubber)
        finally:
            _restore_signal_handlers(prev_signals)

    return receipt_payload


def probe_hardware(
    *,
    account: str,
    gpu: str,
    high_mem: bool = False,
    timeout_sec: int | float = 90,
    max_cu: float = 0.75,
    auto_settle: bool = True,
    budget_provider: str | None = None,
    out_dir: Path | None = None,
    repo_root: Path | None = None,
    preflight_runner: Callable[..., str] | None = None,
    record_runner: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Allocate a Colab VM briefly, inspect GPU/CPU/RAM/PyTorch + live CU/hr rate, and stop immediately."""
    acct = validate_account(account)
    gpu_norm = validate_gpu(gpu)
    timeout_val = validate_positive_finite(timeout_sec, "--timeout")
    max_cu_val = validate_positive_finite(max_cu, "--max-cu")
    root = (repo_root or default_repo_root()).resolve()
    provider = resolve_budget_provider(acct, repo_root=root, override=budget_provider)

    # Enforce conservative CU-rate cap before balance check, preflight, or VM allocation
    conservative_rate, projected_max_cu = enforce_conservative_cu_cap(gpu_norm, timeout_val, max_cu_val)

    session_name, cfg_path = allocate_exclusive_config_path(acct, f"probe-{gpu_norm.lower()}", repo_root=root)
    resolved_out_dir = (out_dir if out_dir is not None else root / "runs" / session_name).resolve()
    run_id = f"colab-{session_name}"
    scrubber = SecretScrubber()
    wrapper = resolve_wrapper(acct)

    # 1. Check live CU balance before preflight or VM allocation
    before_usage = query_usage(acct, config_path=cfg_path, timeout=min(30.0, timeout_val), scrubber=scrubber)
    if before_usage.balance_cu is not None and before_usage.balance_cu < max_cu_val:
        raise InsufficientBalanceError(
            f"Insufficient CU balance on colab-{acct}: {before_usage.balance_cu:.2f} CU < --max-cu {max_cu_val:.2f} CU"
        )

    # 2. Mandatory budget preflight
    if preflight_runner is not None:
        preflight_output = sanitize_diagnostic(
            str(
                preflight_runner(
                    run_id=run_id,
                    provider=provider,
                    gpu=gpu_norm,
                    timeout_sec=timeout_val,
                    max_cu=max_cu_val,
                    repo_root=root,
                )
                or ""
            ),
            scrubber=scrubber,
            max_len=400,
        )
    else:
        preflight_output = _run_budget_preflight(
            run_id=run_id,
            provider=provider,
            gpu=gpu_norm,
            timeout_sec=timeout_val,
            max_cu=max_cu_val,
            repo_root=root,
            scrubber=scrubber,
        )
    preflight_reserved = True

    started_at = utc_now_iso()
    alloc_t0 = time.monotonic()
    deadline = alloc_t0 + timeout_val
    effective_timeout_sec = timeout_val
    stop_done_mono: float | None = None

    pre_sessions: list[dict[str, str]] | None = None
    created_endpoint: str | None = None
    running_usage: UsageInfo | None = None
    after_usage: UsageInfo | None = None
    hardware: dict[str, Any] = {}
    vm_allocated = False
    alloc_succeeded = False
    cleanup_verified = True
    teardown_verified = True
    teardown_notes: list[str] = []
    status = "error"
    error_message: str | None = None
    raw_stdout = ""
    raw_stderr = ""
    effective_high_mem = bool(high_mem and gpu_norm not in SINGLE_SHAPE_GPUS)
    probe_env = _build_child_env()

    prev_signals = _install_signal_handlers()
    try:
        try:
            pre_sessions = query_sessions(acct, config_path=cfg_path, timeout=min(30.0, timeout_val), scrubber=scrubber)
        except Exception:
            pre_sessions = None

        alloc_t0 = time.monotonic()
        deadline = alloc_t0 + timeout_val

        new_args = ["new", "-s", session_name, "--gpu", gpu_norm]
        if effective_high_mem:
            new_args.append("--high-mem")
        vm_allocated = True
        rem_new = _remaining_or_timeout(deadline, "new", timeout_val)
        new_proc = _run_subprocess(
            _colab_cmd(wrapper, new_args, config_path=cfg_path),
            timeout=rem_new,
            env=probe_env,
        )
        if new_proc.returncode != 0:
            status = "allocation_failed"
            error_message = sanitize_diagnostic(new_proc.stderr or new_proc.stdout, scrubber=scrubber)
        else:
            alloc_succeeded = True
            created_endpoint = _extract_endpoint_from_new_output(new_proc.stdout)

            # Sample live usage rate BEFORE probe execution and tighten deadline if rate exceeds conservative bound
            rem_rate_pre = deadline - time.monotonic()
            if rem_rate_pre > 0.0:
                try:
                    running_usage = query_usage(
                        acct,
                        config_path=cfg_path,
                        timeout=min(30.0, rem_rate_pre),
                        scrubber=scrubber,
                    )
                except Exception:
                    running_usage = None
            if (
                running_usage
                and running_usage.usage_rate_per_hr is not None
                and running_usage.usage_rate_per_hr > conservative_rate
            ):
                effective_rate = max(conservative_rate, running_usage.usage_rate_per_hr)
                budget_window = max(0.0, (max_cu_val / effective_rate) * 3600.0 - STOP_HEADROOM_SEC)
                budget_deadline = alloc_t0 + budget_window
                if budget_deadline < deadline:
                    deadline = budget_deadline
                    effective_timeout_sec = round(budget_window, 2)

            rem_exec = _remaining_or_timeout(deadline, "exec", timeout_val)
            remote_exec_timeout = max(1, int(min(rem_exec, 60.0)))
            exec_proc = _run_subprocess(
                _colab_cmd(wrapper, ["exec", "-s", session_name, "--timeout", str(remote_exec_timeout)], config_path=cfg_path),
                input=_PROBE_SCRIPT,
                timeout=rem_exec,
                env=_build_child_env(),
            )
            raw_stdout = scrubber.scrub(exec_proc.stdout)
            raw_stderr = scrubber.scrub(exec_proc.stderr)
            match = re.search(r"PF_PROBE_JSON_START\s*(\{.*?\})\s*PF_PROBE_JSON_END", raw_stdout, re.DOTALL)
            if match:
                hardware = json.loads(match.group(1))
            if exec_proc.returncode == 0 and hardware:
                status = "ok"
            else:
                status = "exec_failed"
                error_message = sanitize_diagnostic(raw_stderr or f"probe exec exited {exec_proc.returncode}", scrubber=scrubber)

            # Refresh live usage rate if pre-exec check missed it or read 0.00/hr and time remains
            if running_usage is None or (running_usage.usage_rate_per_hr or 0.0) == 0.0:
                rem_rate = deadline - time.monotonic()
                if rem_rate > 0.0:
                    try:
                        running_usage = query_usage(
                            acct,
                            config_path=cfg_path,
                            timeout=min(30.0, rem_rate),
                            scrubber=scrubber,
                        )
                        if running_usage.usage_rate_per_hr == 0.0:
                            rem_wait = deadline - time.monotonic()
                            if rem_wait > 1.0:
                                time.sleep(min(3.0, rem_wait - 0.5))
                                rem_retry = deadline - time.monotonic()
                                if rem_retry > 0.0:
                                    running_usage = query_usage(
                                        acct,
                                        config_path=cfg_path,
                                        timeout=min(30.0, rem_retry),
                                        scrubber=scrubber,
                                    )
                    except Exception:
                        pass
    except subprocess.TimeoutExpired:
        status = "timeout"
        error_message = f"Probe timed out after {effective_timeout_sec}s"
    except JobInterruptedError as exc:
        status = "interrupted"
        error_message = sanitize_diagnostic(str(exc), scrubber=scrubber)
    except Exception as exc:
        status = "error"
        error_message = sanitize_diagnostic(str(exc), scrubber=scrubber)
        raise
    finally:
        _shield_signals()
        try:
            if vm_allocated:
                teardown_verified, teardown_notes, stop_ok_mono = _teardown_session(
                    wrapper=wrapper,
                    config_path=cfg_path,
                    session_name=session_name,
                    account=acct,
                    pre_sessions=pre_sessions,
                    created_endpoint=created_endpoint,
                    alloc_succeeded=alloc_succeeded,
                    scrubber=scrubber,
                )
                stop_done_mono = time.monotonic()
                try:
                    after_usage = query_usage(acct, config_path=cfg_path, timeout=15.0, scrubber=scrubber)
                except Exception:
                    after_usage = None

                teardown_verified = _verify_post_stop_usage(
                    teardown_verified=teardown_verified,
                    teardown_notes=teardown_notes,
                    before_usage=before_usage,
                    after_usage=after_usage,
                    pre_sessions=pre_sessions,
                )
                cleanup_verified = teardown_verified
                if not cleanup_verified:
                    status = "cleanup_unverified"
                    if not error_message:
                        error_message = "Teardown verification failed; assignment cleanup could not be confirmed"
            else:
                stop_ok_mono = alloc_t0
                stop_done_mono = alloc_t0
                cleanup_verified = True
                teardown_verified = True

            billable_end_mono = stop_ok_mono if (cleanup_verified and stop_ok_mono is not None) else stop_done_mono
            billable_elapsed_sec = round(max(0.0, (billable_end_mono - alloc_t0)), 2) if vm_allocated else 0.0
            accounting = _compute_cu_accounting(
                before=before_usage,
                after=after_usage,
                running=running_usage,
                billable_elapsed_sec=billable_elapsed_sec,
                conservative_rate_per_hr=conservative_rate,
                max_cu=max_cu_val,
                vm_allocated=vm_allocated,
                alloc_succeeded=alloc_succeeded,
                cleanup_verified=cleanup_verified,
                pre_sessions=pre_sessions,
            )

            budget_record_cmd, settlement = _settle_budget(
                preflight_reserved=preflight_reserved,
                auto_settle=auto_settle,
                run_id=run_id,
                provider=provider,
                amount_cu=accounting["cu_for_settlement"],
                accounting_source=accounting["cu_accounting_source"],
                reconcile_required=accounting["reconcile_required"],
                status=status,
                repo_root=root,
                scrubber=scrubber,
                record_runner=record_runner,
            )
            if preflight_reserved and auto_settle and not settlement.get("settled"):
                if status == "ok":
                    status = "settlement_failed"
                if not error_message:
                    error_message = f"Budget settlement failed: {settlement.get('error') or 'unknown error'}"

            receipt: dict[str, Any] = {
                "status": status,
                "error": error_message,
                "account": acct,
                "gpu": gpu_norm,
                "high_mem": high_mem,
                "session_name": session_name,
                "run_id": run_id,
                "budget_provider": provider,
                "preflight_output": preflight_output,
                "timeout_sec": timeout_val,
                "effective_timeout_sec": effective_timeout_sec,
                "max_cu": max_cu_val,
                "conservative_cu_per_hr": conservative_rate,
                "projected_max_cu": projected_max_cu,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "elapsed_sec": billable_elapsed_sec,
                "billable_elapsed_sec": billable_elapsed_sec,
                "config_path": sanitize_path_for_receipt(cfg_path, repo_root=root),
                "out_dir": sanitize_path_for_receipt(resolved_out_dir, repo_root=root),
                "hardware": hardware,
                "cu_balance_before": before_usage.balance_cu if before_usage else None,
                "cu_rate_per_hr": running_usage.usage_rate_per_hr if running_usage else None,
                "cu_active_during_probe": running_usage.active_assignments if running_usage else None,
                "cu_balance_after": after_usage.balance_cu if after_usage else None,
                "cu_active_after_stop": after_usage.active_assignments if after_usage else None,
                "cu_consumed": accounting["cu_consumed"],
                "cu_estimated_from_rate": accounting["cu_estimated_from_rate"],
                "cu_conservative_upper_bound": accounting["cu_conservative_upper_bound"],
                "cu_for_settlement": accounting["cu_for_settlement"],
                "cu_accounting_source": accounting["cu_accounting_source"],
                "reconcile_required": accounting["reconcile_required"],
                "cleanup_verified": cleanup_verified,
                "teardown_verified": teardown_verified,
                "teardown_notes": teardown_notes,
                "budget_record_cmd": budget_record_cmd,
                "settlement": settlement,
                "stdout_tail": raw_stdout[-4000:],
                "stderr_tail": raw_stderr[-2000:],
            }
            _, receipt = _write_receipt(resolved_out_dir, "probe_receipt.json", receipt, scrubber)
        finally:
            _restore_signal_handlers(prev_signals)

    return receipt
