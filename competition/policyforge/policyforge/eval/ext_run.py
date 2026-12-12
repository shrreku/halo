"""Shared plumbing for the offline external-eval CLIs: commit pin, local generation and model identity."""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
from pathlib import Path

from .backends import LOCAL_MAX_NEW_TOKENS, load_local_backend
from .deonticbench import json_text, sha256, strict_json
from .report_benchmarks import has_benchmark_identifier, training_texts

ROOT = Path(__file__).resolve().parents[2]
COMMIT = re.compile(r"[0-9a-f]{40,64}")


def jsonl(rows) -> bytes:
    return "".join(json_text(row) + "\n" for row in rows).encode()


def commit() -> str:
    pinned = os.environ.get("POLICYFORGE_EVAL_COMMIT", "").strip().lower()
    if COMMIT.fullmatch(pinned):
        return pinned
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def load_backend(args):
    return load_local_backend(args.model, args.adapter, args.engine, expect_template_sha=args.expect_template_sha,
                              max_new_tokens=getattr(args, "max_new_tokens", LOCAL_MAX_NEW_TOKENS))


def model_identity(args, backend, sample_temperature) -> dict:
    model_path = Path(backend.model_path)
    identity = {
        "model": args.model, "resolved_model_path": str(model_path),
        "model_config_sha256": sha256((model_path / "config.json").read_bytes()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "generation": {
            "engine": backend.engine, "seed": args.seed, "first_temperature": 0,
            "sample_temperature": sample_temperature, "batch_size": args.batch_size,
            "max_new_tokens": getattr(args, "max_new_tokens", LOCAL_MAX_NEW_TOKENS),
            "enable_thinking": False,
            "replies_at_token_limit": backend.replies_at_token_limit,
        },
        **backend.template_fingerprint,
    }
    if args.adapter:
        with (args.adapter / "adapter_model.safetensors").open("rb") as stream:
            identity["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        identity["adapter_config_sha256"] = sha256((args.adapter / "adapter_config.json").read_bytes())
    return identity


def check_common(args) -> None:
    if bool(args.replay) != bool(args.expect_source_metrics_sha256):
        raise ValueError("--replay requires --expect-source-metrics-sha256, and vice versa")
    if (getattr(args, "k", None) is not None or args.adapter or args.expect_template_sha) and not args.model:
        raise ValueError("--k, --adapter and --expect-template-sha require --model")
    if (not 1 <= args.batch_size <= 64 or not math.isfinite(args.temperature) or args.temperature <= 0
            or not 0 <= args.seed <= (2 ** 32 - 1) - 320000 or args.timeout_seconds <= 0):
        raise ValueError("invalid K, batch_size, sampling temperature, seed, or timeout")
    if args.out.exists():
        raise ValueError("--out must be a new directory")



def audit_training_file(path: Path, anchors: dict[str, list[str]], audit) -> dict:
    """Check every string field of every training row. `audit` is experiments.e1b.overlap.audit."""
    raw = path.read_bytes()
    rows = [strict_json(line) for line in raw.splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) or not list(training_texts(row)) for row in rows):
        raise ValueError(f"missing auditable training rows in {path}")
    texts = [(number, text) for number, row in enumerate(rows, 1) for text in set(training_texts(row))]
    marker_hits = sorted({number for number, text in texts if has_benchmark_identifier(text)})
    return {"path": str(path), "sha256": sha256(raw), "rows": len(rows), "texts_checked": len(texts),
            "benchmark_identifier_rows": marker_hits, **audit(texts, anchors)}
