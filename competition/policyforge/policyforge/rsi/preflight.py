"""0-CU Pre-Launch RSI Experiment Preflight, Stratified Pool Interleaver & Loop Self-Maintenance.

Stdlib-only (no NumPy / PyTorch) so any CPU preflight or CI hook runs in milliseconds before
allocating a GPU. Prevents the concrete failure modes observed in RSI Cycles 1-5:
  1. Unshuffled sequential Wake pools feeding 100% numeric prompts into `rows[:N]` (Cycle 5a).
  2. Static off-policy pairs masquerading as on-policy Offline GRPO rollouts (Cycle 4).
  3. CLI/eval parameter crashes (`--batch-size 128 > 64`) discovered only after GPU boot (Cycle 5).
  4. Cross-engine baseline drift (`transformers` vs `vllm`) breaking paired comparability.
  5. Multi-axis confounded ablations that change 4-6 knobs at once.
  6. Stale SIM memory or broken skill symlinks going unnoticed across cycles.
  7. SMPO/DPO fenced-code pairs whose chosen and rejected share an identical reasoning preamble (J300):
     identical prefixes remove direct contrast on the shared preamble (canceling in unnormalized DPO
     and leaving near-zero preference contrast in length-normalized SMPO while the chosen SFT term
     continues reinforcing the unchanged prefix).
  8. REINFORCE with a shallow `initial_min_log_prob` or `min_log_prob` clamp (SIM-029: -1.0 clamped
     66% of negative-advantage wrong tokens).
  9. Universal SIM losses with no valid executable `guard_ref` (lessons not yet enforced by an automated check).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

PREFLIGHT_SCHEMA_VERSION = "policyforge-rsi-preflight-v1"
EVAL_BATCH_SIZE_MIN = 2
EVAL_BATCH_SIZE_MAX = 64

FORBIDDEN_SELECTION_SPLITS: frozenset[str] = frozenset({
    "deonticbench",
    "deonticbench_hard",
    "policycompiler",
    "heldout",
})
_FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = ("deonticbench", "policycompiler", "heldout", "held_out")
_PURE_RFT_SFT_MARKERS: frozenset[str] = frozenset({
    "rft_sft",
    "filtered_sft",
    "rejection_sft",
    "pure_sft",
    "sft_only",
    "sft",
})
_PLACEHOLDER_HASHES: frozenset[str] = frozenset({"", "tbd", "todo", "none", "null", "unknown", "placeholder", "n/a"})
_LORA_REGEX_META = re.compile(r"[.*+?^$()\[\]{}|\\]")

_PROVENANCE_KEYS: frozenset[str] = frozenset({
    "split",
    "amendment_split",
    "source_split",
    "eval_split",
    "task_split",
    "data_split",
    "dataset_split",
})

ABLATION_AXES: tuple[str, ...] = (
    "parent_checkpoint",
    "dataset_sha",
    "trainer",
    "optimizer",
    "loss_type",
    "advantage_method",
    "policy_gradient_formulation",
    "initial_min_log_prob",
    "min_log_prob",
    "conciseness_bonus",
    "chosen_sft_ratio",
    "layer_band",
    "lora_target_modules",
    "max_prompt_length",
    "max_length",
    "lr",
    "kl_beta",
    "num_epochs",
    "lora_r",
    "eval_engine",
)

_HALO_TRAINER_MARKERS: tuple[str, ...] = (
    "halo:",
    "halo-private/scripts/training/",
    "scripts/training/",
    "halo_scripts/",
)

MIN_LOG_PROB_CLAMP_FLOOR = -1.5
_CODE_FENCE = "```"
_WS_RE = re.compile(r"\s+")

REQUIRED_RSI_SKILLS: tuple[str, ...] = (
    "policyforge-rsi",
    "policyforge-loop",
    "policyforge-coordinate",
)


def _row_bucket(row: Mapping[str, Any], *, bucket_key: str, fallback_key: str) -> str:
    raw = row.get(bucket_key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = row.get(fallback_key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "unknown"
    return str(raw).strip()


def _row_kind(row: Mapping[str, Any], bucket: str) -> str | None:
    raw = row.get("kind")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower()
    low = bucket.lower()
    if "units_bands" in low or "numeric" in low:
        return "numeric"
    if any(tok in low for tok in ("distractor", "precedence", "ops_handbooks", "pf_realworld", "ontology")):
        return "categorical"
    return None


def _is_offpolicy_row(row: Mapping[str, Any]) -> bool:
    if row.get("on_policy") is False:
        return True
    if row.get("is_off_policy") is True or row.get("off_policy") is True:
        return True
    src_pol = str(row.get("source_policy") or "").strip().lower()
    return src_pol in {"off_policy", "off-policy", "static_offpolicy"}


def _non_train_provenance(obj: Any) -> list[str]:
    bad: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in _PROVENANCE_KEYS:
                if v != "train":
                    bad.append(f"{k}={v!r}")
            bad.extend(_non_train_provenance(v))
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for item in obj:
            bad.extend(_non_train_provenance(item))
    return bad


def interleave_stratified_pool(
    rows: Iterable[Mapping[str, Any]],
    *,
    bucket_key: str = "wake_bucket",
    fallback_key: str = "source",
) -> list[dict[str, Any]]:
    """Deterministically interleave rows via smooth proportional scheduling.

    Guarantees that ANY prefix slice ``out[:N]`` preserves each bucket's exact proportion
    within ``<= 1/N`` of the full pool, eliminating sequential-append slice collapse.
    """
    material = [dict(r) for r in rows]
    total = len(material)
    if total <= 1:
        return material

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in material:
        grouped[_row_bucket(row, bucket_key=bucket_key, fallback_key=fallback_key)].append(row)

    buckets = sorted(grouped.keys())
    weights = {b: len(grouped[b]) / total for b in buckets}
    cursors = {b: 0 for b in buckets}
    out: list[dict[str, Any]] = []

    for step in range(1, total + 1):
        best_bucket: str | None = None
        best_key: tuple[float, float, str] | None = None
        for b in buckets:
            if cursors[b] >= len(grouped[b]):
                continue
            deficit = weights[b] * step - cursors[b]
            key = (deficit, weights[b], b)
            if best_key is None or (key[0], key[1]) > (best_key[0], best_key[1]) or (
                key[0] == best_key[0] and key[1] == best_key[1] and key[2] < best_key[2]
            ):
                best_key = key
                best_bucket = b
        assert best_bucket is not None
        out.append(grouped[best_bucket][cursors[best_bucket]])
        cursors[best_bucket] += 1

    return out


def validate_wake_pool(
    rows: Iterable[Mapping[str, Any]],
    *,
    slice_limit: int | None = None,
    bucket_key: str = "wake_bucket",
    fallback_key: str = "source",
    max_bucket_frac: float = 0.35,
    min_buckets: int = 2,
    max_numeric_frac: float = 0.65,
    max_categorical_frac: float = 0.85,
    max_offpolicy_frac: float = 0.0,
    require_train_split: bool = True,
) -> dict[str, Any]:
    """Validate the exact Wake/Train prompt slice BEFORE booting a GPU."""
    if slice_limit is not None and slice_limit <= 0:
        raise ValueError(f"slice_limit must be positive when set, got {slice_limit!r}")
    all_rows = [dict(r) for r in rows]
    target = all_rows[:slice_limit] if slice_limit is not None else all_rows
    n = len(target)

    violations: list[dict[str, Any]] = []
    if n == 0:
        violations.append({"code": "EMPTY_POOL", "detail": "Wake pool slice is empty"})
        return {
            "schema_version": PREFLIGHT_SCHEMA_VERSION,
            "ok": False,
            "n_rows": 0,
            "total_pool_rows": len(all_rows),
            "slice_limit": slice_limit,
            "buckets": {},
            "bucket_fracs": {},
            "max_bucket_frac": 0.0,
            "kinds": {},
            "kind_fracs": {},
            "offpolicy_count": 0,
            "offpolicy_frac": 0.0,
            "violations": violations,
        }

    bucket_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    offpolicy_count = 0
    boundary_hits: list[str] = []
    missing_payload_rows = 0

    for idx, row in enumerate(target):
        if require_train_split:
            bad_prov = _non_train_provenance(row)
            if bad_prov:
                boundary_hits.append(f"row[{idx}]: {', '.join(bad_prov[:3])}")
        prompt = row.get("prompt")
        answer = row.get("answer")
        if not prompt or answer is None or (isinstance(answer, str) and not answer.strip()):
            missing_payload_rows += 1
        b = _row_bucket(row, bucket_key=bucket_key, fallback_key=fallback_key)
        bucket_counts[b] += 1
        kind = _row_kind(row, b)
        if kind is not None:
            kind_counts[kind] += 1
        if _is_offpolicy_row(row):
            offpolicy_count += 1

    bucket_fracs = {b: round(c / n, 6) for b, c in sorted(bucket_counts.items())}
    max_b_frac = max(bucket_fracs.values()) if bucket_fracs else 0.0
    dominant_bucket = max(bucket_counts, key=lambda b: (bucket_counts[b], b))

    kind_total = sum(kind_counts.values())
    kind_fracs = {k: round(c / kind_total, 6) for k, c in sorted(kind_counts.items())} if kind_total else {}
    offpolicy_frac = round(offpolicy_count / n, 6)

    if boundary_hits:
        violations.append({
            "code": "EVAL_BOUNDARY_VIOLATION",
            "detail": f"{len(boundary_hits)} row(s) carry non-train split provenance (e.g. {boundary_hits[0]})",
        })
    if missing_payload_rows > 0:
        violations.append({
            "code": "MISSING_PAYLOAD",
            "detail": f"{missing_payload_rows}/{n} rows are missing non-empty prompt or answer payload",
        })
    if n >= min_buckets and len(bucket_counts) < min_buckets:
        violations.append({
            "code": "LOW_BUCKET_DIVERSITY",
            "detail": f"only {len(bucket_counts)} distinct bucket(s) in first {n} rows (need >= {min_buckets}); interleave pool first",
        })
    if max_b_frac > max_bucket_frac + 1e-9:
        violations.append({
            "code": "BUCKET_DOMINANCE",
            "detail": f"bucket {dominant_bucket!r} accounts for {max_b_frac:.1%} of slice (> {max_bucket_frac:.1%}); interleave pool first",
        })
    if kind_total > 0:
        num_frac = kind_counts.get("numeric", 0) / kind_total
        cat_frac = kind_counts.get("categorical", 0) / kind_total
        if num_frac > max_numeric_frac + 1e-9:
            violations.append({
                "code": "KIND_IMBALANCE",
                "detail": f"numeric prompts are {num_frac:.1%} of slice (> {max_numeric_frac:.1%} cap)",
            })
        if cat_frac > max_categorical_frac + 1e-9:
            violations.append({
                "code": "KIND_IMBALANCE",
                "detail": f"categorical prompts are {cat_frac:.1%} of slice (> {max_categorical_frac:.1%} cap)",
            })
    if offpolicy_frac > max_offpolicy_frac + 1e-9:
        violations.append({
            "code": "OFFPOLICY_CONTAMINATION",
            "detail": f"{offpolicy_count}/{n} ({offpolicy_frac:.1%}) rows are off-policy (> {max_offpolicy_frac:.1%} cap)",
        })

    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "ok": len(violations) == 0,
        "n_rows": n,
        "total_pool_rows": len(all_rows),
        "slice_limit": slice_limit,
        "buckets": dict(sorted(bucket_counts.items())),
        "bucket_fracs": bucket_fracs,
        "max_bucket_frac": max_b_frac,
        "kinds": dict(sorted(kind_counts.items())),
        "kind_fracs": kind_fracs,
        "offpolicy_count": offpolicy_count,
        "offpolicy_frac": offpolicy_frac,
        "violations": violations,
    }


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _turn_payload_text(turn: Mapping[str, Any]) -> str:
    text = _content_text(turn.get("content"))
    if text.strip():
        return text
    calls = turn.get("tool_calls")
    if isinstance(calls, Sequence) and not isinstance(calls, (str, bytes, bytearray)) and calls:
        return json.dumps(list(calls), sort_keys=True, ensure_ascii=False)
    return text


def _completion_text(value: Any) -> str:
    """Text of a pair side: a plain string, or the assistant turn(s) of a chat-message list."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return _turn_payload_text(value)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        turns = [
            _turn_payload_text(m)
            for m in value
            if isinstance(m, Mapping) and str(m.get("role") or "").strip().lower() == "assistant"
        ]
        return "\n".join(t for t in turns if t)
    return ""


def _preamble(text: str) -> str:
    """Normalized prose before the first ``` code fence; empty when there is no fence or no prose."""
    idx = text.find(_CODE_FENCE)
    if idx < 0:
        return ""
    return _WS_RE.sub(" ", text[:idx]).strip()


def verify_pairs_provenance_sidecar(
    pairs_path: Path,
    *,
    manifest_path: Path | None = None,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Hash-verify a train-provenance sidecar (`mix_manifest.json` or `receipt.json`) for exported SMPO pairs.

    Canonical SMPO exports (e.g., ``scripts/build_v5_unified_mix.py`` ``train.jsonl`` or
    ``scripts/privileged_self_rewrite.py`` ``pairs.jsonl``) emit clean 3-key rows
    (``prompt``, ``chosen``, ``rejected``) without row-level ``split`` fields so trainers
    consume them directly, while writing a sibling manifest/receipt with the exact SHA-256
    digest and firewall verification. This verifier checks the file digest and firewall
    status before allowing omitted row-level ``split`` keys (explicit non-train splits inside
    any row are still rejected unconditionally).
    """
    actual_sha = hashlib.sha256(pairs_path.read_bytes()).hexdigest()
    explicit = manifest_path is not None
    candidate = manifest_path
    if candidate is None:
        for name in ("mix_manifest.json", "receipt.json"):
            probe = pairs_path.parent / name
            if probe.is_file():
                candidate = probe
                break

    if candidate is None:
        return {
            "verified": False,
            "manifest_path": None,
            "pairs_sha256": actual_sha,
            "reason": "no provenance sidecar found (pass --pairs-manifest or include split='train' per row)",
        }
    if not candidate.is_file():
        return {
            "verified": False,
            "manifest_path": str(candidate.name),
            "pairs_sha256": actual_sha,
            "reason": f"provenance sidecar not found: {candidate.name}",
        }
    try:
        obj = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "verified": False,
            "manifest_path": str(candidate.name),
            "pairs_sha256": actual_sha,
            "reason": f"invalid JSON in provenance sidecar {candidate.name}: {exc}",
        }
    if not isinstance(obj, Mapping):
        return {
            "verified": False,
            "manifest_path": str(candidate.name),
            "pairs_sha256": actual_sha,
            "reason": f"provenance sidecar {candidate.name} must be a JSON object",
        }

    # Format 1: V5 / unified mix_manifest.json
    if "output_sha256" in obj:
        if obj.get("output_sha256") != actual_sha:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": "mix_manifest output_sha256 does not match pairs file SHA-256",
            }
        total_rows = obj.get("total_rows")
        if expected_rows is not None and total_rows != expected_rows:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": f"mix_manifest total_rows={total_rows!r} disagrees with {expected_rows} pairs",
            }
        fw = obj.get("firewall")
        if not isinstance(fw, Mapping) or int(fw.get("suite_count") or 0) < 1 or int(fw.get("emitted_hits") or 0) != 0:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": "mix_manifest firewall check missing, empty, or reports emitted_hits > 0",
            }
        return {
            "verified": True,
            "manifest_path": str(candidate.name),
            "pairs_sha256": actual_sha,
            "reason": "verified via mix_manifest.json SHA-256 and zero-hit firewall",
        }

    # Format 2: privileged_self_rewrite.py receipt.json
    outputs = obj.get("outputs")
    if isinstance(outputs, Mapping) and pairs_path.name in outputs:
        if outputs.get(pairs_path.name) != actual_sha:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": f"receipt outputs[{pairs_path.name!r}] SHA-256 does not match pairs file",
            }
        if expected_rows is not None and "pairs" in obj and obj.get("pairs") != expected_rows:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": f"receipt pairs={obj.get('pairs')!r} disagrees with {expected_rows} pairs",
            }
        fw = obj.get("firewall")
        if not isinstance(fw, Mapping) or not fw or int(fw.get("emitted_hits") or 0) != 0:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": "receipt firewall metadata missing or reports emitted_hits > 0",
            }
        return {
            "verified": True,
            "manifest_path": str(candidate.name),
            "pairs_sha256": actual_sha,
            "reason": "verified via receipt.json SHA-256 and firewall metadata",
        }

    # Format 3: explicit generic train provenance sidecar
    if "pairs_sha256" in obj:
        if obj.get("pairs_sha256") != actual_sha:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": "provenance sidecar pairs_sha256 does not match pairs file SHA-256",
            }
        if obj.get("split") != "train":
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": f"provenance sidecar split={obj.get('split')!r} is not 'train'",
            }
        if expected_rows is not None and "total_rows" in obj and obj.get("total_rows") != expected_rows:
            return {
                "verified": False,
                "manifest_path": str(candidate.name),
                "pairs_sha256": actual_sha,
                "reason": f"provenance sidecar total_rows={obj.get('total_rows')!r} disagrees with {expected_rows} pairs",
            }
        return {
            "verified": True,
            "manifest_path": str(candidate.name),
            "pairs_sha256": actual_sha,
            "reason": "verified via train provenance sidecar SHA-256",
        }

    return {
        "verified": False,
        "manifest_path": str(candidate.name) if explicit else None,
        "pairs_sha256": actual_sha,
        "reason": f"unrecognized provenance sidecar format in {candidate.name}",
    }


def validate_preference_pairs(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_identical_preamble_frac: float = 0.25,
    min_pairs: int = 1,
    require_train_split: bool = True,
    provenance_verified: bool = False,
) -> dict[str, Any]:
    """Validate SMPO/DPO preference rows (``chosen``/``rejected``) BEFORE booting a GPU.

    Data-quality heuristic scoped to fenced-code completions: each side is a plain string or
    a chat-message list (assistant turns hold the text), and its preamble is the
    whitespace-normalized text before the first ``` fence (unfenced completions are skipped
    by the preamble check). When both sides carry an identical non-empty preamble, direct
    contrast on the reasoning prefix is lost — canceling in unnormalized DPO and leaving
    near-zero preference contrast on matched-length pairs in length-normalized SMPO while the
    chosen SFT term still reinforces the unchanged prefix (J300; controlled prefix-divergence
    ablation tracked in H-010). ``SMPO_IDENTICAL_PREAMBLE`` fires when that fraction of
    preamble-bearing pairs exceeds ``max_identical_preamble_frac``.

    Rows must never carry non-train provenance (``EVAL_BOUNDARY_VIOLATION``), and must carry
    ``split == "train"`` unless ``provenance_verified=True`` (backed by a hash-checked
    ``mix_manifest.json`` or ``receipt.json`` sidecar from ``verify_pairs_provenance_sidecar``).
    """
    material = [dict(r) for r in rows]
    n = len(material)
    violations: list[dict[str, Any]] = []

    boundary_hits: list[str] = []
    missing_payload = 0
    n_with_preamble = 0
    n_identical = 0
    for idx, row in enumerate(material):
        if require_train_split:
            bad_prov = _non_train_provenance(row)
            if "split" not in row and not provenance_verified:
                bad_prov = ["split missing (no verified provenance sidecar)", *bad_prov]
            if bad_prov:
                boundary_hits.append(f"row[{idx}]: {', '.join(bad_prov[:3])}")
        chosen = _completion_text(row.get("chosen"))
        rejected = _completion_text(row.get("rejected"))
        if not chosen.strip() or not rejected.strip():
            missing_payload += 1
            continue
        c_pre, r_pre = _preamble(chosen), _preamble(rejected)
        if c_pre and r_pre:
            n_with_preamble += 1
            if c_pre == r_pre:
                n_identical += 1

    identical_frac = round(n_identical / n_with_preamble, 6) if n_with_preamble else 0.0

    if n < min_pairs:
        violations.append({
            "code": "INSUFFICIENT_PAIRS",
            "detail": f"{n} preference pair(s) (need >= {min_pairs})",
        })
    if boundary_hits:
        violations.append({
            "code": "EVAL_BOUNDARY_VIOLATION",
            "detail": f"{len(boundary_hits)} pair row(s) lack verified train provenance (e.g. {boundary_hits[0]})",
        })
    if missing_payload:
        violations.append({
            "code": "MISSING_PAYLOAD",
            "detail": f"{missing_payload}/{n} pair rows are missing non-empty chosen or rejected text",
        })
    if n_with_preamble > 0 and identical_frac > max_identical_preamble_frac + 1e-9:
        violations.append({
            "code": "SMPO_IDENTICAL_PREAMBLE",
            "detail": (
                f"{n_identical}/{n_with_preamble} ({identical_frac:.1%}) fenced preamble-bearing pairs share an "
                f"identical chosen/rejected preamble (> {max_identical_preamble_frac:.1%}); shared prefixes lose "
                "direct preference contrast and are reinforced unchanged by chosen SFT (J300 heuristic). Diverge "
                "the preambles or drop them from the pair"
            ),
        })

    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "ok": len(violations) == 0,
        "n_pairs": n,
        "n_with_preamble": n_with_preamble,
        "n_identical_preamble": n_identical,
        "identical_preamble_frac": identical_frac,
        "provenance_verified": bool(provenance_verified),
        "violations": violations,
    }


def validate_experiment_spec(
    spec: Mapping[str, Any],
    *,
    parent_spec: Mapping[str, Any] | None = None,
    allow_confounded: bool = False,
    require_halo_native: bool = True,
) -> dict[str, Any]:
    """Check experiment hygiene (CLI bounds, matched eval engine, Halo submittability, 1-axis ablation)."""
    violations: list[dict[str, Any]] = []

    if "eval_batch_size" in spec and spec["eval_batch_size"] is not None:
        bs = spec["eval_batch_size"]
        if (
            isinstance(bs, bool)
            or not isinstance(bs, int)
            or bs < EVAL_BATCH_SIZE_MIN
            or bs > EVAL_BATCH_SIZE_MAX
            or bs % 2 != 0
        ):
            violations.append({
                "code": "EVAL_BATCH_SIZE_OUT_OF_RANGE",
                "detail": f"eval_batch_size={bs!r} violates policyforge.eval.command contract (even int in [2, 64])",
            })

    baseline_engine = spec.get("baseline_engine")
    if baseline_engine is None and parent_spec is not None:
        baseline_engine = parent_spec.get("eval_engine")
    eval_engine = spec.get("eval_engine")
    if baseline_engine and eval_engine and str(eval_engine).strip().lower() != str(baseline_engine).strip().lower():
        violations.append({
            "code": "ENGINE_MISMATCH",
            "detail": f"eval_engine={eval_engine!r} disagrees with baseline_engine={baseline_engine!r}; re-baseline on matched engine first",
        })

    if require_halo_native and spec.get("trainer"):
        trainer = str(spec["trainer"]).strip()
        if not any(marker in trainer for marker in _HALO_TRAINER_MARKERS):
            violations.append({
                "code": "NON_HALO_TRAINER",
                "detail": f"trainer={trainer!r} is not a Halo-native trainer (competition entries must run through Halo scripts/training/ or halo_scripts/)",
            })

    adv_method = str(spec.get("advantage_method") or "").strip().lower()
    concise_bonus = float(spec.get("conciseness_bonus") or 0.0)
    min_c1_spread = float(spec.get("min_c1_spread") or 0.0)
    drops_mastered = bool(spec.get("drop_mastered_groups")) or (min_c1_spread >= 0.05)
    if adv_method in {"z_norm", "grpo_zscore"} and concise_bonus > 0.0 and not drops_mastered:
        violations.append({
            "code": "Z_NORM_CONCISENESS_LEAK",
            "detail": (
                f"advantage_method={adv_method!r} with conciseness_bonus={concise_bonus} and no mastered-group "
                "filter leaks 8/8 mastered groups into z_norm (SIM-028); set conciseness_bonus=0.0 or min_c1_spread>=0.05"
            ),
        })

    loss_type = str(spec.get("loss_type") or spec.get("loss") or "").strip().lower()
    if loss_type in {"sigmoid_dpo", "dpo_unnormalized", "unnormalized_dpo"}:
        violations.append({
            "code": "UNNORMALIZED_DPO_RISK",
            "detail": (
                f"loss_type={loss_type!r} uses unnormalized sigmoid DPO (SIM-003 bloated completion length and "
                "crashed dev-hard -17.7pp); use length-normalized SMPO with chosen_sft_ratio=1.0"
            ),
        })

    # SIM-004: pure rejection/filtered SFT without negative contrast & B6 replay anchors hurts OOD semantics.
    sft_marker: str | None = None
    for field_name in ("loss_type", "loss", "method", "objective", "operator_type"):
        val = str(spec.get(field_name) or "").strip().lower()
        if val in _PURE_RFT_SFT_MARKERS:
            sft_marker = f"{field_name}={val}"
            break
    is_explicit_sft_control = (
        str(spec.get("arm_type") or "").strip().lower() == "fixed_control"
        or bool(spec.get("allow_sft_control"))
        or str(spec.get("common_study_arm") or "").strip().lower() == "e1_sft_control"
    )
    if sft_marker is not None and not is_explicit_sft_control:
        has_neg_contrast = bool(
            spec.get("has_negative_contrast") or spec.get("preference_pairs") or spec.get("rlvr_reward")
        )
        b6_anchor_count = spec.get("b6_anchor_count")
        has_b6_anchors = bool(
            spec.get("b6_anchors")
            or spec.get("pack_d_anchors")
            or spec.get("replay_anchors")
            or (isinstance(b6_anchor_count, int) and not isinstance(b6_anchor_count, bool) and b6_anchor_count > 0)
        )
        if not (has_neg_contrast and has_b6_anchors):
            violations.append({
                "code": "PURE_RFT_SFT_RISK",
                "detail": (
                    f"pure rejection/filtered SFT ({sft_marker}) without both negative contrast and B6 replay anchors "
                    "fixes syntax while regressing OOD semantics (SIM-004: screen-v2 -9.3pp, dev-hard -13.9pp); "
                    "use length-normalized SMPO, Halo RLVR, or JSD self-distillation with Pack D/CC0 anchors"
                ),
            })

    # SIM-021: post-hoc L0..L7 early-MLP spectral damping is causally falsified and regresses OOD accuracy.
    early_scale = spec.get("early_mlp_scale")
    early_scale_damped = (
        isinstance(early_scale, (int, float))
        and not isinstance(early_scale, bool)
        and math.isfinite(early_scale)
        and float(early_scale) < 1.0
    )
    op_lower = " ".join(
        str(spec.get(k) or "").strip().lower() for k in ("operator_type", "method", "loss_type")
    )
    if (
        bool(spec.get("early_mlp_damping"))
        or bool(spec.get("spectral_damping"))
        or early_scale_damped
        or "early_mlp_spectral_damping" in op_lower
        or "early_mlp_damp" in op_lower
    ):
        violations.append({
            "code": "EARLY_MLP_DAMPING_RISK",
            "detail": (
                "post-hoc L0..L7 early-MLP spectral damping is causally falsified (SIM-021: hurt dev/screen-v2/"
                "real-statutes without curing caps); cure length drift with dr_grpo, soft-overlong shaping, and <=1 epoch"
            ),
        })

    # Muon optimizer on low-rank Dream/LoRA without verified guard.
    opt_lower = str(spec.get("optimizer") or "").strip().lower()
    if "muon" in opt_lower:
        lora_r = spec.get("lora_r")
        low_rank_lora = isinstance(lora_r, int) and not isinstance(lora_r, bool) and lora_r <= 64
        dream_or_lora = (
            low_rank_lora
            or spec.get("use_peft") is True
            or "lora" in opt_lower
            or any(
                tok in str(spec.get(k) or "").strip().lower()
                for k in ("stage", "trainer", "operator_type", "loss_type")
                for tok in ("dream", "self_distill", "lora")
            )
        )
        muon_guarded = bool(spec.get("muon_verified_guard") or spec.get("verified_muon_guard"))
        if dream_or_lora and not muon_guarded:
            violations.append({
                "code": "MUON_LOW_RANK_DREAM_RISK",
                "detail": (
                    f"optimizer={spec.get('optimizer')!r} on low-rank Dream/LoRA without verified guard "
                    "(set muon_verified_guard=True after 5-step smoke + LR/spectral verification, or use AdamW)"
                ),
            })

    # Eval-boundary firewall: block sealed/report-only splits in selection_splits or gate_splits.
    for split_field in ("selection_splits", "gate_splits"):
        raw_splits = spec.get(split_field)
        if raw_splits is None:
            continue
        split_items = [raw_splits] if isinstance(raw_splits, str) else list(raw_splits) if isinstance(raw_splits, Sequence) else []
        bad_splits: list[str] = []
        for item in split_items:
            if not isinstance(item, str):
                continue
            norm = item.strip().lower().replace("-", "_")
            if norm in FORBIDDEN_SELECTION_SPLITS or any(tok in norm for tok in _FORBIDDEN_SPLIT_TOKENS):
                bad_splits.append(item)
        if bad_splits:
            violations.append({
                "code": "EVAL_BOUNDARY_VIOLATION",
                "detail": (
                    f"{split_field} lists forbidden/sealed split(s) {sorted(set(bad_splits))}; "
                    "never select, tune, or gate on deonticbench, policycompiler, or heldout"
                ),
            })

    pg_form = str(spec.get("policy_gradient_formulation") or "").strip().lower()
    if pg_form == "reinforce":
        risky_clamps: list[str] = []
        for field_name in ("initial_min_log_prob", "min_log_prob"):
            val = spec.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= MIN_LOG_PROB_CLAMP_FLOOR:
                risky_clamps.append(f"{field_name}={val}")
        if risky_clamps:
            violations.append({
                "code": "MIN_LOG_PROB_CLAMP_RISK",
                "detail": (
                    f"policy_gradient_formulation='reinforce' with {', '.join(risky_clamps)} "
                    f"(>= {MIN_LOG_PROB_CLAMP_FLOOR}) clamps most negative-advantage wrong tokens "
                    "(SIM-029: -1.0 clamped 66%); keep both initial and final min_log_prob <= -3.0 or unset"
                ),
            })

    changed_axes: list[str] = []
    if parent_spec is not None:
        for axis in ABLATION_AXES:
            if axis in spec and axis in parent_spec and spec[axis] != parent_spec[axis]:
                changed_axes.append(axis)
        if len(changed_axes) > 1 and not allow_confounded:
            violations.append({
                "code": "CONFOUNDED_ABLATION",
                "detail": f"changed {len(changed_axes)} axes simultaneously ({', '.join(changed_axes)}); isolate 1 axis or pass allow_confounded=True",
            })

    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "ok": len(violations) == 0,
        "changed_axes": changed_axes,
        "violations": violations,
    }


def _extract_nonempty_hash(cfg: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = cfg.get(key)
        if isinstance(val, str):
            clean = val.strip()
            if clean and clean.lower() not in _PLACEHOLDER_HASHES:
                return clean
    return None


def validate_resolved_training_config(
    spec: Mapping[str, Any],
    parent_spec: Mapping[str, Any] | None = None,
    *,
    allow_confounded: bool = False,
    require_halo_native: bool = True,
) -> dict[str, Any]:
    """Validate the resolved training configuration that actually trains and evaluates.

    Extends ``validate_experiment_spec`` with mandatory checks for parent SHA/adapter hash,
    tokenizer/chat template SHA, ``eval_engine``, ``eval_batch_size``, ``lora_target_modules``,
    ``max_prompt_length``, ``max_length``, ``policy_gradient_formulation``, ``min_log_prob``,
    and ``initial_min_log_prob``.
    """
    base = validate_experiment_spec(
        spec,
        parent_spec=parent_spec,
        allow_confounded=allow_confounded,
        require_halo_native=require_halo_native,
    )
    violations: list[dict[str, Any]] = list(base["violations"])

    parent_hash_keys = ("parent_adapter_hash", "parent_adapter_sha", "parent_sha", "adapter_sha")
    spec_parent_hash = _extract_nonempty_hash(spec, parent_hash_keys)
    if spec_parent_hash is None:
        violations.append({
            "code": "MISSING_PARENT_HASH",
            "detail": f"resolved config must specify a non-empty parent hash ({', '.join(parent_hash_keys)})",
        })
    elif parent_spec is not None:
        p_parent_hash = _extract_nonempty_hash(parent_spec, parent_hash_keys)
        p_cand_hash = _extract_nonempty_hash(parent_spec, ("candidate_adapter_hash", "output_adapter_sha", "candidate_sha"))
        same_parent = (
            spec.get("parent_checkpoint") is None
            or parent_spec.get("parent_checkpoint") is None
            or spec.get("parent_checkpoint") == parent_spec.get("parent_checkpoint")
        )
        chained_from_parent = (
            spec.get("parent_checkpoint") is not None
            and parent_spec.get("candidate_checkpoint") is not None
            and spec.get("parent_checkpoint") == parent_spec.get("candidate_checkpoint")
        )
        if chained_from_parent and p_cand_hash is not None and spec_parent_hash != p_cand_hash:
            violations.append({
                "code": "PARENT_HASH_MISMATCH",
                "detail": "resolved parent adapter hash disagrees with parent_spec candidate/output adapter hash",
            })
        elif same_parent and p_parent_hash is not None and spec_parent_hash != p_parent_hash:
            violations.append({
                "code": "PARENT_HASH_MISMATCH",
                "detail": "resolved parent adapter hash disagrees with parent_spec parent hash for the same parent_checkpoint",
            })

    spec_tok_sha = _extract_nonempty_hash(spec, ("tokenizer_sha",))
    spec_tmpl_sha = _extract_nonempty_hash(spec, ("chat_template_sha",))
    if spec_tok_sha is None and spec_tmpl_sha is None:
        violations.append({
            "code": "MISSING_TOKENIZER_OR_TEMPLATE_HASH",
            "detail": "resolved config must specify tokenizer_sha and/or chat_template_sha",
        })
    if parent_spec is not None:
        p_tok_sha = _extract_nonempty_hash(parent_spec, ("tokenizer_sha",))
        p_tmpl_sha = _extract_nonempty_hash(parent_spec, ("chat_template_sha",))
        if spec_tok_sha and p_tok_sha and spec_tok_sha != p_tok_sha:
            violations.append({
                "code": "TOKENIZER_SHA_MISMATCH",
                "detail": "resolved tokenizer_sha disagrees with parent_spec tokenizer_sha",
            })
        if spec_tmpl_sha and p_tmpl_sha and spec_tmpl_sha != p_tmpl_sha:
            violations.append({
                "code": "CHAT_TEMPLATE_SHA_MISMATCH",
                "detail": "resolved chat_template_sha disagrees with parent_spec chat_template_sha",
            })

    eval_engine = spec.get("eval_engine")
    if not isinstance(eval_engine, str) or not eval_engine.strip():
        violations.append({
            "code": "MISSING_EVAL_ENGINE",
            "detail": "resolved config must specify a non-empty eval_engine",
        })

    if spec.get("eval_batch_size") is None:
        violations.append({
            "code": "MISSING_EVAL_BATCH_SIZE",
            "detail": "resolved config must specify eval_batch_size (even int in [2, 64])",
        })
    elif (
        parent_spec is not None
        and parent_spec.get("eval_batch_size") is not None
        and spec.get("eval_batch_size") != parent_spec.get("eval_batch_size")
    ):
        violations.append({
            "code": "EVAL_BATCH_SIZE_MISMATCH",
            "detail": (
                f"resolved eval_batch_size={spec.get('eval_batch_size')!r} disagrees with "
                f"parent_spec eval_batch_size={parent_spec.get('eval_batch_size')!r}"
            ),
        })

    lora_targets = spec.get("lora_target_modules")
    if lora_targets is None:
        violations.append({
            "code": "MISSING_LORA_TARGET_MODULES",
            "detail": "resolved config must specify lora_target_modules (non-empty regex str or module-name list)",
        })
    elif isinstance(lora_targets, str):
        if not lora_targets.strip():
            violations.append({
                "code": "INVALID_LORA_TARGET_MODULES",
                "detail": "lora_target_modules string must be non-empty",
            })
        else:
            try:
                re.compile(lora_targets)
            except re.error as exc:
                violations.append({
                    "code": "INVALID_LORA_TARGET_MODULES",
                    "detail": f"lora_target_modules regex is invalid: {exc}",
                })
    elif isinstance(lora_targets, list):
        if (
            not lora_targets
            or any(not isinstance(m, str) or not m.strip() for m in lora_targets)
            or any(_LORA_REGEX_META.search(m) for m in lora_targets)
        ):
            violations.append({
                "code": "INVALID_LORA_TARGET_MODULES",
                "detail": (
                    "lora_target_modules list must contain non-empty literal module names without regex "
                    "metacharacters (Halo ModelArguments requires regexes as a bare string)"
                ),
            })
    else:
        violations.append({
            "code": "INVALID_LORA_TARGET_MODULES",
            "detail": f"lora_target_modules must be a string or list of strings, got {type(lora_targets).__name__}",
        })

    max_prompt_len = spec.get("max_prompt_length")
    max_len = spec.get("max_length")
    if max_prompt_len is None or max_len is None:
        violations.append({
            "code": "MISSING_SEQUENCE_LENGTH",
            "detail": "resolved config must specify both max_prompt_length and max_length",
        })
    else:
        valid_prompt = isinstance(max_prompt_len, int) and not isinstance(max_prompt_len, bool) and max_prompt_len > 0
        valid_max = isinstance(max_len, int) and not isinstance(max_len, bool) and max_len > 0
        if not valid_prompt or not valid_max or max_len < max_prompt_len:
            violations.append({
                "code": "INVALID_SEQUENCE_LENGTH",
                "detail": (
                    f"invalid sequence lengths max_prompt_length={max_prompt_len!r}, max_length={max_len!r} "
                    "(both must be positive integers with max_length >= max_prompt_length)"
                ),
            })

    if "policy_gradient_formulation" in spec and spec["policy_gradient_formulation"] is not None:
        pg = spec["policy_gradient_formulation"]
        if not isinstance(pg, str) or not pg.strip():
            violations.append({
                "code": "INVALID_PG_FORMULATION",
                "detail": f"policy_gradient_formulation must be a non-empty string, got {pg!r}",
            })
    for clamp_field in ("min_log_prob", "initial_min_log_prob"):
        if clamp_field in spec and spec[clamp_field] is not None:
            val = spec[clamp_field]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or float(val) > 0.0
            ):
                violations.append({
                    "code": "INVALID_LOG_PROB_CLAMP",
                    "detail": f"{clamp_field}={val!r} must be a finite number <= 0.0",
                })

    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "ok": len(violations) == 0,
        "changed_axes": base["changed_axes"],
        "resolved_fields_checked": [
            "parent_adapter_hash",
            "tokenizer_sha",
            "chat_template_sha",
            "eval_engine",
            "eval_batch_size",
            "lora_target_modules",
            "max_prompt_length",
            "max_length",
            "policy_gradient_formulation",
            "min_log_prob",
            "initial_min_log_prob",
        ],
        "violations": violations,
    }


def _validate_guard_ref_target(repo_root: Path, guard_ref: Any) -> tuple[bool, str]:
    """Check whether ``guard_ref`` resolves to a real executable Python module/test symbol under ``repo_root``."""
    if not isinstance(guard_ref, str) or not guard_ref.strip():
        return False, "missing guard_ref"
    ref = guard_ref.strip()
    if ":" in ref:
        rel_path, symbol = ref.split(":", 1)
        symbol = symbol.strip()
        if not symbol:
            return False, f"empty symbol in guard_ref {ref!r}"
    else:
        rel_path, symbol = ref, None
    rel_path = rel_path.strip()
    if not rel_path:
        return False, f"empty path in guard_ref {ref!r}"
    root_resolved = repo_root.resolve()
    target = (root_resolved / rel_path).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return False, f"guard_ref path escapes repo root: {rel_path!r}"
    if not target.is_file():
        return False, f"guard_ref target file does not exist: {rel_path!r}"
    if target.suffix != ".py":
        return False, f"guard_ref must point to an executable .py check/test, not {target.suffix or 'non-python'} ({rel_path!r})"
    if symbol is not None:
        if rel_path.replace("\\", "/") == "policyforge/rsi/sim.py" and symbol.upper().startswith("SIM-"):
            return False, f"guard_ref cannot cite a SIM lesson ID ({ref!r}) as an executable guard"
        try:
            text = target.read_text(encoding="utf-8")
        except OSError as exc:
            return False, f"unable to read guard_ref target {rel_path!r}: {exc}"
        if symbol not in text:
            return False, f"guard_ref symbol {symbol!r} not found in {rel_path!r}"
    return True, "ok"


def audit_rsi_maintenance(
    *,
    repo_root: Path,
    sim_path: Path,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Run a fast CPU self-maintenance check across SIM memory, RSI skills/symlinks, and cycle ledger sync."""
    from policyforge.rsi.meta import load_cycles
    from policyforge.rsi.sim import SIMValidationError, load_sim

    warnings: list[str] = []
    sim_valid = False
    sim_entries: list[dict[str, Any]] = []
    try:
        sim_entries = load_sim(sim_path)
        sim_valid = True
    except (SIMValidationError, OSError) as exc:
        warnings.append(f"SIM validation failed: {exc}")

    missing_skills: list[str] = []
    for skill in REQUIRED_RSI_SKILLS:
        claude_skill = repo_root / ".claude" / "skills" / skill / "SKILL.md"
        agents_skill = repo_root / ".agents" / "skills" / skill / "SKILL.md"
        if not claude_skill.is_file():
            missing_skills.append(f".claude/skills/{skill}/SKILL.md")
        if not agents_skill.is_file():
            missing_skills.append(f".agents/skills/{skill}/SKILL.md")
    skills_ok = len(missing_skills) == 0
    if not skills_ok:
        warnings.append(f"missing skill files/symlinks: {', '.join(missing_skills)}")

    ledger_cycles = 0
    unsynced_cycles: list[str] = []
    ledger_ok = True
    ledger_missing = False
    if ledger_path is not None:
        if not ledger_path.is_file():
            ledger_ok = False
            ledger_missing = True
            warnings.append(f"requested RSI cycle ledger does not exist: {ledger_path.name}")
        else:
            try:
                cycles = load_cycles(ledger_path)
            except (SIMValidationError, OSError) as exc:
                ledger_ok = False
                warnings.append(f"RSI cycle ledger validation failed: {exc}")
                cycles = []
            ledger_cycles = len(cycles)
            known_refs = {str(e.get("run_id") or "") for e in sim_entries} | {str(e.get("source_ref") or "") for e in sim_entries}
            for cyc in cycles:
                cid = cyc["cycle_id"]
                if cid not in known_refs and f"RSI/{cid}" not in known_refs:
                    unsynced_cycles.append(cid)
            if unsynced_cycles:
                warnings.append(
                    f"{len(unsynced_cycles)} RSI cycle(s) not synced to SIM ({', '.join(unsynced_cycles[:5])}); "
                    "run `python scripts/rsi_meta.py sync-sim`"
                )

    invalid_guard_refs: dict[str, str] = {}
    unguarded_universal_losses: list[str] = []
    for entry in sim_entries:
        sid = str(entry.get("id"))
        raw_ref = entry.get("guard_ref")
        ref_ok = False
        if raw_ref:
            ref_ok, reason = _validate_guard_ref_target(repo_root, raw_ref)
            if not ref_ok:
                invalid_guard_refs[sid] = reason
        if entry.get("scope") == "universal" and entry.get("verdict") == "loss" and not ref_ok:
            unguarded_universal_losses.append(sid)

    unguarded_universal_losses.sort()
    invalid_guard_refs = dict(sorted(invalid_guard_refs.items()))
    if invalid_guard_refs:
        sample = ", ".join(f"{sid} ({msg})" for sid, msg in list(invalid_guard_refs.items())[:3])
        warnings.append(
            f"{len(invalid_guard_refs)} SIM guard_ref(s) do not resolve to executable Python checks/tests ({sample})"
        )
    if unguarded_universal_losses:
        warnings.append(
            f"{len(unguarded_universal_losses)} universal SIM loss(es) have no verified executable guard_ref "
            f"({', '.join(unguarded_universal_losses[:5])}); add an automated guard and record its guard_ref"
        )

    # Guard gaps are advisory warnings and do not flip ok; missing/invalid explicit ledger fails closed.
    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "ok": sim_valid and skills_ok and ledger_ok and len(unsynced_cycles) == 0,
        "sim_valid": sim_valid,
        "sim_count": len(sim_entries),
        "skills_ok": skills_ok,
        "missing_skills": missing_skills,
        "ledger_ok": ledger_ok,
        "ledger_missing": ledger_missing,
        "ledger_cycles": ledger_cycles,
        "unsynced_cycles": unsynced_cycles,
        "unguarded_universal_losses": unguarded_universal_losses,
        "invalid_guard_refs": invalid_guard_refs,
        "warnings": warnings,
    }


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{lineno}: invalid JSON: {exc.msg}") from None
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:{lineno}: expected JSON object")
        rows.append(obj)
    return rows
