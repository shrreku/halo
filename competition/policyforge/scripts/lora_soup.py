#!/usr/bin/env python3
"""Exact LoRA adapter weight-space souping (linear average, TIES trimmed-sign merge, exact SVD).

Operates directly on PEFT `adapter_model.safetensors` + `adapter_config.json`:
  - Requires complete supported PEFT LoRA config fields (`peft_type == "LORA"`,
    `base_model_name_or_path`, `r`, `lora_alpha`, `target_modules`, `lora_dropout`,
    `bias`, `use_rslora`, `use_dora`, `rank_pattern`, `alpha_pattern`, `modules_to_save`)
    and verifies exact equivalence across all parent adapters (missing fields never compare equal).
  - Validates LoRA tensor A/B pairing, rank dimensions, finite input & post-cast values,
    and verifies written safetensors readability with the official `safetensors` reader.
  - Supports `linear` weighted average, `ties` (exact top-k trim with deterministic
    tie-breaking, weighted sign election, disjoint average), and `svd`: weight-space
    souping of `sum_i w_i * s_i * B_i @ A_i` via rank-stacking + thin-QR + compact SVD, with
    zero factor cross-terms. In fp64, before the cast to the parents' dtype, the result equals
    the target to machine precision at `--target-rank sum(r_i)` and is the Eckart-Young optimum
    at the default `--target-rank r` (which keeps `adapter_config.json` byte-identical). The
    final F16/BF16/F32 cast adds ordinary rounding (and subnormal flushing) on top; it is
    checked for finiteness only, not measured.
  - `--method svd` refuses embedding / non-linear LoRA tensors (e.g. `lora_embedding_A/B`) and
    any tensor that is neither a `lora_A`/`lora_B` pair nor a `modules_to_save` / bias weight.
  - `rank_pattern` / `alpha_pattern` follow PEFT's `get_pattern_key`: each key is a regex that
    must match a full dotted suffix of the module name (without `base_model.model.`), and the
    first key in insertion order wins, so parents must list patterns in the same order.
  - Writes `soup_manifest.json` with exact SHA-256 digests of every parent & output file.
    `svd_pre_cast_*_relative_truncation_error` is the fp64 rank-truncation error measured
    before the output dtype cast, not a post-quantization error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "policyforge-lora-soup-v2"
SUPPORTED_METHODS: tuple[str, ...] = ("linear", "ties", "svd")

REQUIRED_LORA_CONFIG_FIELDS: tuple[str, ...] = (
    "peft_type",
    "base_model_name_or_path",
    "r",
    "lora_alpha",
    "target_modules",
    "lora_dropout",
    "bias",
    "use_rslora",
    "use_dora",
    "rank_pattern",
    "alpha_pattern",
    "modules_to_save",
)

# Additional PEFT structural/scaling fields that must match exactly whenever present on any parent.
EXTRA_EQUIVALENCE_FIELDS: tuple[str, ...] = (
    "fan_in_fan_out",
    "layers_to_transform",
    "layers_pattern",
    "layer_replication",
    "megatron_config",
    "loftq_config",
    "eva_config",
    "corda_config",
    "task_type",
)

SVD_TRUNCATION_ERROR_SCOPE = (
    "fp64 pre-cast rank-truncation error ||T - T_r||_F / ||T||_F of each module's weight-space target; "
    "excludes rounding from the final F16/BF16/F32 cast"
)

# Singular values at or below this fraction of the module's uncancelled factor scale are exact zeros.
_SVD_ZERO_RTOL = 1e-14
_PEFT_SAVED_PREFIX = "base_model.model."

_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_target_modules(val: Any) -> Any:
    if isinstance(val, (list, tuple, set)):
        items = [str(x) for x in val]
        if not items or any(not x.strip() for x in items):
            raise ValueError("target_modules list must contain non-empty strings")
        return sorted(items)
    if isinstance(val, str) and val.strip():
        return val.strip()
    raise ValueError(f"target_modules must be a non-empty list of strings or regex string, got {val!r}")


def _normalize_modules_to_save(val: Any) -> list[str] | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple, set)):
        return sorted(str(x) for x in val)
    raise ValueError(f"modules_to_save must be null or a list of strings, got {val!r}")


def _normalize_pattern_dict(name: str, val: Any) -> dict[str, float | int]:
    if not isinstance(val, dict):
        raise ValueError(f"{name} must be a dict, got {type(val).__name__}")
    out: dict[str, float | int] = {}
    # Insertion order is semantic: PEFT's get_pattern_key returns the FIRST matching key.
    for k, v in val.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{name} keys must be non-empty strings")
        _compile_pattern_key(name, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
            raise ValueError(f"{name}[{k!r}] must be a positive finite number, got {v!r}")
        out[k] = int(v) if name == "rank_pattern" and float(v).is_integer() else float(v)
    return out


def _compile_pattern_key(name: str, key: str) -> re.Pattern[str]:
    try:
        return re.compile(rf"(.*\.)?({key})$")
    except re.error as exc:
        raise ValueError(f"{name} key {key!r} is not a valid PEFT pattern regex: {exc}") from exc


def _validate_and_normalize_lora_config(cfg: Any, adapter_dir: Path) -> dict[str, Any]:
    """Validate required PEFT LoRA fields (no missing fields allowed) and return canonical signature."""
    if not isinstance(cfg, dict):
        raise ValueError(f"{adapter_dir}: adapter_config.json must be a JSON object")

    missing = [k for k in REQUIRED_LORA_CONFIG_FIELDS if k not in cfg]
    if missing:
        raise ValueError(
            f"{adapter_dir}: adapter_config.json missing required LoRA fields: {', '.join(missing)}"
        )

    peft_type = cfg["peft_type"]
    if peft_type != "LORA":
        raise ValueError(f"{adapter_dir}: peft_type must be 'LORA', got {peft_type!r}")

    base_model = cfg["base_model_name_or_path"]
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError(f"{adapter_dir}: base_model_name_or_path must be a non-empty string, got {base_model!r}")

    r = cfg["r"]
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0:
        raise ValueError(f"{adapter_dir}: r must be a positive integer, got {r!r}")

    lora_alpha = cfg["lora_alpha"]
    if isinstance(lora_alpha, bool) or not isinstance(lora_alpha, (int, float)) or not math.isfinite(float(lora_alpha)) or float(lora_alpha) <= 0:
        raise ValueError(f"{adapter_dir}: lora_alpha must be a positive finite number, got {lora_alpha!r}")

    target_modules = _normalize_target_modules(cfg["target_modules"])

    lora_dropout = cfg["lora_dropout"]
    if isinstance(lora_dropout, bool) or not isinstance(lora_dropout, (int, float)) or not math.isfinite(float(lora_dropout)) or not (0.0 <= float(lora_dropout) < 1.0):
        raise ValueError(f"{adapter_dir}: lora_dropout must be a finite number in [0, 1), got {lora_dropout!r}")

    bias = cfg["bias"]
    if bias not in {"none", "all", "lora_only"}:
        raise ValueError(f"{adapter_dir}: bias must be one of 'none', 'all', 'lora_only', got {bias!r}")

    use_rslora = cfg["use_rslora"]
    if not isinstance(use_rslora, bool):
        raise ValueError(f"{adapter_dir}: use_rslora must be a boolean, got {use_rslora!r}")

    use_dora = cfg["use_dora"]
    if not isinstance(use_dora, bool):
        raise ValueError(f"{adapter_dir}: use_dora must be a boolean, got {use_dora!r}")

    rank_pattern = _normalize_pattern_dict("rank_pattern", cfg["rank_pattern"])
    alpha_pattern = _normalize_pattern_dict("alpha_pattern", cfg["alpha_pattern"])
    modules_to_save = _normalize_modules_to_save(cfg["modules_to_save"])

    sig: dict[str, Any] = {
        "peft_type": peft_type,
        "base_model_name_or_path": base_model.strip(),
        "r": r,
        "lora_alpha": float(lora_alpha),
        "target_modules": target_modules,
        "lora_dropout": float(lora_dropout),
        "bias": bias,
        "use_rslora": use_rslora,
        "use_dora": use_dora,
        # Ordered (key, value) lists: reordered patterns change PEFT's first-match result.
        "rank_pattern": list(rank_pattern.items()),
        "alpha_pattern": list(alpha_pattern.items()),
        "modules_to_save": modules_to_save,
    }
    for extra_key in EXTRA_EQUIVALENCE_FIELDS:
        if extra_key in cfg:
            sig[extra_key] = cfg[extra_key]
    return sig


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return np.left_shift(u16.astype(np.uint32), 16).view(np.float32)


def _f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def _validate_safetensors_standard_reader(path: Path, expected_keys: set[str] | None = None) -> None:
    """Verify safetensors binary structure using the official `safetensors` reader."""
    try:
        import safetensors  # type: ignore
    except ImportError:
        return
    raw = path.read_bytes()
    deserialized = safetensors.deserialize(raw)
    found_keys = {name for name, _info in deserialized}
    if expected_keys is not None and found_keys != expected_keys:
        raise ValueError(
            f"{path}: safetensors reader key mismatch: expected {sorted(expected_keys)[:5]}, got {sorted(found_keys)[:5]}"
        )
    # Also test safe_open header parsing
    with safetensors.safe_open(str(path), framework="numpy") as fh:
        open_keys = set(fh.keys())
        if expected_keys is not None and open_keys != expected_keys:
            raise ValueError(f"{path}: safe_open key mismatch")


def _load_safetensors_raw(path: Path) -> tuple[dict[str, tuple[np.ndarray, str]], dict[str, str]]:
    """Load safetensors into {key: (float64_array, original_dtype_tag)}, validating structure & finiteness."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: truncated safetensors file")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(f"{path}: invalid safetensors header length {header_len}")

    # Validate binary format via official safetensors reader when available
    _validate_safetensors_standard_reader(path)

    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")
    metadata = header.pop("__metadata__", {}) or {}
    data_buf = memoryview(raw)[8 + header_len :]

    dtype_map = {
        "F64": np.float64,
        "F32": np.float32,
        "F16": np.float16,
    }
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    for key, info in header.items():
        dtype_tag = str(info["dtype"])
        if dtype_tag not in _DTYPE_BYTES:
            raise ValueError(f"{path}: unsupported safetensors dtype {dtype_tag!r} for {key}")
        shape = tuple(int(d) for d in info["shape"])
        if any(d < 0 for d in shape):
            raise ValueError(f"{path}: negative shape dimension in {key}: {shape}")
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        expected_nbytes = int(np.prod(shape, dtype=np.int64)) * _DTYPE_BYTES[dtype_tag]
        if start < 0 or end < start or end > len(data_buf) or (end - start) != expected_nbytes:
            raise ValueError(
                f"{path}: invalid data_offsets {[start, end]} for {key} (expected {expected_nbytes} bytes)"
            )
        chunk = bytes(data_buf[start:end])
        if dtype_tag == "BF16":
            u16 = np.frombuffer(chunk, dtype="<u2").reshape(shape)
            arr = _bf16_u16_to_f32(u16).astype(np.float64)
        else:
            arr = np.frombuffer(chunk, dtype=dtype_map[dtype_tag]).reshape(shape).astype(np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{path}: non-finite values detected in input tensor {key!r}")
        tensors[key] = (arr, dtype_tag)
    if not tensors:
        raise ValueError(f"{path}: safetensors file contains no tensors")
    return tensors, {str(k): str(v) for k, v in metadata.items()}


def _cast_and_verify_finite(key: str, arr: np.ndarray, dtype_tag: str) -> bytes:
    """Cast to the target dtype, returning little-endian payload bytes.

    Checks finiteness before and after the cast only: rounding and subnormal flushing from the
    F16/BF16/F32 cast are neither measured nor bounded here.
    """
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"merged tensor {key!r} contains non-finite values before casting")
    if dtype_tag == "BF16":
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(f32)):
            raise ValueError(f"merged tensor {key!r} overflowed to non-finite when cast to F32/BF16")
        u16 = _f32_to_bf16_u16(f32)
        roundtrip = _bf16_u16_to_f32(u16)
        if not np.all(np.isfinite(roundtrip)):
            raise ValueError(f"merged tensor {key!r} overflowed to non-finite in BF16")
        return u16.astype("<u2").tobytes()
    if dtype_tag == "F16":
        with np.errstate(over="ignore", invalid="ignore"):
            f16 = np.ascontiguousarray(arr, dtype=np.float16)
        if not np.all(np.isfinite(f16)):
            raise ValueError(f"merged tensor {key!r} overflowed to non-finite when cast to F16")
        return f16.astype("<f2").tobytes()
    if dtype_tag == "F32":
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(f32)):
            raise ValueError(f"merged tensor {key!r} overflowed to non-finite when cast to F32")
        return f32.astype("<f4").tobytes()
    if dtype_tag == "F64":
        f64 = np.ascontiguousarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(f64)):
            raise ValueError(f"merged tensor {key!r} contains non-finite values in F64")
        return f64.astype("<f8").tobytes()
    raise ValueError(f"unsupported output dtype {dtype_tag!r}")


def _save_safetensors_raw(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write deterministic safetensors file preserving exact dtypes, validating finiteness & readability."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(sorted(metadata.items()))
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        arr, dtype_tag = tensors[key]
        payload = _cast_and_verify_finite(key, arr, dtype_tag)
        end = offset + len(payload)
        header[key] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(payload)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for ch in chunks:
            fh.write(ch)

    _validate_safetensors_standard_reader(path, expected_keys=set(tensors.keys()))


def _ties_merge_tensor(arrays: list[np.ndarray], weights: list[float], density: float) -> np.ndarray:
    """TIES-Merging: exact top-k magnitude trim with deterministic tie-breaking, sign election, disjoint avg."""
    if not math.isfinite(density) or not 0.0 < density <= 1.0:
        raise ValueError(f"TIES density must be in (0, 1], got {density}")
    trimmed: list[np.ndarray] = []
    for arr in arrays:
        if density >= 1.0 or arr.size == 0:
            trimmed.append(arr.copy())
            continue
        flat_abs = np.abs(arr).ravel()
        n = flat_abs.size
        k_keep = max(1, min(n, int(round(density * n))))
        if k_keep >= n:
            trimmed.append(arr.copy())
            continue
        # Stable descending sort by magnitude; deterministic tie-break prefers smaller flat index.
        order = np.argsort(-flat_abs, kind="mergesort")
        keep_mask = np.zeros(n, dtype=bool)
        keep_mask[order[:k_keep]] = True
        trimmed.append(np.where(keep_mask.reshape(arr.shape), arr, 0.0))

    signed_mass = np.zeros_like(trimmed[0], dtype=np.float64)
    for arr, w in zip(trimmed, weights, strict=True):
        signed_mass += w * arr
    elected_sign = np.sign(signed_mass)

    num = np.zeros_like(trimmed[0], dtype=np.float64)
    den = np.zeros_like(trimmed[0], dtype=np.float64)
    for arr, w in zip(trimmed, weights, strict=True):
        agree = (np.sign(arr) == elected_sign) & (elected_sign != 0)
        num += np.where(agree, w * arr, 0.0)
        den += np.where(agree, w, 0.0)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def _linear_merge_tensor(arrays: list[np.ndarray], weights: list[float]) -> np.ndarray:
    out = np.zeros_like(arrays[0], dtype=np.float64)
    for arr, w in zip(arrays, weights, strict=True):
        out += w * arr
    return out


def _peft_module_name(prefix: str) -> str:
    """Module name PEFT matches patterns against: the saved key prefix without ``base_model.model.``."""
    return prefix[len(_PEFT_SAVED_PREFIX) :] if prefix.startswith(_PEFT_SAVED_PREFIX) else prefix


def _get_pattern_key(name: str, pattern: dict[str, Any], prefix: str) -> str | None:
    """PEFT v0.22 ``get_pattern_key``: first key (insertion order) whose regex matches a dotted suffix."""
    module_name = _peft_module_name(prefix)
    for key in pattern:
        if _compile_pattern_key(name, key).match(module_name):
            return key
    return None


def _expected_alpha_for_prefix(prefix: str, ref_cfg: dict[str, Any]) -> float:
    alpha_pattern = ref_cfg.get("alpha_pattern") or {}
    key = _get_pattern_key("alpha_pattern", alpha_pattern, prefix)
    return float(alpha_pattern[key]) if key is not None else float(ref_cfg["lora_alpha"])


def _lora_scaling(alpha: float, rank: int, use_rslora: bool) -> float:
    """PEFT LoRA scaling: ``alpha / r`` (or ``alpha / sqrt(r)`` with rsLoRA)."""
    return float(alpha) / (math.sqrt(rank) if use_rslora else float(rank))


def _lora_pair_keys(keys: set[str]) -> list[tuple[str, str, str]]:
    """Return sorted ``(module_prefix, lora_A_key, lora_B_key)`` triples for every lora_A key."""
    out: list[tuple[str, str, str]] = []
    for a_key in sorted(keys):
        if ".lora_A." in a_key:
            b_key = a_key.replace(".lora_A.", ".lora_B.", 1)
            prefix = a_key.split(".lora_A.", 1)[0]
        elif a_key.startswith("lora_A."):
            b_key = "lora_B." + a_key[len("lora_A.") :]
            prefix = ""
        else:
            continue
        if b_key not in keys:
            raise ValueError(f"unpaired LoRA tensor {a_key!r}: missing {b_key!r}")
        out.append((prefix, a_key, b_key))
    return out


def _is_lora_factor_key(key: str) -> bool:
    return ".lora_A." in key or key.startswith("lora_A.") or ".lora_B." in key or key.startswith("lora_B.")


def unsupported_svd_lora_tensors(keys: set[str], cfg: dict[str, Any]) -> list[str]:
    """Tensor keys that exact SVD souping / spectral telemetry cannot handle as linear ``B @ A`` deltas.

    Returns any key with a ``lora_*`` segment other than ``lora_A`` / ``lora_B`` (``lora_embedding_A/B``,
    ``lora_magnitude_vector``, ...) and any non-LoRA tensor that is neither a ``modules_to_save``
    weight nor a bias (when ``bias != "none"``). Those two kinds are linear in weight space.
    """
    modules_to_save = [str(m) for m in (cfg.get("modules_to_save") or [])]
    allow_bias = cfg.get("bias", "none") != "none"
    bad: list[str] = []
    for key in sorted(keys):
        segments = key.split(".")
        if any(seg.startswith("lora_") and seg not in {"lora_A", "lora_B"} for seg in segments):
            bad.append(key)
        elif _is_lora_factor_key(key):
            continue
        elif any(f".{m}." in f".{key}." for m in modules_to_save):
            continue
        elif allow_bias and segments[-1] == "bias":
            continue
        else:
            bad.append(key)
    return bad


def require_svd_supported_tensors(keys: set[str], cfg: dict[str, Any], context: str) -> None:
    bad = unsupported_svd_lora_tensors(keys, cfg)
    if bad:
        raise ValueError(
            f"{context}: unsupported embedding/non-linear LoRA tensors {bad[:5]}"
            f"{' ...' if len(bad) > 5 else ''} ({len(bad)} total); only linear lora_A/lora_B pairs plus "
            "modules_to_save/bias weights can be handled"
        )


def _log_fro_norm(arr: np.ndarray) -> float:
    """Return ``log(||arr||_F)`` (or ``-inf`` if zero), immune to float64 overflow/underflow."""
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak == 0.0:
        return -math.inf
    return math.log(peak) + 0.5 * math.log(float(np.sum(np.square(arr / peak))))


def _log_factor_product_scale(scaling: float, b_mat: np.ndarray, a_mat: np.ndarray) -> float:
    """Return ``log(|scaling| * ||B||_F * ||A||_F)`` without intermediate float64 overflow/underflow."""
    s_abs = abs(float(scaling))
    if s_abs == 0.0:
        return -math.inf
    lb = _log_fro_norm(b_mat)
    la = _log_fro_norm(a_mat)
    if not (math.isfinite(lb) and math.isfinite(la)):
        return -math.inf
    return math.log(s_abs) + lb + la


def normalized_spectrum(sv: np.ndarray, log_ref_scale: float) -> tuple[float, np.ndarray] | None:
    """Return ``(s_max, sv / s_max)`` or ``None`` when the spectrum is an exact (cancelled) zero.

    ``log_ref_scale`` is ``log`` of the uncancelled factor scale (e.g. ``log(|s| * ||B||_F * ||A||_F)``),
    avoiding overflow when ``||B||_F * ||A||_F > 1.8e308``. Singular values at or below
    ``_SVD_ZERO_RTOL * ref_scale`` (compared in log-space) are fp64 cancellation noise and zeroed.
    """
    sv = np.clip(np.asarray(sv, dtype=np.float64), 0.0, None)
    if not np.all(np.isfinite(sv)):
        raise ValueError("non-finite singular values")
    if sv.size == 0 or not math.isfinite(log_ref_scale):
        return None
    log_tol = math.log(_SVD_ZERO_RTOL) + log_ref_scale
    s0 = float(sv[0])
    if s0 <= 0.0 or math.log(s0) <= log_tol:
        return None
    # Keep singular values strictly above tol in log-space (overflow/underflow safe)
    sv_clean = np.array([val if (val > 0.0 and math.log(val) > log_tol) else 0.0 for val in sv], dtype=np.float64)
    s_max = float(sv_clean[0])
    return s_max, sv_clean / s_max


def _svd_merge_lora_pair(
    b_list: list[np.ndarray],
    a_list: list[np.ndarray],
    weights: list[float],
    in_scalings: list[float],
    out_scaling: float,
    r_out: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact weight-space soup of one LoRA module via rank-stacking + thin-QR + compact SVD.

    ``B_stack @ A_stack == sum_i w_i * s_i * B_i @ A_i`` (no factor cross-terms). Returns
    ``(B_new, A_new, pre_cast_relative_truncation_error)`` with ``out_scaling * B_new @ A_new`` equal,
    in fp64, to the rank-``r_out`` Eckart-Young optimum (the full target, to machine precision, when
    ``r_out`` covers the stacked rank). Singular values at or below ``1e-12`` times the uncancelled
    scale ``max_i |w_i s_i| ||B_i||_F ||A_i||_F`` are exact zeros, so exact cancellation yields
    all-zero factors and error ``0.0``. Rank-deficient or zero modules are zero-padded to ``r_out``.
    """
    if not math.isfinite(out_scaling) or out_scaling <= 0.0:
        raise ValueError(f"output LoRA scaling must be finite positive, got {out_scaling}")
    b_stack = np.concatenate(
        [float(w) * float(s) * np.asarray(b, dtype=np.float64) for b, w, s in zip(b_list, weights, in_scalings, strict=True)],
        axis=1,
    )
    a_stack = np.concatenate([np.asarray(a, dtype=np.float64) for a in a_list], axis=0)
    out_features, in_features = b_stack.shape[0], a_stack.shape[1]

    b_new = np.zeros((out_features, r_out), dtype=np.float64)
    a_new = np.zeros((r_out, in_features), dtype=np.float64)
    log_ref_scale = max(
        _log_factor_product_scale(float(w) * float(s), np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64))
        for b, a, w, s in zip(b_list, a_list, weights, in_scalings, strict=True)
    )

    q_b, r_b = np.linalg.qr(b_stack, mode="reduced")
    q_a, r_a = np.linalg.qr(a_stack.T, mode="reduced")
    u_c, s_c, vt_c = np.linalg.svd(r_b @ r_a.T, full_matrices=False)

    spectrum = normalized_spectrum(s_c, log_ref_scale)
    if spectrum is None:
        return b_new, a_new, 0.0
    s_max, sv_n = spectrum
    keep = min(int(r_out), int(sv_n.shape[0]))
    total_n = float(np.sum(sv_n * sv_n))
    tail_n = float(np.sum(sv_n[keep:] * sv_n[keep:]))
    rel_err = math.sqrt(tail_n / total_n)

    s_sqrt = np.sqrt(s_max / out_scaling) * np.sqrt(sv_n[:keep])
    b_new[:, :keep] = (q_b @ u_c[:, :keep]) * s_sqrt[None, :]
    a_new[:keep, :] = s_sqrt[:, None] * (vt_c[:keep, :] @ q_a.T)
    if not (np.all(np.isfinite(b_new)) and np.all(np.isfinite(a_new))):
        raise ValueError("non-finite factors produced by SVD weight-space soup")
    return b_new, a_new, rel_err


def _expected_rank_for_prefix(prefix: str, ref_cfg: dict[str, Any]) -> int:
    rank_pattern = ref_cfg.get("rank_pattern") or {}
    key = _get_pattern_key("rank_pattern", rank_pattern, prefix)
    return int(rank_pattern[key]) if key is not None else int(ref_cfg["r"])


def _validate_lora_tensor_pairs_and_ranks(
    tensors: dict[str, tuple[np.ndarray, str]],
    ref_cfg: dict[str, Any],
    adapter_label: str,
) -> None:
    """Verify every lora_A tensor has a matching lora_B pair with 2-D rank matching adapter_config."""
    lora_a: dict[str, tuple[int, ...]] = {}
    lora_b: dict[str, tuple[int, ...]] = {}
    for key, (arr, _dt) in tensors.items():
        if ".lora_A." in key or key.startswith("lora_A."):
            prefix = key.replace(".lora_A.", ".__LORA__.").replace("lora_A.", "__LORA__.")
            lora_a[prefix] = arr.shape
        elif ".lora_B." in key or key.startswith("lora_B."):
            prefix = key.replace(".lora_B.", ".__LORA__.").replace("lora_B.", "__LORA__.")
            lora_b[prefix] = arr.shape

    if not lora_a and not lora_b:
        raise ValueError(f"{adapter_label}: no LoRA lora_A/lora_B tensors found in adapter_model.safetensors")

    only_a = sorted(set(lora_a) - set(lora_b))
    only_b = sorted(set(lora_b) - set(lora_a))
    if only_a or only_b:
        raise ValueError(
            f"{adapter_label}: unpaired LoRA tensors: missing_B={only_a[:5]}, missing_A={only_b[:5]}"
        )

    for pair_key, a_shape in sorted(lora_a.items()):
        b_shape = lora_b[pair_key]
        if len(a_shape) != 2 or len(b_shape) != 2:
            raise ValueError(f"{adapter_label}: LoRA pair {pair_key!r} must be 2-D, got A={a_shape}, B={b_shape}")
        mod_prefix = pair_key.split(".__LORA__.", 1)[0]
        exp_r = _expected_rank_for_prefix(mod_prefix, ref_cfg)
        if a_shape[0] != exp_r or b_shape[1] != exp_r:
            raise ValueError(
                f"{adapter_label}: LoRA rank mismatch for {mod_prefix!r}: "
                f"expected r={exp_r}, got A={a_shape} (A[0]={a_shape[0]}), B={b_shape} (B[1]={b_shape[1]})"
            )


def verify_adapter_compatibility(adapter_dirs: list[Path]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Ensure every parent adapter has complete, identical supported PEFT LoRA config fields."""
    if len(adapter_dirs) < 2:
        raise ValueError("lora_soup requires at least 2 parent adapters")
    configs: list[dict[str, Any]] = []
    signatures: list[dict[str, Any]] = []
    for adp in adapter_dirs:
        cfg_path = adp / "adapter_config.json"
        wt_path = adp / "adapter_model.safetensors"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing adapter_config.json in {adp}")
        if not wt_path.is_file():
            raise FileNotFoundError(f"missing adapter_model.safetensors in {adp}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        sig = _validate_and_normalize_lora_config(cfg, adp)
        configs.append(cfg)
        signatures.append(sig)

    ref_sig = signatures[0]
    for idx, sig in enumerate(signatures[1:], 1):
        if sig != ref_sig:
            diff_keys = sorted({k for k in set(ref_sig) | set(sig) if ref_sig.get(k) != sig.get(k)})
            raise ValueError(
                f"incompatible adapter_config.json between adapter 0 ({adapter_dirs[0]}) and "
                f"adapter {idx} ({adapter_dirs[idx]}) on keys {diff_keys}: {ref_sig} != {sig}"
            )
    if ref_sig["use_dora"]:
        raise ValueError("use_dora=True is not supported by linear/TIES/SVD LoRA weight-space souping")
    return configs[0], configs


def validate_svd_target_rank(
    target_rank: Any,
    *,
    ref_cfg: dict[str, Any],
    n_adapters: int,
    methods: Any,
) -> int | None:
    """Shared ``--target-rank`` contract for the CLI, the sweep planner and the materializer.

    ``None`` is always allowed. Otherwise requires ``"svd"`` in ``methods``, a plain ``int`` (no ``bool``,
    ``float`` or ``str``) in ``1 .. n_adapters * r``, and ``target_rank == r`` when ``rank_pattern`` is set.
    """
    if target_rank is None:
        return None
    method_list = (methods,) if isinstance(methods, str) else tuple(methods)
    if "svd" not in method_list:
        raise ValueError(f"target_rank is only valid with method 'svd', got methods={list(method_list)!r}")
    if isinstance(target_rank, bool) or not isinstance(target_rank, int) or target_rank <= 0:
        raise ValueError(f"target_rank must be a positive integer, got {target_rank!r}")
    r = int(ref_cfg["r"])
    max_rank = int(n_adapters) * r
    if target_rank > max_rank:
        raise ValueError(f"target_rank={target_rank} exceeds the stacked rank sum(r_i)={max_rank} of the parents")
    if target_rank != r and (ref_cfg.get("rank_pattern") or {}):
        raise ValueError(f"target_rank={target_rank} != r={r} is not supported for adapters with a non-empty rank_pattern")
    return target_rank


def soup_adapters(
    adapter_dirs: list[Path],
    weights: list[float],
    out_dir: Path,
    *,
    method: str = "linear",
    density: float = 0.5,
    normalize_weights: bool = True,
    target_rank: int | None = None,
) -> dict[str, Any]:
    """Merge PEFT LoRA adapters into out_dir and write soup_manifest.json with exact SHA-256 digests.

    ``method="svd"`` merges each LoRA module exactly in weight space; ``target_rank`` (default: the
    parents' ``r``) may range up to ``sum(r_i)``, where the reconstruction is exact to machine precision.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported soup method {method!r}; expected one of {SUPPORTED_METHODS}")
    if len(adapter_dirs) != len(weights):
        raise ValueError("adapter_dirs and weights must have equal length")
    if len(adapter_dirs) < 2:
        raise ValueError("at least 2 adapters are required")
    if any(isinstance(w, bool) or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("all adapter weights must be finite positive floats")

    resolved_dirs = [p.resolve() for p in adapter_dirs]
    ref_cfg, _all_cfgs = verify_adapter_compatibility(resolved_dirs)

    target_rank = validate_svd_target_rank(
        target_rank, ref_cfg=ref_cfg, n_adapters=len(resolved_dirs), methods=(method,)
    )
    r_override = target_rank if target_rank is not None and target_rank != int(ref_cfg["r"]) else None

    if normalize_weights:
        # Scale by the max weight before summing so e.g. [1e308, 1e308] -> [0.5, 0.5], not inf -> [0, 0].
        max_w = max(weights)
        scaled = [w / max_w for w in weights]
        scaled_total = sum(scaled)
        effective_weights = [w / scaled_total for w in scaled]
    else:
        effective_weights = list(weights)

    loaded: list[dict[str, tuple[np.ndarray, str]]] = []
    metadatas: list[dict[str, str]] = []
    parent_records: list[dict[str, Any]] = []
    for adp, raw_w, eff_w in zip(resolved_dirs, weights, effective_weights, strict=True):
        wt_path = adp / "adapter_model.safetensors"
        cfg_path = adp / "adapter_config.json"
        tensors, meta = _load_safetensors_raw(wt_path)
        _validate_lora_tensor_pairs_and_ranks(tensors, ref_cfg, str(adp))
        loaded.append(tensors)
        metadatas.append(meta)
        parent_records.append({
            "path": str(adp),
            "raw_weight": raw_w,
            "effective_weight": round(eff_w, 8),
            "adapter_model_sha256": _sha256_file(wt_path),
            "adapter_config_sha256": _sha256_file(cfg_path),
            "tensor_count": len(tensors),
        })

    ref_keys = set(loaded[0].keys())
    for idx, tensors in enumerate(loaded[1:], 1):
        if set(tensors.keys()) != ref_keys:
            missing = sorted(ref_keys - set(tensors.keys()))
            extra = sorted(set(tensors.keys()) - ref_keys)
            raise ValueError(
                f"tensor key mismatch in adapter {idx} ({resolved_dirs[idx]}): missing={missing[:5]}, extra={extra[:5]}"
            )
        for key in ref_keys:
            a0, dt0 = loaded[0][key]
            ai, dti = tensors[key]
            if a0.shape != ai.shape:
                raise ValueError(f"tensor shape mismatch for {key}: {a0.shape} != {ai.shape}")
            if dt0 != dti:
                raise ValueError(f"tensor dtype mismatch for {key}: {dt0} != {dti}")

    merged: dict[str, tuple[np.ndarray, str]] = {}
    svd_rel_errors: list[float] = []
    svd_keys: set[str] = set()
    if method == "svd":
        require_svd_supported_tensors(ref_keys, ref_cfg, "--method svd")
        use_rslora = bool(ref_cfg.get("use_rslora", False))
        for prefix, a_key, b_key in _lora_pair_keys(ref_keys):
            r_in = _expected_rank_for_prefix(prefix, ref_cfg)
            alpha = _expected_alpha_for_prefix(prefix, ref_cfg)
            r_out = int(r_override) if r_override is not None else r_in
            in_scaling = _lora_scaling(alpha, r_in, use_rslora)
            out_scaling = _lora_scaling(alpha, r_out, use_rslora)
            b_new, a_new, rel_err = _svd_merge_lora_pair(
                [t[b_key][0] for t in loaded],
                [t[a_key][0] for t in loaded],
                effective_weights,
                [in_scaling] * len(loaded),
                out_scaling,
                r_out,
            )
            merged[a_key] = (a_new, loaded[0][a_key][1])
            merged[b_key] = (b_new, loaded[0][b_key][1])
            svd_rel_errors.append(rel_err)
            svd_keys.update((a_key, b_key))

    for key in sorted(ref_keys - svd_keys):
        arrays = [tensors[key][0] for tensors in loaded]
        dtype_tag = loaded[0][key][1]
        if method == "ties":
            out_arr = _ties_merge_tensor(arrays, effective_weights, density)
        else:
            # linear method, and modules_to_save / bias tensors under svd (linear in weight space)
            out_arr = _linear_merge_tensor(arrays, effective_weights)
        if not np.all(np.isfinite(out_arr)):
            raise ValueError(f"non-finite output produced when merging {key!r}")
        merged[key] = (out_arr, dtype_tag)

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wt = out_dir / "adapter_model.safetensors"
    out_cfg = out_dir / "adapter_config.json"
    _save_safetensors_raw(out_wt, merged, metadata=metadatas[0])
    if r_override is None:
        shutil.copy2(resolved_dirs[0] / "adapter_config.json", out_cfg)
    else:
        # Rank changed: keep lora_alpha and declare r_out so PEFT scaling matches the factors written.
        # Never sort keys: alpha_pattern / rank_pattern order is PEFT's first-match precedence.
        cfg_out = json.loads((resolved_dirs[0] / "adapter_config.json").read_text(encoding="utf-8"))
        cfg_out["r"] = int(r_override)
        out_cfg.write_text(json.dumps(cfg_out, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "density": density if method == "ties" else None,
        "normalize_weights": normalize_weights,
        "peft_config_summary": {k: ref_cfg.get(k) for k in REQUIRED_LORA_CONFIG_FIELDS},
        "parent_adapters": parent_records,
        "output_adapter_model_sha256": _sha256_file(out_wt),
        "output_adapter_config_sha256": _sha256_file(out_cfg),
        "tensor_count": len(merged),
        "svd_target_rank": (int(r_override) if r_override is not None else int(ref_cfg["r"])) if method == "svd" else None,
        "svd_truncation_error_scope": SVD_TRUNCATION_ERROR_SCOPE if method == "svd" else None,
        "svd_pre_cast_mean_relative_truncation_error": (
            round(sum(svd_rel_errors) / len(svd_rel_errors), 12) if svd_rel_errors else (0.0 if method == "svd" else None)
        ),
        "svd_pre_cast_max_relative_truncation_error": (
            round(max(svd_rel_errors), 12) if svd_rel_errors else (0.0 if method == "svd" else None)
        ),
    }
    (out_dir / "soup_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _parse_adapter_weight_specs(specs: list[str]) -> tuple[list[Path], list[float]]:
    paths: list[Path] = []
    weights: list[float] = []
    for raw in specs:
        if ":" not in raw:
            raise ValueError(f"--adapter expects PATH:WEIGHT, got {raw!r}")
        path_str, weight_str = raw.rsplit(":", 1)
        paths.append(Path(path_str))
        weights.append(float(weight_str))
    return paths, weights


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter",
        action="append",
        help="Repeatable PATH:WEIGHT specification (e.g. --adapter ckptA:0.6 --adapter ckptB:0.4).",
    )
    parser.add_argument("--adapters", nargs="+", type=Path, help="Alternative list of adapter directories.")
    parser.add_argument("--weights", nargs="+", type=float, help="Matching weights when using --adapters.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for souped adapter.")
    parser.add_argument("--method", choices=SUPPORTED_METHODS, default="linear", help="Souping algorithm.")
    parser.add_argument("--density", type=float, default=0.5, help="Retained magnitude density for TIES (0 < d <= 1).")
    parser.add_argument("--no-normalize-weights", action="store_true", help="Use raw weights without summing to 1.")
    parser.add_argument(
        "--target-rank",
        type=int,
        default=None,
        help="Output LoRA rank for --method svd (default: parent r; up to sum(r_i) for an exact soup).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.adapter:
        adapter_dirs, weights = _parse_adapter_weight_specs(args.adapter)
    elif args.adapters and args.weights:
        adapter_dirs, weights = list(args.adapters), list(args.weights)
    else:
        raise SystemExit("provide either repeatable --adapter PATH:WEIGHT or --adapters ... --weights ...")

    manifest = soup_adapters(
        adapter_dirs,
        weights,
        args.out,
        method=args.method,
        density=args.density,
        normalize_weights=not args.no_normalize_weights,
        target_rank=args.target_rank,
    )
    print(json.dumps({
        "out": str(args.out),
        "method": manifest["method"],
        "tensor_count": manifest["tensor_count"],
        "svd_pre_cast_max_relative_truncation_error": manifest["svd_pre_cast_max_relative_truncation_error"],
        "output_adapter_model_sha256": manifest["output_adapter_model_sha256"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
