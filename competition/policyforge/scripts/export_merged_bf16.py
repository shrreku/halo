#!/usr/bin/env python3
"""Export a standalone exact-BF16 merged HF checkpoint from a base model + PEFT LoRA adapter.

Solves the Ministral-3 composite vLLM blocker (raw PEFT adapters on Mistral3ForConditionalGeneration
fail vLLM prefix resolution) while supporting any standard 2D linear PEFT LoRA checkpoint:

  1. Streams safetensors shard-by-shard in FP32 and folds `W + (B @ A) * (alpha / r)` to exact
     IEEE-754 round-to-nearest-even BF16 (no PyTorch GPU required; works on CPU or GPU hosts).
  2. Fails loudly on any unmatched adapter key, native 3D grouped expert LoRA, or zero-delta merge.
  3. Runs deterministic adapter-on vs adapter-off linear probe verification on every adapted weight.
  4. Preserves untouched tensors byte-for-byte, copies base config/tokenizer/template sidecars
     (stripping adapter_* files), and writes a SHA-256 `merge_manifest.json` so the merged
     directory loads cleanly in `vllm` without `--adapter`.

Usage:
    python3 scripts/export_merged_bf16.py \
        --base <base_model_dir> \
        --adapter <lora_adapter_dir> \
        --out <merged_bf16_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

MERGE_MANIFEST_SCHEMA_VERSION = "policyforge-bf16-merge-v1"
PEFT_PREFIX = "base_model.model."
_SIDECAR_SKIP_NAMES = frozenset({
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "merge_manifest.json",
})
_ADAPTER_SIDECAR_PREFER = (
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
_INKLING_PROJECTIONS = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "relative_position_bias": "wr_du",
    "o_proj": "wo_ud",
}
_INKLING_ATTN = re.compile(
    r"(?:model\.)?language_model\.layers\.(\d+)\.self_attn\.(\w+)\.linear"
)
_FLOAT_SAFETENSOR_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_weights_fingerprint(base_path: Path) -> str | None:
    """Match scripts/eval_fresh_blind.py::_weights_sha256 for --compare-base pairing verification."""
    if not base_path.is_dir():
        return None
    for candidate in ("merge_manifest.json", "model.safetensors.index.json"):
        fp = base_path / candidate
        if fp.is_file():
            return sha256_file(fp)
    shards = sorted(base_path.glob("*.safetensors"))
    if len(shards) == 1:
        return sha256_file(shards[0])
    if shards:
        h = hashlib.sha256()
        for shard in shards:
            size = shard.stat().st_size
            with shard.open("rb") as fh:
                prefix = fh.read(65536)
            h.update(f"{shard.name}:{size}:".encode("utf-8"))
            h.update(hashlib.sha256(prefix).digest())
        return h.hexdigest()
    return None


def fp32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Exact IEEE-754 round-to-nearest-even conversion from FP32 ndarray to packed BF16 bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, np.uint16(0x7FC0), bf16)
    return bf16.tobytes()


def raw_tensor_to_fp32(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw safetensors float payload (BF16/F16/F32/F64) into an FP32 ndarray."""
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(shape).copy()
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
    raise ValueError(f"unsupported safetensors dtype for float conversion: {dtype!r}")


def read_safetensors_raw(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Read a safetensors file into {key: {dtype, shape, data: bytes}} and metadata dict."""
    with path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        metadata = dict(header.pop("__metadata__", {}) or {})
        tensors: dict[str, dict[str, Any]] = {}
        for key, spec in header.items():
            start, end = spec["data_offsets"]
            fh.seek(data_offset + start)
            raw = fh.read(end - start)
            if len(raw) != (end - start):
                raise ValueError(f"truncated tensor payload for {key!r} in {path}")
            tensors[key] = {
                "dtype": str(spec["dtype"]),
                "shape": [int(d) for d in spec["shape"]],
                "data": raw,
            }
    return tensors, metadata


def write_safetensors_raw(
    path: Path,
    tensors: dict[str, dict[str, Any]],
    *,
    metadata: dict[str, str] | None = None,
) -> int:
    """Write {key: {dtype, shape, data: bytes}} in canonical safetensors binary format. Returns payload bytes."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    ordered_keys = sorted(tensors)
    offset = 0
    for key in ordered_keys:
        entry = tensors[key]
        raw = entry["data"]
        end = offset + len(raw)
        header[key] = {
            "dtype": str(entry["dtype"]),
            "shape": [int(d) for d in entry["shape"]],
            "data_offsets": [offset, end],
        }
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for key in ordered_keys:
            fh.write(tensors[key]["data"])
    return offset


def _load_base_shard_index(base_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Return (tensor_name -> shard_filename, ordered_shard_filenames) for a safetensors checkpoint."""
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map in {index_path}")
        shards = list(dict.fromkeys(weight_map.values()))
        for shard in shards:
            if not (base_dir / shard).is_file():
                raise FileNotFoundError(f"missing safetensors shard listed in index: {base_dir / shard}")
        return dict(weight_map), shards

    single = base_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            f"base directory must contain model.safetensors or model.safetensors.index.json: {base_dir}"
        )
    tensors, _ = read_safetensors_raw(single)
    return {k: "model.safetensors" for k in tensors}, ["model.safetensors"]


def _resolve_base_weight_key(module_path: str, base_keys: set[str]) -> str:
    """Resolve a PEFT module path (stripped of base_model.model.) to a unique base safetensors key."""
    candidates: list[str] = [f"{module_path}.weight"]
    if module_path.startswith("model."):
        candidates.append(f"{module_path.removeprefix('model.')}.weight")
    else:
        candidates.append(f"model.{module_path}.weight")
    if "model.language_model." in module_path:
        candidates.append(module_path.replace("model.language_model.", "language_model.model.", 1) + ".weight")
    if "language_model.model." in module_path:
        candidates.append(module_path.replace("language_model.model.", "model.language_model.", 1) + ".weight")

    inkling = _INKLING_ATTN.fullmatch(module_path)
    if inkling and inkling[2] in _INKLING_PROJECTIONS:
        candidates.append(f"model.llm.layers.{inkling[1]}.attn.{_INKLING_PROJECTIONS[inkling[2]]}.weight")

    unique_candidates = list(dict.fromkeys(candidates))
    matches = [c for c in unique_candidates if c in base_keys]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"ambiguous base weight match for adapter module {module_path!r}: {matches}")
    raise ValueError(
        f"adapter module {module_path!r} does not match any tensor in base checkpoint "
        f"(tried {unique_candidates})"
    )


def _scaling_for_module(module_path: str, adapter_cfg: dict[str, Any], rank: int) -> float:
    alpha_pattern = adapter_cfg.get("alpha_pattern") or {}
    alpha = float(adapter_cfg["lora_alpha"])
    for pattern, custom_alpha in alpha_pattern.items():
        if module_path.endswith(pattern) or pattern == module_path:
            alpha = float(custom_alpha)
            break
    if adapter_cfg.get("use_rslora"):
        return alpha / math.sqrt(rank)
    return alpha / float(rank)


def _load_lora_pairs(
    adapter_dir: Path, base_keys: set[str]
) -> tuple[dict[str, Any], dict[str, tuple[str, np.ndarray, np.ndarray, float]]]:
    """Load and validate all LoRA (A, B) weight pairs keyed by their resolved base tensor name."""
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing adapter_config.json in {adapter_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing adapter_model.safetensors in {adapter_dir}")

    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if adapter_cfg.get("peft_type") != "LORA":
        raise ValueError(f"only peft_type='LORA' is supported, got {adapter_cfg.get('peft_type')!r}")

    raw_tensors, _ = read_safetensors_raw(weights_path)
    raw_a: dict[str, np.ndarray] = {}
    raw_b: dict[str, np.ndarray] = {}
    for key, spec in raw_tensors.items():
        shape = tuple(spec["shape"])
        if len(shape) != 2:
            raise ValueError(
                f"unsupported {len(shape)}D LoRA tensor {key!r} (shape {shape}); "
                "native 3D grouped expert LoRA must be folded with merge_expert_lora_on_save: true"
            )
        arr = raw_tensor_to_fp32(spec["data"], spec["dtype"], shape)
        stripped = key.removeprefix(PEFT_PREFIX)
        if ".lora_A." in stripped:
            mod = stripped.split(".lora_A.", 1)[0]
            raw_a[mod] = arr
        elif ".lora_B." in stripped:
            mod = stripped.split(".lora_B.", 1)[0]
            raw_b[mod] = arr
        else:
            raise ValueError(f"unsupported non-LoRA adapter tensor key: {key!r}")

    if not raw_a or set(raw_a) != set(raw_b):
        missing_b = sorted(set(raw_a) - set(raw_b))
        missing_a = sorted(set(raw_b) - set(raw_a))
        raise ValueError(f"mismatched LoRA A/B pairs (missing_b={missing_b}, missing_a={missing_a})")

    resolved: dict[str, tuple[str, np.ndarray, np.ndarray, float]] = {}
    for mod in sorted(raw_a):
        a_arr, b_arr = raw_a[mod], raw_b[mod]
        rank = int(a_arr.shape[0])
        if b_arr.shape[1] != rank:
            raise ValueError(f"LoRA rank mismatch for {mod!r}: A={a_arr.shape} vs B={b_arr.shape}")
        base_key = _resolve_base_weight_key(mod, base_keys)
        scaling = _scaling_for_module(mod, adapter_cfg, rank)
        resolved[base_key] = (mod, a_arr, b_arr, scaling)

    return adapter_cfg, resolved


def _verify_linear_probe(
    base_weight: np.ndarray,
    merged_bf16_as_fp32: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    scaling: float,
    *,
    seed: int,
    n_probes: int = 4,
) -> dict[str, float]:
    """Verify exact adapter-on vs merged equivalence and adapter-off vs merged movement."""
    in_features = int(base_weight.shape[1])
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_probes, in_features)).astype(np.float32)

    y_off = x @ base_weight.T
    y_on = y_off + ((x @ lora_a.T) @ lora_b.T) * float(scaling)
    y_merged = x @ merged_bf16_as_fp32.T

    diff = y_on - y_merged
    on_max_abs = float(np.max(np.abs(diff)))
    on_denom = float(np.linalg.norm(y_on)) + 1e-12
    on_rel_l2 = float(np.linalg.norm(diff) / on_denom)

    off_delta_norm = float(np.linalg.norm(y_merged - y_off))
    weight_delta_norm = float(np.linalg.norm(merged_bf16_as_fp32 - base_weight))

    delta_w = (lora_b @ lora_a) * float(scaling)
    lora_delta_norm = float(np.linalg.norm(delta_w))
    base_bf16 = raw_tensor_to_fp32(fp32_to_bf16_bytes(base_weight), "BF16", base_weight.shape)
    actual_bf16_delta = merged_bf16_as_fp32 - base_bf16
    actual_bf16_delta_norm = float(np.linalg.norm(actual_bf16_delta))
    delta_dot = float(np.sum(actual_bf16_delta * delta_w))
    delta_retention_err = (
        float(np.linalg.norm(actual_bf16_delta - delta_w) / lora_delta_norm)
        if lora_delta_norm > 0.0
        else 0.0
    )
    delta_cosine = (
        float(delta_dot / (actual_bf16_delta_norm * lora_delta_norm))
        if actual_bf16_delta_norm > 0.0 and lora_delta_norm > 0.0
        else 0.0
    )
    delta_proj_ratio = (
        float(delta_dot / (lora_delta_norm * lora_delta_norm))
        if lora_delta_norm > 0.0
        else 0.0
    )
    nonzero_delta_frac = float(np.mean(actual_bf16_delta != 0.0))

    return {
        "on_vs_merged_max_abs": on_max_abs,
        "on_vs_merged_rel_l2": on_rel_l2,
        "off_vs_merged_output_l2": off_delta_norm,
        "off_vs_merged_weight_l2": weight_delta_norm,
        "lora_delta_l2": lora_delta_norm,
        "actual_bf16_delta_l2": actual_bf16_delta_norm,
        "delta_retention_err": delta_retention_err,
        "delta_cosine": delta_cosine,
        "delta_proj_ratio": delta_proj_ratio,
        "nonzero_delta_frac": nonzero_delta_frac,
    }


def _copy_sidecars(
    base_dir: Path, adapter_dir: Path, out_dir: Path, *, keep_base_tokenizer: bool = False,
) -> None:
    """Copy non-weight sidecars, allowing adapter tokenizer overrides by default."""
    if keep_base_tokenizer:
        for name in _ADAPTER_SIDECAR_PREFER:
            (out_dir / name).unlink(missing_ok=True)
        templates = out_dir / "chat_templates"
        if templates.exists():
            shutil.rmtree(templates)
        if (base_dir / "chat_templates").is_dir():
            shutil.copytree(base_dir / "chat_templates", templates)
    for item in sorted(base_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name in _SIDECAR_SKIP_NAMES or item.suffix == ".safetensors":
            continue
        shutil.copy2(item, out_dir / item.name)

    if not keep_base_tokenizer:
        for name in _ADAPTER_SIDECAR_PREFER:
            src = adapter_dir / name
            if src.is_file():
                shutil.copy2(src, out_dir / name)

    cfg_path = out_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if "torch_dtype" in cfg:
            cfg["torch_dtype"] = "bfloat16"
        if "dtype" in cfg:
            cfg["dtype"] = "bfloat16"
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def export_merged_bf16(
    base_dir: Path | str,
    adapter_dir: Path | str,
    out_dir: Path | str,
    *,
    probe_seed: int = 303,
    max_rel_l2_tol: float = 1.5e-2,
    max_delta_retention_err_tol: float | None = None,
    min_delta_proj_ratio: float | None = None,
    strict_bf16_retention: bool = False,
    allow_zero_delta: bool = False,
    cast_untouched_to_bf16: bool = False,
    keep_base_tokenizer: bool = False,
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into a base safetensors checkpoint in exact BF16 and verify."""
    explicit_max_error = max_delta_retention_err_tol is not None
    if max_delta_retention_err_tol is None:
        max_delta_retention_err_tol = 0.55 if strict_bf16_retention else 0.96
    if min_delta_proj_ratio is None and strict_bf16_retention:
        min_delta_proj_ratio = 0.80
    for threshold in (min_delta_proj_ratio, max_delta_retention_err_tol):
        if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
            raise ValueError("BF16 retention thresholds must be finite and nonnegative")
    base_path = Path(base_dir).resolve()
    adapter_path = Path(adapter_dir).resolve()
    out_path = Path(out_dir).resolve()

    if out_path == base_path or out_path == adapter_path:
        raise ValueError("output directory must be distinct from base and adapter directories")
    if not (base_path / "config.json").is_file():
        raise FileNotFoundError(f"missing config.json in base checkpoint: {base_path}")

    base_cfg = json.loads((base_path / "config.json").read_text(encoding="utf-8"))
    model_type = base_cfg.get("model_type")
    if model_type == "mistral3" and (base_cfg.get("text_config") or {}).get("model_type") == "ministral3":
        family = "ministral3_composite"
    else:
        family = str(model_type or "unknown")

    weight_map, shards = _load_base_shard_index(base_path)
    adapter_cfg, lora_map = _load_lora_pairs(adapter_path, set(weight_map))

    out_path.mkdir(parents=True, exist_ok=True)
    for stale in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        (out_path / stale).unlink(missing_ok=True)

    probe_results: list[dict[str, Any]] = []
    adapted_count = 0
    untouched_count = 0
    total_size_bytes = 0
    new_weight_map: dict[str, str] = {}

    for shard_name in shards:
        src_shard = base_path / shard_name
        dst_shard = out_path / shard_name
        raw_tensors, metadata = read_safetensors_raw(src_shard)
        tensors_out: dict[str, dict[str, Any]] = {}

        for key, spec in raw_tensors.items():
            shape = tuple(spec["shape"])
            if key in lora_map:
                mod_path, lora_a, lora_b, scaling = lora_map[key]
                if len(shape) != 2:
                    raise ValueError(f"expected 2D base weight for {key!r}, got shape {shape}")
                expected_shape = (int(lora_b.shape[0]), int(lora_a.shape[1]))
                if shape != expected_shape:
                    raise ValueError(
                        f"shape mismatch merging {mod_path!r} into {key!r}: "
                        f"base={shape} vs delta={expected_shape}"
                    )
                base_fp32 = raw_tensor_to_fp32(spec["data"], spec["dtype"], shape)
                merged_fp32 = base_fp32 + (lora_b @ lora_a) * float(scaling)
                merged_bf16_bytes = fp32_to_bf16_bytes(merged_fp32)
                merged_roundtrip = raw_tensor_to_fp32(merged_bf16_bytes, "BF16", shape)
                probe = _verify_linear_probe(
                    base_fp32,
                    merged_roundtrip,
                    lora_a,
                    lora_b,
                    scaling,
                    seed=probe_seed + adapted_count,
                )
                probe["key"] = key
                probe["module"] = mod_path
                probe_results.append(probe)
                tensors_out[key] = {"dtype": "BF16", "shape": list(shape), "data": merged_bf16_bytes}
                adapted_count += 1
            else:
                if cast_untouched_to_bf16 and spec["dtype"] in _FLOAT_SAFETENSOR_DTYPES and spec["dtype"] != "BF16":
                    arr_fp32 = raw_tensor_to_fp32(spec["data"], spec["dtype"], shape)
                    tensors_out[key] = {"dtype": "BF16", "shape": list(shape), "data": fp32_to_bf16_bytes(arr_fp32)}
                else:
                    tensors_out[key] = spec
                untouched_count += 1
            new_weight_map[key] = shard_name

        total_size_bytes += write_safetensors_raw(dst_shard, tensors_out, metadata=metadata or {"format": "pt"})

    if adapted_count != len(lora_map):
        raise RuntimeError(f"internal merge error: adapted {adapted_count} tensors, expected {len(lora_map)}")

    if len(shards) > 1 or (base_path / "model.safetensors.index.json").is_file():
        index_payload = {
            "metadata": {"total_size": total_size_bytes},
            "weight_map": dict(sorted(new_weight_map.items())),
        }
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    _copy_sidecars(base_path, adapter_path, out_path, keep_base_tokenizer=keep_base_tokenizer)

    max_on_abs = max(p["on_vs_merged_max_abs"] for p in probe_results)
    max_on_rel = max(p["on_vs_merged_rel_l2"] for p in probe_results)
    max_off_out = max(p["off_vs_merged_output_l2"] for p in probe_results)
    min_off_w = min(p["off_vs_merged_weight_l2"] for p in probe_results)
    max_off_w = max(p["off_vs_merged_weight_l2"] for p in probe_results)
    max_lora_delta_w = max(p["lora_delta_l2"] for p in probe_results)
    max_actual_bf16_delta_w = max(p["actual_bf16_delta_l2"] for p in probe_results)

    nonzero_probes = [p for p in probe_results if p["lora_delta_l2"] > 0.0] or probe_results
    worst_ret_probe = max(nonzero_probes, key=lambda p: p["delta_retention_err"])
    max_delta_ret_err = float(worst_ret_probe["delta_retention_err"])
    worst_delta_ret_key = str(worst_ret_probe["key"])
    mean_delta_ret_err = float(sum(p["delta_retention_err"] for p in nonzero_probes) / len(nonzero_probes))
    median_delta_ret_err = float(np.median([p["delta_retention_err"] for p in nonzero_probes]))
    min_delta_cosine = min(p["delta_cosine"] for p in nonzero_probes)
    mean_delta_cosine = float(sum(p["delta_cosine"] for p in nonzero_probes) / len(nonzero_probes))
    smallest_delta_proj_ratio = min(p["delta_proj_ratio"] for p in nonzero_probes)
    mean_delta_proj_ratio = float(sum(p["delta_proj_ratio"] for p in nonzero_probes) / len(nonzero_probes))
    mean_nonzero_delta_frac = float(sum(p["nonzero_delta_frac"] for p in nonzero_probes) / len(nonzero_probes))
    bf16_attenuation_warning = bool(
        not allow_zero_delta and (mean_delta_ret_err > 0.50 or max_delta_ret_err > 0.85)
    )

    check_error = not allow_zero_delta or explicit_max_error or strict_bf16_retention
    erased_delta = not allow_zero_delta and max_lora_delta_w > 0 and max_actual_bf16_delta_w == 0
    retention_passed = (
        not erased_delta
        and (not check_error or mean_delta_ret_err <= max_delta_retention_err_tol)
        and (min_delta_proj_ratio is None or mean_delta_proj_ratio >= min_delta_proj_ratio)
    )
    parity_passed = np.isfinite(max_on_rel) and max_on_rel <= max_rel_l2_tol
    has_update = allow_zero_delta or max_lora_delta_w != 0
    if bf16_attenuation_warning:
        print(
            f"[export_merged_bf16] WARNING: BF16 quantization attenuates LoRA delta "
            f"(mean_ret_err={mean_delta_ret_err:.4f}, max_ret_err={max_delta_ret_err:.4f} on {worst_delta_ret_key}, "
            f"mean_cos={mean_delta_cosine:.4f}, mean_proj={mean_delta_proj_ratio:.4f}); "
            "standalone BF16 checkpoint is recorded as its own evaluated artifact.",
            file=sys.stderr,
        )

    file_hashes: dict[str, str] = {}
    sidecars_and_weights = list(out_path.iterdir())
    if keep_base_tokenizer:
        sidecars_and_weights.extend((out_path / "chat_templates").rglob("*"))
    for file_path in sorted(sidecars_and_weights):
        if file_path.is_file() and file_path != out_path / "merge_manifest.json":
            file_hashes[file_path.relative_to(out_path).as_posix()] = sha256_file(file_path)

    manifest: dict[str, Any] = {
        "schema_version": MERGE_MANIFEST_SCHEMA_VERSION,
        "family": family,
        "dtype": "bfloat16",
        "base_name": base_path.name,
        "adapter_name": adapter_path.name,
        "base_config_sha256": sha256_file(base_path / "config.json"),
        "base_weights_sha256": base_weights_fingerprint(base_path),
        "adapter_config_sha256": sha256_file(adapter_path / "adapter_config.json"),
        "adapter_weights_sha256": sha256_file(adapter_path / "adapter_model.safetensors"),
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "use_rslora": bool(adapter_cfg.get("use_rslora", False)),
        "total_tensors": adapted_count + untouched_count,
        "adapted_tensors": adapted_count,
        "untouched_tensors": untouched_count,
        "shards": shards,
        "bf16_retention_gate": {
            "passed": retention_passed,
            "min_delta_proj_ratio": min_delta_proj_ratio,
            "max_delta_retention_err_tol": max_delta_retention_err_tol,
            "strict": strict_bf16_retention,
        },
        "verification": {
            "passed": bool(retention_passed and parity_passed and has_update),
            "probe_seed": probe_seed,
            "max_rel_l2_tol": max_rel_l2_tol,
            "max_delta_retention_err_tol": max_delta_retention_err_tol,
            "adapter_on_vs_merged_max_abs": round(max_on_abs, 8),
            "adapter_on_vs_merged_max_rel_l2": round(max_on_rel, 8),
            "adapter_off_vs_merged_max_output_l2": round(max_off_out, 8),
            "adapter_off_vs_merged_min_weight_l2": round(min_off_w, 8),
            "adapter_off_vs_merged_max_weight_l2": round(max_off_w, 8),
            "max_lora_delta_l2": round(max_lora_delta_w, 8),
            "max_actual_bf16_delta_l2": round(max_actual_bf16_delta_w, 8),
            "max_delta_retention_err": round(max_delta_ret_err, 6),
            "mean_delta_retention_err": round(mean_delta_ret_err, 6),
            "median_delta_retention_err": round(median_delta_ret_err, 6),
            "worst_delta_retention_key": worst_delta_ret_key,
            "min_delta_cosine": round(min_delta_cosine, 6),
            "mean_delta_cosine": round(mean_delta_cosine, 6),
            "min_delta_proj_ratio": round(smallest_delta_proj_ratio, 6),
            "mean_delta_proj_ratio": round(mean_delta_proj_ratio, 6),
            "mean_nonzero_delta_frac": round(mean_nonzero_delta_frac, 6),
            "bf16_attenuation_warning": bf16_attenuation_warning,
            "standalone_checkpoint": not (out_path / "adapter_config.json").exists(),
        },
        "files": file_hashes,
    }
    (out_path / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not retention_passed:
        detail = " All adapted weights rounded completely back to base BF16." if erased_delta else ""
        raise RuntimeError(
            f"BF16 delta retention check failed: mean_delta_retention_err={mean_delta_ret_err:.4f} "
            f"(max allowed {max_delta_retention_err_tol:g}), "
            f"mean_delta_proj_ratio={mean_delta_proj_ratio:.4f} (min required {min_delta_proj_ratio}). "
            f"See merge_manifest.json for the failed export receipt.{detail}"
        )
    if not parity_passed:
        raise RuntimeError(
            f"adapter-on vs merged BF16 probe failed: max_rel_l2={max_on_rel:.6g} vs tol={max_rel_l2_tol:.6g}"
        )
    if not has_update:
        raise RuntimeError(
            "adapter-off vs merged check failed: all adapted weights have zero delta (no-op adapter?)"
        )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Local base checkpoint directory")
    parser.add_argument("--adapter", type=Path, required=True, help="Local PEFT LoRA adapter directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for standalone BF16 merged checkpoint")
    parser.add_argument("--probe-seed", type=int, default=303, help="Deterministic seed for adapter-on/off probes")
    parser.add_argument("--max-rel-l2-tol", type=float, default=1.5e-2, help="Max relative L2 tolerance for BF16 merge")
    parser.add_argument(
        "--max-delta-retention-err", "--max-delta-retention-err-tol",
        dest="max_delta_retention_err_tol", type=float,
        help=(
            "Max allowed mean relative BF16 rounding error ||(M - W_bf16) - dW|| / ||dW|| across nonzero adapted "
            "tensors (default: 0.96; catches catastrophic >96%% BF16 erasure while allowing realistic lr=1e-5..2e-5 "
            "LLM LoRA updates with attenuation telemetry)"
        ),
    )
    parser.add_argument("--min-delta-proj-ratio", type=float, help="Minimum mean retained LoRA projection ratio")
    parser.add_argument("--strict-bf16-retention", action="store_true",
                        help="Default to projection ratio >= 0.80 and retention error <= 0.55")
    parser.add_argument("--allow-zero-delta", action="store_true", help="Allow merging an all-zero LoRA adapter")
    parser.add_argument(
        "--cast-untouched-to-bf16",
        action="store_true",
        help="Cast untouched floating-point tensors to BF16 (default preserves base dtypes)",
    )
    parser.add_argument("--keep-base-tokenizer", action="store_true",
                        help="Preserve tokenizer and chat template files from the base checkpoint")
    args = parser.parse_args(argv)

    manifest = export_merged_bf16(
        args.base,
        args.adapter,
        args.out,
        probe_seed=args.probe_seed,
        max_rel_l2_tol=args.max_rel_l2_tol,
        max_delta_retention_err_tol=args.max_delta_retention_err_tol,
        min_delta_proj_ratio=args.min_delta_proj_ratio,
        strict_bf16_retention=args.strict_bf16_retention,
        allow_zero_delta=args.allow_zero_delta,
        cast_untouched_to_bf16=args.cast_untouched_to_bf16,
        keep_base_tokenizer=args.keep_base_tokenizer,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
