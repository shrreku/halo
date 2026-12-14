#!/usr/bin/env python3
"""Pure-PyTorch shard-by-shard streaming merger for gpt-oss-20b mixed (attn+experts) or attn-only LoRA adapters.

Reproduces Halo's halo/checkpoint/tools/adapter_stream_merge.py bit-for-bit on unsloth/gpt-oss-20b-BF16:
  - Linear LoRA (q_proj, k_proj, v_proj, o_proj):
        delta = (lora_B.float() @ lora_A.float()) * (alpha / r)
        merged = (base.float() + delta).to(base.dtype)
  - Native grouped EP Expert LoRA (gate_proj_gmm/up_proj_gmm/gate_up_proj, down_proj):
        delta = (expert_alpha / expert_r) * torch.bmm(lora_A.float(), lora_B.float())
        For INTERLEAVED_GLU (gpt_oss): gate_up_delta[..., ::2] = gate_delta; gate_up_delta[..., 1::2] = up_delta
        merged = (base.float() + delta).to(base.dtype)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

if __package__:
    from .export_merged_bf16 import MERGE_MANIFEST_SCHEMA_VERSION, base_weights_fingerprint, sha256_file, _copy_sidecars
else:
    from export_merged_bf16 import MERGE_MANIFEST_SCHEMA_VERSION, base_weights_fingerprint, sha256_file, _copy_sidecars

_PEFT_PREFIX = "base_model.model."
_LORA_WEIGHT_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<half>[AB])\.weight$")
_EXPERT_RE = re.compile(r"^(?P<layer>.+)\.experts\.(?P<attr>[^.]+)\.lora_(?P<half>[AB])$")


def _strip_peft_prefix(key: str) -> str:
    while key.startswith(_PEFT_PREFIX):
        key = key[len(_PEFT_PREFIX) :]
    return key


def _interleave_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out = torch.empty(*gate.shape[:-1], 2 * gate.shape[-1], device=gate.device, dtype=gate.dtype)
    out[..., ::2] = gate
    out[..., 1::2] = up
    return out


def merge_gptoss_adapter_streaming(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict:
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gptoss-merge-", dir=out_dir.parent) as temporary:
        staging = Path(temporary) / "checkpoint"
        manifest = _merge(base_dir, adapter_dir, staging)
        staging.rename(out_dir)
    return manifest


def _merge(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict:
    t0 = time.monotonic()
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter files in {adapter_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    if r <= 0 or not math.isfinite(alpha):
        raise ValueError("invalid linear LoRA scaling")
    if any(cfg.get(key) for key in ("use_dora", "fan_in_fan_out", "rank_pattern", "alpha_pattern")):
        raise ValueError("unsupported gpt-oss LoRA configuration")
    linear_scaling = (alpha / math.sqrt(r)) if use_rslora else (alpha / r)

    exp_cfg = cfg.get("ep_expert_lora") or cfg.get("expert_lora") or {}
    exp_r = int(exp_cfg.get("r", r))
    exp_alpha = float(exp_cfg.get("lora_alpha", exp_cfg.get("alpha", alpha)))
    exp_rslora = bool(exp_cfg.get("use_rslora", use_rslora))
    if exp_r <= 0 or not math.isfinite(exp_alpha):
        raise ValueError("invalid expert LoRA scaling")
    expert_scaling = (exp_alpha / math.sqrt(exp_r)) if exp_rslora else (exp_alpha / exp_r)

    ad_tensors = load_file(str(weights_path), device="cpu")
    linear_ab: dict[str, dict[str, torch.Tensor]] = {}
    expert_ab: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    if not ad_tensors:
        raise ValueError("empty gpt-oss LoRA adapter")
    for raw_k, t in ad_tensors.items():
        if not t.is_floating_point() or not torch.isfinite(t).all().item():
            raise ValueError(f"non-finite or invalid adapter tensor: {raw_k}")
        k = _strip_peft_prefix(raw_k)
        # Handle any ".default." infix if present
        k_clean = k.replace(".default.", ".")
        m_exp = _EXPERT_RE.match(k_clean)
        if m_exp:
            layer, attr, half = m_exp["layer"], m_exp["attr"], m_exp["half"]
            if attr not in {"gate_proj_gmm", "up_proj_gmm", "gate_proj", "up_proj", "gate_up_proj", "down_proj"}:
                raise ValueError(f"Unmatched expert tensor: {raw_k}")
            pair = expert_ab.setdefault(layer, {}).setdefault(attr, {})
            if half in pair or t.ndim != 3 or t.shape[2 if half == "A" else 1] != exp_r:
                raise ValueError(f"invalid or duplicate expert LoRA tensor: {raw_k}")
            pair[half] = t
            continue
        m_lin = _LORA_WEIGHT_RE.match(k_clean)
        if m_lin:
            mod, half = m_lin["module"], m_lin["half"]
            pair = linear_ab.setdefault(mod, {})
            if half in pair or t.ndim != 2 or t.shape[0 if half == "A" else 1] != r:
                raise ValueError(f"invalid or duplicate linear LoRA tensor: {raw_k}")
            pair[half] = t
            continue
        raise ValueError(f"Unsupported adapter tensor key in gpt-oss merger: {raw_k}")

    # Validate completeness
    for mod, ab in linear_ab.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"Incomplete linear LoRA halves for {mod}: {list(ab)}")
    for layer, attrs in expert_ab.items():
        gates = attrs.keys() & {"gate_proj_gmm", "gate_proj"}
        ups = attrs.keys() & {"up_proj_gmm", "up_proj"}
        if len(gates) > 1 or len(ups) > 1 or ("gate_up_proj" in attrs and (gates or ups)):
            raise ValueError(f"ambiguous grouped Gate/Up LoRA for {layer}")
        for attr, ab in attrs.items():
            if set(ab) != {"A", "B"}:
                raise ValueError(f"Incomplete expert LoRA halves for {layer}.experts.{attr}: {list(ab)}")

    # Pre-index linear weight keys -> (A, B)
    linear_target_keys = {f"{mod}.weight": ab for mod, ab in linear_ab.items()}
    # Pre-index expert target hub keys -> (layer, kind)
    expert_target_keys: dict[str, tuple[str, str]] = {}
    for layer, attrs in expert_ab.items():
        if any(a in attrs for a in ("gate_proj_gmm", "up_proj_gmm", "gate_proj", "up_proj", "gate_up_proj")):
            expert_target_keys[f"{layer}.experts.gate_up_proj"] = (layer, "gate_up_proj")
        if "down_proj" in attrs:
            expert_target_keys[f"{layer}.experts.down_proj"] = (layer, "down_proj")

    out_dir.mkdir()
    _copy_sidecars(base_dir, base_dir, out_dir, keep_base_tokenizer=True)
    if (base_dir / "model.safetensors.index.json").is_file():
        shutil.copy2(base_dir / "model.safetensors.index.json", out_dir)
    shards = sorted(base_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {base_dir}")

    folded_linear = 0
    folded_expert = 0
    total_tensors = 0
    non_finite = 0
    max_actual_bf16_delta = 0.0
    matched_linear: set[str] = set()
    matched_expert: set[str] = set()

    for sf in shards:
        sf_path = Path(sf)
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(sf_path), framework="pt", device="cpu") as reader:
            metadata = reader.metadata()
            for key in reader.keys():
                t = reader.get_tensor(key)
                total_tensors += 1
                delta = None
                if key in linear_target_keys:
                    ab = linear_target_keys[key]
                    # Compute exact fp32 fold identical to PEFT LoraLinear.merge (base.float() + (B @ A) * scaling)
                    delta = torch.matmul(ab["B"].float(), ab["A"].float()) * linear_scaling
                    if key in matched_linear or delta.shape != t.shape or t.dtype != torch.bfloat16:
                        raise ValueError(f"invalid BF16 linear target: {key}")
                    folded_linear += 1
                    matched_linear.add(key)
                elif key in expert_target_keys:
                    layer, hub_kind = expert_target_keys[key]
                    attrs = expert_ab[layer]
                    if hub_kind == "down_proj":
                        ab = attrs["down_proj"]
                        delta = expert_scaling * torch.bmm(ab["A"].float(), ab["B"].float())
                    else:
                        if "gate_up_proj" in attrs:
                            ab = attrs["gate_up_proj"]
                            delta = expert_scaling * torch.bmm(ab["A"].float(), ab["B"].float())
                        else:
                            g_key = "gate_proj_gmm" if "gate_proj_gmm" in attrs else "gate_proj"
                            u_key = "up_proj_gmm" if "up_proj_gmm" in attrs else "up_proj"
                            g_ab = attrs.get(g_key)
                            u_ab = attrs.get(u_key)
                            if g_ab is not None:
                                g_delta = expert_scaling * torch.bmm(g_ab["A"].float(), g_ab["B"].float())
                            if u_ab is not None:
                                u_delta = expert_scaling * torch.bmm(u_ab["A"].float(), u_ab["B"].float())
                            if g_ab is None:
                                g_delta = torch.zeros_like(u_delta)
                            if u_ab is None:
                                u_delta = torch.zeros_like(g_delta)
                            delta = _interleave_gate_up(g_delta, u_delta)
                    if key in matched_expert or delta.shape != t.shape or t.dtype != torch.bfloat16:
                        raise ValueError(f"Shape mismatch folding {key}: delta={tuple(delta.shape)} base={tuple(t.shape)}")
                    folded_expert += 1
                    matched_expert.add(key)

                if delta is not None:
                    base_fp32 = t.float()
                    t = (base_fp32 + delta).to(t.dtype)
                    actual_bf16_delta = (t.float() - base_fp32).abs().amax().item()
                    max_actual_bf16_delta = max(max_actual_bf16_delta, actual_bf16_delta)
                    del base_fp32, delta
                if t.is_floating_point() and not torch.isfinite(t).all().item():
                    non_finite += 1
                out_tensors[key] = t

        save_file(out_tensors, str(out_dir / sf_path.name), metadata=metadata or {"format": "pt"})
        del out_tensors

    missing_lin = sorted(set(linear_target_keys) - matched_linear)
    missing_exp = sorted(set(expert_target_keys) - matched_expert)
    if missing_lin or missing_exp:
        raise RuntimeError(f"Unmatched adapter keys! linear={missing_lin[:5]} expert={missing_exp[:5]}")
    if non_finite != 0:
        raise RuntimeError(f"Merged checkpoint contains {non_finite} non-finite tensors!")

    if not max_actual_bf16_delta > 0.0:
        raise RuntimeError("BF16 delta check failed: all adapted weights match the base after rounding")

    manifest = {
        "schema_version": MERGE_MANIFEST_SCHEMA_VERSION,
        "family": "gpt_oss",
        "dtype": "bfloat16",
        "base_name": base_dir.name,
        "adapter_name": adapter_dir.name,
        "base_config_sha256": sha256_file(base_dir / "config.json"),
        "base_weights_sha256": base_weights_fingerprint(base_dir),
        "adapter_config_sha256": sha256_file(cfg_path),
        "adapter_weights_sha256": sha256_file(weights_path),
        "lora_r": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "shards": [shard.name for shard in shards],
        "adapted_tensors": folded_linear + folded_expert,
        "untouched_tensors": total_tensors - folded_linear - folded_expert,
        "verification": {"passed": True, "standalone_checkpoint": True, "non_finite": non_finite,
                         "max_actual_bf16_delta": max_actual_bf16_delta},
        "files": {p.relative_to(out_dir).as_posix(): sha256_file(p)
                  for p in sorted(out_dir.rglob("*")) if p.is_file()},
        "total_tensors": total_tensors,
        "folded_linear": folded_linear,
        "folded_expert": folded_expert,
        "non_finite": non_finite,
        "linear_scaling": linear_scaling,
        "expert_scaling": expert_scaling,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", "--base-dir", dest="base_dir", type=Path, required=True)
    p.add_argument("--adapter", "--adapter-dir", dest="adapter_dir", type=Path, required=True)
    p.add_argument("--out", "--out-dir", dest="out_dir", type=Path, required=True)
    args = p.parse_args()
    info = merge_gptoss_adapter_streaming(args.base_dir, args.adapter_dir, args.out_dir)
    print(json.dumps(info, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
