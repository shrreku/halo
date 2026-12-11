"""Stack a LoRA trained on a merged base+first-adapter model into one exact LoRA on the base.

Both adapters must share target modules and the scaling alpha/r. Concatenating A along the rank axis and B
along the input-rank axis gives B1 A1 + B2 A2 = [B1 B2][A1; A2], so the stacked rank-(r1 + r2) adapter
reproduces both deltas on the original base.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _scaling(config: dict) -> float:
    if config.get("use_rslora") or config.get("use_dora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("stacking supports plain LoRA with one rank and alpha")
    if config.get("modules_to_save"):
        raise ValueError("stacking does not support modules_to_save")
    return config["lora_alpha"] / config["r"]


def stack(first: dict, second: dict) -> dict:
    """Return the stacked tensors; inputs map PEFT keys to tensors."""
    import torch

    if first.keys() != second.keys():
        raise ValueError(f"adapter keys differ: {sorted(first.keys() ^ second.keys())[:4]}")
    out = {}
    for key in first:
        if ".lora_A." in key:
            out[key] = torch.cat([first[key], second[key].to(first[key].dtype)], dim=0)
        elif ".lora_B." in key:
            out[key] = torch.cat([first[key], second[key].to(first[key].dtype)], dim=1)
        else:
            raise ValueError(f"unexpected adapter tensor {key}")
    return out


def main(argv=None) -> int:
    from safetensors.torch import load_file, save_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True, help="adapter on the original base")
    parser.add_argument("--second", type=Path, required=True, help="adapter trained on base merged with --first")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    configs = [json.loads((path / "adapter_config.json").read_text()) for path in (args.first, args.second)]
    if _scaling(configs[0]) != _scaling(configs[1]):
        raise ValueError("adapters must share alpha/r")
    if set(configs[0]["target_modules"]) != set(configs[1]["target_modules"]):
        raise ValueError("adapters must share target modules")
    tensors = stack(*(load_file(str(path / "adapter_model.safetensors")) for path in (args.first, args.second)))
    rank = configs[0]["r"] + configs[1]["r"]
    config = {**configs[0], "r": rank, "lora_alpha": round(_scaling(configs[0]) * rank), "lora_dropout": 0.0,
              "inference_mode": True}
    args.out.mkdir(parents=True)
    save_file(tensors, str(args.out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (args.out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    sources = {name: hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
               for name, path in (("first", args.first), ("second", args.second))}
    (args.out / "stack.json").write_text(json.dumps({"sources": sources, "rank": rank}, indent=2) + "\n")
    print(json.dumps({"rank": rank, "tensors": len(tensors), **sources}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
