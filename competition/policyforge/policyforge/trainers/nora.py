"""NoRA initialization for standard PEFT linear adapters."""


def apply_nora_unit_norm_init(model, *, preserve_scale: bool = True):
    import torch
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_A" in name.split(".") and param.ndim == 2 and param.requires_grad:
                fp32 = param.float()
                scale = fp32.norm(dim=1).mean().clamp_min(1e-12) if preserve_scale else 1.0
                param.copy_(torch.nn.functional.normalize(fp32, dim=1) * scale)
    return model
