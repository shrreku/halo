"""Optional optimizer-step EMA for PEFT adapters."""
from pathlib import Path

try:
    from transformers import TrainerCallback
except ImportError:
    TrainerCallback = object


class LoRAEMACallback(TrainerCallback):
    def __init__(self, decay=0.95, save_ema=False):
        if not 0 <= decay < 1:
            raise ValueError("decay must be in [0,1)")
        self.decay = decay
        self.save_ema = save_ema
        self.shadow = {}

    @staticmethod
    def _unwrap(model):
        while hasattr(model, "module"):
            model = model.module
        return model

    @classmethod
    def _params(cls, model):
        unwrapped = cls._unwrap(model)
        return {
            name: p
            for name, p in unwrapped.named_parameters()
            if p.requires_grad
            and any(
                part.startswith("lora_") or part.endswith("_lora_A") or part.endswith("_lora_B")
                for part in name.split(".")
            )
        }

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.shadow = {n: p.detach().float().clone() for n, p in self._params(model).items()}
        if not self.shadow:
            raise ValueError("No trainable LoRA parameters")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        for name, p in self._params(model).items():
            self.shadow[name].lerp_(p.detach().float(), 1 - self.decay)

    def _save(self, path, model, state):
        if not self.save_ema:
            return
        unwrapped = self._unwrap(model)
        # Gather state_dict across ALL ranks first so FSDP2 never deadlocks!
        weights = unwrapped.state_dict()
        if state is None or state.is_world_process_zero:
            weights.update(self.shadow)
            unwrapped.save_pretrained(path / "ema_adapter", state_dict=weights)

    def on_save(self, args, state, control, model=None, **kwargs):
        self._save(Path(args.output_dir) / f"checkpoint-{state.global_step}", model, state)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        self._save(Path(args.output_dir), model, state)
