#!/usr/bin/env python
"""Stock-Halo-1.3.0 CLI entrypoint for Method 2: Diff-KL-SMPO (Diff-Localized SMPO + 0-VRAM LoRA-Ref KL + Anchor-KL).

Accepts a positional YAML config as ``argv[0]`` plus ``--key=value`` overrides, matching
Halo 1.3.0's ``scripts/training/preference/smpo.py`` conventions identically.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
_SYNCED_HALO = HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent
_LOCAL_HALO = HERE.parent / "halo-private"
HALO_ROOT = _SYNCED_HALO if (_SYNCED_HALO / "scripts/training/preference/smpo.py").is_file() else _LOCAL_HALO
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HALO_ROOT) not in sys.path:
    sys.path.insert(0, str(HALO_ROOT))

from halo.config_validation import (  # noqa: E402
    reject_non_default_args,
    reject_unsupported_args,
    require_finite,
    require_int,
)
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.preference import SMPOConfig, SMPOScriptArguments  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.data.conversation import template_column_kwargs  # noqa: E402
from halo.entrypoints.data_setup import (  # noqa: E402
    apply_vision_options,
    load_script_datasets,
    prepare_script_preference_data,
    resolve_preference_vlm_run,
)
from halo.entrypoints.model_setup import (  # noqa: E402
    apply_max_length,
    apply_text_path_padding_side,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (  # noqa: E402
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training  # noqa: E402
from halo.runtime.collectives import barrier  # noqa: E402

from policyforge.trainers.diff_kl_smpo import DiffKLSMPOTrainer  # noqa: E402


@dataclass
class DiffKLSMPOScriptArguments(SMPOScriptArguments):
    """SMPO script arguments extended with Method 2 Diff-KL-SMPO & Method 3 Anchor-KL fields."""

    diff_weight: float = field(default=1.0, metadata={"help": "Weight for surgical diff tokens between chosen and rejected."})
    shared_weight: float = field(default=0.05, metadata={"help": "Weight for shared boilerplate tokens."})
    sft_diff_coef: float = field(default=0.25, metadata={"help": "Coefficient for localized chosen diff-NLL term."})
    ref_kl_coef: float = field(default=0.05, metadata={"help": "Coefficient for 0-VRAM disable_adapter() reference KL."})
    chosen_ref_kl_weight: float = field(default=1.0, metadata={"help": "Relative ref-KL weight on chosen tokens."})
    rejected_ref_kl_weight: float = field(default=0.25, metadata={"help": "Relative ref-KL weight on rejected tokens."})
    anchor_dataset: str | None = field(
        default=None,
        metadata={"help": "Optional JSONL/Parquet/HF anchor dataset for interleaved 0-VRAM Base-Logit Anchor-KL."},
    )
    anchor_kl_coef: float = field(default=0.0, metadata={"help": "Weight for interleaved Base-Logit Anchor-KL."})
    anchor_jsd_beta: float = field(default=0.5, metadata={"help": "Generalized JSD beta in [0, 1] for Anchor-KL."})
    anchor_temperature: float = field(default=1.0, metadata={"help": "Temperature for Anchor-KL JSD."})
    anchor_every_n_steps: int = field(default=1, metadata={"help": "Run Anchor-KL every N micro-steps."})
    anchor_batch_size: int = field(default=1, metadata={"help": "Per-device micro-batch size for Anchor-KL."})
    use_nora_init: bool = field(default=False, metadata={"help": "Apply NoRA unit-norm row init to trainable lora_A."})
    lora_ema_decay: float = field(default=0.0, metadata={"help": "Optional LoRA-EMA decay in (0, 1); 0 disables EMA."})

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, gt=0, diff_weight=self.diff_weight, anchor_temperature=self.anchor_temperature)
        require_finite(
            owner,
            ge=0,
            shared_weight=self.shared_weight,
            sft_diff_coef=self.sft_diff_coef,
            ref_kl_coef=self.ref_kl_coef,
            anchor_kl_coef=self.anchor_kl_coef,
        )
        require_finite(owner, ge=0, le=1, anchor_jsd_beta=self.anchor_jsd_beta)
        require_int(owner, ge=1, anchor_every_n_steps=self.anchor_every_n_steps, anchor_batch_size=self.anchor_batch_size)


def _load_optional_anchor_dataset(path_or_id: str | None):
    if not path_or_id:
        return None
    from datasets import load_dataset

    p = Path(path_or_id)
    if p.is_file():
        fmt = "parquet" if p.suffix == ".parquet" else "json"
        return load_dataset(fmt, data_files=str(p), split="train")
    return load_dataset(path_or_id, split="train")


def main():
    args, smpo_config, model_config, dist_args = parse_script_args(
        DiffKLSMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args, smpo_config, model_config, dist_args, script_prefix="diff-kl-smpo", trainer_cls=DiffKLSMPOTrainer
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(args, parallelism_config)
    is_vlm = resolve_preference_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, method="Diff-KL-SMPO"
    )
    if dist_args.context_parallel_size > 1 and is_vlm:
        raise ValueError("Diff-KL-SMPO VLM mode does not support Context Parallelism — drop --context_parallel_size.")
    if dist_args.pipeline_parallel_size > 1 and is_vlm:
        raise ValueError("Diff-KL-SMPO VLM mode does not support Pipeline Parallelism — drop --pipeline_parallel_size.")
    if is_vlm:
        reject_unsupported_args("Diff-KL-SMPO VLM mode", **template_column_kwargs(args))
        reject_non_default_args("Diff-KL-SMPO VLM mode", smpo_config, "truncation_mode")

    policy = load_policy_model(
        context,
        smpo_config,
        model_config,
        args,
        vlm_run=is_vlm,
        attn_default=default_padded_attn_implementation(
            model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
        ),
    )
    model = policy.model
    tokenizer = apply_max_length(smpo_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)

    log_model_info(model, tokenizer)

    prep_kwargs: dict[str, object] = {
        "is_vlm_data": is_vlm,
        "generation_max_prompt_length": smpo_config.max_prompt_length,
    }
    if "processing_class" in inspect.signature(prepare_script_preference_data).parameters:
        prep_kwargs["processing_class"] = processing_class
    train_dataset, eval_dataset, generate_callback = prepare_script_preference_data(
        args,
        smpo_config,
        ds,
        tokenizer,
        **prep_kwargs,
    )
    anchor_dataset = _load_optional_anchor_dataset(args.anchor_dataset) if args.anchor_kl_coef > 0.0 else None

    callbacks = configure_balancing_and_build_callbacks(
        args, smpo_config, model, context, generate_callback=generate_callback
    )
    if args.lora_ema_decay > 0.0:
        from policyforge.trainers.callbacks import LoRAEMACallback

        callbacks = list(callbacks) + [LoRAEMACallback(decay=args.lora_ema_decay, save_ema=True)]

    barrier()

    trainer = DiffKLSMPOTrainer(
        model=model,
        args=smpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=is_vlm,
        diff_weight=args.diff_weight,
        shared_weight=args.shared_weight,
        sft_diff_coef=args.sft_diff_coef,
        ref_kl_coef=args.ref_kl_coef,
        chosen_ref_kl_weight=args.chosen_ref_kl_weight,
        rejected_ref_kl_weight=args.rejected_ref_kl_weight,
        anchor_dataset=anchor_dataset,
        anchor_kl_coef=args.anchor_kl_coef,
        anchor_jsd_beta=args.anchor_jsd_beta,
        anchor_temperature=args.anchor_temperature,
        anchor_every_n_steps=args.anchor_every_n_steps,
        anchor_batch_size=args.anchor_batch_size,
    )
    if args.use_nora_init:
        from policyforge.trainers.nora import apply_nora_unit_norm_init

        apply_nora_unit_norm_init(trainer.model)
    run_trainer(
        trainer,
        context,
        method_name="Diff-KL-SMPO",
        extra_start_log=[
            f"modality: {'vlm' if is_vlm else 'text'}",
            f"diff_weight={args.diff_weight}, shared_weight={args.shared_weight}, "
            f"sft_diff_coef={args.sft_diff_coef}, ref_kl_coef={args.ref_kl_coef}",
            f"anchor_kl_coef: {args.anchor_kl_coef}",
        ],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
