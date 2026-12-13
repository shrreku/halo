#!/usr/bin/env python
"""Stock-Halo-1.3.0 CLI entrypoint for Method 1: Trace-CISPO (SBFL 2D Credit + CISPO/DAPO/GSPO/MaxRL + Anchor-KL).

Accepts a positional YAML config as ``argv[0]`` plus ``--key=value`` overrides, matching
Halo 1.3.0's ``scripts/training/grpo/offline.py`` conventions identically.
"""

from __future__ import annotations

import inspect
import logging
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
_SYNCED_HALO = HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent
_LOCAL_HALO = HERE.parent / "halo-private"
HALO_ROOT = _SYNCED_HALO if (_SYNCED_HALO / "scripts/training/grpo/offline.py").is_file() else _LOCAL_HALO
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HALO_ROOT) not in sys.path:
    sys.path.insert(0, str(HALO_ROOT))

from halo.callbacks.generate_examples import GenerateExamplesCallback  # noqa: E402
from halo.config_validation import reject_unsupported_args, require_finite, require_int  # noqa: E402
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # noqa: E402
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
import halo.data.chat_render as _halo_chat_render  # noqa: E402
import halo.data.vlm_detection as _halo_vlm_detection  # noqa: E402
import halo.trainers.grpo.offline.offline_rules as _halo_offline_rules  # noqa: E402
from halo.data.chat_render import render_chat_template  # noqa: E402
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs  # noqa: E402
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc  # noqa: E402
from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: E402
from halo.data.pipeline.text_rows import prepare_generative_row  # noqa: E402
from halo.data.render_columns import render_column_checks_across_ranks  # noqa: E402
from halo.data.vlm_detection import reject_image_columns  # noqa: E402
from halo.entrypoints.data_setup import (  # noqa: E402
    apply_vision_options,
    load_script_datasets,
    log_script_dataset_examples,
    resolve_preference_vlm_run,
)
from halo.entrypoints.model_setup import (  # noqa: E402
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_export_processor,
    load_model_and_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (  # noqa: E402
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype  # noqa: E402
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model  # noqa: E402
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation  # noqa: E402
from halo.model_loading.parallel.model_source import probe_checkpoint  # noqa: E402
from halo.model_loading.parallel.peft_setup import configure_adapter_training, wraps_in_peft_model  # noqa: E402
from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: E402
from halo.runtime.collectives import barrier  # noqa: E402
from halo.trainers.grpo.offline.offline_rules import (  # noqa: E402
    forwards_rows_alone,
    reject_unsupported_reference_input,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer  # noqa: E402

# Optional post-1.3.0 Halo helpers (absent in stock public.ecr.aws/whitecircle/halo:hopper-1.3.0).
warn_if_reply_misses_generation_prompt = getattr(_halo_chat_render, "warn_if_reply_misses_generation_prompt", None)
reject_preprocessed_pixel_columns = getattr(_halo_vlm_detection, "reject_preprocessed_pixel_columns", None)
reject_image_batches_cut_per_row = getattr(_halo_offline_rules, "reject_image_batches_cut_per_row", None)
reject_offline_vlm_parallelism = getattr(_halo_offline_rules, "reject_offline_vlm_parallelism", None)
try:
    from halo.data.render_columns import alias_images_column  # noqa: E402
except ImportError:  # pragma: no cover - stock Halo 1.3.0 compatibility
    alias_images_column = None

from policyforge.trainers.trace_cispo import TraceCISPOTrainer  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class TraceCISPOScriptArguments(OfflineGRPOScriptArguments):
    """Offline GRPO script arguments extended with Method 1 Trace-CISPO & Method 3 Anchor-KL fields."""

    trace_objective: Literal["cispo", "dapo", "gspo"] = field(
        default="cispo",
        metadata={"help": "Per-token RL objective: 'cispo', 'dapo', or 'gspo'."},
    )
    gspo_clip_mode: Literal["cispo", "dapo"] = field(
        default="cispo",
        metadata={"help": "Clipping rule for trace_objective='gspo' ('cispo' or 'dapo')."},
    )
    eps_low: float = field(default=0.20, metadata={"help": "Lower IS-ratio clip margin (1 - eps_low)."})
    eps_high: float = field(default=0.28, metadata={"help": "Upper IS-ratio clip margin (1 + eps_high)."})
    use_maxrl_advantages: bool = field(
        default=False,
        metadata={"help": "Recompute group advantages via MaxRL (r - mean_r) / max(mean_r, maxrl_eps)."},
    )
    maxrl_eps: float = field(default=1e-4, metadata={"help": "Minimum mean-reward floor for MaxRL advantages."})
    anchor_dataset: str | None = field(
        default=None,
        metadata={"help": "Optional JSONL/Parquet/HF anchor dataset for interleaved 0-VRAM Base-Logit Anchor-KL."},
    )
    anchor_kl_coef: float = field(default=0.0, metadata={"help": "Weight for interleaved Base-Logit Anchor-KL."})
    anchor_jsd_beta: float = field(default=0.5, metadata={"help": "Generalized JSD beta in [0, 1] for Anchor-KL."})
    anchor_temperature: float = field(default=1.0, metadata={"help": "Temperature for Anchor-KL JSD."})
    anchor_every_n_steps: int = field(default=1, metadata={"help": "Run Anchor-KL every N micro-steps."})
    anchor_batch_size: int = field(default=1, metadata={"help": "Per-device micro-batch size for Anchor-KL."})
    opsm_kl_threshold: float | None = field(
        default=None,
        metadata={"help": "Optional OPSM KL threshold (e.g., 0.05) masking off-policy negative rows."},
    )
    isr_veto_min: float | None = field(
        default=None,
        metadata={"help": "Optional minimum IS-ratio veto threshold (e.g., 1e-4)."},
    )
    luffy_beta: float = field(
        default=0.0,
        metadata={"help": "Optional LUFFY policy-shaping beta (e.g., 0.1) for off-policy injected rows."},
    )
    scale_kl_by_token_weights: bool = field(
        default=False,
        metadata={"help": "Scale per-token KL by token_weights to preserve local trust region."},
    )
    use_nora_init: bool = field(
        default=False,
        metadata={"help": "Apply NoRA unit-norm row initialization to trainable lora_A matrices."},
    )
    lora_ema_decay: float = field(
        default=0.0,
        metadata={"help": "Optional LoRA-EMA decay in (0, 1) (e.g., 0.95); 0 disables EMA."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(
            owner,
            ge=0,
            eps_low=self.eps_low,
            eps_high=self.eps_high,
            anchor_kl_coef=self.anchor_kl_coef,
        )
        require_finite(owner, gt=0, maxrl_eps=self.maxrl_eps, anchor_temperature=self.anchor_temperature)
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


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
    is_vlm: bool,
):
    if not TraceCISPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=is_vlm,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def _reject_image_batches_cut_per_row(
    args, offline_grpo_config, model_config, dist_args, parallelism_config, requested_attn
) -> None:
    checkpoint_config, _ = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    if checkpoint_config is None or not (
        offline_grpo_config.use_chunked_grpo_logprobs
        or forwards_rows_alone(offline_grpo_config, parallelism_config, checkpoint_config)
    ):
        return
    planned_attn = resolve_policy_attn_implementation(
        checkpoint_config,
        requested_attn,
        resolve_training_dtype(offline_grpo_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
        sinks_drawn=dist_args.init_from_scratch,
    )
    if reject_image_batches_cut_per_row is not None:
        reject_image_batches_cut_per_row(offline_grpo_config, checkpoint_config, planned_attn)


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        TraceCISPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="trace-cispo",
        trainer_cls=TraceCISPOTrainer,
    )
    parallelism_config = context.parallelism_config

    supports_vlm_offline = (
        "is_vlm" in inspect.signature(OfflineGRPOTrainer.__init__).parameters
        and hasattr(args, "images_field")
        and hasattr(args, "text_only_model")
    )
    conversation_field = getattr(args, "conversation_field", "prompt")
    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=conversation_field,
    )
    if supports_vlm_offline:
        if alias_images_column is not None:
            ds = alias_images_column(ds, args.images_field, str(args.dataset))
        is_vlm = resolve_preference_vlm_run(
            args, model_config, ds, text_only_model=args.text_only_model, method="Trace-CISPO"
        )
    else:
        is_vlm = False
    if is_vlm:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            if reject_preprocessed_pixel_columns is not None:
                reject_preprocessed_pixel_columns(ds, "Trace-CISPO")
        if reject_offline_vlm_parallelism is not None:
            reject_offline_vlm_parallelism(parallelism_config)
        reject_unsupported_args(
            "Trace-CISPO on image data",
            generate_eval_examples=args.generate_eval_examples,
            **template_column_kwargs(args),
        )
    else:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_image_columns(ds, "Trace-CISPO")

    if offline_grpo_config.policy_gradient_formulation != "reinforce":
        raise ValueError(
            "train_trace_cispo.py requires policy_gradient_formulation='reinforce' "
            f"(got {offline_grpo_config.policy_gradient_formulation!r}); set policy_gradient_formulation: reinforce in YAML."
        )
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=TraceCISPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    if is_vlm:
        _reject_image_batches_cut_per_row(
            args, offline_grpo_config, model_config, dist_args, parallelism_config, requested_attn
        )
        policy = load_policy_model(
            context, offline_grpo_config, model_config, args, vlm_run=is_vlm, attn_default=requested_attn
        )
        model, tokenizer = policy.model, policy.tokenizer
    else:
        model, tokenizer = load_model_and_tokenizer(
            context, offline_grpo_config, model_config, args, attn_default=requested_attn
        )

    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer) if is_vlm else tokenizer

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    if supports_vlm_offline:
        apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
        is_vlm=is_vlm,
    )

    log_model_info(model, tokenizer)
    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    if warn_if_reply_misses_generation_prompt is not None:
        warn_if_reply_misses_generation_prompt(processing_class)

    ds_processed = (
        ds
        if is_vlm
        else coordinated_map(
            ds,
            partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
            desc="Applying chat templates",
            **map_kwargs,
        )
    )

    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]
    anchor_dataset = _load_optional_anchor_dataset(args.anchor_dataset) if args.anchor_kl_coef > 0.0 else None

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    cb_kwargs: dict[str, object] = {
        "generate_callback": GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    }
    if "multimodal_rows" in inspect.signature(configure_balancing_and_build_callbacks).parameters:
        cb_kwargs["multimodal_rows"] = is_vlm
    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        **cb_kwargs,
    )
    if args.lora_ema_decay > 0.0:
        from policyforge.trainers.callbacks import LoRAEMACallback

        callbacks = list(callbacks) + [LoRAEMACallback(decay=args.lora_ema_decay, save_ema=True)]

    barrier()

    export_processor = None if is_vlm else load_export_processor(model_config, args, tokenizer)
    trainer_extra_kwargs: dict[str, object] = {}
    if supports_vlm_offline:
        trainer_extra_kwargs["is_vlm"] = is_vlm
    trainer = TraceCISPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        **trainer_extra_kwargs,
        trace_objective=args.trace_objective,
        gspo_clip_mode=args.gspo_clip_mode,
        eps_low=args.eps_low,
        eps_high=args.eps_high,
        use_maxrl_advantages=args.use_maxrl_advantages,
        maxrl_eps=args.maxrl_eps,
        anchor_dataset=anchor_dataset,
        anchor_kl_coef=args.anchor_kl_coef,
        anchor_jsd_beta=args.anchor_jsd_beta,
        anchor_temperature=args.anchor_temperature,
        anchor_every_n_steps=args.anchor_every_n_steps,
        anchor_batch_size=args.anchor_batch_size,
        opsm_kl_threshold=args.opsm_kl_threshold,
        isr_veto_min=args.isr_veto_min,
        luffy_beta=args.luffy_beta,
        scale_kl_by_token_weights=args.scale_kl_by_token_weights,
    )
    if args.use_nora_init:
        from policyforge.trainers.nora import apply_nora_unit_norm_init

        apply_nora_unit_norm_init(trainer.model)
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name="Trace-CISPO",
        extra_start_log=[
            f"modality: {'vlm' if is_vlm else 'text'}",
            f"trace_objective: {args.trace_objective} (eps_low={args.eps_low}, eps_high={args.eps_high})",
            f"anchor_kl_coef: {args.anchor_kl_coef}",
        ],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
