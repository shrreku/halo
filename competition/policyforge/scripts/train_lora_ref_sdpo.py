#!/usr/bin/env python
"""Stock-Halo-1.3.0 CLI entrypoint for Method 4: LoRA-Ref C1-SDPO (0-VRAM disable_adapter() Reference KL).

Accepts a positional YAML config as ``argv[0]`` plus ``--key=value`` overrides, matching
Halo 1.3.0's ``scripts/training/distillation/self_distill.py`` conventions identically while
skipping frozen reference model loading when ``use_lora_disable_adapter_ref=True``.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

HERE = Path(__file__).resolve().parent
_SYNCED_HALO = HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent
_LOCAL_HALO = HERE.parent / "halo-private"
HALO_ROOT = _SYNCED_HALO if (_SYNCED_HALO / "scripts/training/distillation/self_distill.py").is_file() else _LOCAL_HALO
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HALO_ROOT) not in sys.path:
    sys.path.insert(0, str(HALO_ROOT))

from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel  # noqa: E402
from trl import SFTConfig  # noqa: E402

from halo.config_validation import reject_non_default_args, require_finite, require_int  # noqa: E402
from halo.configs.distillation import SelfDistillScriptArguments  # noqa: E402
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
import halo.data.chat_render as _halo_chat_render  # noqa: E402
import halo.entrypoints.model_setup as _halo_model_setup  # noqa: E402

warn_if_reply_misses_generation_prompt = getattr(_halo_chat_render, "warn_if_reply_misses_generation_prompt", None)
reject_fa4_varlen_request = getattr(_halo_model_setup, "reject_fa4_varlen_request", None)
from halo.data.collators.self_distill import (  # noqa: E402
    SelfDistillTextCollator,
    SelfDistillVLMDataCollator,
    audit_self_distill_row,
    confidence_normalizer,
    encode_self_distill_row,
    format_field_names,
    privileged_hint,
    teacher_history,
)
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc  # noqa: E402
from halo.data.pipeline.text_rows import text_render_kwargs  # noqa: E402
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset  # noqa: E402
from halo.data.render_columns import reject_missing_render_column, render_column_checks_across_ranks  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402
from halo.entrypoints.data_setup import (  # noqa: E402
    apply_vision_options,
    disable_trl_dataset_prep,
    load_script_datasets,
    log_script_dataset_examples,
    reject_trl_dataset_prep_args,
    resolve_vlm_run,
)
from halo.entrypoints.model_setup import (  # noqa: E402
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    plan_row_attention,
)
from halo.entrypoints.script import (  # noqa: E402
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype  # noqa: E402
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model  # noqa: E402
from halo.model_loading.parallel.peft_setup import configure_adapter_training  # noqa: E402
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows  # noqa: E402
from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: E402
from halo.runtime.collectives import barrier  # noqa: E402
from halo.runtime.filesystem import hub_metadata_main_first  # noqa: E402
from halo.runtime.ranks import is_global_main_process  # noqa: E402
from halo.trainers.distillation.divergences import verify_same_token_ids  # noqa: E402

from policyforge.trainers.lora_ref_sdpo import LoRARefSelfDistillationTrainer  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass
class LoRARefSDPOScriptArguments(SelfDistillScriptArguments):
    """Self-distillation script arguments extended with Method 4 0-VRAM LoRA reference KL."""

    reference_kl_loss: Literal["reverse_kl", "forward_kl", "unnormalized_kl", "jensen_shannon"] = field(
        default="unnormalized_kl",
        metadata={
            "help": "Reference-policy regularizer: 'unnormalized_kl' (k3/UKL), 'reverse_kl', "
            "'forward_kl', or 'jensen_shannon' (with reference_kl_jsd_beta)."
        },
    )
    use_lora_disable_adapter_ref: bool = field(
        default=True,
        metadata={
            "help": "Compute reference_kl_coef via torch.no_grad() + unwrapped.disable_adapter() "
            "instead of loading a second frozen base model (saves 50-60 GB VRAM)."
        },
    )
    reference_kl_jsd_beta: float = field(
        default=0.5,
        metadata={"help": "Generalized JSD beta in [0, 1] when reference_kl_loss='jensen_shannon'."},
    )
    anchor_dataset: str | None = field(
        default=None,
        metadata={"help": "Optional JSONL/Parquet/HF anchor dataset for interleaved 0-VRAM Base-Logit Anchor-KL."},
    )
    anchor_kl_coef: float = field(default=0.0, metadata={"help": "Weight for interleaved Base-Logit Anchor-KL."})
    anchor_jsd_beta: float = field(default=0.5, metadata={"help": "Generalized JSD beta in [0, 1] for Anchor-KL."})
    anchor_temperature: float = field(default=1.0, metadata={"help": "Temperature for Anchor-KL JSD."})
    anchor_every_n_steps: int = field(default=1, metadata={"help": "Run Anchor-KL every N micro-steps."})
    anchor_batch_size: int = field(default=1, metadata={"help": "Per-device micro-batch size for Anchor-KL."})

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_finite(owner, ge=0, anchor_kl_coef=self.anchor_kl_coef)
        require_finite(owner, gt=0, anchor_temperature=self.anchor_temperature)
        require_finite(
            owner,
            ge=0,
            le=1,
            reference_kl_jsd_beta=self.reference_kl_jsd_beta,
            anchor_jsd_beta=self.anchor_jsd_beta,
        )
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


def _require_privileged_columns(ds, args) -> None:
    if args.confidence_field:
        reject_missing_render_column(ds, str(args.dataset), "confidence_field", args.confidence_field)
    if args.sdpg_beta_base == 0.0:
        return
    fields_map = SelfDistillScriptArguments.HINT_SLOT_FIELDS
    named = format_field_names(args.sdpg_hint_template)
    columns = {slot: getattr(args, f) for slot, f in fields_map.items() if slot in named and getattr(args, f)}
    for slot, column in columns.items():
        reject_missing_render_column(ds, str(args.dataset), fields_map[slot], column)
    train = ds["train"]
    values = [train[column] for column in columns.values()]
    hintless = sum(
        privileged_hint(args.sdpg_hint_template, **dict(zip(columns, row, strict=True))) is None
        for row in zip(*values, strict=True)
    )
    if hintless and is_global_main_process():
        logger.warning(
            "%s of %s train rows leave a slot of sdpg_hint_template blank (%s).",
            hintless,
            len(train),
            sorted(columns.values()),
        )


def _confidence_normalizer(train_dataset, eval_dataset, args) -> float | None:
    if args.confidence_field is None:
        return None
    return confidence_normalizer(train_dataset, eval_dataset, args.confidence_field, args.confidence_power)


def _encode_text_rows(collator, dataset, split: str, num_proc, keep: tuple[str, ...]):
    return coordinated_map(
        dataset,
        encode_self_distill_row,
        desc=f"Tokenizing self-distill {split} rows",
        num_proc=num_proc,
        remove_columns=[column for column in dataset.column_names if column not in keep],
        fn_kwargs={"collator": collator},
        cache_key_extras=collator.cache_signature(),
    )


def _audit_rows(collator, train_dataset, eval_dataset, num_proc) -> None:
    for split, dataset in (("train", train_dataset), ("eval", eval_dataset)):
        if dataset is not None:
            coordinated_map(
                dataset,
                audit_self_distill_row,
                desc=f"Auditing self-distill {split} rows",
                num_proc=num_proc,
                remove_columns=dataset.column_names,
                fn_kwargs={"collator": collator},
                cache_key_extras=collator.cache_signature(),
            )


def _build_text_dataset_and_collator(
    ds, args, tokenizer, max_length, model_config, generation_config, num_proc, hint_template
):
    if warn_if_reply_misses_generation_prompt is not None:
        warn_if_reply_misses_generation_prompt(tokenizer)
    train_dataset = ds["train"]
    eval_dataset = ds.get("test")
    collator = SelfDistillTextCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        hint_template=hint_template,
        answer_field=args.sdpg_answer_field,
        solution_field=args.privileged_solution_field,
        confidence_field=args.confidence_field,
        confidence_power=args.confidence_power,
        confidence_normalizer=_confidence_normalizer(train_dataset, eval_dataset, args),
        response_prompt_template=args.assistant_message_template if args.train_on_completions_only else None,
        train_on_completions_only=args.train_on_completions_only,
        model_config=model_config,
        generation_config=generation_config,
        **text_render_kwargs(args),
    )
    keep = (args.confidence_field,) if args.confidence_field else ()
    return (
        _encode_text_rows(collator, train_dataset, "train", num_proc, keep),
        None if eval_dataset is None else _encode_text_rows(collator, eval_dataset, "eval", num_proc, keep),
        collator,
    )


def _build_vlm_dataset_and_collator(
    ds, args, processor, tokenizer, max_length, num_proc, model_config, generation_config, hint_template
):
    privileged = tuple(f for f in (args.sdpg_answer_field, args.privileged_solution_field, args.confidence_field) if f)
    hint_kwargs = {"answer_field": args.sdpg_answer_field, "solution_field": args.privileged_solution_field}
    measured_history = (
        None if hint_template is None else partial(teacher_history, hint_template=hint_template, **hint_kwargs)
    )
    ds = prepare_vlm_dataset(
        ds,
        args,
        processor,
        tokenizer,
        max_length,
        num_proc,
        eos_token_ids=resolve_eos_token_ids(tokenizer, model_config, generation_config),
        keep=privileged,
        desc="Processing VLM self-distillation dataset",
        measured_history=measured_history,
    )
    collator = SelfDistillVLMDataCollator(
        processor,
        tokenizer,
        max_length,
        response_prompt_template=args.assistant_message_template if args.train_on_completions_only else None,
        train_on_completions_only=args.train_on_completions_only,
        hint_template=hint_template,
        confidence_field=args.confidence_field,
        confidence_power=args.confidence_power,
        confidence_normalizer=_confidence_normalizer(ds["train"], ds.get("test"), args),
        model_config=model_config,
        generation_config=generation_config,
        **hint_kwargs,
    )
    _audit_rows(collator, ds["train"], ds.get("test"), num_proc)
    return ds["train"], ds.get("test"), collator


def _uses_lora_disable_adapter_ref(args, model_config) -> bool:
    if not args.use_lora_disable_adapter_ref or args.reference_kl_coef <= 0:
        return False
    if args.reference_model_name_or_path and args.reference_model_name_or_path != model_config.model_name_or_path:
        raise ValueError(
            "use_lora_disable_adapter_ref=True uses the live policy's unadapted base weights as the KL anchor, "
            f"so reference_model_name_or_path ({args.reference_model_name_or_path!r}) cannot differ from "
            f"model_name_or_path ({model_config.model_name_or_path!r}). Set use_lora_disable_adapter_ref: false "
            "or drop reference_model_name_or_path."
        )
    return True


def _find_separate_reference(args, model_config) -> str | None:
    if _uses_lora_disable_adapter_ref(args, model_config):
        return None
    ref_path = args.reference_model_name_or_path or model_config.model_name_or_path
    if args.reference_kl_coef <= 0 or ref_path == model_config.model_name_or_path:
        return None
    return ref_path


def _require_reference_token_ids(args, model_config) -> None:
    ref_path = _find_separate_reference(args, model_config)
    if ref_path is None:
        return

    def fetch(local_files_only: bool):
        options = {"trust_remote_code": model_config.trust_remote_code, "local_files_only": local_files_only}
        return (
            AutoTokenizer.from_pretrained(
                model_config.model_name_or_path, revision=model_config.model_revision, **options
            ),
            AutoTokenizer.from_pretrained(ref_path, **options),
        )

    verify_same_token_ids(*hub_metadata_main_first("reference_tokenizers", fetch))


def _fetch_reference_config(ref_path: str, model_config) -> PretrainedConfig:
    def fetch(local_files_only: bool):
        return AutoConfig.from_pretrained(
            ref_path, trust_remote_code=model_config.trust_remote_code, local_files_only=local_files_only
        )

    return hub_metadata_main_first("reference_config", fetch)


def _reject_fa4_reference_request(args, model_config, sft_config, plan) -> None:
    ref_path = _find_separate_reference(args, model_config)
    if ref_path is None or reject_fa4_varlen_request is None or not hasattr(plan, "varlen_rows"):
        return
    reject_fa4_varlen_request(
        model_config,
        model_config.attn_implementation or plan.attn_default,
        varlen_rows=plan.varlen_rows,
        dtype=resolve_training_dtype(sft_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks),
        checkpoint_config=_fetch_reference_config(ref_path, model_config),
    )


def _load_sdpg_reference(
    *, args, model_config, sft_config, tokenizer, is_vlm: bool, attn_default: str | None
) -> PreTrainedModel | None:
    if args.reference_kl_coef <= 0 or _uses_lora_disable_adapter_ref(args, model_config):
        return None
    ref_path = args.reference_model_name_or_path or model_config.model_name_or_path
    reference_model = load_frozen_reference_model(
        args,
        model_config,
        sft_config,
        tokenizer,
        ref_path,
        is_vlm=is_vlm,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )
    if is_global_main_process():
        logger.info("Loaded frozen reference model from '%s' (alpha=%s)", ref_path, args.reference_kl_coef)
    return reference_model


def main(*, trainer_cls=LoRARefSelfDistillationTrainer, extra_callbacks=()):
    args, sft_config, model_config, distributed_args = parse_script_args(
        LoRARefSDPOScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )

    if args.reference_kl_coef <= 0:
        reject_non_default_args(
            "LoRA-Ref SDPO with reference anchor off (reference_kl_coef <= 0)",
            args,
            "reference_model_name_or_path",
            "reference_kl_loss",
        )
    if args.confidence_field is None:
        reject_non_default_args(
            "LoRA-Ref SDPO without a confidence_field", args, "confidence_power", "confidence_weight_opd"
        )
    if args.sdpg_beta_base == 0:
        still_read = {"sdpg_beta_base", "sdpg_temperature"} if args.reference_kl_coef > 0 else {"sdpg_beta_base"}
        reject_non_default_args(
            "LoRA-Ref SDPO with the OPD term off (sdpg_beta_base: 0)",
            args,
            *args.sdpg_field_names(exclude=frozenset(still_read)),
            "sdpg_answer_field",
            "privileged_solution_field",
            "confidence_weight_opd",
            "opd_exclude_eos",
        )
    if sft_config.loss_type not in ("nll", "chunked_nll"):
        raise ValueError(
            f"loss_type={sft_config.loss_type!r} is not implemented for self-distillation; remove loss_type from YAML."
        )
    if sft_config.packing or sft_config.padding_free:
        raise ValueError("packing / padding_free are not supported for self-distillation; remove them from YAML.")
    reject_trl_dataset_prep_args("LoRA-Ref SDPO", sft_config, "eval_packing")

    sft_config.remove_unused_columns = False

    context = init_training_script(
        args,
        sft_config,
        model_config,
        distributed_args,
        script_prefix="lora-ref-sdpo",
        trainer_cls=trainer_cls,
    )
    parallelism_config = context.parallelism_config
    _require_reference_token_ids(args, model_config)

    ds, dataset_presharded = load_script_datasets(args, parallelism_config, conversation_field=args.conversation_field)
    if dataset_presharded and args.confidence_field:
        raise ValueError("confidence_field cannot be combined with a presharded dataset.")
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        _require_privileged_columns(ds, args)
    is_vlm = resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model)

    plan = plan_row_attention(
        model_config,
        sft_config,
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
    )
    attn_default = plan.attn_default
    _reject_fa4_reference_request(args, model_config, sft_config, plan)
    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=is_vlm, attn_default=attn_default)
    model = policy.model
    if is_vlm:
        mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)
    log_model_info(model, tokenizer)

    use_chunked = args.use_chunked_distillation_loss

    hint_template = args.sdpg_hint_template if args.sdpg_beta_base > 0 else None
    num_proc = resolve_map_num_proc(sft_config.dataset_num_proc)
    if is_vlm:
        train_dataset, eval_dataset, collator = _build_vlm_dataset_and_collator(
            ds,
            args,
            processing_class,
            tokenizer,
            sft_config.max_length,
            num_proc,
            model.config,
            model.generation_config,
            hint_template,
        )
    else:
        train_dataset, eval_dataset, collator = _build_text_dataset_and_collator(
            ds, args, tokenizer, sft_config.max_length, model.config, model.generation_config, num_proc, hint_template
        )

    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, sft_config)

    reference_model = _load_sdpg_reference(
        args=args,
        model_config=model_config,
        sft_config=sft_config,
        tokenizer=tokenizer,
        is_vlm=policy.is_vlm,
        attn_default=attn_default,
    )
    anchor_dataset = _load_optional_anchor_dataset(args.anchor_dataset) if args.anchor_kl_coef > 0.0 else None

    disable_trl_dataset_prep(sft_config)
    callbacks = configure_balancing_and_build_callbacks(args, sft_config, model, context)
    barrier()

    trainer = trainer_cls(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=[*callbacks, *extra_callbacks],
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        **args.build_sdpg_kwargs(),
        reference_model=reference_model,
        reference_kl_coef=args.reference_kl_coef,
        reference_kl_loss=args.reference_kl_loss,
        confidence_weight_opd=args.confidence_weight_opd,
        opd_exclude_eos=args.opd_exclude_eos,
        use_chunked_distillation_loss=use_chunked,
        use_lora_disable_adapter_ref=args.use_lora_disable_adapter_ref,
        reference_kl_jsd_beta=args.reference_kl_jsd_beta,
        anchor_dataset=anchor_dataset,
        anchor_kl_coef=args.anchor_kl_coef,
        anchor_jsd_beta=args.anchor_jsd_beta,
        anchor_temperature=args.anchor_temperature,
        anchor_every_n_steps=args.anchor_every_n_steps,
        anchor_batch_size=args.anchor_batch_size,
    )
    run_trainer(
        trainer,
        context,
        method_name="LoRA-Ref-SDPO",
        extra_start_log=[
            f"modality: {'vlm' if is_vlm else 'text'}",
            f"use_lora_disable_adapter_ref: {args.use_lora_disable_adapter_ref} (alpha={args.reference_kl_coef})",
            f"use_chunked_distillation_loss: {use_chunked}",
        ],
    )


if __name__ == "__main__":
    with_distributed_teardown(main)()
