"""Method 4: ``LoRARefSelfDistillationTrainer`` — 0-VRAM ``disable_adapter()`` Reference-KL C1-SDPO.

Subclasses Halo 1.3.0's ``DistributedSelfDistillationTrainer`` to allow ``reference_kl_coef > 0``
with ``reference_model=None`` when ``use_lora_disable_adapter_ref=True``:
- Computes reference logits in-place via ``with torch.no_grad(), unwrapped.disable_adapter():``,
  saving 50-60 GB VRAM on 30B/26B/20B models (zero frozen reference copy loaded!).
- Auto-falls back off ``use_chunked_distillation_loss`` on softcap/composite output heads
  (e.g. MuseGlimmer, Gemma4, Inkling2).
- Supports optional interleaved 0-VRAM Base-Logit Anchor-KL.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import logging
import math
from typing import Any

from .anchor_kl import (
    AnchorBatchCycler,
    anchor_scale,
    _forward_logits,
    compute_lora_anchor_jsd,
    unwrap_for_adapter_toggle,
)

logger = logging.getLogger(__name__)

LABEL_IGNORE_INDEX = -100
LORA_REF_KL_LOSSES = ("unnormalized_kl", "reverse_kl", "forward_kl", "jensen_shannon")


def contrastive_weights(right, wrong):
    return (right.detach() - wrong.detach()).clamp_min(0)


@contextmanager
def teacher_pass(model, num_passes=None):
    """Frozen PEFT teacher. Restore both serialized and runtime loop settings on exit."""
    import torch
    peft = unwrap_for_adapter_toggle(model)
    training = model.training
    changed = []

    def read(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    def write(obj, key, value):
        if isinstance(obj, dict):
            obj[key] = value
        else:
            setattr(obj, key, value)

    try:
        model.eval()
        with torch.no_grad(), peft.disable_adapter():
            if num_passes is not None:
                if type(num_passes) is not int or num_passes < 1:
                    raise ValueError("teacher_num_passes must be a positive integer")
                config = peft.config
                text = read(config, "text_config") or config
                loop = read(text, "loop_config")
                fields = [(loop, "num_passes"), (text, "loop_num_passes"), (text, "num_passes")]
                fields.extend((module, name) for module in peft.modules()
                              for name in ("loop_num_passes", "num_passes") if name in vars(module))
                found = False
                for obj, key in fields:
                    old = read(obj, key)
                    if old is None:
                        continue
                    found = True
                    if old != num_passes:
                        write(obj, key, num_passes)
                        changed.append((obj, key, old))
                if not found:
                    raise ValueError("model has no configurable loop depth")
            yield
    finally:
        for obj, key, value in reversed(changed):
            write(obj, key, value)
        model.train(training)


def _contrastive_opd(trainer, student, labels, right, right_labels, wrong, wrong_labels, confidence):
    from halo.trainers.distillation.divergences import masked_token_mean, token_divergence
    from halo.trainers.distillation.self_distillation import _reject_misaligned_responses
    import torch

    mask = trainer._opd_mask(labels)
    targets = labels[:, 1:][mask]

    def response(logits, branch_labels):
        branch_mask = trainer._opd_mask(branch_labels)
        _reject_misaligned_responses(mask, branch_mask)
        if not torch.equal(targets, branch_labels[:, 1:][branch_mask]):
            raise ValueError("CEPO requires identical response tokens")
        rows = logits[:, :-1][branch_mask]
        logps = rows.float().log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
        return rows, logps

    teacher_rows, good = response(right, right_labels)
    _, bad = response(wrong, wrong_labels)
    terms = token_divergence(trainer.sdpg_loss_fn, student[:, :-1][mask], teacher_rows,
                             trainer.sdpg.sdpg_temperature)
    terms = terms * contrastive_weights(good, bad)
    return masked_token_mean(terms.new_zeros(mask.shape).masked_scatter(mask, terms), mask, confidence)


def _divergence_per_token(
    student_rows: Any,
    ref_rows: Any,
    *,
    loss_type: str,
    temperature: float,
    jsd_beta: float,
) -> Any:
    import torch
    import torch.nn.functional as F

    p_log = F.log_softmax(student_rows.float() / temperature, dim=-1)
    q_log = F.log_softmax(ref_rows.detach().float() / temperature, dim=-1)

    if loss_type == "unnormalized_kl":
        p = p_log.exp()
        per_tok = (p * (p_log - q_log) + (q_log.exp() - p)).sum(dim=-1)
    elif loss_type == "reverse_kl":
        per_tok = (p_log.exp() * (p_log - q_log)).sum(dim=-1)
    elif loss_type == "forward_kl":
        per_tok = (q_log.exp() * (q_log - p_log)).sum(dim=-1)
    elif loss_type == "jensen_shannon":
        if jsd_beta == 0.0:
            per_tok = (q_log.exp() * (q_log - p_log)).sum(dim=-1)
        elif jsd_beta == 1.0:
            per_tok = (p_log.exp() * (p_log - q_log)).sum(dim=-1)
        else:
            m_log = torch.logaddexp(q_log + math.log(jsd_beta), p_log + math.log1p(-jsd_beta))
            per_tok = (
                jsd_beta * q_log.exp() * (q_log - m_log) + (1.0 - jsd_beta) * p_log.exp() * (p_log - m_log)
            ).sum(dim=-1)
    else:
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected one of {LORA_REF_KL_LOSSES}")

    return per_tok.clamp_min(0.0) * (temperature**2)


def compute_lora_ref_kl(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    *,
    loss_type: str = "unnormalized_kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[Any, Any]:
    """Pure-tensor 0-VRAM reference KL via ``unwrapped.disable_adapter()``.

    Returns ``(ref_kl_loss, student_logits)``, where ``ref_kl_loss`` is the batch mean of each
    sample's token-mean divergence over supervised shifted positions (``labels[:, 1:] != ignore_index``),
    matching Halo's ``DistributedSelfDistillationTrainer._reference_loss`` exactly.
    """
    import torch

    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not math.isfinite(jsd_beta) or not (0.0 <= jsd_beta <= 1.0):
        raise ValueError(f"jsd_beta must be finite and in [0, 1], got {jsd_beta}")

    peft_model = unwrap_for_adapter_toggle(model)
    student_logits = _forward_logits(model, input_ids, attention_mask)
    with torch.no_grad(), peft_model.disable_adapter():
        ref_logits = _forward_logits(model, input_ids, attention_mask)

    mask = labels[:, 1:] != ignore_index
    if not bool(mask.any()):
        return student_logits.sum() * 0.0, student_logits

    s_rows = student_logits[:, :-1][mask]
    r_rows = ref_logits[:, :-1][mask]
    per_row = _divergence_per_token(
        s_rows,
        r_rows,
        loss_type=loss_type,
        temperature=temperature,
        jsd_beta=jsd_beta,
    )
    per_token = per_row.new_zeros(mask.shape).masked_scatter(mask, per_row)
    token_sum = (per_token * mask.to(per_token.dtype)).sum(-1)
    token_count = mask.sum(-1, dtype=torch.float32).clamp_min(1e-9)
    per_sample = token_sum.float() / token_count
    return per_sample.mean(), student_logits


def _split_rows_head(tensor: Any, real: int) -> Any:
    return tensor[:real]


def build_lora_ref_sdpo_trainer_cls(base_cls: type) -> type:
    """Build ``LoRARefSelfDistillationTrainer`` over ``base_cls`` (Halo's ``DistributedSelfDistillationTrainer`` or a CPU fake)."""

    class _LoRARefSelfDistillationTrainer(base_cls):  # type: ignore[valid-type, misc]
        """Method 4: Self-distillation with 0-VRAM ``disable_adapter()`` LoRA reference KL."""

        def __init__(
            self,
            *args: Any,
            use_lora_disable_adapter_ref: bool = True,
            teacher_num_passes: int | None = None,
            cepo_contrastive: bool = False,
            reference_kl_jsd_beta: float = 0.5,
            anchor_dataset: Any = None,
            anchor_kl_coef: float = 0.0,
            anchor_jsd_beta: float = 0.5,
            anchor_temperature: float = 1.0,
            anchor_every_n_steps: int = 1,
            anchor_batch_size: int = 1,
            **kwargs: Any,
        ) -> None:
            if not math.isfinite(anchor_kl_coef) or anchor_kl_coef < 0.0:
                raise ValueError(f"anchor_kl_coef must be finite and >= 0, got {anchor_kl_coef}")

            self.teacher_num_passes = teacher_num_passes
            self.cepo_contrastive = cepo_contrastive
            custom_teacher = teacher_num_passes is not None or cepo_contrastive
            self._custom_teacher = custom_teacher
            if custom_teacher and (kwargs.get("reference_model") is not None or not use_lora_disable_adapter_ref):
                raise ValueError("custom teacher requires a PEFT student without an external reference")
            self.use_lora_disable_adapter_ref = bool(use_lora_disable_adapter_ref)
            self.reference_kl_jsd_beta = float(reference_kl_jsd_beta)
            self.anchor_kl_coef = float(anchor_kl_coef)
            self.anchor_jsd_beta = float(anchor_jsd_beta)
            self.anchor_temperature = float(anchor_temperature)
            self.anchor_every_n_steps = max(1, int(anchor_every_n_steps))
            self._anchor_step_counter = 0
            self._anchor_jsd_buffer: list[float] = []

            requested_ref_coef = float(kwargs.get("reference_kl_coef", 0.0))
            requested_ref_loss = str(kwargs.get("reference_kl_loss", "unnormalized_kl"))
            requested_ref_model = kwargs.get("reference_model")

            activate_lora_ref = (
                self.use_lora_disable_adapter_ref
                and requested_ref_coef > 0.0
                and requested_ref_model is None
            )
            if activate_lora_ref:
                # Pass reference_kl_coef=0.0 to stock Halo base so it skips loading/placing a
                # separate frozen reference model; we restore reference_kl_coef immediately after.
                kwargs["reference_kl_coef"] = 0.0

            super().__init__(*args, **kwargs)

            self._lora_ref_active = activate_lora_ref
            if cepo_contrastive:
                # Contrastive OPD gathers aligned logits for teacher_* and teacher_wrong_*.
                self.use_chunked_distillation_loss = False
            if activate_lora_ref:
                # Fail fast at init if the policy model is not a PEFT/LoRA model.
                unwrap_for_adapter_toggle(self.model)
                self.reference_kl_coef = requested_ref_coef
                self._reference_vocab_width = None
                try:
                    from halo.trainers.distillation.divergences import require_divergence

                    if requested_ref_loss == "jensen_shannon":
                        self.reference_kl_loss_fn = require_divergence(
                            requested_ref_loss, jsd_beta=self.reference_kl_jsd_beta
                        )
                    else:
                        self.reference_kl_loss_fn = require_divergence(requested_ref_loss)
                except ImportError:
                    self.reference_kl_loss_fn = functools.partial(
                        _divergence_per_token,
                        loss_type=requested_ref_loss,
                        temperature=float(getattr(getattr(self, "sdpg", None), "sdpg_temperature", 1.0)),
                        jsd_beta=self.reference_kl_jsd_beta,
                    )
                logger.info(
                    "LoRARefSelfDistillationTrainer: 0-VRAM disable_adapter() reference KL active "
                    "(alpha=%.4f, loss=%s).",
                    self.reference_kl_coef,
                    requested_ref_loss,
                )

            self._anchor_cycler: AnchorBatchCycler | None = None
            if self.anchor_kl_coef > 0.0 and anchor_dataset is not None:
                tok = getattr(self, "processing_class", None)
                pad_id = getattr(getattr(tok, "tokenizer", tok), "pad_token_id", 0) or 0
                self._anchor_cycler = AnchorBatchCycler(
                    anchor_dataset,
                    batch_size=anchor_batch_size,
                    pad_token_id=pad_id,
                    processing_class=tok,
                    max_length=getattr(getattr(self, "args", None), "max_length", None),
                )

        def _full_logits_losses(self, model, model_inputs, labels, teacher, real, confidence_weights, reuse):
            import torch

            if not (self._lora_ref_active or self._custom_teacher):
                return super()._full_logits_losses(
                    model, model_inputs, labels, teacher, real, confidence_weights, reuse
                )

            self._vision_record, self._vision_replay = reuse, False
            student_outputs = model(**model_inputs)
            self._vision_record = False
            student_logits = _split_rows_head(student_outputs.logits, real)
            labels_kept = _split_rows_head(labels, real)

            sft_loss = self._weighted_cross_entropy(student_logits, labels_kept, confidence_weights)

            opd_loss = None
            if getattr(getattr(self, "sdpg", None), "sdpg_beta_base", 0.0) != 0.0:
                from halo.trainers.distillation.opd_term import privileged_teacher_pass
                from halo.trainers.distillation.self_distillation import _teacher_inputs

                self._vision_replay = reuse
                with (teacher_pass(model, self.teacher_num_passes) if self._custom_teacher else privileged_teacher_pass(model)):
                    teacher_logits = _split_rows_head(model(**_teacher_inputs(model_inputs, teacher)).logits, real)
                    if self.cepo_contrastive:
                        wrong = {k.removeprefix("wrong_"): v for k, v in teacher.items() if k.startswith("wrong_")}
                        if "labels" not in wrong:
                            raise ValueError("CEPO needs teacher_wrong_labels and teacher_wrong_input_ids")
                        wrong_logits = _split_rows_head(model(**_teacher_inputs(model_inputs, wrong)).logits, real)
                self._vision_replay = False
                self._vision_cache = None
                confidence = confidence_weights if self.confidence_weight_opd else None
                teacher_labels = _split_rows_head(teacher["labels"], real)
                if self.cepo_contrastive:
                    opd_loss = _contrastive_opd(self, student_logits, labels_kept, teacher_logits, teacher_labels,
                                                wrong_logits, _split_rows_head(wrong["labels"], real), confidence)
                else:
                    opd_loss = self._response_divergence(
                        self.sdpg_loss_fn, student_logits, self._opd_mask(labels_kept),
                        teacher_logits, self._opd_mask(teacher_labels), confidence,
                    )

            if not self._lora_ref_active:
                return student_outputs, sft_loss, opd_loss, None
            peft_model = unwrap_for_adapter_toggle(model)
            self._vision_record, self._vision_replay = False, False
            with torch.no_grad(), peft_model.disable_adapter():
                ref_logits = _split_rows_head(model(**model_inputs).logits, real)
            ref_loss = self._reference_loss(student_logits, ref_logits, labels_kept)
            return student_outputs, sft_loss, opd_loss, ref_loss

        def _projected_losses(self, model, model_inputs, labels, teacher, real, confidence_weights, reuse):
            if not (self._lora_ref_active or self._custom_teacher):
                return super()._projected_losses(
                    model, model_inputs, labels, teacher, real, confidence_weights, reuse
                )

            from halo.trainers.distillation.divergences import masked_token_mean
            from halo.trainers.distillation.self_distillation import _reject_misaligned_responses, _teacher_inputs

            supervised = labels[:, 1:] != LABEL_IGNORE_INDEX
            supervised[real:] = False
            rows, columns = supervised.nonzero().unbind(-1)
            positions = rows * labels.size(1) + columns

            teacher_inputs = teacher_positions = None
            if self.sdpg.sdpg_beta_base != 0.0:
                teacher_supervised = teacher["labels"][:, 1:] != LABEL_IGNORE_INDEX
                teacher_supervised[real:] = False
                _reject_misaligned_responses(supervised, teacher_supervised)
                t_rows, t_cols = teacher_supervised.nonzero().unbind(-1)
                teacher_positions = t_rows * teacher["labels"].size(1) + t_cols
                teacher_inputs = _teacher_inputs(model_inputs, teacher)

            student_terms = functools.partial(
                self._projected_student_terms_with_lora_ref,
                model=model,
                reuse=reuse,
            )
            redirect_fn = (
                getattr(self, "_redirect_hidden_state_forward", None)
                or self._chunked_forward_redirection
            )
            terms = redirect_fn(
                model,
                self.accelerator.unwrap_model(model),
                student_terms,
                hard_labels=labels[:, 1:][rows, columns],
                positions=positions,
                teacher_inputs=teacher_inputs,
                teacher_positions=teacher_positions,
                **model_inputs,
            ).unbind(-1)

            def per_token(values: Any) -> Any:
                placed = values.new_zeros(supervised.shape).index_put((rows, columns), values)
                return _split_rows_head(placed, real)

            labels_kept = _split_rows_head(labels, real)
            supervised_kept = _split_rows_head(supervised, real)
            sft_loss = masked_token_mean(per_token(terms[0]), supervised_kept, confidence_weights)
            opd_loss = None
            if teacher_inputs is not None:
                opd_loss = masked_token_mean(
                    per_token(terms[1]),
                    self._opd_mask(labels_kept),
                    confidence_weights if self.confidence_weight_opd else None,
                )
            ref_loss = masked_token_mean(per_token(terms[-1]), supervised_kept) if self._lora_ref_active else None
            return sft_loss, opd_loss, ref_loss

        def _projected_student_terms_with_lora_ref(
            self,
            *,
            model: Any,
            reuse: bool,
            hard_labels: Any,
            positions: Any,
            teacher_inputs: dict | None,
            teacher_positions: Any | None,
            **model_inputs: Any,
        ) -> Any:
            import torch
            from halo.trainers.distillation.divergences import ProjectedTarget, projected_distillation_terms
            from halo.trainers.distillation.opd_term import privileged_teacher_pass

            modules = self._resolve_chunked_loss_modules()
            backbone = modules.student.backbone
            self._vision_record, self._vision_replay = reuse, False
            hidden = self._backbone_last_hidden_state(backbone, **model_inputs)
            self._vision_record = False
            head = modules.student.head.projector()
            student_rows = head.head_inputs_at(hidden, positions)

            targets = []
            if teacher_inputs is not None:
                self._vision_replay = reuse
                with (teacher_pass(model, self.teacher_num_passes) if self._custom_teacher else privileged_teacher_pass(model)):
                    teacher_hidden = self._backbone_last_hidden_state(backbone, **teacher_inputs)
                    teacher_head = modules.student.head.projector()
                    teacher_rows = teacher_head.head_inputs_at(teacher_hidden, teacher_positions)
                self._vision_replay = False
                self._vision_cache = None
                targets.append(ProjectedTarget(self.sdpg_loss_fn, teacher_head.project, teacher_rows))

            # Capture unadapted base hidden states + base HeadProjector while FSDP2 holds the head gathered.
            if self._lora_ref_active:
                peft_model = unwrap_for_adapter_toggle(model)
                self._vision_record, self._vision_replay = False, False
                with torch.no_grad(), peft_model.disable_adapter():
                    ref_hidden = self._backbone_last_hidden_state(backbone, **model_inputs)
                    ref_head = (
                        modules.student.head.projector(self._reference_vocab_width)
                        if self._reference_vocab_width is not None
                        else modules.student.head.projector()
                    )
                    ref_rows = ref_head.head_inputs_at(ref_hidden, positions)
                targets.append(
                    ProjectedTarget(
                        self.reference_kl_loss_fn,
                        ref_head.project,
                        ref_rows,
                        width=self._reference_vocab_width,
                    )
                )
            return projected_distillation_terms(
                head.project,
                student_rows,
                targets,
                hard_labels,
                self.sdpg.sdpg_temperature,
                vocab=head.width,
                trains_cross_entropy=True,
            )

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            result = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
            if self.anchor_kl_coef <= 0.0 or self._anchor_cycler is None or not model.training:
                return result

            self._anchor_step_counter += 1
            if self._anchor_step_counter % self.anchor_every_n_steps != 0:
                return result

            device = next(model.parameters()).device
            a_ids, a_attn, a_resp = self._anchor_cycler.next_batch(device)
            anchor_loss = compute_lora_anchor_jsd(
                model,
                a_ids,
                a_attn,
                a_resp,
                jsd_beta=self.anchor_jsd_beta,
                temperature=self.anchor_temperature,
            )
            self._anchor_jsd_buffer.append(float(anchor_loss.detach().item()))
            if return_outputs:
                loss, outputs = result
                return loss + anchor_scale(self) * self.anchor_kl_coef * anchor_loss, outputs
            return result + anchor_scale(self) * self.anchor_kl_coef * anchor_loss

        def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
            mode = "train" if getattr(getattr(self, "model", None), "training", True) else "eval"
            if mode == "train" and self._anchor_jsd_buffer:
                logs = {**logs, "anchor_jsd": sum(self._anchor_jsd_buffer) / len(self._anchor_jsd_buffer)}
                self._anchor_jsd_buffer.clear()
            super().log(logs, start_time)

    _LoRARefSelfDistillationTrainer.__name__ = "LoRARefSelfDistillationTrainer"
    _LoRARefSelfDistillationTrainer.__qualname__ = "LoRARefSelfDistillationTrainer"
    return _LoRARefSelfDistillationTrainer


def get_lora_ref_sdpo_trainer_cls() -> type:
    """Lazily import Halo's ``DistributedSelfDistillationTrainer`` and return ``LoRARefSelfDistillationTrainer``."""
    from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer

    return build_lora_ref_sdpo_trainer_cls(DistributedSelfDistillationTrainer)


try:
    from halo.trainers.distillation.self_distillation import (
        DistributedSelfDistillationTrainer as _HaloSelfDistillTrainer,
    )

    LoRARefSelfDistillationTrainer = build_lora_ref_sdpo_trainer_cls(_HaloSelfDistillTrainer)
except ImportError:

    class LoRARefSelfDistillationTrainer:  # type: ignore[no-redef]
        """Lazy placeholder when Halo 1.3.0 is not installed (use ``build_lora_ref_sdpo_trainer_cls`` in CPU tests)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "LoRARefSelfDistillationTrainer requires Halo 1.3.0 "
                "(halo.trainers.distillation.self_distillation.DistributedSelfDistillationTrainer). "
                "For CPU unit testing without Halo installed, use build_lora_ref_sdpo_trainer_cls(FakeBase)."
            )
