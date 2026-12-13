"""Method 2: ``DiffKLSMPOTrainer`` — SequenceMatcher Diff-Localized SMPO + 0-VRAM LoRA-Ref KL.

Provides:
- Pure-Python ``compute_diff_token_weights`` using ``difflib.SequenceMatcher(..., autojunk=False)``
  so identical preambles/boilerplate receive ``shared_weight`` (default ``0.05``) while surgical
  policy-edit tokens receive ``diff_weight`` (default ``1.0``).
- Pure-tensor ``diff_kl_smpo_loss`` combining diff-weighted sequence log-prob margins, localized
  diff-NLL on chosen tokens, and optional reference-policy k3 KL.
- ``DiffKLSMPOTrainer(SMPOTrainer)`` computing 0-VRAM reference log-probs via
  ``with unwrapped.disable_adapter():`` plus optional interleaved Base-Logit Anchor-KL.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Sequence
from typing import Any, Literal

from .anchor_kl import (
    AnchorBatchCycler,
    anchor_scale,
    clamp_ref_logps,
    compute_lora_anchor_jsd,
    unwrap_for_adapter_toggle,
)

LABEL_IGNORE_INDEX = -100
SMPO_LOSS_TYPES = ("smooth_lower_bound", "sigmoid", "hinge", "ipo")


def compute_diff_token_weights(
    chosen_ids: Sequence[int],
    rejected_ids: Sequence[int],
    *,
    diff_weight: float = 1.0,
    shared_weight: float = 0.05,
) -> tuple[list[float], list[float]]:
    """Assign ``shared_weight`` to identical token spans and ``diff_weight`` to surgical edit spans.

    Uses ``difflib.SequenceMatcher(..., autojunk=False)`` so frequent code tokens (indentation,
    colons, quotes) are never misclassified as junk on long sequences.
    """
    if not math.isfinite(diff_weight) or diff_weight <= 0.0:
        raise ValueError(f"diff_weight must be finite and > 0, got {diff_weight}")
    if not math.isfinite(shared_weight) or shared_weight < 0.0:
        raise ValueError(f"shared_weight must be finite and >= 0, got {shared_weight}")

    c_seq = list(chosen_ids)
    r_seq = list(rejected_ids)
    c_weights = [float(diff_weight)] * len(c_seq)
    r_weights = [float(diff_weight)] * len(r_seq)

    if not c_seq or not r_seq:
        return c_weights, r_weights

    matcher = difflib.SequenceMatcher(None, c_seq, r_seq, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        w = float(shared_weight) if tag == "equal" else float(diff_weight)
        for i in range(i1, i2):
            c_weights[i] = w
        for j in range(j1, j2):
            r_weights[j] = w

    edits = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    for weights, start, end in ((c_weights, 1, 2), (r_weights, 3, 4)):
        if edits and all(op[start] == op[end] for op in edits):
            for op in edits:
                pos = op[start]
                for i in range(max(0, pos - 3), min(len(weights), pos + 3)):
                    weights[i] = diff_weight
    return c_weights, r_weights


def _apply_margin_loss(scaled: Any, loss_type: str) -> Any:
    import torch
    import torch.nn.functional as F

    if loss_type == "smooth_lower_bound":
        return torch.relu(-scaled).pow(2)
    if loss_type == "sigmoid":
        return -F.logsigmoid(scaled)
    if loss_type == "hinge":
        return torch.relu(-scaled)
    if loss_type == "ipo":
        return scaled.pow(2)
    raise ValueError(f"Unknown SMPO loss_type {loss_type!r}; expected one of {SMPO_LOSS_TYPES}")


def _k3_kl_mean(logps: Any, ref_logps: Any, mask: Any, clamp: float = 5.0) -> Any:
    import torch

    ref, capped = clamp_ref_logps(ref_logps.detach().float(), logps.float(), clamp)
    diff = ref - logps.float()
    per_tok_kl = torch.exp(diff) - diff - 1.0
    mask_f = mask.float()
    denom = mask_f.sum().clamp_min(1.0)
    return (per_tok_kl * mask_f).sum() / denom, (capped * mask_f).sum(), mask_f.sum()


def diff_kl_smpo_loss(
    chosen_logps: Any,
    rejected_logps: Any,
    chosen_mask: Any,
    rejected_mask: Any,
    chosen_weights: Any | None,
    rejected_weights: Any | None,
    *,
    beta: float,
    margin: float,
    sft_diff_coef: float = 0.25,
    ref_kl_coef: float = 0.05,
    chosen_ref_kl_weight: float = 1.0,
    rejected_ref_kl_weight: float = 1.0,
    ref_chosen_logps: Any | None = None,
    ref_rejected_logps: Any | None = None,
    loss_type: str = "smooth_lower_bound",
    unclipped_chosen_logps: Any | None = None,
    unclipped_rejected_logps: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Compute diff-localized SMPO margin loss + localized chosen diff-NLL + LoRA reference k3 KL.

    The pure helper keeps equal weights for compatibility. The v2 trainer defaults to 1.0 chosen
    and 0.25 rejected, with a fixed denominator so zeroing a side never amplifies the other.
    Returns ``(total_loss, metrics)`` where ``metrics`` holds detached diagnostic tensors.
    """
    import torch

    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta}")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin}")
    if not math.isfinite(sft_diff_coef) or sft_diff_coef < 0.0:
        raise ValueError(f"sft_diff_coef must be finite and >= 0, got {sft_diff_coef}")
    if not math.isfinite(ref_kl_coef) or ref_kl_coef < 0.0:
        raise ValueError(f"ref_kl_coef must be finite and >= 0, got {ref_kl_coef}")

    if any(not math.isfinite(w) or w < 0 for w in (chosen_ref_kl_weight, rejected_ref_kl_weight)):
        raise ValueError("reference KL weights must be finite and nonnegative")
    c_logps = chosen_logps.float()
    r_logps = rejected_logps.float()
    c_mask = chosen_mask.float()
    r_mask = rejected_mask.float()

    def _safe_mean(values: Any) -> Any:
        if values.numel() == 0:
            return values.sum() * 0.0
        return values.sum() / float(values.numel())

    c_w = torch.ones_like(c_logps) if chosen_weights is None else chosen_weights.to(device=c_logps.device, dtype=torch.float32)
    r_w = torch.ones_like(r_logps) if rejected_weights is None else rejected_weights.to(device=r_logps.device, dtype=torch.float32)

    c_eff = c_w * c_mask
    r_eff = r_w * r_mask
    c_denom = c_eff.sum(dim=-1).clamp_min(1e-6)
    r_denom = r_eff.sum(dim=-1).clamp_min(1e-6)

    chosen_seq_logp = (c_logps * c_eff).sum(dim=-1) / c_denom
    rejected_seq_logp = (r_logps * r_eff).sum(dim=-1) / r_denom

    scaled = beta * (chosen_seq_logp - rejected_seq_logp - margin)
    per_pair_margin = _apply_margin_loss(scaled, loss_type)
    margin_loss = _safe_mean(per_pair_margin)

    # Localized diff-NLL focuses SFT pull onto the surgical diff tokens of the chosen completion
    # using pre-clip logprobs (matching stock SMPO's unclipped NLL anchor).
    c_nll_logps = c_logps if unclipped_chosen_logps is None else unclipped_chosen_logps.float()
    diff_nll = ((-c_nll_logps) * c_eff).sum(dim=-1) / c_denom
    sft_loss = _safe_mean(diff_nll)

    # Reference k3 KL must compare raw unclipped policy logprobs against raw reference logprobs
    # so clamped margin logprobs never induce spurious KL penalties or dead gradients at parity.
    r_kl_logps = r_logps if unclipped_rejected_logps is None else unclipped_rejected_logps.float()
    ref_kl = torch.zeros((), dtype=torch.float32, device=c_logps.device)
    clamp_frac = ref_kl
    if ref_kl_coef > 0.0 and c_logps.numel() > 0 and (ref_chosen_logps is not None or ref_rejected_logps is not None):
        kl_terms = []
        weights = []
        if ref_chosen_logps is not None:
            weights.append(chosen_ref_kl_weight)
            kl_terms.append(_k3_kl_mean(c_nll_logps, ref_chosen_logps, c_mask))
        if ref_rejected_logps is not None:
            weights.append(rejected_ref_kl_weight)
            kl_terms.append(_k3_kl_mean(r_kl_logps, ref_rejected_logps, r_mask))
        terms, capped, counts = zip(*kl_terms)
        total_w = sum(weights)
        ref_kl = sum(w * term for w, term in zip(weights, terms)) / (total_w if total_w > 0 else len(terms))
        clamp_frac = sum(capped) / sum(counts).clamp_min(1)

    total_loss = margin_loss + sft_diff_coef * sft_loss + ref_kl_coef * ref_kl

    chosen_rewards = (beta * chosen_seq_logp).detach()
    rejected_rewards = (beta * rejected_seq_logp).detach()
    metrics = {
        "rewards/chosen": _safe_mean(chosen_rewards),
        "rewards/rejected": _safe_mean(rejected_rewards),
        "rewards/accuracies": _safe_mean((chosen_rewards > rejected_rewards).float()),
        "rewards/margins": _safe_mean(chosen_rewards - rejected_rewards),
        "logps/chosen": _safe_mean(chosen_seq_logp.detach()),
        "logps/rejected": _safe_mean(rejected_seq_logp.detach()),
        "margin_loss": margin_loss.detach(),
        "sft_loss/chosen": sft_loss.detach(),
        "ref_kl": ref_kl.detach(),
        "kl_clamp_frac": clamp_frac.detach(),
    }
    return total_loss, metrics


def _fallback_concatenate_pairs(batch: dict[str, Any], pad_token_id: int) -> dict[str, Any]:
    """Minimal pure-torch mirror of Halo's ``concatenate_pairs`` for CPU tests without Halo."""
    import torch
    import torch.nn.functional as F

    max_comp = max(batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1])

    def _pad(t: Any, val: int) -> Any:
        return F.pad(t, (0, max_comp - t.shape[1]), value=val)

    c_ids = _pad(batch["chosen_input_ids"], pad_token_id)
    r_ids = _pad(batch["rejected_input_ids"], pad_token_id)
    c_mask = _pad(batch["chosen_attention_mask"], 0)
    r_mask = _pad(batch["rejected_attention_mask"], 0)

    p_ids = batch["prompt_input_ids"]
    p_mask = batch["prompt_attention_mask"]
    p_ignore = torch.full_like(p_ids, LABEL_IGNORE_INDEX)

    c_labels = torch.cat([p_ignore, torch.where(c_mask.bool(), c_ids, LABEL_IGNORE_INDEX)], dim=1)
    r_labels = torch.cat([p_ignore, torch.where(r_mask.bool(), r_ids, LABEL_IGNORE_INDEX)], dim=1)

    return {
        "input_ids": torch.cat([torch.cat([p_ids, c_ids], dim=1), torch.cat([p_ids, r_ids], dim=1)], dim=0),
        "attention_mask": torch.cat([torch.cat([p_mask, c_mask], dim=1), torch.cat([p_mask, r_mask], dim=1)], dim=0),
        "labels": torch.cat([c_labels, r_labels], dim=0),
        "num_chosen": p_ids.shape[0],
    }


def _next_token_logps_and_mask(logits: Any, labels: Any, chunk_start: int = 0) -> tuple[Any, Any]:
    try:
        from halo.kernels.logprobs import next_token_logprobs

        return next_token_logprobs(logits, labels, chunk_start)
    except ImportError:
        import torch

        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        loss_mask = shift_labels != LABEL_IGNORE_INDEX
        safe_labels = shift_labels.clamp_min(0)
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        selected = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        return selected.masked_fill(~loss_mask, 0.0), loss_mask


def _scatter_pair_diff_weights(
    batch: dict[str, Any],
    chosen_mask: Any,
    rejected_mask: Any,
    *,
    diff_weight: float,
    shared_weight: float,
) -> tuple[Any, Any]:
    """Compute per-pair SequenceMatcher weights on real completion tokens and scatter onto ``loss_mask``."""
    import torch

    num_pairs = chosen_mask.size(0)
    chosen_w_grid = torch.zeros_like(chosen_mask, dtype=torch.float32)
    rejected_w_grid = torch.zeros_like(rejected_mask, dtype=torch.float32)

    raw_c_ids = batch["chosen_input_ids"].detach().cpu()
    raw_c_mask = batch["chosen_attention_mask"].detach().cpu().bool()
    raw_r_ids = batch["rejected_input_ids"].detach().cpu()
    raw_r_mask = batch["rejected_attention_mask"].detach().cpu().bool()

    for i in range(num_pairs):
        c_tokens = raw_c_ids[i][raw_c_mask[i]].tolist()
        r_tokens = raw_r_ids[i][raw_r_mask[i]].tolist()
        cw, rw = compute_diff_token_weights(
            c_tokens,
            r_tokens,
            diff_weight=diff_weight,
            shared_weight=shared_weight,
        )
        c_pos = chosen_mask[i].nonzero(as_tuple=False).squeeze(-1)
        if c_pos.numel() > 0:
            n_c = int(c_pos.numel())
            vals = cw[-n_c:] if len(cw) >= n_c else ([diff_weight] * (n_c - len(cw)) + cw)
            chosen_w_grid[i, c_pos] = torch.tensor(vals, dtype=torch.float32, device=chosen_mask.device)

        r_pos = rejected_mask[i].nonzero(as_tuple=False).squeeze(-1)
        if r_pos.numel() > 0:
            n_r = int(r_pos.numel())
            vals = rw[-n_r:] if len(rw) >= n_r else ([diff_weight] * (n_r - len(rw)) + rw)
            rejected_w_grid[i, r_pos] = torch.tensor(vals, dtype=torch.float32, device=rejected_mask.device)

    return chosen_w_grid, rejected_w_grid


def build_diff_kl_smpo_trainer_cls(base_cls: type) -> type:
    """Build ``DiffKLSMPOTrainer`` over ``base_cls`` (Halo's ``SMPOTrainer`` or a CPU test double)."""

    class _DiffKLSMPOTrainer(base_cls):  # type: ignore[valid-type, misc]
        """Method 2: Diff-localized SMPO with 0-VRAM ``disable_adapter()`` LoRA-ref KL and Anchor-KL."""

        SUPPORTS_CP = False
        PP_REFUSAL = (
            "DiffKLSMPOTrainer computes SequenceMatcher diff-weighted SMPO and 0-VRAM disable_adapter() "
            "reference KL in get_batch_loss_metrics, which Halo's pipeline adapter does not invoke; use DP/FSDP/EP."
        )

        def __init__(
            self,
            *args: Any,
            diff_weight: float = 1.0,
            shared_weight: float = 0.05,
            sft_diff_coef: float = 0.25,
            ref_kl_coef: float = 0.05,
            chosen_ref_kl_weight: float = 1.0,
            rejected_ref_kl_weight: float = 0.25,
            anchor_dataset: Any = None,
            anchor_kl_coef: float = 0.0,
            anchor_jsd_beta: float = 0.5,
            anchor_temperature: float = 1.0,
            anchor_every_n_steps: int = 1,
            anchor_batch_size: int = 1,
            **kwargs: Any,
        ) -> None:
            if not math.isfinite(diff_weight) or diff_weight <= 0.0:
                raise ValueError(f"diff_weight must be finite and > 0, got {diff_weight}")
            if not math.isfinite(shared_weight) or shared_weight < 0.0:
                raise ValueError(f"shared_weight must be finite and >= 0, got {shared_weight}")
            if not math.isfinite(sft_diff_coef) or sft_diff_coef < 0.0:
                raise ValueError(f"sft_diff_coef must be finite and >= 0, got {sft_diff_coef}")
            if not math.isfinite(ref_kl_coef) or ref_kl_coef < 0.0:
                raise ValueError(f"ref_kl_coef must be finite and >= 0, got {ref_kl_coef}")
            if not math.isfinite(anchor_kl_coef) or anchor_kl_coef < 0.0:
                raise ValueError(f"anchor_kl_coef must be finite and >= 0, got {anchor_kl_coef}")

            self.chosen_ref_kl_weight = chosen_ref_kl_weight
            self.rejected_ref_kl_weight = rejected_ref_kl_weight
            self.diff_weight = float(diff_weight)
            self.shared_weight = float(shared_weight)
            self.sft_diff_coef = float(sft_diff_coef)
            self.ref_kl_coef = float(ref_kl_coef)
            self.anchor_kl_coef = float(anchor_kl_coef)
            self.anchor_jsd_beta = float(anchor_jsd_beta)
            self.anchor_temperature = float(anchor_temperature)
            self.anchor_every_n_steps = max(1, int(anchor_every_n_steps))
            self._anchor_step_counter = 0

            cfg_arg = kwargs.get("args") if "args" in kwargs else (args[1] if len(args) > 1 else None)
            if cfg_arg is not None:
                if getattr(cfg_arg, "padding_free", False):
                    raise ValueError(
                        "DiffKLSMPOTrainer does not support padding_free=True; set padding_free=False."
                    )
                stock_ratio = getattr(cfg_arg, "chosen_sft_ratio", 1.0)
                if stock_ratio is not None and abs(float(stock_ratio) - 1.0) > 1e-6:
                    raise ValueError(
                        f"DiffKLSMPOTrainer replaces stock chosen/rejected SFT mixing with chosen diff-NLL "
                        f"(sft_diff_coef={self.sft_diff_coef}) and does not support chosen_sft_ratio={stock_ratio}; "
                        "set chosen_sft_ratio=1.0."
                    )

            super().__init__(*args, **kwargs)

            if self.ref_kl_coef > 0.0 and getattr(self, "model", None) is not None:
                # Fail fast at init if ref_kl_coef > 0 on a non-PEFT full fine-tune model.
                unwrap_for_adapter_toggle(self.model)

            self._anchor_cycler: AnchorBatchCycler | None = None
            if self.anchor_kl_coef > 0.0 and anchor_dataset is not None:
                pad_id = getattr(self, "pad_token_id", 0) or 0
                self._anchor_cycler = AnchorBatchCycler(
                    anchor_dataset,
                    batch_size=anchor_batch_size,
                    pad_token_id=pad_id,
                    processing_class=getattr(self, "processing_class", None),
                    max_length=getattr(getattr(self, "args", None), "max_length", None),
                )

        def get_batch_loss_metrics(
            self,
            model: Any,
            batch: dict[str, Any],
            train_eval: Literal["train", "eval"] = "train",
        ) -> tuple[Any, dict[str, Any], Any]:
            import torch

            prefix = "eval_" if train_eval == "eval" else ""
            real_pairs = (
                self.eval_split_rows(batch["prompt_input_ids"].size(0))
                if train_eval == "eval" and hasattr(self, "eval_split_rows")
                else None
            )

            cp_size = getattr(getattr(self, "parallelism_config", None), "cp_size", 1)
            try:
                from halo.data.collators.smpo import concatenate_pairs

                concat_batch = concatenate_pairs(batch, self.pad_token_id, cp_size)
            except ImportError:
                concat_batch = _fallback_concatenate_pairs(batch, self.pad_token_id)

            num_chosen = int(concat_batch["num_chosen"])
            device = model.device if hasattr(model, "device") else next(model.parameters()).device

            input_ids = concat_batch["input_ids"].to(device)
            attention_mask = concat_batch["attention_mask"].to(device)
            labels = concat_batch["labels"].to(device)
            if real_pairs is not None and real_pairs < num_chosen:
                pair = torch.arange(labels.size(0), device=device) % num_chosen
                labels = labels.masked_fill((pair >= real_pairs).unsqueeze(1), LABEL_IGNORE_INDEX)

            vision_inputs = {
                key: value.to(device)
                for key, value in concat_batch.items()
                if key not in ("input_ids", "attention_mask", "labels", "num_chosen")
            }

            cp_config = getattr(self, "cp_config", None)
            chunk_start = 0
            if cp_config is not None:
                from halo.distributed.context_parallel.sequence_chunks import cp_chunk_bounds

                chunk_start = cp_chunk_bounds(labels.size(1), cp_config.cp_rank, cp_config.cp_size)[0]

            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **vision_inputs).logits
            per_token_logps, loss_mask = _next_token_logps_and_mask(logits, labels, chunk_start)
            del logits
            per_token_logps = per_token_logps.masked_fill(~loss_mask, 0.0)
            unclipped_chosen_logps = per_token_logps[:num_chosen]
            unclipped_rejected_logps = per_token_logps[num_chosen:]

            chosen_mask = loss_mask[:num_chosen]
            rejected_mask = loss_mask[num_chosen:]
            chosen_weights, rejected_weights = _scatter_pair_diff_weights(
                batch,
                chosen_mask,
                rejected_mask,
                diff_weight=self.diff_weight,
                shared_weight=self.shared_weight,
            )

            # Honor stock SMPO log-prob clipping on shared boilerplate, but keep surgical diff tokens
            # unclipped so lower_clip_percentile never zeroes out the ~5% diff-token gradient.
            if hasattr(self.objective, "clip_log_probs"):
                row_is_chosen = torch.arange(per_token_logps.size(0), device=per_token_logps.device) < num_chosen
                clipped_logps = self.objective.clip_log_probs(
                    per_token_logps, loss_mask, row_is_chosen.unsqueeze(1), cp_config
                )
                is_diff = torch.cat(
                    [chosen_weights > self.shared_weight, rejected_weights > self.shared_weight], dim=0
                )
                clipped_logps = torch.where(is_diff, per_token_logps, clipped_logps)
            else:
                clipped_logps = per_token_logps

            chosen_logps = clipped_logps[:num_chosen]
            rejected_logps = clipped_logps[num_chosen:]

            ref_chosen_logps = None
            ref_rejected_logps = None
            if self.ref_kl_coef > 0.0:
                peft_model = unwrap_for_adapter_toggle(model)
                was_training = model.training
                model.eval()
                try:
                    with torch.no_grad(), peft_model.disable_adapter():
                        ref_logits = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                            **vision_inputs,
                        ).logits
                finally:
                    model.train(was_training)
                ref_logps, _ = _next_token_logps_and_mask(ref_logits, labels, chunk_start)
                del ref_logits
                ref_logps = ref_logps.masked_fill(~loss_mask, 0.0)
                ref_chosen_logps = ref_logps[:num_chosen]
                ref_rejected_logps = ref_logps[num_chosen:]

            kept = num_chosen if real_pairs is None else int(real_pairs)
            current_margin = self._get_current_margin()
            beta = float(self.objective.beta)
            loss_type = str(self.objective.loss_type)

            total_loss, metrics = diff_kl_smpo_loss(
                chosen_logps[:kept],
                rejected_logps[:kept],
                chosen_mask[:kept],
                rejected_mask[:kept],
                chosen_weights[:kept],
                rejected_weights[:kept],
                beta=beta,
                margin=float(current_margin),
                sft_diff_coef=self.sft_diff_coef,
                ref_kl_coef=self.ref_kl_coef,
                chosen_ref_kl_weight=self.chosen_ref_kl_weight,
                rejected_ref_kl_weight=self.rejected_ref_kl_weight,
                ref_chosen_logps=None if ref_chosen_logps is None else ref_chosen_logps[:kept],
                ref_rejected_logps=None if ref_rejected_logps is None else ref_rejected_logps[:kept],
                loss_type=loss_type,
                unclipped_chosen_logps=unclipped_chosen_logps[:kept],
                unclipped_rejected_logps=unclipped_rejected_logps[:kept],
            )

            if self.anchor_kl_coef > 0.0 and self._anchor_cycler is not None and train_eval == "train":
                self._anchor_step_counter += 1
                if self._anchor_step_counter % self.anchor_every_n_steps == 0:
                    a_ids, a_attn, a_resp = self._anchor_cycler.next_batch(device)
                    anchor_loss = compute_lora_anchor_jsd(
                        model,
                        a_ids,
                        a_attn,
                        a_resp,
                        jsd_beta=self.anchor_jsd_beta,
                        temperature=self.anchor_temperature,
                    )
                    total_loss = total_loss + anchor_scale(self) * self.anchor_kl_coef * anchor_loss
                    metrics["anchor_jsd"] = anchor_loss.detach()

            # Build [num_chosen, 2] detached rewards matching Halo SMPOTrainer.prediction_step contract.
            c_eff_all = chosen_weights * chosen_mask.float()
            r_eff_all = rejected_weights * rejected_mask.float()
            all_c_rewards = (beta * (chosen_logps.float() * c_eff_all).sum(dim=-1) / c_eff_all.sum(dim=-1).clamp_min(1e-6)).detach()
            all_r_rewards = (beta * (rejected_logps.float() * r_eff_all).sum(dim=-1) / r_eff_all.sum(dim=-1).clamp_min(1e-6)).detach()
            rewards = torch.stack([all_c_rewards, all_r_rewards], dim=1)

            return total_loss, {f"{prefix}{k}": v for k, v in metrics.items()}, rewards

    _DiffKLSMPOTrainer.__name__ = "DiffKLSMPOTrainer"
    _DiffKLSMPOTrainer.__qualname__ = "DiffKLSMPOTrainer"
    return _DiffKLSMPOTrainer


def get_diff_kl_smpo_trainer_cls() -> type:
    """Lazily import Halo's ``SMPOTrainer`` and return the concrete ``DiffKLSMPOTrainer`` subclass."""
    from halo.trainers.preference.smpo import SMPOTrainer

    return build_diff_kl_smpo_trainer_cls(SMPOTrainer)


try:
    from halo.trainers.preference.smpo import SMPOTrainer as _HaloSMPOTrainer

    DiffKLSMPOTrainer = build_diff_kl_smpo_trainer_cls(_HaloSMPOTrainer)
except ImportError:

    class DiffKLSMPOTrainer:  # type: ignore[no-redef]
        """Lazy placeholder when Halo 1.3.0 is not installed (use ``build_diff_kl_smpo_trainer_cls`` in CPU tests)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "DiffKLSMPOTrainer requires Halo 1.3.0 (halo.trainers.preference.smpo.SMPOTrainer). "
                "For CPU unit testing without Halo installed, use build_diff_kl_smpo_trainer_cls(FakeBase)."
            )
