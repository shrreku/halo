"""Method 1: ``TraceCISPOTrainer`` — 2D SBFL Token-Credit CISPO / DAPO / GSPO / MaxRL + Anchor-KL.

Provides:
- Pure-Python / pure-tensor ``compute_maxrl_group_advantages`` and ``trace_rl_token_objective``
  (100% testable on CPU without Halo installed).
- ``TraceCISPODataCollator`` forwarding optional per-row ``token_weights`` and
  ``old_per_token_logps`` alongside Halo 1.3.0's ``OfflineGRPODataCollatorWithPadding``.
- ``TraceCISPOTrainer(OfflineGRPOTrainer)`` with lazy Halo import, composite/softcap head
  chunked-logprob auto-fallback, step-0 ``ref_per_token_logps`` fallback for ``old_logps``,
  and optional interleaved 0-VRAM ``disable_adapter()`` Base-Logit Anchor-KL.
"""

from __future__ import annotations

import inspect
import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from .anchor_kl import (
    AnchorBatchCycler,
    compute_lora_anchor_jsd,
)

logger = logging.getLogger(__name__)

TOKEN_WEIGHTS_COLUMN = "token_weights"
OLD_PER_TOKEN_LOGPS_COLUMN = "old_per_token_logps"
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"

TRACE_RL_OBJECTIVES = ("cispo", "dapo", "gspo")


def compute_maxrl_group_advantages(
    rewards: Any,
    group_ids: Any,
    eps: float = 1e-4,
) -> Any:
    """Compute MaxRL group-relative advantages ``(r - mean_r) / max(mean_r, eps)``.

    Groups with ``mean_r <= eps`` or identical rewards (zero spread) receive ``0.0``.
    Accepts either a ``torch.Tensor`` (returns a ``torch.Tensor`` on the same device) or any
    Python sequence / NumPy array (returns ``list[float]``).
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}")

    is_tensor = type(rewards).__module__.startswith("torch")
    if is_tensor:
        import torch

        if rewards.ndim != 1 or group_ids.ndim != 1 or rewards.numel() != group_ids.numel():
            raise ValueError("rewards and group_ids must be 1D tensors of matching length")
        if not bool(torch.isfinite(rewards).all()):
            raise ValueError("Non-finite reward encountered in compute_maxrl_group_advantages")
        r_list = rewards.detach().float().cpu().tolist()
        g_list = group_ids.detach().cpu().tolist()
    else:
        r_list = [float(x) for x in rewards]
        g_list = list(group_ids)
        if len(r_list) != len(g_list):
            raise ValueError(f"rewards ({len(r_list)}) and group_ids ({len(g_list)}) must have equal length")
        if any(not math.isfinite(v) for v in r_list):
            raise ValueError("Non-finite reward encountered in compute_maxrl_group_advantages")

    grouped_indices: dict[Any, list[int]] = defaultdict(list)
    for idx, gid in enumerate(g_list):
        grouped_indices[gid].append(idx)

    advantages = [0.0] * len(r_list)
    for indices in grouped_indices.values():
        vals = [r_list[i] for i in indices]
        mean_r = sum(vals) / len(vals)
        if mean_r <= eps or max(vals) == min(vals):
            continue
        denom = max(mean_r, eps)
        for i in indices:
            advantages[i] = (r_list[i] - mean_r) / denom

    if is_tensor:
        import torch

        return torch.tensor(advantages, dtype=rewards.dtype if rewards.is_floating_point() else torch.float32, device=rewards.device)
    return advantages


def trace_rl_token_objective(
    token_logps: Any,
    old_logps: Any,
    token_advantages: Any,
    *,
    objective: str = "cispo",
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.04,
    ref_logps: Any | None = None,
    supervised_mask: Any | None = None,
    gspo_clip_mode: str = "cispo",
    kl_log_ratio_clamp: float | None = 20.0,
) -> tuple[Any, dict[str, Any]]:
    """Pure-tensor 2D token-credit RL objective supporting CISPO, DAPO, and GSPO + k3 KL.

    - ``cispo``: ``-(clamp(exp(clamp(logp - old_logp, -20, 20)), 1-eps_low, 1+eps_high).detach() * A * logp)``
      preserves non-zero policy gradient on clipped tokens while bounding importance weights.
    - ``dapo``: PPO asymmetric clip-higher ``-min(ratio * A, clamp(ratio, 1-eps_low, 1+eps_high) * A)``.
    - ``gspo``: sequence geometric-mean importance ratio ``s_i = exp(mean_t(logp - old_logp))``
      over ``supervised_mask`` (MoE-stable), clipped in ``cispo`` or ``dapo`` style.
    - When ``kl_beta > 0`` and ``ref_logps is not None``, adds Schulman k3 KL:
      ``kl_beta * (exp(ref - logp) - (ref - logp) - 1)``.

    Returns ``(per_token_loss, sample_values)`` matching Halo's ``offline_token_objective`` shape.
    """
    import torch

    if objective not in TRACE_RL_OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {TRACE_RL_OBJECTIVES}")
    if gspo_clip_mode not in ("cispo", "dapo"):
        raise ValueError(f"gspo_clip_mode must be 'cispo' or 'dapo', got {gspo_clip_mode!r}")
    if eps_low < 0.0 or eps_high < 0.0 or kl_beta < 0.0:
        raise ValueError("eps_low, eps_high, and kl_beta must be non-negative")

    if token_advantages.ndim == 1:
        adv_2d = token_advantages.unsqueeze(1).expand_as(token_logps)
    else:
        adv_2d = token_advantages
    old_detached = old_logps.detach()

    lo = 1.0 - eps_low
    hi = 1.0 + eps_high

    if objective == "cispo":
        log_ratio = (token_logps - old_detached).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, lo, hi).detach()
        per_token_pg_loss = -(clipped_ratio * adv_2d * token_logps)
        is_ratio_metric = ratio.detach()
        clip_frac = ((ratio < lo) | (ratio > hi)).to(token_logps.dtype).detach()
    elif objective == "dapo":
        log_ratio = (token_logps - old_detached).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, lo, hi)
        surr1 = ratio * adv_2d
        surr2 = clipped_ratio * adv_2d
        per_token_pg_loss = -torch.minimum(surr1, surr2)
        is_ratio_metric = ratio.detach()
        clip_frac = ((ratio < lo) | (ratio > hi)).to(token_logps.dtype).detach()
    else:  # gspo
        if supervised_mask is None:
            mask_f = torch.ones_like(token_logps, dtype=token_logps.dtype)
        else:
            mask_f = supervised_mask.to(token_logps.dtype)
        token_diff = (token_logps - old_detached) * mask_f
        denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        seq_mean_log_ratio = (token_diff.sum(dim=1, keepdim=True) / denom).clamp(-20.0, 20.0)
        seq_ratio = torch.exp(seq_mean_log_ratio)
        if gspo_clip_mode == "cispo":
            clipped_seq = torch.clamp(seq_ratio, lo, hi).detach()
            per_token_pg_loss = -(clipped_seq * adv_2d * token_logps)
        else:
            seq_expanded = seq_ratio.expand_as(token_logps)
            clipped_seq = torch.clamp(seq_expanded, lo, hi)
            per_token_pg_loss = -torch.minimum(seq_expanded * adv_2d, clipped_seq * adv_2d)
        is_ratio_metric = seq_ratio.expand_as(token_logps).detach()
        clip_frac = ((seq_ratio < lo) | (seq_ratio > hi)).expand_as(token_logps).to(token_logps.dtype).detach()

    per_token_loss = per_token_pg_loss
    sample_values: dict[str, Any] = {
        "logps": token_logps,
        "logps_unclamped": token_logps,
        "pg_objective": -per_token_pg_loss,
        "is_ratio": is_ratio_metric,
        "clip_frac": clip_frac,
    }

    if kl_beta > 0.0 and ref_logps is not None:
        ref_detached = ref_logps.detach()
        diff = ref_detached - token_logps
        if kl_log_ratio_clamp is not None:
            diff = diff.clamp(-kl_log_ratio_clamp, kl_log_ratio_clamp)
        per_token_kl = torch.exp(diff) - diff - 1.0
        per_token_loss = per_token_loss + kl_beta * per_token_kl
        sample_values["kl"] = per_token_kl
        sample_values["ref_logps"] = ref_detached
        sample_values["ref_logps_unclamped"] = ref_detached

    return per_token_loss, sample_values


def _pad_float_sequences(sequences: Sequence[Sequence[float]], width: int, pad_value: float = 0.0) -> Any:
    import torch

    out = torch.full((len(sequences), width), float(pad_value), dtype=torch.float32)
    for row_idx, values in enumerate(sequences):
        n = min(len(values), width)
        if n > 0:
            out[row_idx, :n] = torch.tensor(values[:n], dtype=torch.float32)
    return out


class TraceCISPODataCollator:
    """Wraps a Halo offline-GRPO collator to right-pad optional ``token_weights`` and ``old_per_token_logps``."""

    def __init__(self, base_collator: Any) -> None:
        self.base_collator = base_collator

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self.base_collator(features)
        comp_ids = batch.get("completion_input_ids")
        width = int(comp_ids.size(1)) if comp_ids is not None else int(batch["input_ids"].size(1))

        if features and TOKEN_WEIGHTS_COLUMN in features[0]:
            weights = [row[TOKEN_WEIGHTS_COLUMN] for row in features]
            batch[TOKEN_WEIGHTS_COLUMN] = _pad_float_sequences(weights, width, pad_value=0.0)
        if features and OLD_PER_TOKEN_LOGPS_COLUMN in features[0]:
            old_lp = [row[OLD_PER_TOKEN_LOGPS_COLUMN] for row in features]
            batch[OLD_PER_TOKEN_LOGPS_COLUMN] = _pad_float_sequences(old_lp, width, pad_value=0.0)
        return batch


def _align_vector_to_length(values: Sequence[float], target_len: int, *, fill: float, normalize_mean: bool) -> list[float]:
    trimmed = [float(v) for v in values[:target_len]]
    if len(trimmed) < target_len:
        trimmed.extend([fill] * (target_len - len(trimmed)))
    if normalize_mean and trimmed:
        mean_v = sum(trimmed) / len(trimmed)
        if math.isfinite(mean_v) and mean_v > 0.0:
            trimmed = [v / mean_v for v in trimmed]
        else:
            trimmed = [1.0] * len(trimmed)
    return trimmed


def _attach_optional_trace_columns(
    tokenized_split: Any,
    raw_split: Any,
    *,
    use_maxrl_advantages: bool,
    maxrl_eps: float,
) -> Any:
    """Re-attach group-aligned ``token_weights`` / ``old_per_token_logps`` stripped by ``tokenize_offline_splits``."""
    if tokenized_split is None or raw_split is None or not hasattr(tokenized_split, "column_names"):
        return tokenized_split
    raw_cols = set(getattr(raw_split, "column_names", ()))
    has_weights = TOKEN_WEIGHTS_COLUMN in raw_cols
    has_old_logps = OLD_PER_TOKEN_LOGPS_COLUMN in raw_cols
    has_rewards = "rewards" in raw_cols and use_maxrl_advantages
    if not (has_weights or has_old_logps or has_rewards):
        return tokenized_split

    group_ids = list(tokenized_split["group_id"])
    comp_ids_col = tokenized_split["completion_input_ids"]

    # Map each group_id to its sequential member index in tokenized_split.
    member_counter: dict[int, int] = defaultdict(int)
    aligned_weights: list[list[float]] = []
    aligned_old_logps: list[list[float]] = []
    raw_rewards: list[float] = []

    raw_weights_col = raw_split[TOKEN_WEIGHTS_COLUMN] if has_weights else None
    raw_old_col = raw_split[OLD_PER_TOKEN_LOGPS_COLUMN] if has_old_logps else None
    raw_rewards_col = raw_split["rewards"] if has_rewards else None

    for row_idx, gid in enumerate(group_ids):
        pos = member_counter[gid]
        member_counter[gid] += 1
        comp_len = len(comp_ids_col[row_idx])
        if raw_weights_col is not None:
            grp_w = raw_weights_col[gid]
            w_vec = grp_w[pos] if pos < len(grp_w) else [1.0] * comp_len
            aligned_weights.append(_align_vector_to_length(w_vec, comp_len, fill=1.0, normalize_mean=True))
        if raw_old_col is not None:
            grp_lp = raw_old_col[gid]
            lp_vec = grp_lp[pos] if pos < len(grp_lp) else [float("nan")] * comp_len
            aligned_old_logps.append(_align_vector_to_length(lp_vec, comp_len, fill=float("nan"), normalize_mean=False))
        if raw_rewards_col is not None:
            raw_rewards.append(float(raw_rewards_col[gid][pos]))

    updated = tokenized_split
    owner = getattr(tokenized_split, "_reference_storage_owner", None)
    if has_weights and TOKEN_WEIGHTS_COLUMN not in updated.column_names:
        updated = updated.add_column(TOKEN_WEIGHTS_COLUMN, aligned_weights)
    if has_old_logps and OLD_PER_TOKEN_LOGPS_COLUMN not in updated.column_names:
        updated = updated.add_column(OLD_PER_TOKEN_LOGPS_COLUMN, aligned_old_logps)
    if has_rewards:
        maxrl_adv = compute_maxrl_group_advantages(raw_rewards, group_ids, eps=maxrl_eps)
        if "advantage" in updated.column_names:
            updated = updated.remove_columns("advantage")
        updated = updated.add_column("advantage", maxrl_adv)
    if owner is not None:
        updated._reference_storage_owner = owner
    return updated


def _fallback_offline_loss(
    per_token_loss: Any,
    supervised_mask: Any,
    group_sizes: Any,
    *,
    loss_type: str,
    max_completion_length: int | None,
    normalizer: Any | None = None,
) -> Any:
    """Exact mirror of Halo's ``offline_loss`` for standalone CPU tests without ``halo`` installed."""
    import torch

    group_weights = 1.0 / group_sizes.float()
    mask_f = supervised_mask.to(per_token_loss.dtype)
    weighted = per_token_loss * group_weights.unsqueeze(1) * mask_f
    counts = mask_f.sum(dim=1, dtype=torch.float32)
    if loss_type == "grpo":
        numerator = (weighted.sum(dim=1, dtype=torch.float32) / counts.clamp_min(1.0)).sum()
        denom = group_weights.sum() if normalizer is None else normalizer
    elif loss_type == "dr_grpo":
        numerator = weighted.sum(dtype=torch.float32)
        if normalizer is None:
            denom = group_weights.sum() * float(max_completion_length or 1)
        else:
            denom = normalizer
    else:  # dapo
        numerator = weighted.sum(dtype=torch.float32)
        denom = (counts * group_weights).sum() if normalizer is None else normalizer
    return numerator / torch.where(denom == 0, torch.ones_like(denom), denom)


def _reduce_offline_loss(
    per_token_loss: Any,
    supervised_mask: Any,
    group_sizes: Any,
    *,
    loss_type: str,
    max_completion_length: int | None,
    normalizer: Any | None = None,
) -> Any:
    try:
        from halo.trainers.grpo.objective.offline_loss import offline_loss as halo_offline_loss
    except ImportError:
        return _fallback_offline_loss(
            per_token_loss,
            supervised_mask,
            group_sizes,
            loss_type=loss_type,
            max_completion_length=max_completion_length,
            normalizer=normalizer,
        )
    return halo_offline_loss(
        per_token_loss,
        supervised_mask,
        group_sizes,
        loss_type=loss_type,
        max_completion_length=max_completion_length,
        normalizer=normalizer,
    )


def build_trace_cispo_trainer_cls(base_cls: type) -> type:
    """Build a ``TraceCISPOTrainer`` subclass over ``base_cls`` (Halo's ``OfflineGRPOTrainer`` or a CPU fake)."""

    class _TraceCISPOTrainer(base_cls):  # type: ignore[valid-type, misc]
        """Method 1: Offline 2D SBFL token-credit CISPO/DAPO/GSPO trainer with optional Anchor-KL."""

        SUPPORTS_CP = False
        PP_REFUSAL = (
            "TraceCISPOTrainer computes 2D token-credit CISPO/DAPO/GSPO and optional Anchor-KL "
            "in _compute_loss_inner, which Halo's pipeline loss adapter does not invoke; use DP/FSDP/EP."
        )

        def __init__(
            self,
            *args: Any,
            trace_objective: str = "cispo",
            gspo_clip_mode: str = "cispo",
            eps_low: float = 0.20,
            eps_high: float = 0.28,
            use_maxrl_advantages: bool = False,
            maxrl_eps: float = 1e-4,
            anchor_dataset: Any = None,
            anchor_kl_coef: float = 0.0,
            anchor_jsd_beta: float = 0.5,
            anchor_temperature: float = 1.0,
            anchor_every_n_steps: int = 1,
            anchor_batch_size: int = 1,
            **kwargs: Any,
        ) -> None:
            if trace_objective not in TRACE_RL_OBJECTIVES:
                raise ValueError(f"trace_objective must be one of {TRACE_RL_OBJECTIVES}, got {trace_objective!r}")
            if anchor_kl_coef < 0.0 or not math.isfinite(anchor_kl_coef):
                raise ValueError(f"anchor_kl_coef must be finite and >= 0, got {anchor_kl_coef}")

            self.trace_objective = trace_objective
            self.gspo_clip_mode = gspo_clip_mode
            self.eps_low = float(eps_low)
            self.eps_high = float(eps_high)
            self.use_maxrl_advantages = bool(use_maxrl_advantages)
            self.maxrl_eps = float(maxrl_eps)
            self.anchor_kl_coef = float(anchor_kl_coef)
            self.anchor_jsd_beta = float(anchor_jsd_beta)
            self.anchor_temperature = float(anchor_temperature)
            self.anchor_every_n_steps = max(1, int(anchor_every_n_steps))
            self._anchor_step_counter = 0
            self._anchor_jsd_buffer: list[float] = []

            logps_params = [
                p
                for p in inspect.signature(self._get_per_token_logps).parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            self._logps_accepts_vision = (
                any(p.name == "vision_inputs" for p in logps_params) or len(logps_params) >= 5
            )

            model_arg = kwargs.get("model") if "model" in kwargs else (args[0] if args else None)
            cfg_arg = kwargs.get("args") if "args" in kwargs else (args[1] if len(args) > 1 else None)
            raw_train = kwargs.get("train_dataset")
            raw_eval = kwargs.get("eval_dataset")

            if cfg_arg is not None:
                pg_form = getattr(cfg_arg, "policy_gradient_formulation", "reinforce")
                if pg_form != "reinforce":
                    raise ValueError(
                        f"TraceCISPOTrainer uses importance-ratio objective {self.trace_objective!r} and does not "
                        f"support policy_gradient_formulation={pg_form!r}; set policy_gradient_formulation='reinforce'."
                    )

            super().__init__(*args, **kwargs)

            self.train_dataset = _attach_optional_trace_columns(
                getattr(self, "train_dataset", None),
                raw_train,
                use_maxrl_advantages=self.use_maxrl_advantages,
                maxrl_eps=self.maxrl_eps,
            )
            self.eval_dataset = _attach_optional_trace_columns(
                getattr(self, "eval_dataset", None),
                raw_eval,
                use_maxrl_advantages=self.use_maxrl_advantages,
                maxrl_eps=self.maxrl_eps,
            )
            if getattr(self, "data_collator", None) is not None and not isinstance(
                self.data_collator, TraceCISPODataCollator
            ):
                self.data_collator = TraceCISPODataCollator(self.data_collator)

            self._anchor_cycler: AnchorBatchCycler | None = None
            if self.anchor_kl_coef > 0.0 and anchor_dataset is not None:
                pad_id = getattr(self, "padding_value", 0) or 0
                self._anchor_cycler = AnchorBatchCycler(
                    anchor_dataset,
                    batch_size=anchor_batch_size,
                    pad_token_id=pad_id,
                    processing_class=getattr(self, "processing_class", None),
                    max_length=getattr(getattr(self, "args", None), "max_length", None),
                )

        def _call_get_per_token_logps(
            self, model: Any, input_ids: Any, attention_mask: Any, logits_to_keep: int, vision_inputs: Any
        ) -> Any:
            if self._logps_accepts_vision:
                return self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs)
            return self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        def _compute_loss_inner(self, model: Any, inputs: dict[str, Any], normalizer: Any = None) -> Any:
            import torch

            if getattr(getattr(self, "parallelism_config", None), "is_cp_mode", False):
                return super()._compute_loss_inner(model, inputs, normalizer)

            joined = self._joined_rows(inputs)
            if len(joined) == 4:
                input_ids, attention_mask, logits_to_keep, vision_inputs = joined
            else:
                input_ids, attention_mask, logits_to_keep = joined
                vision_inputs = None
            completion_mask = inputs["completion_attention_mask"]
            advantages = inputs["advantage"]
            logps = self._call_get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs)

            ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
            need_ref = self.beta != 0.0 or (OLD_PER_TOKEN_LOGPS_COLUMN not in inputs and ref_logps is None)
            if ref_logps is None and need_ref:
                if getattr(self, "_precompute_reference", False):
                    if self.beta != 0.0:
                        raise RuntimeError("TraceCISPOTrainer needs checkpointed ref_per_token_logps when kl_beta > 0")
                elif hasattr(self, "_reference_policy"):
                    try:
                        with torch.no_grad(), self._reference_policy() as reference:
                            ref_logps = self._call_get_per_token_logps(
                                reference, input_ids, attention_mask, logits_to_keep, vision_inputs
                            )
                    except Exception:  # noqa: BLE001 - fall back to detached on-policy logps if no ref exists
                        if self.beta != 0.0:
                            raise
                        ref_logps = None

            old_logps = inputs.get(OLD_PER_TOKEN_LOGPS_COLUMN)
            if old_logps is None:
                old_logps = ref_logps.detach() if ref_logps is not None else logps.detach()
            else:
                old_logps = old_logps.to(device=logps.device, dtype=logps.dtype)
                # Positions missing stored behavior logprobs (e.g., appended EOS) default to ratio=1.0.
                old_logps = torch.where(torch.isfinite(old_logps), old_logps, logps.detach())

            # Honor stock OfflineGRPO min_log_prob floor on negative-advantage rows (incl. scheduled value on model).
            min_lp = getattr(self.model, "min_log_prob", getattr(self, "min_log_prob", None))
            logps_for_loss = logps
            if min_lp is not None:
                neg_rows = (advantages < 0).unsqueeze(1)
                logps_for_loss = torch.where(neg_rows, logps.clamp(min=float(min_lp)), logps)

            token_weights = inputs.get(TOKEN_WEIGHTS_COLUMN)
            if token_weights is None:
                token_weights = torch.ones_like(logps)
            else:
                token_weights = token_weights.to(device=logps.device, dtype=logps.dtype)

            token_advantages = advantages.unsqueeze(1).to(logps.dtype) * token_weights

            per_token_loss, sample_values = trace_rl_token_objective(
                logps_for_loss,
                old_logps,
                token_advantages,
                objective=self.trace_objective,
                eps_low=self.eps_low,
                eps_high=self.eps_high,
                kl_beta=self.beta,
                ref_logps=ref_logps,
                supervised_mask=completion_mask,
                gspo_clip_mode=self.gspo_clip_mode,
            )
            sample_values["logps_unclamped"] = logps.detach()

            loss = _reduce_offline_loss(
                per_token_loss,
                completion_mask,
                inputs["group_size"],
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
                normalizer=normalizer,
            )

            # Filter diagnostics strictly to Halo's _SIGN_METRIC_KEYS so _record_sign_metrics never KeyErrors.
            allowed_keys = getattr(self, "_SIGN_METRIC_KEYS", None)
            if allowed_keys is not None:
                sign_payload = {k: v for k, v in sample_values.items() if k in allowed_keys}
            else:
                sign_payload = sample_values
            self._record_sign_metrics(sign_payload, advantages, completion_mask)

            if self.anchor_kl_coef > 0.0 and self._anchor_cycler is not None and model.training:
                self._anchor_step_counter += 1
                if self._anchor_step_counter % self.anchor_every_n_steps == 0:
                    a_ids, a_attn, a_resp = self._anchor_cycler.next_batch(input_ids.device)
                    anchor_loss = compute_lora_anchor_jsd(
                        model,
                        a_ids,
                        a_attn,
                        a_resp,
                        jsd_beta=self.anchor_jsd_beta,
                        temperature=self.anchor_temperature,
                    )
                    self._anchor_jsd_buffer.append(float(anchor_loss.detach().item()))
                    loss = loss + self.anchor_kl_coef * anchor_loss

            return loss

        def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
            mode = "train" if getattr(getattr(self, "model", None), "training", True) else "eval"
            if mode == "train" and self._anchor_jsd_buffer:
                logs = {**logs, "anchor_jsd": sum(self._anchor_jsd_buffer) / len(self._anchor_jsd_buffer)}
                self._anchor_jsd_buffer.clear()
            super().log(logs, start_time)

    _TraceCISPOTrainer.__name__ = "TraceCISPOTrainer"
    _TraceCISPOTrainer.__qualname__ = "TraceCISPOTrainer"
    return _TraceCISPOTrainer


def get_trace_cispo_trainer_cls() -> type:
    """Lazily import Halo's ``OfflineGRPOTrainer`` and return the concrete ``TraceCISPOTrainer`` subclass."""
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

    return build_trace_cispo_trainer_cls(OfflineGRPOTrainer)


try:
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer as _HaloOfflineGRPOTrainer

    TraceCISPOTrainer = build_trace_cispo_trainer_cls(_HaloOfflineGRPOTrainer)
except ImportError:

    class TraceCISPOTrainer:  # type: ignore[no-redef]
        """Lazy placeholder when Halo 1.3.0 is not installed (use ``build_trace_cispo_trainer_cls`` in CPU tests)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "TraceCISPOTrainer requires Halo 1.3.0 (halo.trainers.grpo.offline.trainer.OfflineGRPOTrainer). "
                "For CPU unit testing without Halo installed, use build_trace_cispo_trainer_cls(FakeBase)."
            )
