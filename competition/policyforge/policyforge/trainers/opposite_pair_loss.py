"""Optional Arm D loss helper: smooth-min worst-direction joint margin over opposite policy pairs.

Given paired opposite-version preference margins for each atomic policy unit (P, Q, A, B):
  - Forward margin (under P: A > B): m_+ = log p(A | P) - log p(B | P)
  - Reverse margin (under Q: B > A): m_- = log p(B | Q) - log p(A | Q)

Standard per-example preference loss averages L(m_+) and L(m_-), allowing response-only
shortcuts to inflate one direction while hurting the reverse. The smooth-min joint margin:

    m_joint = -tau * (logsumexp([-m_+ / tau, -m_- / tau]) - log(2))

satisfies:
  1. Exact parity identity: m_joint(m, m) == m.
  2. Bounded between min(m_+, m_-) and (m_+ + m_-) / 2, approaching hard min as tau -> 0+.
  3. Exponential worst-direction gradient dominance:
       |d m_joint / d m_-| / |d m_joint / d m_+| = exp((m_+ - m_-) / tau),
     so when one direction succeeds and the reverse fails, gradients concentrate on fixing
     the failing reverse direction.
  4. Strict response-only shortcut penalty: shifting (m + delta, m - delta) strictly lowers
     m_joint for any delta != 0.

All PyTorch imports stay lazy so pure-Python callers and minimal CPU environments can import
``policyforge.trainers`` without requiring PyTorch.
"""

from __future__ import annotations

import math
from typing import Any

from .diff_kl_smpo import SMPO_LOSS_TYPES, _apply_margin_loss, _k3_kl_mean


def _safe_mean(values: Any) -> Any:
    if values.numel() == 0:
        return values.sum() * 0.0
    return values.sum() / float(values.numel())


def smooth_min_joint_margin(
    forward_margins: Any,
    reverse_margins: Any,
    *,
    temperature: float = 0.25,
) -> tuple[Any, tuple[Any, Any]]:
    """Compute zero-bias smooth-min joint margin and per-direction softmax weights.

    Returns ``(joint_margin, (w_forward, w_reverse))`` where ``w_forward + w_reverse == 1``
    and ``w_forward == d(joint_margin)/d(forward_margins)``.
    """
    import torch

    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    fwd = forward_margins.float()
    rev = reverse_margins.float()
    if fwd.shape != rev.shape:
        raise ValueError(f"forward_margins shape {tuple(fwd.shape)} != reverse_margins shape {tuple(rev.shape)}")

    inv_tau = 1.0 / float(temperature)
    neg_scaled = torch.stack((-fwd * inv_tau, -rev * inv_tau), dim=-1)
    # Zero-bias smooth-min: equals exact m when fwd == rev == m, and approaches min(fwd, rev) as tau -> 0+.
    joint = -float(temperature) * (torch.logsumexp(neg_scaled, dim=-1) - math.log(2.0))
    weights = torch.softmax(neg_scaled, dim=-1)
    return joint, (weights[..., 0], weights[..., 1])


def opposite_pair_joint_loss(
    forward_margins: Any,
    reverse_margins: Any,
    *,
    beta: float = 1.2,
    margin: float = 0.2,
    temperature: float = 0.25,
    loss_type: str = "smooth_lower_bound",
) -> tuple[Any, dict[str, Any]]:
    """Compute Arm D smooth-min worst-direction joint margin loss over paired margins."""
    import torch

    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta}")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin}")
    if loss_type not in SMPO_LOSS_TYPES:
        raise ValueError(f"Unknown loss_type {loss_type!r}; expected one of {SMPO_LOSS_TYPES}")

    fwd = forward_margins.float()
    rev = reverse_margins.float()
    joint, (w_fwd, w_rev) = smooth_min_joint_margin(fwd, rev, temperature=temperature)

    scaled = float(beta) * (joint - float(margin))
    per_unit_loss = _apply_margin_loss(scaled, loss_type)
    loss = _safe_mean(per_unit_loss)

    min_margin = torch.minimum(fwd.detach(), rev.detach())
    both_ok = ((fwd.detach() > 0.0) & (rev.detach() > 0.0)).float()
    metrics = {
        "joint_margin": _safe_mean(joint.detach()),
        "forward_margin": _safe_mean(fwd.detach()),
        "reverse_margin": _safe_mean(rev.detach()),
        "min_margin": _safe_mean(min_margin),
        "margin_gap_abs": _safe_mean((fwd.detach() - rev.detach()).abs()),
        "worst_dir_weight_forward": _safe_mean(w_fwd.detach()),
        "worst_dir_weight_reverse": _safe_mean(w_rev.detach()),
        "both_directions_acc": _safe_mean(both_ok),
        "joint_margin_loss": loss.detach(),
    }
    return loss, metrics


def _weighted_seq_logp(logps: Any, mask: Any, weights: Any | None) -> tuple[Any, Any, Any]:
    import torch

    lp = logps.float()
    m = mask.float()
    w = torch.ones_like(lp) if weights is None else weights.to(device=lp.device, dtype=torch.float32)
    eff = w * m
    denom = eff.sum(dim=-1).clamp_min(1e-6)
    return (lp * eff).sum(dim=-1) / denom, eff, denom


def opposite_pair_smpo_loss(
    fwd_chosen_logps: Any,
    fwd_rejected_logps: Any,
    fwd_chosen_mask: Any,
    fwd_rejected_mask: Any,
    rev_chosen_logps: Any,
    rev_rejected_logps: Any,
    rev_chosen_mask: Any,
    rev_rejected_mask: Any,
    *,
    fwd_chosen_weights: Any | None = None,
    fwd_rejected_weights: Any | None = None,
    rev_chosen_weights: Any | None = None,
    rev_rejected_weights: Any | None = None,
    beta: float = 1.2,
    margin: float = 0.2,
    temperature: float = 0.25,
    sft_diff_coef: float = 0.25,
    ref_kl_coef: float = 0.05,
    chosen_ref_kl_weight: float = 1.0,
    rejected_ref_kl_weight: float = 0.25,
    ref_fwd_chosen_logps: Any | None = None,
    ref_fwd_rejected_logps: Any | None = None,
    ref_rev_chosen_logps: Any | None = None,
    ref_rev_rejected_logps: Any | None = None,
    unclipped_fwd_chosen_logps: Any | None = None,
    unclipped_fwd_rejected_logps: Any | None = None,
    unclipped_rev_chosen_logps: Any | None = None,
    unclipped_rev_rejected_logps: Any | None = None,
    loss_type: str = "smooth_lower_bound",
) -> tuple[Any, dict[str, Any]]:
    """End-to-end Arm D Diff-KL-SMPO loss with smooth-min worst-direction joint margin.

    Combines:
      - Smooth-min worst-direction joint margin over (P: A>B, Q: B>A) diff-weighted sequence margins
      - Localized chosen diff-NLL averaged symmetrically across forward and reverse directions
      - Clamped k3 LoRA-reference KL with exact zero value at policy==reference parity
    """
    import torch

    if not math.isfinite(sft_diff_coef) or sft_diff_coef < 0.0:
        raise ValueError(f"sft_diff_coef must be finite and >= 0, got {sft_diff_coef}")
    if not math.isfinite(ref_kl_coef) or ref_kl_coef < 0.0:
        raise ValueError(f"ref_kl_coef must be finite and >= 0, got {ref_kl_coef}")
    if any(not math.isfinite(w) or w < 0.0 for w in (chosen_ref_kl_weight, rejected_ref_kl_weight)):
        raise ValueError("reference KL weights must be finite and nonnegative")

    fc_seq, fc_eff, fc_den = _weighted_seq_logp(fwd_chosen_logps, fwd_chosen_mask, fwd_chosen_weights)
    fr_seq, _, _ = _weighted_seq_logp(fwd_rejected_logps, fwd_rejected_mask, fwd_rejected_weights)
    rc_seq, rc_eff, rc_den = _weighted_seq_logp(rev_chosen_logps, rev_chosen_mask, rev_chosen_weights)
    rr_seq, _, _ = _weighted_seq_logp(rev_rejected_logps, rev_rejected_mask, rev_rejected_weights)

    fwd_margins = fc_seq - fr_seq
    rev_margins = rc_seq - rr_seq

    margin_loss, metrics = opposite_pair_joint_loss(
        fwd_margins,
        rev_margins,
        beta=beta,
        margin=margin,
        temperature=temperature,
        loss_type=loss_type,
    )

    fc_nll_src = fwd_chosen_logps.float() if unclipped_fwd_chosen_logps is None else unclipped_fwd_chosen_logps.float()
    rc_nll_src = rev_chosen_logps.float() if unclipped_rev_chosen_logps is None else unclipped_rev_chosen_logps.float()
    fwd_nll = ((-fc_nll_src) * fc_eff).sum(dim=-1) / fc_den
    rev_nll = ((-rc_nll_src) * rc_eff).sum(dim=-1) / rc_den
    sft_loss = 0.5 * (_safe_mean(fwd_nll) + _safe_mean(rev_nll))

    fr_kl_src = fwd_rejected_logps.float() if unclipped_fwd_rejected_logps is None else unclipped_fwd_rejected_logps.float()
    rr_kl_src = rev_rejected_logps.float() if unclipped_rev_rejected_logps is None else unclipped_rev_rejected_logps.float()

    ref_kl = torch.zeros((), dtype=torch.float32, device=fc_seq.device)
    clamp_frac = ref_kl
    if ref_kl_coef > 0.0 and fc_seq.numel() > 0:
        kl_specs = (
            (fc_nll_src, ref_fwd_chosen_logps, fwd_chosen_mask, chosen_ref_kl_weight),
            (fr_kl_src, ref_fwd_rejected_logps, fwd_rejected_mask, rejected_ref_kl_weight),
            (rc_nll_src, ref_rev_chosen_logps, rev_chosen_mask, chosen_ref_kl_weight),
            (rr_kl_src, ref_rev_rejected_logps, rev_rejected_mask, rejected_ref_kl_weight),
        )
        kl_terms = []
        kl_weights = []
        for lp, ref_lp, m, w in kl_specs:
            if ref_lp is not None:
                kl_terms.append(_k3_kl_mean(lp, ref_lp, m))
                kl_weights.append(w)
        if kl_terms:
            terms, capped, counts = zip(*kl_terms)
            tot_w = sum(kl_weights)
            ref_kl = sum(w * t for w, t in zip(kl_weights, terms)) / (tot_w if tot_w > 0 else len(terms))
            clamp_frac = sum(capped) / sum(counts).clamp_min(1)

    total_loss = margin_loss + float(sft_diff_coef) * sft_loss + float(ref_kl_coef) * ref_kl
    metrics.update({
        "margin_loss": margin_loss.detach(),
        "sft_loss/chosen": sft_loss.detach(),
        "ref_kl": ref_kl.detach(),
        "kl_clamp_frac": clamp_frac.detach(),
        "rewards/margins": _safe_mean((float(beta) * 0.5 * (fwd_margins + rev_margins)).detach()),
    })
    return total_loss, metrics
