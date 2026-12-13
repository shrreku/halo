"""Custom Halo 1.3.0 trainer extensions and pure-Python/PyTorch credit/loss primitives.

All modules keep ``torch`` and ``halo`` imports lazy or optional so pure-Python helpers and
unit tests run cleanly in minimal CPU environments, while subclasses instantiate natively
inside stock Halo 1.3.0 containers with zero patches outside ``competition/policyforge/``.
"""

from .anchor_kl import (
    AnchorBatchCycler,
    compute_lora_anchor_jsd,
    generalized_jsd_from_logits,
    has_softcap_or_composite_head,
    unwrap_for_adapter_toggle,
)
from .callbacks import LoRAEMACallback
from .causal_ast_credit import enrich_wake_group_with_causal_credit
from .sparse_topk_anchor_kl import SparseTopKAnchorDataset, cache_sparse_topk, compute_sparse_topk_anchor_kl
from .nora import apply_nora_unit_norm_init
from .cross_version import build_cross_version_pairs
from .diff_kl_smpo import (
    DiffKLSMPOTrainer,
    build_diff_kl_smpo_trainer_cls,
    compute_diff_token_weights,
    diff_kl_smpo_loss,
)
from .lora_ref_sdpo import (
    LoRARefSelfDistillationTrainer,
    build_lora_ref_sdpo_trainer_cls,
    compute_lora_ref_kl,
)
from .opposite_pair_loss import (
    opposite_pair_joint_loss,
    opposite_pair_smpo_loss,
    smooth_min_joint_margin,
)
from .sbfl_credit import (
    build_token_credit_weights,
    build_egca_v2_weights,
    compute_ochiai_line_suspiciousness,
    find_ast_error_line,
    find_multi_fence_span,
    score_amendment_pair_group,
)
from .trace_cispo import (
    TraceCISPODataCollator,
    TraceCISPOTrainer,
    build_trace_cispo_trainer_cls,
    compute_maxrl_group_advantages,
    trace_rl_token_objective,
)

__all__ = [
    "LoRAEMACallback",
    "apply_nora_unit_norm_init",
    "AnchorBatchCycler",
    "SparseTopKAnchorDataset",
    "DiffKLSMPOTrainer",
    "LoRARefSelfDistillationTrainer",
    "TraceCISPODataCollator",
    "TraceCISPOTrainer",
    "build_cross_version_pairs",
    "build_diff_kl_smpo_trainer_cls",
    "build_lora_ref_sdpo_trainer_cls",
    "build_token_credit_weights",
    "build_egca_v2_weights",
    "build_trace_cispo_trainer_cls",
    "cache_sparse_topk",
    "compute_diff_token_weights",
    "compute_lora_anchor_jsd",
    "compute_lora_ref_kl",
    "compute_maxrl_group_advantages",
    "compute_ochiai_line_suspiciousness",
    "compute_sparse_topk_anchor_kl",
    "diff_kl_smpo_loss",
    "enrich_wake_group_with_causal_credit",
    "find_ast_error_line",
    "find_multi_fence_span",
    "generalized_jsd_from_logits",
    "has_softcap_or_composite_head",
    "opposite_pair_joint_loss",
    "opposite_pair_smpo_loss",
    "score_amendment_pair_group",
    "smooth_min_joint_margin",
    "trace_rl_token_objective",
    "unwrap_for_adapter_toggle",
]
