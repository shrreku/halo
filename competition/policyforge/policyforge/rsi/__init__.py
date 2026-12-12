"""PolicyForge Recursive Self-Improvement (RSI) primitives.

Provides lazy-loaded access to:
- ``sim``: Self-Improvement Memory (SIM) append-only trajectory ledger and retrieval.
- ``harvester``: Wake rollout partitioner and 0/8 Dream Queue harvester.
- ``challenger``: Verifiable train-only Challenger engine and C1 AST mutant-kill referee.
- ``replay``: CPU Dream-RSI reward/advantage policy replay simulator (incl. Astra N2 ties).
- ``pareto_soup``: LoRA alignment auditor, spectral-health telemetry, and Pareto weight-space souper.
- ``causal_probe``: Counterfactual causal layer localizer and Halo LoRA regex emitter (v2-A).
- ``depth_consolidation``: Recurrent 3-to-2 pass computational consolidation builder (v2-B).
- ``meta``: Outer Meta-RSI cycle telemetry ledger, overfitting detector, and multi-turn repair controller.

Imports are lazy via PEP 562 ``__getattr__`` so stdlib-only entry points (``sim``, ``replay``,
``harvester``, ``challenger``, ``depth_consolidation``, ``meta``) never require NumPy at import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # causal_probe (requires numpy)
    "CAUSAL_PROBE_SCHEMA_VERSION": ("causal_probe", "CAUSAL_PROBE_SCHEMA_VERSION"),
    "build_halo_layer_regex": ("causal_probe", "build_halo_layer_regex"),
    "score_layer_edit_sensitivity": ("causal_probe", "score_layer_edit_sensitivity"),
    "select_causal_layers": ("causal_probe", "select_causal_layers"),
    "validate_regex_against_module_names": ("causal_probe", "validate_regex_against_module_names"),
    # challenger
    "CHALLENGER_SCHEMA_VERSION": ("challenger", "CHALLENGER_SCHEMA_VERSION"),
    "challenger_frontier_reward": ("challenger", "challenger_frontier_reward"),
    "mine_targeted_train_amendments": ("challenger", "mine_targeted_train_amendments"),
    "verify_challenger_amendment": ("challenger", "verify_challenger_amendment"),
    # depth_consolidation
    "DEPTH_CONSOLIDATION_SCHEMA_VERSION": ("depth_consolidation", "DEPTH_CONSOLIDATION_SCHEMA_VERSION"),
    "build_depth_consolidation": ("depth_consolidation", "build_depth_consolidation"),
    "c1_verdict": ("depth_consolidation", "c1_verdict"),
    "shallow_student_config": ("depth_consolidation", "shallow_student_config"),
    "write_shallow_student_snapshot": ("depth_consolidation", "write_shallow_student_snapshot"),
    # harvester
    "HARVESTER_SCHEMA_VERSION": ("harvester", "HARVESTER_SCHEMA_VERSION"),
    "classify_failure_reply": ("harvester", "classify_failure_reply"),
    "harvest_wake_rollouts": ("harvester", "harvest_wake_rollouts"),
    "join_e4_samples_and_rewards": ("harvester", "join_e4_samples_and_rewards"),
    # hypotheses
    "HYPOTHESIS_SCHEMA_VERSION": ("hypotheses", "HYPOTHESIS_SCHEMA_VERSION"),
    "HypothesisValidationError": ("hypotheses", "HypothesisValidationError"),
    "VALID_HYPOTHESIS_CATEGORIES": ("hypotheses", "VALID_HYPOTHESIS_CATEGORIES"),
    "VALID_HYPOTHESIS_SCOPES": ("hypotheses", "VALID_HYPOTHESIS_SCOPES"),
    "VALID_HYPOTHESIS_STATUSES": ("hypotheses", "VALID_HYPOTHESIS_STATUSES"),
    "append_hypothesis": ("hypotheses", "append_hypothesis"),
    "load_hypotheses": ("hypotheses", "load_hypotheses"),
    "next_hypothesis_id": ("hypotheses", "next_hypothesis_id"),
    "query_hypotheses": ("hypotheses", "query_hypotheses"),
    "render_hypotheses_markdown": ("hypotheses", "render_hypotheses_markdown"),
    "update_hypothesis_status": ("hypotheses", "update_hypothesis_status"),
    "validate_hypothesis": ("hypotheses", "validate_hypothesis"),
    # meta
    "META_SCHEMA_VERSION": ("meta", "META_SCHEMA_VERSION"),
    "MetaValidationError": ("meta", "MetaValidationError"),
    "REPORT_ONLY_SPLITS": ("meta", "REPORT_ONLY_SPLITS"),
    "SELECTION_OOD_SPLITS": ("meta", "SELECTION_OOD_SPLITS"),
    "append_cycle": ("meta", "append_cycle"),
    "bare_code_faults": ("meta", "bare_code_faults"),
    "build_turn2_repair_prompt": ("meta", "build_turn2_repair_prompt"),
    "c1_executes": ("meta", "c1_executes"),
    "c1_receipt_sha256": ("meta", "c1_receipt_sha256"),
    "compute_dream_to_wake_conversion": ("meta", "compute_dream_to_wake_conversion"),
    "cycle_to_sim_entry": ("meta", "cycle_to_sim_entry"),
    "diagnose_rsi_loop": ("meta", "diagnose_rsi_loop"),
    "exact_paired_sign_test": ("meta", "exact_paired_sign_test"),
    "filter_while_loop_targets": ("meta", "filter_while_loop_targets"),
    "load_cycles": ("meta", "load_cycles"),
    "render_meta_report": ("meta", "render_meta_report"),
    "select_best_multiturn_candidate": ("meta", "select_best_multiturn_candidate"),
    "sync_cycles_to_sim": ("meta", "sync_cycles_to_sim"),
    "validate_cycle": ("meta", "validate_cycle"),
    # pareto_soup
    "PARETO_SOUP_SCHEMA_VERSION": ("pareto_soup", "PARETO_SOUP_SCHEMA_VERSION"),
    "audit_adapter_alignment": ("pareto_soup", "audit_adapter_alignment"),
    "SPECTRAL_HEALTH_SCHEMA_VERSION": ("pareto_soup", "SPECTRAL_HEALTH_SCHEMA_VERSION"),
    "audit_adapter_spectral_health": ("pareto_soup", "audit_adapter_spectral_health"),
    "build_soup_sweep_plan": ("pareto_soup", "build_soup_sweep_plan"),
    "generate_simplex_candidates": ("pareto_soup", "generate_simplex_candidates"),
    "pareto_rank_candidates": ("pareto_soup", "pareto_rank_candidates"),
    # preflight
    "PREFLIGHT_SCHEMA_VERSION": ("preflight", "PREFLIGHT_SCHEMA_VERSION"),
    "audit_rsi_maintenance": ("preflight", "audit_rsi_maintenance"),
    "interleave_stratified_pool": ("preflight", "interleave_stratified_pool"),
    "validate_experiment_spec": ("preflight", "validate_experiment_spec"),
    "validate_preference_pairs": ("preflight", "validate_preference_pairs"),
    "validate_wake_pool": ("preflight", "validate_wake_pool"),
    "verify_pairs_provenance_sidecar": ("preflight", "verify_pairs_provenance_sidecar"),
    # replay
    "REPLAY_SCHEMA_VERSION": ("replay", "REPLAY_SCHEMA_VERSION"),
    "RewardPolicy": ("replay", "RewardPolicy"),
    "compute_advantages": ("replay", "compute_advantages"),
    "load_e4_replay_groups": ("replay", "load_e4_replay_groups"),
    "render_replay_markdown": ("replay", "render_replay_markdown"),
    "replay_policies": ("replay", "replay_policies"),
    # sim
    "SIM_SCHEMA_VERSION": ("sim", "SIM_SCHEMA_VERSION"),
    "SIMValidationError": ("sim", "SIMValidationError"),
    "VALID_SCOPES": ("sim", "VALID_SCOPES"),
    "VALID_VERDICTS": ("sim", "VALID_VERDICTS"),
    "append_sim": ("sim", "append_sim"),
    "compute_deltas": ("sim", "compute_deltas"),
    "load_sim": ("sim", "load_sim"),
    "query_sim": ("sim", "query_sim"),
    "render_brief_context": ("sim", "render_brief_context"),
    "validate_entry": ("sim", "validate_entry"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        submod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(f".{submod_name}", __name__)
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
