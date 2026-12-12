"""Counterfactual Causal Layer Localizer for Adaptive Selective-Layer RL (PolicyForge-RSI v2-A, H01/H04).

Identifies which transformer layers carry the strongest causal edit sensitivity on train-only
counterfactual policy amendments:

1. Strictly enforces eval boundaries: refuses any path matching ``FORBIDDEN_EVAL_TOKENS`` or
   any amendment whose ``split != "train"`` before touching model weights or scoring layers.
2. Pure-NumPy layer sensitivity scoring (``score_layer_edit_sensitivity``):
   - RMS-normalizes paired hidden states ``(old_states[l], new_states[l])`` per case.
   - Computes ``delta = new_norm - old_norm``, changed vs unchanged L2 shift norms, and
     ``contrastive_ratio = changed_shift_norm / (unchanged_shift_norm + 1e-8)``.
   - Fits a closed-form ridge linear probe (primal when D <= N_train, dual/Woodbury when D > N_train)
     on a deterministic stratified 75/25 split to predict ``is_changed`` from ``delta``, evaluated
     with exact tie-aware Mann-Whitney U AUROC (zero sklearn or torch dependency).
   - Combines ``linear_auroc`` and normalized ``log1p(contrastive_ratio)`` into a strictly finite
     ``causal_score``.
3. Adaptive layer selection (``select_causal_layers``) in ``top_k`` or contiguous ``band`` mode,
   paired with matched-budget ``random_control`` and ``upper_half_control`` (L2 baseline) arms.
4. Halo-compatible PEFT ``lora_target_modules`` regex emission (``build_halo_layer_regex``) for
   both text-only CausalLMs (``model.layers``) and multimodal text towers
   (``language_model.layers`` / ``.*language_model\\.layers``), excluding vision towers and
   unselected layers.
5. Lazy-imported PyTorch/Transformers hidden-state extractor (``extract_paired_layer_states``)
   using strictly local checkpoints (``local_files_only=True, token=False``).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from policyforge.train.ortho_lora import FORBIDDEN_EVAL_TOKENS

CAUSAL_PROBE_SCHEMA_VERSION = "policyforge-causal-layer-probe-v1"


def validate_amendments_path(path: Path | str) -> None:
    """Refuse any path containing forbidden evaluation or held-out split tokens."""
    raw = str(path)
    lowered = raw.lower()
    for token in FORBIDDEN_EVAL_TOKENS:
        if token in lowered:
            raise ValueError(
                f"eval-boundary violation: amendments path {raw!r} matches forbidden token {token!r}"
            )


def _as_amendment_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return item.to_dict()
    raise ValueError(f"expected amendment dict or Amendment object, got {type(item).__name__}")


def validate_train_amendments(
    amendments: Iterable[Any],
    *,
    source_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Enforce strict train-only boundary on amendment paths and records."""
    if source_path is not None:
        validate_amendments_path(source_path)

    validated: list[dict[str, Any]] = []
    for idx, raw in enumerate(amendments):
        row = _as_amendment_dict(raw)
        split = row.get("split")
        if not isinstance(split, str) or split != "train":
            raise ValueError(
                f"eval-boundary violation: amendment[{idx}] (id={row.get('id')!r}) has split={split!r}; "
                "only split == 'train' amendments may drive causal layer selection"
            )
        validated.append(row)
    if not validated:
        raise ValueError("no train amendments provided for causal layer probe")
    return validated


def load_train_amendments(path: Path | str) -> list[dict[str, Any]]:
    """Load a train-only amendment JSONL file with strict eval-boundary enforcement."""
    src = Path(path)
    validate_amendments_path(src)
    if not src.is_file():
        raise FileNotFoundError(f"amendments file not found: {src}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {src}:{line_no}: {exc}") from exc
        rows.append(item)
    return validate_train_amendments(rows, source_path=src)


def _format_counterfactual_prompt(policy_text: str, case: dict[str, Any]) -> str:
    case_json = json.dumps(case, sort_keys=True, ensure_ascii=False)
    return (
        "You are evaluating a case against a policy.\n\n"
        f"Policy:\n{policy_text.strip()}\n\n"
        f"Case:\n{case_json}\n\n"
        "Decision:"
    )


def build_counterfactual_pairs(
    amendments: Iterable[Any],
    *,
    max_pairs: int | None = None,
    source_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Expand train-only amendments into balanced (old_prompt, new_prompt, is_changed) counterfactual rows."""
    rows = validate_train_amendments(amendments, source_path=source_path)
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError(f"max_pairs must be positive when provided, got {max_pairs!r}")

    items: list[dict[str, Any]] = []
    seen_prompt_pairs: set[tuple[str, str]] = set()
    pair_count = 0
    for idx, row in enumerate(rows):
        old_ver = row.get("old") or {}
        new_ver = row.get("new") or {}
        old_text = str(old_ver.get("text", "")).strip()
        new_text = str(new_ver.get("text", "")).strip()
        if not old_text or not new_text:
            continue
        aid = str(row.get("id") or f"amendment-{idx}")
        for pair in row.get("pairs", []):
            if max_pairs is not None and pair_count >= max_pairs:
                break
            changed_case = pair.get("changed")
            unchanged_case = pair.get("unchanged")
            if not isinstance(changed_case, dict) or not isinstance(unchanged_case, dict):
                continue
            c_old = _format_counterfactual_prompt(old_text, changed_case)
            c_new = _format_counterfactual_prompt(new_text, changed_case)
            u_old = _format_counterfactual_prompt(old_text, unchanged_case)
            u_new = _format_counterfactual_prompt(new_text, unchanged_case)
            # Reject degenerate pairs where changed and unchanged cases produce identical prompts!
            if c_old == u_old or c_new == u_new or (c_old, c_new) == (u_old, u_new):
                continue
            # Deduplicate exact prompt pairs so identical inputs can never straddle train/val folds.
            if (c_old, c_new) in seen_prompt_pairs or (u_old, u_new) in seen_prompt_pairs:
                continue
            seen_prompt_pairs.add((c_old, c_new))
            seen_prompt_pairs.add((u_old, u_new))

            stratum = str(pair.get("stratum", "ordinary"))
            common = {
                "amendment_id": aid,
                "group_id": aid,
                "family": str(row.get("family", "")),
                "edit_kind": str(row.get("edit_kind", "")),
                "stratum": stratum,
            }
            items.append(
                {
                    **common,
                    "old_prompt": c_old,
                    "new_prompt": c_new,
                    "is_changed": True,
                }
            )
            items.append(
                {
                    **common,
                    "old_prompt": u_old,
                    "new_prompt": u_new,
                    "is_changed": False,
                }
            )
            pair_count += 1
        if max_pairs is not None and pair_count >= max_pairs:
            break

    if not items:
        raise ValueError("no valid (changed, unchanged) case pairs extracted from train amendments")

    # Merge any rows sharing an amendment_id, old_prompt, OR new_prompt into one connected-component group_id
    # so disjoint amendment IDs with identical prompt inputs can NEVER cross train/val or selection/eval folds!
    n_items = len(items)
    parent = list(range(n_items))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_key_owner: dict[tuple[str, str], int] = {}
    for i, item in enumerate(items):
        # Unified ("prompt", text) namespace ensures even cross-side prompt reuse
        # (new_prompt of amendment A == old_prompt of amendment B) merges into one group!
        for key in (
            ("aid", item["amendment_id"]),
            ("prompt", item["old_prompt"]),
            ("prompt", item["new_prompt"]),
        ):
            owner = seen_key_owner.get(key)
            if owner is None:
                seen_key_owner[key] = i
            else:
                _union(owner, i)

    root_label: dict[int, str] = {}
    for i, item in enumerate(items):
        r = _find(i)
        if r not in root_label:
            root_label[r] = item["amendment_id"]
        item["group_id"] = root_label[r]
    return items


def rms_normalize_np(x: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    """Per-row RMS normalization in float64 to suppress attention-sink norm outliers."""
    arr = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + eps)
    return arr / rms


def mann_whitney_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with midrank tie handling (pure NumPy, zero sklearn)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if s.ndim != 1 or y.ndim != 1 or s.shape[0] != y.shape[0]:
        raise ValueError("scores and labels must be 1D arrays of equal length")
    if not np.all(np.isfinite(s)):
        raise ValueError("AUROC scores must be finite")

    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative sample")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    u_stat = float(np.sum(ranks[y_sorted]) - n_pos * (n_pos + 1) / 2.0)
    auroc = u_stat / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auroc)))


def _coerce_binary_labels(is_changed: np.ndarray) -> np.ndarray:
    arr = np.asarray(is_changed)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"is_changed must be a non-empty 1D boolean array, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        labels = arr.copy()
    elif np.issubdtype(arr.dtype, np.integer) and set(np.unique(arr).tolist()).issubset({0, 1}):
        labels = arr.astype(bool)
    else:
        raise ValueError(f"is_changed must be boolean (or binary 0/1 integer), got dtype {arr.dtype}")

    n_pos = int(np.sum(labels))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"is_changed must contain both True (changed) and False (unchanged) labels, "
            f"got n_changed={n_pos}, n_unchanged={n_neg}"
        )
    if n_pos < 2 or n_neg < 2:
        raise ValueError(
            f"is_changed requires at least 2 changed and 2 unchanged samples for train/val probing, "
            f"got n_changed={n_pos}, n_unchanged={n_neg}"
        )
    return labels


def _grouped_train_val_split(
    labels: np.ndarray,
    group_ids: Sequence[Any],
    *,
    val_fraction: float = 0.25,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices strictly by group/amendment lineage so zero prompts or amendments cross folds."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction!r}")
    if len(group_ids) != int(labels.shape[0]):
        raise ValueError(f"group_ids length {len(group_ids)} does not match labels length {labels.shape[0]}")

    group_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        group_to_indices.setdefault(str(gid), []).append(idx)

    unique_groups = sorted(group_to_indices.keys())
    if len(unique_groups) < 2:
        raise ValueError(
            f"grouped split requires at least 2 distinct amendment/lineage groups, got {len(unique_groups)}"
        )

    rng = np.random.default_rng(seed)
    perm = [unique_groups[i] for i in rng.permutation(len(unique_groups))]
    n_val_groups = max(1, min(len(perm) - 1, int(round(len(perm) * val_fraction))))

    # Try cyclic shifts if the initial draw leaves either fold single-class.
    for offset in range(len(perm)):
        ordered = perm[offset:] + perm[:offset]
        val_g = set(ordered[:n_val_groups])
        val_idx = np.sort(np.array([i for g in val_g for i in group_to_indices[g]], dtype=np.int64))
        train_idx = np.sort(
            np.array([i for g, idxs in group_to_indices.items() if g not in val_g for i in idxs], dtype=np.int64)
        )
        if (
            train_idx.size > 0
            and val_idx.size > 0
            and np.any(labels[train_idx])
            and np.any(~labels[train_idx])
            and np.any(labels[val_idx])
            and np.any(~labels[val_idx])
        ):
            return train_idx, val_idx

    raise ValueError(
        "could not form a grouped train/val split with both changed and unchanged labels in each fold"
    )


def _stratified_train_val_split(
    labels: np.ndarray,
    *,
    val_fraction: float = 0.25,
    seed: int = 0,
    group_ids: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if group_ids is not None:
        return _grouped_train_val_split(labels, group_ids, val_fraction=val_fraction, seed=seed)
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction!r}")
    pos_idx = np.flatnonzero(labels)
    neg_idx = np.flatnonzero(~labels)
    rng = np.random.default_rng(seed)
    pos_perm = rng.permutation(pos_idx)
    neg_perm = rng.permutation(neg_idx)

    n_pos_val = max(1, min(len(pos_idx) - 1, int(round(len(pos_idx) * val_fraction))))
    n_neg_val = max(1, min(len(neg_idx) - 1, int(round(len(neg_idx) * val_fraction))))

    val_idx = np.sort(np.concatenate([pos_perm[:n_pos_val], neg_perm[:n_neg_val]]))
    train_idx = np.sort(np.concatenate([pos_perm[n_pos_val:], neg_perm[n_neg_val:]]))
    return train_idx, val_idx


def _ridge_probe_auroc(
    delta: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    ridge_alpha: float = 1.0,
) -> float:
    x_tr = delta[train_idx]
    y_tr = labels[train_idx]
    x_val = delta[val_idx]
    y_val = labels[val_idx]

    mu = x_tr.mean(axis=0, keepdims=True)
    xc_tr = x_tr - mu
    xc_val = x_val - mu

    y_signed = np.where(y_tr, 1.0, -1.0)
    yc_tr = y_signed - y_signed.mean()

    n_tr, dim = xc_tr.shape
    alpha = max(float(ridge_alpha), 1e-6)
    if dim <= n_tr:
        gram = xc_tr.T @ xc_tr + alpha * np.eye(dim, dtype=np.float64)
        weights = np.linalg.solve(gram, xc_tr.T @ yc_tr)
    else:
        # Dual / Woodbury ridge identity: exact closed-form weights in O(N_tr^3).
        kernel = xc_tr @ xc_tr.T + alpha * np.eye(n_tr, dtype=np.float64)
        dual = np.linalg.solve(kernel, yc_tr)
        weights = xc_tr.T @ dual

    val_scores = xc_val @ weights
    if not np.all(np.isfinite(val_scores)):
        # Stable fallback to class mean-difference direction.
        pos_mean = x_tr[y_tr].mean(axis=0)
        neg_mean = x_tr[~y_tr].mean(axis=0)
        val_scores = xc_val @ (pos_mean - neg_mean)
    return mann_whitney_auroc(val_scores, y_val)


def score_layer_edit_sensitivity(
    old_states: dict[int, np.ndarray],
    new_states: dict[int, np.ndarray],
    is_changed: np.ndarray,
    *,
    seed: int = 0,
    val_fraction: float = 0.25,
    ridge_alpha: float = 1.0,
    eps: float = 1e-8,
    group_ids: Sequence[Any] | None = None,
) -> dict[int, dict[str, float | int]]:
    """Score each transformer layer's causal sensitivity to policy amendments (pure NumPy).

    Args:
        old_states: Mapping ``layer_idx -> array(N, D)`` under the old policy version.
        new_states: Mapping ``layer_idx -> array(N, D)`` under the new policy version.
        is_changed: Boolean array ``(N,)`` where ``True`` marks cases whose oracle outcome flips.
        seed: Deterministic seed for the linear-probe train/val split.
        val_fraction: Validation fraction for the linear probe (default 0.25).
        ridge_alpha: L2 regularization for the closed-form ridge linear probe.
        eps: Numerical floor for RMS normalization and contrastive ratio denominator.
        group_ids: Optional length-``N`` amendment/lineage IDs; when provided, train/val splitting
            is strictly grouped so zero amendments or prompt pairs cross folds.

    Returns:
        Mapping ``layer_idx -> metrics dict`` containing ``changed_shift_norm``,
        ``unchanged_shift_norm``, ``contrastive_ratio``, ``linear_auroc``, and ``causal_score``.
    """
    if not old_states or not new_states:
        raise ValueError("old_states and new_states must be non-empty dicts keyed by layer index")

    old_keys = set(old_states.keys())
    new_keys = set(new_states.keys())
    if old_keys != new_keys:
        raise ValueError(
            f"mismatched layer keys between old_states ({sorted(old_keys)}) and new_states ({sorted(new_keys)})"
        )

    labels = _coerce_binary_labels(is_changed)
    n_samples = int(labels.shape[0])
    n_changed = int(np.sum(labels))
    n_unchanged = int(n_samples - n_changed)
    train_idx, val_idx = _stratified_train_val_split(
        labels, val_fraction=val_fraction, seed=seed, group_ids=group_ids
    )

    results: dict[int, dict[str, float | int]] = {}
    for layer_key in sorted(old_keys):
        if isinstance(layer_key, bool) or not isinstance(layer_key, (int, np.integer)) or int(layer_key) < 0:
            raise ValueError(f"layer index must be a non-negative integer, got {layer_key!r}")
        layer_idx = int(layer_key)

        old = np.asarray(old_states[layer_key], dtype=np.float64)
        new = np.asarray(new_states[layer_key], dtype=np.float64)
        if old.ndim != 2 or new.ndim != 2:
            raise ValueError(
                f"layer {layer_idx}: expected 2D arrays (N, D), got old.shape={old.shape}, new.shape={new.shape}"
            )
        if old.shape != new.shape:
            raise ValueError(
                f"layer {layer_idx}: mismatched shapes between old_states {old.shape} and new_states {new.shape}"
            )
        if old.shape[0] != n_samples:
            raise ValueError(
                f"layer {layer_idx}: sample count {old.shape[0]} does not match is_changed length {n_samples}"
            )
        if old.shape[1] == 0:
            raise ValueError(f"layer {layer_idx}: hidden dimension D must be positive")
        if not (np.all(np.isfinite(old)) and np.all(np.isfinite(new))):
            raise ValueError(f"layer {layer_idx}: hidden states must be strictly finite (no NaN or Inf)")

        old_norm = rms_normalize_np(old, eps=eps)
        new_norm = rms_normalize_np(new, eps=eps)
        delta = new_norm - old_norm

        shift_norms = np.linalg.norm(delta, axis=-1)
        changed_shift_norm = float(np.mean(shift_norms[labels]))
        unchanged_shift_norm = float(np.mean(shift_norms[~labels]))
        contrastive_ratio = float(changed_shift_norm / (unchanged_shift_norm + 1e-8))
        log1p_ratio = float(math.log1p(max(0.0, contrastive_ratio)))
        normalized_log_ratio = float(log1p_ratio / (1.0 + log1p_ratio))

        linear_auroc = _ridge_probe_auroc(delta, labels, train_idx, val_idx, ridge_alpha=ridge_alpha)
        causal_score = float(0.6 * linear_auroc + 0.4 * normalized_log_ratio)

        if not (
            math.isfinite(changed_shift_norm)
            and math.isfinite(unchanged_shift_norm)
            and math.isfinite(contrastive_ratio)
            and math.isfinite(linear_auroc)
            and math.isfinite(causal_score)
        ):
            raise ValueError(f"layer {layer_idx}: computed non-finite metric")

        results[layer_idx] = {
            "layer": layer_idx,
            "n_samples": n_samples,
            "n_changed": n_changed,
            "n_unchanged": n_unchanged,
            "hidden_dim": int(old.shape[1]),
            "changed_shift_norm": changed_shift_norm,
            "unchanged_shift_norm": unchanged_shift_norm,
            "contrastive_ratio": contrastive_ratio,
            "log1p_contrastive_ratio": log1p_ratio,
            "normalized_log_ratio": normalized_log_ratio,
            "linear_auroc": linear_auroc,
            "causal_score": causal_score,
        }

    return results


def select_causal_layers(
    layer_scores: dict[int, dict[str, Any]],
    *,
    k: int,
    mode: str = "top_k",
    seed: int = 0,
) -> dict[str, Any]:
    """Select k target layers (top_k or contiguous band) plus matched-budget controls."""
    if not layer_scores:
        raise ValueError("layer_scores must be non-empty")
    if mode not in ("top_k", "band"):
        raise ValueError(f"mode must be 'top_k' or 'band', got {mode!r}")

    all_layers = sorted(int(l) for l in layer_scores)
    n_layers = len(all_layers)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > n_layers:
        raise ValueError(f"k must be an integer in [1, {n_layers}], got {k!r}")

    # Normalize key access (supports int or str keys from deserialized JSON).
    by_layer: dict[int, dict[str, Any]] = {int(l): v for l, v in layer_scores.items()}

    def _score(layer: int) -> float:
        val = float(by_layer[layer]["causal_score"])
        if not math.isfinite(val):
            raise ValueError(f"non-finite causal_score for layer {layer}")
        return val

    def _auroc(layer: int) -> float:
        return float(by_layer[layer].get("linear_auroc", 0.0))

    def _ratio(layer: int) -> float:
        return float(by_layer[layer].get("contrastive_ratio", 0.0))

    if mode == "top_k":
        ranked = sorted(all_layers, key=lambda l: (-_score(l), -_auroc(l), -_ratio(l), l))
        selected = sorted(ranked[:k])
    else:
        best_window: list[int] | None = None
        best_key: tuple[float, float, int] | None = None
        for start in range(n_layers - k + 1):
            window = all_layers[start : start + k]
            mean_causal = sum(_score(l) for l in window) / k
            mean_auroc = sum(_auroc(l) for l in window) / k
            key = (mean_causal, mean_auroc, -window[0])
            if best_key is None or key > best_key:
                best_key = key
                best_window = window
        assert best_window is not None
        selected = list(best_window)

    rng = np.random.default_rng(seed)
    random_control = sorted(int(x) for x in rng.choice(all_layers, size=k, replace=False).tolist())
    upper_half_control = list(all_layers[-k:])

    mean_selected = sum(_score(l) for l in selected) / k
    mean_random = sum(_score(l) for l in random_control) / k
    mean_upper = sum(_score(l) for l in upper_half_control) / k

    return {
        "mode": mode,
        "k": k,
        "num_layers": n_layers,
        "selected_layers": selected,
        "random_control": random_control,
        "upper_half_control": upper_half_control,
        "selected_mean_causal_score": float(mean_selected),
        "random_control_mean_causal_score": float(mean_random),
        "upper_half_control_mean_causal_score": float(mean_upper),
        "causal_gain_vs_random": float(mean_selected - mean_random),
        "causal_gain_vs_upper_half": float(mean_selected - mean_upper),
    }


def build_halo_layer_regex(
    layer_indices: Sequence[int],
    *,
    layer_prefix: str = "model.layers",
    include_mlp: bool = True,
    module_style: str = "standard",
) -> str:
    """Emit a Halo/PEFT-compatible ``lora_target_modules`` regex matching only selected layers.

    Supports:
    - ``module_style="standard"``: Qwen/Llama/Ministral/Glimmer/Gemma
      (``self_attn.(original_attention.)?(q_proj|k_proj|v_proj|o_proj)`` + optional MLP).
    - ``module_style="inkling"``: Inkling-2-Mini text tower
      (``self_attn.(q_proj|k_proj|v_proj|relative_position_bias|o_proj).linear`` + optional MLP).
    Strictly excludes vision towers and unselected layer indices.
    """
    if not layer_indices:
        raise ValueError("layer_indices must be non-empty")
    if module_style not in ("standard", "inkling"):
        raise ValueError(f"module_style must be 'standard' or 'inkling', got {module_style!r}")

    cleaned_layers: list[int] = []
    for idx in layer_indices:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or int(idx) < 0:
            raise ValueError(f"layer index must be a non-negative integer, got {idx!r}")
        cleaned_layers.append(int(idx))
    unique_layers = sorted(set(cleaned_layers))

    raw_prefix = str(layer_prefix).strip()
    if not raw_prefix:
        raise ValueError("layer_prefix must be non-empty")
    if raw_prefix.startswith(".*"):
        raw_prefix = raw_prefix[2:]
    raw_prefix = raw_prefix.replace(r"\.", ".").strip(".")
    if not raw_prefix:
        raise ValueError("layer_prefix must contain a valid module path")

    escaped_prefix = re.escape(raw_prefix)
    layers_group = "|".join(str(i) for i in unique_layers)
    if module_style == "inkling":
        attn_group = r"self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
        if include_mlp:
            target_group = rf"(?:{attn_group}|mlp\.(?:gate_proj|up_proj|down_proj)(?:\.linear)?)"
        else:
            target_group = attn_group
    else:
        attn_group = r"self_attn\.(?:original_attention\.)?(?:q_proj|k_proj|v_proj|o_proj)"
        if include_mlp:
            target_group = rf"(?:{attn_group}|mlp\.(?:gate_proj|up_proj|down_proj))"
        else:
            target_group = attn_group

    pattern = rf"^(?:.*\.)?{escaped_prefix}\.(?:{layers_group})\.{target_group}$"
    # Validate compiled regex before returning.
    re.compile(pattern)
    return pattern


def validate_regex_against_module_names(
    pattern: str,
    module_names: Sequence[str],
    *,
    selected_layers: Sequence[int],
    layer_prefix: str = "model.layers",
) -> dict[str, Any]:
    """Validate that a Halo LoRA regex matches selected layers cleanly against a model's module tree."""
    compiled = re.compile(pattern)
    matched = [name for name in module_names if compiled.search(name)]
    if not matched:
        raise ValueError(
            f"regex {pattern!r} matched 0 modules out of {len(module_names)} candidate modules"
        )
    vision_hits = [m for m in matched if "vision" in m.lower() or "visual" in m.lower()]
    if vision_hits:
        raise ValueError(f"regex {pattern!r} matched vision-tower modules: {vision_hits[:5]}")

    raw_prefix = str(layer_prefix).strip()
    if raw_prefix.startswith(".*"):
        raw_prefix = raw_prefix[2:]
    raw_prefix = raw_prefix.replace(r"\.", ".").strip(".")
    layer_re = re.compile(rf"(?:^|\.){re.escape(raw_prefix)}\.(\d+)\.")

    matched_layers: set[int] = set()
    for name in matched:
        m = layer_re.search(name)
        if m is not None:
            matched_layers.add(int(m.group(1)))

    want = {int(l) for l in selected_layers}
    missing = sorted(want - matched_layers)
    extra = sorted(matched_layers - want)
    if missing or extra:
        raise ValueError(
            f"regex {pattern!r} layer coverage mismatch against module tree: missing={missing}, extra={extra}"
        )
    return {
        "valid": True,
        "matched_count": len(matched),
        "matched_layers": sorted(matched_layers),
        "sample_matches": matched[:6],
    }


def generate_synthetic_layer_states(
    *,
    num_layers: int = 12,
    hidden_dim: int = 32,
    n_samples: int = 80,
    signal_layers: tuple[int, ...] = (7, 8, 9),
    signal_scale: float = 2.4,
    noise_std: float = 0.20,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
    """Generate deterministic synthetic paired layer states with planted causal signal layers."""
    rng = np.random.default_rng(seed)
    is_changed = np.zeros(n_samples, dtype=bool)
    is_changed[: n_samples // 2] = True
    rng.shuffle(is_changed)

    old_states: dict[int, np.ndarray] = {}
    new_states: dict[int, np.ndarray] = {}
    for layer in range(num_layers):
        base = rng.normal(0.0, 1.0, size=(n_samples, hidden_dim))
        delta = rng.normal(0.0, noise_std, size=(n_samples, hidden_dim))
        if layer in signal_layers:
            direction = rng.normal(0.0, 1.0, size=(hidden_dim,))
            direction /= np.linalg.norm(direction)
            delta[is_changed] += signal_scale * direction
        old_states[layer] = base.astype(np.float32)
        new_states[layer] = (base + delta).astype(np.float32)
    return old_states, new_states, is_changed


def extract_paired_layer_states(
    model_path: Path | str,
    amendments: Path | str | Sequence[Any],
    *,
    max_pairs: int | None = 128,
    max_length: int = 1024,
    batch_size: int = 4,
    device: str = "auto",
    chat_template_path: Path | str | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, dict[str, Any]]:
    """Extract final-token post-layer hidden states for train-only counterfactual policy pairs.

    Loads the checkpoint strictly offline (``local_files_only=True, token=False``) and runs
    forward passes inside ``torch.no_grad()``. PyTorch and Transformers are lazy-imported so
    CPU scoring and tests run without importing torch.
    """
    if isinstance(amendments, (Path, str)):
        amendment_rows = load_train_amendments(amendments)
        amendments_source = str(amendments)
    else:
        amendment_rows = validate_train_amendments(amendments)
        amendments_source = "in_memory_train_amendments"

    pairs = build_counterfactual_pairs(amendment_rows, max_pairs=max_pairs)
    is_changed = np.asarray([bool(p["is_changed"]) for p in pairs], dtype=bool)
    _coerce_binary_labels(is_changed)

    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"local model path not found: {model_dir}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, token=False)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer requires a pad_token_id or eos_token_id")
    if chat_template_path is not None:
        tokenizer.chat_template = Path(chat_template_path).read_text(encoding="utf-8")

    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    model_type = str(config.get("model_type", "")).lower()
    model_cls: Any = AutoModelForCausalLM
    if model_type in ("muse_glimmer", "mistral3", "gemma3", "gemma4") or "vision_config" in config:
        try:
            from transformers import AutoModelForImageTextToText

            model_cls = AutoModelForImageTextToText
        except ImportError:
            model_cls = AutoModelForCausalLM

    model = model_cls.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        local_files_only=True,
        token=False,
        device_map={"": dev},
    ).eval()

    def _render(text: str) -> str:
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return text

    old_prompts = [_render(p["old_prompt"]) for p in pairs]
    new_prompts = [_render(p["new_prompt"]) for p in pairs]

    def _collect_final_token_states(prompts: list[str]) -> dict[int, np.ndarray]:
        buckets: dict[int, list[np.ndarray]] = {}
        step = max(1, int(batch_size))
        with torch.no_grad():
            for start in range(0, len(prompts), step):
                chunk = prompts[start : start + step]
                encoded = tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                encoded = {k: v.to(dev) for k, v in encoded.items()}
                outputs = model(**encoded, output_hidden_states=True, use_cache=False)
                hidden_states = outputs.hidden_states
                if hidden_states is None or len(hidden_states) < 2:
                    raise RuntimeError("model did not return per-layer hidden_states")
                attn_mask = encoded.get("attention_mask")
                if attn_mask is not None:
                    last_pos = attn_mask.sum(dim=1).clamp_min(1) - 1
                else:
                    seq_len = encoded["input_ids"].shape[1]
                    last_pos = torch.full((len(chunk),), seq_len - 1, dtype=torch.long, device=dev)
                row_idx = torch.arange(len(chunk), device=dev)
                # hidden_states[0] is embeddings; hidden_states[l + 1] is post-layer l output.
                for layer_idx in range(len(hidden_states) - 1):
                    vec = hidden_states[layer_idx + 1][row_idx, last_pos].float().cpu().numpy()
                    buckets.setdefault(layer_idx, []).append(vec)
        return {layer_idx: np.concatenate(chunks, axis=0) for layer_idx, chunks in sorted(buckets.items())}

    old_states = _collect_final_token_states(old_prompts)
    new_states = _collect_final_token_states(new_prompts)
    linear_module_names = [
        name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)
    ]
    inferred_style = (
        "inkling"
        if any(".self_attn.q_proj.linear" in n or ".relative_position_bias.linear" in n for n in linear_module_names)
        else "standard"
    )
    inferred_prefix = (
        "language_model.layers"
        if any("language_model.layers." in n for n in linear_module_names)
        else "model.layers"
    )
    first_layer = next(iter(old_states))
    group_ids = [str(p["group_id"]) for p in pairs]
    metadata = {
        "model_path": str(model_dir),
        "amendments_source": amendments_source,
        "split": "train",
        "n_amendments": len(amendment_rows),
        "n_groups": len(set(group_ids)),
        "group_ids": group_ids,
        "module_style": inferred_style,
        "inferred_layer_prefix": inferred_prefix,
        "linear_module_names": linear_module_names,
        "n_samples": int(len(pairs)),
        "n_changed": int(np.sum(is_changed)),
        "n_unchanged": int(np.sum(~is_changed)),
        "num_layers": len(old_states),
        "hidden_dim": int(old_states[first_layer].shape[1]),
        "device": dev,
        "max_length": int(max_length),
    }
    return old_states, new_states, is_changed, metadata


def _slice_states(states: dict[int, np.ndarray], indices: np.ndarray) -> dict[int, np.ndarray]:
    return {layer: np.asarray(arr)[indices] for layer, arr in states.items()}


def _try_disjoint_selection_eval_split(
    labels: np.ndarray,
    group_ids: Sequence[Any] | None,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split into strictly disjoint selection vs independent evaluation folds when sample/group count allows."""
    n = int(labels.shape[0])
    if group_ids is not None:
        unique_groups = sorted({str(g) for g in group_ids})
        if len(unique_groups) < 4:
            return None
        try:
            sel_idx, eval_idx = _grouped_train_val_split(labels, group_ids, val_fraction=0.5, seed=seed + 1009)
        except ValueError:
            return None
        sel_groups = {str(group_ids[i]) for i in sel_idx}
        eval_groups = {str(group_ids[i]) for i in eval_idx}
        if len(sel_groups) < 2 or len(eval_groups) < 2:
            return None
        if (
            int(np.sum(labels[sel_idx])) < 2
            or int(np.sum(~labels[sel_idx])) < 2
            or int(np.sum(labels[eval_idx])) < 2
            or int(np.sum(~labels[eval_idx])) < 2
        ):
            return None
        return sel_idx, eval_idx

    if n < 16:
        return None
    try:
        sel_idx, eval_idx = _stratified_train_val_split(labels, val_fraction=0.5, seed=seed + 1009)
    except ValueError:
        return None
    if (
        int(np.sum(labels[sel_idx])) < 2
        or int(np.sum(~labels[sel_idx])) < 2
        or int(np.sum(labels[eval_idx])) < 2
        or int(np.sum(~labels[eval_idx])) < 2
    ):
        return None
    return sel_idx, eval_idx


def build_probe_report(
    old_states: dict[int, np.ndarray],
    new_states: dict[int, np.ndarray],
    is_changed: np.ndarray,
    *,
    top_k: int,
    mode: str = "top_k",
    layer_prefix: str | None = None,
    include_mlp: bool = True,
    module_style: str | None = None,
    seed: int = 0,
    group_ids: Sequence[Any] | None = None,
    module_names: Sequence[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run scoring, disjoint-fold layer selection/comparison, and validated Halo regex emission."""
    meta = dict(metadata or {})
    resolved_groups = group_ids if group_ids is not None else meta.get("group_ids")
    resolved_modules = module_names if module_names is not None else meta.get("linear_module_names")
    resolved_style = module_style or str(meta.get("module_style") or "standard")
    if layer_prefix is None or str(layer_prefix).strip().lower() == "auto":
        if meta.get("inferred_layer_prefix"):
            resolved_prefix = str(meta["inferred_layer_prefix"])
        elif resolved_modules and any("language_model.layers." in n for n in resolved_modules):
            resolved_prefix = "language_model.layers"
        else:
            resolved_prefix = "model.layers"
    else:
        resolved_prefix = str(layer_prefix)

    labels = _coerce_binary_labels(is_changed)
    disjoint = _try_disjoint_selection_eval_split(labels, resolved_groups, seed=seed)
    if disjoint is not None:
        sel_idx, eval_idx = disjoint
        sel_groups = [resolved_groups[i] for i in sel_idx] if resolved_groups is not None else None
        eval_groups = [resolved_groups[i] for i in eval_idx] if resolved_groups is not None else None
        selection_scores = score_layer_edit_sensitivity(
            _slice_states(old_states, sel_idx),
            _slice_states(new_states, sel_idx),
            labels[sel_idx],
            seed=seed,
            group_ids=sel_groups,
        )
        eval_scores = score_layer_edit_sensitivity(
            _slice_states(old_states, eval_idx),
            _slice_states(new_states, eval_idx),
            labels[eval_idx],
            seed=seed + 17,
            group_ids=eval_groups,
        )
        selection = select_causal_layers(selection_scores, k=top_k, mode=mode, seed=seed)
        # Re-evaluate selected & control sets strictly on the independent held-out evaluation fold!
        eval_sel_mean = float(sum(eval_scores[l]["causal_score"] for l in selection["selected_layers"]) / top_k)
        eval_rand_mean = float(sum(eval_scores[l]["causal_score"] for l in selection["random_control"]) / top_k)
        eval_upper_mean = float(sum(eval_scores[l]["causal_score"] for l in selection["upper_half_control"]) / top_k)
        summary_scores = {
            "evaluation_protocol": "disjoint_group_holdout" if resolved_groups is not None else "disjoint_sample_holdout",
            "selected_mean_causal_score": eval_sel_mean,
            "random_control_mean_causal_score": eval_rand_mean,
            "upper_half_control_mean_causal_score": eval_upper_mean,
            "causal_gain_vs_random": float(eval_sel_mean - eval_rand_mean),
            "causal_gain_vs_upper_half": float(eval_sel_mean - eval_upper_mean),
            "selection_fold_mean_causal_score": selection["selected_mean_causal_score"],
        }
        reported_layers = [eval_scores[l] for l in sorted(eval_scores)]
        selection_layers_table = [selection_scores[l] for l in sorted(selection_scores)]
    else:
        layer_scores = score_layer_edit_sensitivity(
            old_states, new_states, labels, seed=seed, group_ids=resolved_groups
        )
        selection = select_causal_layers(layer_scores, k=top_k, mode=mode, seed=seed)
        summary_scores = {
            "evaluation_protocol": "in_sample_too_few_groups",
            "selected_mean_causal_score": selection["selected_mean_causal_score"],
            "random_control_mean_causal_score": selection["random_control_mean_causal_score"],
            "upper_half_control_mean_causal_score": selection["upper_half_control_mean_causal_score"],
            "causal_gain_vs_random": selection["causal_gain_vs_random"],
            "causal_gain_vs_upper_half": selection["causal_gain_vs_upper_half"],
        }
        reported_layers = [layer_scores[l] for l in sorted(layer_scores)]
        selection_layers_table = reported_layers

    selected_regex = build_halo_layer_regex(
        selection["selected_layers"],
        layer_prefix=resolved_prefix,
        include_mlp=include_mlp,
        module_style=resolved_style,
    )
    random_regex = build_halo_layer_regex(
        selection["random_control"],
        layer_prefix=resolved_prefix,
        include_mlp=include_mlp,
        module_style=resolved_style,
    )
    upper_half_regex = build_halo_layer_regex(
        selection["upper_half_control"],
        layer_prefix=resolved_prefix,
        include_mlp=include_mlp,
        module_style=resolved_style,
    )

    module_validation: dict[str, Any] | None = None
    if resolved_modules is not None:
        module_validation = validate_regex_against_module_names(
            selected_regex,
            resolved_modules,
            selected_layers=selection["selected_layers"],
            layer_prefix=resolved_prefix,
        )

    # Keep JSON report compact (avoid dumping thousands of raw module names/group IDs).
    clean_meta = {k: v for k, v in meta.items() if k not in ("group_ids", "linear_module_names")}
    clean_meta["grouped_split"] = resolved_groups is not None
    clean_meta["module_style"] = resolved_style
    if module_validation is not None:
        clean_meta["regex_module_validation"] = module_validation

    return {
        "schema_version": CAUSAL_PROBE_SCHEMA_VERSION,
        "mode": selection["mode"],
        "top_k": selection["k"],
        "num_layers": selection["num_layers"],
        "layer_prefix": resolved_prefix,
        "include_mlp": bool(include_mlp),
        "module_style": resolved_style,
        "seed": int(seed),
        "selected_layers": selection["selected_layers"],
        "halo_lora_target_modules_regex": selected_regex,
        "controls": {
            "random_control": selection["random_control"],
            "random_control_regex": random_regex,
            "upper_half_control": selection["upper_half_control"],
            "upper_half_control_regex": upper_half_regex,
        },
        "summary": summary_scores,
        "metadata": clean_meta,
        "layers": reported_layers,
        "selection_layers": selection_layers_table,
    }


def render_probe_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary and per-layer sensitivity table from a probe report."""
    selected_set = set(report["selected_layers"])
    summary = report["summary"]
    controls = report["controls"]
    lines = [
        "# PolicyForge Counterfactual Causal Layer Probe",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Mode / Budget:** `{report['mode']}` (`k={report['top_k']}` of `{report['num_layers']}` layers, `seed={report['seed']}`)",
        f"- **Selected Layers:** `{report['selected_layers']}` (mean `causal_score={summary['selected_mean_causal_score']:.4f}`)",
        f"- **Random Control:** `{controls['random_control']}` (mean `causal_score={summary['random_control_mean_causal_score']:.4f}`, gain `{summary['causal_gain_vs_random']:+.4f}`)",
        f"- **Upper-Half Control (L2):** `{controls['upper_half_control']}` (mean `causal_score={summary['upper_half_control_mean_causal_score']:.4f}`, gain `{summary['causal_gain_vs_upper_half']:+.4f}`)",
        "",
        "## Halo `lora_target_modules` Regex",
        "",
        "```yaml",
        f"lora_target_modules: '{report['halo_lora_target_modules_regex']}'",
        "```",
        "",
        "## Per-Layer Edit Sensitivity",
        "",
        "| Layer | Selected | Changed Norm | Unchanged Norm | Contrastive Ratio | Linear AUROC | Causal Score |",
        "|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["layers"]:
        mark = "YES" if row["layer"] in selected_set else ""
        lines.append(
            f"| {row['layer']} | {mark} | {row['changed_shift_norm']:.4f} | "
            f"{row['unchanged_shift_norm']:.4f} | {row['contrastive_ratio']:.4f} | "
            f"{row['linear_auroc']:.4f} | {row['causal_score']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)
