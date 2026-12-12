"""Automated Weight-Space Sleep Consolidation, Alignment Auditor & Pareto LoRA Souper.

Reuses ``scripts/lora_soup.py`` for PEFT compatibility checks, safetensors reading,
and exact linear/TIES/SVD merging (never duplicates LoRA merging math). Adds:
  - ``audit_adapter_alignment``: pairwise ``lora_A`` / ``lora_B`` cosine similarity and norm
    ratios, stacked shared-prefix rank detection, and automatic linear / TIES / SVD recommendation.
  - ``audit_adapter_spectral_health``: pure-NumPy exact per-module spectra of ``s * B @ A``
    (thin-QR + ``r x r`` SVD) with outlier-spike, rank-1 collapse and early-MLP cap-risk warnings.
  - ``generate_simplex_candidates``: deterministic 2-way / 3-way interior simplex
    weight grids summing strictly to 1.0 (excluding degenerate single-parent points).
  - ``pareto_rank_candidates``: guardrail filtering (``max_regression`` relative to
    baseline), exact multi-objective Pareto frontier, normalized macro scoring, and winner selection.
  - ``build_soup_sweep_plan``: CPU-safe dry-run sweep planner emitting exact
    ``scripts/lora_soup.py`` commands and a ready-to-run ``scripts/colab_job.py``
    evaluation command template (never executes Colab automatically).
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shlex
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PARETO_SOUP_SCHEMA_VERSION = "policyforge-pareto-soup-v1"
DEFAULT_OBJECTIVES: tuple[str, ...] = ("dev", "screen_v2", "real_statutes", "dev_hard", "b6_min")
ALLOWED_COLAB_ACCOUNTS: frozenset[str] = frozenset({"pro", "ultra"})
ALLOWED_COLAB_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "H100", "A100"})
SPECTRAL_HEALTH_SCHEMA_VERSION = "policyforge-spectral-health-v1"
SOUP_METHODS: tuple[str, ...] = ("linear", "ties", "svd")
_SVD_CROSS_TERM_NOTE = (
    "factor-wise linear (A, B) averaging adds destructive cross-terms w1*w2*(B1@A2 + B2@A1)"
)
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.")
# MLP containers and projections, matched as whole dotted segments anywhere in the module name so
# wrapped projections (``feed_forward.w1.linear``, ``mlp.gate_proj.linear``) are covered.
_MLP_CONTAINER_NAMES: frozenset[str] = frozenset({"mlp", "feed_forward"})
_MLP_PROJ_NAMES: frozenset[str] = frozenset({"gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3"})
# Linear factor averaging of (A, B) vs (cA, B/c) gives ((1+c)/2)^2 / c times the target: refuse "linear" above this.
MAX_LINEAR_LORA_A_NORM_RATIO = 1.25
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _load_lora_soup_module() -> Any:
    """Import ``scripts/lora_soup.py`` cleanly without duplicating its merge or validation logic."""
    try:
        from scripts import lora_soup as mod

        return mod
    except ModuleNotFoundError:
        script_path = Path(__file__).resolve().parents[2] / "scripts" / "lora_soup.py"
        spec = importlib.util.spec_from_file_location("policyforge_lora_soup", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"unable to load scripts/lora_soup.py from {script_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _sanitize_slug(name: str) -> str:
    slug = _SAFE_NAME_RE.sub("_", name.strip()).strip("_")
    return slug or "adapter"


def _format_weight_label(weight: float) -> str:
    pct = weight * 100.0
    if math.isclose(pct, round(pct), abs_tol=1e-6):
        return f"{int(round(pct)):02d}"
    return f"{weight:.4f}".rstrip("0").rstrip(".").replace(".", "p")


def _unit_direction(x: np.ndarray) -> tuple[float, np.ndarray | None]:
    """Return ``(||x||_F, x / ||x||_F)`` computed without underflow/overflow (``None`` for a zero tensor)."""
    xv = x.ravel().astype(np.float64, copy=False)
    peak = float(np.max(np.abs(xv))) if xv.size else 0.0
    if peak == 0.0:
        return 0.0, None
    xs = xv / peak
    rel = float(np.sqrt(np.dot(xs, xs)))
    return peak * rel, xs / rel


def _cosine_similarity(x: np.ndarray, y: np.ndarray) -> float:
    _nx, ux = _unit_direction(x)
    _ny, uy = _unit_direction(y)
    if ux is None and uy is None:
        return 1.0
    if ux is None or uy is None:
        return 0.0
    return max(-1.0, min(1.0, float(np.dot(ux, uy))))


def _norm_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """``max(||x|| / ||y||, ||y|| / ||x||)`` (``1.0`` if both are zero, ``inf`` if exactly one is)."""
    nx, _ = _unit_direction(x)
    ny, _ = _unit_direction(y)
    if nx == 0.0 and ny == 0.0:
        return 1.0
    if nx == 0.0 or ny == 0.0:
        return math.inf
    return max(nx / ny, ny / nx)


def _finite_or_none(val: float) -> float | None:
    return round(val, 6) if math.isfinite(val) else None


def _matching_lora_b_key(lora_a_key: str) -> str:
    if ".lora_A." in lora_a_key:
        return lora_a_key.replace(".lora_A.", ".lora_B.", 1)
    if lora_a_key.startswith("lora_A."):
        return "lora_B." + lora_a_key[len("lora_A.") :]
    raise ValueError(f"not a lora_A tensor key: {lora_a_key!r}")


def _bit_exact_prefix_rank(
    a_i: np.ndarray,
    a_j: np.ndarray,
    b_i: np.ndarray,
    b_j: np.ndarray,
) -> tuple[int, int, int]:
    """Return ``(shared_prefix_rank, lora_a_prefix_rank, lora_b_prefix_rank)`` for a matched pair.

    In PEFT LoRA, ``lora_A`` has shape ``(r, in_features)`` (rank along axis 0) and
    ``lora_B`` has shape ``(out_features, r)`` (rank along axis 1). A stacked adapter
    sharing a bit-exact base slice ``[:k]`` has exact equality on ``A[:k, :]`` AND ``B[:, :k]``.
    """
    rank = int(a_i.shape[0])
    k_a = 0
    while k_a < rank and np.array_equal(a_i[k_a, :], a_j[k_a, :]):
        k_a += 1
    k_b = 0
    while k_b < rank and np.array_equal(b_i[:, k_b], b_j[:, k_b]):
        k_b += 1
    return min(k_a, k_b), k_a, k_b


def audit_adapter_alignment(adapter_paths: Sequence[Path | str]) -> dict[str, Any]:
    """Verify PEFT structural compatibility and measure pairwise ``lora_A`` / ``lora_B`` alignment.

    Delegates config validation, safetensors decoding, and LoRA pair/rank checks directly
    to ``scripts/lora_soup.py``. Recommends:
      - ``"linear"`` when ``min_lora_a_cosine >= 0.90`` and ``max_lora_a_norm_ratio <= 1.25``
      - ``"svd"`` (with a factor-scale warning) when ``min_lora_a_cosine >= 0.90`` but some module's
        ``lora_A`` norms differ by more than 1.25x across parents: ``(A, B)`` vs ``(10A, B/10)`` have
        cosine 1.0, yet a 50/50 factor average yields ``3.025x`` the weight-space target
      - ``"ties"`` when ``0.50 <= min_lora_a_cosine < 0.90``
      - ``"svd"`` (with explicit warning) when ``min_lora_a_cosine < 0.50`` (cross-seed or
        Muon-rotated ``lora_A``): exact weight-space souping removes factor cross-terms.
    """
    if len(adapter_paths) < 2:
        raise ValueError("audit_adapter_alignment requires at least 2 adapters")

    lora_soup = _load_lora_soup_module()
    resolved = [Path(p).resolve() for p in adapter_paths]

    ref_cfg, _all_cfgs = lora_soup.verify_adapter_compatibility(resolved)

    loaded: list[dict[str, tuple[np.ndarray, str]]] = []
    for adp in resolved:
        wt_path = adp / "adapter_model.safetensors"
        tensors, _meta = lora_soup._load_safetensors_raw(wt_path)
        lora_soup._validate_lora_tensor_pairs_and_ranks(tensors, ref_cfg, str(adp))
        loaded.append(tensors)

    ref_keys = set(loaded[0].keys())
    for idx, tensors in enumerate(loaded[1:], start=1):
        if set(tensors.keys()) != ref_keys:
            missing = sorted(ref_keys - set(tensors.keys()))
            extra = sorted(set(tensors.keys()) - ref_keys)
            raise ValueError(
                f"tensor key mismatch in adapter {idx} ({resolved[idx]}): "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for key in sorted(ref_keys):
            a0, dt0 = loaded[0][key]
            ai, dti = tensors[key]
            if a0.shape != ai.shape:
                raise ValueError(f"tensor shape mismatch for {key!r}: {a0.shape} != {ai.shape}")
            if dt0 != dti:
                raise ValueError(f"tensor dtype mismatch for {key!r}: {dt0} != {dti}")

    lora_a_keys = sorted(k for k in ref_keys if ".lora_A." in k or k.startswith("lora_A."))
    if not lora_a_keys:
        raise ValueError("no lora_A tensors found in adapter_model.safetensors")

    all_a_cos: list[float] = []
    all_b_cos: list[float] = []
    all_a_ratio: list[float] = []
    all_b_ratio: list[float] = []
    global_shared_prefix: int | None = None
    global_a_prefix: int | None = None
    global_b_prefix: int | None = None
    pairwise: list[dict[str, Any]] = []

    for i in range(len(resolved)):
        for j in range(i + 1, len(resolved)):
            pair_a_cos: list[float] = []
            pair_b_cos: list[float] = []
            pair_a_ratio: list[float] = []
            pair_b_ratio: list[float] = []
            pair_shared_prefix: int | None = None
            pair_a_prefix: int | None = None
            pair_b_prefix: int | None = None

            for a_key in lora_a_keys:
                b_key = _matching_lora_b_key(a_key)
                a_i = loaded[i][a_key][0]
                a_j = loaded[j][a_key][0]
                b_i = loaded[i][b_key][0]
                b_j = loaded[j][b_key][0]

                cos_a = _cosine_similarity(a_i, a_j)
                cos_b = _cosine_similarity(b_i, b_j)
                pair_a_cos.append(cos_a)
                pair_b_cos.append(cos_b)
                all_a_cos.append(cos_a)
                all_b_cos.append(cos_b)
                ratio_a = _norm_ratio(a_i, a_j)
                ratio_b = _norm_ratio(b_i, b_j)
                pair_a_ratio.append(ratio_a)
                pair_b_ratio.append(ratio_b)
                all_a_ratio.append(ratio_a)
                all_b_ratio.append(ratio_b)

                shared_k, ka, kb = _bit_exact_prefix_rank(a_i, a_j, b_i, b_j)
                pair_shared_prefix = shared_k if pair_shared_prefix is None else min(pair_shared_prefix, shared_k)
                pair_a_prefix = ka if pair_a_prefix is None else min(pair_a_prefix, ka)
                pair_b_prefix = kb if pair_b_prefix is None else min(pair_b_prefix, kb)

            assert pair_shared_prefix is not None and pair_a_prefix is not None and pair_b_prefix is not None
            global_shared_prefix = (
                pair_shared_prefix if global_shared_prefix is None else min(global_shared_prefix, pair_shared_prefix)
            )
            global_a_prefix = pair_a_prefix if global_a_prefix is None else min(global_a_prefix, pair_a_prefix)
            global_b_prefix = pair_b_prefix if global_b_prefix is None else min(global_b_prefix, pair_b_prefix)

            pairwise.append({
                "pair": [i, j],
                "adapters": [str(resolved[i]), str(resolved[j])],
                "mean_lora_a_cosine": round(sum(pair_a_cos) / len(pair_a_cos), 6),
                "min_lora_a_cosine": round(min(pair_a_cos), 6),
                "max_lora_a_cosine": round(max(pair_a_cos), 6),
                "mean_lora_b_cosine": round(sum(pair_b_cos) / len(pair_b_cos), 6),
                "min_lora_b_cosine": round(min(pair_b_cos), 6),
                "max_lora_b_cosine": round(max(pair_b_cos), 6),
                "max_lora_a_norm_ratio": _finite_or_none(max(pair_a_ratio)),
                "max_lora_b_norm_ratio": _finite_or_none(max(pair_b_ratio)),
                "identical_prefix_rank": pair_shared_prefix,
                "identical_lora_a_prefix_rank": pair_a_prefix,
                "identical_lora_b_prefix_rank": pair_b_prefix,
            })

    min_a_raw = min(all_a_cos)
    max_a_ratio = max(all_a_ratio)
    warning: str | None
    if min_a_raw >= 0.90 and max_a_ratio > MAX_LINEAR_LORA_A_NORM_RATIO:
        recommended_method = "svd"
        warning = (
            f"lora_A factor-scale mismatch (max_lora_a_norm_ratio={max_a_ratio:.4g} > "
            f"{MAX_LINEAR_LORA_A_NORM_RATIO}) despite aligned directions (min_lora_a_cosine={min_a_raw:.4f}): "
            "the same update stored as (A, B) vs (cA, B/c) is mis-scaled by factor-wise averaging "
            "(c=10 at 50/50 gives 3.025x the target). Use exact weight-space souping (scripts/lora_soup.py --method svd)."
        )
    elif min_a_raw >= 0.90:
        recommended_method = "linear"
        warning = None
    elif min_a_raw >= 0.50:
        recommended_method = "ties"
        warning = (
            f"Moderate lora_A subspace divergence (min_lora_a_cosine={min_a_raw:.4f} in [0.50, 0.90)); "
            "prefer TIES trimmed-sign merging over linear averaging."
        )
    else:
        recommended_method = "svd"
        warning = (
            f"Severe lora_A subspace misalignment (min_lora_a_cosine={min_a_raw:.4f} < 0.50, e.g. cross-seed "
            f"or Muon-rotated adapters): {_SVD_CROSS_TERM_NOTE}. Use exact weight-space souping "
            "(scripts/lora_soup.py --method svd: rank-stacked sum_i w_i s_i B_i A_i, thin-QR + SVD, zero cross-term "
            "interference; optimal at rank r, exact at --target-rank sum(r_i))."
        )

    return {
        "schema_version": PARETO_SOUP_SCHEMA_VERSION,
        "compatible": True,
        "adapter_paths": [str(p) for p in resolved],
        "peft_config_summary": {k: ref_cfg.get(k) for k in lora_soup.REQUIRED_LORA_CONFIG_FIELDS},
        "module_count": len(lora_a_keys),
        "tensor_count": len(ref_keys),
        "mean_lora_a_cosine": round(sum(all_a_cos) / len(all_a_cos), 6),
        "min_lora_a_cosine": round(min_a_raw, 6),
        "max_lora_a_cosine": round(max(all_a_cos), 6),
        "mean_lora_b_cosine": round(sum(all_b_cos) / len(all_b_cos), 6),
        "min_lora_b_cosine": round(min(all_b_cos), 6),
        "max_lora_b_cosine": round(max(all_b_cos), 6),
        "max_lora_a_norm_ratio": _finite_or_none(max_a_ratio),
        "max_lora_b_norm_ratio": _finite_or_none(max(all_b_ratio)),
        "identical_prefix_rank": global_shared_prefix or 0,
        "identical_lora_a_prefix_rank": global_a_prefix or 0,
        "identical_lora_b_prefix_rank": global_b_prefix or 0,
        "recommended_method": recommended_method,
        "warning": warning,
        "pairwise": pairwise,
    }


def _load_spectral_lora_config(adapter_dir: Path) -> dict[str, Any]:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path}: adapter_config.json must be a JSON object")
    r = cfg.get("r")
    if isinstance(r, bool) or not isinstance(r, int) or r <= 0:
        raise ValueError(f"{cfg_path}: r must be a positive integer, got {r!r}")
    alpha = cfg.get("lora_alpha")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or float(alpha) <= 0:
        raise ValueError(f"{cfg_path}: lora_alpha must be a positive finite number, got {alpha!r}")
    if cfg.get("use_dora"):
        raise ValueError(f"{cfg_path}: use_dora=True adapters are not supported by spectral health audit")
    return cfg


def _is_early_mlp_module(prefix: str, early_layer_max: int) -> bool:
    match = _LAYER_INDEX_RE.search(prefix)
    if match is None or int(match.group(1)) > early_layer_max:
        return False
    segments = set(prefix.split("."))
    return bool(segments & _MLP_CONTAINER_NAMES or segments & _MLP_PROJ_NAMES)


def audit_adapter_spectral_health(
    adapter_path: Path | str,
    *,
    early_layer_max: int = 7,
    spike_ratio_threshold: float = 1.45,
    low_srank_threshold: float = 1.50,
) -> dict[str, Any]:
    """Exact per-module spectral telemetry of ``scaling * B @ A`` for one PEFT LoRA adapter (pure NumPy).

    Singular values come from thin-QR of ``B`` and ``A.T`` plus an ``r x r`` SVD (exact to machine
    precision, ``O((m + n) r^2)`` per module). Global means (e.g. mean erank) can miss a cap collapse
    that shows up as a single early-MLP outlier spike, so this reports per-module outliers and emits:
      - ``OUTLIER_SPECTRAL_SPIKE`` when ``max_spec / mean_fro >= spike_ratio_threshold``
      - ``RANK1_MODULE_COLLAPSE`` when ``min_module_srank <= low_srank_threshold``
      - ``EARLY_MLP_CAP_RISK`` when the global max spectral norm sits in an early MLP module
        (layers ``0..early_layer_max``; ``early_mlp_max_spec == max_spec``) and the spike ratio
        crosses ``spike_ratio_threshold``.
    A module whose largest singular value is at most ``1e-12 * scaling * ||B||_F * ||A||_F`` (exact
    cancellation) counts as a zero module. Spectra are normalized by ``s_max`` before squaring, so
    tiny (1e-100) and huge (1e100) factors neither underflow nor overflow. Non-finite tensors and
    embedding / non-linear LoRA tensors raise ``ValueError``.
    """
    for name, val in (("spike_ratio_threshold", spike_ratio_threshold), ("low_srank_threshold", low_srank_threshold)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0:
            raise ValueError(f"{name} must be a finite positive number, got {val!r}")
    if isinstance(early_layer_max, bool) or not isinstance(early_layer_max, int) or early_layer_max < 0:
        raise ValueError(f"early_layer_max must be a non-negative integer, got {early_layer_max!r}")

    lora_soup = _load_lora_soup_module()
    adapter_dir = Path(adapter_path).resolve()
    cfg = _load_spectral_lora_config(adapter_dir)
    wt_path = adapter_dir / "adapter_model.safetensors"
    if not wt_path.is_file():
        raise FileNotFoundError(f"missing adapter_model.safetensors in {adapter_dir}")
    tensors, _meta = lora_soup._load_safetensors_raw(wt_path)
    lora_soup._validate_lora_tensor_pairs_and_ranks(tensors, cfg, str(adapter_dir))
    lora_soup.require_svd_supported_tensors(set(tensors), cfg, f"{adapter_dir} spectral health")

    r_cfg = int(cfg["r"])
    alpha_cfg = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    base_scaling = lora_soup._lora_scaling(alpha_cfg, r_cfg, use_rslora)

    rows: list[dict[str, Any]] = []
    for prefix, a_key, b_key in lora_soup._lora_pair_keys(set(tensors)):
        a_mat = tensors[a_key][0]
        b_mat = tensors[b_key][0]
        if not (np.all(np.isfinite(a_mat)) and np.all(np.isfinite(b_mat))):
            raise ValueError(f"{adapter_dir}: non-finite values in LoRA module {prefix!r}")
        r_mod = lora_soup._expected_rank_for_prefix(prefix, cfg)
        alpha_mod = lora_soup._expected_alpha_for_prefix(prefix, cfg)
        scaling = lora_soup._lora_scaling(alpha_mod, r_mod, use_rslora)
        _, r_b = np.linalg.qr(b_mat, mode="reduced")
        _, r_a = np.linalg.qr(a_mat.T, mode="reduced")
        sv = np.linalg.svd(scaling * (r_b @ r_a.T), compute_uv=False)
        if not np.all(np.isfinite(sv)):
            raise ValueError(f"{adapter_dir}: non-finite singular values in LoRA module {prefix!r}")
        log_ref_scale = lora_soup._log_factor_product_scale(scaling, b_mat, a_mat)
        spectrum = lora_soup.normalized_spectrum(sv, log_ref_scale)
        if spectrum is None:
            spec, fro, srank, top1 = 0.0, 0.0, None, None
        else:
            spec, sv_n = spectrum
            energy_n = float(np.sum(sv_n * sv_n))  # >= 1.0 since sv_n[0] == 1
            fro = spec * math.sqrt(energy_n)
            if not math.isfinite(fro):
                raise ValueError(f"{adapter_dir}: non-finite Frobenius norm in LoRA module {prefix!r}")
            srank, top1 = energy_n, 1.0 / energy_n
        rows.append({
            "module": prefix or a_key,
            "spec": spec,
            "fro": fro,
            "srank": srank,
            "top1_energy": top1,
            "early_mlp": _is_early_mlp_module(prefix, early_layer_max),
        })
    if not rows:
        raise ValueError(f"{adapter_dir}: no LoRA lora_A/lora_B module pairs found")

    specs = [row["spec"] for row in rows]
    fros = [row["fro"] for row in rows]
    nonzero = [row for row in rows if row["srank"] is not None]
    sranks = [float(row["srank"]) for row in nonzero]
    top1s = [float(row["top1_energy"]) for row in nonzero]

    n_rows = len(rows)
    mean_fro = float(math.fsum(x / n_rows for x in fros))
    mean_spec = float(math.fsum(x / n_rows for x in specs))
    max_spec = float(max(specs))
    ratio = max_spec / mean_fro if mean_fro > 0.0 else None
    early_rows = [row for row in rows if row["early_mlp"]]
    early_mlp_max_spec = float(max(row["spec"] for row in early_rows)) if early_rows else None
    min_row = min(nonzero, key=lambda row: (row["srank"], row["module"])) if nonzero else None
    ranked = sorted(rows, key=lambda row: (-row["spec"], row["module"]))
    top_5 = [{k: row[k] for k in ("module", "spec", "fro", "srank", "top1_energy")} for row in ranked[:5]]

    warnings_out: list[dict[str, str]] = []
    if ratio is not None and ratio >= spike_ratio_threshold:
        warnings_out.append({
            "code": "OUTLIER_SPECTRAL_SPIKE",
            "message": (
                f"max_spec/mean_fro={ratio:.4f} >= {spike_ratio_threshold} "
                f"(max_spec={max_spec:.6g} in {ranked[0]['module']!r}, mean_fro={mean_fro:.6g})"
            ),
        })
    if min_row is not None and float(min_row["srank"]) <= low_srank_threshold:
        warnings_out.append({
            "code": "RANK1_MODULE_COLLAPSE",
            "message": (
                f"min_module_srank={float(min_row['srank']):.4f} <= {low_srank_threshold} in {min_row['module']!r} "
                "(update collapsed toward rank-1)"
            ),
        })
    if (
        early_mlp_max_spec is not None
        and ratio is not None
        and max_spec > 0.0
        and early_mlp_max_spec == max_spec
        and ratio >= spike_ratio_threshold
    ):
        early_top = min((row for row in early_rows if row["spec"] == max_spec), key=lambda row: row["module"])
        warnings_out.append({
            "code": "EARLY_MLP_CAP_RISK",
            "message": (
                f"global spectral max (max_spec={max_spec:.6g}) sits in early MLP module {early_top['module']!r} "
                f"(layers 0..{early_layer_max}) with spike ratio {ratio:.4f}: cap-collapse risk"
            ),
        })

    return {
        "schema_version": SPECTRAL_HEALTH_SCHEMA_VERSION,
        "adapter_path": str(adapter_dir),
        "r": r_cfg,
        "lora_alpha": cfg["lora_alpha"],
        "scaling": base_scaling,
        "use_rslora": use_rslora,
        "n_modules": len(rows),
        "n_zero_modules": len(rows) - len(nonzero),
        "early_layer_max": early_layer_max,
        "spike_ratio_threshold": float(spike_ratio_threshold),
        "low_srank_threshold": float(low_srank_threshold),
        "mean_fro": mean_fro,
        "mean_spec": mean_spec,
        "max_spec": max_spec,
        "max_spec_to_mean_fro": ratio,
        "early_mlp_max_spec": early_mlp_max_spec,
        "mean_srank": float(np.mean(sranks)) if sranks else None,
        "p5_srank": float(np.percentile(sranks, 5)) if sranks else None,
        "min_module_srank": float(min_row["srank"]) if min_row is not None else None,
        "min_srank_module": min_row["module"] if min_row is not None else None,
        "mean_top1_energy": float(np.mean(top1s)) if top1s else None,
        "max_top1_energy": float(max(top1s)) if top1s else None,
        "top_outlier_module": ranked[0]["module"],
        "top_5_outliers": top_5,
        "warnings": warnings_out,
        "warning_codes": [w["code"] for w in warnings_out],
    }


def _validate_methods(methods: Sequence[str]) -> tuple[str, ...]:
    if isinstance(methods, str):
        methods = (methods,)
    out = tuple(str(m) for m in methods)
    if not out:
        raise ValueError(f"methods must be a non-empty subset of {SOUP_METHODS}")
    bad = [m for m in out if m not in SOUP_METHODS]
    if bad:
        raise ValueError(f"unsupported soup method(s) {bad}; expected a subset of {SOUP_METHODS}")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate soup methods in {out!r}")
    return out


def _positive_compositions(n_parts: int, total: int) -> list[tuple[int, ...]]:
    """Deterministic lexicographic enumeration of positive integer tuples summing to ``total``."""
    if n_parts == 1:
        return [(total,)] if total >= 1 else []
    out: list[tuple[int, ...]] = []
    max_first = total - (n_parts - 1)
    for first in range(1, max_first + 1):
        for tail in _positive_compositions(n_parts - 1, total - first):
            out.append((first, *tail))
    return out


def generate_simplex_candidates(
    adapter_names: Sequence[str],
    *,
    step: float = 0.25,
    include_ties: bool = True,
    ties_density: float = 0.5,
    methods: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic 2-way or 3-way interior weight combinations summing strictly to 1.0.

    ``methods`` overrides ``include_ties`` (any non-empty subset of ``linear``/``ties``/``svd``).

    Excludes degenerate single-parent / zero-weight boundary points so every candidate is
    strictly interior (``0 < w_i < 1``) and directly valid for ``scripts/lora_soup.py``.
    """
    names = [str(n).strip() for n in adapter_names]
    if len(names) < 2:
        raise ValueError("generate_simplex_candidates requires at least 2 adapter names")
    if any(not n for n in names):
        raise ValueError("adapter names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"adapter names must be unique, got {names!r}")

    if isinstance(step, bool) or not math.isfinite(step) or not (0.0 < step < 1.0):
        raise ValueError(f"step must be a finite float in (0, 1), got {step!r}")
    inv = int(round(1.0 / step))
    if inv < 2 or not math.isclose(inv * step, 1.0, abs_tol=1e-9):
        raise ValueError(f"step must evenly divide 1.0 (e.g. 0.25, 0.2, 0.1), got {step!r}")
    if inv < len(names):
        raise ValueError(
            f"step={step} (grid={inv}) is too coarse for {len(names)}-way interior simplex; "
            f"need step <= {1.0 / len(names):.4f}"
        )
    if isinstance(ties_density, bool) or not math.isfinite(ties_density) or not (0.0 < ties_density <= 1.0):
        raise ValueError(f"ties_density must be in (0, 1], got {ties_density!r}")

    compositions = _positive_compositions(len(names), inv)
    method_list = _validate_methods(methods) if methods is not None else (
        ("linear", "ties") if include_ties else ("linear",)
    )
    candidates: list[dict[str, Any]] = []

    for method in method_list:
        for counts in compositions:
            raw_weights = [round(c / inv, 6) for c in counts]
            # Close rounding drift on the final component so sum is strictly 1.0.
            raw_weights[-1] = round(1.0 - sum(raw_weights[:-1]), 6)
            weights_map = {name: w for name, w in zip(names, raw_weights, strict=True)}
            parts = [f"{_sanitize_slug(name)}_{_format_weight_label(w)}" for name, w in weights_map.items()]
            cand_name = f"{method}-" + "-".join(parts)
            candidates.append({
                "name": cand_name,
                "method": method,
                "density": ties_density if method == "ties" else None,
                "weights": weights_map,
                "weight_vector": raw_weights,
            })

    return candidates


def _extract_metric(record: dict[str, Any], key: str) -> float | None:
    metrics_block = record.get("metrics")
    if isinstance(metrics_block, dict) and key in metrics_block:
        val = metrics_block[key]
    elif key in record:
        val = record[key]
    else:
        return None
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"metric {key!r} for record {record.get('name')!r} must be a finite number, got {val!r}")
    return float(val)


def _resolve_baseline_record(
    records: Sequence[dict[str, Any]],
    baseline: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if baseline is not None:
        return baseline
    for rec in records:
        if rec.get("is_baseline") is True or rec.get("role") == "baseline":
            return rec
    for rec in records:
        if str(rec.get("name", "")).strip().lower() in {"base", "baseline"}:
            return rec
    return None


def _dominates(
    vals_a: dict[str, float],
    vals_b: dict[str, float],
    objectives: tuple[str, ...],
    eps: float = 1e-12,
) -> bool:
    ge_all = all(vals_a[k] >= vals_b[k] - eps for k in objectives)
    gt_one = any(vals_a[k] > vals_b[k] + eps for k in objectives)
    return ge_all and gt_one


def pareto_rank_candidates(
    records: Sequence[dict[str, Any]],
    *,
    objectives: tuple[str, ...] = DEFAULT_OBJECTIVES,
    max_regression: dict[str, float] | None = None,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rank candidates by exact Pareto dominance with baseline regression guardrails.

    1. Filters any candidate that violates ``max_regression`` relative to ``baseline``
       (or a record in ``records`` flagged ``is_baseline=True``) *before* computing
       dominance, so guardrail violators never knock out feasible winners.
    2. Computes the exact non-dominated Pareto frontier on feasible candidates.
    3. Computes per-objective min-max normalized macro score across feasible candidates
       and selects the top Pareto-optimal candidate as ``winner``.
    """
    if not objectives:
        raise ValueError("objectives must be a non-empty tuple of metric names")

    guards: dict[str, float] = {}
    if max_regression:
        for metric, max_drop in max_regression.items():
            if isinstance(max_drop, bool) or not isinstance(max_drop, (int, float)) or not math.isfinite(float(max_drop)) or float(max_drop) < 0.0:
                raise ValueError(f"max_regression[{metric!r}] must be a finite number >= 0, got {max_drop!r}")
            guards[str(metric)] = float(max_drop)

    ref_baseline = _resolve_baseline_record(records, baseline)
    if guards and ref_baseline is None:
        raise ValueError("max_regression guardrail requires baseline=... or a record with is_baseline=True")

    if guards and ref_baseline is not None:
        base_label = str(ref_baseline.get("name") or "baseline")
        missing_base_guards = [
            metric for metric in sorted(guards) if _extract_metric(ref_baseline, metric) is None
        ]
        if missing_base_guards:
            raise ValueError(
                f"baseline {base_label!r} is missing required guarded metric(s): {', '.join(missing_base_guards)}"
            )

    feasible_rows: list[tuple[dict[str, Any], dict[str, float]]] = []
    rejected_guardrail: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"record at index {idx} must be a dict")
        label = str(rec.get("name") or f"candidate_{idx}")

        violations: list[dict[str, Any]] = []
        if guards and ref_baseline is not None:
            for metric, max_drop in sorted(guards.items()):
                base_val = _extract_metric(ref_baseline, metric)
                assert base_val is not None
                cand_val = _extract_metric(rec, metric)
                if cand_val is None:
                    violations.append({
                        "metric": metric,
                        "baseline": base_val,
                        "observed": None,
                        "drop": None,
                        "max_allowed_drop": max_drop,
                        "reason": "missing_guarded_metric",
                    })
                    continue
                drop = base_val - cand_val
                if drop > max_drop + 1e-12:
                    violations.append({
                        "metric": metric,
                        "baseline": base_val,
                        "observed": cand_val,
                        "drop": round(drop, 6),
                        "max_allowed_drop": max_drop,
                    })

        if violations:
            rej = dict(rec)
            rej.setdefault("name", label)
            rej["guardrail_violations"] = violations
            rejected_guardrail.append(rej)
            continue

        obj_vals: dict[str, float] = {}
        for obj in objectives:
            val = _extract_metric(rec, obj)
            if val is None:
                raise ValueError(f"feasible candidate {label!r} is missing required objective {obj!r}")
            obj_vals[obj] = val
        feasible_rows.append((rec, obj_vals))

    if not feasible_rows:
        return {
            "schema_version": PARETO_SOUP_SCHEMA_VERSION,
            "objectives": list(objectives),
            "max_regression": guards,
            "baseline_name": ref_baseline.get("name") if isinstance(ref_baseline, dict) else None,
            "pareto_frontier": [],
            "ranked": [],
            "rejected_guardrail": rejected_guardrail,
            "winner": None,
        }

    obj_min = {k: min(vals[k] for _, vals in feasible_rows) for k in objectives}
    obj_max = {k: max(vals[k] for _, vals in feasible_rows) for k in objectives}

    enriched: list[dict[str, Any]] = []
    for i, (rec, vals_i) in enumerate(feasible_rows):
        dominated = any(
            i != j and _dominates(vals_j, vals_i, objectives)
            for j, (_rec_j, vals_j) in enumerate(feasible_rows)
        )
        norm_scores = [
            (vals_i[k] - obj_min[k]) / (obj_max[k] - obj_min[k]) if obj_max[k] > obj_min[k] else 1.0
            for k in objectives
        ]
        norm_macro = round(sum(norm_scores) / len(norm_scores), 6)
        raw_macro = round(sum(vals_i[k] for k in objectives) / len(objectives), 6)

        item = dict(rec)
        item.setdefault("name", f"candidate_{i}")
        item["is_pareto"] = not dominated
        item["normalized_macro_score"] = norm_macro
        item["raw_macro_score"] = raw_macro
        item["objective_values"] = {k: round(vals_i[k], 6) for k in objectives}
        enriched.append(item)

    enriched.sort(
        key=lambda r: (
            not r["is_pareto"],
            -r["normalized_macro_score"],
            -r["raw_macro_score"],
            str(r["name"]),
        )
    )
    for rank_idx, item in enumerate(enriched, start=1):
        item["rank"] = rank_idx

    pareto_frontier = [item for item in enriched if item["is_pareto"]]
    winner = pareto_frontier[0] if pareto_frontier else None

    return {
        "schema_version": PARETO_SOUP_SCHEMA_VERSION,
        "objectives": list(objectives),
        "max_regression": guards,
        "baseline_name": ref_baseline.get("name") if isinstance(ref_baseline, dict) else None,
        "pareto_frontier": pareto_frontier,
        "ranked": enriched,
        "rejected_guardrail": rejected_guardrail,
        "winner": winner,
    }


def materialize_soup_candidate(
    candidate: dict[str, Any],
    adapters: dict[str, Path],
    out_dir: Path,
) -> dict[str, Any]:
    """Execute one CPU LoRA merge candidate by delegating directly to ``scripts/lora_soup.py``."""
    lora_soup = _load_lora_soup_module()
    weights_map: dict[str, float] = candidate["weights"]
    adapter_dirs = [Path(adapters[name]).resolve() for name in weights_map]
    weights = [float(w) for w in weights_map.values()]
    method = str(candidate["method"])
    density = float(candidate.get("density") or 0.5)
    ref_cfg, _all_cfgs = lora_soup.verify_adapter_compatibility(adapter_dirs)
    target_rank = lora_soup.validate_svd_target_rank(
        candidate.get("svd_target_rank"), ref_cfg=ref_cfg, n_adapters=len(adapter_dirs), methods=(method,)
    )
    return lora_soup.soup_adapters(
        adapter_dirs,
        weights,
        Path(out_dir),
        method=method,
        density=density,
        normalize_weights=True,
        target_rank=target_rank,
    )


def build_soup_sweep_plan(
    adapters: dict[str, Path],
    *,
    out_dir: Path,
    step: float = 0.25,
    include_ties: bool = True,
    colab_account: str = "pro",
    colab_gpu: str = "L4",
    max_cu: float = 2.0,
    timeout_seconds: int = 1800,
    ties_density: float = 0.5,
    model: str | None = None,
    eval_suite: str = "core",
    eval_seed: int = 303,
    eval_engine: str = "vllm",
    methods: Sequence[str] | None = None,
    svd_target_rank: int | None = None,
) -> dict[str, Any]:
    """Audit adapter alignment and emit a dry-run-safe LoRA soup + Colab eval sweep plan.

    ``methods`` (subset of ``linear``/``ties``/``svd``) overrides ``include_ties``. With
    ``methods=None`` and ``include_ties=True``, ``svd`` candidates are appended automatically when the
    audit recommends ``"svd"``; ``include_ties=False`` (``sleep-plan --no-ties``) stays linear-only.
    ``svd_target_rank`` is checked by ``scripts/lora_soup.py``'s ``validate_svd_target_rank`` and
    forwarded as ``--target-rank`` on ``svd`` candidates.

    Pure planner: performs zero disk writes, zero GPU launches, and zero paid API calls.
    """
    if len(adapters) < 2:
        raise ValueError("build_soup_sweep_plan requires at least 2 named adapters")
    if colab_account not in ALLOWED_COLAB_ACCOUNTS:
        raise ValueError(f"colab_account must be one of {sorted(ALLOWED_COLAB_ACCOUNTS)}, got {colab_account!r}")
    if colab_gpu not in ALLOWED_COLAB_GPUS:
        raise ValueError(f"colab_gpu must be one of {sorted(ALLOWED_COLAB_GPUS)}, got {colab_gpu!r}")
    if isinstance(max_cu, bool) or not math.isfinite(max_cu) or max_cu <= 0.0:
        raise ValueError(f"max_cu must be a finite positive float, got {max_cu!r}")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be a positive integer, got {timeout_seconds!r}")
    explicit_methods = _validate_methods(methods) if methods is not None else None

    lora_soup = _load_lora_soup_module()
    ordered_adapters = {str(k).strip(): Path(v).resolve() for k, v in adapters.items()}
    audit = audit_adapter_alignment(list(ordered_adapters.values()))
    if explicit_methods is not None:
        sweep_methods = explicit_methods
    elif include_ties:
        sweep_methods = ("linear", "ties")
        if audit["recommended_method"] == "svd":
            sweep_methods = (*sweep_methods, "svd")
    else:
        sweep_methods = ("linear",)
    svd_target_rank = lora_soup.validate_svd_target_rank(
        svd_target_rank,
        ref_cfg=audit["peft_config_summary"],
        n_adapters=len(ordered_adapters),
        methods=sweep_methods,
    )
    raw_candidates = generate_simplex_candidates(
        list(ordered_adapters.keys()),
        step=step,
        include_ties=include_ties,
        ties_density=ties_density,
        methods=sweep_methods,
    )

    out_root = Path(out_dir)
    planned_candidates: list[dict[str, Any]] = []
    rec_method = audit["recommended_method"]

    eval_model = (
        str(model).strip()
        if model and str(model).strip()
        else str(audit["peft_config_summary"].get("base_model_name_or_path") or "/content/base_model")
    )
    per_candidate_eval_argvs: list[list[str]] = []

    for cand in raw_candidates:
        cand_out = out_root / "candidates" / cand["name"]
        argv = [".venv/bin/python", "scripts/lora_soup.py"]
        for name, weight in cand["weights"].items():
            argv.extend(["--adapter", f"{ordered_adapters[name]}:{weight:g}"])
        argv.extend(["--method", cand["method"]])
        if cand["method"] == "ties":
            argv.extend(["--density", f"{cand['density']:g}"])
        if cand["method"] == "svd" and svd_target_rank is not None:
            argv.extend(["--target-rank", str(svd_target_rank)])
        argv.extend(["--out", str(cand_out)])

        eval_argv = [
            "python3",
            "scripts/submission_eval.py",
            "eval",
            "--root",
            f"/content/soup_eval_out/{cand['name']}",
            "--arm",
            "tuned",
            "--model",
            eval_model,
            "--adapter",
            f"/content/soup_candidates/{cand['name']}",
            "--suite",
            str(eval_suite),
            "--seed",
            str(int(eval_seed)),
            "--engine",
            str(eval_engine),
        ]
        per_candidate_eval_argvs.append(eval_argv)

        recommended_match = rec_method == cand["method"]
        if rec_method == "svd" and cand["method"] != "svd":
            caution = (
                f"Avoid {cand['method']} merge when min_lora_a_cosine < 0.50: {_SVD_CROSS_TERM_NOTE}; "
                "prefer --method svd exact weight-space souping"
            )
        else:
            caution = None
        planned_candidates.append({
            **cand,
            "svd_target_rank": (
                (svd_target_rank if svd_target_rank is not None else int(audit["peft_config_summary"]["r"]))
                if cand["method"] == "svd"
                else None
            ),
            "out_dir": str(cand_out),
            "recommended_for_alignment": recommended_match,
            "caution": caution,
            "lora_soup_argv": argv,
            "lora_soup_cmd": " ".join(shlex.quote(tok) for tok in argv),
            "submission_eval_argv": eval_argv,
            "submission_eval_cmd": " ".join(shlex.quote(tok) for tok in eval_argv),
        })

    sweep_name = _sanitize_slug(f"soup-eval-{'-'.join(ordered_adapters.keys())}")[:48]
    colab_out = out_root / "colab_eval"
    eval_inner_cmd = " && ".join(
        " ".join(shlex.quote(tok) for tok in eval_argv) for eval_argv in per_candidate_eval_argvs
    )
    base_colab_argv = [
        ".venv/bin/python",
        "scripts/colab_job.py",
        "run",
        "--account",
        colab_account,
        "--gpu",
        colab_gpu,
        "--name",
        sweep_name,
        "--timeout",
        str(timeout_seconds),
        "--max-cu",
        f"{float(max_cu)}",
        "--cmd",
        eval_inner_cmd,
        "--upload",
        f"{out_root / 'candidates'}:/content/soup_candidates",
        "--download",
        f"/content/soup_eval_out:{colab_out}",
        "--env-key",
        "HF_TOKEN",
        "--out-dir",
        str(colab_out),
    ]
    dry_colab_argv = [*base_colab_argv, "--dry-run"]

    return {
        "schema_version": PARETO_SOUP_SCHEMA_VERSION,
        "executed": False,
        "out_dir": str(out_root),
        "adapters": {k: str(v) for k, v in ordered_adapters.items()},
        "step": step,
        "include_ties": include_ties,
        "methods": list(sweep_methods),
        "svd_target_rank": svd_target_rank,
        "ties_density": ties_density if "ties" in sweep_methods else None,
        "alignment_audit": audit,
        "candidates": planned_candidates,
        "colab_eval_template": {
            "executed": False,
            "account": colab_account,
            "gpu": colab_gpu,
            "max_cu": max_cu,
            "timeout_seconds": timeout_seconds,
            "dry_run_argv": dry_colab_argv,
            "dry_run_cmd": " ".join(shlex.quote(tok) for tok in dry_colab_argv),
            "live_argv": base_colab_argv,
            "live_cmd": " ".join(shlex.quote(tok) for tok in base_colab_argv),
            "verify_zero_idle_cmd": ".venv/bin/python scripts/colab_job.py status --fail-on-active",
        },
    }


def render_sleep_plan_markdown(plan: dict[str, Any]) -> str:
    """Render a concise Markdown summary of an alignment audit and LoRA soup sweep plan."""
    audit = plan["alignment_audit"]
    colab = plan["colab_eval_template"]
    lines = [
        "# Weight-Space Sleep Consolidation Plan",
        "",
        f"- **Schema:** `{plan['schema_version']}`",
        f"- **Dry-Run / Executed:** `executed={plan['executed']}` (zero GPU launches, zero CU spent)",
        f"- **Adapters ({len(plan['adapters'])}):** "
        + ", ".join(f"`{k}` (`{v}`)" for k, v in plan["adapters"].items()),
        "",
        "## Alignment Audit",
        "",
        f"- **PEFT Config:** `r={audit['peft_config_summary']['r']}`, "
        f"`lora_alpha={audit['peft_config_summary']['lora_alpha']}`, "
        f"`modules={audit['module_count']}`, `tensors={audit['tensor_count']}`",
        f"- **`lora_A` Cosine:** min=`{audit['min_lora_a_cosine']:.6f}`, "
        f"mean=`{audit['mean_lora_a_cosine']:.6f}`, max=`{audit['max_lora_a_cosine']:.6f}`",
        f"- **`lora_B` Cosine:** min=`{audit['min_lora_b_cosine']:.6f}`, "
        f"mean=`{audit['mean_lora_b_cosine']:.6f}`, max=`{audit['max_lora_b_cosine']:.6f}`",
        f"- **Shared Bit-Exact Prefix Rank:** `{audit['identical_prefix_rank']}` "
        f"(A=`{audit['identical_lora_a_prefix_rank']}`, B=`{audit['identical_lora_b_prefix_rank']}`)",
        f"- **Recommended Method:** `{audit['recommended_method']}`",
    ]
    if audit.get("warning"):
        lines.append(f"- **Warning:** {audit['warning']}")

    lines.extend([
        "",
        f"## Simplex Candidates ({len(plan['candidates'])})",
        "",
        "| Candidate | Method | Weights | Aligned Rec |",
        "|---|---|---|---|",
    ])
    for cand in plan["candidates"]:
        w_str = ", ".join(f"{k}={v:g}" for k, v in cand["weights"].items())
        rec_flag = "yes" if cand.get("recommended_for_alignment") else "no"
        lines.append(f"| `{cand['name']}` | `{cand['method']}` | `{w_str}` | {rec_flag} |")

    lines.extend([
        "",
        "## CPU LoRA Soup Commands (`scripts/lora_soup.py`)",
        "",
        "```bash",
        *[cand["lora_soup_cmd"] for cand in plan["candidates"]],
        "```",
        "",
        "## Colab Evaluation Template (Not Executed Automatically)",
        "",
        f"- Account: `colab-{colab['account']}` | GPU: `{colab['gpu']}` | "
        f"Timeout: `{colab['timeout_seconds']}s` | Max CU: `{colab['max_cu']}`",
        "",
        "```bash",
        "# Dry-run validation first:",
        colab["dry_run_cmd"],
        "",
        "# Confirm 0 active VMs after any Colab run:",
        colab["verify_zero_idle_cmd"],
        "```",
        "",
    ])
    return "\n".join(lines)
