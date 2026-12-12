"""Orthogonal LoRA subspace projection and Plato's-Key Procrustes representation probe.

Pure weight-space orthogonal projection (OPLoRA-style) removes the component of a LoRA
update ``Delta W = s * B @ A`` that lies inside the top-k dominant singular subspaces of
the frozen base weight ``W_0``:

    Delta W_perp = (I - U_k U_k^T) (B A) (I - V_k V_k^T) = B_perp @ A_perp

Because ``B_perp = B - U_k (U_k^T B)`` and ``A_perp = A - (A V_k) V_k^T`` preserve rank r
identically without materializing the dense m x n update, the projection runs in O((m+n) k r)
time and outputs a standard PEFT LoRA adapter.

The module also provides:
- A Frobenius-norm-matched uniform scaling control (``mode="scale_match"``) with identical
  per-module ``||Delta W||_F`` to distinguish subspace geometry from norm shrinkage.
- A complementary top-k control (``mode="keep_top"``) verifying ``Delta W_perp + Delta W_top == Delta W``.
- Orthogonal adapter composition (``compose_adapters``) combining a retention-safe primary
  adapter with the orthogonal component of a secondary adapter.
- A Plato's-Key Procrustes rotation + global scale + linear CKA drift probe on generic
  non-eval prose (strictly gated against eval benchmarks).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from random import Random
from typing import Iterable

FORBIDDEN_EVAL_TOKENS = (
    "heldout",
    "held_out",
    "held-out",
    "screen",
    "gsm8k",
    "mmlu",
    "ifeval",
    "deontic",
    "policycompiler",
    "policy_compiler",
    "policy-compiler",
    "dev-hard",
    "dev_hard",
    "real-statutes",
    "real_statutes",
)

# Deterministic non-eval generic prose corpus (>=250 distinct paragraphs, ~40-50 words each ->
# ~10k+ word-final content tokens, strictly exceeding hidden dim d<=8192 for full-rank Procrustes).
_PROBE_DOMAINS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "oceanography",
        ("tidal currents", "deep abyssal trenches", "thermohaline gyres", "coastal kelp forests", "estuarine plumes"),
        ("salinity gradients", "lunar gravity", "upwelling winds", "thermal stratification", "coriolis deflection"),
        ("redistributing dissolved nutrients across continental shelves", "moderating regional maritime winters", "shaping sediment ripple beds along harbors", "sustaining pelagic plankton blooms near dawn"),
    ),
    (
        "astronomy",
        ("binary pulsars", "protoplanetary disks", "globular star clusters", "ice giant magnetospheres", "coronal mass ejections"),
        ("orbital resonance", "radiative cooling", "gravitational lensing", "magnetic reconnection", "dust grain coagulation"),
        ("carving narrow gaps inside rings of silicate pebbles", "stretching faint background galaxies into luminous arcs", "accelerating charged particles into polar auroral curtains", "slowing stellar rotation over billions of years"),
    ),
    (
        "geology",
        ("basalt lava tubes", "braided river deltas", "karst limestone caves", "metamorphic schist belts", "glacial moraine ridges"),
        ("tectonic uplift", "freeze-thaw fracturing", "carbonic acid seepage", "hydrothermal circulation", "isostatic rebound"),
        ("exposing folded sandstone strata along steep canyon walls", "depositing sorted cobbles across wide alluvial fans", "carving subterranean galleries beneath upland meadows", "crystallizing quartz veins inside ancient fissures"),
    ),
    (
        "botany",
        ("alpine cushion shrubs", "mangrove prop roots", "conifer resin ducts", "prairie bunchgrasses", "tropical epiphytic orchids"),
        ("stomatal conductance", "mycorrhizal exchange", "photoperiod cues", "xylem tension", "seed coat dormancy"),
        ("anchoring shifting mudflats against tropical storm surges", "conserving scarce moisture during dry late-summer winds", "timing spring budburst after consecutive warm nights", "channeling rainwater down furrowed bark into root zones"),
    ),
    (
        "acoustics",
        ("wooden cello bridges", "cathedral stone vaults", "brass trumpet bells", "organ flue pipes", "concert hall canopies"),
        ("standing wave modes", "harmonic overtones", "helmholtz resonance", "early wall reflections", "viscous air damping"),
        ("blending bowed string transients into warm choral sustain", "projecting crisp articulation toward distant balcony seats", "suppressing flutter echoes between parallel plaster walls", "shifting perceived timber as room humidity rises"),
    ),
    (
        "culinary_science",
        ("sourdough wheat doughs", "caramelized onion reductions", "emulsified mustard vinaigrettes", "tempering dark chocolate", "roasted coffee beans"),
        ("maillard browning", "gluten network hydration", "starch gelatinization", "lactic acid fermentation", "cocoa butter polymorphism"),
        ("building open honeycomb crumb structure inside cast-iron pots", "balancing bright acidity with toasted nutty aromatics", "stabilizing microscopic oil droplets against separation", "yielding glossy snap when cooled at room temperature"),
    ),
    (
        "optics",
        ("achromatic glass doublets", "iridescent butterfly scales", "fiber optic waveguides", "polarized twilight skies", "anti-reflective lens coatings"),
        ("thin-film interference", "total internal reflection", "rayleigh scattering", "chromatic dispersion", "brewster angle filtering"),
        ("focusing blue and red wavelengths onto one crisp focal plane", "guiding pulsed laser signals across transoceanic cables", "muting harsh surface glare across sunlit alpine lakes", "splitting white sunlight into vivid spectral bands"),
    ),
    (
        "civil_engineering",
        ("suspension bridge towers", "arch masonry viaducts", "prestressed concrete girders", "geodesic timber domes", "tidal storm barriers"),
        ("axial compression", "torsional wind flutter", "thermal expansion joints", "soil liquefaction drainage", "cantilever bending moments"),
        ("carrying heavy freight trains smoothly across wide estuaries", "damping gust-induced deck oscillations during autumn gales", "preventing seasonal cracking across long highway spans", "channeling foundation loads deep into solid bedrock"),
    ),
    (
        "computing",
        ("b-tree storage engines", "bloom filter caches", "raft consensus logs", "lock-free ring buffers", "garbage collected heaps"),
        ("cache line locality", "amortized rebalancing", "write-ahead durability", "branch predictor history", "contention backoff"),
        ("keeping range scans predictable under concurrent disk traffic", "filtering absent keys before touching slower flash blocks", "recovering consistent state cleanly after sudden power loss", "reducing tail latency across multi-core worker queues"),
    ),
    (
        "meteorology",
        ("mountain lee waves", "supercell anvil clouds", "katabatic valley winds", "marine stratus decks", "polar jet streams"),
        ("adiabatic cooling", "latent heat release", "baroclinic instability", "radiative night inversion", "surface friction convergence"),
        ("sculpting smooth lenticular lenses downwind of granite peaks", "trapping cool morning fog inside sheltered river basins", "steering mid-latitude cyclones across northern oceans", "triggering brief afternoon hailstorms over heated plains"),
    ),
    (
        "materials",
        ("quenched carbon steels", "borosilicate lab flasks", "woven aramid fibers", "anodized aluminum shells", "piezoelectric quartz wafers"),
        ("dislocation pinning", "grain boundary refinement", "low thermal expansion", "surface oxide passivation", "crystal lattice symmetry"),
        ("resisting brittle fracture under sudden winter impact loads", "surviving rapid temperature swings over open burner flames", "maintaining precise oscillation frequency inside wristwatches", "shielding structural frames against coastal salt spray"),
    ),
    (
        "ecology",
        ("beaver wetland ponds", "coral reef lagoons", "boreal peat bogs", "temperate nurse logs", "savanna termite mounds"),
        ("trophic cascades", "detrital decomposition", "microhabitat shading", "nitrogen fixation", "seasonal migration corridors"),
        ("slowing spring snowmelt to recharge downstream aquifers", "sheltering juvenile reef fish among branching calcium skeletons", "storing centuries of atmospheric carbon in waterlogged moss", "cycling fallen timber back into fertile forest topsoil"),
    ),
    (
        "navigation",
        ("magnetic gyrocompasses", "celestial sextant sights", "inertial ring gyroscopes", "harbor range lights", "acoustic seafloor transponders"),
        ("magnetic declination", "atmospheric refraction", "drift rate calibration", "doppler velocity shifts", "triangulated acoustic pings"),
        ("guiding merchant vessels safely through fogbound narrow channels", "correcting dead-reckoning tracks across strong ocean currents", "anchoring autonomous underwater gliders near abyssal vents", "aligning polar flight routes far from equatorial beacons"),
    ),
)


def build_generic_probe_paragraphs(n: int = 325) -> tuple[dict[str, str], ...]:
    """Build ``n`` distinct, generic, non-eval prose paragraphs (~40-50 words each)."""
    templates = (
        "In {domain}, careful field observations of {subject} reveal how {mechanism} governs day-to-day behavior, gradually {effect}. Researchers compare historical records with direct measurements taken across changing seasons so subtle patterns stand out clearly from ordinary background variation.",
        "Studying {subject} within modern {domain} highlights the interplay between {mechanism} and surrounding physical boundaries, steadily {effect}. Practical instruments capture these shifts across multiple spatial scales, helping observers distinguish durable structural trends from brief local fluctuations.",
    )
    paragraphs: list[dict[str, str]] = []
    idx = 0
    for d_i, (domain, subjects, mechanisms, effects) in enumerate(_PROBE_DOMAINS):
        for s_i, subject in enumerate(subjects):
            for m_i, mechanism in enumerate(mechanisms):
                effect = effects[(s_i + m_i + d_i) % len(effects)]
                tmpl = templates[(s_i + m_i) % len(templates)]
                text = tmpl.format(domain=domain.replace("_", " "), subject=subject, mechanism=mechanism, effect=effect)
                paragraphs.append({"id": f"generic_{idx:04d}", "prompt": text})
                idx += 1
                if len(paragraphs) >= n:
                    return tuple(paragraphs)
    return tuple(paragraphs)


BUILTIN_GENERIC_PROMPTS: tuple[dict[str, str], ...] = build_generic_probe_paragraphs(325)


def validate_probe_prompts_path(path: Path) -> None:
    """Refuse any path that could reference held-out or benchmark evaluation data."""
    lowered = str(path).lower()
    for token in FORBIDDEN_EVAL_TOKENS:
        if token in lowered:
            raise ValueError(f"eval-boundary violation: probe prompts path {path!s} matches forbidden token {token!r}")


def resolve_base_weight_key(adapter_prefix: str, base_weight_keys: Iterable[str]) -> str:
    """Resolve a PEFT LoRA module prefix to its unique base safetensors ``.weight`` key."""
    key_set = set(base_weight_keys)
    stripped = adapter_prefix
    for lead in ("base_model.model.", "base_model."):
        if stripped.startswith(lead):
            stripped = stripped[len(lead) :]
            break

    candidates = [
        f"{stripped}.weight",
        f"model.{stripped}.weight",
    ]
    if stripped.startswith("model."):
        candidates.append(f"{stripped[len('model.'):]}.weight")
    if stripped.startswith("model.language_model."):
        candidates.append(f"{stripped[len('model.'):]}.weight")
        candidates.append(f"language_model.model.{stripped[len('model.language_model.'):]}.weight")
    if stripped.startswith("language_model.") and not stripped.startswith("language_model.model."):
        candidates.append(f"model.{stripped}.weight")
        candidates.append(f"language_model.model.{stripped[len('language_model.'):]}.weight")

    seen: list[str] = []
    for cand in candidates:
        if cand in key_set and cand not in seen:
            seen.append(cand)
    if len(seen) == 1:
        return seen[0]
    if len(seen) > 1:
        raise ValueError(f"ambiguous base weight match for {adapter_prefix!r}: {seen}")

    # Suffix fallback strictly requires a unique match across the base weight map.
    suffix = f".{stripped.removeprefix('model.')}.weight"
    suffix_matches = sorted(k for k in key_set if k.endswith(suffix))
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        raise ValueError(f"ambiguous base weight suffix match for {adapter_prefix!r}: {suffix_matches}")
    raise ValueError(f"missing base weight for adapter module {adapter_prefix!r}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _lora_scale(cfg: dict) -> float:
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if cfg.get("use_rslora"):
        return alpha / math.sqrt(r)
    return alpha / r


def _validate_plain_lora_config(cfg: dict) -> None:
    if cfg.get("peft_type", "LORA") != "LORA":
        raise ValueError(f"only plain LoRA adapters are supported, got peft_type={cfg.get('peft_type')!r}")
    if cfg.get("use_dora"):
        raise ValueError("only plain LoRA adapters are supported (use_dora=True is unsupported)")
    if cfg.get("bias", "none") not in ("none", None, False):
        raise ValueError(f"only plain LoRA adapters with bias='none' are supported, got bias={cfg.get('bias')!r}")


def _rebalance_low_rank(b_mat, a_mat, *, out_rank: int | None = None):
    """Re-balance ``B @ A`` via thin QR + small r x r SVD and return ``(B', A', frob_norm)``."""
    import torch

    r_in = b_mat.shape[1]
    target_r = r_in if out_rank is None else min(int(out_rank), b_mat.shape[0], a_mat.shape[1])

    q_b, r_b = torch.linalg.qr(b_mat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_mat.T, mode="reduced")
    core = r_b @ r_a.T  # (k_b, k_a)
    u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)

    frob = float(torch.linalg.norm(s_c).item())
    keep = min(target_r, s_c.shape[0])
    s_keep = s_c[:keep].clamp_min(0.0)
    sqrt_s = torch.sqrt(s_keep)

    b_out = (q_b @ u_c[:, :keep]) * sqrt_s.unsqueeze(0)
    a_out = sqrt_s.unsqueeze(1) * (vh_c[:keep, :] @ q_a.T)

    if keep < target_r:
        pad_b = torch.zeros((b_mat.shape[0], target_r - keep), dtype=b_out.dtype, device=b_out.device)
        pad_a = torch.zeros((target_r - keep, a_mat.shape[1]), dtype=a_out.dtype, device=a_out.device)
        b_out = torch.cat([b_out, pad_b], dim=1)
        a_out = torch.cat([a_out, pad_a], dim=0)

    return b_out, a_out, frob


def _top_k_singular_vectors(w0, top_k: int, *, exact_svd: bool = False, oversample: int = 16, niter: int = 4, seed: int = 0):
    """Return top-k left and right singular vectors ``(U_k, V_k)`` of ``w0`` in float32."""
    import torch

    m, n = w0.shape
    k = min(int(top_k), m, n)
    if k <= 0:
        return (
            torch.zeros((m, 0), dtype=torch.float32, device=w0.device),
            torch.zeros((n, 0), dtype=torch.float32, device=w0.device),
        )
    w_f32 = w0.float()
    if exact_svd or min(m, n) <= max(256, k + oversample):
        u, _, vh = torch.linalg.svd(w_f32, full_matrices=False)
        return u[:, :k], vh[:k, :].T

    q = min(k + oversample, m, n)
    # Deterministic per-call RNG state for randomized subspace iteration.
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if w_f32.is_cuda else None
    try:
        torch.manual_seed(seed)
        if w_f32.is_cuda:
            torch.cuda.manual_seed_all(seed)
        u, _, v = torch.svd_lowrank(w_f32, q=q, niter=niter)
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return u[:, :k], v[:, :k]


def project_lora_factors(
    w0,
    b_mat,
    a_mat,
    *,
    top_k: int,
    mode: str = "ortho",
    sides: str = "both",
    exact_svd: bool = False,
    oversample: int = 16,
    niter: int = 4,
    svd_seed: int = 0,
):
    """Project a single LoRA factor pair ``(B, A)`` relative to base weight ``W_0``'s top-k subspace.

    Modes:
      - ``"ortho"``: project out top-k base singular subspace(s); preserves rank ``r`` identically.
      - ``"scale_match"``: uniformly scale ``(B, A)`` to match ``||Delta W_perp||_F`` exactly.
      - ``"keep_top"``: complementary projection ``Delta W - Delta W_perp`` (rank <= 2r if ``sides="both"``).
    """
    import torch

    if mode not in ("ortho", "scale_match", "keep_top"):
        raise ValueError(f"unsupported mode: {mode!r}")
    if sides not in ("both", "left", "right"):
        raise ValueError(f"unsupported sides: {sides!r}")

    b_f = b_mat.float()
    a_f = a_mat.float()
    r = b_f.shape[1]

    u_k, v_k = _top_k_singular_vectors(w0, top_k, exact_svd=exact_svd, oversample=oversample, niter=niter, seed=svd_seed)

    b_perp = b_f - u_k @ (u_k.T @ b_f) if sides in ("both", "left") and u_k.shape[1] > 0 else b_f
    a_perp = a_f - (a_f @ v_k) @ v_k.T if sides in ("both", "right") and v_k.shape[1] > 0 else a_f

    _, _, orig_norm = _rebalance_low_rank(b_f, a_f, out_rank=r)
    b_p_bal, a_p_bal, perp_norm = _rebalance_low_rank(b_perp, a_perp, out_rank=r)
    ratio = (perp_norm / orig_norm) if orig_norm > 0.0 else 0.0

    if mode == "ortho":
        out_b, out_a, out_norm = b_p_bal, a_p_bal, perp_norm
    elif mode == "scale_match":
        scale_factor = math.sqrt(ratio)
        out_b = b_f * scale_factor
        out_a = a_f * scale_factor
        out_norm = orig_norm * ratio
    else:  # keep_top
        if sides == "left":
            b_top = u_k @ (u_k.T @ b_f) if u_k.shape[1] > 0 else torch.zeros_like(b_f)
            out_b, out_a, out_norm = _rebalance_low_rank(b_top, a_f, out_rank=r)
        elif sides == "right":
            a_top = (a_f @ v_k) @ v_k.T if v_k.shape[1] > 0 else torch.zeros_like(a_f)
            out_b, out_a, out_norm = _rebalance_low_rank(b_f, a_top, out_rank=r)
        else:
            # Delta W_top = U_k (U_k^T B) A + B_perp (A V_k) V_k^T (rank <= 2r).
            b_u = u_k @ (u_k.T @ b_f) if u_k.shape[1] > 0 else torch.zeros_like(b_f)
            a_v = (a_f @ v_k) @ v_k.T if v_k.shape[1] > 0 else torch.zeros_like(a_f)
            b_cat = torch.cat([b_u, b_perp], dim=1)
            a_cat = torch.cat([a_f, a_v], dim=0)
            out_b, out_a, out_norm = _rebalance_low_rank(b_cat, a_cat, out_rank=min(2 * r, w0.shape[0], w0.shape[1]))

    stats = {
        "orig_norm": orig_norm,
        "perp_norm": perp_norm,
        "out_norm": out_norm,
        "retained_norm_ratio": ratio,
        "out_rank": int(out_b.shape[1]),
        "top_k_used": int(u_k.shape[1]),
    }
    return out_b, out_a, stats


def _load_base_weight_index(base_dir: Path) -> tuple[dict[str, Path], list[str]]:
    index_file = base_dir / "model.safetensors.index.json"
    if index_file.exists():
        wmap = json.loads(index_file.read_text())["weight_map"]
        return {k: base_dir / v for k, v in wmap.items()}, sorted(wmap)
    single = base_dir / "model.safetensors"
    if single.exists():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt") as handle:
            keys = list(handle.keys())
        return {k: single for k in keys}, sorted(keys)
    raise FileNotFoundError(f"no model.safetensors or model.safetensors.index.json in {base_dir}")


def _parse_adapter_pairs(tensors: dict) -> dict[str, tuple[str, str]]:
    pairs: dict[str, dict[str, str]] = defaultdict(dict)
    for key in tensors:
        if key.endswith(".lora_A.weight"):
            pairs[key[: -len(".lora_A.weight")]]["A"] = key
        elif key.endswith(".lora_B.weight"):
            pairs[key[: -len(".lora_B.weight")]]["B"] = key
        else:
            raise ValueError(f"unsupported non-LoRA tensor in adapter: {key!r}")
    resolved: dict[str, tuple[str, str]] = {}
    for prefix, entry in sorted(pairs.items()):
        if "A" not in entry or "B" not in entry:
            raise ValueError(f"module {prefix!r} is missing lora_A or lora_B")
        resolved[prefix] = (entry["A"], entry["B"])
    return resolved


def _resolve_device(device: str):
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def project_adapter(
    base_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    *,
    top_k: int,
    mode: str = "ortho",
    sides: str = "both",
    device: str = "auto",
    exact_svd: bool = False,
    oversample: int = 16,
    niter: int = 4,
    svd_seed: int = 0,
) -> dict:
    """Project every module in a PEFT LoRA adapter against base weights and write a new PEFT directory."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    _validate_plain_lora_config(cfg)
    weights_path = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(str(weights_path))
    pairs = _parse_adapter_pairs(tensors)
    weight_to_shard, base_keys = _load_base_weight_index(base_dir)

    shard_groups: dict[Path, list[tuple[str, str, str, str]]] = defaultdict(list)
    for prefix, (a_key, b_key) in pairs.items():
        base_key = resolve_base_weight_key(prefix, base_keys)
        shard_groups[weight_to_shard[base_key]].append((prefix, a_key, b_key, base_key))

    dev = _resolve_device(device)
    out_tensors: dict = {}
    per_module: dict[str, dict] = {}
    out_ranks: set[int] = set()

    for shard_path, items in sorted(shard_groups.items()):
        with safe_open(str(shard_path), framework="pt", device=str(dev)) as handle:
            for prefix, a_key, b_key, base_key in items:
                w0 = handle.get_tensor(base_key)
                a_orig = tensors[a_key]
                b_orig = tensors[b_key]
                mod_seed = (svd_seed + int(hashlib.sha256(prefix.encode()).hexdigest()[:8], 16)) & 0x7FFFFFFF
                b_new, a_new, stats = project_lora_factors(
                    w0,
                    b_orig.to(dev),
                    a_orig.to(dev),
                    top_k=top_k,
                    mode=mode,
                    sides=sides,
                    exact_svd=exact_svd,
                    oversample=oversample,
                    niter=niter,
                    svd_seed=mod_seed,
                )
                out_tensors[a_key] = a_new.to(dtype=a_orig.dtype, device="cpu").contiguous()
                out_tensors[b_key] = b_new.to(dtype=b_orig.dtype, device="cpu").contiguous()
                out_ranks.add(stats["out_rank"])
                per_module[prefix] = {**stats, "base_key": base_key}

    if len(out_ranks) != 1:
        raise ValueError(f"inconsistent output ranks across modules: {sorted(out_ranks)}")
    new_r = next(iter(out_ranks))
    old_r = int(cfg["r"])
    out_cfg = dict(cfg)
    if new_r != old_r:
        old_scale = _lora_scale(cfg)
        out_cfg["r"] = new_r
        out_cfg["lora_alpha"] = old_scale * (math.sqrt(new_r) if cfg.get("use_rslora") else new_r)

    out_dir.mkdir(parents=True, exist_ok=True)
    for extra_name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
        src = adapter_dir / extra_name
        if src.exists():
            shutil.copy2(src, out_dir / extra_name)
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    out_weights_path = out_dir / "adapter_model.safetensors"
    save_file(out_tensors, str(out_weights_path))

    ratios = [m["retained_norm_ratio"] for m in per_module.values()]
    receipt = {
        "mode": mode,
        "sides": sides,
        "top_k": int(top_k),
        "exact_svd": bool(exact_svd),
        "svd_seed": int(svd_seed),
        "base_dir": str(base_dir),
        "input_adapter_dir": str(adapter_dir),
        "output_adapter_dir": str(out_dir),
        "input_adapter_sha256": _sha256_file(weights_path),
        "output_adapter_sha256": _sha256_file(out_weights_path),
        "projected_modules": len(per_module),
        "input_rank": old_r,
        "output_rank": new_r,
        "mean_retained_norm_ratio": sum(ratios) / len(ratios) if ratios else 0.0,
        "min_retained_norm_ratio": min(ratios) if ratios else 0.0,
        "max_retained_norm_ratio": max(ratios) if ratios else 0.0,
        "modules": per_module,
    }
    (out_dir / "ortho_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def compose_adapters(
    base_dir: Path,
    primary_dir: Path,
    secondary_dir: Path,
    out_dir: Path,
    *,
    top_k: int = 64,
    secondary_weight: float = 1.0,
    ortho_to_primary: bool = True,
    sides: str = "both",
    out_rank: int | None = None,
    device: str = "auto",
    exact_svd: bool = False,
    oversample: int = 16,
    niter: int = 4,
    svd_seed: int = 0,
) -> dict:
    """Combine a primary LoRA with the orthogonal component of a secondary LoRA.

    Computes ``Delta W = Delta W_primary + secondary_weight * proj_perp(Delta W_secondary)``,
    where ``proj_perp`` projects out ``W_0``'s top-k singular subspaces (when ``top_k > 0``)
    and optionally the column/row span of ``Delta W_primary`` (when ``ortho_to_primary=True``).
    Writes a standard PEFT LoRA adapter with ``lora_alpha = out_rank`` (unit scaling ``1.0``).
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    cfg1 = json.loads((primary_dir / "adapter_config.json").read_text())
    cfg2 = json.loads((secondary_dir / "adapter_config.json").read_text())
    _validate_plain_lora_config(cfg1)
    _validate_plain_lora_config(cfg2)
    s1 = _lora_scale(cfg1)
    s2 = _lora_scale(cfg2)

    p_path = primary_dir / "adapter_model.safetensors"
    s_path = secondary_dir / "adapter_model.safetensors"
    t1 = load_file(str(p_path))
    t2 = load_file(str(s_path))
    pairs1 = _parse_adapter_pairs(t1)
    pairs2 = _parse_adapter_pairs(t2)
    if set(pairs1) != set(pairs2):
        raise ValueError("primary and secondary adapters must adapt the same module set")

    weight_to_shard, base_keys = _load_base_weight_index(base_dir)
    shard_groups: dict[Path, list[tuple[str, str, str, str]]] = defaultdict(list)
    for prefix, (a_key, b_key) in pairs1.items():
        base_key = resolve_base_weight_key(prefix, base_keys)
        shard_groups[weight_to_shard[base_key]].append((prefix, a_key, b_key, base_key))

    dev = _resolve_device(device)
    target_rank = int(out_rank) if out_rank is not None else int(cfg1["r"]) + int(cfg2["r"])
    out_tensors: dict = {}
    per_module: dict[str, dict] = {}

    for shard_path, items in sorted(shard_groups.items()):
        with safe_open(str(shard_path), framework="pt", device=str(dev)) as handle:
            for prefix, a_key, b_key, base_key in items:
                w0 = handle.get_tensor(base_key)
                a1_orig, b1_orig = t1[a_key], t1[b_key]
                a1, b1 = a1_orig.to(dev).float(), b1_orig.to(dev).float()
                a2, b2 = t2[a_key].to(dev).float(), t2[b_key].to(dev).float()

                # Fold adapter scaling into factors so the composed adapter uses unit scaling (alpha = r).
                b1_eff = b1 * s1
                b2_eff = b2 * (s2 * float(secondary_weight))

                mod_seed = (svd_seed + int(hashlib.sha256(prefix.encode()).hexdigest()[:8], 16)) & 0x7FFFFFFF
                left_blocks = []
                right_blocks = []
                if top_k > 0:
                    u_k, v_k = _top_k_singular_vectors(
                        w0, top_k, exact_svd=exact_svd, oversample=oversample, niter=niter, seed=mod_seed
                    )
                    if u_k.shape[1] > 0:
                        left_blocks.append(u_k)
                    if v_k.shape[1] > 0:
                        right_blocks.append(v_k)
                if ortho_to_primary:
                    left_blocks.append(b1_eff)
                    right_blocks.append(a1.T)

                if sides in ("both", "left") and left_blocks:
                    q_left, _ = torch.linalg.qr(torch.cat(left_blocks, dim=1), mode="reduced")
                    b2_eff = b2_eff - q_left @ (q_left.T @ b2_eff)
                if sides in ("both", "right") and right_blocks:
                    q_right, _ = torch.linalg.qr(torch.cat(right_blocks, dim=1), mode="reduced")
                    a2 = a2 - (a2 @ q_right) @ q_right.T

                b_cat = torch.cat([b1_eff, b2_eff], dim=1)
                a_cat = torch.cat([a1, a2], dim=0)
                b_new, a_new, out_norm = _rebalance_low_rank(b_cat, a_cat, out_rank=target_rank)
                _, _, p_norm = _rebalance_low_rank(b1_eff, a1, out_rank=b1_eff.shape[1])
                _, _, s_perp_norm = _rebalance_low_rank(b2_eff, a2, out_rank=b2_eff.shape[1])

                out_tensors[a_key] = a_new.to(dtype=a1_orig.dtype, device="cpu").contiguous()
                out_tensors[b_key] = b_new.to(dtype=b1_orig.dtype, device="cpu").contiguous()
                per_module[prefix] = {
                    "base_key": base_key,
                    "primary_norm": p_norm,
                    "secondary_perp_norm": s_perp_norm,
                    "composed_norm": out_norm,
                }

    out_cfg = dict(cfg1)
    out_cfg["r"] = target_rank
    out_cfg["lora_alpha"] = target_rank
    out_cfg["use_rslora"] = False

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    out_weights_path = out_dir / "adapter_model.safetensors"
    save_file(out_tensors, str(out_weights_path))

    receipt = {
        "base_dir": str(base_dir),
        "primary_adapter_dir": str(primary_dir),
        "secondary_adapter_dir": str(secondary_dir),
        "primary_adapter_sha256": _sha256_file(p_path),
        "secondary_adapter_sha256": _sha256_file(s_path),
        "output_adapter_sha256": _sha256_file(out_weights_path),
        "top_k": int(top_k),
        "secondary_weight": float(secondary_weight),
        "ortho_to_primary": bool(ortho_to_primary),
        "sides": sides,
        "output_rank": target_rank,
        "composed_modules": len(per_module),
        "modules": per_module,
    }
    (out_dir / "compose_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def rms_normalize(x, *, eps: float = 1e-6):
    """Per-token RMS normalization to prevent attention-sink / massive-activation norm dominance."""
    import torch

    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms


def select_word_final_content_indices(
    rendered_text: str,
    content_text: str,
    offsets: list[tuple[int, int]],
) -> list[int]:
    """Return token indices strictly inside ``content_text`` that end a word (masking chat-template & BOS tokens)."""
    start = rendered_text.find(content_text)
    if start < 0:
        raise ValueError("content_text not found inside rendered_text for template masking")
    end = start + len(content_text)
    selected: list[int] = []
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue  # special / BOS / padding token
        if tok_start < start or tok_end > end:
            continue  # chat-template / role / system token
        piece = rendered_text[tok_start:tok_end]
        if not any(ch.isalnum() for ch in piece):
            continue
        # Word-final check: next character is end-of-content or non-alphanumeric (space / punctuation).
        if tok_end >= end or not rendered_text[tok_end].isalnum():
            selected.append(idx)
    return selected


def _fit_procrustes(x, y):
    import torch

    x_norm = float(torch.linalg.norm(x).item())
    cross = x.T @ y  # (d, d)
    u, s, vh = torch.linalg.svd(cross, full_matrices=False)
    r_mat = u @ vh
    global_scale = float(s.sum().item() / max(x_norm * x_norm, 1e-12))
    return r_mat, global_scale


def procrustes_layer_metrics(
    x_base,
    y_tuned,
    *,
    rms_norm: bool = True,
    require_full_rank: bool = True,
    eval_fraction: float = 0.25,
    fit_tokens: int | None = None,
) -> dict[str, float]:
    """Compute Plato's-Key orthogonal Procrustes alignment + scale and linear CKA between two N x d matrices.

    Enforces ``N > d`` when ``require_full_rank=True`` so the d x d orthogonal Procrustes map is
    uniquely determined, applies per-token RMS normalization by default to prevent massive-activation
    outliers from dominating Frobenius norms, and computes an out-of-sample Procrustes residual
    using the supplied paragraph boundary or a default token split for direct callers.
    """
    import torch

    x = x_base.float()
    y = y_tuned.float()
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError(f"expected matching 2D matrices (N, d), got {tuple(x.shape)} and {tuple(y.shape)}")

    n_tok, dim = x.shape
    if require_full_rank and n_tok <= dim:
        raise ValueError(
            f"rank-deficient Procrustes: N={n_tok} tokens <= hidden_dim d={dim}; "
            "provide more content paragraphs so N > d"
        )

    if not 0.0 <= eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in [0, 1)")
    n_train = fit_tokens if fit_tokens is not None else int((1.0 - eval_fraction) * n_tok)
    if not 0 < n_train <= n_tok or (fit_tokens is not None and n_train == n_tok):
        raise ValueError("fit_tokens must leave nonempty fit and held-out sets")
    if require_full_rank and n_train <= dim:
        raise ValueError(f"fit is rank-deficient: N_fit={n_train} tokens <= hidden_dim d={dim}")

    if rms_norm:
        x = rms_normalize(x)
        y = rms_normalize(y)

    x_norm = float(torch.linalg.norm(x).item())
    raw_rel_drift = float(torch.linalg.norm(y - x).item() / max(x_norm, 1e-12))

    r_mat, global_scale = _fit_procrustes(x[:n_train], y[:n_train])
    aligned = global_scale * (x[:n_train] @ r_mat)
    train_norm = float(torch.linalg.norm(y[:n_train]).item())
    procrustes_residual_in_sample = float(torch.linalg.norm(aligned - y[:n_train]).item() / max(train_norm, 1e-12))
    procrustes_residual_heldout: float | None = None
    if n_train < n_tok:
        y_te = y[n_train:]
        aligned_te = global_scale * (x[n_train:] @ r_mat)
        procrustes_residual_heldout = float(
            torch.linalg.norm(aligned_te - y_te).item() / max(float(torch.linalg.norm(y_te).item()), 1e-12)
        )

    cos_theta = max(-1.0, min(1.0, float(torch.trace(r_mat).item()) / dim))
    rotation_angle_deg = math.degrees(math.acos(cos_theta))
    ortho_fro_dist = float(torch.linalg.norm(r_mat - torch.eye(dim, device=r_mat.device)).item() / math.sqrt(dim))

    # Centered Linear CKA: ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F).
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    hsic_xy = float(torch.linalg.norm(xc.T @ yc).item() ** 2)
    hsic_xx = float(torch.linalg.norm(xc.T @ xc).item())
    hsic_yy = float(torch.linalg.norm(yc.T @ yc).item())
    denom = hsic_xx * hsic_yy
    linear_cka = float(hsic_xy / denom) if denom > 1e-24 else 1.0

    headline_residual = (
        procrustes_residual_heldout if procrustes_residual_heldout is not None else procrustes_residual_in_sample
    )
    out = {
        "n_tokens": int(n_tok),
        "n_fit_tokens": n_train,
        "n_heldout_tokens": n_tok - n_train,
        "hidden_dim": int(dim),
        "rms_normalized": bool(rms_norm),
        "raw_rel_drift": raw_rel_drift,
        "global_scale": global_scale,
        "procrustes_residual": headline_residual,
        "procrustes_residual_in_sample": procrustes_residual_in_sample,
        "procrustes_residual_heldout": procrustes_residual_heldout,
        "rotation_angle_deg": rotation_angle_deg,
        "ortho_fro_dist": ortho_fro_dist,
        "linear_cka": max(0.0, min(1.0, linear_cka)),
    }
    return out


def load_probe_prompts(prompts_path: Path | None = None) -> list[dict[str, str]]:
    """Load generic non-eval probe prompts (or the built-in corpus when omitted)."""
    if prompts_path is None:
        return [dict(row) for row in BUILTIN_GENERIC_PROMPTS]
    validate_probe_prompts_path(prompts_path)
    rows: list[dict[str, str]] = []
    for line in prompts_path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows.append({"id": str(item.get("id", len(rows))), "prompt": str(item["prompt"])})
    if not rows:
        raise ValueError(f"no probe prompts loaded from {prompts_path}")
    return rows


def probe_model_representations(
    base_dir: Path,
    adapters: dict[str, Path],
    *,
    prompts_path: Path | None = None,
    layer_stride: int = 8,
    max_length: int = 512,
    chat_template_path: Path | None = None,
) -> dict:
    """Measure per-layer Plato's-Key Procrustes rotation & CKA drift of PEFT adapters vs Base.

    Uses word-final content tokens ONLY (masking all BOS & chat-template tokens), applies per-token
    RMS normalization (preventing attention-sink norm dominance), enforces N > d strictly, and
    reports the post-final-norm layer as the headline metric.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = load_probe_prompts(prompts_path)
    Random(0).shuffle(prompts)
    n_fit_paragraphs = 3 * len(prompts) // 4
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("probe tokenizer needs a padding or EOS token")
    if chat_template_path is not None:
        tokenizer.chat_template = chat_template_path.read_text()

    prepared: list[tuple[str, str]] = []
    for row in prompts:
        content = row["prompt"]
        msgs = [{"role": "user", "content": content}]
        if getattr(tokenizer, "chat_template", None) and getattr(tokenizer, "is_fast", False):
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            prepared.append((rendered, content))
        else:
            # Slow tokenizer without offset mapping: encode raw content only so template tokens never enter.
            prepared.append((content, content))

    def _word_final_indices(rendered: str, content: str, enc) -> list[int]:
        if "offset_mapping" in enc:
            offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]
            return select_word_final_content_indices(rendered, content, offsets)
        # Fallback for slow tokenizers on raw content: skip special tokens, pick word-final boundaries.
        ids = enc["input_ids"][0].tolist()
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        toks = tokenizer.convert_ids_to_tokens(ids)
        out_idx: list[int] = []
        for i, (tid, tok) in enumerate(zip(ids, toks)):
            if tid in special or not tok:
                continue
            next_starts_word = (
                i + 1 >= len(toks)
                or ids[i + 1] in special
                or toks[i + 1].startswith(("Ġ", "▁", " "))
                or not any(ch.isalnum() for ch in toks[i + 1])
            )
            if next_starts_word and any(ch.isalnum() for ch in tok):
                out_idx.append(i)
        return out_idx

    encoded = []
    for rendered, content in prepared:
        enc = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=max_length,
                        return_offsets_mapping=bool(getattr(tokenizer, "is_fast", False)))
        selected = _word_final_indices(rendered, content, enc)
        if not selected:
            raise ValueError("a probe paragraph has no word-final content tokens")
        encoded.append(({key: tensor[0].tolist() for key, tensor in enc.items() if key != "offset_mapping"},
                        selected))
    fit_tokens = sum(len(selected) for _, selected in encoded[:n_fit_paragraphs])
    heldout_tokens = sum(len(selected) for _, selected in encoded[n_fit_paragraphs:])
    config = json.loads((base_dir / "config.json").read_text())
    hidden_dim = config.get("text_config", config)["hidden_size"]
    if fit_tokens <= hidden_dim or not heldout_tokens:
        raise ValueError(f"fit is rank-deficient or lacks holdout: {fit_tokens=} {hidden_dim=} {heldout_tokens=}")

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_class = AutoModelForCausalLM
    if config.get("model_type") == "muse_glimmer":
        from transformers import AutoModelForImageTextToText

        model_class = AutoModelForImageTextToText
    base_model = model_class.from_pretrained(
        str(base_dir), torch_dtype=dtype, local_files_only=True, device_map={"": device},
    ).eval()

    def _collect(model) -> dict[int, torch.Tensor]:
        buckets: dict[int, list[torch.Tensor]] = defaultdict(list)
        batch_size = 16 if device == "cuda" else 1
        with torch.inference_mode():
            for start in range(0, len(encoded), batch_size):
                batch = encoded[start:start + batch_size]
                model_inputs = tokenizer.pad([inputs for inputs, _ in batch], return_tensors="pt").to(device)
                out = model(**model_inputs, output_hidden_states=True, use_cache=False)
                hidden_states = out.hidden_states
                # hidden_states[-1] is post-final-norm in HF CausalLMs.
                n_layers = len(hidden_states) - 1
                indices = sorted(set(range(1, n_layers + 1, max(1, layer_stride))) | {n_layers})
                rows = torch.tensor([i for i, (_, positions) in enumerate(batch) for _ in positions],
                                    dtype=torch.long, device=device)
                tokens = torch.tensor([pos for _, positions in batch for pos in positions],
                                      dtype=torch.long, device=device)
                for idx in indices:
                    buckets[idx].append(hidden_states[idx][rows, tokens].cpu())
        return {idx: torch.cat(chunks, dim=0) for idx, chunks in sorted(buckets.items())}

    base_states = _collect(base_model)
    final_layer_idx = max(base_states)
    results: dict[str, dict] = {}

    for name, adapter_dir in adapters.items():
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), local_files_only=True).eval()
        tuned_states = _collect(peft_model)
        # Unload cleanly back to the pristine base model before loading the next adapter.
        base_model = peft_model.unload()
        per_layer = {
            str(idx): procrustes_layer_metrics(
                base_states[idx].to(device),
                tuned_states[idx].to(device),
                fit_tokens=fit_tokens,
            )
            for idx in sorted(base_states)
        }
        final_metrics = per_layer[str(final_layer_idx)]
        mid_vals = [v for k, v in per_layer.items() if int(k) != final_layer_idx] or [final_metrics]
        results[name] = {
            "adapter_dir": str(adapter_dir),
            "adapter_sha256": _sha256_file(adapter_dir / "adapter_model.safetensors"),
            "headline_final_post_norm": {
                "layer_index": final_layer_idx,
                "n_tokens": final_metrics["n_tokens"],
                "hidden_dim": final_metrics["hidden_dim"],
                "raw_rel_drift": final_metrics["raw_rel_drift"],
                "procrustes_residual": final_metrics["procrustes_residual"],
                "procrustes_residual_in_sample": final_metrics["procrustes_residual_in_sample"],
                "procrustes_residual_heldout": final_metrics["procrustes_residual_heldout"],
                "rotation_angle_deg": final_metrics["rotation_angle_deg"],
                "ortho_fro_dist": final_metrics["ortho_fro_dist"],
                "global_scale": final_metrics["global_scale"],
                "linear_cka": final_metrics["linear_cka"],
            },
            "summary": {
                "final_layer_procrustes_residual": final_metrics["procrustes_residual"],
                "final_layer_procrustes_residual_heldout": final_metrics["procrustes_residual_heldout"],
                "final_layer_rotation_angle_deg": final_metrics["rotation_angle_deg"],
                "final_layer_linear_cka": final_metrics["linear_cka"],
                "mid_layers_mean_procrustes_residual": sum(v["procrustes_residual"] for v in mid_vals) / len(mid_vals),
                "mid_layers_mean_rotation_angle_deg": sum(v["rotation_angle_deg"] for v in mid_vals) / len(mid_vals),
                "mid_layers_mean_linear_cka": sum(v["linear_cka"] for v in mid_vals) / len(mid_vals),
            },
            "layers": per_layer,
        }
        print(f"Probed {name}: {len(per_layer)} layers, {fit_tokens} fit and {heldout_tokens} held-out tokens",
              flush=True)

    return {
        "base_dir": str(base_dir),
        "n_prompts": len(prompts),
        "prompts_source": str(prompts_path) if prompts_path else "builtin_generic_325_paragraphs",
        "token_selection": "word_final_content_only_template_masked",
        "normalization": "per_token_rms_and_post_final_norm",
        "split": {
            "seed": 0, "unit": "paragraph",
            "fit_paragraph_ids": [row["id"] for row in prompts[:n_fit_paragraphs]],
            "heldout_paragraph_ids": [row["id"] for row in prompts[n_fit_paragraphs:]],
            "fit_tokens": fit_tokens, "heldout_tokens": heldout_tokens,
        },
        "layer_stride": int(layer_stride),
        "final_layer_index": final_layer_idx,
        "adapters": results,
    }
