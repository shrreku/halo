"""Method 3: Activation Null-Space LoRA (NB-LoRA, Fang et al. Sep 2026).

Projects LoRA ``lora_A`` updates into the activation null-space of retention inputs (native tool
calls, clarifications, multiple-choice, math) rather than weight-space singular vectors (OPLoRA,
falsified in SIM-007).

For each targeted linear module ``ell``:
1. ``collect_input_covariances`` streams retention inputs through forward pre-hooks under
   ``torch.no_grad()`` (with PEFT adapters disabled when present) to accumulate the fp32
   second-moment matrix ``C_ell = (1 / N) * sum_t h_{ell,t} h_{ell,t}^T`` without concatenating
   activations in memory.
2. ``compute_nullspace_projectors`` extracts the top-``k`` eigenvectors ``U_{ret,ell}``
   (shape ``[d_in, k]``) covering ``energy_threshold`` of activation variance, capped at
   ``floor(max_rank_frac * d_in)``.
3. ``project_lora_a_nullspace_`` applies the low-rank orthogonal projection
   ``P_ell(A) = A - (A @ U_{ret,ell}) @ U_{ret,ell}^T`` in ``O(r * d_in * k)`` without
   materializing a ``[d_in, d_in]`` matrix, guaranteeing algebraically that
   ``Delta W_ell h_ret = (alpha / r) * B_ell (A_ell P_ell) h_ret ~= 0`` for any ``B_ell`` while
   preserving full update norm on orthogonal task activations.
4. ``NBLoRAProjectionCallback`` is a HuggingFace/Halo-compatible ``TrainerCallback`` that
   projects ``lora_A`` at initialization, on ``on_step_begin`` (hook safety), after every
   optimizer step (``on_step_end``), and before checkpoint saves (``on_save``).

All ``torch`` and ``transformers`` imports remain lazy or optional so pure-Python imports work in
minimal CPU environments.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .anchor_kl import unwrap_for_adapter_toggle

try:
    from transformers.trainer_callback import TrainerCallback as _BaseTrainerCallback
except Exception:  # noqa: BLE001  # pragma: no cover - minimal CPU .venv without transformers
    class _BaseTrainerCallback:  # type: ignore[no-redef]
        """Lightweight fallback base class when transformers is unavailable."""


_WRAPPER_PREFIXES: tuple[str, ...] = (
    "_orig_mod.",
    "module.",
    "base_model.model.",
    "base_model.",
)
_INTERNAL_LORA_SEGMENTS: frozenset[str] = frozenset({
    "lora_A",
    "lora_B",
    "lora_embedding_A",
    "lora_embedding_B",
    "lora_dropout",
    "base_layer",
})
_REGEX_META = frozenset("\\*+?()[]{}|^$")


def _canonicalize_module_name(name: str) -> str:
    """Normalize outer wrappers and LoRA parameter paths while preserving the base path."""
    cur = re.split(r"\.(?:lora_A|lora_B)(?=\.|$)", name.strip("."), maxsplit=1)[0]
    cur = cur.removesuffix(".weight")
    while prefix := next((prefix for prefix in _WRAPPER_PREFIXES if cur.startswith(prefix)), None):
        cur = cur.removeprefix(prefix)
    # Collapse only the known text backbones. Preserve other paths (e.g. vision towers).
    return re.sub(r"^(?:(?:model|language_model|llm)\.)+(?=layers\.)", "", cur)


def _is_internal_lora_child(name: str) -> bool:
    parts = name.split(".")
    return any(part in _INTERNAL_LORA_SEGMENTS for part in parts)


def _match_single_target(name: str, target: str) -> bool:
    if any(ch in _REGEX_META for ch in target):
        return re.search(target, name) is not None
    canon = _canonicalize_module_name(name)
    leaf = name.rsplit(".", 1)[-1]
    return (
        name == target
        or canon == target
        or leaf == target
        or name.endswith(f".{target}")
        or canon.endswith(f".{target}")
    )


def _select_target_modules(
    model: Any,
    target_modules: Sequence[str] | set[str] | str | None,
) -> list[tuple[str, Any]]:
    """Return ``(name, module)`` pairs matching ``target_modules`` without double-hooking PEFT children."""
    import torch

    candidates: list[tuple[str, Any]] = []
    if target_modules is None:
        lora_mods = [
            (name, mod)
            for name, mod in model.named_modules()
            if name and not _is_internal_lora_child(name) and hasattr(mod, "lora_A")
        ]
        if lora_mods:
            return lora_mods
        return [
            (name, mod)
            for name, mod in model.named_modules()
            if name and not _is_internal_lora_child(name) and isinstance(mod, torch.nn.Linear)
        ]

    targets: list[str] = [target_modules] if isinstance(target_modules, str) else list(target_modules)
    if not targets:
        raise ValueError("target_modules must be non-empty when provided")

    for name, mod in model.named_modules():
        if not name or _is_internal_lora_child(name):
            continue
        is_linear_like = (
            hasattr(mod, "lora_A")
            or isinstance(mod, torch.nn.Linear)
            or hasattr(mod, "in_features")
        )
        if not is_linear_like:
            continue
        if any(_match_single_target(name, t) for t in targets):
            candidates.append((name, mod))
    return candidates


def _maybe_disable_adapter(model: Any) -> contextlib.AbstractContextManager[Any]:
    """Return ``peft_model.disable_adapter()`` if ``model`` is PEFT-wrapped, else ``nullcontext()``."""
    try:
        peft_model = unwrap_for_adapter_toggle(model)
    except ValueError:
        return contextlib.nullcontext()
    return peft_model.disable_adapter()


def _invoke_model(model: Any, batch: Any) -> Any:
    """Forward a mapping, tensor, or positional tuple batch through ``model`` cleanly."""
    if isinstance(batch, Mapping):
        try:
            params = inspect.signature(model.forward).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (ValueError, TypeError):
            params = {}
            has_var_kw = True

        kwargs: dict[str, Any] = {}
        for k, v in batch.items():
            if has_var_kw or k in params:
                kwargs[k] = v
        if ("use_cache" in params or has_var_kw) and "use_cache" not in kwargs:
            kwargs["use_cache"] = False
        return model(**kwargs)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


def collect_input_covariances(
    model: Any,
    batches: Iterable[Any],
    target_modules: Sequence[str] | set[str] | str | None = None,
    *,
    chunk_size: int = 2048,
    offload_to_cpu: bool = False,
) -> dict[str, Any]:
    """Accumulate fp32 input second-moment matrices ``C_ell = (1/N) sum_t h_t h_t^T`` via pre-hooks.

    Runs under ``torch.no_grad()`` (with PEFT adapters disabled when available) in ``eval()``
    mode, streaming token activations in chunks of ``chunk_size`` so peak memory stays
    ``O(d_in^2 + chunk_size * d_in)`` per targeted module. When mapping batches carry an
    ``attention_mask`` matching the activation's leading dimensions, padded positions are excluded.
    """
    import torch

    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

    selected = _select_target_modules(model, target_modules)
    if not selected:
        raise ValueError(f"No linear/LoRA modules matched target_modules={target_modules!r}")

    acc_state: dict[str, dict[str, Any]] = {
        name: {"cov": None, "count": 0} for name, _ in selected
    }
    active_mask: list[Any] = [None]
    handles: list[Any] = []

    def _make_pre_hook(module_name: str):
        state = acc_state[module_name]

        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.numel() == 0:
                return
            x_det = x.detach()
            mask = active_mask[0]
            if (
                isinstance(mask, torch.Tensor)
                and x_det.ndim >= mask.ndim + 1
                and tuple(x_det.shape[: mask.ndim]) == tuple(mask.shape)
            ):
                x_2d = x_det[mask.to(device=x_det.device).bool()].reshape(-1, x_det.shape[-1])
            else:
                x_2d = x_det.reshape(-1, x_det.shape[-1])

            n_tokens = int(x_2d.shape[0])
            if n_tokens == 0:
                return

            acc_device = torch.device("cpu") if offload_to_cpu else x_2d.device
            for start in range(0, n_tokens, chunk_size):
                chunk = x_2d[start : start + chunk_size].to(device=acc_device, dtype=torch.float32)
                m = int(chunk.shape[0])
                prev_n = int(state["count"])
                new_n = prev_n + m
                if state["cov"] is None:
                    state["cov"] = (chunk.T @ chunk) / float(new_n)
                else:
                    cov_buf = state["cov"]
                    cov_buf.mul_(float(prev_n) / float(new_n))
                    cov_buf.addmm_(chunk.T, chunk, alpha=1.0 / float(new_n))
                state["count"] = new_n

        return _hook

    was_training = bool(getattr(model, "training", False))
    batch_count = 0
    try:
        for name, mod in selected:
            handles.append(mod.register_forward_pre_hook(_make_pre_hook(name)))
        if hasattr(model, "eval"):
            model.eval()
        with torch.no_grad(), _maybe_disable_adapter(model):
            for batch in batches:
                batch_count += 1
                if isinstance(batch, Mapping) and "attention_mask" in batch:
                    active_mask[0] = batch["attention_mask"]
                else:
                    active_mask[0] = None
                _invoke_model(model, batch)
    finally:
        active_mask[0] = None
        for handle in handles:
            handle.remove()
        if hasattr(model, "train"):
            model.train(was_training)

    if batch_count == 0:
        raise ValueError("batches must yield at least one batch")

    covariances: dict[str, Any] = {}
    for name, state in acc_state.items():
        cov = state["cov"]
        if cov is not None and state["count"] > 0:
            covariances[name] = 0.5 * (cov + cov.T)

    if not covariances:
        raise ValueError(
            f"Targeted modules {[n for n, _ in selected]} received zero valid tokens across {batch_count} batch(es)"
        )
    return covariances


def compute_nullspace_projectors(
    covariances: Mapping[str, Any],
    *,
    energy_threshold: float = 0.90,
    max_rank_frac: float = 0.50,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Extract orthonormal top-``k`` retention activation bases ``U_{ret,ell}`` (``[d_in, k]``).

    Selects the smallest ``k`` whose cumulative eigenvalue share reaches ``energy_threshold``,
    capped at ``floor(max_rank_frac * d_in)`` and excluding numerically zero eigenvalues so true
    null-space directions are never absorbed even when ``energy_threshold == 1.0``.
    """
    import torch

    if not math.isfinite(energy_threshold) or not (0.0 < energy_threshold <= 1.0):
        raise ValueError(f"energy_threshold must be finite and in (0, 1], got {energy_threshold!r}")
    if not math.isfinite(max_rank_frac) or not (0.0 < max_rank_frac <= 1.0):
        raise ValueError(f"max_rank_frac must be finite and in (0, 1], got {max_rank_frac!r}")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")

    projectors: dict[str, Any] = {}
    for name, cov in covariances.items():
        if not isinstance(cov, torch.Tensor) or cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError(f"Covariance for {name!r} must be a square 2D tensor, got {getattr(cov, 'shape', type(cov))}")
        if not bool(torch.isfinite(cov).all()):
            raise ValueError(f"Covariance for {name!r} contains non-finite values")

        d_in = int(cov.shape[0])
        orig_device = cov.device
        # Run eigendecomposition in float64 to avoid fp32 condition-number squaring loss,
        # falling back to CPU float64 on backends (e.g. MPS) that lack float64 kernels.
        try:
            c_f64 = cov.detach().to(dtype=torch.float64)
            c_sym = 0.5 * (c_f64 + c_f64.T)
            evals, evecs = torch.linalg.eigh(c_sym)
        except (TypeError, RuntimeError):  # pragma: no cover - MPS/fp64-less devices
            c_f64 = cov.detach().to(device="cpu", dtype=torch.float64)
            c_sym = 0.5 * (c_f64 + c_f64.T)
            evals, evecs = torch.linalg.eigh(c_sym)

        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1)

        total_energy = float(evals.sum().item())
        if d_in == 0 or total_energy <= eps:
            projectors[name] = torch.empty((d_in, 0), dtype=torch.float32, device=orig_device)
            continue

        nonzero_tol = max(eps, float(evals[0].item()) * 1e-7)
        num_nonzero = int((evals > nonzero_tol).sum().item())
        cum_energy = torch.cumsum(evals, dim=0) / total_energy
        hits = torch.nonzero(cum_energy >= (energy_threshold - 1e-7), as_tuple=False)
        k_energy = int(hits[0].item()) + 1 if hits.numel() > 0 else num_nonzero

        max_rank = int(math.floor(max_rank_frac * d_in))
        k = max(0, min(k_energy, max_rank, num_nonzero))
        projectors[name] = evecs[:, :k].to(device=orig_device, dtype=torch.float32).contiguous()

    return projectors


def project_matrix_nullspace(matrix: Any, basis: Any) -> Any:
    """Compute ``A - (A @ U) @ U.T`` in ``O(r * d_in * k)`` without forming a ``[d_in, d_in]`` matrix."""
    import torch

    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2D [r, d_in], got shape {tuple(matrix.shape)}")
    if basis.ndim != 2:
        raise ValueError(f"basis must be 2D [d_in, k], got shape {tuple(basis.shape)}")
    if basis.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Dimension mismatch: matrix has d_in={matrix.shape[1]} but basis has d_in={basis.shape[0]}"
        )
    if basis.shape[1] == 0:
        return matrix.clone()

    # Use float64 arithmetic with two-pass re-orthogonalization in O(r * d_in * k)
    # so large lora_B scaling never amplifies rounding drift on retention inputs.
    try:
        a_work = matrix.to(dtype=torch.float64)
        u_work = basis.to(device=matrix.device, dtype=torch.float64)
    except (TypeError, RuntimeError):  # pragma: no cover - MPS/fp64-less devices
        a_work = matrix.float()
        u_work = basis.to(device=matrix.device, dtype=torch.float32)
    projected = a_work - (a_work @ u_work) @ u_work.T
    projected = projected - (projected @ u_work) @ u_work.T
    return projected.to(dtype=matrix.dtype)


def _iter_lora_a_weights(module: Any, adapter_name: str | None) -> list[tuple[str, Any]]:
    """Extract ``(adapter_key, weight_tensor)`` entries from a PEFT or mock LoRA module."""
    import torch

    lora_a = getattr(module, "lora_A", None)
    if lora_a is None:
        return []
    if isinstance(lora_a, (torch.nn.ModuleDict, Mapping)):
        keys = [adapter_name] if adapter_name is not None else list(lora_a.keys())
        weights: list[tuple[str, Any]] = []
        for key in keys:
            if key not in lora_a:
                continue
            entry = lora_a[key]
            w = entry.weight if hasattr(entry, "weight") else entry
            if isinstance(w, torch.Tensor):
                weights.append((str(key), w))
        return weights
    w = lora_a.weight if hasattr(lora_a, "weight") else lora_a
    if isinstance(w, torch.Tensor):
        return [(adapter_name or "default", w)]
    return []


def _index_basis_keys(basis_by_module: Mapping[str, Any]) -> dict[str, str | None]:
    keys: dict[str, str | None] = {}
    for key in basis_by_module:
        canon = _canonicalize_module_name(key)
        keys[canon] = None if canon in keys else key
    return keys


def _resolve_basis_key(
    module_name: str, exact_map: Mapping[str, Any], canonical_keys: Mapping[str, str | None],
) -> str | None:
    if module_name in exact_map:
        return module_name
    return canonical_keys.get(_canonicalize_module_name(module_name))


def project_lora_a_nullspace_(
    model: Any,
    basis_by_module: Mapping[str, Any],
    *,
    adapter_name: str | None = None,
) -> dict[str, dict[str, float]]:
    """Project every matched ``lora_A.weight`` in place onto the activation null-space of ``basis_by_module``.

    Runs strictly under ``torch.no_grad()`` in ``O(r * d_in * k)`` per layer and returns per-module
    projection diagnostics (``rank_k``, ``d_in``, ``pre_norm``, ``post_norm``, ``removed_frac``).
    """
    import torch

    if not basis_by_module:
        return {}

    canonical_keys = _index_basis_keys(basis_by_module)

    stats: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not name or _is_internal_lora_child(name) or not hasattr(mod, "lora_A"):
                continue
            basis_key = _resolve_basis_key(name, basis_by_module, canonical_keys)
            if basis_key is None:
                continue
            basis = basis_by_module[basis_key]

            weights = _iter_lora_a_weights(mod, adapter_name)
            for key, weight in weights:
                pre_norm = float(torch.linalg.norm(weight.detach().float()).item())
                projected = project_matrix_nullspace(weight.detach(), basis)
                weight.copy_(projected)
                post_norm = float(torch.linalg.norm(weight.detach().float()).item())
                removed = max(0.0, pre_norm * pre_norm - post_norm * post_norm)
                removed_frac = (math.sqrt(removed) / pre_norm) if pre_norm > 0.0 else 0.0
                stat_key = name if len(weights) == 1 else f"{name}[{key}]"
                stats[stat_key] = {
                    "rank_k": float(basis.shape[1]),
                    "d_in": float(basis.shape[0]),
                    "pre_norm": pre_norm,
                    "post_norm": post_norm,
                    "removed_frac": removed_frac,
                }

    if not stats:
        raise ValueError(
            f"No LoRA modules in model matched basis_by_module keys {sorted(basis_by_module.keys())[:8]}"
        )
    return stats


class NBLoRAProjectionCallback(_BaseTrainerCallback):
    """TrainerCallback enforcing NB-LoRA activation null-space invariance across training steps.

    Projects ``lora_A.weight`` into the retention activation null-space:
    - immediately at ``__init__`` (when ``model`` is provided) and ``on_init_end`` / ``on_train_begin``;
    - at ``on_step_begin`` (hook safety against checkpoint resume or external mutation);
    - at ``on_step_end`` (right after every ``optimizer.step()``);
    - at ``on_save`` (so every saved adapter satisfies ``Delta W h_ret ~= 0``).
    """

    def __init__(
        self,
        basis_by_module: Mapping[str, Any],
        *,
        model: Any = None,
        adapter_name: str | None = None,
        project_on_init: bool = True,
        project_on_step_begin: bool = True,
        project_on_step_end: bool = True,
    ) -> None:
        super().__init__()
        self.basis_by_module = dict(basis_by_module)
        self._canonical_basis_keys = _index_basis_keys(self.basis_by_module)
        self.adapter_name = adapter_name
        self._model = model
        self.project_on_init = bool(project_on_init)
        self.project_on_step_begin = bool(project_on_step_begin)
        self.project_on_step_end = bool(project_on_step_end)
        self.projection_count: int = 0
        self.last_stats: dict[str, dict[str, float]] = {}

        if self._model is not None and self.project_on_init and self.basis_by_module:
            self.project(self._model)

    def project(self, model: Any = None) -> dict[str, dict[str, float]]:
        """Run one in-place null-space projection pass on ``model`` (or stored ``self._model``)."""
        target = model if model is not None else self._model
        if target is None or not self.basis_by_module:
            return {}
        self._model = target
        self.last_stats = project_lora_a_nullspace_(
            target,
            self.basis_by_module,
            adapter_name=self.adapter_name,
        )
        self.projection_count += 1
        return self.last_stats

    def on_init_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
        if self.project_on_init:
            self.project(model)
        return control

    def on_train_begin(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
        self.project(model)
        return control

    def on_step_begin(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
        if self.project_on_step_begin:
            self.project(model)
        return control

    def _project_optimizer_momentum(self, target: Any, optimizer: Any) -> None:
        if optimizer is None or not hasattr(optimizer, "state"):
            return
        import torch

        with torch.no_grad():
            for mod_name, module in target.named_modules():
                basis_key = self._match_basis_key(mod_name)
                if basis_key is None or not hasattr(module, "lora_A"):
                    continue
                q_mat = self.basis_by_module[basis_key]
                lora_a_container = getattr(module, "lora_A")
                if not hasattr(lora_a_container, "items"):
                    continue
                for aname, lin in lora_a_container.items():
                    if self.adapter_name is not None and aname != self.adapter_name:
                        continue
                    param = getattr(lin, "weight", None)
                    if param is None:
                        continue
                    st = optimizer.state.get(param)
                    if isinstance(st, dict) and "exp_avg" in st and st["exp_avg"] is not None:
                        m = st["exp_avg"]
                        q = q_mat.to(device=m.device, dtype=torch.float32)
                        mf = m.float()
                        mf.sub_((mf @ q) @ q.T)
                        m.copy_(mf.to(dtype=m.dtype))

    def _match_basis_key(self, mod_name: str) -> str | None:
        return _resolve_basis_key(mod_name, self.basis_by_module, self._canonical_basis_keys)

    def on_step_end(self, args: Any, state: Any, control: Any, model: Any = None, optimizer: Any = None, **kwargs: Any) -> Any:
        if self.project_on_step_end:
            self.project(model)
            self._project_optimizer_momentum(model if model is not None else self._model, optimizer)
        return control

    def on_save(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
        self.project(model)
        return control


__all__ = [
    "NBLoRAProjectionCallback",
    "collect_input_covariances",
    "compute_nullspace_projectors",
    "project_lora_a_nullspace_",
    "project_matrix_nullspace",
]
