"""Method 3: Zero-VRAM ``disable_adapter()`` base-logit Anchor-KL (Generalized JSD) + model introspection.

Computes base-model reference logits in-place by temporarily toggling PEFT adapters off
(``with unwrapped.disable_adapter():``) while forwarding through the outer model wrapper so
DDP/FSDP2 hooks remain intact — zero extra base weights allocated in VRAM.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

# Families or HF model classes whose output head applies softcap/scaling/composite transforms
# that Halo's chunked hidden-state head projection can reject or misalign.
_COMPOSITE_SOFTCAP_CLASS_NAMES = frozenset({
    "MuseGlimmerForConditionalGeneration",
    "MuseSparkForConditionalGeneration",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
    "Gemma2ForCausalLM",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
})


def unwrap_for_adapter_toggle(model: Any) -> Any:
    """Locate the PEFT module exposing ``disable_adapter()`` beneath DDP/FSDP/compile/Halo wrappers."""
    cur = model
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "disable_adapter") and callable(cur.disable_adapter):
            return cur
        # Peel torch.compile, DDP/FSDP, Halo toolkit wrappers, and nested containers in order.
        next_mod = getattr(cur, "_orig_mod", None)
        if next_mod is not None:
            cur = next_mod
            continue
        inner_attr = getattr(type(cur), "_toolkit_inner_model_attr", None)
        if inner_attr is not None and hasattr(cur, inner_attr):
            cur = getattr(cur, inner_attr)
            continue
        next_mod = getattr(cur, "module", None)
        if next_mod is not None:
            cur = next_mod
            continue
        next_mod = getattr(cur, "model", None)
        if next_mod is not None:
            cur = next_mod
            continue
        break
    raise ValueError(
        f"Model of type {type(model).__name__} does not expose disable_adapter(); "
        "0-VRAM base-logit Anchor-KL / LoRA-ref KL requires a PEFT/LoRA model."
    )


def _peel_to_base_model(model: Any) -> Any:
    """Peel framework and PEFT wrappers down to the underlying HF/causal model."""
    cur = model
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
            continue
        if hasattr(cur, "module"):
            cur = cur.module
            continue
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            try:
                base = cur.get_base_model()
                if base is not None and base is not cur:
                    cur = base
                    continue
            except Exception:  # noqa: BLE001
                pass
        break
    return cur


def has_softcap_or_composite_head(model: Any) -> bool:
    """Return True if ``model`` uses a composite or logit-softcapped output head.

    Detects MuseGlimmer / MuseSpark / Gemma / Inkling2 composite softcap heads by class name
    or config attributes (``final_logit_softcapping``, ``output_multiplier``), so trainers can
    automatically disable chunked hidden-state projection cleanly.
    """
    if model is None:
        return False
    base = _peel_to_base_model(model)
    cls_names = {cls.__name__ for cls in type(base).__mro__}
    if cls_names & _COMPOSITE_SOFTCAP_CLASS_NAMES:
        return True
    if any("MuseGlimmer" in name or "MuseSpark" in name for name in cls_names):
        return True

    config = getattr(base, "config", None)
    if config is None:
        return False

    configs_to_check = [config]
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None:
        configs_to_check.append(text_cfg)
    get_text_cfg = getattr(config, "get_text_config", None)
    if callable(get_text_cfg):
        try:
            resolved = get_text_cfg()
            if resolved is not None and resolved not in configs_to_check:
                configs_to_check.append(resolved)
        except Exception:  # noqa: BLE001
            pass

    for cfg in configs_to_check:
        softcap = getattr(cfg, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) > 0.0:
            return True
        out_mult = getattr(cfg, "output_multiplier", None)
        if out_mult is not None and float(out_mult) != 1.0:
            return True
    return False


def _forward_logits(model: Any, input_ids: Any, attention_mask: Any | None = None) -> Any:
    """Invoke ``model`` cleanly for both HuggingFace models and minimal mock modules."""
    kwargs: dict[str, Any] = {}
    try:
        params = inspect.signature(model.forward).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (ValueError, TypeError):
        params = {}
        has_var_kw = True

    if attention_mask is not None and ("attention_mask" in params or has_var_kw):
        kwargs["attention_mask"] = attention_mask
    if "use_cache" in params or has_var_kw:
        kwargs["use_cache"] = False

    out = model(input_ids=input_ids, **kwargs) if ("input_ids" in params or has_var_kw) else model(input_ids)
    return out.logits if hasattr(out, "logits") else out


def anchor_scale(trainer: Any) -> int:
    default = getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1)
    current = getattr(trainer, "current_gradient_accumulation_steps", None) or default
    return min(trainer.anchor_every_n_steps, max(1, current))


def clamp_ref_logps(ref_logps, policy_logps, max_log_ratio=5.0, *, detach_ceiling: bool = True):
    import torch
    base = policy_logps.detach() if detach_ceiling else policy_logps
    ceiling = base + max_log_ratio
    return torch.minimum(ref_logps, ceiling), ref_logps > ceiling


def generalized_jsd_from_logits(
    student_logits: Any,
    base_logits: Any,
    response_mask: Any,
    *,
    jsd_beta: float = 0.5,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> Any:
    """Compute masked token-mean generalized JSD in fp32 from aligned student and base logits.

    ``jsd_beta = 0.5`` is symmetric JSD; ``0.0`` is forward KL ``D_KL(base || student)``;
    ``1.0`` is reverse KL ``D_KL(student || base)``. Rescaled by ``temperature**2`` (Hinton).
    """
    import torch
    import torch.nn.functional as F

    if not (0.0 <= jsd_beta <= 1.0) or not math.isfinite(jsd_beta):
        raise ValueError(f"jsd_beta must be finite and in [0, 1], got {jsd_beta}")
    if not (temperature > 0.0) or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    seq_len = student_logits.size(1)
    mask_len = response_mask.size(1)
    if mask_len == seq_len and seq_len > 1:
        s_logits = student_logits[:, :-1, :]
        b_logits = base_logits[:, :-1, :]
        s_mask = response_mask[:, 1:].bool()
    elif mask_len == seq_len - 1:
        s_logits = student_logits[:, :-1, :]
        b_logits = base_logits[:, :-1, :]
        s_mask = response_mask.bool()
    elif mask_len == seq_len:
        s_logits = student_logits
        b_logits = base_logits
        s_mask = response_mask.bool()
    else:
        raise ValueError(
            f"response_mask width {mask_len} does not align with logits sequence length {seq_len}"
        )

    from torch.utils.checkpoint import checkpoint

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    rows, cols = s_mask.nonzero(as_tuple=True)
    if not rows.numel():
        return student_logits[..., :0].sum()

    # Recompute each chunk in backward so autograd never retains full fp32 distributions.
    def chunk(r, c):
        s_rows = s_logits[r, c].float().clamp_min(-1e4)
        b_rows = b_logits.detach()[r, c].float().clamp_min(-1e4)
        p_log = F.log_softmax(s_rows / temperature, dim=-1)
        q_log = F.log_softmax(b_rows / temperature, dim=-1)

        if jsd_beta == 0.0:
            per_token = (q_log.exp() * (q_log - p_log)).sum(dim=-1)
        elif jsd_beta == 1.0:
            per_token = (p_log.exp() * (p_log - q_log)).sum(dim=-1)
        else:
            m_log = torch.logaddexp(
                q_log + math.log(jsd_beta),
                p_log + math.log1p(-jsd_beta),
            )
            term_q = q_log.exp() * (q_log - m_log)
            term_p = p_log.exp() * (p_log - m_log)
            per_token = (jsd_beta * term_q + (1.0 - jsd_beta) * term_p).sum(dim=-1)

        per_token = per_token.clamp_min(0.0) * (temperature**2)
        return per_token.sum()

    return sum(checkpoint(chunk, r, c, use_reentrant=False)
               for r, c in zip(rows.split(chunk_size), cols.split(chunk_size))) / rows.numel()



def compute_lora_anchor_jsd(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    response_mask: Any,
    *,
    jsd_beta: float = 0.5,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> Any:
    """Method 3: 0-VRAM base-logit Anchor-KL via ``unwrapped.disable_adapter()``.

    Runs one grad-enabled forward through ``model`` (adapter ON) and one ``torch.no_grad()``
    forward through ``model`` inside ``unwrapped.disable_adapter()`` (adapter OFF), then
    computes masked token-mean generalized JSD in fp32.
    """
    import torch

    peft_model = unwrap_for_adapter_toggle(model)
    student_logits = _forward_logits(model, input_ids, attention_mask)
    training = model.training
    try:
        model.eval()
        with torch.no_grad(), peft_model.disable_adapter():
            base_logits = _forward_logits(model, input_ids, attention_mask)
    finally:
        model.train(training)

    return generalized_jsd_from_logits(
        student_logits,
        base_logits,
        response_mask,
        jsd_beta=jsd_beta,
        temperature=temperature,
        chunk_size=chunk_size,
    )


class AnchorBatchCycler:
    """Lightweight cyclic batcher over an anchor dataset for interleaved Anchor-KL steps.

    Supports pre-tokenized rows carrying ``input_ids`` + optional ``attention_mask`` and
    ``response_mask`` (or ``labels`` with ``-100`` ignore index), as well as raw ``text`` or
    ``messages`` rows when ``processing_class`` (tokenizer) is supplied.
    """

    def __init__(
        self,
        dataset: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]],
        *,
        batch_size: int = 1,
        pad_token_id: int = 0,
        processing_class: Any = None,
        max_length: int | None = None,
    ) -> None:
        self._rows = list(dataset)
        if not self._rows:
            raise ValueError("anchor_dataset must contain at least one row when anchor_kl_coef > 0")
        self.batch_size = max(1, int(batch_size))
        self.pad_token_id = int(pad_token_id)
        self.processing_class = processing_class
        self.max_length = max_length
        self._cursor = 0

    def _encode_row(self, row: Mapping[str, Any]) -> tuple[list[int], list[int], list[int]]:
        if "input_ids" in row:
            ids = [int(t) for t in row["input_ids"]]
            attn = [int(a) for a in row["attention_mask"]] if "attention_mask" in row else [1] * len(ids)
            if "response_mask" in row:
                resp = [int(bool(m)) for m in row["response_mask"]]
            elif "labels" in row:
                resp = [0 if int(lbl) == -100 else 1 for lbl in row["labels"]]
            else:
                resp = list(attn)
            if self.max_length is not None and len(ids) > self.max_length:
                ids = ids[: self.max_length]
                attn = attn[: self.max_length]
                resp = resp[: self.max_length]
            return ids, attn, resp

        tok = getattr(self.processing_class, "tokenizer", self.processing_class)
        if tok is None:
            raise ValueError("Raw text/message anchor rows require processing_class (tokenizer)")

        if "prompt" in row and "completion" in row:
            prompt_text = row["prompt"]
            comp_text = row["completion"]
            if isinstance(prompt_text, list) and hasattr(tok, "apply_chat_template"):
                prompt_text = tok.apply_chat_template(prompt_text, tokenize=False, add_generation_prompt=True)
            if isinstance(comp_text, list):
                comp_text = comp_text[-1]["content"] if comp_text else ""
            p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
            c_ids = tok(comp_text, add_special_tokens=False)["input_ids"]
            ids = list(p_ids) + list(c_ids)
            resp = [0] * len(p_ids) + [1] * len(c_ids)
        elif "messages" in row and hasattr(tok, "apply_chat_template"):
            msgs = row["messages"]
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = list(tok(rendered, add_special_tokens=False)["input_ids"])
            if len(msgs) >= 2 and msgs[-1].get("role") == "assistant":
                prefix = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
                p_len = min(len(tok(prefix, add_special_tokens=False)["input_ids"]), len(ids))
                resp = [0] * p_len + [1] * (len(ids) - p_len)
            else:
                resp = [1] * len(ids)
        elif "text" in row:
            ids = list(tok(str(row["text"]), add_special_tokens=False)["input_ids"])
            resp = [1] * len(ids)
        else:
            raise ValueError(
                f"Unsupported anchor row keys {sorted(row.keys())}; expected input_ids, prompt+completion, messages, or text"
            )

        if self.max_length is not None and len(ids) > self.max_length:
            ids = ids[: self.max_length]
            resp = resp[: self.max_length]
        attn = [1] * len(ids)
        return ids, attn, resp

    def next_batch(self, device: Any) -> tuple[Any, Any, Any]:
        """Return ``(input_ids, attention_mask, response_mask)`` tensors placed on ``device``."""
        import torch

        encoded = []
        for _ in range(self.batch_size):
            row = self._rows[self._cursor % len(self._rows)]
            self._cursor += 1
            encoded.append(self._encode_row(row))

        width = max(len(ids) for ids, _, _ in encoded)
        bsz = len(encoded)
        input_ids = torch.full((bsz, width), self.pad_token_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, width), dtype=torch.long, device=device)
        response_mask = torch.zeros((bsz, width), dtype=torch.long, device=device)
        for i, (ids, attn, resp) in enumerate(encoded):
            length = len(ids)
            input_ids[i, :length] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, :length] = torch.tensor(attn, dtype=torch.long, device=device)
            response_mask[i, :length] = torch.tensor(resp, dtype=torch.long, device=device)
        return input_ids, attention_mask, response_mask
