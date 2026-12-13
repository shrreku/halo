"""Offline Base-E0 top-K caches and response-only anchor divergences."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

TAIL_FLOOR = 1e-7


def _log_probs_with_tail(topk_logprobs: Any, tail_logprob: Any) -> Any:
    import torch

    categories = torch.cat((topk_logprobs, tail_logprob), dim=-1)
    return categories - categories.logsumexp(dim=-1, keepdim=True)


def _base_tail(topk_logprobs: Any) -> Any:
    # expm1 preserves residuals near one and the floor handles rounded cache sums.
    return (-topk_logprobs.logsumexp(dim=-1, keepdim=True).expm1()).clamp_min(TAIL_FLOOR)


def cache_sparse_topk(logits: Any, k: int = 16) -> dict[str, Any]:
    """Build a JSON-ready one-sequence cache from response-aligned base logits (R, V)."""
    import torch

    if logits.ndim != 2 or not 1 <= k <= logits.shape[-1]:
        raise ValueError("expected (response_tokens, vocab) base logits and 1 <= k <= vocab")
    if logits.dtype not in (torch.float32, torch.float64):
        logits = logits.float()
    values, ids = logits.detach().log_softmax(dim=-1).topk(k, dim=-1)
    # JSON has no representation for -inf. Cache at the smallest finite logprob.
    values = values.clamp_min(torch.finfo(values.dtype).min)
    return {"topk_ids": ids.tolist(), "topk_logprobs": values.tolist(),
            "p_tail": _base_tail(values).squeeze(-1).tolist()}


def compute_sparse_topk_anchor_kl(
    student_logits: Any, topk_ids: Any, topk_logprobs: Any, response_mask: Any,
    mode: str = "forward_kl", max_log_ratio: float = 5.0, *, detach_ceiling: bool = True,
) -> Any:
    """Return the response-token mean of KL(Base || student) or symmetric JSD.

    All inputs share the same prediction positions. Shift causal-LM logits and
    target masks before calling. Masked positions can carry placeholder IDs and
    logprobs. Base cache tensors are constants.

    The forward value is the exact divergence of the normalized top-K plus tail
    distributions after flooring. A detached ceiling scales each token's
    backward contribution by min(1, max_log_ratio / max_abs_log_ratio). This
    preserves the restoring direction past the ceiling. Set detach_ceiling=False
    for the exact divergence gradient. The tail floor also retains the gradient
    of the underlying log tail when omitted student tokens exist.
    """
    import torch
    from torch.nn import functional as F

    if mode not in {"forward_kl", "jsd"}:
        raise ValueError("mode must be forward_kl or jsd")
    if not 0 < max_log_ratio < math.inf:
        raise ValueError("max_log_ratio must be finite and positive")
    if (student_logits.ndim < 2 or response_mask.shape != student_logits.shape[:-1]
            or topk_ids.shape != topk_logprobs.shape or topk_ids.shape[:-1] != response_mask.shape
            or not 1 <= topk_ids.size(-1) <= student_logits.size(-1)):
        raise ValueError("student logits, cache and response mask must share prediction positions")

    device = student_logits.device
    mask = response_mask.to(device=device).eq(1)
    selected = student_logits[mask]
    if not selected.numel():
        return selected.sum()
    if selected.dtype not in (torch.float32, torch.float64):
        selected = selected.float()
    ids = topk_ids.to(device=device, dtype=torch.long)[mask]
    base_top = topk_logprobs.detach().to(device=device, dtype=selected.dtype)[mask]
    sorted_ids = ids.sort(dim=-1).values
    if (torch.any((ids < 0) | (ids >= selected.size(-1)))
            or torch.any(sorted_ids[..., 1:] == sorted_ids[..., :-1])):
        raise ValueError("response topk_ids must be unique vocabulary IDs")
    if torch.any(torch.isnan(base_top) | (base_top > 0)):
        raise ValueError("response topk_logprobs must be nonpositive log probabilities")

    student_logprobs = F.log_softmax(selected, dim=-1)
    student_top = student_logprobs.gather(-1, ids)
    log_floor = math.log(TAIL_FLOOR)
    if ids.size(-1) == selected.size(-1):
        student_tail = student_top.new_full((*student_top.shape[:-1], 1), log_floor)
    else:
        # Summing the complement in log space avoids cancellation near total top-K mass of one.
        raw_tail = student_logprobs.scatter(-1, ids, -math.inf).logsumexp(dim=-1, keepdim=True)
        student_tail = raw_tail.detach().clamp_min(log_floor) + (raw_tail - raw_tail.detach())
    p_log = _log_probs_with_tail(base_top, _base_tail(base_top).log())
    q_log = _log_probs_with_tail(student_top, student_tail)
    p, q = p_log.exp(), q_log.exp()
    p_nonzero = p > 0
    # Compute zero-mass contributions without multiplying zero by an infinite log ratio.
    safe_p_log = torch.where(p_nonzero, p_log, q_log)
    if mode == "forward_kl":
        divergence = (p * (safe_p_log - q_log)).sum(dim=-1)
    else:
        mixture_log = torch.logaddexp(p_log, q_log) - math.log(2)
        divergence = ((p * (safe_p_log - mixture_log) + q * (q_log - mixture_log)).sum(dim=-1)) / 2

    if detach_ceiling:
        peak_ratio = (safe_p_log - q_log).detach().abs().amax(dim=-1)
        scale = max_log_ratio / peak_ratio.clamp_min(max_log_ratio)
        divergence = divergence.detach() + scale * (divergence - divergence.detach())
    return divergence.clamp_min(0).mean()


class SparseTopKAnchorDataset:
    """Pre-tokenized anchor rows with one cache entry per assistant response target.

    Rows contain input_ids, a target-aligned response_mask, and response-only
    topk_ids and topk_logprobs. An optional attention_mask marks input padding.
    The collated response mask and cache use shifted causal prediction positions.
    """

    def __init__(
        self, rows: Iterable[Mapping[str, Any]], *, pad_token_id: int = 0, max_length: int | None = None,
    ) -> None:
        self._rows = list(rows)
        self.pad_token_id = pad_token_id
        self.max_length = max_length
        if not self._rows:
            raise ValueError("sparse anchor dataset must contain at least one row")
        if max_length is not None and max_length < 2:
            raise ValueError("sparse anchor max_length must be at least 2")

    @classmethod
    def from_jsonl(cls, path: str | Path, **kwargs: Any) -> SparseTopKAnchorDataset:
        with Path(path).open(encoding="utf-8") as stream:
            return cls((json.loads(line) for line in stream if line.strip()), **kwargs)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self._rows[index]

    def collate(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        import torch

        if not rows:
            raise ValueError("cannot collate an empty sparse anchor batch")
        width = max(len(row["input_ids"][:self.max_length]) for row in rows)
        k = next((len(cache) for row in rows for cache in row["topk_ids"]), 0)
        if width < 2 or k < 1:
            raise ValueError("sparse anchors require at least one cached response position")
        shape = (len(rows), width)
        input_ids = torch.full(shape, self.pad_token_id, dtype=torch.long)
        attention = torch.zeros(shape, dtype=torch.bool)
        response = torch.zeros((len(rows), width - 1), dtype=torch.bool)
        ids = torch.zeros((len(rows), width - 1, k), dtype=torch.long)
        logprobs = torch.zeros_like(ids, dtype=torch.float32)

        for i, row in enumerate(rows):
            sequence = row["input_ids"]
            attn = row.get("attention_mask", [1] * len(sequence))
            mask = row["response_mask"]
            topk_ids, topk_lp = row["topk_ids"], row["topk_logprobs"]
            if not len(sequence) == len(attn) == len(mask) or len(sequence) < 2 or mask[0]:
                raise ValueError("sparse anchors require aligned input masks and a preceding token for each response")
            targets = [j for j, enabled in enumerate(mask) if enabled]
            if len(targets) != len(topk_ids) or len(targets) != len(topk_lp):
                raise ValueError("sparse cache entries must align with the response targets")
            n = len(sequence[:width])
            input_ids[i, :n] = torch.as_tensor(sequence[:n], dtype=torch.long)
            attention[i, :n] = torch.as_tensor(attn[:n], dtype=torch.bool)
            for target, token_ids, lp in zip(targets, topk_ids, topk_lp, strict=True):
                if len(token_ids) != k or len(lp) != k or not (attn[target - 1] and attn[target]):
                    raise ValueError("sparse anchors require a shared K and attended response targets")
                if target < n:
                    pos = target - 1
                    response[i, pos] = True
                    ids[i, pos] = torch.as_tensor(token_ids, dtype=torch.long)
                    logprobs[i, pos] = torch.as_tensor(lp, dtype=torch.float32)
        return {"input_ids": input_ids, "attention_mask": attention, "response_mask": response,
                "topk_ids": ids, "topk_logprobs": logprobs}

    def batch_at(self, start: int, batch_size: int, device: Any) -> dict[str, Any]:
        rows = [self._rows[(start + i) % len(self)] for i in range(batch_size)]
        return {key: value.to(device) for key, value in self.collate(rows).items()}
