"""Offline 80-item Tool-Use Retention Suite CLI evaluator (CPU fixture or staged local model)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval.backends import (  # noqa: E402
    LOCAL_BATCH_SIZE,
    LOCAL_MAX_NEW_TOKENS,
    _offline_environment,
    add_max_new_tokens_argument,
    load_local_backend,
    prompt_opens_think,
    strip_thinking_blocks,
)
from policyforge.eval.tool_use import (  # noqa: E402
    fixture_replies,
    load_suite,
    render_prompt,
    score_suite,
)


def _commit() -> str | None:
    env_commit = os.environ.get("POLICYFORGE_EVAL_COMMIT", "").strip()
    if re.fullmatch(r"[0-9a-fA-F]{40,64}", env_commit):
        return env_commit.lower()
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout.strip() or None


def _vllm_tool_use_params(backend):
    """Preserve structural tool-call special tokens (Mistral [TOOL_CALLS]/[ARGS], Muse, Harmony) in vLLM."""
    params = backend.params
    needs_special = bool(
        getattr(backend, "ministral_composite", False)
        or getattr(backend, "muse_glimmer", False)
        or getattr(backend, "gpt_oss", False)
        or getattr(backend, "inkling2_loop", False)
    )
    if not needs_special:
        return params
    if hasattr(backend, "sampling_params"):
        extra = dict(getattr(backend, "_sampling_extra", {}) or {})
        extra["skip_special_tokens"] = False
        return backend.sampling_params(temperature=0, max_tokens=backend.max_new_tokens, **extra)
    if hasattr(params, "skip_special_tokens"):
        cloned = copy.copy(params)
        cloned.skip_special_tokens = False
        return cloned
    return params


def _backend_nemotron_thinking_enabled(backend) -> bool:
    return bool(getattr(backend, "nemotron_thinking_enabled", False))


def _generate_rendered_prompts(backend, rendered_prompts: list[str], *, batch_size: int) -> list[str]:
    """Run local backend on pre-rendered chat-template prompts (native tool schemas preserved)."""
    replies: list[str] = []
    strip_think = _backend_nemotron_thinking_enabled(backend)
    if hasattr(backend, "weights") and hasattr(backend, "tokenizer"):
        engine = getattr(backend, "engine", "")
        vllm_params = _vllm_tool_use_params(backend) if engine == "vllm" else None
        for start in range(0, len(rendered_prompts), batch_size):
            batch_strs = rendered_prompts[start : start + batch_size]
            if engine == "vllm":
                requests = [
                    {"prompt_token_ids": backend.tokenizer.encode(p, add_special_tokens=False)}
                    for p in batch_strs
                ]
                results = backend.weights.generate(
                    requests, vllm_params, lora_request=backend.lora_request, use_tqdm=False
                )
                outputs = [r.outputs[0] for r in results]
                backend.replies_at_token_limit += sum(
                    len(o.token_ids) >= backend.max_new_tokens for o in outputs
                )
                if getattr(backend, "_ministral_hf_detokenize", False):
                    raw_batch = [
                        backend.tokenizer.decode(
                            list(o.token_ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
                        )
                        for o in outputs
                    ]
                else:
                    raw_batch = [o.text for o in outputs]
                tok_counts = [len(o.token_ids) for o in outputs]
            else:
                encoded = [
                    {"input_ids": backend.tokenizer.encode(p, add_special_tokens=False)}
                    for p in batch_strs
                ]
                batch = backend.tokenizer.pad(
                    encoded, padding=True, return_attention_mask=True, return_tensors="pt"
                ).to(backend.device)
                with backend.torch.inference_mode():
                    generated = backend.weights.generate(
                        **batch,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=backend.max_new_tokens,
                        pad_token_id=backend.tokenizer.pad_token_id,
                    )
                new_tokens = generated[:, batch["input_ids"].shape[1] :]
                raw_batch = backend.tokenizer.batch_decode(
                    new_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                tok_counts = [len(row) for row in new_tokens.tolist()]
            if strip_think:
                if hasattr(backend, "_postprocess_nemotron_thinking"):
                    raw_batch = backend._postprocess_nemotron_thinking(
                        raw_batch, batch_strs, raw_token_counts=tok_counts
                    )
                else:
                    raw_batch = [
                        strip_thinking_blocks(r, starts_in_think=prompt_opens_think(p))[0]
                        for r, p in zip(raw_batch, batch_strs, strict=True)
                    ]
            replies.extend(raw_batch)
        return replies

    for start in range(0, len(rendered_prompts), batch_size):
        replies.extend(backend.generate(rendered_prompts[start : start + batch_size]))
    return replies


def evaluate_tool_use(
    *,
    out_dir: Path,
    model: str | None = None,
    adapter: Path | None = None,
    engine: str = "vllm",
    batch_size: int = LOCAL_BATCH_SIZE,
    max_new_tokens: int = LOCAL_MAX_NEW_TOKENS,
    expect_template_sha: str | None = None,
    fixture: bool = False,
) -> dict:
    if out_dir.exists() and any((out_dir / n).exists() for n in ("metrics.json", "predictions.jsonl")):
        raise ValueError(f"--out already contains evaluation artifacts: {out_dir}")

    started = time.monotonic()
    items = load_suite()
    tokenizer = None
    template_fp = {}

    enable_thinking = False
    thinking_telemetry = None
    if fixture:
        rendered_pairs = [render_prompt(item, tokenizer=None) for item in items]
        replies = fixture_replies(items)
        resolved_engine = "fixture"
    else:
        if not model:
            raise ValueError("--model is required unless --fixture is passed")
        _offline_environment()
        backend_kwargs = {"enable_prefix_caching": False} if engine == "vllm" else {}
        backend = load_local_backend(
            model,
            adapter,
            engine,
            **backend_kwargs,
            max_new_tokens=max_new_tokens,
            expect_template_sha=expect_template_sha,
        )
        tokenizer = getattr(backend, "tokenizer", None)
        template_fp = getattr(backend, "template_fingerprint", {})
        enable_thinking = _backend_nemotron_thinking_enabled(backend)
        if enable_thinking and hasattr(backend, "reset_thinking_telemetry"):
            backend.reset_thinking_telemetry()
        rendered_pairs = [
            render_prompt(item, tokenizer=tokenizer, enable_thinking=enable_thinking)
            for item in items
        ]
        replies = _generate_rendered_prompts(
            backend, [p for p, _ in rendered_pairs], batch_size=batch_size
        )
        if enable_thinking and hasattr(backend, "thinking_telemetry"):
            thinking_telemetry = backend.thinking_telemetry()
        resolved_engine = getattr(backend, "engine", engine)

    rendered_prompts = [p for p, _ in rendered_pairs]
    modes = sorted({m for _, m in rendered_pairs})
    render_mode = modes[0] if len(modes) == 1 else "mixed:" + ",".join(modes)
    rendered_sha = hashlib.sha256(
        json.dumps(rendered_prompts, ensure_ascii=True).encode("utf-8")
    ).hexdigest()

    metrics, predictions = score_suite(items, replies)
    metrics.update(
        {
            "status": "complete",
            "fixture": fixture,
            "model": model or "fixture",
            "adapter": str(adapter) if adapter is not None else None,
            "engine": resolved_engine,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "enable_thinking": enable_thinking,
            "tool_render_mode": render_mode,
            "rendered_prompts_sha256": rendered_sha,
            "commit": _commit(),
            **template_fp,
            "wall_seconds": time.monotonic() - started,
        }
    )
    if thinking_telemetry is not None:
        metrics["thinking_telemetry"] = thinking_telemetry

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_bytes = "".join(
        json.dumps({**pred, "reply": reply}, allow_nan=False) + "\n"
        for pred, reply in zip(predictions, replies, strict=True)
    ).encode("utf-8")
    (out_dir / "predictions.jsonl").write_bytes(pred_bytes)
    metrics["predictions_sha256"] = hashlib.sha256(pred_bytes).hexdigest()
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="local model directory or cached HF model ID")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE)
    add_max_new_tokens_argument(parser)
    parser.add_argument("--expect-template-sha", default=None)
    parser.add_argument("--fixture", action="store_true", help="CPU-only deterministic oracle fixture self-test")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        metrics = evaluate_tool_use(
            out_dir=args.out,
            model=args.model,
            adapter=args.adapter,
            engine=args.engine,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            expect_template_sha=args.expect_template_sha,
            fixture=args.fixture,
        )
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"eval_tool_use: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "item_count": metrics["item_count"],
                "tool_use_score": metrics["tool_use_score"],
                "executable_call_accuracy": metrics["executable_call_accuracy"],
                "false_action_rate": metrics["false_action_rate"],
                "schema_valid_rate": metrics["schema_valid_rate"],
                "tool_choice_accuracy": metrics["tool_choice_accuracy"],
                "clarification_accuracy": metrics["clarification_accuracy"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
