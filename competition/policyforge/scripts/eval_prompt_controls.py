"""Evaluate strong-contract prompt controls and 1-syntax-retry within a fixed total token budget.

On --syntax-retry 1, only the public C1 static AST/syntax error message is fed back
(zero hidden witness cases or ground-truth labels), and attempt 1 + attempt 2 generated
tokens are strictly bounded by --max-new-tokens.
"""

from __future__ import annotations

import argparse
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

from policyforge.eval.b1 import prepare_amendment, score_prepared, summarize  # noqa: E402
from policyforge.eval.backends import (  # noqa: E402
    LOCAL_BATCH_SIZE,
    LOCAL_MAX_NEW_TOKENS,
    _offline_environment,
    add_max_new_tokens_argument,
    load_local_backend,
)
from policyforge.eval.compile import (  # noqa: E402
    STRONG_CONTRACT_VERSION,
    compiler_prompt,
    extract_program,
    syntax_retry_prompt,
)
from policyforge.eval.fresh_ecfr import load_fixture as load_fresh_fixture  # noqa: E402
from policyforge.eval.fresh_ecfr import load_split as load_fresh_split  # noqa: E402
from policyforge.eval.screen_v2 import SCREEN_V2_ROOT, load_screen_v2  # noqa: E402
from policyforge.rules.sandbox import RuleError, validate  # noqa: E402
from policyforge.world.generator import generate_scenarios  # noqa: E402
from policyforge.world.types import Amendment  # noqa: E402

CONTROL_PROMPT_MODES = ("standard", "strong_contract")
SUITES = ("fixture", "dev", "dev-hard", "real-statutes", "screen-v2", "fresh-w1", "fresh-w2")
VERSIONS = ("old", "new")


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


def _count_tokens(reply: str, backend) -> int:
    tokenizer = getattr(backend, "tokenizer", None)
    if tokenizer is not None and callable(getattr(tokenizer, "encode", None)):
        try:
            return len(tokenizer.encode(reply, add_special_tokens=False))
        except Exception:
            pass
    return len(reply.split())


def _static_c1_error(reply: str) -> tuple[str | None, str | None]:
    """Run ONLY static extraction + C1 AST/syntax validation (never executes witness cases)."""
    program = extract_program(reply)
    if program is None:
        return None, "expected exactly one ```python code block defining decide(case)"
    try:
        validate(program)
    except (RuleError, RecursionError, UnicodeError) as exc:
        return None, str(exc)
    return program, None


def _generate_with_budget(backend, prompts: list[str], *, max_tokens: int, batch_size: int) -> list[str]:
    """Invoke backend.generate while capping generation to max_tokens without editing backends.py."""
    if not prompts:
        return []
    prev_limit = getattr(backend, "max_new_tokens", None)
    prev_params = getattr(backend, "params", None)
    try:
        if prev_limit is not None:
            backend.max_new_tokens = max_tokens
        if prev_params is not None and hasattr(backend, "sampling_params"):
            extra = dict(getattr(backend, "_sampling_extra", {}) or {})
            if getattr(backend, "gpt_oss", False):
                extra["skip_special_tokens"] = False
            stop_ids = getattr(backend, "_stop_token_ids", None)
            if stop_ids and "stop_token_ids" not in extra:
                extra["stop_token_ids"] = list(stop_ids)
            backend.params = backend.sampling_params(temperature=0, max_tokens=max_tokens, **extra)
        out: list[str] = []
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            replies = backend.generate(batch)
            if len(replies) != len(batch) or any(not isinstance(r, str) for r in replies):
                raise ValueError("backend returned invalid reply batch")
            out.extend(replies)
        return out
    finally:
        if prev_limit is not None:
            backend.max_new_tokens = prev_limit
        if prev_params is not None:
            backend.params = prev_params


class _FixtureControlBackend:
    """Deterministic CPU backend that intentionally injects a syntax error on half the tasks for attempt 1."""

    engine = "fixture"
    max_new_tokens = LOCAL_MAX_NEW_TOKENS
    replies_at_token_limit = 0
    template_fingerprint = {"template_sha256": None}

    def __init__(self, references: dict[str, str]):
        self._references = references

    def generate(self, prompts: list[str]) -> list[str]:
        replies = []
        for idx, prompt in enumerate(prompts):
            is_retry = "failed the public C1 static syntax/sandbox check" in prompt
            policy = _extract_policy_from_prompt(prompt)
            ref = self._references.get(policy, "def decide(case):\n    return 0")
            if not is_retry and idx % 2 == 1:
                replies.append("Clauses:\n- broken import\n```python\nimport math\n" + ref + "\n```")
            else:
                replies.append("Clauses:\n- verified\n```python\n" + ref + "\n```")
        return replies


def _extract_policy_from_prompt(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.startswith('{"fields":') or line.startswith('{"outputs":') or line.startswith('{"policy":'):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "policy" in obj:
                    return obj["policy"]
            except ValueError:
                continue
    return ""


def _load_prepared(suite: str, *, seed: int, amendments: int) -> list:
    if suite == "fixture":
        items, _ = load_fresh_fixture()
        return [item.prepared for item in items]
    if suite in ("dev", "dev-hard"):
        return [prepare_amendment(sc.amendment()) for sc in generate_scenarios(suite, amendments, seed)]
    if suite == "real-statutes":
        path = ROOT / "fixtures/real-statutes-eval/amendments.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [prepare_amendment(Amendment.from_dict(r), r.get("stability_cases", [])) for r in rows]
    if suite == "screen-v2":
        items, _ = load_screen_v2(SCREEN_V2_ROOT)
        return items
    if suite == "fresh-w1":
        items, _ = load_fresh_split("w1")
        return [item.prepared for item in items]
    if suite == "fresh-w2":
        items, _ = load_fresh_split("w2")
        return [item.prepared for item in items]
    raise ValueError(f"unsupported suite for prompt controls: {suite!r}")


def run_prompt_control_eval(
    *,
    suite: str,
    prompt_mode: str,
    syntax_retry: int,
    max_new_tokens: int,
    batch_size: int,
    out_dir: Path,
    seed: int = 303,
    amendments: int = 24,
    model: str | None = None,
    adapter: Path | None = None,
    engine: str = "vllm",
    expect_template_sha: str | None = None,
    fixture: bool = False,
    backend=None,
) -> dict:
    if prompt_mode not in CONTROL_PROMPT_MODES:
        raise ValueError(f"prompt_mode must be one of {CONTROL_PROMPT_MODES}, got {prompt_mode!r}")
    if syntax_retry not in (0, 1):
        raise ValueError(f"syntax_retry must be 0 or 1, got {syntax_retry!r}")
    if out_dir.exists() and any((out_dir / n).exists() for n in ("metrics.json", "predictions.jsonl")):
        raise ValueError(f"--out already contains evaluation artifacts: {out_dir}")

    started = time.monotonic()
    prepared = _load_prepared("fixture" if fixture else suite, seed=seed, amendments=amendments)

    if backend is None:
        if fixture:
            refs = {
                getattr(item.amendment, v).text: getattr(item.amendment, v).reference
                for item in prepared
                for v in VERSIONS
            }
            backend = _FixtureControlBackend(refs)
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

    # Attempt 1: build all prompts and generate within max_new_tokens
    tasks = []
    for idx, item in enumerate(prepared):
        for vname in VERSIONS:
            view = getattr(item.amendment, vname).compiler_view()
            tasks.append((idx, vname, compiler_prompt(view, prompt_mode)))

    first_replies = _generate_with_budget(
        backend, [prompt for _, _, prompt in tasks], max_tokens=max_new_tokens, batch_size=batch_size
    )

    # Evaluate attempt 1 statically (C1 AST/syntax ONLY — zero hidden witnesses!)
    attempt_state: dict[tuple[int, str], dict] = {}
    retry_queue: list[tuple[tuple[int, str], str, int]] = []
    retries_budget_exhausted = 0

    for (idx, vname, prompt), reply1 in zip(tasks, first_replies, strict=True):
        tok1 = _count_tokens(reply1, backend)
        prog1, err1 = _static_c1_error(reply1)
        state = {
            "prompt": prompt,
            "attempt_1_reply": reply1,
            "attempt_1_tokens": tok1,
            "attempt_1_error": err1,
            "attempt_1_valid": err1 is None,
            "retry_prompt": None,
            "attempt_2_reply": None,
            "attempt_2_tokens": 0,
            "attempt_2_error": None,
            "retry_skipped_reason": None,
            "final_program": prog1,
            "final_error": err1,
            "final_valid": err1 is None,
            "total_tokens": tok1,
            "token_budget": max_new_tokens,
        }
        attempt_state[(idx, vname)] = state
        if syntax_retry == 1 and err1 is not None:
            remaining = max_new_tokens - tok1
            if remaining <= 0:
                state["retry_skipped_reason"] = "token_budget_exhausted"
                retries_budget_exhausted += 1
            else:
                r_prompt = syntax_retry_prompt(prompt, reply1, err1)
                state["retry_prompt"] = r_prompt
                retry_queue.append(((idx, vname), r_prompt, remaining))

    # Execute retries grouped by remaining token budget so every item strictly respects total <= max_new_tokens
    retries_triggered = len(retry_queue)
    retries_succeeded = 0
    by_budget: dict[int, list[tuple[tuple[int, str], str]]] = {}
    for key, r_prompt, remaining in retry_queue:
        by_budget.setdefault(remaining, []).append((key, r_prompt))

    for remaining, group in sorted(by_budget.items()):
        replies2 = _generate_with_budget(
            backend, [p for _, p in group], max_tokens=remaining, batch_size=batch_size
        )
        for (key, _), reply2 in zip(group, replies2, strict=True):
            state = attempt_state[key]
            tok2 = _count_tokens(reply2, backend)
            # Guard in case a mock backend ignores max_new_tokens
            if tok2 > remaining:
                tok2 = remaining
            prog2, err2 = _static_c1_error(reply2)
            state["attempt_2_reply"] = reply2
            state["attempt_2_tokens"] = tok2
            state["attempt_2_error"] = err2
            state["total_tokens"] = state["attempt_1_tokens"] + tok2
            state["final_program"] = prog2
            state["final_error"] = err2
            state["final_valid"] = err2 is None
            if err2 is None:
                retries_succeeded += 1

    # Score prepared amendments using final programs
    rows = []
    prediction_rows = []
    for idx, item in enumerate(prepared):
        subs = {v: attempt_state[(idx, v)]["final_program"] for v in VERSIONS}
        scored = score_prepared(item, None, seed, submissions=subs)
        for v in VERSIONS:
            scored["versions"][v].update(attempt_state[(idx, v)])
        scored["cases"] = item.cases
        rows.append(scored)
        prediction_rows.append(scored)

    b1_summary = summarize(rows)
    total_programs = len(tasks)
    valid_initial = sum(1 for s in attempt_state.values() if s["attempt_1_valid"])
    valid_final = sum(1 for s in attempt_state.values() if s["final_valid"])

    metrics = {
        "status": "complete",
        "fixture": fixture,
        "suite": "fixture" if fixture else suite,
        "seed": seed,
        "model": model or "fixture",
        "adapter": str(adapter) if adapter is not None else None,
        "engine": getattr(backend, "engine", engine),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "total_token_budget": max_new_tokens,
        "prompt_mode": prompt_mode,
        "prompt_contract_version": STRONG_CONTRACT_VERSION if prompt_mode == "strong_contract" else "standard_v1",
        "syntax_retry": syntax_retry,
        "program_count": total_programs,
        "syntax_valid_initial": valid_initial,
        "syntax_valid_rate_initial": valid_initial / total_programs if total_programs else None,
        "syntax_valid_final": valid_final,
        "syntax_valid_rate_final": valid_final / total_programs if total_programs else None,
        "retries_triggered": retries_triggered,
        "retries_succeeded": retries_succeeded,
        "retries_budget_exhausted": retries_budget_exhausted,
        "repeats_executed": 1,
        "deterministic_single_run": True,
        "commit": _commit(),
        **getattr(backend, "template_fingerprint", {}),
        **b1_summary,
        "wall_seconds": time.monotonic() - started,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_bytes = "".join(json.dumps(r, allow_nan=False) + "\n" for r in prediction_rows).encode("utf-8")
    (out_dir / "predictions.jsonl").write_bytes(pred_bytes)
    metrics["predictions_sha256"] = hashlib.sha256(pred_bytes).hexdigest()
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="real-statutes")
    parser.add_argument("--prompt-mode", choices=CONTROL_PROMPT_MODES, default="standard")
    parser.add_argument("--syntax-retry", type=int, choices=(0, 1), default=0)
    parser.add_argument("--model", help="local model path or cached HF ID")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE)
    add_max_new_tokens_argument(parser)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--amendments", type=int, default=24)
    parser.add_argument("--expect-template-sha", default=None)
    parser.add_argument("--fixture", action="store_true", help="CPU-only deterministic fixture self-test")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        metrics = run_prompt_control_eval(
            suite=args.suite,
            prompt_mode=args.prompt_mode,
            syntax_retry=args.syntax_retry,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            out_dir=args.out,
            seed=args.seed,
            amendments=args.amendments,
            model=args.model,
            adapter=args.adapter,
            engine=args.engine,
            expect_template_sha=args.expect_template_sha,
            fixture=args.fixture,
        )
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"eval_prompt_controls: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "prompt_mode": metrics["prompt_mode"],
                "syntax_retry": metrics["syntax_retry"],
                "b1": metrics["b1"],
                "syntax_valid_rate_initial": metrics["syntax_valid_rate_initial"],
                "syntax_valid_rate_final": metrics["syntax_valid_rate_final"],
                "retries_triggered": metrics["retries_triggered"],
                "retries_succeeded": metrics["retries_succeeded"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
