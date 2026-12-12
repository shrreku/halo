"""Evaluate pinned DeonticBench hard subsets using staged weights or saved replies.

Use --fixture for the synthetic CPU self-test and --gold for the cached hard
label round trip. Replay requires the producer's independently recorded
metrics.json digest. Live local inference is intended for a budgeted GPU lane.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval import deonticbench as db  # noqa: E402
from policyforge.eval._deadline import deadline  # noqa: E402
from policyforge.eval.backends import (
    LOCAL_BATCH_SIZE, LOCAL_MAX_NEW_TOKENS, add_max_new_tokens_argument, load_local_backend,
)  # noqa: E402
from policyforge.eval.c1_passk import SMOKE_VERSION  # noqa: E402

PROTOCOL = 1
GOLD = "gold_label_roundtrip_self_test"
FIXTURE = "synthetic_fixture_self_test"
LOCAL = "local_checkpoint"
SCORE_KEYS = ("pass_at_1", "compile_pass_at_1", "c1_checked_pass_at_k", "task_count", "compile_task_count")


def _jsonl(rows) -> bytes:
    return "".join(db.json_text(row) + "\n" for row in rows).encode()


def _commit() -> str:
    env_commit = os.environ.get("POLICYFORGE_EVAL_COMMIT", "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{40,64}", env_commit):
        return env_commit
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _prompt_sha(task: db.Task) -> str:
    return db.sha256(task.prompt.encode())


def _live(args, tasks):
    max_new_tokens = getattr(args, "max_new_tokens", LOCAL_MAX_NEW_TOKENS)
    backend = load_local_backend(args.model, args.adapter, args.engine,
                                 expect_template_sha=args.expect_template_sha, max_new_tokens=max_new_tokens)
    replies = {task.id: [] for task in tasks}
    compile_tasks = [task for task in tasks if task.compile]
    batch_size = getattr(args, "batch_size", LOCAL_BATCH_SIZE)
    for candidate in range(args.k):
        population = tasks if candidate == 0 else compile_tasks
        for offset in range(0, len(population), batch_size):
            batch = population[offset:offset + batch_size]
            options = {} if candidate == 0 else {
                "temperature": args.temperature, "seed": args.seed + candidate * 10000 + offset,
            }
            returned = backend.generate([task.prompt for task in batch], **options)
            for task, reply in zip(batch, returned, strict=True):
                replies[task.id].append(reply)
    model_path = Path(backend.model_path)
    identity = {
        "model": args.model, "resolved_model_path": str(model_path),
        "model_config_sha256": db.sha256((model_path / "config.json").read_bytes()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "generation": {
            "engine": backend.engine, "seed": args.seed, "first_temperature": 0,
            "sample_temperature": args.temperature if args.k > 1 else None,
            "batch_size": batch_size, "max_new_tokens": max_new_tokens,
            "enable_thinking": False, "replies_at_token_limit": backend.replies_at_token_limit,
        },
        **backend.template_fingerprint,
    }
    if args.adapter:
        with (args.adapter / "adapter_model.safetensors").open("rb") as stream:
            identity["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        identity["adapter_config_sha256"] = db.sha256((args.adapter / "adapter_config.json").read_bytes())
    return replies, identity


def _replay(path: Path, trusted_sha: str, inputs: dict, tasks: list[db.Task], *, protocol: int, mode: str):
    raw = path.with_name("metrics.json").read_bytes()
    if db.sha256(raw) != trusted_sha.lower():
        raise ValueError("source metrics SHA-256 mismatch")
    source = db.strict_json(raw)
    reply_bytes = path.read_bytes()
    if (not isinstance(source, dict) or source.get("inputs") != inputs
            or source.get("protocol") != protocol or source.get("smoke_version") != SMOKE_VERSION
            or (mode != db.DEFAULT_MODE and source.get("protocol_mode") != mode)
            or source.get("replies_sha256") != db.sha256(reply_bytes)
            or not isinstance(source.get("commit"), str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", source["commit"])):
        raise ValueError("source receipt does not match pinned inputs, protocol, or replies")

    method = source.get("method")
    k = source.get("k")
    identity = source.get("model_identity")
    expected_fixture_k = 1 if mode == "direct" else 4
    if method not in (GOLD, FIXTURE, LOCAL) or type(k) is not int or not 1 <= k <= 32:
        raise ValueError("unknown source method or invalid K")
    if method == LOCAL:
        if (not isinstance(identity, dict) or not isinstance(identity.get("model"), str)
                or not identity["model"] or not isinstance(identity.get("generation"), dict)):
            raise ValueError("saved model replies require source model and generation identity")
    elif (identity is not None or (method == FIXTURE and (inputs["split"] != "synthetic" or k != expected_fixture_k))
          or (method == GOLD and (inputs["split"] != "hard" or k != 1))):
        raise ValueError("source self-test method does not match the input or K")

    expected = {task.id: _prompt_sha(task) for task in tasks}
    replies = {}
    for line in reply_bytes.splitlines():
        row = db.strict_json(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("saved reply requires a task ID")
        task_id = row["id"]
        if (set(row) != {"id", "prompt_sha256", "candidates"}
                or task_id in replies or task_id not in expected or row["prompt_sha256"] != expected[task_id]):
            raise ValueError("saved reply does not match a unique pinned task prompt")
        replies[task_id] = row["candidates"]
    if set(replies) != set(expected):
        raise ValueError("saved replies must match the exact task population")
    oracle = {GOLD: db.label_self_test_replies, FIXTURE: db.fixture_replies}.get(method)
    if oracle and any(replies[task.id] != oracle(task) for task in tasks):
        raise ValueError("self-test replies differ from the pinned adapter")
    return source, replies


def _evaluate(args, rows, inputs):
    eval_mode = getattr(args, "mode", db.DEFAULT_MODE)
    protocol = db.PROTOCOL_BY_MODE[eval_mode]
    tasks = db.tasks_for(rows, mode=eval_mode)
    source = identity = None
    replay = {}
    if args.replay:
        source, replies = _replay(args.replay, args.expect_source_metrics_sha256, inputs, tasks,
                                  protocol=protocol, mode=eval_mode)
        method, k, identity = source["method"], source["k"], source.get("model_identity")
        replay = {"replay": {"source_commit": source["commit"],
                             "source_metrics_sha256": args.expect_source_metrics_sha256.lower(),
                             "source_replies_sha256": source["replies_sha256"]}}
    elif args.model:
        method, k = LOCAL, args.k
        with deadline(args.timeout_seconds, TimeoutError("local inference exceeded its wall-clock limit")):
            replies, identity = _live(args, tasks)
    elif args.fixture:
        method, k = FIXTURE, (1 if eval_mode == "direct" else 4)
        replies = {task.id: db.fixture_replies(task) for task in tasks}
    else:
        method, k = GOLD, 1
        replies = {task.id: db.label_self_test_replies(task) for task in tasks}

    scores, predictions, checks = db.score(tasks, replies, k, label_self_test=method == GOLD)
    reply_bytes = _jsonl({"id": task.id, "prompt_sha256": _prompt_sha(task), "candidates": replies[task.id]}
                         for task in tasks)
    prediction_bytes = _jsonl(predictions)
    if source and (any(db.json_text(scores[key]) != db.json_text(source.get(key)) for key in SCORE_KEYS)
                   or db.sha256(prediction_bytes) != source.get("predictions_sha256")
                   or db.json_text(checks) != db.json_text(source.get("c1_selection"))):
        raise ValueError("recomputed results differ from the trusted source metrics")
    if method != LOCAL and (scores["pass_at_1"]["accuracy"] != 1.0
                            or (scores["c1_checked_pass_at_k"] is not None
                                and scores["c1_checked_pass_at_k"]["accuracy"] != 1.0)):
        raise ValueError("gold or fixture self-test failed")
    mode_field = {"protocol_mode": eval_mode} if eval_mode != db.DEFAULT_MODE else {}
    return {
        **scores, **replay, **mode_field, "method": method, "k": k, "commit": _commit(),
        "protocol": protocol, "smoke_version": SMOKE_VERSION, "inputs": inputs,
        "model_identity": identity, "replies_sha256": db.sha256(reply_bytes),
        "predictions_sha256": db.sha256(prediction_bytes), "c1_selection": checks,
    }, reply_bytes, prediction_bytes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gold", action="store_true", help="Run the CPU scorer self-test")
    mode.add_argument("--replay", type=Path, help="Rescore a producer's replies.jsonl")
    mode.add_argument("--model", help="Staged local checkpoint directory or cached Hub model")
    mode.add_argument("--audit-training", type=Path, nargs="+", metavar="JSONL",
                      help="Audit training prompts and targets against eval text and write overlap.json")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--fixture", action="store_true", help="Use the pinned synthetic input")
    inputs.add_argument("--snapshot", type=Path, default=db.default_snapshot(), help="Pinned dataset snapshot path")
    parser.add_argument("--out", required=True, type=Path, help="New directory for receipts")
    parser.add_argument("--mode", choices=db.MODES, default=db.DEFAULT_MODE,
                        help="Evaluation protocol: compile-once (1), case-compile (2), or direct (3)")
    parser.add_argument("--expect-source-metrics-sha256")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--expect-template-sha")
    parser.add_argument("--k", type=int, help="One greedy candidate plus K-1 sampled candidates for compile tasks")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for candidates after the first")
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE, help="Local prompts per batch (1..64)")
    add_max_new_tokens_argument(parser)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args(argv)
    try:
        if not any((args.fixture, args.gold, args.replay, args.model, args.audit_training)):
            raise ValueError("select --fixture, --gold, --replay, --model, or --audit-training")
        if bool(args.replay) != bool(args.expect_source_metrics_sha256):
            raise ValueError("--replay requires --expect-source-metrics-sha256, and vice versa")
        if (args.k is not None or args.adapter or args.expect_template_sha) and not args.model:
            raise ValueError("--k, --adapter and --expect-template-sha require --model")
        args.k = 1 if args.k is None else args.k
        if args.mode == "direct" and args.k > 1:
            raise ValueError("--k > 1 is only valid for compile modes")
        if (not 1 <= args.k <= 32 or not 1 <= args.batch_size <= 64
                or not math.isfinite(args.temperature) or args.temperature <= 0
                or not 0 <= args.seed <= (2 ** 32 - 1) - 320000 or args.timeout_seconds <= 0):
            raise ValueError("invalid K, batch_size, sampling temperature, seed, or timeout")
        if args.out.exists():
            raise ValueError("--out must be a new directory")

        rows, identity = db.load_fixture() if args.fixture else db.load_hard(args.snapshot)
        if args.audit_training:
            from experiments.e1b.overlap import audit_deonticbench

            files = audit_deonticbench(rows, args.audit_training)
            count = sum(len(item["conflicts"]) for item in files)
            args.out.mkdir(parents=True)
            stats = {"inputs": identity, "commit": _commit(), "files": files, "conflict_rows": count}
            (args.out / "overlap.json").write_text(db.json_text(stats) + "\n", encoding="utf-8")
            print(db.json_text({"conflict_rows": count, "files": len(files)}))
            return int(count > 0)

        metrics, replies, predictions = _evaluate(args, rows, identity)
        args.out.mkdir(parents=True)
        (args.out / "replies.jsonl").write_bytes(replies)
        (args.out / "predictions.jsonl").write_bytes(predictions)
        (args.out / "metrics.json").write_text(db.json_text(metrics) + "\n", encoding="utf-8")
        print(db.json_text({key: metrics[key] for key in ("method", *SCORE_KEYS)}))
        return 0
    except (ValueError, OSError, ImportError) as error:
        print(f"DeonticBench: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
