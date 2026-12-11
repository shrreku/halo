"""Offline compile-once evaluation on pinned RuleArena airline and tax problems (report only).

The model compiles each domain's rulebook into a program once; C1 executes that program on every
problem of the domain (100 each at complexity 0, 1 and 2). Reports Pass@1 (first greedy program) and
C1-Checked Pass@K (first program that passes the public smoke probes, K candidates). Use --fixture
for the synthetic CPU self-test and --gold for the oracle label check on the pinned problems.
Replay requires the producer's independently recorded metrics.json digest. Runs fully offline: assets
are read from the SHA-256 pinned local directory (POLICYFORGE_REPORT_BENCHMARKS or
data/heldout/report-benchmarks) and no network or API key is used.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval import ext_run, rulearena as ra  # noqa: E402
from policyforge.eval._deadline import deadline  # noqa: E402
from policyforge.eval.backends import LOCAL_BATCH_SIZE, _offline_environment, add_max_new_tokens_argument  # noqa: E402
from policyforge.eval.c1_passk import SMOKE_VERSION  # noqa: E402
from policyforge.eval.deonticbench import json_text, sha256, strict_json  # noqa: E402
from policyforge.eval.report_benchmarks import asset_root, collect_anchors, load_assets  # noqa: E402

PROTOCOL = 1
GOLD = "oracle_label_self_test"
FIXTURE = "synthetic_fixture_self_test"
LOCAL = "local_checkpoint"
SCORE_KEYS = ("pass_at_1", "c1_checked_pass_at_k", "task_count")


def _prompt_sha(task: ra.Task) -> str:
    return sha256(task.prompt.encode())


def _live(args, tasks):
    backend = ext_run.load_backend(args)
    replies = {task.id: [] for task in tasks}
    for candidate in range(args.k):
        for offset in range(0, len(tasks), args.batch_size):
            batch = tasks[offset:offset + args.batch_size]
            options = {} if candidate == 0 else {
                "temperature": args.temperature, "seed": args.seed + candidate * 10000 + offset}
            for task, reply in zip(batch, backend.generate([t.prompt for t in batch], **options), strict=True):
                replies[task.id].append(reply)
    return replies, ext_run.model_identity(args, backend, args.temperature if args.k > 1 else None)


def _replay(path: Path, trusted_sha: str, inputs: dict, tasks: list[ra.Task]):
    raw = path.with_name("metrics.json").read_bytes()
    if sha256(raw) != trusted_sha.lower():
        raise ValueError("source metrics SHA-256 mismatch")
    source = strict_json(raw)
    reply_bytes = path.read_bytes()
    if (not isinstance(source, dict) or source.get("inputs") != inputs
            or source.get("protocol") != PROTOCOL or source.get("smoke_version") != SMOKE_VERSION
            or source.get("replies_sha256") != sha256(reply_bytes)
            or not isinstance(source.get("commit"), str) or not ext_run.COMMIT.fullmatch(source["commit"])):
        raise ValueError("source receipt does not match pinned inputs, protocol, or replies")
    method, k, identity = source.get("method"), source.get("k"), source.get("model_identity")
    if method not in (FIXTURE, LOCAL) or type(k) is not int or not 1 <= k <= 32:
        raise ValueError("unknown source method or invalid K")
    if method == LOCAL:
        if (not isinstance(identity, dict) or not isinstance(identity.get("model"), str)
                or not identity["model"] or not isinstance(identity.get("generation"), dict)):
            raise ValueError("saved model replies require source model and generation identity")
    elif identity is not None or inputs["split"] != "synthetic" or k != 4:
        raise ValueError("source self-test method does not match the input or K")
    expected = {task.id: _prompt_sha(task) for task in tasks}
    replies = {}
    for line in reply_bytes.splitlines():
        row = strict_json(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("saved reply requires a task ID")
        if (set(row) != {"id", "prompt_sha256", "candidates"} or row["id"] in replies
                or row["id"] not in expected or row["prompt_sha256"] != expected[row["id"]]):
            raise ValueError("saved reply does not match a unique pinned task prompt")
        replies[row["id"]] = row["candidates"]
    if set(replies) != set(expected):
        raise ValueError("saved replies must match the exact task population")
    if method == FIXTURE and any(replies[task.id] != ra.fixture_replies(task) for task in tasks):
        raise ValueError("self-test replies differ from the pinned adapter")
    return source, replies


def _evaluate(args, data, inputs):
    tasks = ra.tasks_for(data)
    source = identity = None
    replay = {}
    if args.replay:
        source, replies = _replay(args.replay, args.expect_source_metrics_sha256, inputs, tasks)
        method, k, identity = source["method"], source["k"], source.get("model_identity")
        replay = {"replay": {"source_commit": source["commit"],
                             "source_metrics_sha256": args.expect_source_metrics_sha256.lower(),
                             "source_replies_sha256": source["replies_sha256"]}}
    elif args.model:
        method, k = LOCAL, args.k
        with deadline(args.timeout_seconds, TimeoutError("local inference exceeded its wall-clock limit")):
            replies, identity = _live(args, tasks)
    else:
        method, k = FIXTURE, 4
        replies = {task.id: ra.fixture_replies(task) for task in tasks}
    scores, predictions, checks = ra.score(tasks, replies, k)
    reply_bytes = ext_run.jsonl({"id": t.id, "prompt_sha256": _prompt_sha(t), "candidates": replies[t.id]}
                                for t in tasks)
    prediction_bytes = ext_run.jsonl(predictions)
    if source and (any(json_text(scores[key]) != json_text(source.get(key)) for key in SCORE_KEYS)
                   or sha256(prediction_bytes) != source.get("predictions_sha256")
                   or json_text(checks) != json_text(source.get("c1_selection"))):
        raise ValueError("recomputed results differ from the trusted source metrics")
    if method == FIXTURE and (scores["pass_at_1"]["accuracy"] != 1.0
                              or scores["c1_checked_pass_at_k"]["accuracy"] != 1.0):
        raise ValueError("fixture self-test failed")
    return {
        **scores, **replay, "method": method, "k": k, "commit": ext_run.commit(), "protocol": PROTOCOL,
        "smoke_version": SMOKE_VERSION, "inputs": inputs, "model_identity": identity,
        "replies_sha256": sha256(reply_bytes), "predictions_sha256": sha256(prediction_bytes),
        "c1_selection": checks,
    }, reply_bytes, prediction_bytes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gold", action="store_true", help="Verify pinned assets and oracle labels (no inference)")
    mode.add_argument("--replay", type=Path, help="Rescore a producer's replies.jsonl")
    mode.add_argument("--model", help="Staged local checkpoint directory or cached Hub model")
    mode.add_argument("--audit-training", type=Path, nargs="+", metavar="JSONL",
                      help="Audit training JSONL files against the pinned RuleArena anchors")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--fixture", action="store_true", help="Use the pinned synthetic input")
    inputs.add_argument("--assets", type=Path, default=asset_root(ROOT), help="Pinned report-benchmarks directory")
    parser.add_argument("--out", required=True, type=Path, help="New directory for receipts")
    parser.add_argument("--expect-source-metrics-sha256")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--expect-template-sha")
    parser.add_argument("--k", type=int, help="One greedy program plus K-1 sampled programs per domain (default 4)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for candidates after the first")
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE, help="Local prompts per batch (1..64)")
    add_max_new_tokens_argument(parser)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args(argv)
    try:
        _offline_environment()
        if not any((args.fixture, args.gold, args.replay, args.model, args.audit_training)):
            raise ValueError("select --fixture, --gold, --replay, --model, or --audit-training")
        ext_run.check_common(args)
        if not 1 <= (args.k or 4) <= 32:
            raise ValueError("invalid K, batch_size, sampling temperature, seed, or timeout")
        args.k = 4 if args.k is None else args.k

        if args.audit_training:
            from experiments.e1b.overlap import audit

            files, pin = load_assets(args.assets, "rulearena/")
            anchors = {n: t for n, t in collect_anchors(load_assets(args.assets)[0]).items()
                       if n.startswith("rulearena/")}
            reports = [ext_run.audit_training_file(path, anchors, audit) for path in args.audit_training]
            count = sum(len(r["conflicts"]) + len(r["benchmark_identifier_rows"]) for r in reports)
            args.out.mkdir(parents=True)
            (args.out / "overlap.json").write_text(json_text(
                {"inputs": {"split": "real", **pin}, "commit": ext_run.commit(), "files": reports,
                 "conflict_rows": count}) + "\n", encoding="utf-8")
            print(json_text({"conflict_rows": count, "files": len(reports)}))
            return int(count > 0)

        data, identity = ra.load_fixture() if args.fixture else ra.load_problems(args.assets)
        if args.gold:
            summary = ra.gold_self_test(data)
            args.out.mkdir(parents=True)
            (args.out / "metrics.json").write_text(json_text(
                {"method": GOLD, "protocol": PROTOCOL, "inputs": identity, "commit": ext_run.commit(), **summary})
                + "\n", encoding="utf-8")
            print(json_text({"method": GOLD, **summary}))
            return 0
        metrics, replies, predictions = _evaluate(args, data, identity)
        args.out.mkdir(parents=True)
        (args.out / "replies.jsonl").write_bytes(replies)
        (args.out / "predictions.jsonl").write_bytes(predictions)
        (args.out / "metrics.json").write_text(json_text(metrics) + "\n", encoding="utf-8")
        checked = metrics["c1_checked_pass_at_k"]
        print(json_text({"method": metrics["method"], "k": metrics["k"],
                         "pass_at_1": metrics["pass_at_1"]["accuracy"],
                         "c1_checked_pass_at_k": checked["accuracy"] if checked else None}))
        return 0
    except (ValueError, OSError, ImportError) as error:
        print(f"RuleArena: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
