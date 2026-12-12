"""Offline zero-shot evaluation on a four-task pinned LegalBench slice (report only).

Tasks: sara_entailment, insurance_policy_interpretation, privacy_policy_entailment and
opp115_policy_change (test splits). Prompts reuse each upstream task's instruction and item template
without few-shot examples. Replies are parsed deterministically (the first line must start with exactly
one allowed label). Reports accuracy per task, micro accuracy overall and the mean per-task accuracy.
Use --fixture for the synthetic CPU self-test and --gold for the label round trip on the pinned test
sets. Replay requires the producer's independently recorded metrics.json digest. Runs fully offline from
the SHA-256 pinned local directory (POLICYFORGE_REPORT_BENCHMARKS or data/heldout/report-benchmarks).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval import ext_run, legalbench as lb  # noqa: E402
from policyforge.eval._deadline import deadline  # noqa: E402
from policyforge.eval.backends import LOCAL_BATCH_SIZE, _offline_environment, add_max_new_tokens_argument  # noqa: E402
from policyforge.eval.deonticbench import json_text, sha256, strict_json  # noqa: E402
from policyforge.eval.report_benchmarks import asset_root, collect_anchors, load_assets  # noqa: E402

PROTOCOL = 1
GOLD = "gold_label_roundtrip_self_test"
FIXTURE = "synthetic_fixture_self_test"
LOCAL = "local_checkpoint"
SCORE_KEYS = ("overall", "by_task", "task_count")


def _prompt_sha(task: lb.Task) -> str:
    return sha256(task.prompt.encode())


def _live(args, tasks):
    backend = ext_run.load_backend(args)
    replies = {}
    for offset in range(0, len(tasks), args.batch_size):
        batch = tasks[offset:offset + args.batch_size]
        for task, reply in zip(batch, backend.generate([t.prompt for t in batch]), strict=True):
            replies[task.id] = [reply]
    return replies, ext_run.model_identity(args, backend, None)


def _replay(path: Path, trusted_sha: str, inputs: dict, tasks: list[lb.Task]):
    raw = path.with_name("metrics.json").read_bytes()
    if sha256(raw) != trusted_sha.lower():
        raise ValueError("source metrics SHA-256 mismatch")
    source = strict_json(raw)
    reply_bytes = path.read_bytes()
    if (not isinstance(source, dict) or source.get("inputs") != inputs or source.get("protocol") != PROTOCOL
            or source.get("replies_sha256") != sha256(reply_bytes)
            or not isinstance(source.get("commit"), str) or not ext_run.COMMIT.fullmatch(source["commit"])):
        raise ValueError("source receipt does not match pinned inputs, protocol, or replies")
    method, identity = source.get("method"), source.get("model_identity")
    if method not in (GOLD, FIXTURE, LOCAL):
        raise ValueError("unknown source method")
    if method == LOCAL:
        if (not isinstance(identity, dict) or not isinstance(identity.get("model"), str)
                or not identity["model"] or not isinstance(identity.get("generation"), dict)):
            raise ValueError("saved model replies require source model and generation identity")
    elif identity is not None or (method == FIXTURE) != (inputs["split"] == "synthetic"):
        raise ValueError("source self-test method does not match the input")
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
    if method in (GOLD, FIXTURE) and replies != lb.gold_replies(tasks):
        raise ValueError("self-test replies differ from the pinned labels")
    return source, replies


def _evaluate(args, tasks, inputs):
    source = identity = None
    replay = {}
    if args.replay:
        source, replies = _replay(args.replay, args.expect_source_metrics_sha256, inputs, tasks)
        method, identity = source["method"], source.get("model_identity")
        replay = {"replay": {"source_commit": source["commit"],
                             "source_metrics_sha256": args.expect_source_metrics_sha256.lower(),
                             "source_replies_sha256": source["replies_sha256"]}}
    elif args.model:
        method = LOCAL
        with deadline(args.timeout_seconds, TimeoutError("local inference exceeded its wall-clock limit")):
            replies, identity = _live(args, tasks)
    else:
        method = FIXTURE if args.fixture else GOLD
        replies = lb.gold_replies(tasks)
    scores, predictions = lb.score(tasks, replies)
    reply_bytes = ext_run.jsonl({"id": t.id, "prompt_sha256": _prompt_sha(t), "candidates": replies[t.id]}
                                for t in tasks)
    prediction_bytes = ext_run.jsonl(predictions)
    if source and (any(json_text(scores[key]) != json_text(source.get(key)) for key in SCORE_KEYS)
                   or sha256(prediction_bytes) != source.get("predictions_sha256")):
        raise ValueError("recomputed results differ from the trusted source metrics")
    if method != LOCAL and scores["overall"]["accuracy"] != 1.0:
        raise ValueError("gold or fixture self-test failed")
    return {
        **scores, **replay, "method": method, "commit": ext_run.commit(), "protocol": PROTOCOL, "inputs": inputs,
        "model_identity": identity, "replies_sha256": sha256(reply_bytes),
        "predictions_sha256": sha256(prediction_bytes),
    }, reply_bytes, prediction_bytes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gold", action="store_true", help="Run the label round-trip scorer self-test")
    mode.add_argument("--replay", type=Path, help="Rescore a producer's replies.jsonl")
    mode.add_argument("--model", help="Staged local checkpoint directory or cached Hub model")
    mode.add_argument("--audit-training", type=Path, nargs="+", metavar="JSONL",
                      help="Audit training JSONL files against the pinned LegalBench anchors")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--fixture", action="store_true", help="Use the pinned synthetic input")
    inputs.add_argument("--assets", type=Path, default=asset_root(ROOT), help="Pinned report-benchmarks directory")
    parser.add_argument("--out", required=True, type=Path, help="New directory for receipts")
    parser.add_argument("--limit-per-task", type=int, help="Deterministic hash-ranked subsample of each test split")
    parser.add_argument("--expect-source-metrics-sha256")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--engine", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--expect-template-sha")
    parser.add_argument("--seed", type=int, default=303, help="Recorded in the receipt; decoding is greedy")
    parser.add_argument("--batch-size", type=int, default=LOCAL_BATCH_SIZE, help="Local prompts per batch (1..64)")
    add_max_new_tokens_argument(parser)
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    args = parser.parse_args(argv)
    args.temperature = 0.7  # never used: one greedy reply per item
    try:
        _offline_environment()
        if not any((args.fixture, args.gold, args.replay, args.model, args.audit_training)):
            raise ValueError("select --fixture, --gold, --replay, --model, or --audit-training")
        ext_run.check_common(args)
        if args.limit_per_task is not None and args.limit_per_task < 1:
            raise ValueError("--limit-per-task must be positive")

        if args.audit_training:
            from experiments.e1b.overlap import audit

            files, pin = load_assets(args.assets, "legalbench/")
            anchors = {n: t for n, t in collect_anchors(load_assets(args.assets)[0]).items()
                       if n.startswith("legalbench/")}
            reports = [ext_run.audit_training_file(path, anchors, audit) for path in args.audit_training]
            count = sum(len(r["conflicts"]) + len(r["benchmark_identifier_rows"]) for r in reports)
            args.out.mkdir(parents=True)
            (args.out / "overlap.json").write_text(json_text(
                {"inputs": {"split": "test", **pin}, "commit": ext_run.commit(), "files": reports,
                 "conflict_rows": count}) + "\n", encoding="utf-8")
            print(json_text({"conflict_rows": count, "files": len(reports)}))
            return int(count > 0)

        tasks, identity = lb.load_fixture() if args.fixture else lb.load_slice(args.assets, args.limit_per_task)
        metrics, replies, predictions = _evaluate(args, tasks, identity)
        args.out.mkdir(parents=True)
        (args.out / "replies.jsonl").write_bytes(replies)
        (args.out / "predictions.jsonl").write_bytes(predictions)
        (args.out / "metrics.json").write_text(json_text(metrics) + "\n", encoding="utf-8")
        print(json_text({"method": metrics["method"], "accuracy": metrics["overall"]["accuracy"],
                         "by_task": {t: m["accuracy"] for t, m in metrics["by_task"].items()}}))
        return 0
    except (ValueError, OSError, ImportError) as error:
        print(f"LegalBench: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
