"""CLI for PolicyForge's Immutable Candidate Registry (register, transition, verify, render, list)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval import registry as reg  # noqa: E402


def _parse_receipts(items: list[str] | None) -> dict[str, Path]:
    receipts: dict[str, Path] = {}
    for raw in items or ():
        name, sep, path_str = raw.partition("=")
        if not sep or not name.strip() or not path_str.strip():
            raise ValueError(f"--receipt expects NAME=PATH, got {raw!r}")
        if name in receipts:
            raise ValueError(f"duplicate receipt name: {name!r}")
        receipts[name.strip()] = Path(path_str.strip())
    return receipts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_reg = sub.add_parser("register", help="Append a new immutable candidate record")
    p_reg.add_argument("--registry", type=Path, required=True)
    p_reg.add_argument("--track", required=True)
    p_reg.add_argument("--candidate-id", required=True)
    p_reg.add_argument("--parent-sha", required=True)
    p_reg.add_argument("--train-seed", type=int, required=True)
    p_reg.add_argument("--recipe-path", required=True)
    p_reg.add_argument("--data-sha256", required=True)
    p_reg.add_argument("--weights-sha256", required=True)
    p_reg.add_argument("--hf-repo", default="")
    p_reg.add_argument("--hf-revision", default="")
    p_reg.add_argument("--engine", choices=("vllm", "transformers"), required=True)
    p_reg.add_argument("--batch-size", type=int, required=True)
    p_reg.add_argument("--max-new-tokens", type=int, required=True)
    p_reg.add_argument("--prompt-mode", required=True)
    p_reg.add_argument("--receipt", action="append", default=[], metavar="NAME=PATH")
    p_reg.add_argument("--approval-state", choices=reg.APPROVAL_STATES, default="draft")

    p_tr = sub.add_parser("transition", help="Append an immutable state-transition record")
    p_tr.add_argument("--registry", type=Path, required=True)
    p_tr.add_argument("--candidate-id", required=True)
    p_tr.add_argument("--state", choices=reg.APPROVAL_STATES, required=True)
    p_tr.add_argument("--reason", default="")
    p_tr.add_argument("--hf-repo", default=None)
    p_tr.add_argument("--hf-revision", default=None)
    p_tr.add_argument("--receipt", action="append", default=[], metavar="NAME=PATH")

    p_ver = sub.add_parser("verify", help="Verify hash chain and all referenced eval receipts on disk")
    p_ver.add_argument("--registry", type=Path, required=True)

    p_ren = sub.add_parser("render", help="Render deterministic Markdown scoreboard from verified records")
    p_ren.add_argument("--registry", type=Path, required=True)
    p_ren.add_argument("--track", default=None)
    p_ren.add_argument("--state", action="append", choices=reg.APPROVAL_STATES, default=None)
    p_ren.add_argument("--title", default=None)
    p_ren.add_argument("--out", type=Path, default=None)

    p_ls = sub.add_parser("list", help="Print JSON summary of registered candidates")
    p_ls.add_argument("--registry", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "register":
            rec = reg.register_candidate(
                args.registry,
                track=args.track,
                candidate_id=args.candidate_id,
                parent_sha=args.parent_sha,
                train_seed=args.train_seed,
                recipe_path=args.recipe_path,
                data_sha256=args.data_sha256,
                weights_sha256=args.weights_sha256,
                hf_repo=args.hf_repo,
                hf_revision=args.hf_revision,
                engine=args.engine,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                prompt_mode=args.prompt_mode,
                eval_receipts=_parse_receipts(args.receipt),
                approval_state=args.approval_state,
            )
            print(json.dumps({"candidate_id": rec.candidate_id, "record_sha256": rec.record_sha256}))
        elif args.command == "transition":
            rec = reg.transition_state(
                args.registry,
                args.candidate_id,
                args.state,
                reason=args.reason,
                extra_receipts=_parse_receipts(args.receipt),
                hf_repo=args.hf_repo,
                hf_revision=args.hf_revision,
            )
            print(
                json.dumps(
                    {
                        "candidate_id": rec.candidate_id,
                        "approval_state": rec.approval_state,
                        "record_sha256": rec.record_sha256,
                    }
                )
            )
        elif args.command == "verify":
            report = reg.verify_registry(args.registry)
            print(json.dumps(report, sort_keys=True))
        elif args.command == "render":
            candidates = reg.load_registry(args.registry)
            md = reg.render_markdown(
                candidates.values(), track=args.track, states=args.state, title=args.title
            )
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(md, encoding="utf-8")
            else:
                print(md, end="")
        elif args.command == "list":
            candidates = reg.load_registry(args.registry)
            summary = [
                {
                    "track": r.track,
                    "candidate_id": r.candidate_id,
                    "approval_state": r.approval_state,
                    "train_seed": r.train_seed,
                    "record_sha256": r.record_sha256,
                }
                for _, r in sorted(candidates.items())
            ]
            print(json.dumps(summary, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        print(f"candidate_registry: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
