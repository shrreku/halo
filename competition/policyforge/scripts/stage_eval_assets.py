"""Fetch public B6 source files anonymously and freeze an offline dev or final slice.

The staging environment needs huggingface_hub and pyarrow. The evaluator only
reads the resulting JSONL and manifest and needs neither for B6.
The IFEval subset uses rows whose instructions all have local checkers. If a
bucket has fewer eligible rows than requested, its full eligible subset is
staged and the actual and requested sizes are printed and recorded.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policyforge.eval.b6 import DEFAULT_COUNTS, SOURCES, asset_dir, stage_slices


def _fetch_sources() -> tuple[dict, dict]:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table

    rows, hashes = {}, {}
    for name, (repo, revision, filename) in SOURCES.items():
        path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision, token=False))
        with path.open("rb") as source:
            hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
        if path.suffix == ".parquet":
            columns = (["question", "answer"] if name == "gsm8k"
                       else ["question_id", "question", "options", "answer"])
            rows[name] = read_table(path, columns=columns).to_pylist()
        else:
            rows[name] = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    return rows, hashes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument("--allow-heldout", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--count", nargs=2, action="append", default=[], metavar=("BENCHMARK", "N"),
                        help="override a benchmark size (repeatable): " + ", ".join(
                            f"{name}={count}" for name, count in DEFAULT_COUNTS.items()))
    args = parser.parse_args(argv)
    counts = {}
    for name, count in args.count:
        if name not in DEFAULT_COUNTS or name in counts:
            parser.error(f"--count expects a unique benchmark from {', '.join(DEFAULT_COUNTS)}")
        try:
            counts[name] = int(count)
        except ValueError:
            parser.error("--count sizes must be positive integers")
        if counts[name] <= 0:
            parser.error("--count sizes must be positive integers")
    if args.split == "final" and not args.allow_heldout:
        parser.error("--split final requires --allow-heldout")
    out = asset_dir(args.data_root, args.split)
    if out.exists():
        parser.error(f"slice already staged at {out}")
    try:
        rows, hashes = _fetch_sources()
        manifest = stage_slices(out, args.split, rows, counts=counts, source_hashes=hashes)
    except (OSError, ValueError, ImportError, KeyError, TypeError) as error:
        parser.error(str(error))
    ifeval = manifest["slices"]["ifeval"]
    eligible = " ".join(f"{split}={count}" for split, count in ifeval["eligible_counts"].items())
    print(f"IFEval eligible rows {eligible}; staged {ifeval['count']}/{ifeval['requested_count']} for {args.split}")
    print(out)


if __name__ == "__main__":
    main()
