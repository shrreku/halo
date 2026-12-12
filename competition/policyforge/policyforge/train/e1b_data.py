"""Build a code-only E1 corpus from the execution-verified training snapshot."""

import argparse
import hashlib
import json
from pathlib import Path

from policyforge.eval.compile import extract_program
from policyforge.train.sft_data import _length_stats, _write

VERIFIED_GENERATORS = ["policyforge.world.generator", "policyforge.train.sft_data"]
BUILDER = "policyforge.train.e1b_data"


def compact_dataset(source: Path, out: Path) -> dict:
    """Preserve every original prompt and extracted program, in their original order."""
    source_manifest = source.with_suffix(".manifest.json")
    out_manifest = out.with_suffix(".manifest.json")
    paths = {path.resolve() for path in (source, source_manifest, out, out_manifest)}
    if len(paths) != 4 or out.exists() or out_manifest.exists():
        raise ValueError("expected a new output JSONL and manifest distinct from the verified source")
    if any("heldout" in path.parts for path in paths):
        raise ValueError("heldout data is reserved")

    original = source.read_bytes()
    provenance = json.loads(source_manifest.read_text())
    if (provenance.get("split") != "train"
            or provenance.get("generated_with") != VERIFIED_GENERATORS
            or provenance.get("rejects") != 0
            or provenance.get("sha256") != hashlib.sha256(original).hexdigest()):
        raise ValueError("expected a checksum-matched, verified E1 train dataset")

    rows = []
    for line_number, line in enumerate(original.splitlines(), 1):
        user, assistant = json.loads(line)["prompt"]
        if user["role"] != "user" or assistant["role"] != "assistant":
            raise ValueError(f"invalid E1 roles at row {line_number}")
        program = extract_program(assistant["content"])
        if program is None:
            raise ValueError(f"missing verified program at row {line_number}")
        rows.append({"prompt": [user, {"role": "assistant", "content": f"```python\n{program}\n```"}]})
    if not rows or len(rows) != provenance.get("examples"):
        raise ValueError("E1 row count does not match the verified manifest")

    return _write_dataset(out, rows, {
        **provenance,
        "target_style": "code_only",
        "generated_with": [*VERIFIED_GENERATORS, BUILDER],
        "source_sha256": provenance["sha256"],
    })


def _write_dataset(out: Path, rows: list[dict], metadata: dict) -> dict:
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    manifest = {
        **metadata,
        "examples": len(rows),
        "sha256": hashlib.sha256(data).hexdigest(),
        "token_lengths": _length_stats(rows),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, data)
    _write(out.with_suffix(".manifest.json"), (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compact_dataset(args.source, args.out), sort_keys=True))


if __name__ == "__main__":
    main()
