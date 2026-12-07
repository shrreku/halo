"""Write amendment JSONL. Held-out output requires opt-in and stays under the repository data/heldout directory."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .generator import GENERATOR_SPLITS, STYLES, generate


def _output_path(split: str, path: Path) -> Path:
    heldout = Path(__file__).resolve().parents[2] / "data" / "heldout"
    path = path.absolute()
    resolved = path.resolve()
    if split == "heldout":
        if (heldout.resolve() != heldout or not path.is_relative_to(heldout)
                or not resolved.is_relative_to(heldout) or resolved == heldout):
            raise ValueError("heldout output must be a file inside data/heldout/")
    elif path.is_relative_to(heldout) or resolved.is_relative_to(heldout.resolve()):
        raise ValueError("data/heldout/ is reserved for the heldout split")
    return resolved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=(*GENERATOR_SPLITS, "dev-hard"))
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-heldout", action="store_true")
    parser.add_argument("--style", choices=STYLES, default="natural",
                        help="natural operator prose (default) or the controlled-English templates")
    args = parser.parse_args(argv)
    if args.split == "heldout" and not args.allow_heldout:
        parser.error("heldout generation requires --allow-heldout")
    try:
        out = _output_path(args.split, args.out)
        if args.n < 0:
            raise ValueError("n must be nonnegative")
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    out.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as handle:
            temp = Path(handle.name)
            for row in generate(args.split, args.n, args.seed, allow_heldout=args.allow_heldout,
                                style=args.style):
                handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
        temp.replace(out)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
