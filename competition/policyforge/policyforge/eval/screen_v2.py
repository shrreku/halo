"""Load the sealed handwritten screen for evaluation."""

import hashlib
import json
from pathlib import Path

from policyforge.world.types import SCREEN_V2_SPLIT, Amendment

from .b1 import prepare_amendment

SCREEN_V2_ROOT = Path(__file__).resolve().parents[2] / "fixtures" / SCREEN_V2_SPLIT
# The only files eval needs; remote eval images and job bundles ship exactly these.
SEALED_FILES = ("amendments.jsonl", "amendments.manifest.json", "amendments.sha256")
SEALED_PATHS = tuple(f"fixtures/{SCREEN_V2_SPLIT}/{name}" for name in SEALED_FILES)


def load_screen_v2(root: Path = SCREEN_V2_ROOT):
    data = (root / "amendments.jsonl").read_bytes()
    manifest = json.loads((root / "amendments.manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(data).hexdigest()
    if (digest != manifest.get("sha256") or
            (root / "amendments.sha256").read_text(encoding="ascii").strip() != f"{digest}  amendments.jsonl"):
        raise ValueError("screen-v2 fixture SHA-256 mismatch")

    amendments = [Amendment.from_dict(json.loads(line)) for line in data.splitlines()]
    if (manifest.get("split") != SCREEN_V2_SPLIT or len(amendments) != 24
            or len({row.id for row in amendments}) != len(amendments)
            or any(row.split != SCREEN_V2_SPLIT or len(row.pairs) < 8 for row in amendments)):
        raise ValueError("expected 24 unique screen-v2 amendments with at least eight pairs each")
    return [prepare_amendment(amendment) for amendment in amendments], digest
