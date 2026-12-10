"""Build E1 Halo SFT conversations from verified canonical programs.

--n counts amendments before verification and exact-prompt deduplication.
The world generator shuffles balanced family/edit-kind sweeps. The manifest
counts written rows by their first verified occurrence in those sweeps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules.sandbox import run_rule
from policyforge.world.families import Family
from policyforge.world.generator import VERSION, generate_scenarios
from policyforge.world.natural import Context, RENDERERS, NaturalRenderer
from policyforge.world.tree import Case, RuleTree
from policyforge.world.types import SCREEN_V2_SPLIT, TRAINABLE_SPLITS, PolicyVersion, check_training_split
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
TOKENIZER_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def _target(version: PolicyVersion, tree: RuleTree, family: Family, renderer: NaturalRenderer, variant: int = 0) -> str:
    context = Context(family, tree, (), renderer.bounds, variant)
    lines = ["First matching clause wins."]
    if family.policy_unit:
        lines.append(context.conversion_note())
    lines.extend(f"- If {context.when(branch)}, {context.act(branch.output)}." for branch in tree.branches)
    lines.append(f"- Otherwise, {context.act(tree.fallback)}.")
    lines.extend(context.fee_schedules())
    summary = "\n".join(lines)
    return f"{summary}\n\n```python\n{version.reference.rstrip()}\n```"


def _verification_error(program: str, tree: RuleTree, cases: list[Case]) -> str | None:
    result = run_rule(program, cases)
    if not result.ok or any(result.case_errors):
        return "execution"
    expected = [tree.decide(case) for case in cases]
    if [(type(value), value) for value in result.outputs] != [(type(value), value) for value in expected]:
        return "oracle_mismatch"
    return None


def _load_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None

    for local_only in (True, False):
        try:
            return AutoTokenizer.from_pretrained(
                TOKENIZER, revision=TOKENIZER_REVISION, token=False, local_files_only=local_only
            )
        except OSError:
            continue
    return None


def _length_stats(rows: list[dict]) -> dict:
    tokenizer = _load_tokenizer() if rows else None
    if tokenizer is None:
        lengths = [ceil(sum(len(turn["content"]) for turn in row["prompt"]) / 4) for row in rows]
        method = {"method": "estimate_chars_div_4", "includes_chat_template": False}
    else:
        lengths = [
            len(tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=False))
            for row in rows
        ]
        method = {"method": "tokenizer", "includes_chat_template": True,
                  "model": TOKENIZER, "revision": TOKENIZER_REVISION}
    lengths.sort()
    return {
        **method,
        "min": lengths[0] if lengths else None,
        "mean": round(mean(lengths), 2) if lengths else None,
        "p95": lengths[ceil(len(lengths) * 0.95) - 1] if lengths else None,
        "max": lengths[-1] if lengths else None,
    }


def _write(path: Path, data: bytes) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_dataset(split: str, n: int, seed: int, out: Path) -> dict:
    """Write verified JSONL and a sibling .manifest.json; return the manifest."""
    check_training_split(split)
    if n < 1:
        raise ValueError("n must be a positive amendment count")
    repo = Path(__file__).resolve().parents[2]
    reserved = (repo / "data" / "heldout", repo / "fixtures" / SCREEN_V2_SPLIT)
    manifest_path = out.with_suffix(".manifest.json")
    for path in (out, manifest_path):
        for directory in reserved:
            if path.absolute().is_relative_to(directory) or path.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"{directory.relative_to(repo)}/ is reserved")
    if out.resolve() == manifest_path.resolve():
        raise ValueError("dataset and manifest paths must be distinct")

    rows = []
    seen = set()
    verified = set()
    counts = {name: Counter() for name in ("family", "shape", "edit_kind", "renderer")}
    rejects = Counter()
    duplicates = 0
    for scenario in generate_scenarios(split, n, seed):
        amendment = scenario.amendment()
        # All scored witnesses are drawn from this same authored domain.
        cases = list(scenario.family.cases())
        renderers = RENDERERS[split]
        renderer_names = amendment.lineage.rsplit("/", 1)[-1].split(">")
        for index, (version, tree, renderer_name) in enumerate(zip(
            (amendment.old, amendment.new), (scenario.old, scenario.new),
            (renderer_names[0], renderer_names[-1]),
        )):
            renderer = next(renderer for renderer in renderers if renderer.name == renderer_name)
            prompt = compiler_prompt(version.compiler_view())
            variant = scenario.lexicon_for(index)
            target = _target(version, tree, scenario.family, renderer, variant)
            program = extract_program(target)
            if program is None:
                rejects["extraction"] += 1
                continue
            receipt = (scenario.family, tree, program)
            if receipt not in verified:
                error = _verification_error(program, tree, cases)
                if error is not None:
                    rejects[error] += 1
                    continue
                verified.add(receipt)
            if prompt in seen:
                duplicates += 1
                continue
            seen.add(prompt)
            rows.append({"prompt": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": target},
            ]})
            counts["family"][amendment.family] += 1
            counts["shape"][scenario.family.shape] += 1
            counts["edit_kind"][amendment.edit_kind] += 1
            counts["renderer"][renderer.name] += 1

    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    manifest = {
        "split": split,
        "seed": seed,
        "generator_version": VERSION,
        "generated_with": ["policyforge.world.generator", "policyforge.train.sft_data"],
        "amendments": n,
        "candidates": n * 2,
        "examples": len(rows),
        "duplicates": duplicates,
        "rejects": rejects.total(),
        "reject_reasons": dict(rejects),
        "counts": {name: dict(counter) for name, counter in counts.items()},
        "sha256": hashlib.sha256(data).hexdigest(),
        "token_lengths": _length_stats(rows),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, data)
    _write(manifest_path, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=TRAINABLE_SPLITS, required=True)
    parser.add_argument("--n", type=int, required=True, help="number of amendments to generate")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = build_dataset(args.split, args.n, args.seed, args.out)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
