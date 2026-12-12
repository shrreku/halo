"""Recurrent depth-to-shallow consolidation (PolicyForge-RSI v2-B, H11).

Inkling-2-Mini loops decoder layers 6..17 ``loop_num_passes`` times per forward. Given paired train-only rollouts of a
deep recurrent teacher (e.g. 3 passes) and a shallow recurrent student (e.g. 2 passes) on the same tasks, this module

1. runs every deep and shallow reply through the C1 checker (``run_rule`` against ``verified_outputs`` of the
   reference) -- execution is the label, never a claimed reward or ``passed`` flag;
2. sorts each ``(amendment_id, version)`` task into the 2x2 depth-rescue matrix:

   ================  ===========  ==============  =============================================
   quadrant           deep (C1)    shallow (C1)    use
   ================  ===========  ==============  =============================================
   deep_rescues_..    pass         fail            consolidation targets
   both_pass          pass         pass            retention anchor pool
   shallow_only       fail         pass            regression monitor (diagnostic only)
   both_fail          fail         fail            excluded; routed to Dream / Challenger
   ================  ===========  ==============  =============================================

3. emits Halo ``self_distill.py`` rows (``messages``, ``answer`` = the shallow failure's exact C1 counterexamples,
   ``solution`` = the deep pass's C1-verified program, ``passed``), SMPO pairs (deep verified chosen, shallow failed
   rejected), and a matched control whose rows differ from the treatment only in the hinted ``solution`` (the
   amendment's reference program instead of the deep pass's own), isolating self-consolidation from oracle hints.

Every amendment must be ``split == "train"``; every prompt, answer, solution, chosen and rejected text passes
``check_firewall``; every emitted deep program passes ``sandbox.validate`` and has no ``while`` loop.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from policyforge.data_factory.consensus import Rejected, verified_outputs
from policyforge.data_factory.sources import Firewall, check_firewall, json_text
from policyforge.eval.b1 import admissible, exact_value
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules import run_rule
from policyforge.rules.sandbox import RuleError, validate as validate_sandbox
from policyforge.world.types import Amendment

DEPTH_CONSOLIDATION_SCHEMA_VERSION = "policyforge-depth-consolidation-v1"
QUADRANTS = ("deep_rescues_shallow", "both_pass", "shallow_only", "both_fail")
PASSED_FEEDBACK = "C1 verified every witness for this response."
# Inkling-2-Mini (agent-docs/models/inkling2.md#inkling-2-mini): 24 decoder layers, [6, 18) looped.
INKLING2_MINI_LAYERS = 24
INKLING2_MINI_CORE = (6, 18)
LATENCY_NOTE = (
    "Theoretical decoder layer-call count only: embeddings, the router's top-k, cross-pass message reads, the LM head "
    "and KV-cache decode overheads are not scaled. Actual latency and throughput must be measured on hardware."
)


def _witnesses(amendment: Amendment) -> list[dict]:
    """Every distinct changed and unchanged witness case, in a canonical order."""
    cases = {}
    for pair in amendment.pairs:
        for case in (pair.changed, pair.unchanged):
            cases.setdefault(json_text(case), case)
    return [cases[key] for key in sorted(cases)]


def _static_failure(program: str) -> str | None:
    """Why the sandbox (plus the explicit ``while`` ban) refuses a program, or None."""
    try:
        tree = ast.parse(program)
    except SyntaxError:
        return "sandbox: syntax error"
    if any(isinstance(node, ast.While) for node in ast.walk(tree)):
        return "while_loop"
    try:
        validate_sandbox(program)
    except RuleError as error:
        return f"sandbox: {error}"
    return None


def c1_verdict(reply: str, amendment: Amendment, version: str, *, max_counterexamples: int = 4) -> dict[str, Any]:
    """C1-label one reply for one task: ``passed``, a ``failure`` tag, its ``program`` and exact counterexamples."""
    ver = getattr(amendment, version)
    cases = _witnesses(amendment)
    if not cases:
        raise ValueError(f"{amendment.id!r} has no witness pairs to execute against")
    expected = verified_outputs(ver.reference, cases, ver.outputs)
    program = extract_program(reply or "")

    def blanket(error: str) -> list[dict]:
        return [{"case": c, "expected": e, "observed": None, "error": error}
                for c, e in zip(cases[:max_counterexamples], expected, strict=False)]

    if program is None:
        return {"passed": False, "failure": "no_program", "program": None, "counterexamples": blanket("no_program"),
                "n_failures": len(cases)}
    if failure := _static_failure(program):
        return {"passed": False, "failure": failure, "program": program, "counterexamples": blanket(failure),
                "n_failures": len(cases)}
    try:
        result = run_rule(program, cases)
    except (RecursionError, UnicodeError, ValueError):
        return {"passed": False, "failure": "sandbox_exception", "program": program,
                "counterexamples": blanket("sandbox_exception"), "n_failures": len(cases)}
    if not result.ok:
        tag = result.error or "invalid_rule"
        return {"passed": False, "failure": f"sandbox: {tag}", "program": program, "counterexamples": blanket(tag),
                "n_failures": len(cases)}
    failures = []
    for case, want, got, err in zip(cases, expected, result.outputs, result.case_errors, strict=True):
        if err or not admissible(got, ver.outputs):
            failures.append({"case": case, "expected": want, "observed": None, "error": err or "inadmissible"})
        elif not exact_value(got, want):
            failures.append({"case": case, "expected": want, "observed": got, "error": None})
    if failures:
        runtime = any(f["error"] for f in failures)
        return {"passed": False, "failure": "runtime_or_inadmissible" if runtime else "wrong_output",
                "program": program, "counterexamples": failures[:max_counterexamples], "n_failures": len(failures)}
    try:  # order independence: the same gate every teacher program passes before it becomes data
        verified_outputs(program, cases, ver.outputs)
    except Rejected as error:
        return {"passed": False, "failure": f"order_dependent: {error}", "program": program,
                "counterexamples": [], "n_failures": len(cases)}
    return {"passed": True, "failure": None, "program": program, "counterexamples": [], "n_failures": 0}


def _feedback(counterexamples: list[dict]) -> str:
    """One JSON line per counterexample, as policyforge.data_factory.surgical_repair writes ``answer``."""
    return "\n".join(json_text({k: v for k, v in ex.items() if k != "error" or v}) for ex in counterexamples)


def _claimed(record: dict, arm: str) -> bool | None:
    if (flag := record.get(f"{arm}_passed")) is not None:
        return bool(flag)
    if (reward := record.get(f"{arm}_reward")) is not None:
        return float(reward) >= 0.999
    return None


def layer_calls(passes: int, *, num_layers: int = INKLING2_MINI_LAYERS,
                core: tuple[int, int] = INKLING2_MINI_CORE) -> int:
    start, end = core
    return num_layers - (end - start) + (end - start) * passes


def consolidation_compute(deep_passes: int, shallow_passes: int, *, num_layers: int = INKLING2_MINI_LAYERS,
                          core: tuple[int, int] = INKLING2_MINI_CORE) -> dict[str, Any]:
    deep_calls = layer_calls(deep_passes, num_layers=num_layers, core=core)
    shallow_calls = layer_calls(shallow_passes, num_layers=num_layers, core=core)
    return {
        "deep_passes": deep_passes,
        "shallow_passes": shallow_passes,
        "deep_layer_calls": deep_calls,
        "shallow_layer_calls": shallow_calls,
        "theoretical_layer_savings_pct": round(100.0 * (1 - shallow_calls / deep_calls), 4),
        "theoretical_core_savings_pct": round(100.0 * (1 - shallow_passes / deep_passes), 4),
        "latency_note": LATENCY_NOTE,
    }


def shallow_student_config(release_config: dict, num_passes: int) -> dict:
    """A copy of an Inkling-2-Mini ``config.json`` whose looped core runs ``num_passes`` times.

    The released ``thinkingmachines/Inkling-2-Mini/config.json`` (and Transformers' ``inkling2_loop``
    loader) reads ``text_config.loop_config.num_passes`` (not a flat ``loop_num_passes`` key). Halo 1.3.0
    has no recipe key for the loop count, so a shallow student is a local release snapshot with this
    patched config, passed to ``self_distill.py`` as ``--model_name_or_path=<local_shallow_snapshot>``."""
    if isinstance(num_passes, bool) or not isinstance(num_passes, int):
        raise ValueError(f"num_passes must be an int, got {num_passes!r}")
    patched = copy.deepcopy(release_config)
    text = patched.get("text_config", patched)
    if not isinstance(text, dict):
        raise ValueError("release_config.text_config must be a mapping")
    loop_cfg = text.get("loop_config")
    if not isinstance(loop_cfg, dict) or "num_passes" not in loop_cfg:
        raise ValueError(
            "release_config must define nested text_config.loop_config.num_passes "
            "(the released Inkling-2-Mini config shape)"
        )
    current = loop_cfg.get("num_passes")
    if isinstance(current, bool) or not isinstance(current, int) or not 1 <= num_passes < current:
        raise ValueError(f"num_passes must be in [1, {current}) for a shallower student, got {num_passes}")
    loop_cfg["num_passes"] = num_passes
    if "loop_num_passes" in text:
        text["loop_num_passes"] = num_passes
    return patched


def write_shallow_student_snapshot(release_dir: Path | str, out_dir: Path | str, num_passes: int) -> Path:
    """Materialize a local shallow Inkling-2-Mini snapshot with patched ``config.json`` and verify reload."""
    src = Path(release_dir)
    dst = Path(out_dir)
    cfg_src = src / "config.json"
    if not cfg_src.is_file():
        raise FileNotFoundError(f"Inkling release config.json not found at {cfg_src}")
    release_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    patched_cfg = shallow_student_config(release_cfg, num_passes)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "config.json":
            continue
        target = dst / item.name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(item.resolve())
    cfg_dst = dst / "config.json"
    cfg_dst.write_text(json.dumps(patched_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    reloaded = json.loads(cfg_dst.read_text(encoding="utf-8"))
    reloaded_text = reloaded.get("text_config", reloaded)
    if reloaded_text.get("loop_config", {}).get("num_passes") != num_passes:
        raise RuntimeError(f"failed to verify reloaded text_config.loop_config.num_passes == {num_passes}")
    return dst


def _order(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def build_depth_consolidation(
    paired_rollouts: Iterable[dict[str, Any]],
    amendments_by_id: dict[str, Amendment],
    *,
    firewall: Firewall,
    deep_passes: int = 3,
    shallow_passes: int = 2,
    anchor_ratio: float = 0.25,
    max_counterexamples: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Classify paired deep/shallow rollouts and build the consolidation datasets.

    Each rollout record names ``amendment_id``, ``version`` (``old``/``new``), ``deep_reply`` and ``shallow_reply``;
    an optional ``prompt`` overrides the default compiler prompt; ``{deep,shallow}_{reward,passed}`` are claims that
    are counted against C1 but never used. ``anchor_ratio`` is both_pass anchor tasks per rescue task (capped by the
    pool), chosen deterministically by ``seed``. Each rescue task yields two self-distill rows (the shallow failure at
    ``passed`` 0.0 and the deep verified reply at 1.0); each anchor yields the shallow pass at 1.0."""
    if not 1 <= shallow_passes < deep_passes:
        raise ValueError(f"need 1 <= shallow_passes < deep_passes, got {shallow_passes} and {deep_passes}")
    if not anchor_ratio >= 0:
        raise ValueError(f"anchor_ratio must be >= 0, got {anchor_ratio}")

    quadrants: dict[str, list[dict]] = {name: [] for name in QUADRANTS}
    material: dict[str, dict] = {}
    skipped: Counter[str] = Counter()
    disagreements = 0
    seen: set[str] = set()

    for record in paired_rollouts:
        for split_field in ("split", "amendment_split", "deep_split", "shallow_split"):
            rec_split = record.get(split_field)
            if rec_split is not None and str(rec_split) != "train":
                raise ValueError(
                    f"eval-boundary violation: depth consolidation rollout declares non-train "
                    f"{split_field}={rec_split!r} for {record.get('amendment_id')!r}"
                )
        aid, version = str(record["amendment_id"]), str(record["version"])
        if version not in ("old", "new"):
            raise ValueError(f"version must be 'old' or 'new', got {version!r}")
        amendment = amendments_by_id.get(aid)
        if amendment is None:
            skipped["missing_amendment"] += 1
            continue
        if amendment.split != "train":
            raise ValueError(f"eval-boundary violation: depth consolidation accepts split=='train' only, "
                             f"got split={amendment.split!r} for {aid!r}")
        key = f"{aid}/{version}"
        if key in seen:
            raise ValueError(f"duplicate task {key!r}: one paired deep/shallow rollout per task")
        seen.add(key)
        if not amendment.pairs:
            skipped["no_witnesses"] += 1
            continue

        deep_reply, shallow_reply = str(record.get("deep_reply") or ""), str(record.get("shallow_reply") or "")
        prompt = record.get("prompt") or compiler_prompt(getattr(amendment, version).compiler_view())
        check_firewall(firewall, prompt, deep_reply, shallow_reply, amendment=amendment)
        deep = c1_verdict(deep_reply, amendment, version, max_counterexamples=max_counterexamples)
        shallow = c1_verdict(shallow_reply, amendment, version, max_counterexamples=max_counterexamples)
        for arm, verdict in (("deep", deep), ("shallow", shallow)):
            claim = _claimed(record, arm)
            disagreements += claim is not None and claim != verdict["passed"]

        quadrant = ("deep_rescues_shallow" if deep["passed"] and not shallow["passed"] else
                    "both_pass" if deep["passed"] else
                    "shallow_only" if shallow["passed"] else "both_fail")
        entry = {
            "schema_version": DEPTH_CONSOLIDATION_SCHEMA_VERSION,
            "task_key": key, "amendment_id": aid, "version": version,
            "family": amendment.family, "edit_kind": amendment.edit_kind, "quadrant": quadrant,
            "deep_passed": deep["passed"], "shallow_passed": shallow["passed"],
            "deep_failure": deep["failure"], "shallow_failure": shallow["failure"],
            "shallow_n_failures": shallow["n_failures"],
        }
        if quadrant == "both_fail":
            entry["route"] = "dream_challenger"
        quadrants[quadrant].append(entry)
        if deep["passed"]:
            material[key] = {"prompt": prompt, "deep_reply": deep_reply, "shallow_reply": shallow_reply,
                             "solution": f"```python\n{deep['program']}\n```",
                             "reference": f"```python\n{getattr(amendment, version).reference.strip()}\n```",
                             "answer": _feedback(shallow["counterexamples"]) if not shallow["passed"]
                             else PASSED_FEEDBACK,
                             "amendment": amendment, "entry": entry}

    for rows in quadrants.values():
        rows.sort(key=lambda r: r["task_key"])
    rescues = quadrants["deep_rescues_shallow"]
    pool = sorted(quadrants["both_pass"], key=lambda r: _order(seed, r["task_key"]))
    anchors = sorted(pool[:min(len(pool), round(anchor_ratio * len(rescues)))], key=lambda r: r["task_key"])

    def meta(entry: dict, arm: str) -> dict:
        return {"schema_version": DEPTH_CONSOLIDATION_SCHEMA_VERSION, "arm": arm,
                "quadrant": entry["quadrant"], "task_key": entry["task_key"], "amendment_id": entry["amendment_id"],
                "version": entry["version"], "family": entry["family"], "edit_kind": entry["edit_kind"],
                "deep_passes": deep_passes, "shallow_passes": shallow_passes}

    def row(m: dict, reply: str, passed: float, solution: str, arm: str) -> dict:
        return {"messages": [{"role": "user", "content": m["prompt"]}, {"role": "assistant", "content": reply}],
                "answer": m["answer"], "solution": solution, "passed": passed, "meta": meta(m["entry"], arm)}

    sdpo_rows, control_rows, smpo_pairs = [], [], []
    for entry in [*rescues, *anchors]:
        m = material[entry["task_key"]]
        check_firewall(firewall, m["prompt"], m["answer"], m["solution"], m["reference"], m["deep_reply"],
                       m["shallow_reply"], amendment=m["amendment"])
        if entry["quadrant"] == "deep_rescues_shallow":
            student = [(m["shallow_reply"], 0.0), (m["deep_reply"], 1.0)]
            smpo_pairs.append({"prompt": [{"role": "user", "content": m["prompt"]}],
                               "chosen": [{"role": "assistant", "content": m["deep_reply"]}],
                               "rejected": [{"role": "assistant", "content": m["shallow_reply"]}],
                               "meta": meta(entry, "deep_consolidation")})
        else:
            student = [(m["shallow_reply"], 1.0)]
        for reply, passed in student:
            sdpo_rows.append(row(m, reply, passed, m["solution"], "deep_consolidation"))
            control_rows.append(row(m, reply, passed, m["reference"], "reference_hint_control"))

    counts = {name: len(rows) for name, rows in quadrants.items()}
    total = sum(counts.values())
    shallow_fail = counts["deep_rescues_shallow"] + counts["both_fail"]
    shallow_pass = counts["both_pass"] + counts["shallow_only"]
    summary = {
        "total_tasks": total,
        "quadrant_counts": counts,
        "deep_pass_count": counts["deep_rescues_shallow"] + counts["both_pass"],
        "shallow_pass_count": shallow_pass,
        # Of the tasks the shallow student fails, the share the deep teacher solves.
        "rescue_rate": round(counts["deep_rescues_shallow"] / shallow_fail, 6) if shallow_fail else 0.0,
        # Of the tasks the shallow student solves, the share the deep teacher fails (overthinking regressions).
        "shallow_only_rate": round(counts["shallow_only"] / shallow_pass, 6) if shallow_pass else 0.0,
        "anchor_count": len(anchors),
        "sdpo_row_count": len(sdpo_rows),
        "smpo_pair_count": len(smpo_pairs),
        "claimed_label_disagreements": disagreements,
        "skipped": dict(sorted(skipped.items())),
        **consolidation_compute(deep_passes, shallow_passes),
    }
    return {"schema_version": DEPTH_CONSOLIDATION_SCHEMA_VERSION, "summary": summary, "quadrants": quadrants,
            "sdpo_rows": sdpo_rows, "smpo_pairs": smpo_pairs, "control_sdpo_rows": control_rows}
