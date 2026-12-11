#!/usr/bin/env python3
"""2x2 Recurrent-Depth Ablation Harness for thinkingmachines/Inkling-2-Mini.

Crosses:
    Model State   : Base vs Tuned
    Recurrent Depth: 3-pass (48 layer calls) vs 2-pass (36 layer calls)

Logs per arm:
  - C1 execution quality (`b1`, `changed_case_success`, `unconditional_agreement`, `executable_rate`)
  - Actual wall-clock latency & token throughput (`wall_seconds`, `completion_tokens`, `tokens_per_second`, `ms_per_prompt`)
  - Verified recurrent-state metadata (`num_passes`, `core_start`, `core_end`, `num_hidden_layers`,
    `layer_calls_per_forward`, `config_loop_num_passes_verified`)
  - Paired 2x2 depth-rescue quadrants and exact two-sided McNemar p-values.

Includes `--fixture` CPU test mode for zero-GPU end-to-end verification.

Usage:
    # Fast offline CPU self-test:
    python3 scripts/eval_inkling_depth.py --fixture --out runs/inkling-depth-fixture

    # Hardware evaluation against local Inkling-2-Mini weights + LoRA adapter:
    python3 scripts/eval_inkling_depth.py \
        --base /path/to/Inkling-2-Mini \
        --tuned-adapter /path/to/inkling-smpo-lora \
        --amendments fixtures/screen-v2/amendments.jsonl \
        --out runs/inkling-depth-eval \
        --seed 303
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.data_factory.sources import read_jsonl
from policyforge.eval.b1 import score_amendment, summarize
from policyforge.eval.compile import CompileMethod, compiler_prompt
from policyforge.rsi.depth_consolidation import (
    INKLING2_MINI_CORE,
    INKLING2_MINI_LAYERS,
    LATENCY_NOTE,
    consolidation_compute,
    layer_calls,
    write_shallow_student_snapshot,
)
from policyforge.world.types import Amendment, CasePair, Field, PolicyVersion

INKLING_DEPTH_SCHEMA_VERSION = "policyforge-inkling-depth-eval-v1"
DEFAULT_DEEP_PASSES = 3
DEFAULT_SHALLOW_PASSES = 2
ARMS = ("base_3pass", "base_2pass", "tuned_3pass", "tuned_2pass")


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 8)


def _read_recurrent_metadata(model_dir: Path, expected_passes: int) -> dict[str, Any]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json missing in {model_dir}")
    raw_bytes = cfg_path.read_bytes()
    cfg = json.loads(raw_bytes.decode("utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    loop_cfg = text_cfg.get("loop_config") or {}
    observed_passes = loop_cfg.get("num_passes")
    if observed_passes != expected_passes:
        raise ValueError(
            f"recurrent depth mismatch in {cfg_path}: expected text_config.loop_config.num_passes="
            f"{expected_passes}, got {observed_passes!r}"
        )
    core_start = int(loop_cfg.get("core_start", INKLING2_MINI_CORE[0]))
    core_end = int(loop_cfg.get("core_end", INKLING2_MINI_CORE[1]))
    num_layers = int(text_cfg.get("num_hidden_layers", INKLING2_MINI_LAYERS))
    calls = layer_calls(expected_passes, num_layers=num_layers, core=(core_start, core_end))
    return {
        "model_type": cfg.get("model_type"),
        "text_model_type": text_cfg.get("model_type"),
        "config_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "num_hidden_layers": num_layers,
        "core_start": core_start,
        "core_end": core_end,
        "num_passes": expected_passes,
        "layer_calls_per_forward": calls,
        "config_loop_num_passes_verified": True,
    }


def _approx_token_count(text: str, tokenizer: Any | None = None) -> int:
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(1, len(text.split())) if text.strip() else 0


class _TimedChatBackend:
    """Wraps a ChatBackend or batched local backend to record exact wall time and token counts."""

    def __init__(self, chat_fn: Callable[[str, int], str], *, tokenizer: Any | None = None):
        self._chat_fn = chat_fn
        self._tokenizer = tokenizer
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.wall_seconds = 0.0
        self.calls = 0

    def chat(self, prompt: str, seed: int) -> str:
        self.prompt_tokens += _approx_token_count(prompt, self._tokenizer)
        t0 = time.perf_counter()
        reply = self._chat_fn(prompt, seed)
        self.wall_seconds += time.perf_counter() - t0
        self.completion_tokens += _approx_token_count(reply, self._tokenizer)
        self.calls += 1
        return reply


def _build_fixture_amendments() -> list[Amendment]:
    """Deterministic CPU fixture of 4 multi-clause amendments for 2x2 depth ablation tests."""
    specs = [
        ("fixture/depth-001", "harbor_berth_fixture", 300, 500, "tons"),
        ("fixture/depth-002", "warehouse_dock_fixture", 10, 20, "days"),
        ("fixture/depth-003", "transit_pass_fixture", 60, 75, "minutes"),
        ("fixture/depth-004", "meter_tier_fixture", 1000, 1500, "units"),
    ]
    amendments: list[Amendment] = []
    for aid, family, old_t, new_t, field_name in specs:
        schema = [
            Field(name=field_name, type="int", description=f"Measured {field_name}"),
            Field(name="exempt", type="bool", description="Whether an exemption applies"),
        ]
        old_ref = (
            "def decide(case):\n"
            "    if case['exempt']:\n"
            "        return 'allow'\n"
            f"    return 'deny' if case['{field_name}'] >= {old_t} else 'allow'\n"
        )
        new_ref = (
            "def decide(case):\n"
            "    if case['exempt']:\n"
            "        return 'allow'\n"
            f"    return 'deny' if case['{field_name}'] >= {new_t} else 'allow'\n"
        )
        mid = (old_t + new_t) // 2
        amendments.append(
            Amendment(
                id=aid,
                family=family,
                edit_kind="relax",
                split="dev",
                old=PolicyVersion(
                    text=f"Deny when {field_name} >= {old_t} unless exempt is true; otherwise allow.",
                    schema=schema,
                    outputs=["allow", "deny"],
                    reference=old_ref,
                ),
                new=PolicyVersion(
                    text=f"Deny when {field_name} >= {new_t} unless exempt is true; otherwise allow.",
                    schema=schema,
                    outputs=["allow", "deny"],
                    reference=new_ref,
                ),
                pairs=[
                    CasePair(
                        changed={field_name: mid, "exempt": False},
                        unchanged={field_name: new_t + 5, "exempt": False},
                        stratum="boundary",
                    ),
                    CasePair(
                        changed={field_name: old_t, "exempt": False},
                        unchanged={field_name: new_t + 5, "exempt": True},
                        stratum="exception",
                    ),
                ],
            )
        )
    return amendments


def _fixture_arm_backend(arm: str, amendments: list[Amendment]) -> _TimedChatBackend:
    """Deterministic simulated Inkling-2-Mini arm responses illustrating depth-rescue & consolidation."""
    prompt_to_reply: dict[str, tuple[str, str]] = {}
    for idx, am in enumerate(amendments):
        for ver_name in ("old", "new"):
            ver = getattr(am, ver_name)
            p = compiler_prompt(ver.compiler_view())
            good = f"Clauses:\n- Handle exemption then threshold.\n```python\n{ver.reference}```"
            buggy = "Clauses:\n- Default allow.\n```python\ndef decide(case):\n    return 'allow'\n```"
            prompt_to_reply[p] = (good, buggy)

    # Exact item pass schedule per arm across the 4 amendments:
    # - base_2pass : passes [0]          (25%)
    # - base_3pass : passes [0, 1, 2]    (75%) -> 3-pass rescues items 1 & 2
    # - tuned_2pass: passes [0, 1, 2]    (75%) -> consolidation recovers 3-pass quality at 2-pass cost
    # - tuned_3pass: passes [0, 1, 2, 3] (100%)
    pass_ids = {
        "base_2pass": {"fixture/depth-001"},
        "base_3pass": {"fixture/depth-001", "fixture/depth-002", "fixture/depth-003"},
        "tuned_2pass": {"fixture/depth-001", "fixture/depth-002", "fixture/depth-003"},
        "tuned_3pass": {"fixture/depth-001", "fixture/depth-002", "fixture/depth-003", "fixture/depth-004"},
    }[arm]

    prompt_to_aid: dict[str, str] = {}
    for am in amendments:
        for ver_name in ("old", "new"):
            prompt_to_aid[compiler_prompt(getattr(am, ver_name).compiler_view())] = am.id

    def _chat(prompt: str, _seed: int) -> str:
        good, buggy = prompt_to_reply[prompt]
        aid = prompt_to_aid[prompt]
        return good if aid in pass_ids else buggy

    return _TimedChatBackend(_chat)


def _evaluate_arm(
    arm: str,
    amendments: list[Amendment],
    backend: _TimedChatBackend,
    recurrent_meta: dict[str, Any],
    *,
    seed: int,
    engine: str,
    replies_at_token_limit: int = 0,
) -> dict[str, Any]:
    method = CompileMethod(backend)
    scores = [score_amendment(am, method, seed=seed) for am in amendments]
    summary = summarize(scores)
    per_item = {}
    for am, sc in zip(amendments, scores, strict=True):
        # An amendment passes when every pair passes (b1_item == 1.0).
        item_b1 = summarize([sc])["b1"]
        per_item[am.id] = {
            "passed": bool(item_b1 is not None and item_b1 >= 1.0 - 1e-12),
            "b1": item_b1,
            "executable_old": bool(sc["versions"]["old"]["executable"]),
            "executable_new": bool(sc["versions"]["new"]["executable"]),
        }

    wall = max(backend.wall_seconds, 1e-9)
    tps = backend.completion_tokens / wall
    ms_per_prompt = (backend.wall_seconds * 1000.0 / backend.calls) if backend.calls else 0.0

    return {
        "arm": arm,
        "engine": engine,
        "seed": seed,
        "quality": {
            "b1": summary["b1"],
            "changed_case_success": summary["changed_case_success"],
            "unconditional_agreement": summary["unconditional_agreement"],
            "executable_rate": summary["executable_rate"],
            "pair_count": summary["pair_count"],
            "order_violations": summary["order_violations"],
            "amendments_passed": sum(1 for v in per_item.values() if v["passed"]),
            "amendments_total": len(per_item),
        },
        "throughput": {
            "calls": backend.calls,
            "wall_seconds": round(backend.wall_seconds, 6),
            "prompt_tokens": backend.prompt_tokens,
            "completion_tokens": backend.completion_tokens,
            "tokens_per_second": round(tps, 2),
            "ms_per_prompt": round(ms_per_prompt, 3),
            "replies_at_token_limit": int(replies_at_token_limit),
        },
        "recurrent_state": recurrent_meta,
        "per_item": per_item,
    }


def _paired_comparison(arm_a: dict[str, Any], arm_b: dict[str, Any]) -> dict[str, Any]:
    """Compare arm_a (treatment/deeper) vs arm_b (control/shallower) across identical amendment IDs."""
    ids = sorted(set(arm_a["per_item"]) & set(arm_b["per_item"]))
    both_pass = a_only = b_only = both_fail = 0
    for aid in ids:
        pa = arm_a["per_item"][aid]["passed"]
        pb = arm_b["per_item"][aid]["passed"]
        if pa and pb:
            both_pass += 1
        elif pa and not pb:
            a_only += 1
        elif not pa and pb:
            b_only += 1
        else:
            both_fail += 1
    b1_a = arm_a["quality"]["b1"] or 0.0
    b1_b = arm_b["quality"]["b1"] or 0.0
    return {
        "n_paired": len(ids),
        "delta_b1": round(b1_a - b1_b, 6),
        "both_pass": both_pass,
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_fail": both_fail,
        "mcnemar_exact_p": _mcnemar_exact_p(a_only, b_only),
    }


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Inkling-2-Mini Recurrent-Depth Ablation Report (2x2: Base/Tuned x 3-pass/2-pass)",
        "",
        f"- Mode: `{report['mode']}` | Seed: `{report['seed']}` | Amendments: `{report['n_amendments']}`",
        f"- Theoretical layer calls: 3-pass `{report['theoretical_compute']['deep_layer_calls']}` vs "
        f"2-pass `{report['theoretical_compute']['shallow_layer_calls']}` "
        f"(`{report['theoretical_compute']['theoretical_layer_savings_pct']}%` layer-call reduction)",
        "",
        "| Arm | Passes | Layer Calls | B1 | Changed Acc | Exec Rate | Wall (s) | Comp Toks | Tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name in ARMS:
        if arm_name not in report["arms"]:
            continue
        a = report["arms"][arm_name]
        q = a["quality"]
        t = a["throughput"]
        r = a["recurrent_state"]
        lines.append(
            f"| `{arm_name}` | {r['num_passes']} | {r['layer_calls_per_forward']} | "
            f"{(q['b1'] or 0.0):.3f} | {(q['changed_case_success'] or 0.0):.3f} | "
            f"{(q['executable_rate'] or 0.0):.3f} | {t['wall_seconds']:.3f} | "
            f"{t['completion_tokens']} | {t['tokens_per_second']:.1f} |"
        )
    lines.extend([
        "",
        "## Key 2x2 Contrasts",
        "",
        f"- Base depth gap (`base_3pass - base_2pass`): `{report['contrasts']['base_3pass_vs_base_2pass']['delta_b1']:+.4f}` "
        f"(W/L={report['contrasts']['base_3pass_vs_base_2pass']['a_only_wins']}/"
        f"{report['contrasts']['base_3pass_vs_base_2pass']['b_only_wins']}, "
        f"p={report['contrasts']['base_3pass_vs_base_2pass']['mcnemar_exact_p']})",
        f"- Tuned depth gap (`tuned_3pass - tuned_2pass`): `{report['contrasts']['tuned_3pass_vs_tuned_2pass']['delta_b1']:+.4f}` "
        f"(W/L={report['contrasts']['tuned_3pass_vs_tuned_2pass']['a_only_wins']}/"
        f"{report['contrasts']['tuned_3pass_vs_tuned_2pass']['b_only_wins']}, "
        f"p={report['contrasts']['tuned_3pass_vs_tuned_2pass']['mcnemar_exact_p']})",
        f"- Consolidation gain at 2-pass (`tuned_2pass - base_2pass`): `{report['contrasts']['tuned_2pass_vs_base_2pass']['delta_b1']:+.4f}` "
        f"(W/L={report['contrasts']['tuned_2pass_vs_base_2pass']['a_only_wins']}/"
        f"{report['contrasts']['tuned_2pass_vs_base_2pass']['b_only_wins']}, "
        f"p={report['contrasts']['tuned_2pass_vs_base_2pass']['mcnemar_exact_p']})",
        f"- Efficiency frontier (`tuned_2pass - base_3pass`): `{report['contrasts']['tuned_2pass_vs_base_3pass']['delta_b1']:+.4f}`",
        "",
        f"> Note: {LATENCY_NOTE}",
    ])
    return "\n".join(lines) + "\n"


def run_inkling_depth_eval(
    *,
    out_dir: Path | str,
    fixture: bool = False,
    base_dir: Path | str | None = None,
    tuned_adapter: Path | str | None = None,
    tuned_model: Path | str | None = None,
    amendments_path: Path | str | None = None,
    deep_passes: int = DEFAULT_DEEP_PASSES,
    shallow_passes: int = DEFAULT_SHALLOW_PASSES,
    seed: int = 303,
    max_new_tokens: int = 1024,
) -> dict[str, Any]:
    """Run the Base vs Tuned x 3-pass vs 2-pass Inkling-2-Mini ablation and write JSON + MD reports."""
    if not 1 <= shallow_passes < deep_passes:
        raise ValueError(f"need 1 <= shallow_passes < deep_passes, got {shallow_passes} and {deep_passes}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if amendments_path is not None:
        amendments = [Amendment.from_dict(row) for row in read_jsonl(Path(amendments_path))]
    elif fixture:
        amendments = _build_fixture_amendments()
    else:
        raise ValueError("--amendments is required unless --fixture is set")

    if not amendments:
        raise ValueError("no amendments loaded for evaluation")

    arm_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="pf-inkling-depth-") as tmp:
        tmp_path = Path(tmp)
        if fixture:
            # Materialize a real Inkling-2-Mini config.json and exercise write_shallow_student_snapshot!
            fake_base = tmp_path / "inkling2-mini-3pass"
            fake_base.mkdir()
            (fake_base / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "inkling2_loop",
                        "text_config": {
                            "model_type": "inkling2_loop_text",
                            "num_hidden_layers": INKLING2_MINI_LAYERS,
                            "loop_config": {
                                "core_start": INKLING2_MINI_CORE[0],
                                "core_end": INKLING2_MINI_CORE[1],
                                "num_passes": deep_passes,
                            },
                        },
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            fake_shallow = write_shallow_student_snapshot(fake_base, tmp_path / "inkling2-mini-2pass", shallow_passes)
            meta_deep = _read_recurrent_metadata(fake_base, deep_passes)
            meta_shallow = _read_recurrent_metadata(fake_shallow, shallow_passes)

            for arm_name in ARMS:
                meta = meta_deep if arm_name.endswith("_3pass") else meta_shallow
                backend = _fixture_arm_backend(arm_name, amendments)
                arm_results[arm_name] = _evaluate_arm(
                    arm_name,
                    amendments,
                    backend,
                    meta,
                    seed=seed,
                    engine="fixture-cpu",
                )
        else:
            if base_dir is None:
                raise ValueError("--base is required when --fixture is not set")
            if tuned_adapter is None and tuned_model is None:
                raise ValueError("pass either --tuned-adapter or --tuned-model when --fixture is not set")

            from policyforge.eval.backends import load_local_backend

            base_3 = Path(base_dir).resolve()
            base_2 = write_shallow_student_snapshot(base_3, tmp_path / "base-2pass", shallow_passes)
            if tuned_model is not None:
                tuned_3 = Path(tuned_model).resolve()
                tuned_2 = write_shallow_student_snapshot(tuned_3, tmp_path / "tuned-2pass", shallow_passes)
                adapter_path = None
            else:
                tuned_3 = base_3
                tuned_2 = base_2
                adapter_path = Path(tuned_adapter).resolve()

            arm_specs = (
                ("base_3pass", base_3, None, deep_passes),
                ("base_2pass", base_2, None, shallow_passes),
                ("tuned_3pass", tuned_3, adapter_path, deep_passes),
                ("tuned_2pass", tuned_2, adapter_path, shallow_passes),
            )
            for arm_name, model_dir, adapter, passes in arm_specs:
                meta = _read_recurrent_metadata(model_dir, passes)
                local_backend = load_local_backend(
                    str(model_dir),
                    adapter,
                    "transformers",
                    max_new_tokens=max_new_tokens,
                )
                timed = _TimedChatBackend(
                    lambda prompt, s, lb=local_backend: lb.generate([prompt], temperature=0, seed=s)[0],
                    tokenizer=local_backend.tokenizer,
                )
                arm_results[arm_name] = _evaluate_arm(
                    arm_name,
                    amendments,
                    timed,
                    meta,
                    seed=seed,
                    engine="transformers",
                    replies_at_token_limit=local_backend.replies_at_token_limit,
                )

    def _speedup(shallow_arm: str, deep_arm: str) -> dict[str, float]:
        t_deep = max(arm_results[deep_arm]["throughput"]["wall_seconds"], 1e-9)
        t_shallow = max(arm_results[shallow_arm]["throughput"]["wall_seconds"], 1e-9)
        tps_deep = max(arm_results[deep_arm]["throughput"]["tokens_per_second"], 1e-9)
        tps_shallow = arm_results[shallow_arm]["throughput"]["tokens_per_second"]
        return {
            "wall_speedup_x": round(t_deep / t_shallow, 4),
            "tps_ratio_x": round(tps_shallow / tps_deep, 4),
        }

    report: dict[str, Any] = {
        "schema_version": INKLING_DEPTH_SCHEMA_VERSION,
        "mode": "fixture" if fixture else "hardware",
        "seed": seed,
        "deep_passes": deep_passes,
        "shallow_passes": shallow_passes,
        "n_amendments": len(amendments),
        "theoretical_compute": consolidation_compute(deep_passes, shallow_passes),
        "arms": arm_results,
        "contrasts": {
            "base_3pass_vs_base_2pass": _paired_comparison(arm_results["base_3pass"], arm_results["base_2pass"]),
            "tuned_3pass_vs_tuned_2pass": _paired_comparison(arm_results["tuned_3pass"], arm_results["tuned_2pass"]),
            "tuned_2pass_vs_base_2pass": _paired_comparison(arm_results["tuned_2pass"], arm_results["base_2pass"]),
            "tuned_3pass_vs_base_3pass": _paired_comparison(arm_results["tuned_3pass"], arm_results["base_3pass"]),
            "tuned_2pass_vs_base_3pass": _paired_comparison(arm_results["tuned_2pass"], arm_results["base_3pass"]),
        },
        "measured_speedup": {
            "base_2pass_vs_base_3pass": _speedup("base_2pass", "base_3pass"),
            "tuned_2pass_vs_tuned_3pass": _speedup("tuned_2pass", "tuned_3pass"),
        },
    }

    json_path = out_path / "inkling_depth_report.json"
    md_path = out_path / "inkling_depth_summary.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_summary(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="Run deterministic offline CPU fixture self-test")
    parser.add_argument("--base", type=Path, default=None, help="Local Inkling-2-Mini base checkpoint directory")
    parser.add_argument("--tuned-adapter", type=Path, default=None, help="Local LoRA adapter directory for Tuned arms")
    parser.add_argument("--tuned-model", type=Path, default=None, help="Local merged/full Tuned checkpoint directory")
    parser.add_argument("--amendments", type=Path, default=None, help="Eval amendments JSONL path")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON and Markdown reports")
    parser.add_argument("--deep-passes", type=int, default=DEFAULT_DEEP_PASSES)
    parser.add_argument("--shallow-passes", type=int, default=DEFAULT_SHALLOW_PASSES)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)

    report = run_inkling_depth_eval(
        out_dir=args.out,
        fixture=args.fixture,
        base_dir=args.base,
        tuned_adapter=args.tuned_adapter,
        tuned_model=args.tuned_model,
        amendments_path=args.amendments,
        deep_passes=args.deep_passes,
        shallow_passes=args.shallow_passes,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "arms"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
