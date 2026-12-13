#!/usr/bin/env python3
"""Launch single-process LoRA-Ref SDPO from a Halo recipe and firewalled train JSONL.

Generate the SHA-bound sidecar offline with the Wave 3 firewall receipt builder
and this module's `auditable_texts` collector. The launcher checks the receipt
without loading held-out suites.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import unquote

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from policyforge.eval.wave1_common import strict_json
from scripts.build_w3_h200_smpo_mix import decode_rows, sha256, verify_firewall
from scripts.export_pf_realworld import _strings
from scripts.stage_dataset_release import QUARANTINED_SOURCE


def auditable_texts(rows):
    """Firewall inputs for SDPO. Includes rendered conversation fields, hints and provenance."""
    for row in rows:
        fields = {key: value for key, value in row.items() if key != "split"}
        for text in dict.fromkeys(_strings(fields)):
            yield row["id"], text


def reject_quarantine(value: str) -> None:
    if QUARANTINED_SOURCE.search(unquote(value)):
        raise ValueError("quarantine marker in SDPO training input")


def preflight(dataset: Path, firewall: Path, *, conversation_field: str) -> tuple[bytes, dict]:
    for path in (dataset, firewall):
        reject_quarantine(str(path))
        reject_quarantine(str(path.resolve()))
    if dataset.suffix != ".jsonl":
        raise ValueError("SDPO dataset must be a local .jsonl file")
    raw = dataset.read_bytes()
    rows = decode_rows(raw)
    ids = set()
    for row in rows:
        reject_quarantine(json.dumps(row, ensure_ascii=False))
        row_id = row.get("id")
        sources = row.get("generated_with")
        if (not isinstance(row_id, str) or not row_id.strip() or row_id in ids
                or row.get("split") != "train" or not isinstance(sources, list) or not sources
                or any(not isinstance(spec, str) or not all(part.strip() for part in spec.split(":", 1))
                       for spec in sources)):
            raise ValueError("SDPO provenance requires unique IDs, split=train and nonempty generated_with")
        messages = row.get(conversation_field)
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(message, dict) or not isinstance(message.get("role"), str)
                       or "content" not in message for message in messages)):
            raise ValueError(f"SDPO rows require the {conversation_field} conversation column")
        ids.add(row_id)
    receipt = strict_json(firewall.read_text())
    reject_quarantine(json.dumps(receipt, ensure_ascii=False))
    verify_firewall(raw, rows, receipt, collect_texts=auditable_texts)
    return raw, {"dataset_sha256": sha256(raw), "rows": len(rows), "suite_count": receipt["suite_count"],
                 "firewall_hits": 0}


class StopRequest:
    """Defer signal handling and soft deadlines to an optimizer-step boundary."""

    def __init__(self, seconds: float):
        self.deadline = monotonic() + seconds
        self.signum = None
        self.reason = None

    def signal(self, signum, _frame):
        self.signum = signum

    def on_step_end(self, _args, state, control, **_kwargs):
        if self.signum is not None:
            self.reason = signal.Signals(self.signum).name
        elif monotonic() >= self.deadline:
            self.reason = "soft budget elapsed"
        if self.reason:
            control.should_training_stop = True
            control.should_save = state.global_step > 0
        elif state.global_step > 0 and state.global_step == state.max_steps:
            control.should_save = True
        return control


def checkpoint_safe_trainer(base_cls):
    class CheckpointSafeTrainer(base_cls):
        def _save_checkpoint(self, model, trial):
            run_dir = Path(self._get_output_dir(trial))
            name = f"checkpoint-{self.state.global_step}"
            target = run_dir / name
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"checkpoint already exists: {target}")
            run_dir.mkdir(parents=True, exist_ok=True)
            output_dir, limit = self.args.output_dir, self.args.save_total_limit
            with TemporaryDirectory(prefix=".checkpoint-", dir=run_dir) as staging:
                self.args.output_dir = staging
                self.args.save_total_limit = None
                try:
                    super()._save_checkpoint(model, trial)
                finally:
                    self.args.output_dir, self.args.save_total_limit = output_dir, limit
                checkpoint = Path(staging) / name
                if not (checkpoint / "trainer_state.json").is_file():
                    raise RuntimeError("Halo did not finish writing the training checkpoint")
                checkpoint.rename(target)
            self._rotate_checkpoints_after_sidecars(trial)

    return CheckpointSafeTrainer


def run_halo(config: dict, data: bytes, stop: StopRequest) -> None:
    if (ROOT / "halo_scripts" / "train_lora_ref_sdpo.py").is_file():
        from halo_scripts import train_lora_ref_sdpo as entry
    else:
        from scripts import train_lora_ref_sdpo as entry
    from halo.runtime.ranks import launcher_global_world_size
    from transformers import TrainerCallback

    if launcher_global_world_size() != 1:
        raise ValueError("this SDPO launcher requires a single process for atomic checkpoint publication")

    class FlushCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            return stop.on_step_end(args, state, control, **kwargs)

    trainer_cls = checkpoint_safe_trainer(entry.LoRARefSelfDistillationTrainer)
    with TemporaryDirectory(prefix="policyforge-sdpo-") as staging:
        staged_dataset = Path(staging) / "train.jsonl"
        staged_dataset.write_bytes(data)
        staged_dataset.chmod(0o400)
        recipe = Path(staging) / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(dict(config, dataset=str(staged_dataset))))
        argv = sys.argv
        try:
            sys.argv = [argv[0], str(recipe)]
            entry.with_distributed_teardown(entry.main)(trainer_cls=trainer_cls, extra_callbacks=[FlushCallback()])
        finally:
            sys.argv = argv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="Halo LoRA-Ref SDPO YAML recipe")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--firewall", type=Path, help="Defaults to the dataset's .firewall.json sidecar")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-steps", type=int)
    parser.add_argument("--soft-budget-sec", type=float, help="Required for live training")
    parser.add_argument("--save-every-n-steps", type=int, default=25)
    args = parser.parse_args(argv)
    try:
        if args.smoke_steps is not None and not 1 <= args.smoke_steps <= 5:
            raise ValueError("--smoke-steps must be between 1 and 5")
        if args.soft_budget_sec is None:
            if not args.dry_run:
                raise ValueError("live training requires --soft-budget-sec")
        elif not math.isfinite(args.soft_budget_sec) or args.soft_budget_sec <= 0:
            raise ValueError("--soft-budget-sec must be finite and positive")
        if args.save_every_n_steps <= 0:
            raise ValueError("--save-every-n-steps must be positive")
        config = yaml.safe_load(args.recipe.read_text())
        if not isinstance(config, dict) or config.get("use_peft") is not True:
            raise ValueError("the Halo recipe must be a mapping with use_peft: true")
        if not isinstance(config.get("model_name_or_path"), str) or not config["model_name_or_path"].strip():
            raise ValueError("the Halo recipe requires model_name_or_path")
        conversation_field = config.get("conversation_field", "messages")
        if not isinstance(conversation_field, str) or not conversation_field.strip():
            raise ValueError("conversation_field must be a nonempty column name")
        if any(config.get(key) for key in ("anchor_dataset", "push_to_hub", "load_best_model_at_end",
                                          "metric_for_best_model", "hub_token")):
            raise ValueError("SDPO launcher requires local checkpoints and only the verified training dataset")
        reject_quarantine(json.dumps(config, ensure_ascii=False))
        firewall = args.firewall or args.dataset.with_suffix(".firewall.json")
        raw, report = preflight(args.dataset, firewall, conversation_field=conversation_field)
        config.update(dataset=str(args.dataset.resolve()), output_dir=str(args.output_dir.resolve()),
                      save_strategy="steps", save_steps=args.save_every_n_steps)
        if args.smoke_steps is not None:
            config.update(max_steps=args.smoke_steps, save_steps=min(args.smoke_steps, args.save_every_n_steps))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        print(json.dumps({"config": config, "preflight": report, "soft_budget_sec": args.soft_budget_sec}, indent=2))
        return 0

    stop = StopRequest(args.soft_budget_sec)
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {signum: signal.signal(signum, stop.signal) for signum in signals}
    try:
        run_halo(config, raw, stop)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if stop.reason:
        print(f"SDPO stopped at an optimizer-step boundary ({stop.reason})", file=sys.stderr)
    if stop.signum is not None:
        return 128 + stop.signum
    return 124 if stop.reason else 0


if __name__ == "__main__":
    sys.exit(main())
