# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`
- Best-use tracks: Nebius, Baseten and Firecrawl
- Team lead: @shrreku
- Branch of the public fork that holds the final code: TODO-FINAL team lead confirms `sub/ft-hf`

## What changed and why

Halo SMPO post-training compares length-normalized scores for chosen and rejected rules and applies a supervised loss to verified chosen rules. Our local checker executes both versions of each policy on paired facts. The PF-RealWorld data factory and execution-guided repairs produce training examples with recorded provenance.

## Result

TODO-FINAL evaluation lead adds the matched three-seed fresh-dev B1 headline, seed-level scores, dev-hard, fixed Screen v2 and statutes, B6 retention, measured runtime and the public evidence paths from the same run recorded in the manifest. Training command describes the seed-101 probe, with checkpoint-98 taken after epoch one in a two-epoch schedule. TODO-FINAL HF lead supplies selected checkpoint, training command and seed.

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one RTX 6000 PRO GPU from a clean submission checkout. When launching the image directly, use `--entrypoint sh` for the smoke and `--entrypoint python` for evaluation. Mount writable scratch at `/tmp/policyforge-ft-hf` to reuse cached weights. Both commands stage pinned public weights anonymously and write a fresh timestamped result directory. Inference uses local weights and sealed evaluation inputs.

The short smoke checks the tuned model on 24 dev amendments at seed 303.

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-hf/evaluator/scripts/submission_eval.py; fi; exec python "$script" smoke --root /tmp/policyforge-ft-hf --arm tuned "$@"' policyforge
```

The full eval scores base and tuned at seeds 303, 101 and 202. Pass `--arm base` or `--arm tuned` to evaluate a single arm. Fixed Screen v2, real-statutes and B6 run once per arm.

```sh
python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-hf
```

For a CPU rehearsal, append `--fixture` to either command. Run `extra.base_setup_command` from the submitted tree only when checking the smoke on the upstream Halo commit. Share the same scratch with that check. For training, run `extra.stage_training_command` and then `finetune.command` in the training image.

## What it builds on

White Circle Halo, the pinned base model, and the sources and benchmarks in the [PF-RealWorld card](policyforge/docs/writeup/dataset-card.md).

## Limits

Scores describe the checked cases and a single trained checkpoint. Fixed eval inputs do not multiply with fresh dev and dev-hard seeds.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
