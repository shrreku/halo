# PolicyForge · qwen3-4b

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`
- Best-use tracks: Nebius, Baseten and Firecrawl
- Team lead: @shrreku
- Public fork branch: TODO-FINAL team lead confirms `sub/ft-hf`

## Method

Halo SMPO post-training compares length-normalized scores for chosen and rejected rules and applies a supervised loss to verified chosen rules. Our local checker executes both versions of each policy on paired facts. The PF-RealWorld data factory and execution-guided repairs produce training examples with recorded provenance.

## Result

TODO-FINAL evaluation lead adds the matched three-seed fresh-dev B1 headline, seed-level scores, dev-hard, fixed Screen v2 and statutes, B6 retention, measured runtime and the public evidence paths from the same run recorded in the manifest. Training command describes the seed-101 probe, with checkpoint-98 taken after epoch one in a two-epoch schedule. TODO-FINAL HF lead supplies selected checkpoint, training command and seed.

## How to reproduce

Run from the root of the submitted Halo checkout. Mount a writable scratch volume at `/tmp/policyforge-ft-hf` in both images. Stage public artifacts anonymously in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (Python, huggingface_hub and pyarrow are installed).

```sh
python competition/policyforge/scripts/submission_eval.py stage --config competition/policyforge/submission-config.json --root /tmp/policyforge-ft-hf
```

Then use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one RTX 6000 PRO GPU. When launching its container directly, override the vLLM serving entrypoint with `--entrypoint python`. Staging copies the committed submission evaluator to scratch. The evaluation command works offline from that volume in either the upstream Halo checkout or the submission checkout. It evaluates both arms by default. Pass `--arm base` or `--arm tuned` for a single arm with the same seeds and options. Each arm writes scores and predictions to its own subdirectories and produces `summary.json`. Use fresh scratch for a fresh evaluation.

```sh
python /tmp/policyforge-ft-hf/evaluator/scripts/submission_eval.py eval --config /tmp/policyforge-ft-hf/evaluator/submission-config.json --root /tmp/policyforge-ft-hf
```

For a CPU-only check, use Python 3.11+ and run `extra.setup_command` from the submitted checkout to stage the evaluator alone. Then run `extra.fixture_command`. The fixture builds a tiny local B6 slice, uses synthetic replies and writes beneath `fixture/results`. The optional `extra.b6_stage_command` stages only the public B6 inputs without weights.

To reproduce training, use `extra.stage_training_command` with the training image and run `finetune.command` there, from the submitted checkout. Both phases share the same scratch volume.

## Attribution and limits

We build on White Circle Halo, the pinned base model, and the sources and benchmarks listed in the [PF-RealWorld card](policyforge/docs/writeup/dataset-card.md). Scores describe the checked cases and a single trained checkpoint. Fixed eval inputs do not multiply with fresh dev and dev-hard seeds.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
