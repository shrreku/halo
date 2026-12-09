# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: TODO-FINAL team lead confirms `sub/ft-meta`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). We post-train `Muse-Glimmer-30B` in Halo using length-normalized SMPO with a chosen-only cross-entropy anchor over execution-verified preferences from PF-RealWorld (NYPL-free) and our 11,641-row open-weight multi-teacher verified pool (0 eval overlap across 12 anchor suites). Length-normalized SMPO avoids the token-cap length blow-up observed under unnormalized sigmoid DPO and preserves semantic generalization where filtered SFT and online GRPO regressed on hand-written amendments.

## Result

TODO-FINAL (`ROUND3-META`, reporting Dec 11) adds the matched-environment three-seed fresh-dev B1 headline, per-seed dev and dev-hard scores, sealed Screen v2 and Real-statutes scores, B6 retention (IFEval, GSM8K, MMLU-Pro), external PolicyCompiler transfer, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`. (Pilot SMPO r1 reached 0.786 vs 0.688 on Screen v2 and 0.503 vs 0.458 on dev-hard, while 2×H200 online GRPO failed the OOD gate at 0.745; final release adapter is retrained strictly on NYPL-free data.)

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× H200 GPU from a clean submission checkout (`--entrypoint sh` for smoke, `--entrypoint python` for full eval). Mount writable scratch at `/tmp/policyforge-ft-meta`. Both commands stage pinned public weights anonymously and run offline inference on local weights and sealed fixtures.

Short smoke (`run.command`, 24 dev amendments at seed 303, TODO-FINAL measured minutes):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-meta/evaluator/scripts/submission_eval.py; fi; exec python "$script" smoke --root /tmp/policyforge-ft-meta --arm tuned "$@"' policyforge
```

Full 3-seed evaluation (`finetune.eval_command`, seeds 303, 101, 202 for both base and tuned plus sealed Screen v2, Real-statutes, and B6):

```sh
python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-meta
```

Append `--fixture` for a CPU dry-run. For training, run `extra.stage_training_command` and then `finetune.command` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

- White Circle Halo SMPO trainer and Muse-Glimmer model support (`https://github.com/whitecircle/halo`).
- `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7` (`https://huggingface.co/meta-models/Muse-Glimmer-30B`).
- Licensed policy sources (eCFR `US-PD`, Catala examples `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only Maine/Phoenix web derivatives) and pinned benchmarks (IFEval, GSM8K, MMLU-Pro, PolicyCompiler, DeonticBench) documented in [dataset-card.md](policyforge/docs/writeup/dataset-card.md).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not measure production reopening rates. Online GRPO on easy training prompts failed to transfer to hand-written Screen v2 amendments, and five post-training methods on Ministral-3-8B failed to beat base on Screen v2. Matched numerical evaluation requires the pinned vLLM image on one GPU backend.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
