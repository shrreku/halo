# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: TODO-FINAL team lead confirms `sub/ft-hf`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). We post-train `Qwen3-4B-Instruct-2507` in Halo using length-normalized SMPO with a chosen-only cross-entropy anchor over execution-verified preferences from PF-RealWorld (NYPL-free) and our 11,641-row open-weight multi-teacher verified pool (0 eval overlap across 12 anchor suites). Length-normalized SMPO eliminates the token-cap length blow-up that collapsed unnormalized sigmoid DPO on `dev-hard` (0.239 -> 0.062) and improves hand-written transfer where filtered SFT regressed (0.307 -> 0.214).

## Result

TODO-FINAL (`ROUND3-HF`, reporting Dec 11) adds the matched-environment three-seed fresh-dev B1 headline, per-seed dev and dev-hard scores, sealed Screen v2 and Real-statutes scores, B6 retention (IFEval, GSM8K, MMLU-Pro), external PolicyCompiler transfer, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`. (Pilot SMPO 101 ep1 reached 0.8623 vs 0.8080 3-seed dev mean, 0.370 vs 0.307 on Screen v2, and 0.913 vs 0.876 on Real-statutes; the first NYPL-free retrain was held due to conflicting Screen v2 outcomes and canceled L40S replays, and Round 3 retrains strictly on NYPL-free multi-teacher data.)

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× RTX 6000 PRO GPU from a clean submission checkout (`--entrypoint sh` for smoke, `--entrypoint python` for full eval). Mount writable scratch at `/tmp/policyforge-ft-hf`. Both commands stage pinned public weights anonymously and run offline inference on local weights and sealed fixtures.

Short smoke (`run.command`, 24 dev amendments at seed 303, TODO-FINAL measured minutes):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-hf/evaluator/scripts/submission_eval.py; fi; exec python "$script" smoke --root /tmp/policyforge-ft-hf --arm tuned "$@"' policyforge
```

Full 3-seed evaluation (`finetune.eval_command`, seeds 303, 101, 202 for both base and tuned plus sealed Screen v2, Real-statutes, and B6):

```sh
python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-hf
```

Append `--fixture` for a CPU dry-run. For training, run `extra.stage_training_command` and then `finetune.command` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

## What it builds on

- White Circle Halo SMPO trainer and Qwen3 model support (`https://github.com/whitecircle/halo`).
- `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`).
- Licensed policy sources (eCFR `US-PD`, Catala examples `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only Maine/Phoenix web derivatives) and pinned benchmarks (IFEval, GSM8K, MMLU-Pro, PolicyCompiler, DeonticBench) documented in [dataset-card.md](policyforge/docs/writeup/dataset-card.md).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not measure production reopening rates. Remaining Qwen3-4B errors concentrate in multi-clause precedence, charge units, and inclusive boundaries. Cross-project honest negatives include an online GRPO OOD gate failure on Glimmer and no Screen v2 gain across five Ministral-3-8B post-training methods. Matched numerical evaluation requires the pinned vLLM image on one GPU backend.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
