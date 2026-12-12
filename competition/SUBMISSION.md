# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-hf`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). We post-train `Qwen3-4B-Instruct-2507` in Halo 1.3.0 using length-normalized SMPO with a chosen-only cross-entropy anchor over execution-verified preferences from PF-RealWorld (NYPL-free) and our open-weight multi-teacher verified pool (0 eval overlap across the 22-suite canonical evaluation firewall).

## Result

TODO-FINAL `[PENDING_FINAL_LOCK]` adds the final locked matched-environment three-seed fresh `dev` and `dev-hard` B1 scores, deterministic single-pass `screen-v2`, `real-statutes`, `B6` (IFEval / GSM8K / MMLU-Pro), and `Tool-Use-80` retention counts, one-shot `fresh_blind_v3` paired receipt, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`.

## How to reproduce

- **Evaluation image (`extra.eval_image`)**: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× RTX 6000 PRO GPU (runs offline with `--no-prefix-caching` / `enable_prefix_caching=False`).
- **Training image (`extra.training_image`)**: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **`run.command` image safety**: `run.command` detects whether `vllm` is installed and selects `--engine vllm` inside `vllm-0.32.0-1.3.0` or `--engine transformers` if invoked inside a training-only image without `vllm`.

Mount writable scratch at `/tmp/policyforge-ft-hf` with pre-staged anonymous Hub weights (or pass `--model <local_path> --adapter <local_path>`). Both commands enforce `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` for zero cold network calls.

Short smoke (`run.command`, 24 dev amendments at seed 303):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-hf/evaluator/scripts/submission_eval.py; fi; eng=$(python -c "import importlib.util; print(\"vllm\" if importlib.util.find_spec(\"vllm\") else \"transformers\")"); exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$script" smoke --root /tmp/policyforge-ft-hf --arm tuned --engine "$eng" "$@"' policyforge
```

Full matched offline evaluation (`finetune.eval_command`, inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`; 3 seeds `303 101 202` on fresh `dev` & `dev-hard`, plus deterministic single-pass `b6`, `screen-v2`, `real-statutes`, and `tool-use` with `--no-prefix-caching`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-hf --arm both --suite core --seeds 303 101 202 --engine vllm
```

Append `--fixture` for a CPU dry-run. One-shot `fresh_blind_v3` evaluation is isolated in `competition/policyforge/scripts/eval_fresh_blind.py` (`fresh_blind_v3.py` SHA-256 `7623f95da35666e150fb3db1ab9d2840e95797bb33a02839c6fc7f09ccbeb586`, suite seal `cb5d0b68f22e4769565bf0847fc9f14d0ff64e65c32f13596a6a6fb5511696e9`).

## What it builds on

- White Circle Halo 1.3.0 SMPO trainer and Qwen3 model support (`https://github.com/whitecircle/halo`).
- `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`).
- Licensed policy sources (eCFR `US-PD`, Catala examples `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only public-sector derivatives) and pinned benchmarks (IFEval, GSM8K, MMLU-Pro, PolicyCompiler, DeonticBench) documented in [dataset-card.md](policyforge/docs/writeup/dataset-card.md).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not measure production reopening rates. Fresh `dev` and `dev-hard` run on 3 seeds; fixed suites (`screen-v2`, `real-statutes`, `B6`, `Tool-Use-80`) run once deterministically per arm. Matched numerical evaluation requires one consistent GPU backend and container image (`vllm-0.32.0-1.3.0` with `--no-prefix-caching`).

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
