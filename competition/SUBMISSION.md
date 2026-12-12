# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-gemma`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). For `ft-gemma`, our clean `M3-D-Clean` recipe (`competition/policyforge/recipes/gemma4-26b-a4b-m3d-clean-smpo.yaml`) trains `google/gemma-4-26B-A4B-it` in Halo 1.3.0 using standard 2D PEFT language-model attention LoRA (`r=32`, `alpha=64`, pinned template `competition/policyforge/recipes/gemma4-chat-template-pinned.jinja`, `padding_free: false`, `use_liger_kernel: false`) over our 100% `CLEAN_ELIGIBLE` 689-row SMPO mix (`H-018` control + `H-021` base tool retention anchors + `clarify_anchors_v3`, zero protected-benchmark adaptation, zero eval overlap across the 22-suite canonical firewall).

## Result

TODO-FINAL `[PENDING_FINAL_LOCK]` drops in the locked `M3-D-Clean` adapter weights and adds the final matched-environment three-seed fresh `dev` and `dev-hard` B1 scores, deterministic single-pass `screen-v2`, `real-statutes`, `B6` (IFEval / GSM8K / MMLU-Pro), and post-`e5089f6` `Tool-Use-80` retention counts, one-shot `fresh_blind_v3` paired receipt, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`.

## How to reproduce

### Container separation (`hopper-1.3.0` training vs `vllm-0.32.0-1.3.0` evaluation)

- **Evaluation image (`extra.eval_image`)**: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× H200 GPU (runs offline with `--no-prefix-caching` / `enable_prefix_caching=False` enforced by `submission_eval.py`, and post-`e5089f6` special-token-preserving `eval_tool_use.py`).
- **Training image (`extra.training_image`)**: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` mounted at `/workspace` (for Halo 1.3.0 Gemma-4 MoE SMPO).
- **`run.command` image safety**: `run.command` auto-detects whether `vllm` is installed and selects `--engine vllm` or `--engine transformers`.

Short smoke (`run.command`, 24 dev amendments at seed 303):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-gemma/evaluator/scripts/submission_eval.py; fi; eng=$(python -c "import importlib.util; print(\"vllm\" if importlib.util.find_spec(\"vllm\") else \"transformers\")"); exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$script" smoke --root /tmp/policyforge-ft-gemma --arm tuned --engine "$eng" "$@"' policyforge
```

Full matched offline evaluation (`finetune.eval_command`, inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`; 3 seeds `303 101 202` on fresh `dev` & `dev-hard`, plus deterministic single-pass `b6`, `screen-v2`, `real-statutes`, and `tool-use` with `--no-prefix-caching`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-gemma --arm both --suite core --seeds 303 101 202 --engine vllm
```

Append `--fixture` for a CPU-only dry-run. One-shot `fresh_blind_v3` evaluation is isolated in `competition/policyforge/scripts/eval_fresh_blind.py` (`fresh_blind_v3.py` SHA-256 `7623f95da35666e150fb3db1ab9d2840e95797bb33a02839c6fc7f09ccbeb586`, suite seal `cb5d0b68f22e4769565bf0847fc9f14d0ff64e65c32f13596a6a6fb5511696e9`).

## What it builds on

- White Circle Halo 1.3.0 SMPO trainer and Gemma-4 MoE support (`https://github.com/whitecircle/halo`).
- `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (`https://huggingface.co/google/gemma-4-26B-A4B-it`).
- Licensed policy sources (eCFR `US-PD`, Catala examples `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only public-sector derivatives) and pinned benchmarks (IFEval, GSM8K, MMLU-Pro, PolicyCompiler, DeonticBench).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not estimate real production reopening rates. Gemma-4 training requires `padding_free: false` under SDPA with `use_liger_kernel: false` and `text_only_model: false`. Matched numerical evaluation requires one consistent GPU backend and container image (`vllm-0.32.0-1.3.0` with `--no-prefix-caching`).

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
