# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-nemotron`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). For `ft-nemotron`, our clean Stage-1 SFT recipe (`competition/policyforge/recipes/nemotron-3.5-lightning-e1-sft.yaml`) trains `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` in Halo 1.3.0 using Attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) + Mamba-2 (`in_proj`, `out_proj`) LoRA (`r=32`, `alpha=64`, `conv1d` excluded, frozen routed experts, `merge_expert_lora_on_save: false`, `max_length: 4096`, `train_on_completions_only: true`, `lr=4.5e-5`) over our 100% `CLEAN_ELIGIBLE` pack (`685` unique chosen-only SFT rows / `705` SMPO pairs from `593` H-018 controls + `48` H-021 tool anchors + `64` C1-verified `counterfactual_overrides_v4`, zero Variant-B phase rows, zero dev-hard adaptation, zero hits across the 22-suite canonical firewall).

## Result

TODO-FINAL `[PENDING_FINAL_LOCK]` drops in the locked Nemotron-3.5-Lightning clean adapter weights and adds the final matched-environment three-seed fresh `dev` and `dev-hard` B1 scores, deterministic single-pass `screen-v2`, `real-statutes`, `B6` (IFEval / GSM8K / MMLU-Pro), and `Tool-Use-80` retention counts, one-shot `fresh_blind_v3` paired receipt, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`.

## How to reproduce

Short smoke (`run.command`, 24 dev amendments at seed 303):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-nemotron/evaluator/scripts/submission_eval.py; fi; eng=$(python -c "import importlib.util; print(\"vllm\" if importlib.util.find_spec(\"vllm\") else \"transformers\")"); exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PF_VLLM_MAMBA_FP32=1 python "$script" smoke --root /tmp/policyforge-ft-nemotron --arm tuned --engine "$eng" "$@"' policyforge
```

Full matched offline evaluation (`finetune.eval_command`, 3 seeds `303 101 202` on fresh `dev` & `dev-hard`, plus deterministic single-pass `b6`, `screen-v2`, `real-statutes`, and `tool-use` with `--no-prefix-caching`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PF_VLLM_MAMBA_FP32=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-nemotron --arm both --suite core --seeds 303 101 202 --engine vllm
```

Append `--fixture` for a CPU-only dry-run. One-shot `fresh_blind_v3` evaluation is isolated in `competition/policyforge/scripts/eval_fresh_blind.py`.

## What it builds on

- White Circle Halo 1.3.0 SFT/SMPO trainers and Nemotron-H support (`https://github.com/whitecircle/halo`).
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24bcc1d289a1950fa9d2b978c47cf903b9`.
- Licensed policy sources (eCFR `US-PD`, Catala `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only public-sector derivatives) and pinned benchmarks.

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not estimate real production reopening rates. Nemotron-H Mamba-2 layers require `conv1d` excluded from LoRA targets and `PF_VLLM_MAMBA_FP32=1` during vLLM evaluation.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
