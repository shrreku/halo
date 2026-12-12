# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-gpt-oss`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). For `ft-gpt-oss`, our `M1-3` recipe (`competition/policyforge/recipes/gpt-oss-20b-m1-3-smpo-lora.yaml`) pairs Halo 1.3.0 Expert+Attention LoRA SMPO with:

1. `competition/policyforge/recipes/harmony_chat_template_training_v2.jinja` (SHA-256 `97d8eb4c38da1c074efa6c2b18228af2894373a26f62d39727174d47bf3ab02d`) so positive tool calls train directly on native token-0 `<|channel|>commentary to=functions.<name> <|constrain|>json` headers while prose/code/clarify/abstain turns train on `<|channel|>final`.
2. `competition/policyforge/policyforge/data_factory/harmony_tool_calls_v3.py`, adding 96 C1-verified Harmony-native positive tool-call contrasts (`128/801` positive tool calls total, zero overlap across the 22-suite canonical firewall).

## Result

TODO-FINAL `[PENDING_FINAL_LOCK]` adds the final locked matched-environment three-seed fresh `dev` and `dev-hard` B1 scores, deterministic single-pass `screen-v2`, `real-statutes`, `B6` (IFEval / GSM8K / MMLU-Pro), and post-`e5089f6` `Tool-Use-80` retention counts, one-shot `fresh_blind_v3` paired receipt, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`.

## How to reproduce

### Container separation (`hopper-1.3.0` training vs `vllm-0.32.0-1.3.0` evaluation)

- **Evaluation image (`extra.eval_image`)**: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× H100/H200 GPU (runs offline with `--no-prefix-caching` / `enable_prefix_caching=False` enforced by `submission_eval.py`, and post-`e5089f6` special-token-preserving `eval_tool_use.py`).
- **Training image (`extra.training_image`)**: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` mounted at `/workspace` (for Halo 1.3.0 GPT-OSS EP MoE SMPO with `merge_expert_lora_on_save: true`).
- **`run.command` image safety**: `run.command` auto-detects whether `vllm` is installed and selects `--engine vllm` or `--engine transformers`.

Short smoke (`run.command`, 24 dev amendments at seed 303):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-gpt-oss/evaluator/scripts/submission_eval.py; fi; eng=$(python -c "import importlib.util; print(\"vllm\" if importlib.util.find_spec(\"vllm\") else \"transformers\")"); exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$script" smoke --root /tmp/policyforge-ft-gpt-oss --arm tuned --engine "$eng" "$@"' policyforge
```

Full matched offline evaluation (`finetune.eval_command`, inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`; 3 seeds `303 101 202` on fresh `dev` & `dev-hard`, plus deterministic single-pass `b6`, `screen-v2`, `real-statutes`, and `tool-use` with `--no-prefix-caching`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-gpt-oss --arm both --suite core --seeds 303 101 202 --engine vllm
```

Append `--fixture` for a CPU-only dry-run. One-shot `fresh_blind_v3` evaluation is isolated in `competition/policyforge/scripts/eval_fresh_blind.py` (`fresh_blind_v3.py` SHA-256 `7623f95da35666e150fb3db1ab9d2840e95797bb33a02839c6fc7f09ccbeb586`, suite seal `cb5d0b68f22e4769565bf0847fc9f14d0ff64e65c32f13596a6a6fb5511696e9`).

## What it builds on

- White Circle Halo 1.3.0 SMPO trainer and GPT-OSS EP MoE support (`https://github.com/whitecircle/halo`).
- `unsloth/gpt-oss-20b-BF16@5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` (`https://huggingface.co/unsloth/gpt-oss-20b-BF16`).
- Licensed policy sources (eCFR `US-PD`, Catala examples `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only public-sector derivatives) and pinned benchmarks (IFEval, GSM8K, MMLU-Pro, PolicyCompiler, DeonticBench).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. Native grouped expert LoRA must be merged into a standalone BF16 checkpoint for vLLM serving (`merge_expert_lora_on_save: true`). Honest regressions on `screen-v2`, `real-statutes`, and tool clarification vs Base E0 are reported alongside `dev-hard` and native Harmony tool-channel recovery.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
