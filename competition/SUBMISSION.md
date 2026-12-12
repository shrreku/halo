# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (`5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, stock 3-pass looped architecture)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-inkling`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). For `ft-inkling`, our clean concise Stage-1 SFT recipe (`competition/policyforge/recipes/inkling2-mini-e1-sft-clean.yaml`, compliant with `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`) trains stock 3-pass `thinkingmachines/Inkling-2-Mini` in Halo 1.3.0 using text-tower attention `.linear` LoRA (`r=16`, `alpha=32`, including `relative_position_bias.linear`, frozen experts, `moe_balancing: none`, pinned chat template `competition/policyforge/recipes/inkling2-chat-template-pinned.jinja` with `Thinking effort level: 0`, `max_length: 2560`, `packing: false`, `train_on_completions_only: true`, `lr=2e-5`) over our 100% `CLEAN_ELIGIBLE` pack (`685` unique chosen-only rows from `593` H-018 controls + `48` H-021 tool anchors + `64` C1-verified `counterfactual_overrides_v4`, zero phase rows, zero dev-hard adaptation, zero hits across the 22-suite canonical firewall).

## Result

TODO-FINAL `[PENDING_FINAL_LOCK]` drops in the locked Inkling-2-Mini clean adapter weights and adds the final matched-environment three-seed fresh `dev` and `dev-hard` B1 scores, deterministic single-pass `screen-v2`, `real-statutes`, `B6` (IFEval / GSM8K / MMLU-Pro), and `Tool-Use-80` retention counts, one-shot `fresh_blind_v3` paired receipt, measured smoke runtime (`run.minutes`), and public evidence paths matching `competition/submission.yaml`.

## How to reproduce

Short smoke (`run.command`, 24 dev amendments at seed 303):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-inkling/evaluator/scripts/submission_eval.py; fi; eng=$(python -c "import importlib.util; print(\"vllm\" if importlib.util.find_spec(\"vllm\") else \"transformers\")"); exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$script" smoke --root /tmp/policyforge-ft-inkling --arm tuned --engine "$eng" "$@"' policyforge
```

Full matched offline evaluation (`finetune.eval_command`, 3 seeds `303 101 202` on fresh `dev` & `dev-hard`, plus deterministic single-pass `b6`, `screen-v2`, `real-statutes`, and `tool-use`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-inkling --arm both --suite core --seeds 303 101 202 --engine transformers
```

Append `--fixture` for a CPU-only dry-run. One-shot `fresh_blind_v3` evaluation is isolated in `competition/policyforge/scripts/eval_fresh_blind.py`.

## What it builds on

- White Circle Halo 1.3.0 SFT trainer and Inkling-2-Mini looped-transformer support (`https://github.com/whitecircle/halo`).
- `thinkingmachines/Inkling-2-Mini@5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`.
- Licensed policy sources (eCFR `US-PD`, Catala `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`, facts-only public-sector derivatives) and pinned benchmarks.

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not estimate real production reopening rates. Stock 3-pass Inkling-2-Mini requires verified `<|content_model_end_sampling|>` EOS handling (distinct from channel delimiter `<|end_message|>`) and text-only `.linear` LoRA targets under transformers 5.24+.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
