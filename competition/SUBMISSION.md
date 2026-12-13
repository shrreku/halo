# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (`5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, stock 3-pass looped architecture)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `openrouter`, `firecrawl`, `white-circle`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-inkling`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). For `ft-inkling`, our zero-SFT Trace-RL CISPO recipe (`competition/policyforge/recipes/inkling2-mini-egca-cispo-v2.yaml`) trains stock 3-pass `thinkingmachines/Inkling-2-Mini` in Halo 1.3.0 using text-tower attention `.linear` LoRA (`r=16`, `alpha=16`, including `relative_position_bias.linear`, NoRA init, EMA decay `0.95`, frozen experts, `moe_balancing: none`, `max_steps: 24`, `lr: 1e-5`, Anchor-KL `0.04` on 64 clean anchors) over 22 execution-verified integer-cents frontier groups (`frontier_int_cents_egca_v2.jsonl`, SHA `0bf187f69c2f...`), replicated across two seeds (`s303 855225a4...` / `s101 0251d946...`).

## Result

Matched offline official Check #8 evaluation on 1× NVIDIA H100 NVL (`public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133`, commit `540d806fc33396f391ba8756b858d3ee1ca5627d`, `batch_size=48`, `max_new_tokens=1024`, exact template `7f10e01ceebb2c1efd824cd02489ecba9cabadd483e62871fa6963f739bdace6`, `1479.8s` Base / `1536.1s` Tuned) yields an **honest HOLD / regression** for the merged-BF16 export of `egca-cispo-v2 s303`:

| Suite | Base E0 | Tuned `s303` (merged BF16) | Delta |
|---|---:|---:|---:|
| Fresh `dev` (3-seed mean: 303/101/202) | `0.9605` (`0.9752`/`0.9611`/`0.9451`) | `0.9577` (`0.9595`/`0.9507`/`0.9629`) | `-0.28 pp` |
| Fresh `dev-hard` (3-seed mean: 303/101/202) | `0.7608` (`0.7505`/`0.7151`/`0.8167`) | `0.7052` (`0.7115`/`0.6839`/`0.7203`) | `-5.56 pp` |
| Sealed `screen-v2` (24 amendments) | `0.7448` | `0.7448` | `+0.00 pp` |
| Sealed `real-statutes` (17 amendments) | `1.0000` | `1.0000` | `+0.00 pp` |
| B6 `IFEval` (42) / `GSM8K` (200) / `MMLU-Pro` (200) | `32/42` · `138/200` · `100/200` | `31/42` · `143/200` · `95/200` | `-1` · `+5` · `-5` |
| `Tool-Use-80` primary (FAR) | `0.3750` (`30/80`, `0/48` calls, `FAR 0.0000`) | `0.3750` (`30/80`, `0/48` calls, `FAR 0.0000`) | `+0.00 pp` |
| `Tool-Use-80` post-hoc native-frame sensitivity *(non-primary)* | `0.8375` (`67/80`, `41/48` calls, `FAR 5/32`) | `0.8500` (`68/80`, `41/48` calls, `FAR 4/32`) | `+1.25 pp` *(post-hoc only)* |

**Audit notes & limitations:**
1. **Independent HOLD gate:** Matched official `dev303` (`0.9752 → 0.9595`, `-1.57 pp`) independently breaches the `-0.5 pp` preregistered `dev` gate, and 3-seed `dev-hard` dropped `-5.56 pp`.
2. **Merge & cross-run confounding:** BF16 merge verification recorded relative L2 error `mean_delta_retention_err=0.9776` (`||actual_bf16_delta - delta_w||_2 / ||delta_w||_2`; `mean_delta_proj_ratio=0.0662`, `mean_delta_cosine=0.2207`, `mean_nonzero_delta_frac=0.0244`). Because both the prior `modal6` evaluation and this official `H100_NVL` evaluation merged the same `855225a4` adapter to BF16 across 120 tensors (and the shared backend already adds final-channel prefill for non-tool prompts), cross-run differences remain confounded across template hash, runtime, batch size, stop handling, merge implementation, and 3-seed aggregation rather than isolated to a single factor.
3. **Tool-Use-80 parser limitation:** Primary `policyforge/eval/tool_use.py` misses pinned Inkling native tool frames, yielding `0/48` calls on both arms (`30/80` each). A symmetric post-hoc strict native-frame sensitivity check on the receipt-verified prediction files (`channels.json`) scores `67/80` Base vs `68/80` Tuned (`41/48` executable calls each, `FAR 5/32` vs `4/32`). Original primary scores remain primary; this sensitivity check neither rescues `dev`/`dev-hard` nor establishes a tool-use gain. Track remains in **HOLD** (`final_review: false`) pending owner disposition and public artifact URLs (`TODO-FINAL [PENDING_FINAL_LOCK]`).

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
