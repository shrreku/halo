# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Published Adapter: [`shreku/policyforge-muse-glimmer-30b-n3-clean`](https://huggingface.co/shreku/policyforge-muse-glimmer-30b-n3-clean) (`4faafe53b2de549e5fa3fca89d65ffef5b5cab8c`)
- Published Training Dataset: [`shreku/policyforge-n3-clean-atem-native`](https://huggingface.co/datasets/shreku/policyforge-n3-clean-atem-native) (`42f6e3f2f1ad4f3ec7eb389275e832829aa31bb4`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `modal`, `nebius`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-meta`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). We post-train `Muse-Glimmer-30B` in Halo 1.3.0 using length-normalized SMPO (`chosen_sft_ratio=1.0, beta=1.0, target_margin=0.4, r=64, alpha=128`) over our 801-row `N3-Clean` ATEM-native preference pack (zero canonical firewall conflicts, 128 native `to=<tool>` ATEM positive tool-calling and clarify/abstain triplets), independently replicated across two seeds (`s303` and `s101`).

## Result

Matched offline greedy evaluation (`vllm-0.32.0-1.3.0`, `RTX PRO 6000 WS`, `--no-prefix-caching`, `batch_size=64`, `max_new_tokens=1024`; full receipt in [ft-meta-wave-a-receipt.json](policyforge/evidence/ft-meta-wave-a-receipt.json)):

| Metric | Base E0 | `N3-Clean s303` | `N3-Clean s101` | 2-Seed Mean Δ |
|---|---:|---:|---:|---:|
| **Sealed 24-AST `fresh_blind_v5` Macro B1** | `0.8241` | **`0.9054` (`+8.13 pp`)** | **`0.8830` (`+5.89 pp`)** | **`+7.01 pp`** |
| **`dev-hard` 3-Seed Mean B1** (`303/101/202`) | `0.4257` | **`0.5071` (`+8.14 pp`)** | **`0.6431` (`+21.74 pp`)** | **`+14.94 pp`** |
| **`dev` 3-Seed Mean B1** (`303/101/202`) | `0.9894` | **`0.9936` (`+0.42 pp`)** | `0.9872` (`-0.22 pp`) | `+0.10 pp` |
| **`real_statutes` B1** (17 statutes) | `0.9915` | **`1.0000`** | **`1.0000`** | **`+0.85 pp`** |
| **`screen_v2` B1** *(honest caveat)* | `0.7708` | `0.7656` (`-0.52 pp`) | `0.7240` (`-4.69 pp`) | `-2.60 pp` |
| **`Tool-Use-80` Overall** (`FAR / Clarify`) | `0.9375` (`9.4% / 81.3%`) | **`0.9875` (`0.0% / 100%`)** | **`0.9875` (`0.0% / 100%`)** | **`+5.00 pp`** |
| **`B6` IFEval (42) / GSM8K (200) / MMLU-Pro (200)** | `36 / 178 / 137` | **`42 / 190 / 149`** | **`39 / 190 / 154`** | **`+10.7 / +6.0 / +7.3 pp`** |

**Prompt-vs-Weight Disentanglement Control (`Base + H-020`):** Under our non-primary `strong_contract` prompt, unmodified Base reaches `fresh_blind_v5 = 0.9366` (`reopen_recall=0.9514, FAR=0.0187, invalid=0.0`). `N3-Clean` internalizes `+7.01 pp` directly into weights under the standard zero-hint prompt while adding weight-only gains on Tool-Use-80 (`0.0% FAR`), B6 (`IFEval/GSM8K/MMLU-Pro`), and `dev-hard`.

## How to reproduce

- **Evaluation image (`extra.eval_image`):** `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× 96 GB GPU (`--no-prefix-caching`).
- **Training image (`extra.training_image`):** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` mounted at `/workspace`.
- **`run.command`:** automatically selects `--engine vllm` inside `vllm-0.32.0-1.3.0` or `--engine transformers` inside `hopper-1.3.0`.

Short smoke (`run.command`, 24 dev amendments at seed 303, ~4.5 min):

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-meta/evaluator/scripts/submission_eval.py; fi; eng=$(python -c "import importlib.util; print(\"vllm\" if importlib.util.find_spec(\"vllm\") else \"transformers\")"); exec python "$script" smoke --root /tmp/policyforge-ft-meta --arm tuned --engine "$eng" "$@"' policyforge
```

Full matched offline evaluation (`finetune.eval_command`):

```sh
python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-meta --arm both --suite core --seeds 303 101 202 --engine vllm
```

CPU fixture verification (`extra.fixture_command`):

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-meta --arm both --suite core --seeds 303 101 202 --fixture
```

## What it builds on

- White Circle Halo 1.3.0 SMPO trainer and Muse-Glimmer model support (`https://github.com/whitecircle/halo`).
- `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7` (`https://huggingface.co/meta-models/Muse-Glimmer-30B`).
- Licensed policy sources (eCFR `US-PD`, Catala examples `Apache-2.0`, OPA Gatekeeper Library `Apache-2.0`) and pinned evaluation benchmarks (IFEval, GSM8K, MMLU-Pro, PolicyCompiler, DeonticBench).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not measure production reopening rates. `screen_v2` dipped slightly (`-0.52 / -4.69 pp`) and `sparse_distractor_schemas` on `fresh_blind_v5` dipped (`-6.56 / -1.46 pp`). Disclosed `Base + H-020` strong-contract prompting reaches `0.9366` on `fresh_blind_v5` without weight changes.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
