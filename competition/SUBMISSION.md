# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`)
- Primary Adapter: `H-018 control s303` (`ee297f2c7b23532e080717f251bd46fc9e977ff237a6590bebdc88899536cb17`, BF16 merge `passed=True`, `cos=0.8382, proj=0.8448`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Best-use tracks: `nebius`, `baseten`
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-mistral`

## Result

Matched offline greedy evaluation (`vllm-0.32.0-1.3.0`, `RTX PRO 6000 WS`, `--no-prefix-caching`, `batch_size=64`; full receipt in [ft-mistral-wave-b-receipt.json](policyforge/evidence/ft-mistral-wave-b-receipt.json)):

| Metric | Base E0 | `H-018 s303` | Δ vs Base |
|---|---:|---:|---:|
| **`dev-hard` 3-Seed Mean B1** (`303/101/202`) | `0.1012` | **`0.2516`** | **`+15.04 pp`** |
| **`real_statutes` B1** (17 statutes) | `0.6186` | **`0.8464`** | **`+22.78 pp`** |
| **`screen_v2` B1** (24 amendments) | `0.4219` | **`0.4948`** | **`+7.29 pp`** |
| **`B6` IFEval (42) / GSM8K (200) / MMLU-Pro (200)** | `30 / 183 / 115` | **`35 / 187 / 118`** | **`+11.9 / +2.0 / +1.5 pp`** |
| **`dev` 3-Seed Mean B1** *(honest caveat)* | `0.9397` | `0.9315` | `-0.82 pp` |
| **`Tool-Use-80` Overall** *(honest caveat; call=100%)* | `0.9875` | `0.9625` | `-2.50 pp` |
| **Sealed 24-AST `fresh_blind_v5`** *(honest disclosure)* | `0.5606` (`inv 6.60%`) | `0.5125` (`inv 4.17%`) | `-4.81 pp` (`CI [-18.24, +5.33] pp`) |
| — `Base + H-020` (`strong_contract` prompt control) | `0.5606` | `0.4528` (`inv 14.93%`) | `-10.78 pp` *(weight tuning beats prompting by `+5.97 pp`)* |

## How to reproduce

```sh
python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-mistral --arm both --suite core --seeds 303 101 202 --engine transformers
```

CPU fixture check:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-mistral --arm both --suite core --seeds 303 101 202 --engine transformers --fixture
```

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
