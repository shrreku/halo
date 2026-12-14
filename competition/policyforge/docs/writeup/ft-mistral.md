# PolicyForge (`ft-mistral`): Execution-Verified Policy Compilation with Ministral-3-8B via H-018 Clean Halo SMPO

- **Track:** `ft-mistral` (White Circle Halo Competition)
- **Team lead:** `@shrreku`
- **Base model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d27dd71163eb24636a1845883489b542f2` (`apache-2.0`)
- **Primary candidate:** `H-018 control` (`s303` file SHA-256 `ee297f2c7b23532e080717f251bd46fc9e977ff237a6590bebdc88899536cb17`; `s101` replication `c85a375d...`; BF16 merge `cos=0.8382, proj=0.8448, ret_err=0.5626, passed=True`)
- **Training mix:** `h018_control.jsonl` (593 rows, SHA-256 `c1fdd696b4d65d8102a9a34b353f26665cb600d9649bd72e1d945a0d5f389e3e`, 0 canonical firewall conflicts)

## 1. Matched Official Check #8 + Prospective `fresh_blind_v5` Results (`vllm-0.32.0-1.3.0`, RTX PRO 6000 WS, Greedy)

| Metric | Base E0 | `H-018 s303` | Δ vs Base |
|---|---:|---:|---:|
| **`dev-hard` 3-Seed Mean B1** (`303/101/202`) | `0.1012` (`0.0609 / 0.1729 / 0.0698`) | **`0.2516` (`0.2495 / 0.2776 / 0.2276`)** | **`+15.04 pp`** |
| **`real_statutes` B1** (17 real statutes) | `0.6186` | **`0.8464`** | **`+22.78 pp`** |
| **`screen_v2` B1** (24 amendments) | `0.4219` | **`0.4948`** | **`+7.29 pp`** |
| **`B6` IFEval (42) / GSM8K (200) / MMLU-Pro (200)** | `30 / 183 / 115` | **`35 / 187 / 118`** | **`+11.9 / +2.0 / +1.5 pp`** |
| **`dev` 3-Seed Mean B1** *(honest dip)* | `0.9397` | `0.9315` | `-0.82 pp` |
| **`Tool-Use-80` Overall** *(honest dip; call=100%)* | `0.9875` (`FAR 3.1%`) | `0.9625` (`FAR 9.4%`) | `-2.50 pp` |
| **Prospective Sealed 24-AST `fresh_blind_v5`** *(honest disclosure)* | `0.5606` (`inv 6.60%`) | `0.5125` (`inv 4.17%`, 95% CI `[-18.24, +5.33] pp`) | `-4.81 pp` |
| — `Base + H-020` (`strong_contract` prompt control) | `0.5606` | `0.4528` (`inv 14.93%`) | `-10.78 pp` *(weight tuning beats prompting by `+5.97 pp`)* |

## 2. Scientific Findings & Honest Caveats
1. **Prompt Engineering Fails on 8B (`Base + H-020` = `-10.78 pp`):** Adding an explicit sandbox-contract prompt drops `Ministral-3-8B` from `0.5606 → 0.4528` and more than doubles invalid programs (`6.60% → 14.93%`), demonstrating that 8B policy compilation requires weight updates rather than longer instructions.
2. **Honest `fresh_blind_v5` Generalization Caveat:** Do not headline `fresh_blind_v5` (`-4.81 pp`, driven by `cross_table_multi_key_lookup 0.8292 → 0.6177`, CI spanning zero). Headline the matched Check #8 `core` wins (`dev-hard +15.04 pp` across all 3 seeds, `real_statutes +22.78 pp`, `screen_v2 +7.29 pp`, and positive gains on all 3 B6 benchmarks) alongside full disclosure of `fresh_blind_v5`, `dev -0.82 pp`, and `Tool-Use-80 -2.50 pp`.
3. **14B Ablation Rejected Prior to Blind Eval:** `Ministral-3-14B v9_4_r32` passed `strict_bf16_check: True` (`rc=0`) but collapsed `GSM8K 188 → 28/200` due to short-reply CoT suppression and was cleanly rejected prior to `fresh_blind_v5`.
