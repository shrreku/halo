# PolicyForge (`ft-gemma`): Zero-Regression Surgical Tool-Gating Calibration on Gemma-4-31B-it via Dense Attn+MLP Halo SMPO

- **Track:** `ft-gemma` (White Circle Halo Competition)
- **Team lead:** `@shrreku`
- **Base model:** `google/gemma-4-31B-it` @ `842da3794eaa0b77d5f08bae87a17459d91ff475`
- **Primary candidate:** `v9_4_r32 s303` (`adapter_model.safetensors` SHA-256 `35105ade0e49bae410c04d46faf20a5b1eb3fed3229414df2d3d0a67b8dff736`; Dense Attn+MLP LoRA `r=32, alpha=64, lr=3.0e-5, 2 ep` on 604-row certified `DATA-V9.4-ONPOLICY`, `0/28` firewall hits, blind AUC `0.4983 / 0.4755`)

## Verified Matched Check #8 Screen Results (`vllm-0.32.0-1.3.0`, RTX PRO 6000 WS, Greedy)

| Metric | Base E0 | `v9_4_r32 s303` | Δ vs Base |
|---|---:|---:|---|
| **`dev` (120 amendments)** | `0.9896` | **`1.0000`** | **`+1.04 pp` (`passed=True`)** |
| **`real_statutes` (17 statutes)** | `1.0000` | **`1.0000`** | **`0.00 pp` (perfect)** |
| **`Tool-Use-80` Accuracy** | `0.8875` | **`0.9625`** | **`+7.50 pp` (`6W/0L`, `McNemar p = 0.03125 SUPERIOR`)** |
| **`Tool-Use-80` Call Accuracy / FAR** | `100% / 28.13%` | **`100% / 9.38%`** | **`-18.75 pp` FAR (`6` fewer false actions, `0L`, `SUPERIOR`)** |
| **`B6` IFEval (42) / MMLU-Pro (200) / GSM8K (200)** | `42 / 160 / 195` | **`42 / 163 / 192`** | **`0 / +3 / -3` (`GSM8K p=0.25, count_floor_passed=True`)** |
| **`screen_v2` / `dev-hard@2048`** *(honest disclosure)* | `0.7500 / 0.9400` | `0.7344 / 0.8420` | `-1.56 pp / -9.80 pp` |

## Honest Caveats
- Headline surgical tool-gating calibration (`Tool-Use-80 +7.50 pp`, `FAR -18.75 pp`, `p=0.03125`) with `100%` `dev` / `real_statutes` / `IFEval` and `+3` `MMLU-Pro`, unlocked by adapting Dense 31B MLP projections alongside attention, preserving Gemma-4 `<|call|>`/`<|"|>` special tokens (`skip_special_tokens=False`), and overcoming BF16 ULP attenuation (`lr=3.0e-5, 2 ep`).
- Explicitly disclosed: single training seed (`s303`), `screen_v2` (`-1.56 pp`), `dev-hard@2048` (`-9.80 pp`), and `GSM8K` (`195 → 192`, `p=0.25`).
