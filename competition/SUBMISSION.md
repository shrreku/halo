# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-31B-it` (`842da3794eaa0b77d5f08bae87a17459d91ff475`)
- Published Adapter: [`shreku/policyforge-gemma4-31b-v94-r32`](https://huggingface.co/shreku/policyforge-gemma4-31b-v94-r32) (`fe88e28f67a7c787aeb6e3f312e71592fec1b83f`)
- Published Dataset: [`shreku/policyforge-v94-onpolicy-gemma4`](https://huggingface.co/datasets/shreku/policyforge-v94-onpolicy-gemma4) (`bc1872ac2d4a30e60882debaaeea0a9f03dd7084`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-gemma`

## Result

Matched Check #8 screen evaluation (`vllm-0.32.0-1.3.0`, RTX PRO 6000 WS, greedy, `--no-prefix-caching`):
- **`Tool-Use-80`:** `0.8875 → 0.9625 (+7.50 pp, 6W/0L, McNemar p=0.03125 SUPERIOR)`; **FAR `28.13% → 9.38% (-18.75 pp, SUPERIOR)`**; call accuracy `100% (48/48)`.
- **`dev`:** `0.9896 → 1.0000 (+1.04 pp)`; **`real_statutes`:** `1.0000 → 1.0000`; **`IFEval`:** `42/42`; **`MMLU-Pro`:** `160 → 163/200`.
- **Honest caveats:** single seed (`s303`), `GSM8K 195 → 192 (p=0.25)`, `screen_v2 0.7500 → 0.7344 (-1.56 pp)`, `dev-hard@2048 0.9400 → 0.8420 (-9.80 pp)`.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
