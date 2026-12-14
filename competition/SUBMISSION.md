# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (`5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`, stock 3-pass `P=3`)
- Published Adapter: [`shreku/policyforge-inkling2-mini-egca-cispo-v2`](https://huggingface.co/shreku/policyforge-inkling2-mini-egca-cispo-v2) (`dcbbbd6c83741b1e965d7d4910eb190066d6b31f`)
- Published Dataset: [`shreku/policyforge-inkling-egca-v2-data`](https://huggingface.co/datasets/shreku/policyforge-inkling-egca-v2-data) (`1fd5693954897fd27ae13eccedbdaafec72ecb4a`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-inkling`

## Result

Matched H100 NVL `vllm-0.34.0rc1.dev1133` 3-seed results for `EGCA-CISPO v2 s303` (`855225a4...`, `J431`):
- `real_statutes 1.0000`, `screen_v2 0.7448`, `GSM8K 138 → 143 (+5)`, `Tool-Use-80 FAR 0.0%`, with honest regressions `dev 0.9605 → 0.9577 (-0.28 pp)`, `dev-hard 0.7608 → 0.7052 (-5.56 pp)`, `IFEval 32 → 31`, `MMLU-Pro 100 → 95`.
- Forensic contribution: proved 97.8% BF16 ULP delta attenuation (`proj=0.0662`) on tiny 24-step RL updates and solved it `13.4×` (`proj=0.8900, strict_bf16_check PASSED`) in follow-up `v9_4_r32` (held due to GSM8K `148 → 117`).

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
