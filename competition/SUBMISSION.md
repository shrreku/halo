# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
- Published Adapter: [`shreku/policyforge-qwen3-4b-expa-soup-arm-c`](https://huggingface.co/shreku/policyforge-qwen3-4b-expa-soup-arm-c) (`27df85b17bdcbc547296de096e3c570dc38c09c3`)
- Published Dataset: [`shreku/policyforge-qwen3-4b-train-mix-410`](https://huggingface.co/datasets/shreku/policyforge-qwen3-4b-train-mix-410) (`114029811592c8b2c020a1a5f861352fc5b1a940`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-hf`

## Result

- **Qwen3-4B Exp A Soup Arm C (`27df85b1...`):** `dev` 3-seed `0.8085 → 0.8956 (+8.71 pp)`, `real_statutes 0.7505 → 0.8934 (+14.29 pp, p=4.88e-4)`, `dev-hard 0.2401 → 0.2719 (+3.18 pp)`, `Tool-Use-80 96.3% (0/32 = 0.0% FAR, p=4.88e-4)`, `B6 342 vs Base 339`.
- **Honest disclosures:** Confirmatory `fresh_blind_hard_v4` dipped (`0.4740 → 0.4137 / 0.4216`, `J420`) and `PolicyCompiler@2048` dipped (`0.3731 → 0.2189`). Our parallel `Qwen3.5-9B` 5-point SMPO causal ladder (`V9.4 → V9.4b-COTSAFE`) recovered `+25` GSM8K items (`110 → 135/200`) but remained below Base `165/200`.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
