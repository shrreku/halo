# PolicyForge (`ft-hf`): Execution-Verified Policy Compilation on Qwen3-4B (Soup + Diff-KL-SMPO Arm C) & Qwen3.5-9B Causal SMPO Ladder

- **Track:** `ft-hf` (White Circle Halo Competition)
- **Team lead:** `@shrreku`
- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958dc650907174af0554`
- **Published adapter:** [`shreku/policyforge-qwen3-4b-expa-soup-arm-c`](https://huggingface.co/shreku/policyforge-qwen3-4b-expa-soup-arm-c) @ `27df85b17bdcbc547296de096e3c570dc38c09c3` (`sha256: f6dfa7a0...`)
- **Published dataset:** [`shreku/policyforge-qwen3-4b-train-mix-410`](https://huggingface.co/datasets/shreku/policyforge-qwen3-4b-train-mix-410) @ `114029811592c8b2c020a1a5f861352fc5b1a940` (`train_mix_410.jsonl`, `sha256: f073edf7...`)

## Results & Honest Disclosures
- **Qwen3-4B Exp A Soup Arm C (`27df85b1...`):** `dev` 3-seed `0.8085 → 0.8956 (+8.71 pp)`, `real_statutes 0.7505 → 0.8934 (+14.29 pp, p=4.88e-4)`, `dev-hard 0.2401 → 0.2719 (+3.18 pp vs Base, +15.16 pp vs H-020+retry)`, `Tool-Use-80 77/80 (96.3%, 0/32 = 0.0% FAR, p=4.88e-4)`, `B6 342 vs Base 339`.
- **Confirmatory OOD disclosures (`J420`):** `fresh_blind_hard_v4` dipped `0.4740 → 0.4137 / 0.4216 (-6.04 / -5.25 pp)` and `PolicyCompiler@2048` dipped `0.3731 → 0.2189`. Zero Firecrawl provenance is claimed for synthetic `DATA-V6` rows.
- **Parallel Qwen3.5-9B 5-Point Causal SMPO Ladder:** Proved low-SFT likelihood displacement (`csr=0.30` `GSM8K 121→42`), off-policy voice compression (`csr=0.85` `real_statutes 0.8788→0.6788`), and 3× on-policy math-CoT rebalancing (`V9.4 → V9.4b-COTSAFE`: `GSM8K 110→135 (+25)`, `IFEval 39→41`, `tool_use 0.8625→0.9375`, still `-30` vs Base `165`).
