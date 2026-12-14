# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Published Adapter: [`shreku/policyforge-nemotron-35-lightning-e1-sft`](https://huggingface.co/shreku/policyforge-nemotron-35-lightning-e1-sft) (`c0727af65f8d19d55d6403daa04294561df99807`)
- Published Dataset: [`shreku/policyforge-nemotron-e1-sft-clean`](https://huggingface.co/datasets/shreku/policyforge-nemotron-e1-sft-clean) (`11997739bd7847c80a42e3d6dff4fb5817d13de3`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-nemotron`

## Result

- **Clean E1-SFT (`checkpoint-86`, `s303`):** `dev +2.49 pp`, `real_statutes +7.24 pp`, `dev-hard +7.03 pp`, `B6 +22.8 pp` (honest caveats: single seed, clarification dipped `-37.5 pp`, no sealed `fresh_blind_v5`).
- **Hybrid SSM/Attention Forensics (`J359`):** Freezing Mamba-2 (`r=0`) cut `anchor_jsd` `2.35×` and lifted `IFEval 37 → 41/42`; follow-up V9.4 Attn `r=64` regressed `real_statutes -15.75 pp` & tool FAR `3.1% → 21.9%` and was rejected before `fresh_blind_v5`.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
