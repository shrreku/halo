# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`)
- Published Adapter: [`shreku/policyforge-gptoss-20b-m1-3-harmony`](https://huggingface.co/shreku/policyforge-gptoss-20b-m1-3-harmony) (`a327ad234e641ea90994f48d6d43e51d2a6ddf5d`)
- Published Dataset: [`shreku/policyforge-gptoss-m1-3-harmony-data`](https://huggingface.co/datasets/shreku/policyforge-gptoss-m1-3-harmony-data) (`a57f251b7dfb332742b5739a21cc48d226406f82`)
- Base commit: `d18283633f241412d888c2d9a3c3858698be38bd` (Halo 1.3.0)
- Team lead: @shrreku
- Branch of the public fork that holds the final code: `sub/ft-gpt-oss`

## Result

- **M1-3 Harmony-Native 2-Seed SMPO (`s303 941169ab...`, `s101 e1c94fd4...`):** rescued `Tool-Use-80` from `0.3250` (M1-1) → `0.5375` (M1-2) → `0.8625` (`s303`) / `0.8750` (`s101`, token-0 `<|channel|>commentary` calls `0/48 → 47/48 & 48/48`), lifted `dev-hard` to `0.3943 (+15.00 pp SIG+ p=0.0125; s101 0.4125)`, `dev 3-seed` `0.9425` (`100%` exec), `periodic-probe-48` `0.8160`, and `B6` macro `0.8103`.
- **Honest disclosures:** M1-3 metrics come from the Modal evaluation campaign (`J312`); matched deterministic `unsloth/gpt-oss-20b-BF16` Base E0 scored `fresh_blind_v5=0.7488` (`Base+H-020=0.7844`, `tool_use=0.9000`); a follow-up BF16 V9.4 run whose harvest stripped `<|channel|>analysis` collapsed `tool_use` to `0.4375` and was cleanly rejected.

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
