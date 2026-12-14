# Platforms used (PolicyForge project ledger summary)

Reconciled snapshot from `control/ledger.jsonl` (`python3 control/ctl.py budget show`) as of **2026-12-14T07:25Z**.

## Claimed `partner_tracks`

| Platform | Partner track ID | Reconciled spend (Dec 14) | What ran there |
|---|---|---:|---|
| **Modal** | `modal` | **$408.73** across project workspaces (`$229.26` primary + `$179.47` additional workspaces) | Halo LoRA smokes, Qwen3-4B SFT/GRPO/SMPO ablations, Muse-Glimmer-30B `N3-Clean` 2-seed SMPO training & matched vLLM evaluations, and multi-family V8/V9 training runs. |
| **Nebius Token Factory** | `nebius` | **$71.22** | Open-weight teacher inference & C1-verified program synthesis (`DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Nemotron-3-Ultra-550b-a55b`, `GLM-5.4`, `Qwen3.8-27B`, `MiniMax-M3.1-Flash`, `Reflection-Beam`, `openai/gpt-oss-120b`; **5,568** C1-verified programs). |
| **Baseten** | `baseten` | **$105.28** | Open-weight teacher inference (`DeepSeek-V4-Flash`, `DeepSeek-V4.1-Flash`, `Kimi-K3`, `Kimi-K3.1-Pro`, `Reflection-Beam-1.0`; **4,193** C1-verified programs). |

## Other compute and API platforms (not claimed in `ft-meta` `partner_tracks`)

| Platform | Reconciled spend (Dec 14) | What ran there |
|---|---:|---|
| **Hugging Face Jobs** | **147.60 credits** | Halo training and matched vLLM evaluations across Muse-Glimmer-30B, Qwen3-4B, and Ministral-3-8B. |
| **Vast.ai (`spot` / On-Demand)** | **$58.00** | Official Check #8 3-seed matched release evaluations, prospective sealed 24-AST `fresh_blind_v5` + `Base + H-020` controls, and on-policy K=8 harvest/training runs on 96 GB `RTX_PRO_6000_WS`. |
| **Google Colab (Ultra / Pro)** | **502.67 CU** | Matched offline vLLM screening gates, Ministral-3-8B `H-018` 2-seed replication, and causal SMPO ladder ablations. |
| **NVIDIA Brev** | **$99.59** | Multi-GPU Halo training and online DAPO/MaxRL experiments. |
| **OpenAI** | **$34.63** | Compile-once frontier baselines, blind adjudication of sealed real-statutes fixtures, and upstream QA verification (`gpt-6.2-sol`, `gpt-6-luna`). |
| **OpenRouter** | **$11.07** | Frontier teacher sampling and open-weight baselines (1,880 C1-verified open-weight programs). |
| **Firecrawl / Tavily** | **680 / 340 credits** | Public-sector statute discovery and real-world policy sourcing (eCFR, State of Maine, City of Phoenix, Catala, OPA). |
| **Lightning / SubQ / Daytona / Nebius Cloud / White Circle** | **$24.07 / $20.62 / $2.48 / $4.14 / $0.25** | Supplementary GPU runs, internal diagnostic baselines, sandbox checks, and feasibility probes (White Circle did not score training rewards for submitted `ft-meta` weights). |
