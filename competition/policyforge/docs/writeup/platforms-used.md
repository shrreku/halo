# Platforms used (PolicyForge project ledger summary)

Reconciled snapshot from `control/ledger.jsonl` (`python3 control/ctl.py budget show`) as of **2026-12-14T07:25Z**.

## Claimed `partner_tracks` (`ft-mistral`)

| Platform | Partner track ID | Reconciled spend (Dec 14) | What ran there |
|---|---|---:|---|
| **Nebius Token Factory** | `nebius` | **$71.22** | Open-weight teacher inference & surgical repair synthesis (`openai/gpt-oss-120b`, DeepSeek, Kimi, Nemotron, GLM, Qwen; 5,568 C1-verified programs). |
| **Baseten** | `baseten` | **$105.28** | Open-weight DeepSeek / Kimi / Beam teacher inference (4,193 C1-verified programs). |

## Other compute and API platforms (not claimed in `ft-mistral` `partner_tracks`)

| Platform | Reconciled spend (Dec 14) | What ran there |
|---|---:|---|
| **Google Colab (Ultra / Pro)** | **502.67 CU** | `Ministral-3-8B H-018` 2-seed SMPO replication and offline vLLM screening gates. |
| **Vast.ai (`spot` / On-Demand)** | **$58.00** | Official Check #8 3-seed matched release evaluation + prospective sealed 24-AST `fresh_blind_v5` + `Base + H-020` control on On-Demand `RTX_PRO_6000_WS`. |
| **Modal / HF Jobs / NVIDIA Brev** | **$408.73 / 147.60 cr / $99.59** | Multi-track Halo training and ablations across the broader 7-track PolicyForge campaign. |
| **OpenAI / OpenRouter / Firecrawl / Tavily** | **$34.63 / $11.07 / 680 cr / 340 cr** | Frontier baselines, sealed real-statutes adjudication, upstream QA verification, and public statute sourcing. |
