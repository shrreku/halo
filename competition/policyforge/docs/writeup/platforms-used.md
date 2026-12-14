# Platforms used (PolicyForge project ledger summary)

Reconciled snapshot from `control/ledger.jsonl` (`python3 control/ctl.py budget show`) as of **2026-12-14T07:45Z**.

| Platform | Reconciled spend (Dec 14) | What ran there |
|---|---:|---|
| **Nebius Token Factory** (`nebius`) | **$71.22** | Open-weight C1-verified teacher program synthesis (5,568 verified programs). |
| **Baseten** (`baseten`) | **$105.28** | Open-weight DeepSeek / Kimi / Beam teacher inference (4,193 verified programs). |
| **Vast.ai** | **$58.00+** | On-policy K=8 harvest, Dense 31B Attn+MLP Halo SMPO training, and matched `vllm-0.32.0-1.3.0` Check #8 evaluation on 96 GB `RTX_PRO_6000_WS`. |
| **Modal / HF Jobs / Brev / Colab** | **$408.73 / 147.60 cr / $99.59 / 502.67 CU** | Multi-track Halo training and ablations across the 7-track PolicyForge campaign. |
| **OpenAI / OpenRouter / Firecrawl / Tavily** | **$34.63 / $11.07 / 680 cr / 340 cr** | Frontier baselines, sealed real-statutes adjudication, upstream QA verification, and public statute sourcing. |
