---
license: other
license_name: mixed-source-terms
language:
- en
pretty_name: PF-RealWorld
tags:
- policy-compilation
- preference-learning
- distillation
- white-circle-halo-competition
---

# PF-RealWorld

PF-RealWorld was prepared for the **White Circle Halo Competition**. Each example models rule compilation and case-reopening decisions after a written policy amendment: given a policy version and a public fact schema, a compiler emits one restricted-Python `decide(case)` program, and execution in the PolicyForge C1 sandbox against ground-truth witnesses supplies the label. This is research data for training and evaluating policy compilers; it is not legal advice and must not be used for legal determinations.

## Configurations

| Config | Rows (NYPL-free) | Description |
|---|---:|---|
| `amendments` | 642 | Train-only old and new policy versions, C1-executable reference rules, paired changed/unchanged fact patterns, and embedded source provenance (14 NYPL amendments withheld). |
| `glimmer-preferences` | 534 | Halo SMPO/DPO preference pairs (`prompt`, `chosen`, `rejected`) from Muse-Glimmer-30B rollouts and execution-guided surgical repairs (24 NYPL-derived pairs withheld). |
| `qwen-preferences` | 1,548 | Halo SMPO/DPO preference pairs from Qwen3-4B rollouts, surgical repairs, and audited synthetic pairs (17 NYPL-derived pairs withheld). |
| `glimmer-sdpo` | 9,808 | Offline self-distillation (`messages`, `passed`, `answer` counterexamples, `solution` verified program) for Muse-Glimmer-30B (216 NYPL-derived rows withheld). |
| `qwen-sdpo` | 3,100 | Balanced offline self-distillation rows for Qwen3-4B (69 NYPL-derived rows withheld). |
| `teacher-pool-verified` | 11,641 | C1-verified open-weight teacher programs across 17 teacher configurations on Nebius, Baseten, and OpenRouter covering 1,267/1,284 NYPL-free amendment versions; every row carries `generated_with`, `messages`, `program`, and joined `source_provenance`. |

`receipt.json` records exact SHA-256 hashes, row counts, withheld counts, per-generator counts, and the 12-suite offline overlap firewall results. `provenance/<config>.jsonl` maps each exported row to its source run, generator list, and amendment provenance. Only files whose SHA-256 matches a training run receipt reproduce that checkpoint byte-for-byte.

## Source rights and attribution

| Source | Applicable terms |
|---|---|
| eCFR | U.S. federal government text, public domain in the U.S. (`US-PD`). Source URLs carry the snapshot date and section. [17 U.S.C. § 105](https://www.govinfo.gov/content/pkg/USCODE-2024-title17/html/USCODE-2024-title17-chap1-sec105.htm) |
| EUR-Lex | EU legal-document reuse under Decision 2011/833/EU, subject to the item's notice. CC0 applies to EUR-Lex metadata. EU-owned editorial and consolidated texts are CC BY 4.0. (0 rows in this snapshot.) [EUR-Lex legal notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en) |
| Catala examples | `Apache-2.0` at pinned commit `cf4c5ea4143f9f9c759628dd4bf94fd29bcdc4f0`. [Catala examples](https://github.com/CatalaLang/catala-examples) |
| OPA Gatekeeper Library | `Apache-2.0` at pinned commit `3bd01e21dc385f083a555572168125f15a72f9c8`. [Gatekeeper Library](https://github.com/open-policy-agent/gatekeeper-library) |
| PolicyForge blueprints | Team-authored synthetic blueprints released under `CC0-1.0`. |
| Web policy pages (Tavily discovery, Firecrawl scrape) | State of Maine (4 amendments) and City of Phoenix (6 amendments) are labeled `source-terms: <owner>, facts-only derivative` (open-weight models synthesized amendments from published fee/fine/rule facts; URL and retrieval date recorded on every row). All 14 New York Public Library (NYPL) amendments and every preference, SDPO, and teacher-pool row derived from them are withheld from this public release because some NYPL versions retained source prose (see `receipt.json`: `withheld_amendment_ids`, `rights_withheld_rows`). |

## Teacher pool generators and provider terms

Every row in `teacher-pool-verified` passed deterministic C1 sandbox execution against freshly sampled changed/unchanged ground-truth witnesses and lists its exact generator(s) in `generated_with`. To keep the public Hugging Face release open-weight clean, closed/proprietary API teacher outputs collected during internal diagnostic benchmarking (`openai:gpt-6-luna`, `openai:gpt-6.2-astra`, `openai:gpt-6.2-sol`, `subq:subq-savant-1.4`, `openrouter:anthropic/claude-fable-5.2`, `openrouter:anthropic/claude-opus-5.5`, `openrouter:google/gemini-4-carbon`, and proprietary OpenRouter tiers `openrouter:qwen/qwen4-max`, `openrouter:minimax/minimax-m4`, `openrouter:xiaomi/mimo-v2.6-pro`; 2,999 verified rows total) are withheld from the default public export and itemized in `receipt.json`.

| Provider | Included open-weight models (`generated_with`) | Applicable provider & model terms |
|---|---|---|
| **Nebius Token Factory** | `deepseek-ai/DeepSeek-V4-Pro-0813`, `moonshotai/Kimi-K3.1-Pro` (thinking & `@no-thinking`), `nvidia/Nemotron-3-Ultra-550b-a55b` (thinking & `@no-thinking`), `zai-org/GLM-5.4`, `meta-models/muse-spark-open`, `Qwen/Qwen3.8-27B@no-thinking`, `MiniMaxAI/MiniMax-M3.1-Flash`, `reflection/beam` (plus `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` in `amendments`/preferences) | Nebius Token Factory Terms of Service; outputs subject to each upstream open-weight model's license (MIT, Apache-2.0, NVIDIA Open Model License, Meta Muse license, etc.). |
| **Baseten** | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `moonshotai/Kimi-K3@no-thinking`, `moonshotai/Kimi-K3.1-Pro@no-thinking`, `reflection/Beam-1.0` (plus `deepseek-ai/DeepSeek-V4-Flash-0731` in `amendments`/preferences) | Baseten Model APIs Terms of Service; outputs subject to each upstream open-weight model's license. |
| **OpenRouter** | `deepseek/deepseek-v4.1-flash`, `qwen/qwen4-35b-a3b`, `xiaomi/mimo-v2.6-flash` | OpenRouter Terms of Service plus each upstream open-weight model's license (MIT / Apache-2.0). Closed-API OpenRouter models are withheld from this export. |
| **Local student rollouts** | `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7`, `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (in `*-preferences` and `*-sdpo`) | Subject to Meta Muse and Apache-2.0 (Qwen3) model licenses respectively. |

## Verification and evaluation firewall

Execution is the label: no candidate program enters the preference, SDPO, or teacher-pool verified configs unless it loads cleanly in the PolicyForge C1 restricted-Python sandbox and matches the oracle across declared changed and unchanged witness cases. Finite witness coverage establishes agreement on checked inputs rather than formal semantic equivalence.

The offline release firewall checks every exported row against **12 evaluation anchor suites**: `dev`, `dev-hard`, `screen`, `screen-v2`, `heldout`, `real-statutes-eval`, MIT `policycompiler`, the three public B6 retention suites (`google/IFEval`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`), and `gydou/DeonticBench` (`whole` and `hard` splits at commit `805fb0529d7ae295679c5c1730765ec07d2c20ac`). Detection thresholds are normalized exact match, 5-gram containment >= 0.8, and 5-gram Jaccard >= 0.5. All 6 exported configurations in this release passed with **0 overlap hits** (`receipt.json`).
