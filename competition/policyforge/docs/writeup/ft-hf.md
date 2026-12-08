# PolicyForge · Qwen3-4B

Team lead: @shrreku

## Method

PolicyForge compiles each version of a policy into a rule and runs both versions on identical facts in the C1 sandbox. A policy compiler needs to reopen cases whose decisions change and leave unchanged cases closed. Matching the known case outcomes is the label.

The PF-RealWorld factory combines licensed eCFR, Catala and OPA materials with synthetic blueprints. It emits amendments with paired witnesses and source provenance. Student responses are executed before building a pair. A passing rollout or a surgical repair that clears the verification witnesses becomes the chosen program, and a failing response becomes the rejection. SDPO rows record a rollout with private feedback and a verified answer for the training objective. The Qwen SMPO corpus consists of 1,565 audited preference pairs, including checked synthetic pairs.

Length-normalized SMPO compares per-token mean log probabilities and adds cross-entropy on the chosen program. Earlier sigmoid DPO produced longer capped replies and lost dev-hard B1 despite a dev gain. An SFT arm trained on verified targets stopped at the early gate after falling on Screen v2. SDPO was near base on Screen v2 and fell on statutes in the saved Qwen pilot. SMPO improved the pilot Screen v2 results. The methods differ in objective and training rows and this is an empirical comparison of the tested recipes.

## Evaluation and pilot results

B1 is a family-macro score for changed-case reopening and unchanged-case retention. The fixed suites are the handwritten Screen v2, sealed real-statutes amendments and B6 retention prompts. Dev and dev-hard use fresh generated cases. All rows below use the pinned `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` and zero-shot greedy vLLM decoding with a 1,024-token cap.

| Suite | Inputs | Base | SMPO 303 epoch 1 | SMPO 101 epoch 1 | SMPO 303 low-LR epoch 2 |
|---|---|---:|---:|---:|---:|
| Dev B1, eval seed 303 | 120 amendments | .8395 | .8601 | .8785 | .8761 |
| Dev B1, eval seed 101 | 120 amendments | .8237 | Pending | Pending | Pending |
| Dev B1, eval seed 202 | 120 amendments | .7608 | Pending | Pending | Pending |
| Dev-hard B1, eval seed 303 | 48 amendments | .2391 | .2609 | Pending | Pending |
| Screen v2 B1 | 24 amendments, 192 pairs | .3073 | .3594 | .3698 | .3854 |
| Real-statutes B1 | 17 amendments, 119 pairs | .8761 | .8741 | .9126 | .8645 |
| B6 strict IFEval | 42 prompts | 39 | 40 | Pending | Pending |
| B6 GSM8K | 200 questions | 187 | 192 | Pending | Pending |
| B6 MMLU-Pro | 200 questions | 115 | 115 | Pending | Pending |

The original seed-303 epoch-2 test reached .3698 on Screen v2 and .8014 on real-statutes. The R1 sigmoid DPO arm B reached .903 on dev and .062 on dev-hard, versus .840 and .239 for base. RFT-SFT reached .214 on Screen v2, versus .307 for base. SDPO r1b reached .302 on Screen v2 and .832 on real-statutes, versus .307 and .876 for base. Each comparison uses one eval seed and the same frozen inputs within its suite. Low-LR choice remains **TODO-FINAL** pending the HF evaluator's matched results, the selected candidate's three-seed dev and dev-hard, frozen-suite regressions and measured runtime.

Evidence IDs under `runs/` include `20261208-qwen-base-{sv2-statutes-r2,hard-b6}`, `20261208-hf-r3-base-s{101,202}`, `20261208-qwen-smpo-r1-ep{1,2}-sv2`, `20261208-hf-r3-{ep1-b6,seed101-suites,low-lr-suites}`, `20261208-qwen-sdpo-r1b-sv2` and `20261208-hf-r2/REPORT.md`.

## Reproduction and materials

The Halo manifest names the public release config, one shared offline evaluation entry point, and training commands. The probe recipe is rank-64 LoRA on one RTX 6000 PRO using Halo SMPO with the public Qwen preference configuration. **TODO-FINAL** selected checkpoint step, seed and LR from the HF training lead. **TODO-FINAL** adapter/dataset revisions, public branch and evidence links from the release lead. See the [PF-RealWorld dataset card](dataset-card.md) for terms and provenance.

## Platforms used

- **Hugging Face Jobs** ran Qwen LoRA training and comparison jobs. The seed-101 candidate trained on 1× RTX 6000 PRO in 1,129 seconds. The HF-R2 report records 5.087463 credits for the RFT round and 5.041630 for the earlier DPO round.
- **Modal** ran Qwen SFT, offline GRPO and evaluation. **TODO-FINAL** platform totals from the project ledger for the final entry scope.
- **Nebius Token Factory** and **Baseten** hosted the open-weight GPT-OSS and DeepSeek teachers for factory consensus and verified repairs. Each export records its generator set.
- **Firecrawl** retrieved licensed public policies. **Tavily** provided discovery URLs. A 16-source probe accepted five and logged 15 Firecrawl credits.
- **OpenAI** performed blind evaluation fixture adjudication only for this entry. Teacher labels were execution-verified.
