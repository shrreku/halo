# PolicyForge · Muse Glimmer 30B

Team lead: @shrreku

## Method

Given the text of an original and revised policy, the model emits one executable rule per version. The PolicyForge C1 sandbox runs both versions on the same facts and compares the decisions against known outputs. The reevaluation task is to reopen cases whose decision changes while keeping stable cases closed.

The PF-RealWorld factory builds amendments and paired witnesses from licensed public material and synthetic blueprints. eCFR, Catala and OPA provenance travels with each amendment. For each policy version we sampled Glimmer programs, ran the C1 verifier, and used counterexamples to request a small repair when needed. A repair earns a chosen label only if it passes the designated witnesses, including witnesses withheld from the repair prompt. The failed response can serve as the rejected member of a preference pair. Counterexamples and verified solutions also support offline SDPO experiments.

Halo trained rank-64 LoRA using length-normalized SMPO and a chosen-only supervised term on 558 pairs for two epochs at a peak learning rate of 5e-5. The base is `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7`. Both arms use the same pinned prompt with Glimmer's final channel open and a greedy 1,024-token cap.

In the Qwen development comparison, sigmoid DPO often reached the generation cap and lost dev-hard accuracy, while filtered SFT improved execution on some runs and still lost reopen accuracy. SDPO transferred unevenly across suites. SMPO gave the more useful Glimmer pilot tradeoff. The experiments used different objectives, data mixes and checkpoints. We did not isolate length normalization in a matched Glimmer ablation.

## Evaluation and pilot results

B1 is the macro-by-family score for correct changed-case reopening and unchanged-case retention. Dev and dev-hard generate fresh cases. Screen v2 is a sealed handwritten screen. Real-statutes is a sealed suite of 17 amendments based on eCFR and Catala material. B6 measures greedy retention using fixed strict IFEval, GSM8K and MMLU-Pro slices.

| Suite | Matched inputs | Base | SMPO r1 |
|---|---|---:|---:|
| Dev B1, seed 303 | 120 amendments | .9885 | .9960 |
| Dev B1, seed 101 | 120 amendments | .9732 | .9879 |
| Dev B1, seed 202 | 120 amendments | .9953 | .9911 |
| Dev-hard B1, seed 303 | 48 amendments | .4583 | .5026 |
| Screen v2 B1 | 24 amendments, 192 pairs | .6875 | .7865 |
| Real-statutes B1 | 17 amendments, 119 pairs | 1.0000 | .9769 |
| B6 strict IFEval | 42 prompts | 38 | 39 |
| B6 GSM8K | 200 questions | 178 | 188 |
| B6 MMLU-Pro | 200 questions | 135 | 139 |

Screen v2 missed reopenings fell from 55 to 35 and unnecessary reopenings rose from 24 to 26. Real-statutes gained three unnecessary reopenings. Dev seed 202 declined. The three dev rows are different eval samples of one trained checkpoint. Fixed suites each have one set of observations. These are earlier runs on 1× H200, measured with the Halo vLLM 0.32.0 image.

Evidence IDs under `runs/` are `20261208-glimmer-base-sv2-statutes-r2`, `20261208-glimmer-smpo-r1-sv2`, `20261208-glimmer-{base,smpo-r1}-dev-s{101,202}`, and `20261208-glimmer-{base,smpo-r1}-hard-b6-r2`. Each has `eval/metrics.json` and predictions. The final matched rerun, its runtime, seed-level scores, losses and public evidence location are **TODO-FINAL** from the Meta evaluation lead.

## Reproduction and materials

The Halo branch's `competition/submission.yaml` pins the evaluation config and identifies the public release artifacts. It stages public weights and verifies the bundled B6 slices, then runs the same offline evaluator for the base and adapter. This also runs a fresh dev-hard sample at each evaluation seed. The offline training release preserves the exact preference file and its checksum. **TODO-FINAL** public adapter and dataset IDs and revisions, public fork branch and receipt paths from the release lead. See the [PF-RealWorld dataset card](dataset-card.md) for source terms and benchmark versions.

## Platforms used

- **Hugging Face Jobs** ran the 1× H200 Glimmer rollout, smoke, SMPO and evaluation jobs. The recorded lane used 32.40 compute credits, with 1.59 credits and 1,079 seconds for the full SMPO training job.
- **Modal** ran other PolicyForge GPU baselines and verifier-guided experiments before the Meta lane. **TODO-FINAL** platform totals from the project ledger for the scope disclosed in the final entry.
- **Nebius Token Factory** supplied open-weight PF-RealWorld teachers and GPT-OSS-120B repair. The Meta repair batch recorded $0.26 across 478 calls.
- **Baseten** hosted the open-weight DeepSeek teacher for factory consensus. The exported amendment provenance records the model version.
- **Firecrawl** retrieved licensed public policy text. Tavily located URLs for a probe where five of 16 attempted sources were accepted and Firecrawl logged 15 credits. Retrieval receipts are separate from the model outputs.
- **OpenAI** was used for independent blind adjudication of fixture interpretations. Teacher and rollout provenance in the release traces to open-weight models.
