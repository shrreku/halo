# PolicyForge · Compiling Amended Policies into Executable Rules (Muse-Glimmer-30B)

**White Circle Halo Competition — Track `ft-meta`**  
Team lead: @shrreku  
Claimed partner tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`

## Overview

When a written policy changes—a federal regulation, a municipal fee schedule, or a company refund rule—an operator has to decide which historical cases must be reopened and which existing decisions should stay closed. Asking an LLM to re-read both versions and adjudicate every record one by one is slow, expensive, and prone to silent drift across edge cases.

**PolicyForge** takes a compile-once approach. Given the English prose of a policy version and a public field schema—and *without seeing any evaluation cases*—the model compiles each version into a single restricted-Python `decide(case)` function. Both compiled rules then run deterministically inside the **PolicyForge C1 sandbox** on the same structured records. Execution supplies the label: no model text enters training or evaluation labels unless its compiled program executes cleanly and agrees with ground-truth witnesses across both changed and unchanged cases.

## Method

### 1. PF-RealWorld factory and frontier multi-teacher verified pools

Our data pipeline combines licensed real-world policy sources with deterministic execution verification:

- **PF-RealWorld (642 NYPL-free amendments)**: Derived from public-domain U.S. federal regulations (eCFR, 216 amendments), Apache-2.0 Catala examples (38), Apache-2.0 OPA Gatekeeper policies (19), facts-only municipal/state web policy derivatives sourced via Tavily and Firecrawl (State of Maine 4, City of Phoenix 6), and CC0-1.0 synthetic blueprints (359). Fourteen New York Public Library (NYPL) amendments that retained source wording—and every preference, SDPO, and teacher-pool row linked to them—are withheld from the public release.
- **Execution-Guided Surgical Repair**: For each policy version, we sample candidate programs from the base model, execute them in the C1 sandbox against ground-truth witnesses, and feed counterexamples to an open-weight repair teacher (`openai/gpt-oss-120b` on Nebius) to produce minimal fixes. A repair becomes a `chosen` program only when it passes held-back verification witnesses; the failing student rollout becomes the `rejected` turn.
- **Frontier Multi-Teacher Verified Pool (`TEACHER-POOL`)**: Across 642 NYPL-free amendments (1,284 policy versions), we sampled 28 teacher configurations across Nebius Token Factory, Baseten, OpenRouter, and diagnostic frontier endpoints, yielding 14,640 C1-verified programs, 4,405 preference pairs, 913 cross-teacher disagreement tasks, and 284 hard tasks. To keep our Hugging Face release strictly open-weight clean, the public `teacher-pool-verified` split exports **11,641 C1-verified programs** from 17 open-weight teacher configurations across Nebius (5,568), Baseten (4,193), and OpenRouter (1,880), covering 1,267 of 1,284 amendment versions with **0 overlap hits** across all 12 evaluation anchor suites (including DeonticBench, PolicyCompiler, and B6).

### 2. Halo post-training (`ft-meta`)

We post-train `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7` with rank-64 LoRA (`alpha=128`) in White Circle Halo using **length-normalized SMPO** (`scripts/training/preference/smpo.py`) plus a chosen-only supervised cross-entropy term. Both base and tuned arms use the identical pinned chat template with Glimmer's final channel open, greedy vLLM decoding, and a 1,024-token generation cap.

Why length-normalized SMPO? Across our Qwen3-4B and Ministral-3-8B development sweeps, unnormalized sigmoid DPO consistently inflated response length until replies hit the 1,024-token cap and collapsed on `dev-hard`, while pure filtered SFT (RFT-SFT) improved syntactic executability yet regressed reopening accuracy on hand-written amendments (`Screen v2`). Length-normalized SMPO compares per-token mean log-probabilities while anchoring valid code structure via the chosen-only CE loss.

## Evaluation and current results

**Primary metric (B1):** For each policy amendment, compile the old and new rules once per seed and execute them on paired cases—one whose ground-truth outcome changes under the amendment and one comparable case whose outcome must remain unchanged. A pair passes only if all four decisions match the oracle. Scores are averaged within policy family, then macro-averaged across families. We also report missed reopenings (**FN**), unnecessary reopenings (**FP**), executable program rate, and general-capability retention (**B6**: 42 strict IFEval, 200 GSM8K, 200 MMLU-Pro).

- **Dev** (120 amendments, 1,683 pairs per seed) and **Dev-hard** (48 amendments, 1,920 pairs per seed) generate fresh cases at each seed (303, 101, 202).
- **Screen v2** (24 hand-written amendments, 192 pairs) and **Real-statutes** (17 eCFR/Catala amendments, 119 pairs + 40 rewrite stability cases) are sealed fixed transfer suites.

### Round 1 & Round 2 screening results (seed 303 unless noted)

Each B1 cell shows **B1 · FN/FP · executable rate** (from `runs/20261209-glimmer-r2/RESULTS.md` and `runs/20261209-rl-online-s303/REPORT.md`).

| Checkpoint | Dev (120) | Screen v2 (24) | Real-statutes (17) | Dev-hard (48) | B6 IFEval | B6 GSM8K | B6 MMLU-Pro |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base** (`Muse-Glimmer-30B`) | .989 · 17/2 · 100% | .688 · 55/24 · 97.9% | 1.000 · 0/0 · 100% | .458 · 1018/992 · 64.6% | 38/42 | 178/200 | 135/200 |
| **R1 SMPO** (train seed 303, 558 pairs) | .996 · 0/6 · 100% | .786 · 35/26 · 95.8% | .977 · 0/3 · 100% | .503 · 942/939 · 59.4% | 39/42 | 188/200 | 139/200 |
| **R2 SMPO** (train seed 101, 558 pairs) | 1.000 · 0/0 · 100% | .807 · 33/17 · 100% | 1.000 · 0/0 · 100% | — | — | — | — |
| **NYPL-free R1b** (train seed 303, 534 pairs) | .990 · 17/0 · 100% | .760 · 36/31 · 97.9% | .963 · 4/1 · 100% | Canceled | — | — | — |
| **NYPL-free Targeted** (train seed 303, 534 pairs) | .990 · 17/0 · 100% | .807 · 28/28 · 100% | 1.000 · 0/0 · 100% | .409 · 1127/1051 · 58.3% | 37/42 | 145/160* | 0/200* |
| **RL-ONLINE GRPO** (s303 on R1, ckpt-50) | 1.000 · 0/0 · 100% | .745 · 41/27 · 100% | .942 · — · 100% | Gated off | — | — | — |
| **Round 3 SMPO** (`ROUND3-META`, teacher-pool) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |

*Note on NYPL-free Targeted B6:* the Modal job was canceled before finishing B6 (145/160 saved on GSM8K vs 150/160 for R1 and 144/160 for Base on the same 160 items).

On additional fresh dev seeds, R1 SMPO scored **.988** (seed 101) and **.991** (seed 202) vs Base **.973** and **.995** (3-seed mean: **.9917** vs Base **.9857**). On Screen v2, R1 SMPO improved B1 by **+9.9 points** (.688 -> .786, cutting missed reopenings from 55 to 35 while unnecessary reopenings moved from 24 to 26) and lifted all three B6 retention slices (+1 IFEval, +10 GSM8K, +4 MMLU-Pro).

### Round 3 matched-environment final table (**TODO-FINAL**)

`ROUND3-META` (reporting Dec 11) trains Muse-Glimmer-30B with Halo SMPO on NYPL-free multi-teacher verified preference pairs from `TEACHER-POOL` and evaluates Base and the selected final adapter in **one matched vLLM backend** across all three seeds (303, 101, 202).

| Suite | Eval seeds | Base (matched) | Final `ft-meta` adapter | Delta |
|---|---|---:|---:|---:|
| Fresh Dev B1 (120/seed) | 303 / 101 / 202 (mean) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| Fresh Dev-hard B1 (48/seed) | 303 / 101 / 202 (mean) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| Sealed Screen v2 B1 (24) | 303 (FN/FP) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| Sealed Real-statutes B1 (17) | 303 (FN/FP) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| B6 Retention (IFEval / GSM8K / MMLU-Pro) | 303 | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| External PolicyCompiler (79 policies, 201 cases) | fixed | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |

## Honest negatives and what did not work

We report failed hypotheses alongside wins so judges and practitioners can see where execution-guided RL and preference tuning still struggle:

1. **Online GRPO gate failure (`RL-ONLINE` on Muse-Glimmer-30B, `runs/20261209-rl-online-s303/REPORT.md`):** We built an end-to-end custom `policyforge_pairs` reward inside Halo's online GRPO trainer (2×H200 on Modal: vLLM 0.32 rollout server on GPU 0 with 0.000-nat NCCL weight-sync parity, trainer on GPU 1; 440 curriculum-filtered prompts, 32 rollouts/step, `$11.78` total). Online GRPO lifted in-distribution proxy reward from **0.861 -> 0.934** (full pass **0.788 -> 0.855**), pushed executable rate to **100%** everywhere, and hit **1.000** on Dev, but **failed the out-of-distribution transfer gate**: Screen v2 dropped from **0.786 -> 0.745** (4W/6L/14T, sign-test p=0.75; missed reopenings rose 35 -> 41) and Real-statutes fell **0.977 -> 0.942**. Because 362/928 training prompts were already all-pass for R1, online RL sharpened on easy training mechanisms rather than precedence and exception scope. We stopped the lane immediately per our gate rule.
2. **NYPL-free Targeted upsampling regression (`runs/20261209-glimmer-r2/RESULTS.md`):** Duplicating 40 precedence + 40 no-op pairs inside the 534-row NYPL-free corpus lifted Screen v2 to **0.807** (100% exec) and Real-statutes to **1.000**, but dropped Dev-hard from **0.503 -> 0.409** (-4.95 points below Base, driven by 27 disallowed `while` loops) and lowered Real-statutes rewrite stability from **1.000 -> 0.750**. We rejected it at the promotion gate.
3. **Cross-family Ministral-3-8B no-gain (`runs/20261208-ministral-smpo-r2/REPORT.md`, journal J127/J141/J144):** Across five post-training attempts on `Ministral-3-8B-Instruct-2512-BF16` (vLLM Base Screen v2 **0.401**, Dev **0.578**, Real-statutes **0.584**), none beat base on Screen v2: sigmoid DPO bloated output length (`0.401 -> 0.286`, Dev-hard `0.278 -> 0.048`); RFT-SFT fixed a duplicated Markdown fence (`exec 0.66 -> 0.98`) but dropped Screen v2 (`0.365`) and Dev-hard (`0.206`); SMPO r2 scored `0.344`; SDPO r1b lifted Real-statutes (`0.584 -> 0.816`) and Dev (`0.578 -> 0.860`) but lost Screen v2 (`0.349`) and regressed GSM8K by **-23** (`127 -> 104/200`); and LoRA-scale souping (`0.5` / `0.75`) scored `0.365` / `0.292`.

## Reproduction and artifacts

- **Public fork branch**: **TODO-FINAL** (`sub/ft-meta` on direct public fork of `whitecircle/halo`, descending from `d18283633f241412d888c2d9a3c3858698be38bd`).
- **Base model**: `meta-models/Muse-Glimmer-30B@1297fd7dfeac4598948a5d15886968435c81c2b7`
- **Public adapter**: **TODO-FINAL** (`https://huggingface.co/shreku/...` + immutable 40-char commit SHA + `adapter_model.safetensors` SHA-256).
- **Public dataset**: **TODO-FINAL** (`https://huggingface.co/datasets/shreku/pf-realworld-policyforge` + immutable commit SHA; see [PF-RealWorld dataset card](dataset-card.md)).
- **X post**: **TODO-FINAL**
- **Trajectories archive**: **TODO-FINAL** (scrubbed with `trufflehog` via `scripts/export_trajectories.py`).
- **Offline evaluation command** (1× H200, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, anonymous Hub staging):
  ```sh
  python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-meta
  ```
- **Short smoke command** (`run.command`, 24 dev amendments at seed 303):
  ```sh
  sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-meta/evaluator/scripts/submission_eval.py; fi; exec python "$script" smoke --root /tmp/policyforge-ft-meta --arm tuned "$@"' policyforge
  ```
- **Training recipe & command**: `competition/policyforge/recipes/muse-glimmer-30b-smpo-lora.yaml` (**TODO-FINAL** confirm final Round 3 dataset config, seed, LR, and wall-clock minutes).
- **Evidence run IDs**: `runs/20261208-glimmer-base-{sv2-statutes-r2,hard-b6-r2}`, `runs/20261208-glimmer-smpo-r1-{sv2,hard-b6-r2}`, `runs/20261208-glimmer-{base,smpo-r1}-dev-s{101,202}`, `runs/20261209-glimmer-r2/RESULTS.md`, `runs/20261209-rl-online-s303/REPORT.md`, and **TODO-FINAL** Round 3 run directory.

## Platforms used

Spend figures come directly from our project ledger (`control/ledger.jsonl` via `ctl.py budget show`) as of December 9, 2026 (**TODO-FINAL** update with final reconciled Round 3 + 3-seed eval totals before freeze):

- **Modal (`modal` — $151.21 settled across 189 ledger entries, $0.00 open reservation):** Ran Halo LoRA training smokes, SFT (E1), offline GRPO (E4), DPO/RFT sweeps, 2×H200 online GRPO (`RL-ONLINE`, `$11.78`), Glimmer R2 NYPL-free R1b/Targeted gates and hard/B6 evals (`$11.14`), Qwen NYPL-free SMPO release retrain & L40S replays (`$5.48`), and multi-seed vLLM/Transformers evaluations.
- **Nebius Token Factory (`nebius` — $71.22 settled across 19 entries, $8.29 open reservations):** Powered PF-RealWorld-656 dual-consensus amendment synthesis (`$10.96`), Execution-Guided Surgical Repair via `openai/gpt-oss-120b` (Glimmer `$0.26` across 478 calls; Qwen `$0.32` across 673 calls; Ministral `$0.54` across 1,164 calls), baselines, and our frontier multi-teacher pool (`DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Nemotron-3-Ultra-550b-a55b`, `GLM-5.4`, `Muse-Spark-open`, `Qwen3.8-27B`, `MiniMax-M3.1-Flash`, `Reflection-Beam`; **5,568** C1-verified programs in the staged public dataset).
- **Baseten (`baseten` — $34.16 settled across 11 entries, $0.0014 open reservation):** Hosted open-weight teacher inference (`DeepSeek-V4-Flash`, `DeepSeek-V4.1-Flash`, `Kimi-K3`, `Kimi-K3.1-Pro`, `Reflection-Beam-1.0`) for PF-RealWorld consensus, DATA-V2 staging, and the frontier multi-teacher pool (`$21.61` in `TEACHER-POOL`; **4,193** C1-verified programs in the staged public dataset).
- **OpenRouter (`openrouter` — $4.70 settled across 8 entries, $0.00 open reservation):** Ran multi-model compile-once baselines (`$0.19`) and diverse frontier teacher sampling (`$4.51`), contributing **1,880** C1-verified open-weight programs (`DeepSeek-V4.1-Flash`, `Qwen4-35B-A3B`, `MiMo-v2.6-Flash`) to the staged public teacher pool plus hard-subset diagnostic benchmarks.
- **Firecrawl (`firecrawl` — 150.0 credits settled, 400.0 reserved) and Tavily (30.0 credits settled, 300.0 reserved):** Discovered and scraped real public-sector policy pages for Screen v2 domain research (`12` Firecrawl credits), the PF-RealWorld 16-source scrape (`15` Firecrawl credits; 5 accepted sources — Maine and Phoenix retained as facts-only derivatives, NYPL withheld from release), and DATA-V2 staging (`123` Firecrawl credits + `30` Tavily queries).
- **Hugging Face Jobs (95.06 credits settled across 96 entries, 1.10 reserved):** Ran 1×H200 Muse-Glimmer-30B rollouts, smokes, SMPO training (R1 seed 303 took 1.59 credits / 1,079 s; R2 seed 101; NYPL-free R1b/Targeted), and matched vLLM evaluations, alongside 1×RTX 6000 PRO Qwen3-4B and Ministral-3-8B training and evaluation jobs.
- **Daytona ($0.00 spent, 0 jobs):** Not used. All C1 sandbox verification ran locally in deterministic restricted-Python sandboxes.
- **White Circle ($0.00 settled across 4 entries, $1.00 open reservation — not claimed in `partner_tracks`):** Ran only small feasibility probes—4 synthetic inline-policy amendment checks (`WC-GUARD`, 4/4 expected flags, `$0.00` billed; head-to-head comparison paused under platform terms §3(b)(x)), plus a 2-trajectory probe (`6` events, `$0.00`) and a parked 2-step Brev `RL-MULTI` shaping smoke (0 tool calls). White Circle did not score training trajectories for any submitted checkpoint.
- **Other disclosed providers (not claimed in `partner_tracks`):** OpenAI (`$27.00` settled / `$9.50` reserved: baselines `$2.67`, blind adjudication of the 17 sealed real-statutes eval fixtures `$0.03`, and internal `TEACHER-POOL` frontier diagnostics `$24.30` withheld from the public open-weight dataset); SubQ (`$20.62` settled: internal diagnostic teacher runs withheld from the public dataset); NVIDIA Brev (`$0.00` settled / `$7.40` held pending invoice for a deleted 2×L40S smoke instance). No Lovable demo exists at this stage, so `lovable` is omitted from `partner_tracks`.

## Third-party materials and limitations

PolicyForge builds on White Circle Halo (`whitecircle/halo`), `meta-models/Muse-Glimmer-30B`, eCFR (`US-PD`), Catala examples (`Apache-2.0`), OPA Gatekeeper Library (`Apache-2.0`), and the pinned B6 retention benchmarks (`google/IFEval`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`) plus MIT `PolicyCompiler` and CC BY 4.0 `DeonticBench` (evaluation/firewall only).

**Limitations:** Execution in C1 certifies agreement on finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and therefore does not measure production queue reopening volume. Greedy vLLM outputs can shift across hardware/backend environments (observed in cross-backend HF Jobs vs Modal checks), which is why our final Round 3 evaluation runs Base and Tuned in one matched vLLM container.
