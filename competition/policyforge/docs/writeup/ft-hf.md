# PolicyForge · Compiling Amended Policies into Executable Rules (Qwen3-4B)

**White Circle Halo Competition — Track `ft-hf`**  
Team lead: @shrreku  
Claimed partner tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`

## Overview

When a written policy is amended—a change in refund windows, fee brackets, eligibility thresholds, or regulatory exceptions—operators must decide which historical records should be reopened and which prior decisions remain valid. Evaluating every record with an LLM prompt is costly and inconsistent across subtle boundary cases.

**PolicyForge** trains a compact 4B model (`Qwen/Qwen3-4B-Instruct-2507`) to **compile each policy version once** from English prose and a public field schema into an executable restricted-Python `decide(case)` rule—without ever seeing evaluation cases. Both compiled rules run inside our deterministic **C1 sandbox** on the same structured facts. Execution is the label: every training target, preference pair, and evaluation score is grounded in deterministic rule execution rather than LLM-as-a-judge text.

## Method

### 1. PF-RealWorld factory, surgical repair, and frontier multi-teacher verified pools

- **PF-RealWorld (642 NYPL-free amendments):** Synthesized and verified from public-domain eCFR federal regulations (216 amendments), Apache-2.0 Catala examples (38), Apache-2.0 OPA Gatekeeper policies (19), facts-only web policy derivatives collected via Tavily and Firecrawl (State of Maine 4, City of Phoenix 6), and CC0-1.0 synthetic blueprints (359). All 14 NYPL-sourced amendments (and every preference, SDPO, and teacher-pool row derived from them) are withheld from the public release.
- **Execution-Guided Surgical Repair:** Qwen3-4B generates candidate `decide(case)` programs; the C1 checker executes them on ground-truth witnesses and hands failing counterexamples to an open-weight repair teacher (`openai/gpt-oss-120b` on Nebius). Only repairs that clear held-back verification witnesses become `chosen` labels paired against failing student rollouts (`1,548` NYPL-free Qwen preference pairs in `qwen-preferences`; `3,100` NYPL-free balanced SDPO rows in `qwen-sdpo`).
- **Frontier Multi-Teacher Verified Pool (`TEACHER-POOL`):** Across all 1,284 NYPL-free amendment versions, we collected 14,640 C1-verified programs, 4,405 preference pairs, 913 cross-teacher disagreement tasks, and 284 hard tasks across 28 teacher configurations. To keep our public Hugging Face release strictly open-weight clean, `teacher-pool-verified` exports **11,641 C1-verified programs** from 17 open-weight teacher configurations across Nebius (5,568), Baseten (4,193), and OpenRouter (1,880), covering 1,267/1,284 tasks with **0 overlap hits** across all 12 evaluation anchor suites (including DeonticBench, PolicyCompiler, and B6).

### 2. Why length-normalized Halo SMPO beat SFT, DPO, offline GRPO, and SDPO on Qwen3-4B

We systematically compared five post-training objectives on pinned `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (rank-64 LoRA, greedy zero-shot vLLM decoding, 1,024-token cap):

- **Offline GRPO (E4, `runs/20261207-e4/REPORT.md`):** On synthetic c2-v6 + C2D rollouts, edit-targeted mixed reward (`mixed-150`, Screen v2 `.359`, Dev `.862`, Dev-hard `.266`) outperformed ordinary-case reward (`ordinary-50`, Screen v2 `.276`, Dev `.870`, Dev-hard `.265`), confirming that pairing changed and unchanged witnesses matters—but gains on hard multi-clause hand-written rules plateaued without real-world amendment data.
- **Unnormalized Sigmoid DPO (`runs/20261208-hf-r2/REPORT.md`):** Arm B lifted Dev B1 to `.903` (vs E0 `.840`) but suffered severe length bloat and collapsed on `dev-hard` (`.239 -> .062`) and `real-statutes` (`.876 -> .798`).
- **Filtered SFT / RFT-SFT (`runs/20261208-hf-r2/REPORT.md`):** Eliminated truncation (executable rate `57.3% -> 83.3%` on `dev-hard`, `100%` on Dev/Screen v2/Statutes) and held B6 (`40/42`, `189/200`, `114/200`), yet regressed semantically on Screen v2 (`.307 -> .214`) and `dev-hard` (`.239 -> .100`).
- **Offline Self-Distillation / SDPO (`runs/20261208-qwen-sdpo-r1b-sv2`):** Near base on Screen v2 (`.302` vs `.307`) and regressed on Real-statutes (`.832` vs `.876`).
- **Length-normalized Halo SMPO (`scripts/training/preference/smpo.py`):** Compares per-token mean log-probabilities with a chosen-only supervised CE anchor, eliminating DPO length blow-up while preserving semantic generalization across both Screen v2 and Real-statutes.

## Evaluation and current results

**Primary metric (B1):** Family-macro four-decision pair accuracy (old and new compiled rules must get both the changed case and comparable unchanged case right). We report missed reopenings (**FN**), unnecessary reopenings (**FP**), executable rate, and **B6** retention (42 strict IFEval, 200 GSM8K, 200 MMLU-Pro).

### Round 1–2 Qwen3-4B results (from `runs/20261208-hf-r3/RESULTS.md`, `runs/20261208-hf-r3/REPORT.md`, `runs/20261208-hf-r2/REPORT.md`)

| Arm | Eval seed | Dev B1 (FN/FP) | Screen v2 B1 (FN/FP) | Real-statutes B1 (FN/FP) | Dev-hard B1 (FN/FP) | IFEval | GSM8K | MMLU-Pro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0 Base** (`Qwen3-4B`) | 303 | .840 (254/66) | .307 (120/63) | .876 (13/6) | .239 (1440/1147) | 39/42 | 187/200 | 115/200 |
| **E0 Base** | 101 / 202 | .824 / .761 | — | — | — | — | — | — |
| **R1 Sigmoid DPO (arm B)** | 303 | .903 (140/23) | .312 (126/53) | .798 (19/17) | .062 (1795/1300) | 40/42 | 187/200 | 113/200 |
| **R2 RFT-SFT** | 303 | .834 (261/56) | .214 (142/72) | .844 (11/10) | .100 (1699/1023) | 40/42 | 189/200 | 114/200 |
| **SDPO r1b** | 303 | — | .302 | .832 | — | — | — | — |
| **SMPO 303 ep1** | 303 | .860 (200/32) | .359 (115/49) | .874 (10/8) | .261 (1398/846) | 40/42 | 192/200 | 115/200 |
| **SMPO 303 low-LR ep2** | 303 | .876 (183/29) | .385 (113/46) | .865 (6/11) | .287 (1342/978) | 40/42 | 189/200 | 113/200 |
| **SMPO 101 ep1** (R2 internal pick) | 303 | .879 (177/29) | .370 (112/43) | .913 (5/7) | .271 (1380/894) | 39/42 | 190/200 | 114/200 |
| **SMPO 101 ep1** | 101 / 202 | .852 / .857 | — | — | — | — | — | — |
| **NYPL-free SMPO** (held release retrain) | 303 | .860 (203/43) | .312* / .380* | .831 (18/14) | — | 40/42 | 189/200 | 114/200 |
| **NYPL-free SMPO** | 101 / 202 | .884 / .850 | — | — | — | — | — | — |
| **Round 3 SMPO** (`ROUND3-HF`, teacher-pool) | 303/101/202 | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |

*Three-seed fresh-dev mean:* E0 **0.8080**, SMPO 101 ep1 **0.8623** (+5.43 points, winning all three seeds: +0.0390, +0.0279, +0.0958), NYPL-free SMPO **0.8648**. On Screen v2, SMPO 101 ep1 improved B1 by **+6.25 points** (0.307 -> 0.370, cutting FN+FP from 183 to 155) and raised Real-statutes from 0.876 -> 0.913 (3W/0L/14T) with virtually unchanged B6 retention (+3 GSM8K, -1 MMLU-Pro, 0 IFEval).

*Why the NYPL-free release retrain (`checkpoint-97`) was held:* On Modal L40S, it scored **0.3125** on Screen v2 inside the combined suite job (`20261209-hf-r3-clean-suites`) vs **0.3802** in the standalone Screen v2 replay (`20261209-hf-r3-screen-clean-l40s`, beating matched L40S E0 0.328 and SMPO 101 ep1 0.370), while the matched full-suite L40S adapter replays were canceled during a Modal interruption. We therefore held `checkpoint-97` rather than claiming an unconfirmed score.

### Round 3 matched-environment final table (**TODO-FINAL**)

`ROUND3-HF` (reporting Dec 11) trains Qwen3-4B with Halo SMPO on the NYPL-free multi-teacher verified pool (`TEACHER-POOL`) and evaluates Base and the selected final adapter in **one matched vLLM backend** across all three seeds (303, 101, 202).

| Suite | Eval seeds | Base (matched) | Final `ft-hf` adapter | Delta |
|---|---|---:|---:|---:|
| Fresh Dev B1 (120/seed) | 303 / 101 / 202 (mean) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| Fresh Dev-hard B1 (48/seed) | 303 / 101 / 202 (mean) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| Sealed Screen v2 B1 (24) | 303 (FN/FP) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| Sealed Real-statutes B1 (17) | 303 (FN/FP) | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| B6 Retention (IFEval / GSM8K / MMLU-Pro) | 303 | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |
| External PolicyCompiler (79 policies, 201 cases) | fixed | **TODO-FINAL** | **TODO-FINAL** | **TODO-FINAL** |

## Honest negatives and cross-project lessons

1. **Unnormalized DPO & pure SFT failure modes on Qwen3-4B:** As shown above, sigmoid DPO caused token-cap truncation and crashed `dev-hard` (`.239 -> .062`), while filtered SFT improved executability (`57.3% -> 83.3%`) yet lost `-9.3` points on Screen v2 (`.307 -> .214`).
2. **Online GRPO gate failure (`RL-ONLINE` on Muse-Glimmer-30B, `runs/20261209-rl-online-s303/REPORT.md`):** Online GRPO with our custom C1 pair-pass reward in Halo (2×H200 Modal, `$11.78`) raised in-distribution proxy reward (`0.861 -> 0.934`) and pushed executability to `100%`, but failed out-of-distribution transfer (Screen v2 `0.786 -> 0.745`, 4W/6L/14T; Real-statutes `0.977 -> 0.942`). Easy training prompts (362/928 already all-pass) led RL to sharpen on training templates without improving hand-written rule precedence.
3. **Cross-family Ministral-3-8B no-gain (`runs/20261208-ministral-smpo-r2/REPORT.md`, journal J127/J141/J144):** Five post-training runs on `Ministral-3-8B-Instruct-2512-BF16` (sigmoid DPO `0.286`, RFT-SFT `0.365`, SMPO r2 `0.344`, SDPO r1b `0.349` with GSM8K `-23`, and LoRA-scale soup `0.365`/`0.292`) all failed to beat vLLM base `0.401` on Screen v2, even when SDPO lifted Dev (`0.578 -> 0.860`) and Real-statutes (`0.584 -> 0.816`).
4. **Cross-backend greedy variance:** We observed non-zero greedy vLLM differences across GPU families and batching contexts (RTX 6000 PRO vs L40S vs H100), motivating our single-backend matched-environment evaluation protocol for Round 3.

## Reproduction and artifacts

- **Public fork branch**: **TODO-FINAL** (`sub/ft-hf` on direct public fork of `whitecircle/halo`, descending from `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).
- **Base model**: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`
- **Public adapter**: **TODO-FINAL** (`https://huggingface.co/shreku/...` + immutable 40-char commit SHA + `adapter_model.safetensors` SHA-256).
- **Public dataset**: **TODO-FINAL** (`https://huggingface.co/datasets/shreku/pf-realworld-policyforge` + immutable commit SHA; see [PF-RealWorld dataset card](dataset-card.md)).
- **X post**: **TODO-FINAL**
- **Trajectories archive**: **TODO-FINAL** (scrubbed with `trufflehog` via `scripts/export_trajectories.py`).
- **Offline evaluation command** (1× RTX 6000 PRO, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, anonymous Hub staging):
  ```sh
  python competition/policyforge/scripts/submission_eval.py eval --root /tmp/policyforge-ft-hf
  ```
- **Short smoke command** (`run.command`, 24 dev amendments at seed 303):
  ```sh
  sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-hf/evaluator/scripts/submission_eval.py; fi; exec python "$script" smoke --root /tmp/policyforge-ft-hf --arm tuned "$@"' policyforge
  ```
- **Training recipe & command**: `competition/policyforge/recipes/qwen3-4b-smpo-lora.yaml` (**TODO-FINAL** confirm final Round 3 dataset config, seed, LR, checkpoint step, and wall-clock minutes).
- **Evidence run IDs**: `runs/20261208-hf-r3/{RESULTS.md,REPORT.md}`, `runs/20261208-hf-r2/REPORT.md`, `runs/20261207-e4/REPORT.md`, `runs/20261208-train-sweep/REPORT.md`, and **TODO-FINAL** Round 3 run directory.

## Platforms used

Spend figures come directly from our project ledger (`control/ledger.jsonl` via `ctl.py budget show`) as of December 9, 2026 (**TODO-FINAL** update with final reconciled Round 3 + 3-seed eval totals before freeze):

- **Modal (`modal` — $151.21 settled across 189 ledger entries, $0.00 open reservation):** Ran Halo LoRA smokes, Qwen3-4B SFT (E1), offline GRPO (E4), DPO/RFT sweeps (`$12.31`), Qwen NYPL-free SMPO release retrain & L40S replays (`$5.48`), seed-101/202 H100 confirmation evals (`$1.39`), Glimmer online GRPO (`$11.78`) and R2 evals (`$11.14`), and multi-seed benchmarks.
- **Nebius Token Factory (`nebius` — $71.22 settled across 19 entries, $8.29 open reservations):** Powered PF-RealWorld-656 dual-consensus amendment synthesis (`$10.96`), Execution-Guided Surgical Repair via `openai/gpt-oss-120b` (Qwen `$0.32` across 673 calls; Glimmer `$0.26`; Ministral `$0.54`), baselines, and our frontier multi-teacher pool (`DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Nemotron-3-Ultra-550b-a55b`, `GLM-5.4`, `Muse-Spark-open`, `Qwen3.8-27B`, `MiniMax-M3.1-Flash`, `Reflection-Beam`; **5,568** C1-verified programs in the staged public dataset).
- **Baseten (`baseten` — $34.16 settled across 11 entries, $0.0014 open reservation):** Hosted open-weight teacher inference (`DeepSeek-V4-Flash`, `DeepSeek-V4.1-Flash`, `Kimi-K3`, `Kimi-K3.1-Pro`, `Reflection-Beam-1.0`) for PF-RealWorld consensus, DATA-V2 staging, and the frontier multi-teacher pool (`$21.61` in `TEACHER-POOL`; **4,193** C1-verified programs in the staged public dataset).
- **OpenRouter (`openrouter` — $4.70 settled across 8 entries, $0.00 open reservation):** Ran multi-model compile-once baselines (`$0.19`) and diverse frontier teacher sampling (`$4.51`), contributing **1,880** C1-verified open-weight programs (`DeepSeek-V4.1-Flash`, `Qwen4-35B-A3B`, `MiMo-v2.6-Flash`) to the staged public teacher pool plus hard-subset diagnostic benchmarks.
- **Firecrawl (`firecrawl` — 150.0 credits settled, 400.0 reserved) and Tavily (30.0 credits settled, 300.0 reserved):** Discovered and scraped real public-sector policy pages for Screen v2 domain research (`12` Firecrawl credits), the PF-RealWorld 16-source scrape (`15` Firecrawl credits; 5 accepted sources — Maine and Phoenix retained as facts-only derivatives, NYPL withheld from release), and DATA-V2 staging (`123` Firecrawl credits + `30` Tavily queries).
- **Hugging Face Jobs (95.06 credits settled across 96 entries, 1.10 reserved):** Ran 1×RTX 6000 PRO Qwen3-4B rollouts, DPO/RFT/SDPO/SMPO training and evals (HF-R1 `5.04` credits, HF-R2 `5.09` credits, HF-R3 `10.86` credits; seed-101 trained in 1,129 s for 0.92 credits), alongside 1×H200 Muse-Glimmer-30B and Ministral-3-8B runs.
- **Daytona ($0.00 spent, 0 jobs):** Not used. All C1 sandbox verification ran locally in deterministic restricted-Python sandboxes.
- **White Circle ($0.00 settled across 4 entries, $1.00 open reservation — not claimed in `partner_tracks`):** Ran only small feasibility probes—4 synthetic inline-policy amendment checks (`WC-GUARD`, 4/4 expected flags, `$0.00` billed; head-to-head comparison paused under platform terms §3(b)(x)), plus a 2-trajectory probe (`6` events, `$0.00`) and a parked 2-step Brev `RL-MULTI` shaping smoke (0 tool calls). White Circle did not score training trajectories for any submitted checkpoint.
- **Other disclosed providers (not claimed in `partner_tracks`):** OpenAI (`$27.00` settled / `$9.50` reserved: baselines `$2.67`, blind adjudication of the 17 sealed real-statutes eval fixtures `$0.03`, and internal `TEACHER-POOL` frontier diagnostics `$24.30` withheld from the public open-weight dataset); SubQ (`$20.62` settled: internal diagnostic teacher runs withheld from the public dataset); NVIDIA Brev (`$0.00` settled / `$7.40` held pending invoice for a deleted 2×L40S smoke instance). No Lovable demo exists at this stage, so `lovable` is omitted from `partner_tracks`.

## Third-party materials and limitations

PolicyForge builds on White Circle Halo (`whitecircle/halo`), `Qwen/Qwen3-4B-Instruct-2507`, eCFR (`US-PD`), Catala examples (`Apache-2.0`), OPA Gatekeeper Library (`Apache-2.0`), and the pinned B6 retention benchmarks (`google/IFEval`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`) plus MIT `PolicyCompiler` and CC BY 4.0 `DeonticBench` (evaluation/firewall only).

**Limitations:** Execution in C1 certifies agreement on finite sampled witnesses rather than formal program equivalence. B1 balances changed and unchanged pairs and does not measure production reopening rates. Screen v2 error reads on Qwen3-4B show remaining failures in multi-clause precedence, currency/charge unit conversions, and inclusive time boundaries.
