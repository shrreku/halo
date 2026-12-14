# PolicyForge (`ft-meta`): Execution-Verified Policy Compilation with Muse-Glimmer-30B via N3-Clean ATEM-Native Halo SMPO

- **Track:** `ft-meta` (White Circle Halo Competition)
- **Team lead:** `@shrreku`
- **Base model:** `meta-models/Muse-Glimmer-30B` @ `1297fd7dfeac4598948a5d15886968435c81c2b7` (`apache-2.0`)
- **Published adapter (2 seeds):** [`shreku/policyforge-muse-glimmer-30b-n3-clean`](https://huggingface.co/shreku/policyforge-muse-glimmer-30b-n3-clean) @ `4faafe53b2de549e5fa3fca89d65ffef5b5cab8c` (primary `s303` SHA-256 `43312771c4b49f40c07a4c2bc0cca8db786178ef9349ba27f98f961af61bba60`; replication `s101` included under `replication_s101/`)
- **Published training dataset (801 rows, 0 eval firewall conflicts):** [`shreku/policyforge-n3-clean-atem-native`](https://huggingface.co/datasets/shreku/policyforge-n3-clean-atem-native) @ `42f6e3f2f1ad4f3ec7eb389275e832829aa31bb4` (`n3_clean_atem_native.jsonl`, SHA-256 `56f7564470f10d7f15aeaad0f2d93ae828f1c68288af866d6f5b8bd5171ac291`)

## 1. What We Built and Why

PolicyForge is **compile-once policy CI/CD**. Given an old written policy (`v1`), an amended policy (`v2`), and a typed case schema, the model compiles each version once into an executable restricted-Python `decide(case)` function without ever seeing evaluation cases. Both compiled rules execute inside our deterministic C1 sandbox over balanced changed and unchanged paired cases (metric **B1**).

## 2. Method (Halo 1.3.0 SMPO + ATEM-Native Tool Preservation)

We train `Muse-Glimmer-30B` in **White Circle Halo 1.3.0** (`scripts/training/preference/smpo.py`) with language-tower LoRA (`r=64, alpha=128`), length-normalized SMPO (`loss_type=smooth_lower_bound, chosen_sft_ratio=1.0, beta=1.0, target_margin=0.4, lr=5e-5, 2 epochs`), replicated independently across two training seeds (`s303` and `s101`):
- **Execution-verified preference data (`n3_clean_atem_native.jsonl`, 801 rows):** Every chosen program passes C1 sandbox agreement against ground truth; zero overlap across our canonical evaluation firewall.
- **ATEM-native tool preservation:** Earlier ablations (`H-018`, `N1`) regressed Muse-Glimmer's native `to=<tool>` calling channel when trained on generic tool formatting. `N3-Clean` includes 128 native `to=<tool>` positive tool-calling and clarify/abstain triplets, driving false-action rate to `0.0%` and clarification accuracy to `100%` on both seeds.
- **Verified BF16 merge precision:** Both seeds pass strict BF16 retention checks (`s303: cos=0.9694, proj=0.9948, ret_err=0.2539`; `s101: cos=0.9687, proj=0.9945, ret_err=0.2569`).

## 3. Matched Official Results (`vllm-0.32.0-1.3.0`, RTX PRO 6000 WS, Greedy, Prefix Caching Off)

| Metric | Base E0 | `N3-Clean s303` (Primary) | `N3-Clean s101` (Replication) | 2-Seed Mean Δ vs Base |
|---|---:|---:|---:|---:|
| **Prospective Sealed 24-AST `fresh_blind_v5` Macro B1** | `0.8241` | **`0.9054` (`+8.13 pp`)** | **`0.8830` (`+5.89 pp`)** | **`+7.01 pp`** |
| — `periodic_bounded_windows` | `0.4760` | **`0.8823` (`+40.63 pp`)** | **`0.7552` (`+27.92 pp`)** | **`+34.28 pp`** |
| — `cross_table_multi_key_lookup` | `0.8344` | **`0.9167` (`+8.23 pp`)** | **`0.9167` (`+8.23 pp`)** | **`+8.23 pp`** |
| — `stateful_eligibility_and_deadlines` | `0.8063` | **`0.8677` (`+6.14 pp`)** | **`0.8094` (`+0.31 pp`)** | **`+3.23 pp`** |
| — `sparse_distractor_schemas` *(honest regression)* | `0.8729` | `0.8073` (`-6.56 pp`) | `0.8583` (`-1.46 pp`) | `-4.01 pp` |
| — Reopening Recall / FAR / Invalid Rate | `85.8% / 10.7% / 3.8%` | **`92.8% / 4.6% / 0.7%`** | **`90.1% / 4.9% / 0.7%`** | **`+5.7 / -5.9 / -3.1 pp`** |
| **`dev-hard` 3-Seed Mean B1** (`303/101/202`) | `0.4257` | **`0.5071` (`+8.14 pp`)** | **`0.6431` (`+21.74 pp`)** | **`+14.94 pp`** |
| **`dev` 3-Seed Mean B1** (`303/101/202`) | `0.9894` | **`0.9936` (`+0.42 pp`)** | `0.9872` (`-0.22 pp`) | `+0.10 pp` |
| **`real_statutes` B1** (17 real statutes) | `0.9915` | **`1.0000` (`100%`)** | **`1.0000` (`100%`)** | **`+0.85 pp`** |
| **`screen_v2` B1** *(honest dip)* | `0.7708` | `0.7656` (`-0.52 pp`) | `0.7240` (`-4.69 pp`) | `-2.60 pp` |
| **`Tool-Use-80` Overall** (`FAR / Clarify`) | `0.9375` (`9.4% / 81.3%`) | **`0.9875` (`0.0% / 100%`)** | **`0.9875` (`0.0% / 100%`)** | **`+5.00 pp`** |
| **`B6` IFEval (42) / GSM8K (200) / MMLU-Pro (200)** | `36 / 178 / 137` | **`42 / 190 / 149`** | **`39 / 190 / 154`** | **`+10.7 / +6.0 / +7.3 pp`** |

### Prompt-vs-Weight Disentanglement Control (`Base + H-020`)
Under our non-primary `strong_contract` prompt (`Base + H-020`), unmodified Base reaches `fresh_blind_v5 = 0.9366` (`reopen_recall=0.9514, FAR=0.0187, invalid=0.0`). This shows a major fraction of Base's `fresh_blind_v5` error stems from sandbox-contract compliance. `N3-Clean` internalizes **`+7.01 pp`** (`0.8241 → 0.9054 / 0.8830`) directly into model weights under the standard zero-hint prompt while also delivering weight-only gains that contract prompting cannot touch: `Tool-Use-80` (`93.8% → 98.8%`, `0.0% FAR`), `IFEval` (`36 → 42/39`), `GSM8K` (`178 → 190/190`), `MMLU-Pro` (`137 → 149/154`), and `dev-hard` (`+14.94 pp`).

## 4. Platforms Used
- **Modal:** Halo 1.3.0 `N3-Clean` 2-seed SMPO training and matched offline vLLM ablations.
- **Nebius Token Factory:** Multi-teacher open-weight program synthesis (5,568 C1-verified programs across DeepSeek, Kimi, Nemotron, GLM, Qwen, MiniMax, Beam).
- **Baseten:** Open-weight DeepSeek / Kimi / Beam teacher inference (4,193 C1-verified programs).
- **Vast.ai:** Official Check #8 3-seed matched release evaluations and prospective sealed 24-AST `fresh_blind_v5` + `Base + H-020` verification on On-Demand `RTX_PRO_6000_WS`.

## 5. Honest Caveats & Limitations
- `screen_v2` dipped slightly (`0.7708 → 0.7656 / 0.7240`) and `sparse_distractor_schemas` on `fresh_blind_v5` dipped (`0.8729 → 0.8073 / 0.8583`).
- `Base + H-020` (`0.9366`) outperforms standard-prompt `N3-Clean` (`0.9054 / 0.8830`) on `fresh_blind_v5` alone, though without `N3-Clean`'s zero-prompt-overhead weight gains on tools, B6, and `dev-hard`.
- C1 sandbox execution verifies finite sampled witnesses rather than formal program equivalence.
