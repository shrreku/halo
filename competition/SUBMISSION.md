# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`)
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `baseten`, `white-circle` (**TODO-FINAL** confirm final partner list)
- Team lead: @shrreku
- Branch of the public fork that holds the final code: **TODO-FINAL** confirm `sub/ft-mistral`

## What changed and why

PolicyForge compiles each version of an amended written policy once into an executable restricted-Python `decide(case)` rule without seeing evaluation cases, then executes both versions in our deterministic C1 sandbox on paired changed and unchanged records (B1). On `Ministral-3-8B-Instruct-2512-BF16`, we diagnose and fix silent prompt truncation caused by Ministral-3's 543-token native default system prompt (`max_prompt_length=1792`, pinned clock template SHA-256 `1c48364ea8a88e63ef1646dce9489966bae88cc03f1958212af90c27d225b3bc`), target language-tower-only rank-64 LoRA projections, and train with length-normalized Halo SMPO over NYPL-free, open-weight C1-verified surgical-repair pairs (`0` overlap across 12 eval anchor suites). Pre-registered selection rules and claim-status tags are frozen in `docs/writeup/preregistered-gates.md`.

## Result

Arm 2 seed 303 at checkpoint-64 improved report-only MIT PolicyCompiler case accuracy from 10.95% to 42.29% across 79 policies and 201 cases. ALLOW recall rose from 0.84% to 33.61%. Three-seed dev rose from 0.531 to 0.767, screen-v2 from 0.394 to 0.413, and real-statutes from 0.610 to 0.654. Three-seed dev-hard fell from 0.206 to 0.194. An independent repeat at training seed 101 missed the dev and screen-v2 gates (0.313 and 0.245), while real-statutes improved to 0.725. The PolicyCompiler gain is from seed 303. TODO-FINAL records the locked candidate and evidence.

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (training) and `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (evaluation) on 1× `RTX 6000 PRO` / `H200` / `H100` GPU from a clean submission checkout anchored at Halo 1.3.0 `d18283633f241412d888c2d9a3c3858698be38bd`. `submission_eval.py` stages weights once anonymously (`token=False`) and forces all evaluation subprocesses **100% offline** (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, API keys scrubbed). Because `Ministral-3-8B-Instruct-2512-BF16` is a composite `Mistral3ForConditionalGeneration` architecture whose raw PEFT LoRA adapters are rejected by vLLM, adapter evaluation uses `--engine transformers` (zero prefix caching, post-`e5089f6` Mistral-3 `[TOOL_CALLS]` token preservation); standalone merged BF16 exports (`scripts/export_merged_bf16.py`, no composite LoRA) run under `--engine vllm` with `--no-prefix-caching` (`enable_prefix_caching=False`) enabled by default.

### Judge CLI (Halo Submission Template Compliant — Matched Base + Tuned, 3 Seeds)

```sh
# Score matched Base + Tuned on 3 fresh seeds + Screen v2 + Real-statutes + B6 + Tool-Use-80 (100% offline):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval \
  --root /tmp/policyforge-ft-mistral --arm both --suite core \
  --seeds 303 101 202 --engine transformers

# Score external MIT PolicyCompiler (fixed 201-case non-exposed set):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval \
  --root /tmp/policyforge-ft-mistral --arm both --suite policycompiler --engine transformers

# Score a standalone merged BF16 checkpoint under vLLM (--no-prefix-caching enforced by submission_eval.py):
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python competition/policyforge/scripts/submission_eval.py eval \
  --root /tmp/policyforge-ft-mistral --arm base --model /path/to/merged-bf16-ministral3 \
  --suite core --seeds 303 101 202 --engine vllm
```

### Short smoke (`run.command`, 24 dev amendments at seed 303)

```sh
sh -c 'script=competition/policyforge/scripts/submission_eval.py; if [ ! -f "$script" ]; then script=/tmp/policyforge-ft-mistral/evaluator/scripts/submission_eval.py; fi; exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$script" smoke --root /tmp/policyforge-ft-mistral --arm tuned --engine transformers "$@"' policyforge
```

Append `--fixture` for a 60-second CPU dry-run with zero network and zero GPU.

## What it builds on

- White Circle Halo SMPO trainer and Ministral-3 model support (`https://github.com/whitecircle/halo`).
- `mistralai/Ministral-3-8B-Instruct-2512-BF16@fb3313d27dd71163eb24636a1845883489b542f2`.
- Licensed policy sources: U.S. eCFR (`US-PD`), Federal Register (`US-PD`), Catala examples (`Apache-2.0`), OPA Gatekeeper Library (`Apache-2.0`), facts-only Maine/Phoenix web derivatives (NYPL withheld).
- Offline evaluation & firewall benchmarks (never trained on): MIT PolicyCompiler, DeonticBench (CC BY 4.0), and B6 (`google/IFEval`, `openai/gsm8k`, `TIGER-Lab/MMLU-Pro`).

## Limits

C1 verification checks finite sampled witnesses rather than formal program equivalence. Five earlier Ministral post-training runs (sigmoid DPO, RFT-SFT, off-policy teacher SMPO, SDPO with `-23` GSM8K, and LoRA-scale souping) failed our pre-registered gates and are documented alongside our gains. Matched numerical evaluation requires `enable_prefix_caching=False` and the pinned chat template date (`2026-12-05`).

## Acknowledgment

- Rules read and accepted by: @shrreku, 2026-12-03
