# Frozen B6 development slices

These evaluation-only JSONL files reproduce the already measured B6 development inputs. The manifest records each original public source revision and file hash, plus the derived slice hash and count. PolicyForge checks those derived hashes before scoring. Shipping the frozen slices avoids a Parquet dependency in the vLLM image.

| Source | Rows | Metadata and license |
|---|---:|---|
| Google IFEval | 42 | [Apache-2.0](https://huggingface.co/datasets/google/IFEval/blob/966cd89545d6b6acfd7638bc708b98261ca58e84/README.md) |
| OpenAI GSM8K | 200 | [MIT](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) |
| TIGER-Lab MMLU-Pro | 200 | [Pinned dataset card declares MIT](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/README.md) |

PolicyForge selected the development bucket, applied the eligibility filters and normalized prompts and answer keys. These files are for evaluation.

The MMLU-Pro code repository publishes an Apache-2.0 license separately. [Project license](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/main/LICENSE)
