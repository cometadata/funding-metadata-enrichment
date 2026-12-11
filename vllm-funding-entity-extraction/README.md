# funding-entity-extractor

High-throughput vLLM extraction package for structured funder and award metadata using Inkling 2 Mini (`cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant`). Both CLI entry points, `inkling-extract` and `funding-extract`, target the `inkling-2-mini` profile with offline in-process vLLM, DSpark multi-token prediction, automatic prefix caching, and direct token-ID prefill.

> **Deprecation notice.** Pre-Inkling Llama 3.1 8B Instruct + LoRA inference is deprecated on this branch and remains available on the `llama-3.1-8b-funding-entity-extraction` branch.

## Install

Install the client and Parquet pipeline dependencies, or include the `dev` extra for unit tests:

```bash
# Client and Parquet pipeline
uv pip install -e .

# Development and unit tests
uv pip install -e ".[dev]"
```

Inkling 2 Mini requires the pinned vLLM container image `vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d`, which bundles a custom `vllm` build registering `Inkling2LoopForConditionalGeneration`. Do not install `vllm` from PyPI inside that container because PyPI wheels lack `Inkling2LoopForConditionalGeneration` and overwrite the pinned build. Install this package with `uv pip install --no-deps -e .` or add `src` to `PYTHONPATH`.

## Inkling 2 Mini CLI

`inkling-extract` and `funding-extract` both default to the `inkling-2-mini` profile and `--backend offline` using in-process `vllm.LLM`. The default profile enables DSpark multi-token prediction with `num_speculative_tokens=7` and `draft_sample_method="greedy"`, automatic prefix caching, and direct token-ID prefill `(200010, 200001, 200004)`. Default limits are `max_model_len=24576`, `max_num_seqs=192`, `max_num_batched_tokens=16384`, and `max_input_chars=0` for unlimited statement length. You can also select `offline-async`, `completions`, or `chat` with `--backend`.

Run offline shard extraction:

```bash
inkling-extract run \
  --input /datasets/arxiv_stmts/data/shard-00000.parquet \
  --output shard-00000.extracted.parquet \
  --model /models/inkling \
  --metrics-json shard-00000.metrics.json
```

Pass `--no-dspark-mtp` to disable DSpark speculative decoding and raise concurrency for non-MTP runs:

```bash
inkling-extract run \
  --input shard.parquet \
  --output shard.extracted.parquet \
  --no-dspark-mtp \
  --max-num-seqs 512
```

Start an OpenAI-compatible server for online `completions` or `chat` clients, or forward extra `vllm serve` flags after `--`:

```bash
inkling-extract serve \
  --model /models/inkling \
  --port 8000
```

Run the 9-split benchmark evaluation and verify zero-degradation quality gates:

```bash
inkling-extract eval \
  --model /models/inkling \
  --splits-dir /tmp/eval_bundle/splits \
  --eval-dir /tmp/inkling_eval \
  --evaluate-script /tmp/eval_bundle/inkling-2-mini-free/evaluate.py \
  --baseline tinker_v5=/tmp/eval_bundle/tinker_v5_eval \
  --report-json /tmp/inkling_eval/report.json
```

`inkling-extract eval` exits `0` when all gates pass and `4` on any metric or paired bootstrap CI regression.

## Verified GPU throughput and quality

Benchmarks ran on Hugging Face Jobs using 1,000 production statements from `cometadata/arxiv-funding-statement-extractions` (`data/shard-00000.parquet`) and all 7,698 held-out rows across the 9-split, 24-language v5 evaluation benchmark scored with unmodified `evaluate.py`. Hourly rates reflect Hugging Face Jobs pricing ($5.00/hr for `h200x1`, $2.75/hr for `rtx-pro-6000x1`).

| Configuration | GPU | Raw stmts/s | Dedup stmts/s | Gen tok/s | Cost / 1M stmts (dedup) |
| --- | --- | ---: | ---: | ---: | ---: |
| Naive Inkling `vllm serve` (`--max-num-seqs 24 --enforce-eager`) | RTX PRO 6000 | 2.81 | 2.81 | 256 | $271.90 |
| Naive Inkling `vllm serve` (`--max-num-seqs 24 --enforce-eager`) | H200 | 3.56 | 3.56 | 330 | $390.10 |
| Inkling offline (`enable_prefix_caching`, `b256`, no MTP) | RTX PRO 6000 | 25.44 | 35.30 | 2,359 | $21.64 |
| Inkling offline (`--no-dspark-mtp`, `enable_prefix_caching`, `direct_text`, `b512`) | H200 | 66.92 | 80.05 | 6,211 | $17.35 |
| Inkling online (`ManagedVllmServer` + `completions`, DSpark `k=7`, `b192`) | H200 | 85.62 | 85.62 | 7,916 | $16.22 |
| Llama 3.1 8B Instruct + LoRA (legacy branch `llama-3.1-8b-funding-entity-extraction`, online `chat`, `b256`) | H200 | 86.29 | 86.29 | 8,190 | $16.09 |
| **Inkling default (`inkling-extract`, offline DSpark `k=7`, `enable_prefix_caching`, `direct_text`, `b192`)** | **H200** | **104.29** | **130.66** | **9,676** | **$10.63** |

Full 7,698-row 9-split benchmark results on 1x H200 against unquantized BF16 `tinker_v5` and unoptimized UE8M0 MXFP8 `--enforce-eager` (`b24`).

| Metric | BF16 `tinker_v5` | MXFP8 eager `b24` | `inkling-extract` (DSpark `k=7`, `b192`) | `inkling-extract` (`--no-dspark-mtp`, `b512`) |
| --- | ---: | ---: | ---: | ---: |
| `frozen5` macro Funder F1 (5,305 rows) | 91.13% | n/a | 91.02% | 90.96% |
| `frozen5` macro Award ID F1 (5,305 rows) | 88.73% | n/a | 88.63% | 88.57% |
| `topup3` macro Funder F1 (1,923 rows, 24 langs) | 91.96% | 91.71% | 92.04% | 92.09% |
| `topup3` macro Award ID F1 (1,923 rows, 24 langs) | 87.95% | 87.32% | 87.09% | 87.61% |
| `award_ownership` exact owner-set rate (470 papers) | 51.06% | n/a | 50.64% | 50.64% |
| `award_ownership` link F1 (470 papers) | 66.30% | n/a | 65.39% | 65.24% |
| Schema-valid JSON array rate (7,698 rows) | 99.97% | 99.90% | 99.96% | 99.96% |
| Significant 5,000-sample bootstrap 95% CI drops | baseline | baseline | 0 / 18 | 0 / 18 |
| 7,698-row inference wall time on 1x H200 | n/a | >2,100 s | 140.2 s | 218.7 s |

## Crash-safe Parquet sink and output schema

Input Parquet files must contain the `--text-field` column, defaulting to `predicted_statements`, as `list<string>` or scalar `string`, plus every column listed in `--row-id-fields`, defaulting to `arxiv_id,row_idx`. Rows where `--text-field` is null or empty skip GPU dispatch.

The output Parquet preserves every input column with its exact PyArrow type and appends six columns:

- `extracted_funders` stores `list<list<struct<funder_name, awards: list<struct<award_ids, funding_scheme, award_title>>>>>`, parallel-indexed with each row's statements, with `null` entries on parse or request errors.
- `extraction_raw` stores the model output string per statement after stripping Inkling wire control tokens.
- `extraction_error` stores `null` on success or an error string such as `"ParseError: ..."` or `"HTTPError: ..."`.
- `extraction_latency_ms` stores per-statement latency in milliseconds.
- `extraction_prompt_tokens` stores prompt token counts per statement.
- `extraction_completion_tokens` stores generated token counts per statement.

During extraction, `WindowedParquetSink` writes each completed window to an fsynced checkpoint file under `<output>.parts/part-NNNNNN.parquet` via atomic rename. At completion, single-part runs rename directly into `<output>` in O(1) time, and multi-part runs stream row groups through `<output>.compact.tmp` before atomically replacing `<output>`.

Re-running with the same `--output` scans existing keys in `<output>` and `<output>.parts/` and skips completed rows without booting a GPU engine when zero unseen rows remain. Passing `--no-resume` refuses to overwrite an existing output or checkpoint directory and returns exit code `2`.

## Python API

Call `extract_statements` against a running Inkling 2 Mini vLLM server:

```python
import asyncio
from funding_entity_extractor import extract_statements


async def main() -> None:
    results = await extract_statements(
        ["This work was supported by NSF grant DMS-1613002."],
        vllm_url="http://localhost:8000",
        concurrency=256,
    )
    for item in results:
        print(item.funders, item.error)


asyncio.run(main())
```

Call `execute_parquet_pipeline` for crash-safe streaming Parquet extraction with structured `RunTelemetry`:

```python
from funding_entity_extractor import RunConfig, execute_parquet_pipeline

cfg = RunConfig.for_profile(
    input="shard.parquet",
    output="shard.extracted.parquet",
    model_path_or_repo="/models/inkling",
    metrics_json_path="shard.metrics.json",
)
telemetry = execute_parquet_pipeline(cfg)
print(telemetry.rows_written, telemetry.statements_per_sec)
```

## Hugging Face Jobs

The container-native production shard extraction and 9-split benchmark evaluation runner lives in `hf_jobs/jobs/funding_entity_extractor/inkling_hf_job.py`. See [hf_jobs/jobs/funding_entity_extractor/README.md](../hf_jobs/jobs/funding_entity_extractor/README.md) for complete flags and Hub upload safety controls.

Run an Inkling 2 Mini shard job on Hugging Face Jobs using the pinned vLLM image:

```bash
hf jobs run --flavor h200x1 --timeout 45m --secrets HF_TOKEN \
  -v ./stage:/code \
  -v hf://datasets/cometadata/arxiv-funding-statement-extractions:/datasets/arxiv_stmts \
  -v hf://models/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant:/models/inkling \
  vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d \
  python3 -u /code/inkling_hf_job.py shard \
    --input-path /datasets/arxiv_stmts/data/shard-00000.parquet \
    --run-name h200-shard-0
```
