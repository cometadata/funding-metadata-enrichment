# Funding entity parser HF Jobs runner

This directory holds `funding_entity_parse_hf_job.py`, the container-native Hugging Face Jobs runner for vLLM funding entity parsing. It covers offline in-process shard extraction, managed-server online `completions` and `chat` runs, crash-resume verification, and 9-split benchmark evaluation.

> **Deprecation notice.** Pre-Inkling Llama 3.1 8B Instruct + LoRA inference and the legacy `benchmark_hf_job.py` runner are deprecated on this branch and remain available on the `llama-3.1-8b-funding-entity-extraction` branch.

## Inkling 2 Mini container runner

`funding_entity_parse_hf_job.py` targets the pinned container image `vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d`, which ships the custom `vllm==0.34.1rc1.dev353+g94e09ea83` build with `Inkling2LoopForConditionalGeneration`. Never install `vllm` from PyPI inside this container. If `funding_entity_parser` is not installed in site-packages, the script prepends `/code/vllm-funding-entity-parsing/src` or the repository-relative `vllm-funding-entity-parsing/src` directory to `sys.path`.

By default, `--model` resolves to `/models/inkling` when `/models/inkling/config.json` exists and falls back to `cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant`. Both subcommands default to `--backend offline`, `--dspark-mtp` with `num_speculative_tokens=7` and `draft_sample_method="greedy"`, Hopper SM90 W8A8 FP8 runtime patches, V2 `FULL_AND_PIECEWISE` CUDA graphs up to `1024` decode requests and `16384` prefill tokens, `--enable-prefix-caching`, `--max-num-seqs 1024`, and `--max-num-batched-tokens 16384`.

### Production shard extraction

Stage `funding_entity_parse_hf_job.py` and `vllm-funding-entity-parsing/src` into a local directory mounted at `/code`, then run `shard` against a mounted Parquet file via `--input-path` or a Hub file via `--dataset` and `--input-file`:

```bash
hf jobs run --namespace cometadata --flavor h200 --timeout 45m --secrets HF_TOKEN \
  -v ./stage:/code \
  -v hf://datasets/cometadata/arxiv-funding-statement-extractions:/datasets/arxiv_stmts \
  -v hf://models/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant:/models/inkling \
  vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d \
  python3 -u /code/funding_entity_parse_hf_job.py shard \
    --input-path /datasets/arxiv_stmts/data/shard-00000.parquet \
    --text-field predicted_statements \
    --row-id-fields arxiv_id,row_idx \
    --run-name h200-shard-0
```

Common `shard` options:

- `--max-samples`, `--num-shards`, and `--shard-index` filter non-empty rows and slice the input while preserving the exact input PyArrow schema in `staged_input.parquet`.
- `--backend` selects `offline`, `offline-async`, `completions`, or `chat`. Add `--spawn-server --port 8000` with `completions` or `chat` to manage `vllm serve` through `ManagedVllmServer`.
- `--no-dspark-mtp` disables DSpark speculative decoding for fallback runs such as `--max-num-seqs 512`.
- `--verify-crash-resume` executes the first half of the staged input into `predictions.parquet`, resumes the full staged input into the same file, and verifies exact total row count, zero duplicate composite keys, zero fatal HTTP or engine errors, and at most 2% raw-statement JSON parse errors.

Each run writes `predictions.parquet`, `metrics.json`, and `run_config.json` under `<output-dir>/<run-name>` and prints a single-line JSON summary between `===BENCHMARK_JSON_START===` and `===BENCHMARK_JSON_END===`.

### Nine-split benchmark evaluation

Run all nine held-out splits, score them with unmodified `evaluate.py`, and check zero-degradation quality gates:

```bash
hf jobs run --namespace cometadata --flavor h200 --timeout 45m --secrets HF_TOKEN \
  -v ./stage:/code \
  -v hf://models/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant:/models/inkling \
  vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d \
  python3 -u /code/funding_entity_parse_hf_job.py eval \
    --eval-bundle /code/eval_bundle.tar.gz \
    --eval-dir /tmp/inkling_eval \
    --report-json /tmp/inkling_eval/report.json
```

Pass `--eval-bundle` to unpack a `.tar.gz` archive to `/tmp/eval_bundle`. The runner discovers `splits/`, `inkling-2-mini-free/evaluate.py`, and `tinker_v5_eval/` automatically, and explicit `--splits-dir`, `--evaluate-script`, or repeatable `--baseline NAME=DIR` arguments take precedence. The summary between `===BENCHMARK_JSON_START===` and `===BENCHMARK_JSON_END===` reports gate metrics, paired bootstrap 95% confidence intervals, wall seconds, raw and deduplicated statements per second, completion tokens per second, and peak GPU VRAM in MB. The command returns `0` when all gates pass and `4` on any gate failure.

## Safe Hub upload policy

`funding_entity_parse_hf_job.py shard` defaults `--push-to-hub` to `None`, so runs write local artifacts only unless you opt in. Passing `--no-push` always skips Hub upload.

Passing `--push-to-hub <namespace>/<repo>` commits `predictions.parquet`, `metrics.json`, `run_config.json`, and any `serve.log` in one atomic `HfApi.create_commit` call with exponential backoff on HTTP 412, 429, and 5xx errors. The uploader creates target repositories as private by default, and `--no-private` overrides that setting. Any repository under `cometadata/*` fails immediately with `PermissionError` unless you pass `--allow-public-cometadata`.

## Verified Hugging Face Jobs benchmarks

Measured on Hugging Face Jobs (`h200x1` at $5.00/hr and `rtx-pro-6000x1` at $2.75/hr) across `cometadata/arxiv-funding-statement-extractions` (`data/shard-00000.parquet`) and the full 7,698-row, 9-split, 24-language v5 held-out benchmark.

| Workload | Runner / Mode | GPU | Throughput | Gen tok/s | Peak VRAM | Result |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 1,000-stmt ArXiv slice | Naive `vllm serve` (`b24`, `--enforce-eager`) | RTX PRO 6000 | 2.81 stmts/s | 256 | 93.4 GB | Baseline ($271.90 / 1M) |
| 1,000-stmt ArXiv slice | Naive `vllm serve` (`b24`, `--enforce-eager`) | H200 | 3.56 stmts/s | 330 | 131.5 GB | Baseline ($390.10 / 1M) |
| 1,000-stmt ArXiv slice | Llama 3.1 8B LoRA (legacy branch `llama-3.1-8b-funding-entity-extraction`, `chat`, `b256`) | H200 | 86.29 stmts/s | 8,190 | 131.8 GB | Baseline ($16.09 / 1M) |
| 1,000-stmt ArXiv slice | Inkling offline DSpark `k=7` (`b192`) | H200 | 104.29 raw / 130.66 dedup stmts/s | 9,676 | 136.7 GB | $13.33 raw / $10.63 dedup per 1M (29.3x raw / 36.7x dedup vs naive) |
| 3,000-row ArXiv shard | `funding_entity_parse_hf_job.py shard` (offline DSpark `k=7`) | H200 | 79.49 stmts/s (3,460 stmts in 43.5 s) | 7,380 | 136.7 GB | 99.77% parse ok, 0 fatal errors |
| 1,000-row ArXiv shard | `funding_entity_parse_hf_job.py shard --backend completions --spawn-server` | H200 | 85.62 stmts/s (1,196 stmts in 14.0 s) | 7,916 | 136.6 GB | Online DSpark `k=7` verified |
| 800-row ArXiv shard | `funding_entity_parse_hf_job.py shard --verify-crash-resume` | H200 | 400 committed + 400 resumed | n/a | 134.3 GB | 800 unique keys, 0 duplicates |
| 7,698-row 9-split v5 eval | `funding_entity_parse_hf_job.py eval` (offline DSpark `k=7`, `b192`) | H200 | 54.89 stmts/s (140.2 s inference) | 7,602 | 142.0 GB | 0 / 18 bootstrap CI drops, 99.96% valid JSON |
| 7,698-row 9-split v5 eval | `funding_entity_parse_hf_job.py eval` (stock `2p/k8` `...-variant`, SM90 W8A8 FP8, `b512`, Job `6b1cd53f83f78225c49ffbcd`) | H200 | 91.15 stmts/s (84.5 s inference) | 10,700 | 141.2 GB | 1 / 18 CI drop (`bare/arxiv_test` `-0.0034`), 99.97% valid JSON |
| 10,000-row ArXiv `shard-00000` | `funding_entity_parse_hf_job.py shard` (`2p/k4` `...-ct1`, SM90 W8A8 FP8, `b512`, Job `6b1cd00883f78225c49fed06`) | H200 | 474.02 unique raw / 504.63 dedup stmts/s (11,558 stmts in 22.90 s inference / 78.99 s total) | 16,555 | 135.2 GB | 99.94% parse ok (11,551 / 11,558), exact 6-col schema match |
| 7,698-row 9-split v5 eval | `funding_entity_parse_hf_job.py eval` (`2p/k4` `...-ct1`, SM90 W8A8 FP8, `b512`, Job `6b1cd00883f78225c49fed06`) | H200 | 204.29 stmts/s (37.68 s inference) | 12,944 | 139.8 GB | 99.87% valid JSON, 9 / 18 CI drops (passes all clean bare & context Funder CIs), 3.72x faster eval |
| 10,000-row ArXiv `shard-00000` | `funding_entity_parse_hf_job.py shard` (`1p/k4` `...-fast`, SM90 W8A8 FP8, `b1024`, Job `6b1cd00683f78225c49fecfe`) | H200 | 858.28 unique raw / 913.70 dedup stmts/s (11,558 stmts in 12.65 s inference / 75.8 s total) | 29,228 | 138.9 GB | 99.95% parse ok (11,552 / 11,558), exact 6-col schema match |
| 800-row ArXiv shard | `funding_entity_parse_hf_job.py shard --verify-crash-resume` (`1p/k4` `...-fast`, Job `6b1cd00683f78225c49fecfe`) | H200 | 619.2 stmts/s (400 committed + 400 resumed) | 19,040 | 138.6 GB | 800 unique keys, 0 duplicates, 0.41% parse error rate |
| 7,698-row 9-split v5 eval | `funding_entity_parse_hf_job.py eval` (`1p/k4` `...-fast`, SM90 W8A8 FP8, `b1024`, Job `6b1cd00683f78225c49fecfe`) | H200 | 341.10 stmts/s (22.57 s inference) | 21,015 | 141.2 GB | 99.91% valid JSON (7,691 / 7,698), 12 / 18 CI drops vs `2p/k8` `tinker_v5` (exit 4), 6.21x faster eval |
