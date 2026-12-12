#!/usr/bin/env python3
"""Container-native Hugging Face Jobs runner for Inkling 2 Mini funding extraction.

Built for the pinned Inkling vLLM container image:
    vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d

This script runs directly against the container's custom vLLM build and never
pip-installs vllm from PyPI. If `funding_entity_extractor` is not installed in
the container environment, the runner prepends the local package source tree
from `/code/vllm-funding-entity-extraction/src` or the repo-relative source
directory to `sys.path`.

Example shard invocation:
    hf jobs run --flavor h200x1 --timeout 45m --secrets HF_TOKEN \\
      -v ./stage:/code \\
      -v hf://datasets/cometadata/arxiv-funding-statement-extractions:/datasets/arxiv_stmts \\
      -v hf://models/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant:/models/inkling \\
      vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d \\
      python3 -u /code/inkling_hf_job.py shard \\
        --input-path /datasets/arxiv_stmts/data/shard-00000.parquet \\
        --run-name h200-shard-0

Example eval invocation:
    hf jobs run --flavor h200x1 --timeout 45m --secrets HF_TOKEN \\
      -v ./stage:/code \\
      -v hf://models/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant:/models/inkling \\
      vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d \\
      python3 -u /code/inkling_hf_job.py eval \\
        --eval-bundle /code/eval_bundle.tar.gz \\
        --eval-dir /tmp/inkling_eval
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any, Mapping, Sequence


CONTAINER_IMAGE = (
    "vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d"
)
DEFAULT_MOUNTED_MODEL_DIR = Path("/models/inkling")
DEFAULT_DATASET = "cometadata/arxiv-funding-statement-extractions"
DEFAULT_BUNDLE_EXTRACT_DIR = Path("/tmp/eval_bundle")
BENCHMARK_JSON_START = "===BENCHMARK_JSON_START==="
BENCHMARK_JSON_END = "===BENCHMARK_JSON_END==="

_BACKEND_CHOICES = ("offline", "offline-async", "completions", "chat")
_CUDAGRAPH_CHOICES = ("AUTO", "NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
_ONLINE_BACKENDS = frozenset(("completions", "chat"))

logger = logging.getLogger("inkling_hf_job")


def ensure_package_on_sys_path() -> Path | None:
    """Prepend local vllm-funding-entity-extraction/src if runtime module is unavailable."""
    try:
        if importlib.util.find_spec("funding_entity_extractor.runtime") is not None:
            return None
    except (ImportError, ModuleNotFoundError, ValueError):
        pass

    candidates: list[Path] = [Path("/code/vllm-funding-entity-extraction/src")]
    resolved = Path(__file__).resolve()
    if len(resolved.parents) > 3:
        candidates.append(resolved.parents[3] / "vllm-funding-entity-extraction" / "src")

    for candidate in candidates:
        if (candidate / "funding_entity_extractor" / "runtime.py").is_file():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            for mod_name in list(sys.modules):
                if mod_name == "funding_entity_extractor" or mod_name.startswith(
                    "funding_entity_extractor."
                ):
                    sys.modules.pop(mod_name, None)
            importlib.invalidate_caches()
            return candidate
    return None


ensure_package_on_sys_path()

from funding_entity_extractor.backends import InferenceBackend
from funding_entity_extractor.eval_runner import EvalConfig, EvalGateReport, run_eval_suite
from funding_entity_extractor.profiles import (
    INKLING_MODEL_REPO,
    CudagraphV2Spec,
    DSparkMtpSpec,
    LoopGuardSpec,
    ModelProfile,
    VllmEngineSpec,
    get_profile,
)
from funding_entity_extractor.run_driver import RunConfig, RunTelemetry, execute_parquet_pipeline
from funding_entity_extractor.runtime import (
    GpuMemoryMonitor,
    HubUploadSpec,
    ManagedVllmServer,
    commit_artifacts_to_hub,
    is_protected_cometadata_repo,
    probe_cuda,
)
from funding_entity_extractor.schema import TextFieldMode, validate_input_schema
from funding_entity_extractor.serve import ServeConfig
from funding_entity_extractor.sm90.spec import Sm90PatchSpec
from funding_entity_extractor.tokenization import TokenPromptEncoder


def default_model_path(mounted_model_dir: Path = DEFAULT_MOUNTED_MODEL_DIR) -> str:
    """Prefer the mounted Inkling model volume when config.json exists, else HF repo ID."""
    if (mounted_model_dir / "config.json").is_file():
        return str(mounted_model_dir)
    return INKLING_MODEL_REPO


def _add_engine_and_server_flags(parser: argparse.ArgumentParser, prof: ModelProfile) -> None:
    eng = prof.engine
    parser.add_argument(
        "--model",
        default=default_model_path(),
        help="Local model directory or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--backend",
        choices=_BACKEND_CHOICES,
        default=prof.default_backend,
        help="Execution backend (offline in-process vLLM by default).",
    )
    parser.add_argument(
        "--spawn-server",
        action="store_true",
        default=False,
        help="Spawn and manage a local vllm serve process for completions or chat backends.",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port for local vllm serve.")
    parser.add_argument(
        "--vllm-url",
        default=None,
        help="Remote or local vLLM base URL when not using --spawn-server.",
    )
    parser.add_argument("--served-name", default=prof.served_name)
    parser.add_argument(
        "--dspark-mtp",
        action=argparse.BooleanOptionalAction,
        default=eng.speculative is not None,
        help="Enable or disable Inkling2 DSpark MTP (num_speculative_tokens=7).",
    )
    parser.add_argument(
        "--sm90-patches",
        action=argparse.BooleanOptionalAction,
        default=bool(eng.sm90_patches is not None and eng.sm90_patches.enabled),
        help="Enable or disable Hopper SM90 W8A8 FP8 and kernel runtime patches.",
    )
    parser.add_argument("--max-num-seqs", type=int, default=eng.max_num_seqs)
    parser.add_argument("--max-num-batched-tokens", type=int, default=eng.max_num_batched_tokens)
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=eng.enable_prefix_caching,
        help="Enable or disable vLLM automatic prefix caching.",
    )
    parser.add_argument("--max-model-len", type=int, default=prof.budget.max_model_len)
    parser.add_argument("--max-tokens", type=int, default=prof.budget.max_output_tokens)
    parser.add_argument("--gpu-memory-utilization", type=float, default=eng.gpu_memory_utilization)
    parser.add_argument("--tensor-parallel-size", type=int, default=eng.tensor_parallel_size)
    parser.add_argument(
        "--gpu-replicas",
        type=int,
        default=eng.gpu_replicas,
        help="Number of co-resident offline vLLM engine replicas on the GPU.",
    )
    parser.add_argument("--enforce-eager", action="store_true", default=eng.enforce_eager)
    parser.add_argument("--cudagraph-mode", choices=_CUDAGRAPH_CHOICES, default=eng.cudagraph_mode)
    parser.add_argument("--loop-guard", action="store_true", default=eng.loop_guard.enabled)
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument("--http-micro-batch-size", type=int, default=24)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--readiness-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--allow-cpu", action="store_true", default=False)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with shard and eval subcommands for Inkling 2 Mini."""
    prof = get_profile("inkling-2-mini")

    p = argparse.ArgumentParser(
        prog="inkling_hf_job.py",
        description="Container-native Hugging Face Jobs runner for Inkling 2 Mini.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("shard", help="Run crash-safe Parquet shard extraction.")
    s.add_argument(
        "--input-path",
        default=None,
        help="Local or mounted input Parquet path.",
    )
    s.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Hugging Face dataset repo used when --input-file is set.",
    )
    s.add_argument(
        "--input-file",
        default=None,
        help="Parquet filename inside --dataset downloaded via hf_hub_download.",
    )
    s.add_argument("--text-field", default="predicted_statements")
    s.add_argument(
        "--row-id-fields",
        default="arxiv_id,row_idx",
        help="Comma-separated columns forming the resume key.",
    )
    s.add_argument("--max-samples", type=int, default=None)
    s.add_argument("--num-shards", type=int, default=1)
    s.add_argument("--shard-index", type=int, default=0)
    _add_engine_and_server_flags(s, prof)
    s.add_argument("--write-batch-size", type=int, default=256)
    s.add_argument("--window-max-rows", type=int, default=16384)
    s.add_argument("--log-every", type=int, default=50)
    s.add_argument("--no-resume", action="store_true", default=False)
    s.add_argument(
        "--verify-crash-resume",
        action="store_true",
        default=False,
        help="Run first half of staged input, then resume full input and verify exact recovery.",
    )
    s.add_argument("--output-dir", default="./inkling_results")
    s.add_argument("--run-name", default=None)
    s.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional target Hub dataset repo (disabled when unset).",
    )
    s.add_argument(
        "--no-push",
        action="store_true",
        default=False,
        help="Disable Hub upload even when --push-to-hub is supplied.",
    )
    s.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create target Hub repo as private when uploading.",
    )
    s.add_argument(
        "--allow-public-cometadata",
        action="store_true",
        default=False,
        help="Explicit opt-in required before pushing to any cometadata/* repository.",
    )

    e = sub.add_parser("eval", help="Run 9-split Inkling 2 Mini benchmark evaluation.")
    e.add_argument(
        "--eval-bundle",
        type=Path,
        default=None,
        help="Optional .tar.gz eval bundle unpacked to /tmp/eval_bundle.",
    )
    e.add_argument(
        "--bundle-extract-dir",
        type=Path,
        default=DEFAULT_BUNDLE_EXTRACT_DIR,
        help="Destination directory for unpacking --eval-bundle.",
    )
    e.add_argument("--splits-dir", type=Path, default=None)
    e.add_argument("--eval-dir", type=Path, default=Path("./inkling_eval_results"))
    e.add_argument("--evaluate-script", type=Path, default=None)
    e.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Repeatable baseline eval directory for paired bootstrap comparisons.",
    )
    _add_engine_and_server_flags(e, prof)
    e.add_argument("--report-json", type=Path, default=None)

    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _parse_row_id_fields(raw: str) -> list[str]:
    fields = [part.strip() for part in raw.split(",") if part.strip()]
    if not fields:
        raise ValueError("--row-id-fields must specify at least one column")
    return fields


def _parse_baselines(raw_baselines: Sequence[str]) -> dict[str, Path]:
    baselines: dict[str, Path] = {}
    for spec in raw_baselines:
        if "=" not in spec:
            raise ValueError(f"Expected NAME=DIR for --baseline, got {spec!r}")
        name, raw_path = spec.split("=", 1)
        clean_name = name.strip()
        clean_path = raw_path.strip()
        if not clean_name or not clean_path:
            raise ValueError(f"Expected non-empty NAME=DIR for --baseline, got {spec!r}")
        baselines[clean_name] = Path(clean_path)
    return baselines


def _build_engine_spec(args: argparse.Namespace, prof: ModelProfile) -> VllmEngineSpec:
    base = prof.engine
    speculative = (
        base.speculative
        if (args.dspark_mtp and base.speculative is not None)
        else (DSparkMtpSpec(num_speculative_tokens=7) if args.dspark_mtp else None)
    )
    loop_guard = LoopGuardSpec(
        enabled=bool(args.loop_guard),
        min_period_tokens=base.loop_guard.min_period_tokens,
        min_consecutive_repeats=base.loop_guard.min_consecutive_repeats,
    )
    sm90_enabled = getattr(
        args,
        "sm90_patches",
        bool(base.sm90_patches is not None and base.sm90_patches.enabled),
    )
    sm90_patches = base.sm90_patches if sm90_enabled else None
    return VllmEngineSpec(
        dtype=base.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        language_model_only=base.language_model_only,
        enforce_eager=args.enforce_eager,
        cudagraph_mode=args.cudagraph_mode,
        cudagraph_capture_sizes=base.cudagraph_capture_sizes,
        cudagraph_v2=base.cudagraph_v2,
        sm90_patches=sm90_patches,
        kv_cache_dtype=base.kv_cache_dtype,
        kv_cache_dtype_skip_layers=base.kv_cache_dtype_skip_layers,
        enable_prefix_caching=args.enable_prefix_caching,
        speculative=speculative,
        loop_guard=loop_guard,
        api_server_count=base.api_server_count,
        gpu_replicas=getattr(args, "gpu_replicas", base.gpu_replicas),
        seed=base.seed,
        extra_args=base.extra_args,
    )


def _vllm_version() -> str:
    try:
        import vllm

        return str(vllm.__version__)
    except Exception:
        return "unknown"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _print_benchmark_json(payload: Mapping[str, Any]) -> None:
    print(BENCHMARK_JSON_START, flush=True)
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)
    print(BENCHMARK_JSON_END, flush=True)


def _resolve_input_source(args: argparse.Namespace) -> Path:
    if args.input_path:
        path = Path(args.input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input parquet not found: {path}")
        return path
    if args.input_file:
        from huggingface_hub import hf_hub_download

        logger.info("downloading %s :: %s", args.dataset, args.input_file)
        downloaded = hf_hub_download(
            repo_id=args.dataset,
            filename=args.input_file,
            repo_type="dataset",
        )
        return Path(downloaded)
    raise ValueError("Provide either --input-path or --input-file for the shard subcommand")


def stage_input_parquet(
    source_path: Path,
    staged_path: Path,
    *,
    text_field: str,
    row_id_fields: Sequence[str],
    max_samples: int | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
) -> tuple[Any, int]:
    """Filter non-empty rows, apply max_samples and sharding, and preserve exact pa.Schema."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index {shard_index} out of range for num_shards={num_shards}")
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be non-negative or None")

    table = pq.read_table(source_path)
    original_schema = table.schema
    schema_info = validate_input_schema(
        original_schema,
        text_field=text_field,
        row_id_fields=row_id_fields,
    )

    col = table[text_field]
    if schema_info.text_field_mode is TextFieldMode.LIST_OF_STRINGS:
        mask = pa.array(
            [
                bool(val) and any(isinstance(elem, str) and len(elem) > 0 for elem in val)
                for val in col.to_pylist()
            ],
            type=pa.bool_(),
        )
    else:
        lengths = pc.utf8_length(col)
        mask = pc.fill_null(pc.greater(lengths, 0), False)
    table = table.filter(mask)
    nonempty_count = table.num_rows

    if max_samples is not None:
        table = table.slice(0, min(max_samples, table.num_rows))

    if num_shards > 1:
        per = (table.num_rows + num_shards - 1) // num_shards
        start = min(shard_index * per, table.num_rows)
        end = min(start + per, table.num_rows)
        table = table.slice(start, end - start)

    if not table.schema.equals(original_schema):
        table = table.cast(original_schema)

    staged_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, staged_path)
    return table, nonempty_count


def _build_hub_upload_spec(args: argparse.Namespace, run_name: str) -> HubUploadSpec | None:
    if args.no_push or not args.push_to_hub:
        return None
    spec = HubUploadSpec(
        repo_id=args.push_to_hub,
        path_in_repo_prefix=f"runs/{run_name}",
        private=bool(args.private),
        allow_public_cometadata=bool(args.allow_public_cometadata),
    )
    if is_protected_cometadata_repo(spec.repo_id) and not spec.allow_public_cometadata:
        raise PermissionError(
            f"Refusing to push artifacts to protected cometadata/ repo {spec.repo_id!r} "
            "without --allow-public-cometadata"
        )
    return spec


def _server_context(
    args: argparse.Namespace,
    *,
    engine: VllmEngineSpec,
    log_path: Path,
) -> tuple[Any, str]:
    if args.spawn_server:
        if args.backend not in _ONLINE_BACKENDS:
            logger.warning(
                "--spawn-server ignored for offline backend %s",
                args.backend,
            )
        else:
            serve_cfg = ServeConfig.for_profile(
                "inkling-2-mini",
                model_path_or_repo=args.model,
                served_name=args.served_name,
                host="127.0.0.1",
                port=args.port,
                max_model_len=args.max_model_len,
                engine=engine,
            )
            server = ManagedVllmServer(
                serve_cfg,
                log_path=log_path,
                ready_timeout_seconds=args.readiness_timeout_seconds,
            )
            return server, server.base_url

    vllm_url = args.vllm_url or f"http://127.0.0.1:{args.port}"
    return nullcontext(None), vllm_url


def _verify_predictions_parquet(
    predictions_path: Path,
    *,
    expected_total_rows: int,
    row_id_fields: Sequence[str],
    expected_keys: set[tuple[Any, ...]],
    max_parse_error_rate: float = 0.02,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    table = pq.read_table(predictions_path)
    if table.num_rows != expected_total_rows:
        raise RuntimeError(
            f"Crash-resume verification failed: expected {expected_total_rows} rows, "
            f"found {table.num_rows}"
        )

    key_cols = [table.column(field).to_pylist() for field in row_id_fields]
    keys = list(zip(*key_cols)) if key_cols else []
    unique_keys = set(keys)
    duplicate_count = len(keys) - len(unique_keys)
    if duplicate_count != 0:
        raise RuntimeError(
            f"Crash-resume verification failed: found {duplicate_count} duplicate keys"
        )
    if unique_keys != expected_keys:
        raise RuntimeError(
            "Crash-resume verification failed: output key set differs from staged input keys"
        )

    err_col = table.column("extraction_error").to_pylist()
    total_stmts = 0
    total_errors = 0
    fatal_errors = 0
    parse_errors = 0
    other_errors = 0
    for row_errs in err_col:
        for err in (row_errs or ()):
            total_stmts += 1
            if err is None:
                continue
            total_errors += 1
            if err.startswith(("HTTPError:", "EngineError:")):
                fatal_errors += 1
            elif err.startswith("ParseError:"):
                parse_errors += 1
            else:
                other_errors += 1

    if fatal_errors > 0:
        raise RuntimeError(
            f"Crash-resume verification failed: found {fatal_errors} fatal HTTPError/EngineError "
            f"entries (total_errors={total_errors})"
        )
    if other_errors > 0:
        raise RuntimeError(
            f"Crash-resume verification failed: found {other_errors} unexpected extraction errors "
            f"(total_errors={total_errors})"
        )
    parse_error_rate = parse_errors / max(1, total_stmts)
    if parse_error_rate > max_parse_error_rate:
        raise RuntimeError(
            f"Crash-resume verification failed: ParseError rate {parse_error_rate:.4f} "
            f"({parse_errors}/{total_stmts}) exceeds max_parse_error_rate={max_parse_error_rate:.4f}"
        )

    return {
        "verified": True,
        "final_total_rows": table.num_rows,
        "unique_keys": len(unique_keys),
        "duplicate_keys": duplicate_count,
        "total_errors": total_errors,
        "parse_errors": parse_errors,
        "fatal_errors": fatal_errors,
        "parse_error_rate": parse_error_rate,
    }


def _combine_crash_resume_telemetry(
    first: RunTelemetry,
    resumed: RunTelemetry,
) -> RunTelemetry:
    merged_errors: dict[str, int] = dict(first.error_counts)
    for k, v in resumed.error_counts.items():
        merged_errors[k] = merged_errors.get(k, 0) + v
    total_wall = first.wall_seconds + resumed.wall_seconds
    safe_wall = total_wall if total_wall > 0 else 1e-9
    total_rows_written = first.rows_written + resumed.rows_written
    total_statements = first.total_statements + resumed.total_statements
    total_prompt = first.total_prompt_tokens + resumed.total_prompt_tokens
    total_completion = first.total_completion_tokens + resumed.total_completion_tokens
    return RunTelemetry(
        rows_seen=resumed.rows_seen,
        rows_skipped_resume=resumed.rows_skipped_resume,
        rows_written=total_rows_written,
        total_statements=total_statements,
        unique_statements=first.unique_statements + resumed.unique_statements,
        cache_hits=first.cache_hits + resumed.cache_hits,
        within_window_dedup_hits=first.within_window_dedup_hits + resumed.within_window_dedup_hits,
        rejected_too_long=first.rejected_too_long + resumed.rejected_too_long,
        parse_ok=first.parse_ok + resumed.parse_ok,
        nonempty_funders=first.nonempty_funders + resumed.nonempty_funders,
        error_counts=dict(sorted(merged_errors.items())),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        wall_seconds=total_wall,
        rows_per_sec=total_rows_written / safe_wall,
        statements_per_sec=total_statements / safe_wall,
        prompt_tokens_per_sec=total_prompt / safe_wall,
        completion_tokens_per_sec=total_completion / safe_wall,
        engine_metrics=resumed.engine_metrics,
        inference_wall_seconds=first.inference_wall_seconds + resumed.inference_wall_seconds,
    )


def run_shard(
    args: argparse.Namespace,
    *,
    token_encoder: TokenPromptEncoder | None = None,
    backend_override: InferenceBackend | None = None,
    hub_api: Any | None = None,
) -> int:
    """Execute the shard subcommand end to end."""
    import pyarrow.parquet as pq

    prof = get_profile("inkling-2-mini")
    row_id_fields = _parse_row_id_fields(args.row_id_fields)
    run_name = args.run_name or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    upload_spec = _build_hub_upload_spec(args, run_name)

    cuda_gpu_name, cuda_count = probe_cuda(allow_cpu=args.allow_cpu)
    logger.info("CUDA probe ok: gpu=%s devices=%d", cuda_gpu_name, cuda_count)

    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    source_path = _resolve_input_source(args)
    staged_input = out_dir / "staged_input.parquet"
    staged_table, nonempty_before_slice = stage_input_parquet(
        source_path,
        staged_input,
        text_field=args.text_field,
        row_id_fields=row_id_fields,
        max_samples=args.max_samples,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    logger.info(
        "staged %d rows (nonempty_before_slice=%d) to %s",
        staged_table.num_rows,
        nonempty_before_slice,
        staged_input,
    )

    engine = _build_engine_spec(args, prof)
    predictions_path = out_dir / "predictions.parquet"
    metrics_path = out_dir / "metrics.json"
    run_config_path = out_dir / "run_config.json"
    serve_log = out_dir / "serve.log"

    def _make_run_cfg(input_parquet: Path, *, no_resume: bool, vllm_url: str) -> RunConfig:
        return RunConfig.for_profile(
            "inkling-2-mini",
            input=str(input_parquet),
            output=str(predictions_path),
            text_field=args.text_field,
            row_id_fields=row_id_fields,
            vllm_url=vllm_url,
            served_name=args.served_name,
            concurrency=args.concurrency,
            write_batch_size=args.write_batch_size,
            request_timeout=args.request_timeout,
            max_retries=args.max_retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            no_resume=no_resume,
            log_every=args.log_every,
            backend=args.backend,
            model_path_or_repo=args.model,
            max_model_len=args.max_model_len,
            window_max_rows=args.window_max_rows,
            http_micro_batch_size=args.http_micro_batch_size,
            engine=engine,
            metrics_json_path=None,
        )

    crash_resume_info: dict[str, Any] | None = None
    server_cm, vllm_url = _server_context(args, engine=engine, log_path=serve_log)

    with GpuMemoryMonitor() as monitor:
        with server_cm:
            if args.verify_crash_resume:
                total_rows = staged_table.num_rows
                first_half_n = total_rows // 2 if total_rows >= 2 else total_rows
                half_input = out_dir / "staged_input_half.parquet"
                pq.write_table(staged_table.slice(0, first_half_n), half_input)

                if backend_override is None and args.backend not in _ONLINE_BACKENDS:
                    half_metrics_file = out_dir / "half_pass_metrics.json"
                    cg_v2_payload = (
                        {
                            "cudagraph_mode": engine.cudagraph_v2.cudagraph_mode,
                            "use_breakable_cudagraph": engine.cudagraph_v2.use_breakable_cudagraph,
                            "max_decode_requests": engine.cudagraph_v2.max_decode_requests,
                            "max_prefill_tokens": engine.cudagraph_v2.max_prefill_tokens,
                        }
                        if engine.cudagraph_v2 is not None
                        else None
                    )
                    sm90_payload = (
                        engine.sm90_patches.to_dict() if engine.sm90_patches is not None else None
                    )
                    dspark_kv = (
                        engine.speculative.kv_cache_dtype
                        if engine.speculative is not None
                        else None
                    )
                    child_cmd = [
                        sys.executable,
                        "-u",
                        "-c",
                        (
                            "import json, sys; "
                            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                            "import inkling_hf_job as m; "
                            "from pathlib import Path; "
                            "from funding_entity_extractor.profiles import CudagraphV2Spec, DSparkMtpSpec, LoopGuardSpec, VllmEngineSpec, get_profile; "
                            "from funding_entity_extractor.sm90.spec import Sm90PatchSpec; "
                            "from funding_entity_extractor.run_driver import RunConfig, execute_parquet_pipeline; "
                            "payload = json.loads(sys.argv[1]); "
                            "prof = get_profile('inkling-2-mini'); "
                            "base = prof.engine; "
                            "cg_v2 = CudagraphV2Spec(**payload['cudagraph_v2']) if payload.get('cudagraph_v2') is not None else None; "
                            "sm90 = Sm90PatchSpec.from_dict(payload['sm90_patches']) if payload.get('sm90_patches') is not None else None; "
                            "eng = VllmEngineSpec("
                            "dtype=base.dtype, "
                            "gpu_memory_utilization=payload['gpu_memory_utilization'], "
                            "tensor_parallel_size=payload['tensor_parallel_size'], "
                            "max_num_seqs=payload['max_num_seqs'], "
                            "max_num_batched_tokens=payload['max_num_batched_tokens'], "
                            "language_model_only=base.language_model_only, "
                            "enforce_eager=payload['enforce_eager'], "
                            "cudagraph_mode=payload['cudagraph_mode'], "
                            "cudagraph_capture_sizes=base.cudagraph_capture_sizes, "
                            "cudagraph_v2=cg_v2, "
                            "sm90_patches=sm90, "
                            "kv_cache_dtype=base.kv_cache_dtype, "
                            "kv_cache_dtype_skip_layers=base.kv_cache_dtype_skip_layers, "
                            "enable_prefix_caching=payload['enable_prefix_caching'], "
                            "speculative=DSparkMtpSpec(7, draft_sample_method=(base.speculative.draft_sample_method if base.speculative else 'greedy'), kv_cache_dtype=payload.get('dspark_kv_cache_dtype')) if payload['dspark_mtp'] else None, "
                            "loop_guard=LoopGuardSpec(enabled=payload['loop_guard']), "
                            "api_server_count=base.api_server_count, "
                            "gpu_replicas=payload.get('gpu_replicas', base.gpu_replicas), "
                            "seed=base.seed, extra_args=base.extra_args); "
                            "cfg = RunConfig.for_profile('inkling-2-mini', "
                            "input=payload['input'], output=payload['output'], "
                            "text_field=payload['text_field'], row_id_fields=payload['row_id_fields'], "
                            "vllm_url=payload['vllm_url'], served_name=payload['served_name'], "
                            "concurrency=payload['concurrency'], write_batch_size=payload['write_batch_size'], "
                            "request_timeout=payload['request_timeout'], max_retries=payload['max_retries'], "
                            "temperature=payload['temperature'], max_tokens=payload['max_tokens'], "
                            "no_resume=payload['no_resume'], log_every=payload['log_every'], "
                            "backend=payload['backend'], model_path_or_repo=payload['model'], "
                            "max_model_len=payload['max_model_len'], window_max_rows=payload['window_max_rows'], "
                            "http_micro_batch_size=payload['http_micro_batch_size'], engine=eng, "
                            "metrics_json_path=payload['metrics_json_path']); "
                            "execute_parquet_pipeline(cfg)"
                        ),
                        json.dumps(
                            {
                                "input": str(half_input),
                                "output": str(predictions_path),
                                "text_field": args.text_field,
                                "row_id_fields": row_id_fields,
                                "vllm_url": vllm_url,
                                "served_name": args.served_name,
                                "concurrency": args.concurrency,
                                "write_batch_size": args.write_batch_size,
                                "request_timeout": args.request_timeout,
                                "max_retries": args.max_retries,
                                "temperature": args.temperature,
                                "max_tokens": args.max_tokens,
                                "no_resume": bool(args.no_resume),
                                "log_every": args.log_every,
                                "backend": args.backend,
                                "model": args.model,
                                "max_model_len": args.max_model_len,
                                "window_max_rows": args.window_max_rows,
                                "http_micro_batch_size": args.http_micro_batch_size,
                                "gpu_memory_utilization": args.gpu_memory_utilization,
                                "tensor_parallel_size": args.tensor_parallel_size,
                                "gpu_replicas": args.gpu_replicas,
                                "max_num_seqs": args.max_num_seqs,
                                "max_num_batched_tokens": args.max_num_batched_tokens,
                                "enforce_eager": bool(args.enforce_eager),
                                "cudagraph_mode": args.cudagraph_mode,
                                "cudagraph_v2": cg_v2_payload,
                                "sm90_patches": sm90_payload,
                                "enable_prefix_caching": bool(args.enable_prefix_caching),
                                "dspark_mtp": bool(args.dspark_mtp),
                                "dspark_kv_cache_dtype": dspark_kv,
                                "loop_guard": bool(args.loop_guard),
                                "metrics_json_path": str(half_metrics_file),
                            }
                        ),
                    ]
                    proc = subprocess.run(child_cmd, capture_output=True, text=True)
                    if proc.returncode != 0 or not half_metrics_file.is_file():
                        raise RuntimeError(
                            f"First-half subprocess failed (rc={proc.returncode}):\n"
                            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
                        )
                    hd = json.loads(half_metrics_file.read_text(encoding="utf-8"))
                    from funding_entity_extractor.backends import EngineMetricsSnapshot

                    em = hd["engine_metrics"]
                    half_tel = RunTelemetry(
                        rows_seen=hd["rows_seen"],
                        rows_skipped_resume=hd["rows_skipped_resume"],
                        rows_written=hd["rows_written"],
                        total_statements=hd["total_statements"],
                        unique_statements=hd["unique_statements"],
                        cache_hits=hd["cache_hits"],
                        within_window_dedup_hits=hd["within_window_dedup_hits"],
                        rejected_too_long=hd["rejected_too_long"],
                        parse_ok=hd["parse_ok"],
                        nonempty_funders=hd["nonempty_funders"],
                        error_counts=hd["error_counts"],
                        total_prompt_tokens=hd["total_prompt_tokens"],
                        total_completion_tokens=hd["total_completion_tokens"],
                        wall_seconds=hd["wall_seconds"],
                        rows_per_sec=hd["rows_per_sec"],
                        statements_per_sec=hd["statements_per_sec"],
                        prompt_tokens_per_sec=hd["prompt_tokens_per_sec"],
                        completion_tokens_per_sec=hd["completion_tokens_per_sec"],
                        engine_metrics=EngineMetricsSnapshot(**em),
                        inference_wall_seconds=hd.get("inference_wall_seconds", 0.0),
                    )
                else:
                    half_tel = execute_parquet_pipeline(
                        _make_run_cfg(half_input, no_resume=args.no_resume, vllm_url=vllm_url),
                        token_encoder=token_encoder,
                        backend_override=backend_override,
                    )
                resume_tel = execute_parquet_pipeline(
                    _make_run_cfg(staged_input, no_resume=False, vllm_url=vllm_url),
                    token_encoder=token_encoder,
                    backend_override=backend_override,
                )

                expected_keys = set(
                    zip(*(staged_table.column(field).to_pylist() for field in row_id_fields))
                )
                verified = _verify_predictions_parquet(
                    predictions_path,
                    expected_total_rows=total_rows,
                    row_id_fields=row_id_fields,
                    expected_keys=expected_keys,
                )
                if resume_tel.rows_skipped_resume != first_half_n:
                    raise RuntimeError(
                        f"Crash-resume verification failed: expected {first_half_n} skipped rows, "
                        f"got {resume_tel.rows_skipped_resume}"
                    )
                if resume_tel.rows_written != total_rows - first_half_n:
                    raise RuntimeError(
                        f"Crash-resume verification failed: expected {total_rows - first_half_n} "
                        f"resumed rows written, got {resume_tel.rows_written}"
                    )
                combined_errors: dict[str, int] = dict(half_tel.error_counts)
                for err_k, err_v in resume_tel.error_counts.items():
                    combined_errors[err_k] = combined_errors.get(err_k, 0) + err_v
                non_parse_errors = {
                    k: v for k, v in combined_errors.items() if k != "ParseError" and v > 0
                }
                if non_parse_errors:
                    raise RuntimeError(
                        "Crash-resume verification failed: telemetry recorded fatal extraction errors "
                        f"({non_parse_errors})"
                    )
                combined_stmts = max(1, half_tel.total_statements + resume_tel.total_statements)
                combined_parse_errors = combined_errors.get("ParseError", 0)
                if combined_parse_errors / combined_stmts > 0.02:
                    raise RuntimeError(
                        "Crash-resume verification failed: telemetry ParseError rate "
                        f"{combined_parse_errors}/{combined_stmts} exceeds 0.02"
                    )

                crash_resume_info = {
                    **verified,
                    "first_half_rows": first_half_n,
                    "resumed_rows_skipped": resume_tel.rows_skipped_resume,
                    "resumed_rows_written": resume_tel.rows_written,
                }
                telemetry = _combine_crash_resume_telemetry(half_tel, resume_tel)
            else:
                telemetry = execute_parquet_pipeline(
                    _make_run_cfg(staged_input, no_resume=args.no_resume, vllm_url=vllm_url),
                    token_encoder=token_encoder,
                    backend_override=backend_override,
                )

    peak_vram_mb = max(monitor.peak_memory_mb, telemetry.engine_metrics.peak_gpu_memory_mb)
    gpu_name = monitor.gpu_name
    if gpu_name == "unknown":
        gpu_name = (
            telemetry.engine_metrics.gpu_name
            if telemetry.engine_metrics.gpu_name not in ("unknown", "none", "")
            else cuda_gpu_name
        )

    inf_wall = (
        telemetry.inference_wall_seconds
        if telemetry.inference_wall_seconds > 0
        else max(1e-9, telemetry.wall_seconds - telemetry.engine_metrics.model_load_seconds)
    )
    metrics_payload: dict[str, Any] = {
        **telemetry.to_dict(),
        "command": "shard",
        "run_name": run_name,
        "profile": prof.name,
        "model": args.model,
        "backend": args.backend,
        "gpu_name": gpu_name,
        "peak_gpu_memory_mb": peak_vram_mb,
        "inference_wall_seconds": inf_wall,
        "inference_statements_per_sec": telemetry.total_statements / inf_wall,
        "inference_completion_tokens_per_sec": telemetry.total_completion_tokens / inf_wall,
    }
    if crash_resume_info is not None:
        metrics_payload["crash_resume_verification"] = crash_resume_info

    run_config_payload: dict[str, Any] = {
        "run_name": run_name,
        "container_image": CONTAINER_IMAGE,
        "profile": prof.name,
        "model": args.model,
        "served_name": args.served_name,
        "backend": args.backend,
        "spawn_server": bool(args.spawn_server),
        "input_source": str(source_path),
        "dataset": args.dataset if args.input_file else None,
        "input_file": args.input_file,
        "text_field": args.text_field,
        "row_id_fields": row_id_fields,
        "staged_rows": staged_table.num_rows,
        "max_samples": args.max_samples,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "dspark_mtp": bool(args.dspark_mtp),
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_prefix_caching": bool(args.enable_prefix_caching),
        "max_model_len": args.max_model_len,
        "max_tokens": args.max_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_replicas": args.gpu_replicas,
        "enforce_eager": bool(args.enforce_eager),
        "cudagraph_mode": args.cudagraph_mode,
        "verify_crash_resume": bool(args.verify_crash_resume),
        "gpu_name": gpu_name,
        "peak_gpu_memory_mb": peak_vram_mb,
        "vllm_version": _vllm_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    _write_json_atomic(metrics_path, metrics_payload)
    _write_json_atomic(run_config_path, run_config_payload)

    hub_commit_url: str | None = None
    if upload_spec is not None:
        artifacts: dict[str, Path] = {
            "predictions.parquet": predictions_path,
            "metrics.json": metrics_path,
            "run_config.json": run_config_path,
        }
        if serve_log.is_file():
            artifacts["serve.log"] = serve_log
        hub_commit_url = commit_artifacts_to_hub(
            artifacts,
            upload_spec,
            commit_message=f"Add Inkling 2 Mini shard artifacts for {run_name}",
            api=hub_api,
        )
        metrics_payload["hub_commit_url"] = hub_commit_url
        _write_json_atomic(metrics_path, metrics_payload)

    _print_benchmark_json(metrics_payload)
    return 0


def _unpack_eval_bundle(bundle_path: Path, dest_dir: Path) -> Path:
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Eval bundle archive not found: {bundle_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    with tarfile.open(bundle_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (resolved_dest / member.name).resolve()
            if target != resolved_dest and resolved_dest not in target.parents:
                raise ValueError(f"Unsafe path in eval bundle: {member.name!r}")
        try:
            tar.extractall(dest_dir, filter="data")
        except TypeError:
            tar.extractall(dest_dir)
    return dest_dir


def _extract_per_suite_scores(evaluate_report_path: Path | None) -> dict[str, Any]:
    if evaluate_report_path is None or not evaluate_report_path.is_file():
        return {}
    try:
        data = json.loads(evaluate_report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, Any] = {"suites": {}, "award_ownership": {}}
    suites_data = data.get("suites")
    if isinstance(suites_data, Mapping):
        for s_name, entry in sorted(suites_data.items()):
            if not isinstance(entry, Mapping):
                continue
            modes = entry.get("modes") if isinstance(entry.get("modes"), Mapping) else {}
            out["suites"][s_name] = {
                "rows": entry.get("rows"),
                "output_quality": entry.get("output_quality"),
                "balanced": modes.get("balanced"),
                "unicode_balanced": modes.get("unicode_balanced"),
            }
    own = data.get("award_ownership")
    if isinstance(own, Mapping):
        out["award_ownership"] = {
            "output_quality": own.get("output_quality"),
            "metrics": own.get("metrics"),
        }
    return out


def _extract_bootstrap_cis(evaluate_report_path: Path | None) -> dict[str, Any]:
    if evaluate_report_path is None or not evaluate_report_path.is_file():
        return {"suites": {}, "award_ownership": {}}
    try:
        data = json.loads(evaluate_report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"suites": {}, "award_ownership": {}}

    suite_cis: dict[str, Any] = {}
    suites_data = data.get("suites")
    if isinstance(suites_data, Mapping):
        for suite_name, entry in sorted(suites_data.items()):
            if not isinstance(entry, Mapping):
                continue
            paired = entry.get("paired_comparisons")
            if not isinstance(paired, Mapping):
                continue
            per_base: dict[str, Any] = {}
            for base_name, cmp_data in sorted(paired.items()):
                if isinstance(cmp_data, Mapping) and isinstance(
                    cmp_data.get("f1_delta_ci95"), Mapping
                ):
                    per_base[base_name] = cmp_data["f1_delta_ci95"]
            if per_base:
                suite_cis[suite_name] = per_base

    ownership_cis: dict[str, Any] = {}
    ownership = data.get("award_ownership")
    if isinstance(ownership, Mapping):
        paired = ownership.get("paired_comparisons")
        if isinstance(paired, Mapping):
            for base_name, cmp_data in sorted(paired.items()):
                if isinstance(cmp_data, Mapping) and isinstance(
                    cmp_data.get("delta_ci95"), Mapping
                ):
                    ownership_cis[base_name] = cmp_data["delta_ci95"]

    return {"suites": suite_cis, "award_ownership": ownership_cis}


def run_eval(
    args: argparse.Namespace,
    *,
    token_encoder: TokenPromptEncoder | None = None,
    backend_override: InferenceBackend | None = None,
) -> int:
    """Execute the eval subcommand end to end and return report.exit_code."""
    prof = get_profile("inkling-2-mini")
    splits_dir: Path | None = args.splits_dir
    evaluate_script: Path | None = args.evaluate_script
    baselines = _parse_baselines(args.baseline)

    if args.eval_bundle is not None:
        extracted = _unpack_eval_bundle(args.eval_bundle, args.bundle_extract_dir)
        if splits_dir is None and (extracted / "splits").is_dir():
            splits_dir = extracted / "splits"
        if evaluate_script is None:
            for candidate in (
                extracted / "inkling-2-mini-free" / "evaluate.py",
                extracted / "evaluate.py",
            ):
                if candidate.is_file():
                    evaluate_script = candidate
                    break
        if not baselines and (extracted / "tinker_v5_eval").is_dir():
            baselines["tinker_v5"] = extracted / "tinker_v5_eval"

    if splits_dir is None:
        raise ValueError("Provide --splits-dir or an --eval-bundle containing a splits/ directory")

    cuda_gpu_name, cuda_count = probe_cuda(allow_cpu=args.allow_cpu)
    logger.info("CUDA probe ok: gpu=%s devices=%d", cuda_gpu_name, cuda_count)

    engine = _build_engine_spec(args, prof)
    eval_dir = Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    serve_log = eval_dir / "serve.log"
    server_cm, vllm_url = _server_context(args, engine=engine, log_path=serve_log)

    eval_cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=eval_dir,
        backend=args.backend,
        model_path_or_repo=args.model,
        vllm_url=vllm_url,
        served_name=args.served_name,
        concurrency=args.concurrency,
        http_micro_batch_size=args.http_micro_batch_size,
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        engine=engine,
        evaluate_script=evaluate_script,
        baselines=baselines,
        report_json_path=args.report_json,
    )

    with GpuMemoryMonitor() as monitor:
        with server_cm:
            report: EvalGateReport = run_eval_suite(
                eval_cfg,
                token_encoder=token_encoder,
                backend_override=backend_override,
            )

    peak_vram_mb = max(monitor.peak_memory_mb, report.engine_metrics.peak_gpu_memory_mb)
    gpu_name = monitor.gpu_name
    if gpu_name == "unknown":
        gpu_name = (
            report.engine_metrics.gpu_name
            if report.engine_metrics.gpu_name not in ("unknown", "none", "")
            else cuda_gpu_name
        )

    safe_wall = report.wall_seconds if report.wall_seconds > 0 else 1e-9
    inf_wall = (
        report.inference_wall_seconds
        if report.inference_wall_seconds > 0
        else max(1e-9, report.wall_seconds - report.engine_metrics.model_load_seconds)
    )
    bootstrap_cis = _extract_bootstrap_cis(report.evaluate_report_path)
    per_suite_scores = _extract_per_suite_scores(report.evaluate_report_path)

    summary: dict[str, Any] = {
        **report.to_dict(),
        "command": "eval",
        "profile": prof.name,
        "model": args.model,
        "backend": args.backend,
        "dspark_mtp": bool(args.dspark_mtp),
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "enable_prefix_caching": bool(args.enable_prefix_caching),
        "gpu_name": gpu_name,
        "peak_gpu_memory_mb": peak_vram_mb,
        "statements_per_sec": report.total_rows / safe_wall,
        "unique_prompts_per_sec": report.unique_prompts / safe_wall,
        "inference_wall_seconds": inf_wall,
        "inference_statements_per_sec": report.total_rows / inf_wall,
        "inference_unique_prompts_per_sec": report.unique_prompts / inf_wall,
        "inference_completion_tokens_per_sec": report.total_completion_tokens / inf_wall,
        "per_suite_scores": per_suite_scores,
        "bootstrap_cis": bootstrap_cis,
    }

    _print_benchmark_json(summary)
    return report.exit_code


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    args = parse_args(argv)
    if args.command == "shard":
        return run_shard(args)
    if args.command == "eval":
        return run_eval(args)
    raise ValueError(f"Unsupported command: {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
