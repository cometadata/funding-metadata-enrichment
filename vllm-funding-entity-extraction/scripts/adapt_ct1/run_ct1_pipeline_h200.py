#!/usr/bin/env python3
"""End-to-end 1x H200 zero-leakage v5-teacher CT1 LoRA + DSpark MTP adaptation orchestrator."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence

import pyarrow.parquet as pq


def _ensure_package_on_sys_path() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src"
    if (src_dir / "funding_entity_extractor" / "codecs.py").is_file():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


_ensure_package_on_sys_path()

from funding_entity_extractor.backends import BackendConnectionSpec, InferenceBackend, open_backend
from funding_entity_extractor.codecs import detect_model_wire_codec
from funding_entity_extractor.eval_runner import (
    V5_EVAL_SUITES,
    EvalConfig,
    EvalSuiteSpec,
    run_eval_suite,
)
from funding_entity_extractor.planner import (
    WindowLimits,
    WindowPlanner,
    finalize_window_outputs,
)
from funding_entity_extractor.profiles import AssistantPrefillMode, get_profile
from funding_entity_extractor.tokenization import InklingPromptEncoder, TokenPromptEncoder

try:
    from .finetune_dspark_mtp import finetune_dspark_mtp, select_faster_mtp
    from .generate_teacher_ct1 import (
        _FORBIDDEN_ARXIV_BENCHMARK_SHARD,
        curate_disjoint_pool,
        run_v5_teacher_labeling,
    )
    from .leakage_guard import LeakageGuard
    from .train_and_export_ct1 import (
        VALID_PROMPT_TEMPLATES,
        VALID_TARGET_NUM_PASSES,
        VALID_TARGET_TOPK,
        encode_prompts_for_template,
        merge_ct1_lora_into_vllm_checkpoint,
        read_model_prompt_template,
        train_ct1_lora,
        validate_training_steps,
    )
except ImportError:  # pragma: no cover - direct script execution
    from finetune_dspark_mtp import finetune_dspark_mtp, select_faster_mtp  # type: ignore[no-redef]
    from generate_teacher_ct1 import (  # type: ignore[no-redef]
        _FORBIDDEN_ARXIV_BENCHMARK_SHARD,
        curate_disjoint_pool,
        run_v5_teacher_labeling,
    )
    from leakage_guard import LeakageGuard  # type: ignore[no-redef]
    from train_and_export_ct1 import (  # type: ignore[no-redef]
        VALID_PROMPT_TEMPLATES,
        VALID_TARGET_NUM_PASSES,
        VALID_TARGET_TOPK,
        encode_prompts_for_template,
        merge_ct1_lora_into_vllm_checkpoint,
        read_model_prompt_template,
        train_ct1_lora,
        validate_training_steps,
    )

logger = logging.getLogger(__name__)

# 3 representative splits totaling 1,411 rows: bare/arxiv_test (300) + topup_multilingual/bare_test (641) + award_ownership (470).
SMOKE_EVAL_SUITE_NAMES: tuple[str, ...] = (
    "bare/arxiv_test",
    "topup_multilingual/bare_test",
    "award_ownership",
)


def select_smoke_eval_suites() -> tuple[EvalSuiteSpec, ...]:
    by_name = {suite.suite_name: suite for suite in V5_EVAL_SUITES}
    return tuple(by_name[name] for name in SMOKE_EVAL_SUITE_NAMES)


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def unpack_eval_bundle_safely(eval_bundle: Path, dest_dir: Path) -> Path:
    """Safely unpack eval_bundle.tar.gz (or return existing directory) with path-traversal checks."""
    if eval_bundle.is_dir():
        return eval_bundle
    if not eval_bundle.is_file():
        raise FileNotFoundError(f"Eval bundle not found: {eval_bundle}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    with tarfile.open(eval_bundle, mode="r:*") as tf:
        for member in tf.getmembers():
            member_path = (resolved_dest / member.name).resolve()
            if resolved_dest != member_path and resolved_dest not in member_path.parents:
                raise ValueError(f"Unsafe tar member path outside destination: {member.name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing to extract link from eval bundle: {member.name!r}")
        tf.extractall(path=resolved_dest)
    return resolved_dest


class _PromptTemplateEncoderProxy:
    """Thin TokenPromptEncoder adapter applying ct1_b64 encoding when InklingPromptEncoder lacks prompt_template."""

    def __init__(self, base_encoder: Any, *, prompt_template: str) -> None:
        self._base = base_encoder
        self._prompt_template = prompt_template

    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return self._base.prefill_mode

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return self._base.stop_token_ids

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        return [
            tuple(ids)
            for ids in encode_prompts_for_template(
                self._base,
                statements,
                prompt_template=self._prompt_template,
            )
        ]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        return self._base.count_output_tokens(texts)

    def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        return self._base.decode_output_ids_batch(token_batches)


def _build_encoder_for_model(
    model_dir: Path,
    *,
    tokenizer_mode: str,
    prefill_mode: AssistantPrefillMode = AssistantPrefillMode.DIRECT_TEXT,
    token_encoder_override: TokenPromptEncoder | None = None,
) -> tuple[TokenPromptEncoder, str]:
    prompt_template = read_model_prompt_template(model_dir, default="stock_137")
    if token_encoder_override is not None:
        enc_tpl = getattr(token_encoder_override, "_prompt_template", None) or getattr(
            token_encoder_override, "prompt_template", None
        )
        if prompt_template != "stock_137" and enc_tpl != prompt_template:
            return _PromptTemplateEncoderProxy(token_encoder_override, prompt_template=prompt_template), prompt_template
        return token_encoder_override, prompt_template

    sig = inspect.signature(InklingPromptEncoder.from_model)
    kwargs: dict[str, Any] = {
        "prefill_mode": prefill_mode,
        "tokenizer_mode": tokenizer_mode,
    }
    if "prompt_template" in sig.parameters:
        kwargs["prompt_template"] = prompt_template
        encoder: Any = InklingPromptEncoder.from_model(model_dir, **kwargs)
        return encoder, prompt_template

    base_encoder = InklingPromptEncoder.from_model(model_dir, **kwargs)
    if prompt_template != "stock_137":
        return _PromptTemplateEncoderProxy(base_encoder, prompt_template=prompt_template), prompt_template
    return base_encoder, prompt_template


def _extract_row_statements(row: dict[str, Any], col: str | None) -> list[str]:
    if col is not None:
        ps = row.get(col)
        if isinstance(ps, (list, tuple)):
            return [s for s in ps if isinstance(s, str) and s.strip()]
        return []
    for key in ("funding_statement", "statement", "text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return [val]
    return []


def _load_prod_benchmark_statements(
    benchmark_parquet: Path,
    *,
    max_rows: int = 1000,
) -> list[str]:
    timed, _ = _load_prod_benchmark_and_warmup_statements(
        benchmark_parquet,
        max_rows=max_rows,
        warmup_statements=0,
    )
    return timed


def _load_prod_benchmark_and_warmup_statements(
    benchmark_parquet: Path,
    *,
    max_rows: int = 1000,
    warmup_statements: int = 512,
) -> tuple[list[str], list[str]]:
    """Load timed statements from rows [0:max_rows) and strictly disjoint warmup statements after max_rows."""
    if not benchmark_parquet.is_file():
        raise FileNotFoundError(f"Benchmark parquet not found: {benchmark_parquet}")
    pf = pq.ParquetFile(benchmark_parquet)
    timed_statements: list[str] = []
    timed_set: set[str] = set()
    warmup_list: list[str] = []
    rows_read = 0
    col = "predicted_statements" if "predicted_statements" in pf.schema_arrow.names else None
    batch_sz = max(256, min(1024, max_rows))

    for batch in pf.iter_batches(batch_size=batch_sz, columns=[col] if col else None):
        for row in batch.to_pylist():
            stmts = _extract_row_statements(row, col)
            if rows_read < max_rows:
                rows_read += 1
                timed_statements.extend(stmts)
                timed_set.update(stmts)
            else:
                if warmup_statements <= 0:
                    return timed_statements, warmup_list
                for s in stmts:
                    if s not in timed_set:
                        warmup_list.append(s)
                        if len(warmup_list) >= warmup_statements:
                            return timed_statements, warmup_list
    return timed_statements, warmup_list


def benchmark_prod_1000(
    *,
    model_dir: Path,
    benchmark_parquet: Path,
    max_rows: int = 1000,
    warmup_statements: int = 512,
    dspark_mtp: bool = True,
    backend_override: InferenceBackend | None = None,
    token_encoder_override: TokenPromptEncoder | None = None,
) -> dict[str, Any]:
    """Benchmark cold raw + cold/warm dedup prod_1000 throughput using 512 disjoint warmup statements."""
    statements, disjoint_warmup = _load_prod_benchmark_and_warmup_statements(
        benchmark_parquet,
        max_rows=max_rows,
        warmup_statements=warmup_statements,
    )
    if not statements:
        raise ValueError(f"No statements found in first {max_rows} rows of {benchmark_parquet}")

    warmup_disjoint = bool(disjoint_warmup)
    effective_warmup = (
        disjoint_warmup
        if disjoint_warmup
        else statements[: min(max(1, min(32, warmup_statements)), len(statements))]
    )

    profile = get_profile("inkling-2-mini")
    wire_codec = detect_model_wire_codec(model_dir, profile.wire_codec)
    encoder, prompt_template = _build_encoder_for_model(
        model_dir,
        tokenizer_mode=profile.tokenizer_mode,
        prefill_mode=AssistantPrefillMode.DIRECT_TEXT,
        token_encoder_override=token_encoder_override,
    )
    max_window_stmts = max(len(statements), len(effective_warmup), 1)
    planner = WindowPlanner(
        budget=profile.budget,
        limits=WindowLimits(
            max_rows=max_window_stmts,
            max_unique_statements=max_window_stmts,
            max_prompt_tokens=max(1, max_window_stmts * profile.budget.max_model_len),
            enable_ljf_sort=False,
        ),
        temperature=0.0,
        token_encoder=encoder,
        chat_template_kwargs=profile.chat_template_kwargs_dict(),
        stop_token_ids=profile.stop_token_ids,
        enable_dedup=True,
        cache=None,
        prompt_template=prompt_template,
    )

    warmup_planned = planner.plan_flat_statements(effective_warmup, window_seq=0)
    warmup_small = planner.plan_flat_statements(effective_warmup[: min(16, len(effective_warmup))], window_seq=0)
    timed_planned_cold = planner.plan_flat_statements(statements, window_seq=1)
    timed_planned_warm = planner.plan_flat_statements(statements, window_seq=2)

    if backend_override is not None:
        backend: InferenceBackend = backend_override
    else:
        engine_spec = profile.engine if dspark_mtp else replace(profile.engine, speculative=None)
        conn_spec = BackendConnectionSpec(
            kind="offline",
            model_path_or_repo=str(model_dir),
            served_name=profile.served_name,
            engine=engine_spec,
            max_model_len=profile.budget.max_model_len,
        )
        backend = open_backend(conn_spec, profile=profile, token_encoder=encoder)

    backend.open()
    try:
        # Warmup pass on 512 (+ optional 16 small-batch when warmup > 64) disjoint statements [1000:1512]
        # so large-batch and small-batch split-KV Triton kernels & CUDA graphs are warm while [0:1000] stay cold.
        _ = list(backend.generate_windows([warmup_planned.batch]))
        if len(effective_warmup) > 64:
            _ = list(backend.generate_windows([warmup_small.batch]))

        # Timed Pass 1: Cold [0:1000] (every unique statement is uncached -> true cold raw & cold dedup).
        t0 = time.perf_counter()
        completed_cold = list(backend.generate_windows([timed_planned_cold.batch]))
        _, flat_parsed = finalize_window_outputs(
            timed_planned_cold,
            completed_cold[0].generations,
            strip_inkling_envelope=profile.uses_inkling_envelope,
            cache=None,
            wire_codec=wire_codec,
        )
        cold_wall_seconds = time.perf_counter() - t0

        # Timed Pass 2: Warm dedup pass on the same batch (measures warm APC + dedup ceiling).
        t1 = time.perf_counter()
        completed_warm = list(backend.generate_windows([timed_planned_warm.batch]))
        _, _ = finalize_window_outputs(
            timed_planned_warm,
            completed_warm[0].generations,
            strip_inkling_envelope=profile.uses_inkling_envelope,
            cache=None,
            wire_codec=wire_codec,
        )
        warm_dedup_wall_seconds = time.perf_counter() - t1

        metrics_snap = backend.metrics_snapshot()
    finally:
        backend.close()
        del backend
        _release_gpu_memory()

    safe_cold = max(cold_wall_seconds, 1e-9)
    safe_warm = max(warm_dedup_wall_seconds, 1e-9)
    raw_stmts = len(flat_parsed)
    unique_stmts = len(timed_planned_cold.batch.requests)
    total_prompt_tokens = sum(p.prompt_tokens for p in flat_parsed)
    total_completion_tokens = sum(p.completion_tokens for p in flat_parsed)
    valid_count = sum(1 for p in flat_parsed if p.error is None and p.funders_dicts is not None)

    return {
        "model_dir": str(model_dir),
        "wire_codec": wire_codec,
        "prompt_template": prompt_template,
        "dspark_mtp": bool(dspark_mtp),
        "rows_sampled": max_rows,
        "warmup_statements": len(effective_warmup),
        "warmup_disjoint": warmup_disjoint,
        "raw_statements": raw_stmts,
        "unique_statements": unique_stmts,
        "wall_seconds": cold_wall_seconds,
        "cold_wall_seconds": cold_wall_seconds,
        "warm_dedup_wall_seconds": warm_dedup_wall_seconds,
        "raw_stmts_per_sec": raw_stmts / safe_cold,
        "unique_stmts_per_sec": unique_stmts / safe_cold,
        "cold_raw_stmts_per_sec": unique_stmts / safe_cold,
        "cold_dedup_stmts_per_sec": raw_stmts / safe_cold,
        "warm_dedup_stmts_per_sec": raw_stmts / safe_warm,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "mean_completion_tokens": (total_completion_tokens / raw_stmts) if raw_stmts else 0.0,
        "completion_tokens_per_sec": total_completion_tokens / safe_cold,
        "schema_valid_rate": (valid_count / raw_stmts) if raw_stmts else 0.0,
        "peak_gpu_memory_mb": metrics_snap.peak_gpu_memory_mb,
        "selected_sm90_patch_digest": metrics_snap.selected_sm90_patch_digest,
    }


def _execute_smoke_eval(
    *,
    model_dir: Path,
    eval_bundle: Path,
    work_dir: Path,
) -> dict[str, Any]:
    bundle_dir = unpack_eval_bundle_safely(eval_bundle, work_dir / "eval_bundle")
    splits_dir = bundle_dir / "splits" if (bundle_dir / "splits").is_dir() else bundle_dir
    eval_script = bundle_dir / "inkling-2-mini-free" / "evaluate.py"
    baseline_dir = bundle_dir / "tinker_v5_eval"
    baselines = {"tinker_v5": baseline_dir} if baseline_dir.is_dir() else {}

    smoke_cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=work_dir / "smoke_eval",
        backend="offline",
        model_path_or_repo=str(model_dir),
        evaluate_script=eval_script if eval_script.is_file() else None,
        baselines=baselines,
        report_json_path=work_dir / "smoke_eval_report.json",
        suites=select_smoke_eval_suites(),
    )
    smoke_report = run_eval_suite(smoke_cfg)
    _release_gpu_memory()
    return smoke_report.to_dict()


def _run_bench_prod_1000(
    args: argparse.Namespace,
    *,
    model_dir: Path,
    benchmark_parquet: Path,
    report_path: Path,
    dspark_mtp: bool = True,
) -> dict[str, Any]:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if args.isolate_subprocesses:
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--subcmd",
            "bench-prod-1000",
            "--subcmd-model-dir",
            str(model_dir),
            "--arxiv-parquet-dir",
            str(args.arxiv_parquet_dir),
            "--subcmd-report-out",
            str(report_path),
        ]
        if not dspark_mtp:
            cmd.append("--no-dspark")
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"bench-prod-1000 subprocess failed with exit code {proc.returncode}")
        return json.loads(report_path.read_text(encoding="utf-8"))

    result = benchmark_prod_1000(
        model_dir=model_dir,
        benchmark_parquet=benchmark_parquet,
        max_rows=1000,
        dspark_mtp=dspark_mtp,
    )
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def _run_smoke_eval(
    args: argparse.Namespace,
    *,
    model_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if args.isolate_subprocesses:
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--subcmd",
            "smoke-eval",
            "--subcmd-model-dir",
            str(model_dir),
            "--eval-bundle",
            str(args.eval_bundle),
            "--work-dir",
            str(args.work_dir),
            "--subcmd-report-out",
            str(report_path),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"smoke-eval subprocess failed with exit code {proc.returncode}")
        return json.loads(report_path.read_text(encoding="utf-8"))

    result = _execute_smoke_eval(
        model_dir=model_dir,
        eval_bundle=args.eval_bundle,
        work_dir=args.work_dir,
    )
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def _copy_checkpoint_to_output(staged_dir: Path, output_dir: Path) -> None:
    if staged_dir.resolve() == output_dir.resolve():
        return
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staged_dir, output_dir)


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t_pipeline_start = time.perf_counter()
    if not args.teacher_only:
        validate_training_steps(args.steps, args.resume_adapter_dir)
        if args.resume_adapter_dir is not None and not (args.resume_adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"--resume-adapter-dir missing adapter_config.json: {args.resume_adapter_dir}"
            )
    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    benchmark_parquet = args.arxiv_parquet_dir / _FORBIDDEN_ARXIV_BENCHMARK_SHARD
    staged_model_dir = work_dir / "staged_model"
    adapter_dir = work_dir / "ct1_lora_adapter"

    manifest: dict[str, Any] = {
        "pipeline": "unit4b_ct1_adaptation_h200",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "wire_codec": "ct1",
        "prompt_template": args.prompt_template,
        "target_num_passes": int(args.target_num_passes),
        "target_topk": int(args.target_topk),
        "version": 1,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }

    # ------------------------------------------------------------------
    # Stage 1: LeakageGuard + Disjoint 24-language + 9-suite + ArXiv pool curation
    # ------------------------------------------------------------------
    logger.info("Stage 1/5: Building LeakageGuard and curating disjoint 24-language + 9-suite + ArXiv pool")
    guard = LeakageGuard.from_eval_and_benchmark(args.eval_bundle, benchmark_parquet)
    curate_sig = inspect.signature(curate_disjoint_pool)
    curate_kwargs: dict[str, Any] = {
        "guard": guard,
        "multilingual_mix_dir": args.multilingual_mix_dir,
        "arxiv_parquet_dir": args.arxiv_parquet_dir,
        "eval_bundle": args.eval_bundle,
        "max_samples": args.max_train_samples,
        "arxiv_target": args.arxiv_target,
        "seed": args.seed,
    }
    if "topup_harvest_dir" in curate_sig.parameters:
        curate_kwargs["topup_harvest_dir"] = args.topup_harvest_dir
    if "upstream_grpo_dir" in curate_sig.parameters:
        curate_kwargs["upstream_grpo_dir"] = args.upstream_grpo_dir
    pool, curation_report = curate_disjoint_pool(**curate_kwargs)
    (work_dir / "leakage_audit.json").write_text(
        json.dumps(curation_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest["curation_and_leakage_audit"] = curation_report

    # ------------------------------------------------------------------
    # Stage 2: 100% v5-teacher CT1 labeling (incremental cache reuse + delta inference)
    # ------------------------------------------------------------------
    logger.info("Stage 2/5: Labeling %d clean statements with v5 teacher (cache=%s)", len(pool), args.reuse_teacher_cache)
    teacher_stats = run_v5_teacher_labeling(
        pool_records=pool,
        v5_vllm_dir=args.v5_vllm_dir,
        work_dir=work_dir,
        guard=guard,
        seed=args.seed,
        reuse_teacher_cache_dir=args.reuse_teacher_cache,
    )
    manifest["teacher_labeling"] = teacher_stats
    teacher_cache_dir = (
        args.teacher_cache_out
        if args.teacher_cache_out is not None
        else (args.output_model_dir.parent / f"{args.output_model_dir.name}_teacher_cache")
    )
    try:
        teacher_cache_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("ct1_train.jsonl", "ct1_val.jsonl", "leakage_audit.json", "teacher_labeling_stats.json"):
            src_f = work_dir / fname
            if src_f.is_file():
                shutil.copyfile(src_f, teacher_cache_dir / fname)
        manifest["persisted_teacher_cache_dir"] = str(teacher_cache_dir)
    except OSError as exc:
        logger.warning("Could not persist teacher cache early (%s)", exc)

    if args.teacher_only:
        manifest["teacher_only"] = True
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["total_pipeline_seconds"] = time.perf_counter() - t_pipeline_start
        manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
        (work_dir / "adaptation_manifest.json").write_text(manifest_text, encoding="utf-8")
        try:
            (teacher_cache_dir / "adaptation_manifest.json").write_text(manifest_text, encoding="utf-8")
        except OSError:
            pass
        return manifest

    # ------------------------------------------------------------------
    # Stage 3: Vectorized BF16 v5 CT1 Distillation (LoRA + Routers/Norms) + 25-Shard Export
    #          Executed in an isolated fresh Python subprocess so prior
    #          vLLM AutoConfig registrations & CUDA memory never collide.
    # ------------------------------------------------------------------
    logger.info(
        "Stage 3/5: Training CT1 (passes=%d, topk=%d, template=%s, r=%d, steps=%d, lr=%.2e) and merging 25 shards",
        args.target_num_passes,
        args.target_topk,
        args.prompt_template,
        args.lora_rank,
        args.steps,
        args.lr,
    )
    if staged_model_dir.exists():
        shutil.rmtree(staged_model_dir)
    stage3_report_path = work_dir / "stage3_report.json"
    train_script = Path(__file__).resolve().parent / "train_and_export_ct1.py"
    stage3_cmd = [
        sys.executable,
        "-u",
        str(train_script),
        "--base-hf-dir",
        str(args.base_hf_dir),
        "--v5-peft-dir",
        str(args.v5_peft_dir),
        "--v5-vllm-dir",
        str(args.v5_vllm_dir),
        "--train-jsonl",
        str(teacher_stats["train_path"]),
        "--val-jsonl",
        str(teacher_stats["val_path"]),
        "--adapter-output-dir",
        str(adapter_dir),
        "--output-vllm-dir",
        str(staged_model_dir),
        "--target-num-passes",
        str(args.target_num_passes),
        "--target-topk",
        str(args.target_topk),
        "--prompt-template",
        str(args.prompt_template),
        "--lora-rank",
        str(args.lora_rank),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lr",
        str(args.lr),
        "--steps",
        str(args.steps),
        "--micro-batch-size",
        str(args.micro_batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--max-seq-len",
        str(args.max_seq_len),
        "--eval-every",
        str(args.eval_every),
        "--unfreeze-routers-and-norms"
        if args.unfreeze_routers_and_norms
        else "--no-unfreeze-routers-and-norms",
        "--train-expert-lora" if args.train_expert_lora else "--no-train-expert-lora",
        "--gradient-checkpointing",
        str(args.gradient_checkpointing),
        "--upsample-multi-funder",
        str(args.upsample_multi_funder),
        "--upsample-non-en",
        str(args.upsample_non_en),
        "--seed",
        str(args.seed),
        "--report-json",
        str(stage3_report_path),
    ]
    if args.resume_adapter_dir is not None:
        stage3_cmd.extend(["--resume-adapter-dir", str(args.resume_adapter_dir)])
    if args.isolate_subprocesses:
        proc3 = subprocess.run(stage3_cmd, text=True)
        if proc3.returncode != 0:
            raise RuntimeError(f"Stage 3 train_and_export_ct1 subprocess failed with exit code {proc3.returncode}")
        if stage3_report_path.is_file():
            stage3_data = json.loads(stage3_report_path.read_text(encoding="utf-8"))
            train_report = stage3_data.get("training", {"isolated_subprocess": True, "adapter_dir": str(adapter_dir)})
            merge_report = stage3_data.get(
                "merge",
                {
                    "isolated_subprocess": True,
                    "output_vllm_dir": str(staged_model_dir),
                    "wire_codec": detect_model_wire_codec(staged_model_dir),
                },
            )
        else:
            train_report = {"isolated_subprocess": True, "adapter_dir": str(adapter_dir)}
            merge_report = {
                "isolated_subprocess": True,
                "output_vllm_dir": str(staged_model_dir),
                "wire_codec": detect_model_wire_codec(staged_model_dir),
            }
    else:
        train_report = train_ct1_lora(
            base_hf_dir=args.base_hf_dir,
            v5_peft_dir=args.v5_peft_dir,
            v5_vllm_dir=args.v5_vllm_dir,
            train_jsonl=Path(teacher_stats["train_path"]),
            val_jsonl=Path(teacher_stats["val_path"]),
            adapter_output_dir=adapter_dir,
            target_num_passes=args.target_num_passes,
            target_topk=args.target_topk,
            prompt_template=args.prompt_template,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lr=args.lr,
            steps=args.steps,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            eval_every=args.eval_every,
            unfreeze_routers_and_norms=args.unfreeze_routers_and_norms,
            train_expert_lora=args.train_expert_lora,
            gradient_checkpointing=args.gradient_checkpointing,
            resume_adapter_dir=args.resume_adapter_dir,
            upsample_multi_funder=args.upsample_multi_funder,
            upsample_non_en=args.upsample_non_en,
            seed=args.seed,
        )
        merge_report = merge_ct1_lora_into_vllm_checkpoint(
            v5_vllm_dir=args.v5_vllm_dir,
            adapter_dir=adapter_dir,
            output_vllm_dir=staged_model_dir,
            target_num_passes=args.target_num_passes,
            target_topk=args.target_topk,
            prompt_template=args.prompt_template,
        )
    manifest["lora_training"] = train_report
    try:
        persisted_adapter = args.output_model_dir.parent / f"{args.output_model_dir.name}_lora_adapter"
        _copy_checkpoint_to_output(adapter_dir, persisted_adapter)
        manifest["persisted_adapter_dir"] = str(persisted_adapter)
    except OSError as exc:
        logger.warning("Could not pre-persist LoRA adapter early (%s)", exc)
    manifest["shard_merge"] = merge_report

    # ------------------------------------------------------------------
    # Stage 4: Optional DSpark mtp.safetensors adaptation + isolated prod_1000 A/B gate
    # ------------------------------------------------------------------
    reuse_mtp_path: Path | None = getattr(args, "reuse_mtp_path", None)
    if reuse_mtp_path is not None and reuse_mtp_path.is_file():
        dst_mtp = staged_model_dir / "mtp.safetensors"
        if reuse_mtp_path.resolve() != dst_mtp.resolve():
            shutil.copyfile(reuse_mtp_path, dst_mtp)
        logger.info(
            "Stage 4/5: Reusing pre-finetuned mtp.safetensors from %s (skipping Stage 4 MTP retraining)",
            reuse_mtp_path,
        )
        mtp_gate_report: dict[str, Any] = {
            "train_mtp_requested": bool(args.train_mtp),
            "selected": "reused",
            "reused_mtp_path": str(reuse_mtp_path),
        }
        try:
            mtp_gate_report["reused"] = _run_bench_prod_1000(
                args,
                model_dir=staged_model_dir,
                benchmark_parquet=benchmark_parquet,
                report_path=work_dir / "bench_prod_1000_reused_mtp.json",
            )
        except Exception as exc:
            logger.warning("Reused-MTP prod_1000 benchmark failed (%s)", exc, exc_info=True)
            mtp_gate_report["reused_bench_error"] = f"{type(exc).__name__}: {exc}"
    else:
        if reuse_mtp_path is not None:
            logger.warning(
                "--reuse-mtp-path %s does not exist; falling back to standard Stage 4 MTP flow",
                reuse_mtp_path,
            )
        logger.info("Stage 4/5: Running prod_1000 benchmark (stock mtp.safetensors)")
        stock_bench = _run_bench_prod_1000(
            args,
            model_dir=staged_model_dir,
            benchmark_parquet=benchmark_parquet,
            report_path=work_dir / "bench_prod_1000_stock.json",
        )
        mtp_gate_report = {
            "train_mtp_requested": bool(args.train_mtp),
            "selected": "stock",
            "stock": stock_bench,
        }

        if args.train_mtp and (staged_model_dir / "mtp.safetensors").is_file():
            stock_mtp_backup = work_dir / "mtp_stock.safetensors"
            ft_mtp_path = work_dir / "mtp_finetuned.safetensors"
            mtp_report_path = work_dir / "mtp_train_report.json"
            shutil.copyfile(staged_model_dir / "mtp.safetensors", stock_mtp_backup)
            try:
                if args.isolate_subprocesses:
                    mtp_script = Path(__file__).resolve().parent / "finetune_dspark_mtp.py"
                    mtp_cmd = [
                        sys.executable,
                        "-u",
                        str(mtp_script),
                        "--ct1-vllm-dir",
                        str(staged_model_dir),
                        "--train-jsonl",
                        str(teacher_stats["train_path"]),
                        "--output-mtp-path",
                        str(ft_mtp_path),
                        "--base-hf-dir",
                        str(args.base_hf_dir),
                        "--v5-peft-dir",
                        str(args.v5_peft_dir),
                        "--ct1-adapter-dir",
                        str(adapter_dir),
                        "--max-samples",
                        str(args.mtp_samples),
                        "--steps",
                        str(args.mtp_steps),
                        "--lr",
                        str(args.mtp_lr),
                        "--batch-blocks",
                        str(args.mtp_batch_blocks),
                        "--warmup-head-steps",
                        str(args.mtp_warmup_head_steps),
                        "--seed",
                        str(args.seed),
                        "--report-json",
                        str(mtp_report_path),
                    ]
                    proc_mtp = subprocess.run(mtp_cmd, text=True)
                    if proc_mtp.returncode != 0:
                        raise RuntimeError(f"finetune_dspark_mtp subprocess exited with {proc_mtp.returncode}")
                    if mtp_report_path.is_file():
                        mtp_train_report = json.loads(mtp_report_path.read_text(encoding="utf-8"))
                    else:
                        mtp_train_report = {"isolated_subprocess": True, "output_mtp_path": str(ft_mtp_path)}
                else:
                    mtp_train_report = finetune_dspark_mtp(
                        ct1_vllm_dir=staged_model_dir,
                        train_jsonl=Path(teacher_stats["train_path"]),
                        output_mtp_path=ft_mtp_path,
                        base_hf_dir=args.base_hf_dir,
                        v5_peft_dir=args.v5_peft_dir,
                        ct1_adapter_dir=adapter_dir,
                        max_samples=args.mtp_samples,
                        steps=args.mtp_steps,
                        lr=args.mtp_lr,
                        batch_blocks=args.mtp_batch_blocks,
                        warmup_head_steps=args.mtp_warmup_head_steps,
                        seed=args.seed,
                    )
                shutil.copyfile(ft_mtp_path, staged_model_dir / "mtp.safetensors")
                ft_bench = _run_bench_prod_1000(
                    args,
                    model_dir=staged_model_dir,
                    benchmark_parquet=benchmark_parquet,
                    report_path=work_dir / "bench_prod_1000_finetuned.json",
                )
                gate = select_faster_mtp(stock_bench, ft_bench)
                if not gate["keep_finetuned"]:
                    logger.info("MTP A/B gate restored stock mtp.safetensors: %s", gate["reason"])
                    shutil.copyfile(stock_mtp_backup, staged_model_dir / "mtp.safetensors")
                else:
                    logger.info("MTP A/B gate kept fine-tuned mtp.safetensors: %s", gate["reason"])
                mtp_gate_report = {
                    "train_mtp_requested": True,
                    "mtp_training": mtp_train_report,
                    **gate,
                }
            except Exception as exc:
                logger.warning(
                    "Optional DSpark MTP adaptation failed (%s); restoring stock mtp.safetensors",
                    exc,
                    exc_info=True,
                )
                shutil.copyfile(stock_mtp_backup, staged_model_dir / "mtp.safetensors")
                mtp_gate_report["error"] = f"{type(exc).__name__}: {exc}"

    if mtp_gate_report.get("selected") != "reused":
        logger.info("Stage 4/5: Running prod_1000 benchmark (no_dspark baseline, speculative=None)")
        try:
            no_dspark_bench = _run_bench_prod_1000(
                args,
                model_dir=staged_model_dir,
                benchmark_parquet=benchmark_parquet,
                report_path=work_dir / "bench_prod_1000_no_dspark.json",
                dspark_mtp=False,
            )
            mtp_gate_report["no_dspark"] = no_dspark_bench
        except Exception as exc:
            logger.warning("no_dspark prod_1000 comparison benchmark failed (%s)", exc, exc_info=True)
            mtp_gate_report["no_dspark_error"] = f"{type(exc).__name__}: {exc}"

    manifest["mtp_ab_gate"] = mtp_gate_report

    # Persist merged 25-shard checkpoint + benchmark manifest before smoke eval so output_model_dir is safe.
    _copy_checkpoint_to_output(staged_model_dir, args.output_model_dir)
    manifest["output_model_dir"] = str(args.output_model_dir)
    manifest["detected_output_wire_codec"] = detect_model_wire_codec(args.output_model_dir)
    manifest_path = args.output_model_dir / "adaptation_manifest.json"
    interim_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    manifest_path.write_text(interim_text, encoding="utf-8")
    (work_dir / "adaptation_manifest.json").write_text(interim_text, encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage 5: Smoke 1,411-row 3-split mini-eval (isolated subprocess) & update manifest
    # ------------------------------------------------------------------
    if not args.skip_smoke_eval:
        logger.info("Stage 5/5: Running 1,411-row 3-split smoke eval via run_eval_suite (wire_codec=ct1)")
        manifest["smoke_eval"] = _run_smoke_eval(
            args,
            model_dir=staged_model_dir,
            report_path=work_dir / "smoke_eval_subcmd_report.json",
        )

    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["total_pipeline_seconds"] = time.perf_counter() - t_pipeline_start
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    (work_dir / "adaptation_manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--v5-vllm-dir", type=Path, default=Path("/models/inkling"))
    p.add_argument("--base-hf-dir", type=Path, default=Path("/models/inkling_base"))
    p.add_argument("--v5-peft-dir", type=Path, default=Path("/models/inkling_v5_peft"))
    p.add_argument("--multilingual-mix-dir", type=Path, default=Path("/datasets/multilingual_mix"))
    p.add_argument("--topup-harvest-dir", type=Path, default=Path("/datasets/topup_harvest"))
    p.add_argument("--upstream-grpo-dir", type=Path, default=Path("/datasets/upstream_grpo"))
    p.add_argument("--arxiv-parquet-dir", type=Path, default=Path("/datasets/arxiv_stmts/data"))
    p.add_argument("--eval-bundle", type=Path, default=Path("/eval_stage/eval_bundle.tar.gz"))
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/ct1_work"))
    p.add_argument("--output-model-dir", type=Path, default=Path("/out_model/inkling_v5_ct1"))
    p.add_argument("--target-num-passes", type=int, choices=VALID_TARGET_NUM_PASSES, default=1)
    p.add_argument("--target-topk", type=int, choices=VALID_TARGET_TOPK, default=4)
    p.add_argument("--prompt-template", type=str, choices=VALID_PROMPT_TEMPLATES, default="ct1_b64")
    p.add_argument("--reuse-teacher-cache", type=Path, default=None)
    p.add_argument("--teacher-cache-out", type=Path, default=None)
    p.add_argument(
        "--teacher-only",
        action="store_true",
        default=False,
        help="Stop after Stage 1 curation and Stage 2 teacher labeling/cache persistence.",
    )
    p.add_argument("--max-train-samples", type=int, default=16000)
    p.add_argument("--arxiv-target", type=int, default=3000)
    p.add_argument("--steps", type=int, default=550)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument(
        "--unfreeze-routers-and-norms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bitwise-verify and directly fine-tune MoE routers (mlp.gate) and RMSNorms.",
    )
    p.add_argument(
        "--train-expert-lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attach PEFT ParamWrapper LoRA on 3D MoE experts and merge into 1x32 UE8M0 MXFP8 shards.",
    )
    p.add_argument(
        "--gradient-checkpointing",
        type=str,
        choices=("auto", "true", "false"),
        default="auto",
        help="Gradient checkpointing policy ('auto' disables for 1-pass runs on >=120 GiB GPU with OOM fallback).",
    )
    p.add_argument(
        "--resume-adapter-dir",
        type=Path,
        default=None,
        help="Existing CT1 LoRA adapter directory to resume training from (or merge via --steps 0).",
    )
    p.add_argument(
        "--upsample-multi-funder",
        type=int,
        default=1,
        help="Repeat factor (>=1) for multi-funder award training rows.",
    )
    p.add_argument(
        "--upsample-non-en",
        type=int,
        default=1,
        help="Repeat factor (>=1) for non-English training rows.",
    )
    p.add_argument(
        "--train-mtp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Optionally fine-tune 3-layer DSpark mtp.safetensors behind prod_1000 A/B throughput gate.",
    )
    p.add_argument(
        "--reuse-mtp-path",
        type=Path,
        default=None,
        help="Optional pre-finetuned mtp.safetensors to copy directly into output_model_dir, skipping Stage 4 MTP retraining.",
    )
    p.add_argument("--mtp-steps", type=int, default=800)
    p.add_argument("--mtp-samples", type=int, default=2500)
    p.add_argument("--mtp-lr", type=float, default=3e-4)
    p.add_argument("--mtp-batch-blocks", type=int, default=32)
    p.add_argument(
        "--mtp-warmup-head-steps",
        type=int,
        default=-1,
        help="Phase-1 DSpark head/norm warmup steps (-1 = auto, 0 = disabled).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-smoke-eval", action="store_true", default=False)
    p.add_argument(
        "--isolate-subprocesses",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run LoRA, MTP, prod_1000 benchmark, and smoke eval in fresh isolated child subprocesses.",
    )
    p.add_argument(
        "--subcmd",
        type=str,
        choices=("bench-prod-1000", "smoke-eval"),
        default=None,
        help="Internal isolated child subcommand invoked by the orchestrator.",
    )
    p.add_argument("--subcmd-model-dir", type=Path, default=None)
    p.add_argument("--subcmd-report-out", type=Path, default=None)
    p.add_argument(
        "--no-dspark",
        action="store_true",
        default=False,
        help="Disable DSpark speculative decoding during --subcmd bench-prod-1000.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)

    if args.subcmd == "bench-prod-1000":
        if args.subcmd_model_dir is None:
            raise ValueError("--subcmd bench-prod-1000 requires --subcmd-model-dir")
        benchmark_parquet = args.arxiv_parquet_dir / _FORBIDDEN_ARXIV_BENCHMARK_SHARD
        result = benchmark_prod_1000(
            model_dir=args.subcmd_model_dir,
            benchmark_parquet=benchmark_parquet,
            max_rows=1000,
            dspark_mtp=not args.no_dspark,
        )
        if args.subcmd_report_out is not None:
            args.subcmd_report_out.parent.mkdir(parents=True, exist_ok=True)
            args.subcmd_report_out.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return

    if args.subcmd == "smoke-eval":
        if args.subcmd_model_dir is None:
            raise ValueError("--subcmd smoke-eval requires --subcmd-model-dir")
        result = _execute_smoke_eval(
            model_dir=args.subcmd_model_dir,
            eval_bundle=args.eval_bundle,
            work_dir=args.work_dir,
        )
        if args.subcmd_report_out is not None:
            args.subcmd_report_out.parent.mkdir(parents=True, exist_ok=True)
            args.subcmd_report_out.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return

    manifest = run_pipeline(args)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
