"""Streaming crash-safe Parquet extraction driver with 1-slot CPU prefetch."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Iterator, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .backends import (
    BackendConnectionSpec,
    EngineMetricsSnapshot,
    InferenceBackend,
    open_backend,
)
from .codecs import read_model_wire_manifest
from .parquet_io import (
    ResumeState,
    WindowedParquetSink,
    _list_committed_parts,
    discover_resume_state,
    parts_dir_for,
)
from .planner import (
    PlannedWindow,
    StatementCache,
    WindowBatch,
    WindowLimits,
    WindowPlanner,
    finalize_window_outputs,
)
from .profiles import (
    DEFAULT_PROFILE,
    AssistantPrefillMode,
    BackendKind,
    TokenBudget,
    TokenizerMode,
    VllmEngineSpec,
    get_profile,
)
from .schema import TextFieldMode, inspect_input_schema
from .tokenization import InklingPromptEncoder, TokenPromptEncoder

logger = logging.getLogger(__name__)


class _UnsetType:
    pass


_UNSET = _UnsetType()
_PREFETCH_DONE = object()


class _PrefetchError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


@dataclass
class RunConfig:
    """Parquet extraction configuration with a typed profile factory."""

    input: str
    output: str
    text_field: str = "predicted_statements"
    row_id_fields: list[str] = field(default_factory=lambda: ["arxiv_id", "row_idx"])
    vllm_url: str = "http://localhost:8000"
    served_name: str = DEFAULT_PROFILE
    concurrency: int = 256
    write_batch_size: int = 256
    request_timeout: float = 300.0
    max_retries: int = 3
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    no_resume: bool = False
    log_every: int = 50
    max_input_chars: int | None = None
    profile: str = DEFAULT_PROFILE
    backend: BackendKind = "offline"
    model_path_or_repo: str | None = None
    max_model_len: int | None = None
    min_output_reserve: int | None = None
    tokenizer_mode: TokenizerMode | None = None
    assistant_prefill: AssistantPrefillMode | None = None
    window_max_rows: int = 16384
    window_max_unique_statements: int = 16384
    window_max_prompt_tokens: int = 4_000_000
    long_context_token_threshold: int = 4096
    dedup_cache_size: int = 65_536
    enable_dedup: bool = True
    enable_ljf_sort: bool = False
    http_micro_batch_size: int = 24
    long_context_concurrency: int = 32
    max_in_flight_windows: int = 3
    engine: VllmEngineSpec | None = None
    metrics_json_path: str | None = None

    @classmethod
    def for_profile(
        cls,
        profile_name: str = DEFAULT_PROFILE,
        *,
        input: str,
        output: str,
        text_field: str = "predicted_statements",
        row_id_fields: list[str] | None = None,
        vllm_url: str = "http://localhost:8000",
        served_name: str | None = None,
        concurrency: int = 256,
        write_batch_size: int = 256,
        request_timeout: float = 300.0,
        max_retries: int = 3,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
        no_resume: bool = False,
        log_every: int = 50,
        max_input_chars: int | None | _UnsetType = _UNSET,
        backend: BackendKind | None = None,
        model_path_or_repo: str | None = None,
        max_model_len: int | None = None,
        min_output_reserve: int | None = None,
        tokenizer_mode: TokenizerMode | None = None,
        assistant_prefill: AssistantPrefillMode | None = None,
        window_max_rows: int = 16384,
        window_max_unique_statements: int = 16384,
        window_max_prompt_tokens: int = 4_000_000,
        long_context_token_threshold: int = 4096,
        dedup_cache_size: int = 65_536,
        enable_dedup: bool = True,
        enable_ljf_sort: bool = False,
        http_micro_batch_size: int = 24,
        long_context_concurrency: int = 32,
        max_in_flight_windows: int = 3,
        engine: VllmEngineSpec | None = None,
        metrics_json_path: str | None = None,
    ) -> RunConfig:
        """Construct a RunConfig pre-populated from a registered ModelProfile."""
        prof = get_profile(profile_name)
        resolved_max_input_chars = (
            prof.budget.max_input_chars
            if isinstance(max_input_chars, _UnsetType)
            else max_input_chars
        )
        return cls(
            input=input,
            output=output,
            text_field=text_field,
            row_id_fields=list(row_id_fields) if row_id_fields is not None else ["arxiv_id", "row_idx"],
            vllm_url=vllm_url,
            served_name=served_name if served_name is not None else prof.served_name,
            concurrency=concurrency,
            write_batch_size=write_batch_size,
            request_timeout=request_timeout,
            max_retries=max_retries,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens if max_tokens is not None else prof.budget.max_output_tokens,
            no_resume=no_resume,
            log_every=log_every,
            max_input_chars=resolved_max_input_chars,
            profile=prof.name,
            backend=backend if backend is not None else prof.default_backend,
            model_path_or_repo=model_path_or_repo,
            max_model_len=max_model_len if max_model_len is not None else prof.budget.max_model_len,
            min_output_reserve=(
                min_output_reserve
                if min_output_reserve is not None
                else prof.budget.min_output_reserve
            ),
            tokenizer_mode=tokenizer_mode if tokenizer_mode is not None else prof.tokenizer_mode,
            assistant_prefill=(
                assistant_prefill if assistant_prefill is not None else prof.assistant_prefill
            ),
            window_max_rows=window_max_rows,
            window_max_unique_statements=window_max_unique_statements,
            window_max_prompt_tokens=window_max_prompt_tokens,
            long_context_token_threshold=long_context_token_threshold,
            dedup_cache_size=dedup_cache_size,
            enable_dedup=enable_dedup,
            enable_ljf_sort=enable_ljf_sort,
            http_micro_batch_size=http_micro_batch_size,
            long_context_concurrency=long_context_concurrency,
            max_in_flight_windows=max_in_flight_windows,
            engine=engine if engine is not None else prof.engine,
            metrics_json_path=metrics_json_path,
        )


@dataclass(frozen=True, slots=True)
class RunTelemetry:
    """Measured end-to-end throughput, quality, error counts, and backend telemetry."""

    rows_seen: int
    rows_skipped_resume: int
    rows_written: int
    total_statements: int
    unique_statements: int
    cache_hits: int
    within_window_dedup_hits: int
    rejected_too_long: int
    parse_ok: int
    nonempty_funders: int
    error_counts: dict[str, int]
    total_prompt_tokens: int
    total_completion_tokens: int
    wall_seconds: float
    rows_per_sec: float
    statements_per_sec: float
    prompt_tokens_per_sec: float
    completion_tokens_per_sec: float
    engine_metrics: EngineMetricsSnapshot
    inference_wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows_seen": self.rows_seen,
            "rows_skipped_resume": self.rows_skipped_resume,
            "rows_written": self.rows_written,
            "total_statements": self.total_statements,
            "unique_statements": self.unique_statements,
            "cache_hits": self.cache_hits,
            "within_window_dedup_hits": self.within_window_dedup_hits,
            "rejected_too_long": self.rejected_too_long,
            "parse_ok": self.parse_ok,
            "nonempty_funders": self.nonempty_funders,
            "error_counts": dict(self.error_counts),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "wall_seconds": self.wall_seconds,
            "inference_wall_seconds": self.inference_wall_seconds,
            "rows_per_sec": self.rows_per_sec,
            "statements_per_sec": self.statements_per_sec,
            "prompt_tokens_per_sec": self.prompt_tokens_per_sec,
            "completion_tokens_per_sec": self.completion_tokens_per_sec,
            "engine_metrics": asdict(self.engine_metrics),
        }


def _is_nonempty_text_value(value: Any, mode: TextFieldMode) -> bool:
    if value is None:
        return False
    if mode is TextFieldMode.SCALAR_STRING:
        return isinstance(value, str) and len(value) > 0
    if isinstance(value, str) or not isinstance(value, Sequence):
        return bool(value)
    for elem in value:
        if elem is None:
            continue
        if not isinstance(elem, str):
            return True
        if len(elem) > 0:
            return True
    return False


def _nonempty_row_mask(arr: pa.Array, mode: TextFieldMode) -> pa.Array:
    """Compute a non-null boolean mask of rows with at least one non-empty statement."""
    if mode is TextFieldMode.SCALAR_STRING:
        return pc.fill_null(pc.greater(pc.utf8_length(arr), 0), False)

    has_items = pc.fill_null(pc.greater(pc.list_value_length(arr), 0), False)
    if int(pc.sum(has_items).as_py() or 0) == 0:
        return has_items

    flat = pc.list_flatten(arr)
    flat_nonempty = pc.fill_null(pc.greater(pc.utf8_length(flat), 0), False)
    if len(flat) > 0 and bool(pc.all(flat_nonempty).as_py()):
        return has_items

    py_mask = has_items.to_pylist()
    raw_vals = arr.to_pylist()
    for idx, is_cand in enumerate(py_mask):
        if is_cand:
            py_mask[idx] = _is_nonempty_text_value(raw_vals[idx], mode)
    return pa.array(py_mask, type=pa.bool_())


def _prescan_input_counts(
    input_path: Path,
    *,
    text_field: str,
    mode: TextFieldMode,
    row_id_fields: tuple[str, ...],
    completed_keys: frozenset[tuple[Any, ...]],
) -> tuple[int, int, int]:
    """Return (nonempty_rows_seen, rows_skipped_resume, unseen_rows) via vectorized scan."""
    pf = pq.ParquetFile(str(input_path))
    rows_seen = 0
    rows_skipped = 0

    if not completed_keys:
        for batch in pf.iter_batches(columns=[text_field]):
            mask = _nonempty_row_mask(batch.column(text_field), mode)
            rows_seen += int(pc.sum(mask).as_py() or 0)
        return rows_seen, 0, rows_seen

    cols = list(dict.fromkeys([*row_id_fields, text_field]))
    for batch in pf.iter_batches(columns=cols):
        mask = _nonempty_row_mask(batch.column(text_field), mode)
        filtered = batch.filter(mask)
        if filtered.num_rows == 0:
            continue
        rows_seen += filtered.num_rows
        key_cols = [filtered.column(name).to_pylist() for name in row_id_fields]
        for key in zip(*key_cols):
            if key in completed_keys:
                rows_skipped += 1

    unseen = rows_seen - rows_skipped
    return rows_seen, rows_skipped, unseen


def _iter_unseen_nonempty_rows(
    input_path: Path,
    *,
    text_field: str,
    mode: TextFieldMode,
    row_id_fields: tuple[str, ...],
    completed_keys: frozenset[tuple[Any, ...]],
) -> Iterator[dict[str, Any]]:
    pf = pq.ParquetFile(str(input_path))
    for batch in pf.iter_batches():
        mask = _nonempty_row_mask(batch.column(text_field), mode)
        filtered = batch.filter(mask)
        if filtered.num_rows == 0:
            continue
        if completed_keys:
            key_cols = [filtered.column(k).to_pylist() for k in row_id_fields]
            keep_mask = pa.array(
                [key not in completed_keys for key in zip(*key_cols)],
                type=pa.bool_(),
            )
            filtered = filtered.filter(keep_mask)
            if filtered.num_rows == 0:
                continue
        yield from filtered.to_pylist()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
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


def _resolve_budget(cfg: RunConfig, profile_budget: TokenBudget) -> TokenBudget:
    max_output = cfg.max_tokens
    max_model_len = cfg.max_model_len if cfg.max_model_len is not None else profile_budget.max_model_len
    if max_model_len <= max_output:
        raise ValueError(
            f"max_model_len ({max_model_len}) must be greater than max_tokens ({max_output})"
        )
    if cfg.min_output_reserve is not None:
        min_reserve = min(cfg.min_output_reserve, max_output)
    else:
        min_reserve = min(profile_budget.min_output_reserve, max_output)
    return TokenBudget(
        max_model_len=max_model_len,
        max_output_tokens=max_output,
        min_output_reserve=min_reserve,
        max_input_chars=cfg.max_input_chars,
    )


def _error_bucket(error_message: str) -> str:
    prefix, sep, _ = error_message.partition(":")
    return prefix.strip() if sep and prefix.strip() else "OtherError"


def execute_parquet_pipeline(
    cfg: RunConfig,
    *,
    token_encoder: TokenPromptEncoder | None = None,
    backend_override: InferenceBackend | None = None,
) -> RunTelemetry:
    """Run crash-safe streaming Parquet extraction and return structured RunTelemetry.

    Validates input existence, --no-resume overwrite guard, Arrow schema, and resume
    state before loading any tokenizer or opening any GPU backend. When zero unseen
    rows remain, finalizes the sink and returns immediately without booting a model.
    """
    t_start = time.perf_counter()
    input_path = Path(cfg.input)
    output_path = Path(cfg.output)

    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            f"Input and output paths must differ (both resolve to {input_path.resolve()})"
        )

    if not input_path.exists():
        raise FileNotFoundError(f"Input parquet not found: {input_path}")

    if cfg.no_resume:
        parts_dir = parts_dir_for(output_path)
        has_parts = bool(_list_committed_parts(parts_dir))
        if output_path.exists() or has_parts:
            raise FileExistsError(
                f"Output exists and --no-resume passed: refusing to overwrite {output_path}"
            )

    schema_info = inspect_input_schema(
        input_path,
        text_field=cfg.text_field,
        row_id_fields=cfg.row_id_fields,
    )

    if cfg.no_resume:
        resume_state = ResumeState(
            completed_keys=frozenset(),
            next_part_seq=0,
            existing_parts=(),
            output_exists=False,
        )
    else:
        resume_state = discover_resume_state(
            output_path,
            key_fields=schema_info.row_id_fields,
            expected_schema=schema_info.output_schema,
        )
        if resume_state.completed_keys:
            logger.info(
                "resume: %d rows already committed (output_exists=%s, parts=%d), will skip",
                len(resume_state.completed_keys),
                resume_state.output_exists,
                len(resume_state.existing_parts),
            )

    rows_seen, rows_skipped_resume, unseen_rows = _prescan_input_counts(
        input_path,
        text_field=schema_info.text_field,
        mode=schema_info.text_field_mode,
        row_id_fields=schema_info.row_id_fields,
        completed_keys=resume_state.completed_keys,
    )

    sink = WindowedParquetSink(
        output_path,
        schema=schema_info.output_schema,
        start_part_seq=resume_state.next_part_seq,
        row_group_size=cfg.write_batch_size,
    )

    if unseen_rows == 0:
        sink.finalize()
        wall_seconds = time.perf_counter() - t_start
        telemetry = RunTelemetry(
            rows_seen=rows_seen,
            rows_skipped_resume=rows_skipped_resume,
            rows_written=0,
            total_statements=0,
            unique_statements=0,
            cache_hits=0,
            within_window_dedup_hits=0,
            rejected_too_long=0,
            parse_ok=0,
            nonempty_funders=0,
            error_counts={},
            total_prompt_tokens=0,
            total_completion_tokens=0,
            wall_seconds=wall_seconds,
            rows_per_sec=0.0,
            statements_per_sec=0.0,
            prompt_tokens_per_sec=0.0,
            completion_tokens_per_sec=0.0,
            engine_metrics=EngineMetricsSnapshot(
                backend_kind=cfg.backend,
                engine_version="skipped-zero-unseen",
                gpu_name="none",
                peak_gpu_memory_mb=0.0,
                model_load_seconds=0.0,
            ),
        )
        if cfg.metrics_json_path:
            _write_json_atomic(Path(cfg.metrics_json_path), telemetry.to_dict())
        logger.info(
            "done (no unseen rows): rows_seen=%d skipped=%d elapsed=%.2fs",
            rows_seen,
            rows_skipped_resume,
            wall_seconds,
        )
        return telemetry

    profile = get_profile(cfg.profile)
    engine_spec = cfg.engine if cfg.engine is not None else profile.engine
    budget = _resolve_budget(cfg, profile.budget)
    wire_manifest = read_model_wire_manifest(
        cfg.model_path_or_repo,
        default_wire_codec=profile.wire_codec,
    )
    effective_wire_codec = wire_manifest.wire_codec
    effective_prompt_template = wire_manifest.prompt_template

    resolved_encoder = token_encoder
    needs_token_encoder = cfg.backend in ("offline", "offline-async", "completions")
    if resolved_encoder is None and needs_token_encoder and profile.codec_kind == "inkling-tokens":
        prefill_mode = (
            cfg.assistant_prefill
            if cfg.assistant_prefill is not None
            else profile.assistant_prefill
        )
        tok_mode = cfg.tokenizer_mode if cfg.tokenizer_mode is not None else profile.tokenizer_mode
        resolved_encoder = InklingPromptEncoder.from_model(
            cfg.model_path_or_repo or profile.model_repo,
            prefill_mode=prefill_mode,
            tokenizer_mode=tok_mode,
            prompt_template=effective_prompt_template,
        )
    if needs_token_encoder and resolved_encoder is None:
        raise ValueError(
            f"Backend {cfg.backend!r} requires a TokenPromptEncoder, which is unsupported "
            f"for profile {profile.name!r} (codec_kind={profile.codec_kind!r}); "
            "use backend='chat' or pass an explicit token_encoder"
        )

    cache = (
        StatementCache(max_entries=cfg.dedup_cache_size)
        if (cfg.enable_dedup and cfg.temperature == 0.0 and cfg.dedup_cache_size > 0)
        else None
    )
    limits = WindowLimits(
        max_rows=cfg.window_max_rows,
        max_unique_statements=cfg.window_max_unique_statements,
        max_prompt_tokens=cfg.window_max_prompt_tokens,
        long_context_token_threshold=cfg.long_context_token_threshold,
        enable_ljf_sort=cfg.enable_ljf_sort,
    )
    planner = WindowPlanner(
        budget=budget,
        limits=limits,
        temperature=cfg.temperature,
        token_encoder=resolved_encoder if needs_token_encoder else None,
        chat_template_kwargs=profile.chat_template_kwargs_dict(),
        stop_token_ids=profile.stop_token_ids,
        enable_dedup=cfg.enable_dedup,
        cache=cache,
        prompt_template=effective_prompt_template,
    )

    if backend_override is not None:
        backend: InferenceBackend = backend_override
    else:
        conn_spec = BackendConnectionSpec(
            kind=cfg.backend,
            model_path_or_repo=cfg.model_path_or_repo,
            vllm_url=cfg.vllm_url,
            served_name=cfg.served_name,
            concurrency=cfg.concurrency,
            http_micro_batch_size=cfg.http_micro_batch_size,
            long_context_concurrency=cfg.long_context_concurrency,
            request_timeout=cfg.request_timeout,
            max_retries=cfg.max_retries,
            max_in_flight_windows=cfg.max_in_flight_windows,
            engine=engine_spec,
            max_model_len=budget.max_model_len,
        )
        backend = open_backend(conn_spec, profile=profile, token_encoder=resolved_encoder)

    prefetch_q: queue.Queue[Any] = queue.Queue(maxsize=max(2, cfg.max_in_flight_windows))
    stop_prefetch = threading.Event()
    in_flight_lock = threading.Lock()
    in_flight_planned: dict[int, PlannedWindow] = {}

    def _put_with_cancel(item: Any) -> bool:
        while not stop_prefetch.is_set():
            try:
                prefetch_q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _prefetch_worker() -> None:
        try:
            row_iter = _iter_unseen_nonempty_rows(
                input_path,
                text_field=schema_info.text_field,
                mode=schema_info.text_field_mode,
                row_id_fields=schema_info.row_id_fields,
                completed_keys=resume_state.completed_keys,
            )
            for planned in planner.plan_rows(
                row_iter,
                text_field=schema_info.text_field,
                mode=schema_info.text_field_mode,
                start_window_seq=resume_state.next_part_seq,
            ):
                if not _put_with_cancel(planned):
                    return
        except BaseException as exc:
            _put_with_cancel(_PrefetchError(exc))
        finally:
            while True:
                try:
                    prefetch_q.put(_PREFETCH_DONE, timeout=0.1)
                    break
                except queue.Full:
                    if stop_prefetch.is_set():
                        break

    def _batch_stream() -> Iterator[WindowBatch]:
        while not stop_prefetch.is_set():
            try:
                item = prefetch_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is _PREFETCH_DONE:
                break
            if isinstance(item, _PrefetchError):
                raise item.exc
            planned_win: PlannedWindow = item
            with in_flight_lock:
                in_flight_planned[planned_win.window_seq] = planned_win
            yield planned_win.batch

    rows_written = 0
    total_statements = 0
    unique_statements = 0
    cache_hits = 0
    within_window_dedup_hits = 0
    rejected_too_long = 0
    parse_ok = 0
    nonempty_funders = 0
    error_counter: Counter[str] = Counter()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    next_log_threshold = max(1, cfg.log_every)

    backend.open()
    t_infer_start = time.perf_counter()
    prefetch_thread = threading.Thread(
        target=_prefetch_worker,
        name="parquet-window-prefetch",
        daemon=True,
    )
    prefetch_thread.start()

    stream: Iterator[Any] | None = None
    inference_wall_seconds = 0.0
    try:
        stream = backend.generate_windows(_batch_stream())
        for completed in stream:
            with in_flight_lock:
                planned = in_flight_planned.pop(completed.window_seq)

            out_rows, flat_parsed = finalize_window_outputs(
                planned,
                completed.generations,
                strip_inkling_envelope=profile.uses_inkling_envelope,
                cache=cache,
                wire_codec=effective_wire_codec,
            )
            sink.commit_window(planned.window_seq, out_rows)

            rows_written += len(out_rows)
            total_statements += planned.total_statements
            unique_statements += len(planned.batch.requests)
            cache_hits += planned.cache_hits
            within_window_dedup_hits += planned.within_window_dedup_hits
            rejected_too_long += planned.rejected_too_long

            for parsed in flat_parsed:
                total_prompt_tokens += parsed.prompt_tokens
                total_completion_tokens += parsed.completion_tokens
                if parsed.error is None and parsed.funders_dicts is not None:
                    parse_ok += 1
                    if parsed.funders_dicts:
                        nonempty_funders += 1
                elif parsed.error is not None:
                    error_counter[_error_bucket(parsed.error)] += 1

            if rows_written >= next_log_threshold:
                elapsed = time.perf_counter() - t_start
                rate = rows_written / elapsed if elapsed > 0 else 0.0
                pr = (parse_ok / total_statements * 100.0) if total_statements else 0.0
                logger.info(
                    "[%d / %d unseen rows] rows/s=%.2f parse_ok=%.1f%% statements=%d unique=%d",
                    rows_written,
                    unseen_rows,
                    rate,
                    pr,
                    total_statements,
                    unique_statements,
                )
                while next_log_threshold <= rows_written:
                    next_log_threshold += max(1, cfg.log_every)

        inference_wall_seconds = time.perf_counter() - t_infer_start
        engine_metrics = backend.metrics_snapshot()
    finally:
        stop_prefetch.set()
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                logger.warning("Error closing backend window stream", exc_info=True)
        # Drain queue slots so producer exits immediately instead of blocking on put().
        while True:
            try:
                prefetch_q.get_nowait()
            except queue.Empty:
                break
        prefetch_thread.join(timeout=10.0)
        backend.close()

    sink.finalize()
    wall_seconds = time.perf_counter() - t_start
    safe_wall = wall_seconds if wall_seconds > 0 else 1e-9

    telemetry = RunTelemetry(
        rows_seen=rows_seen,
        rows_skipped_resume=rows_skipped_resume,
        rows_written=rows_written,
        total_statements=total_statements,
        unique_statements=unique_statements,
        cache_hits=cache_hits,
        within_window_dedup_hits=within_window_dedup_hits,
        rejected_too_long=rejected_too_long,
        parse_ok=parse_ok,
        nonempty_funders=nonempty_funders,
        error_counts=dict(sorted(error_counter.items())),
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        wall_seconds=wall_seconds,
        rows_per_sec=rows_written / safe_wall,
        statements_per_sec=total_statements / safe_wall,
        prompt_tokens_per_sec=total_prompt_tokens / safe_wall,
        completion_tokens_per_sec=total_completion_tokens / safe_wall,
        engine_metrics=engine_metrics,
        inference_wall_seconds=inference_wall_seconds,
    )

    if cfg.metrics_json_path:
        _write_json_atomic(Path(cfg.metrics_json_path), telemetry.to_dict())

    logger.info(
        "done: rows_seen=%d skipped=%d written=%d statements=%d unique=%d parse_ok=%d elapsed=%.1fs",
        rows_seen,
        rows_skipped_resume,
        rows_written,
        total_statements,
        unique_statements,
        parse_ok,
        wall_seconds,
    )
    return telemetry


def run_extraction(cfg: RunConfig) -> int:
    """Synchronous CLI wrapper returning 0 on success and 2 on missing input or overwrite refusal."""
    try:
        execute_parquet_pipeline(cfg)
    except (FileNotFoundError, FileExistsError) as exc:
        logger.error("%s", exc)
        return 2
    return 0
