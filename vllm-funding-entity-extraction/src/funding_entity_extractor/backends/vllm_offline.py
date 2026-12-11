"""In-process vLLM V1 backends (synchronous LLM and continuous-streaming AsyncLLM)."""

from __future__ import annotations

import asyncio
from collections import deque
import gc
import logging
import queue
import re
import threading
import time
from typing import Any, Iterable, Iterator, Sequence
import uuid

from ..models import ChatPrompt, EncodedRequest, RawGeneration, StopReason, TokenPrompt
from ..planner import WindowBatch
from ..profiles import LoopGuardSpec, ModelProfile, VllmEngineSpec
from ..runtime import GpuMemoryMonitor
from ..tokenization import InklingControlTokens, strip_inkling_envelope
from . import CompletedWindow, EngineMetricsSnapshot

logger = logging.getLogger(__name__)

_LOOP_GUARD_MAX_PERIOD = 128
_MOE_KERNEL_RE = re.compile(
    r"(?:Using|Selected|MoE|FusedMoE)[^\n]*?"
    r"(Marlin|Cutlass|Triton|FlashInfer|DeepGemm|MXFP8|Fp8|FP8)[A-Za-z0-9_.-]*",
    re.IGNORECASE,
)


def assert_inkling_vllm_runtime(expected_arch: str | None) -> None:
    """Verify the installed vLLM registers expected_arch before loading model weights."""
    if expected_arch is None:
        return

    try:
        from vllm.model_executor.models.registry import ModelRegistry
    except ImportError:
        try:
            from vllm.model_executor.models import ModelRegistry  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "Could not import vllm ModelRegistry to verify architecture "
                f"{expected_arch!r}: {exc}"
            ) from exc

    supported = ModelRegistry.get_supported_archs()
    if expected_arch not in supported:
        raise RuntimeError(
            f"Installed vLLM does not register architecture {expected_arch!r}. "
            "Run inside the pinned Inkling vLLM container image."
        )


def _has_cyclic_repeat(
    token_ids: Sequence[int],
    *,
    min_period: int,
    min_repeats: int,
) -> bool:
    n = len(token_ids)
    max_period = min(_LOOP_GUARD_MAX_PERIOD, n // min_repeats)
    if max_period < min_period:
        return False

    for period in range(min_period, max_period + 1):
        tail_start = n - period
        block = token_ids[tail_start:n]
        matched = True
        for rep in range(2, min_repeats + 1):
            seg_start = n - rep * period
            seg_end = seg_start + period
            if token_ids[seg_start:seg_end] != block:
                matched = False
                break
        if matched:
            return True
    return False


def _has_cyclic_repeat_with_optional_stop(
    token_ids: Sequence[int],
    spec: LoopGuardSpec,
    *,
    stop_token_ids: Sequence[int] = (),
) -> bool:
    if _has_cyclic_repeat(
        token_ids,
        min_period=spec.min_period_tokens,
        min_repeats=spec.min_consecutive_repeats,
    ):
        return True
    if stop_token_ids and token_ids:
        stop_set = set(stop_token_ids)
        trimmed_end = len(token_ids)
        while trimmed_end > 0 and token_ids[trimmed_end - 1] in stop_set:
            trimmed_end -= 1
        if 0 < trimmed_end < len(token_ids):
            return _has_cyclic_repeat(
                token_ids[:trimmed_end],
                min_period=spec.min_period_tokens,
                min_repeats=spec.min_consecutive_repeats,
            )
    return False


def _is_vllm_v1() -> bool:
    try:
        import vllm
    except ImportError:
        return False
    return hasattr(vllm, "v1")


def _is_fatal_engine_error(engine: Any, exc: BaseException) -> bool:
    if getattr(engine, "errored", False):
        return True
    return any(
        cls.__name__ in ("EngineDeadError", "MQEngineDeadError")
        for cls in type(exc).__mro__
    )


class LoopGuardLogitsProcessor:
    """Per-request logits processor that forces EOS when a cyclic suffix repeats."""

    def __init__(self, spec: LoopGuardSpec, *, eos_token_id: int) -> None:
        self._min_period = spec.min_period_tokens
        self._min_repeats = spec.min_consecutive_repeats
        self._eos_token_id = eos_token_id
        self._triggered = False

    @property
    def triggered(self) -> bool:
        return self._triggered

    def _has_cyclic_repeat(self, token_ids: Sequence[int]) -> bool:
        return _has_cyclic_repeat(
            token_ids,
            min_period=self._min_period,
            min_repeats=self._min_repeats,
        )

    def __call__(self, token_ids: Sequence[int], logits: Any) -> Any:
        if not self._triggered and self._has_cyclic_repeat(token_ids):
            self._triggered = True

        if self._triggered:
            fill_fn = getattr(logits, "fill_", None)
            if callable(fill_fn):
                fill_fn(float("-inf"))
                logits[self._eos_token_id] = 0.0
            else:
                for idx in range(len(logits)):
                    logits[idx] = float("-inf")
                logits[self._eos_token_id] = 0.0
        return logits


def make_loop_guard_logits_processor(
    spec: LoopGuardSpec,
    *,
    eos_token_id: int,
) -> LoopGuardLogitsProcessor:
    """Build a per-request repetition loop guard logits processor forcing eos_token_id."""
    return LoopGuardLogitsProcessor(spec, eos_token_id=eos_token_id)


class _MoeKernelLogCapture(logging.Handler):
    """Temporary handler attached to vllm logger during engine init to capture MoE kernel."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.selected_kernel: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if self.selected_kernel is not None:
            return
        try:
            msg = record.getMessage()
        except Exception:
            return
        match = _MOE_KERNEL_RE.search(msg)
        if match is not None:
            self.selected_kernel = match.group(0).strip()


def _build_engine_kwargs(
    *,
    profile: ModelProfile,
    engine: VllmEngineSpec,
    model_path_or_repo: str | None,
    max_model_len: int | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model_path_or_repo or profile.model_repo,
        "dtype": engine.dtype,
        "max_model_len": max_model_len if max_model_len is not None else profile.budget.max_model_len,
        "gpu_memory_utilization": engine.gpu_memory_utilization,
        "tensor_parallel_size": engine.tensor_parallel_size,
        "max_num_seqs": engine.max_num_seqs,
        "max_num_batched_tokens": engine.max_num_batched_tokens,
        "enable_prefix_caching": engine.enable_prefix_caching,
        "enforce_eager": engine.enforce_eager,
        "seed": engine.seed,
    }
    if engine.language_model_only:
        kwargs["language_model_only"] = True
    if engine.kv_cache_dtype != "auto":
        kwargs["kv_cache_dtype"] = engine.kv_cache_dtype
    comp_cfg = engine.compilation_config_dict()
    if comp_cfg is not None:
        kwargs["compilation_config"] = comp_cfg
    if engine.speculative is not None:
        kwargs["speculative_config"] = engine.speculative.to_vllm_dict()
    return kwargs


def _import_vllm_prompt_types() -> tuple[Any, Any]:
    import vllm

    sampling_params_cls = vllm.SamplingParams
    try:
        from vllm.inputs import TokensPrompt as tokens_prompt_cls
    except ImportError:
        tokens_prompt_cls = getattr(vllm, "TokensPrompt")
    return tokens_prompt_cls, sampling_params_cls


def _build_prompt_input(req: EncodedRequest, tokens_prompt_cls: Any) -> Any:
    if isinstance(req.prompt, TokenPrompt):
        return tokens_prompt_cls(prompt_token_ids=list(req.prompt.token_ids))
    if isinstance(req.prompt, ChatPrompt):
        raise TypeError(
            "Offline vLLM backend requires TokenPrompt inputs; configure a TokenPromptEncoder "
            "or select an online chat backend"
        )
    raise TypeError(f"Unsupported prompt type: {type(req.prompt).__name__}")


def _eos_id_for_request(req: EncodedRequest) -> int:
    if req.prompt.stop_token_ids:
        return req.prompt.stop_token_ids[0]
    return int(InklingControlTokens.END_MESSAGE)


def _build_sampling_params_for_window(
    requests: Sequence[EncodedRequest],
    *,
    loop_guard: LoopGuardSpec,
    sampling_params_cls: Any,
    use_logits_processor: bool | None = None,
) -> tuple[Any, list[LoopGuardLogitsProcessor | None]]:
    """Return (uniform_or_list_sampling_params, per_request_loop_guards)."""
    attach_lp = (
        (loop_guard.enabled and not _is_vllm_v1())
        if use_logits_processor is None
        else (loop_guard.enabled and use_logits_processor)
    )
    if attach_lp:
        params_list: list[Any] = []
        guards: list[LoopGuardLogitsProcessor | None] = []
        for req in requests:
            guard = make_loop_guard_logits_processor(
                loop_guard,
                eos_token_id=_eos_id_for_request(req),
            )
            guards.append(guard)
            params_list.append(
                sampling_params_cls(
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                    stop_token_ids=list(req.prompt.stop_token_ids),
                    skip_special_tokens=False,
                    logits_processors=[guard],
                )
            )
        return params_list, guards

    first = requests[0]
    first_key = (first.temperature, first.max_tokens, first.prompt.stop_token_ids)
    all_uniform = all(
        (req.temperature, req.max_tokens, req.prompt.stop_token_ids) == first_key
        for req in requests[1:]
    )
    guards = [None] * len(requests)
    if all_uniform:
        return (
            sampling_params_cls(
                temperature=first.temperature,
                max_tokens=first.max_tokens,
                stop_token_ids=list(first.prompt.stop_token_ids),
                skip_special_tokens=False,
            ),
            guards,
        )

    params_list = [
        sampling_params_cls(
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            stop_token_ids=list(req.prompt.stop_token_ids),
            skip_special_tokens=False,
        )
        for req in requests
    ]
    return params_list, guards


def _output_to_raw_generation(
    req: EncodedRequest,
    output: Any,
    *,
    uses_inkling_envelope: bool,
    loop_guard: LoopGuardLogitsProcessor | None,
    loop_guard_spec: LoopGuardSpec | None = None,
    fallback_latency_ms: float,
) -> RawGeneration:
    completions = getattr(output, "outputs", None)
    if not completions:
        return RawGeneration(
            unique_idx=req.unique_idx,
            raw_text="",
            error="EngineError: vLLM returned empty outputs list",
            stop_reason="error",
            latency_ms=fallback_latency_ms,
            prompt_tokens=req.prompt_token_count,
            completion_tokens=0,
        )

    comp = completions[0]
    raw_text = comp.text if isinstance(comp.text, str) else ""
    if uses_inkling_envelope:
        raw_text = strip_inkling_envelope(raw_text)

    prompt_token_ids = getattr(output, "prompt_token_ids", None)
    prompt_tokens = (
        len(prompt_token_ids) if prompt_token_ids is not None else req.prompt_token_count
    )
    comp_token_ids = getattr(comp, "token_ids", None)
    completion_tokens = len(comp_token_ids) if comp_token_ids is not None else 0

    guard_triggered = bool(loop_guard is not None and loop_guard.triggered)
    if (
        not guard_triggered
        and loop_guard_spec is not None
        and loop_guard_spec.enabled
        and comp_token_ids is not None
    ):
        guard_triggered = _has_cyclic_repeat_with_optional_stop(
            comp_token_ids,
            loop_guard_spec,
            stop_token_ids=req.prompt.stop_token_ids,
        )

    if guard_triggered:
        stop_reason: StopReason = "loop_guard"
    elif getattr(comp, "finish_reason", None) == "length":
        stop_reason = "length"
    else:
        stop_reason = "stop"

    latency_ms = fallback_latency_ms
    metrics = getattr(output, "metrics", None)
    if metrics is not None:
        arrival = getattr(metrics, "arrival_time", None)
        finished = getattr(metrics, "finished_time", None)
        if (
            isinstance(arrival, (int, float))
            and isinstance(finished, (int, float))
            and finished >= arrival
        ):
            latency_ms = (finished - arrival) * 1000.0

    return RawGeneration(
        unique_idx=req.unique_idx,
        raw_text=raw_text,
        error=None,
        stop_reason=stop_reason,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


class OfflineVllmBackend:
    """In-process synchronous vllm.LLM backend using direct TokensPrompt inputs."""

    def __init__(
        self,
        *,
        profile: ModelProfile,
        engine: VllmEngineSpec | None = None,
        model_path_or_repo: str | None = None,
        max_model_len: int | None = None,
    ) -> None:
        self._profile = profile
        self._engine = engine if engine is not None else profile.engine
        self._model_path_or_repo = model_path_or_repo
        self._max_model_len = max_model_len
        self._llm: Any | None = None
        self._monitor: GpuMemoryMonitor | None = None
        self._engine_version: str = "unknown"
        self._model_load_seconds: float = 0.0
        self._selected_moe_kernel: str | None = None
        self._gpu_name: str = "unknown"
        self._peak_gpu_memory_mb: float = 0.0

    def open(self) -> None:
        if self._llm is not None:
            return

        import vllm
        from vllm import LLM

        assert_inkling_vllm_runtime(self._profile.expected_vllm_architecture)
        self._engine_version = str(getattr(vllm, "__version__", "unknown"))

        kwargs = _build_engine_kwargs(
            profile=self._profile,
            engine=self._engine,
            model_path_or_repo=self._model_path_or_repo,
            max_model_len=self._max_model_len,
        )

        self._monitor = GpuMemoryMonitor()
        self._monitor.start()

        vllm_logger = logging.getLogger("vllm")
        log_capture = _MoeKernelLogCapture()
        vllm_logger.addHandler(log_capture)
        t0 = time.perf_counter()
        try:
            self._llm = LLM(**kwargs)
        except BaseException:
            self._monitor.stop()
            self._monitor = None
            raise
        finally:
            vllm_logger.removeHandler(log_capture)

        self._model_load_seconds = time.perf_counter() - t0
        self._selected_moe_kernel = log_capture.selected_kernel
        self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._gpu_name = self._monitor.gpu_name
            self._peak_gpu_memory_mb = self._monitor.peak_memory_mb
            self._monitor = None

        llm = self._llm
        self._llm = None
        if llm is not None:
            llm_engine = getattr(llm, "llm_engine", None)
            engine_core = getattr(llm_engine, "engine_core", None)
            shutdown = getattr(engine_core, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    logger.warning("Offline vLLM engine_core shutdown failed", exc_info=True)
            del llm
            gc.collect()

    def __enter__(self) -> OfflineVllmBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        if self._llm is None:
            raise RuntimeError("OfflineVllmBackend is not open; call open() before generate_windows()")

        tokens_prompt_cls, sampling_params_cls = _import_vllm_prompt_types()
        uses_inkling = self._profile.uses_inkling_envelope

        for batch in windows:
            if not batch.requests:
                yield CompletedWindow(window_seq=batch.window_seq, generations=())
                continue

            prompts = [_build_prompt_input(req, tokens_prompt_cls) for req in batch.requests]
            sampling_params, guards = _build_sampling_params_for_window(
                batch.requests,
                loop_guard=self._engine.loop_guard,
                sampling_params_cls=sampling_params_cls,
            )

            t0 = time.perf_counter()
            outputs = self._llm.generate(prompts, sampling_params, use_tqdm=False)
            window_ms = (time.perf_counter() - t0) * 1000.0
            per_req_ms = window_ms / max(1, len(batch.requests))

            if self._monitor is not None:
                self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

            if len(outputs) != len(batch.requests):
                raise RuntimeError(
                    f"vLLM returned {len(outputs)} outputs for {len(batch.requests)} requests "
                    f"in window {batch.window_seq}"
                )

            gens = tuple(
                _output_to_raw_generation(
                    req,
                    out,
                    uses_inkling_envelope=uses_inkling,
                    loop_guard=guard,
                    loop_guard_spec=self._engine.loop_guard,
                    fallback_latency_ms=per_req_ms,
                )
                for req, out, guard in zip(batch.requests, outputs, guards, strict=True)
            )
            yield CompletedWindow(window_seq=batch.window_seq, generations=gens)

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        if self._monitor is not None:
            self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()
        return EngineMetricsSnapshot(
            backend_kind="offline",
            engine_version=self._engine_version,
            gpu_name=self._gpu_name,
            peak_gpu_memory_mb=self._peak_gpu_memory_mb,
            model_load_seconds=self._model_load_seconds,
            selected_moe_kernel=self._selected_moe_kernel,
        )


_DONE_SENTINEL = object()


class _AsyncRunnerError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class OfflineVllmAsyncBackend:
    """Continuous-streaming in-process backend backed by vLLM V1 AsyncLLM."""

    def __init__(
        self,
        *,
        profile: ModelProfile,
        engine: VllmEngineSpec | None = None,
        model_path_or_repo: str | None = None,
        max_model_len: int | None = None,
        max_in_flight_windows: int = 2,
    ) -> None:
        if max_in_flight_windows <= 0:
            raise ValueError("max_in_flight_windows must be positive")
        self._profile = profile
        self._engine = engine if engine is not None else profile.engine
        self._model_path_or_repo = model_path_or_repo
        self._max_model_len = max_model_len
        self._max_in_flight_windows = max_in_flight_windows
        self._async_llm: Any | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._monitor: GpuMemoryMonitor | None = None
        self._engine_version: str = "unknown"
        self._model_load_seconds: float = 0.0
        self._selected_moe_kernel: str | None = None
        self._gpu_name: str = "unknown"
        self._peak_gpu_memory_mb: float = 0.0

    def _start_loop_thread(self) -> asyncio.AbstractEventLoop:
        loop_ready = threading.Event()
        holder: dict[str, Any] = {"loop": None}

        def _loop_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            holder["loop"] = loop
            loop_ready.set()
            try:
                loop.run_forever()
            finally:
                try:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:
                    logger.warning("Error cleaning up AsyncLLM event loop", exc_info=True)
                finally:
                    loop.close()

        thread = threading.Thread(
            target=_loop_main,
            name="vllm-async-engine-loop",
            daemon=True,
        )
        thread.start()
        loop_ready.wait()
        loop = holder["loop"]
        assert isinstance(loop, asyncio.AbstractEventLoop)
        self._loop = loop
        self._loop_thread = thread
        return loop

    def _stop_loop_thread(self) -> None:
        loop = self._loop
        thread = self._loop_thread
        self._loop = None
        self._loop_thread = None
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=10.0)

    def open(self) -> None:
        if self._async_llm is not None:
            return

        import vllm

        assert_inkling_vllm_runtime(self._profile.expected_vllm_architecture)
        self._engine_version = str(getattr(vllm, "__version__", "unknown"))

        try:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
        except ImportError as exc:
            raise RuntimeError(
                "Installed vLLM build lacks vllm.v1.engine.async_llm.AsyncLLM; "
                "use --backend offline instead"
            ) from exc

        from_engine_args = getattr(AsyncLLM, "from_engine_args", None)
        if not callable(from_engine_args):
            raise RuntimeError(
                "AsyncLLM.from_engine_args is unavailable in this vLLM build; "
                "use --backend offline instead"
            )

        kwargs = _build_engine_kwargs(
            profile=self._profile,
            engine=self._engine,
            model_path_or_repo=self._model_path_or_repo,
            max_model_len=self._max_model_len,
        )

        self._monitor = GpuMemoryMonitor()
        self._monitor.start()

        vllm_logger = logging.getLogger("vllm")
        log_capture = _MoeKernelLogCapture()
        vllm_logger.addHandler(log_capture)
        t0 = time.perf_counter()
        loop = self._start_loop_thread()

        async def _init_engine() -> Any:
            engine_args = AsyncEngineArgs(**kwargs)
            return from_engine_args(engine_args)

        try:
            self._async_llm = asyncio.run_coroutine_threadsafe(_init_engine(), loop).result()
        except BaseException:
            self._monitor.stop()
            self._monitor = None
            self._stop_loop_thread()
            raise
        finally:
            vllm_logger.removeHandler(log_capture)

        self._model_load_seconds = time.perf_counter() - t0
        self._selected_moe_kernel = log_capture.selected_kernel
        self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._gpu_name = self._monitor.gpu_name
            self._peak_gpu_memory_mb = self._monitor.peak_memory_mb
            self._monitor = None

        engine = self._async_llm
        self._async_llm = None
        try:
            if engine is not None:
                shutdown = getattr(engine, "shutdown", None)
                if callable(shutdown):
                    loop = self._loop
                    thread = self._loop_thread

                    async def _shutdown_engine() -> None:
                        res = shutdown()
                        if asyncio.iscoroutine(res):
                            await res

                    if (
                        loop is not None
                        and not loop.is_closed()
                        and thread is not None
                        and thread.is_alive()
                    ):
                        try:
                            asyncio.run_coroutine_threadsafe(
                                _shutdown_engine(), loop
                            ).result(timeout=30.0)
                        except Exception:
                            logger.warning(
                                "AsyncLLM shutdown failed on persistent loop",
                                exc_info=True,
                            )
                    else:
                        try:
                            res = shutdown()
                            if asyncio.iscoroutine(res):
                                asyncio.run(res)
                        except Exception:
                            logger.warning("AsyncLLM shutdown failed", exc_info=True)
                del engine
                gc.collect()
        finally:
            self._stop_loop_thread()

    def __enter__(self) -> OfflineVllmAsyncBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        if self._async_llm is None or self._loop is None or self._loop.is_closed():
            raise RuntimeError(
                "OfflineVllmAsyncBackend is not open; call open() before generate_windows()"
            )

        tokens_prompt_cls, sampling_params_cls = _import_vllm_prompt_types()
        out_q: queue.Queue[Any] = queue.Queue()
        stop_flag = threading.Event()
        task_ready = threading.Event()
        task_holder: dict[str, Any] = {"task": None}
        loop = self._loop

        async def _run_driver() -> None:
            task_holder["task"] = asyncio.current_task()
            task_ready.set()
            try:
                if stop_flag.is_set():
                    return
                await self._drive_async(
                    windows=windows,
                    out_q=out_q,
                    stop_flag=stop_flag,
                    tokens_prompt_cls=tokens_prompt_cls,
                    sampling_params_cls=sampling_params_cls,
                )
            except asyncio.CancelledError:
                if not stop_flag.is_set():
                    out_q.put(_AsyncRunnerError(asyncio.CancelledError()))
            except BaseException as exc:
                if not stop_flag.is_set():
                    out_q.put(_AsyncRunnerError(exc))
            finally:
                out_q.put(_DONE_SENTINEL)

        future = asyncio.run_coroutine_threadsafe(_run_driver(), loop)

        def _on_future_done(_done_fut: Any) -> None:
            if not task_ready.is_set():
                task_ready.set()
                out_q.put(_DONE_SENTINEL)

        future.add_done_callback(_on_future_done)

        try:
            while True:
                item = out_q.get()
                if item is _DONE_SENTINEL:
                    break
                if isinstance(item, _AsyncRunnerError):
                    raise item.exc
                yield item
        finally:
            stop_flag.set()
            task_ready.wait(timeout=5.0)
            root_task = task_holder["task"]
            if not future.done() and not loop.is_closed():
                try:
                    if root_task is not None:
                        loop.call_soon_threadsafe(root_task.cancel)
                    else:
                        future.cancel()
                except RuntimeError:
                    pass
            try:
                future.result(timeout=10.0)
            except BaseException:
                pass

    async def _drive_async(
        self,
        *,
        windows: Iterable[WindowBatch],
        out_q: queue.Queue[Any],
        stop_flag: threading.Event,
        tokens_prompt_cls: Any,
        sampling_params_cls: Any,
    ) -> None:
        assert self._async_llm is not None
        engine = self._async_llm
        uses_inkling = self._profile.uses_inkling_envelope
        window_sem = asyncio.Semaphore(self._max_in_flight_windows)
        req_limit = max(1, int(1.5 * self._engine.max_num_seqs))
        req_sem = asyncio.Semaphore(req_limit)

        root_task = asyncio.current_task()
        expected_seqs: deque[int] = deque()
        ready_by_seq: dict[int, CompletedWindow] = {}
        active_tasks: set[asyncio.Task[None]] = set()
        first_error: BaseException | None = None
        in_dispatch_loop = True

        def _flush_ready() -> None:
            while expected_seqs and expected_seqs[0] in ready_by_seq:
                seq = expected_seqs.popleft()
                out_q.put(ready_by_seq.pop(seq))

        async def _run_one_request(req: EncodedRequest) -> RawGeneration:
            prompt = _build_prompt_input(req, tokens_prompt_cls)
            sp_kwargs: dict[str, Any] = {
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
                "stop_token_ids": list(req.prompt.stop_token_ids),
                "skip_special_tokens": False,
            }
            sampling_params = sampling_params_cls(**sp_kwargs)
            request_id = f"w-{uuid.uuid4().hex}-{req.unique_idx}"

            async with req_sem:
                t0 = time.perf_counter()
                try:
                    final_out: Any = None
                    async for out in engine.generate(
                        prompt=prompt,
                        sampling_params=sampling_params,
                        request_id=request_id,
                    ):
                        final_out = out
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if final_out is None:
                        return RawGeneration(
                            unique_idx=req.unique_idx,
                            raw_text="",
                            error="EngineError: AsyncLLM produced no output",
                            stop_reason="error",
                            latency_ms=elapsed_ms,
                            prompt_tokens=req.prompt_token_count,
                            completion_tokens=0,
                        )
                    return _output_to_raw_generation(
                        req,
                        final_out,
                        uses_inkling_envelope=uses_inkling,
                        loop_guard=None,
                        loop_guard_spec=self._engine.loop_guard,
                        fallback_latency_ms=elapsed_ms,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _is_fatal_engine_error(engine, exc):
                        raise
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return RawGeneration(
                        unique_idx=req.unique_idx,
                        raw_text="",
                        error=f"EngineError: {type(exc).__name__}: {exc}",
                        stop_reason="error",
                        latency_ms=elapsed_ms,
                        prompt_tokens=req.prompt_token_count,
                        completion_tokens=0,
                    )

        async def _run_window(batch: WindowBatch) -> None:
            nonlocal first_error
            try:
                if not batch.requests:
                    completed = CompletedWindow(window_seq=batch.window_seq, generations=())
                else:
                    req_tasks = [
                        asyncio.create_task(_run_one_request(req)) for req in batch.requests
                    ]
                    try:
                        gens = await asyncio.gather(*req_tasks)
                    except BaseException:
                        for rt in req_tasks:
                            if not rt.done():
                                rt.cancel()
                        await asyncio.gather(*req_tasks, return_exceptions=True)
                        raise
                    completed = CompletedWindow(
                        window_seq=batch.window_seq,
                        generations=tuple(gens),
                    )
                if self._monitor is not None:
                    self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()
                ready_by_seq[batch.window_seq] = completed
                if not stop_flag.is_set():
                    _flush_ready()
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and first_error is None:
                    first_error = exc
                    current = asyncio.current_task()
                    for other in list(active_tasks):
                        if other is not current:
                            other.cancel()
                    if in_dispatch_loop and root_task is not None and not root_task.done():
                        root_task.cancel()
                raise
            finally:
                window_sem.release()

        window_iter = iter(windows)

        def _next_batch() -> WindowBatch | None:
            try:
                return next(window_iter)
            except StopIteration:
                return None

        try:
            while not stop_flag.is_set() and first_error is None:
                await window_sem.acquire()
                if stop_flag.is_set() or first_error is not None:
                    window_sem.release()
                    break
                batch = await asyncio.to_thread(_next_batch)
                if batch is None:
                    window_sem.release()
                    break
                if stop_flag.is_set() or first_error is not None:
                    window_sem.release()
                    break
                expected_seqs.append(batch.window_seq)
                task = asyncio.create_task(_run_window(batch))
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)
        except asyncio.CancelledError:
            if not stop_flag.is_set() and first_error is None:
                raise
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        finally:
            in_dispatch_loop = False
            if active_tasks and (stop_flag.is_set() or first_error is not None):
                for task in list(active_tasks):
                    task.cancel()

        if active_tasks:
            pending_tasks = list(active_tasks)
            try:
                results = await asyncio.gather(*pending_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                for task in pending_tasks:
                    task.cancel()
                results = await asyncio.gather(*pending_tasks, return_exceptions=True)
                if not stop_flag.is_set() and first_error is None:
                    raise
            for res in results:
                if (
                    isinstance(res, BaseException)
                    and not isinstance(res, asyncio.CancelledError)
                    and first_error is None
                ):
                    first_error = res

        if not stop_flag.is_set():
            _flush_ready()
        if first_error is not None and not stop_flag.is_set():
            raise first_error

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        if self._monitor is not None:
            self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()
        return EngineMetricsSnapshot(
            backend_kind="offline-async",
            engine_version=self._engine_version,
            gpu_name=self._gpu_name,
            peak_gpu_memory_mb=self._peak_gpu_memory_mb,
            model_load_seconds=self._model_load_seconds,
            selected_moe_kernel=self._selected_moe_kernel,
        )
