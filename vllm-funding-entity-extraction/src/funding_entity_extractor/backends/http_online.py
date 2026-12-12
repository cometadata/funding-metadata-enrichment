"""Online HTTP backends for batched /v1/completions and /v1/chat/completions."""

from __future__ import annotations

import asyncio
from collections import deque
import queue
import random
import threading
import time
from typing import Any, Callable, Coroutine, Iterable, Iterator, Sequence, TypeVar

import httpx

from ..codecs import VALID_PROMPT_TEMPLATES, PromptTemplateKind
from ..models import ChatPrompt, EncodedRequest, RawGeneration, StopReason, TokenPrompt
from ..planner import WindowBatch
from ..profiles import ModelProfile
from ..prompt import build_messages
from ..tokenization import TokenPromptEncoder, strip_inkling_envelope
from . import CompletedWindow, EngineMetricsSnapshot

_RETRYABLE_STATUSES = frozenset((408, 425, 429, 500, 502, 503, 504))
_DONE_SENTINEL = object()
_T = TypeVar("_T")


class _RunnerError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUSES
    return isinstance(exc, httpx.TransportError)


def pack_ljf_micro_batches(
    requests: Sequence[EncodedRequest],
    *,
    micro_batch_size: int,
    long_context_batch_size: int = 4,
) -> list[list[EncodedRequest]]:
    """Group adjacent LJF-sorted requests into compatible /v1/completions micro-batches.

    Never mixes is_long_context=True with is_long_context=False and never mixes
    distinct (temperature, stop_token_ids, max_tokens) inside one micro-batch.
    """
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    if long_context_batch_size <= 0:
        raise ValueError("long_context_batch_size must be positive")
    if not requests:
        return []

    chunks: list[list[EncodedRequest]] = []
    current: list[EncodedRequest] = []
    current_key: tuple[bool, float, tuple[int, ...], int] | None = None
    current_cap = micro_batch_size

    for req in requests:
        key = (
            req.is_long_context,
            req.temperature,
            req.prompt.stop_token_ids,
            req.max_tokens,
        )
        cap = long_context_batch_size if req.is_long_context else micro_batch_size
        if current and (key != current_key or len(current) >= current_cap):
            chunks.append(current)
            current = []
        current.append(req)
        current_key = key
        current_cap = cap

    if current:
        chunks.append(current)
    return chunks


def _compute_backoff_delay(
    attempt: int,
    *,
    initial_delay: float,
    max_delay: float,
    jitter: float,
) -> float:
    base = min(max_delay, initial_delay * (2 ** max(0, attempt - 1)))
    if jitter > 0:
        return base + random.uniform(0.0, jitter)
    return base


async def _run_fixed_pool_with_backoff(
    items: Sequence[_T],
    *,
    worker_count: int,
    max_retries: int,
    retry_initial_delay: float,
    retry_max_delay: float,
    retry_jitter: float,
    attempt_fn: Callable[[int, _T, int], Coroutine[Any, Any, None]],
    on_final_error: Callable[[int, _T, BaseException, float], None],
) -> None:
    """Execute items on a fixed worker pool, releasing slots before retry backoff sleeps.

    Each retryable failure schedules re-enqueue via loop.call_later so the worker
    immediately serves other queued items and never holds a semaphore while sleeping.
    """
    total = len(items)
    if total == 0:
        return

    loop = asyncio.get_running_loop()
    work_q: asyncio.Queue[tuple[int, _T, int, float] | None] = asyncio.Queue()
    for idx, item in enumerate(items):
        work_q.put_nowait((idx, item, 1, time.perf_counter()))

    n_workers = min(max(1, worker_count), total)
    remaining = total
    timers: set[asyncio.TimerHandle] = set()

    def _finish_one() -> None:
        nonlocal remaining
        remaining -= 1
        if remaining == 0:
            for _ in range(n_workers):
                work_q.put_nowait(None)

    def _schedule_retry(
        idx: int,
        item: _T,
        next_attempt: int,
        t0: float,
        delay: float,
    ) -> None:
        handle_box: list[asyncio.TimerHandle] = []

        def _requeue() -> None:
            if handle_box:
                timers.discard(handle_box[0])
            work_q.put_nowait((idx, item, next_attempt, t0))

        handle = loop.call_later(delay, _requeue)
        handle_box.append(handle)
        timers.add(handle)

    async def _worker() -> None:
        while True:
            entry = await work_q.get()
            if entry is None:
                return
            idx, item, attempt, t0 = entry
            try:
                await attempt_fn(idx, item, attempt)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if attempt < max_retries and _is_retryable_http_error(exc):
                    delay = _compute_backoff_delay(
                        attempt,
                        initial_delay=retry_initial_delay,
                        max_delay=retry_max_delay,
                        jitter=retry_jitter,
                    )
                    _schedule_retry(idx, item, attempt + 1, t0, delay)
                else:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    on_final_error(idx, item, exc, elapsed_ms)
                    _finish_one()
            else:
                _finish_one()

    try:
        await asyncio.gather(*(_worker() for _ in range(n_workers)))
    finally:
        for handle in list(timers):
            handle.cancel()
        timers.clear()


def _stream_async_windows(
    windows: Iterable[WindowBatch],
    *,
    max_in_flight_windows: int,
    client_factory: Callable[[], httpx.AsyncClient],
    run_window_fn: Callable[[httpx.AsyncClient, WindowBatch], Coroutine[Any, Any, CompletedWindow]],
) -> Iterator[CompletedWindow]:
    """Run an async window driver on a dedicated thread and yield strictly in window_seq order."""
    out_q: queue.Queue[Any] = queue.Queue()
    stop_flag = threading.Event()
    ready_event = threading.Event()
    state_lock = threading.Lock()
    loop_state: dict[str, Any] = {"loop": None, "root_task": None, "finished": False}

    async def _drive() -> None:
        loop = asyncio.get_running_loop()
        root_task = asyncio.current_task()
        with state_lock:
            loop_state["loop"] = loop
            loop_state["root_task"] = root_task
        ready_event.set()
        if stop_flag.is_set():
            return

        window_sem = asyncio.Semaphore(max_in_flight_windows)
        expected_seqs: deque[int] = deque()
        ready_by_seq: dict[int, CompletedWindow] = {}
        active_tasks: set[asyncio.Task[None]] = set()
        first_error: BaseException | None = None
        in_dispatch_loop = True

        def _flush_ready() -> None:
            while expected_seqs and expected_seqs[0] in ready_by_seq:
                seq = expected_seqs.popleft()
                out_q.put(ready_by_seq.pop(seq))

        window_iter = iter(windows)

        def _next_batch() -> WindowBatch | None:
            try:
                return next(window_iter)
            except StopIteration:
                return None

        async with client_factory() as client:
            async def _exec_window(batch: WindowBatch) -> None:
                nonlocal first_error
                try:
                    completed = await run_window_fn(client, batch)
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
                    task = asyncio.create_task(_exec_window(batch))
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

    def _thread_entry() -> None:
        try:
            asyncio.run(_drive())
        except BaseException as exc:
            if not stop_flag.is_set():
                out_q.put(_RunnerError(exc))
        finally:
            with state_lock:
                loop_state["finished"] = True
            ready_event.set()
            out_q.put(_DONE_SENTINEL)

    runner = threading.Thread(
        target=_thread_entry,
        name="http-online-window-driver",
        daemon=True,
    )
    runner.start()
    try:
        while True:
            item = out_q.get()
            if item is _DONE_SENTINEL:
                break
            if isinstance(item, _RunnerError):
                raise item.exc
            yield item
    finally:
        stop_flag.set()
        ready_event.wait(timeout=5.0)
        with state_lock:
            loop = loop_state["loop"]
            root_task = loop_state["root_task"]
            finished = loop_state["finished"]
        if not finished and loop is not None and root_task is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(root_task.cancel)
            except RuntimeError:
                pass
        runner.join(timeout=10.0)


def _extract_choice_completion_tokens(
    choice: dict[str, Any],
    *,
    single_usage_completion_tokens: int | None,
) -> int | None:
    token_ids = choice.get("token_ids")
    if isinstance(token_ids, list):
        return len(token_ids)
    logprobs = choice.get("logprobs")
    if isinstance(logprobs, dict):
        tokens = logprobs.get("tokens")
        if isinstance(tokens, list):
            return len(tokens)
    if single_usage_completion_tokens is not None:
        return single_usage_completion_tokens
    return None


class OnlineCompletionsBackend:
    """High-throughput HTTP backend posting micro-batched token IDs to /v1/completions."""

    def __init__(
        self,
        *,
        vllm_url: str,
        served_name: str,
        profile: ModelProfile,
        token_encoder: TokenPromptEncoder | None = None,
        concurrency: int = 256,
        micro_batch_size: int = 24,
        long_context_batch_size: int = 4,
        long_context_concurrency: int = 32,
        request_timeout: float = 300.0,
        max_retries: int = 3,
        max_in_flight_windows: int = 2,
        retry_initial_delay: float = 0.5,
        retry_max_delay: float = 30.0,
        retry_jitter: float = 0.5,
    ) -> None:
        if concurrency <= 0 or micro_batch_size <= 0 or long_context_batch_size <= 0:
            raise ValueError("concurrency and batch sizes must be positive")
        if long_context_concurrency <= 0 or max_retries <= 0 or max_in_flight_windows <= 0:
            raise ValueError("concurrency, retries, and window limits must be positive")
        self._vllm_url = vllm_url
        self._served_name = served_name
        self._profile = profile
        self._token_encoder = token_encoder
        self._concurrency = concurrency
        self._micro_batch_size = micro_batch_size
        self._long_context_batch_size = long_context_batch_size
        self._long_context_concurrency = min(long_context_concurrency, concurrency)
        self._request_timeout = request_timeout
        self._max_retries = max_retries
        self._max_in_flight_windows = max_in_flight_windows
        self._retry_initial_delay = retry_initial_delay
        self._retry_max_delay = retry_max_delay
        self._retry_jitter = retry_jitter

    def open(self) -> None:
        return

    def close(self) -> None:
        return

    def __enter__(self) -> OnlineCompletionsBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        limits = httpx.Limits(
            max_connections=self._concurrency,
            max_keepalive_connections=self._concurrency,
        )

        def _client_factory() -> httpx.AsyncClient:
            return httpx.AsyncClient(base_url=self._vllm_url, limits=limits)

        general_sem: asyncio.Semaphore | None = None
        long_ctx_sem: asyncio.Semaphore | None = None

        async def _run_window_shared(
            client: httpx.AsyncClient,
            batch: WindowBatch,
        ) -> CompletedWindow:
            nonlocal general_sem, long_ctx_sem
            if general_sem is None:
                general_sem = asyncio.Semaphore(self._concurrency)
                long_ctx_sem = asyncio.Semaphore(self._long_context_concurrency)
            assert long_ctx_sem is not None
            return await self._run_window(
                client,
                batch,
                general_sem=general_sem,
                long_ctx_sem=long_ctx_sem,
            )

        return _stream_async_windows(
            windows,
            max_in_flight_windows=self._max_in_flight_windows,
            client_factory=_client_factory,
            run_window_fn=_run_window_shared,
        )

    async def _run_window(
        self,
        client: httpx.AsyncClient,
        batch: WindowBatch,
        *,
        general_sem: asyncio.Semaphore | None = None,
        long_ctx_sem: asyncio.Semaphore | None = None,
    ) -> CompletedWindow:
        if not batch.requests:
            return CompletedWindow(window_seq=batch.window_seq, generations=())

        for req in batch.requests:
            if not isinstance(req.prompt, TokenPrompt):
                raise TypeError(
                    "OnlineCompletionsBackend requires TokenPrompt requests, "
                    f"got {type(req.prompt).__name__}"
                )

        chunks = pack_ljf_micro_batches(
            batch.requests,
            micro_batch_size=self._micro_batch_size,
            long_context_batch_size=self._long_context_batch_size,
        )
        results_by_uid: dict[int, RawGeneration] = {}
        active_general_sem = (
            general_sem if general_sem is not None else asyncio.Semaphore(self._concurrency)
        )
        active_long_ctx_sem = (
            long_ctx_sem
            if long_ctx_sem is not None
            else asyncio.Semaphore(self._long_context_concurrency)
        )
        uses_inkling = self._profile.uses_inkling_envelope

        def _record_chunk_error(
            _chunk_idx: int,
            chunk: list[EncodedRequest],
            exc: BaseException,
            elapsed_ms: float,
        ) -> None:
            per_req_ms = elapsed_ms / max(1, len(chunk))
            err_str = f"HTTPError: {type(exc).__name__}: {exc}"
            for req in chunk:
                results_by_uid[req.unique_idx] = RawGeneration(
                    unique_idx=req.unique_idx,
                    raw_text="",
                    error=err_str,
                    stop_reason="error",
                    latency_ms=per_req_ms,
                    prompt_tokens=req.prompt_token_count,
                    completion_tokens=0,
                )

        async def _attempt_chunk(
            _chunk_idx: int,
            chunk: list[EncodedRequest],
            _attempt: int,
        ) -> None:
            prompts_ids = [
                list(req.prompt.token_ids)
                for req in chunk
                if isinstance(req.prompt, TokenPrompt)
            ]
            body: dict[str, Any] = {
                "model": self._served_name,
                "prompt": prompts_ids,
                "temperature": chunk[0].temperature,
                "max_tokens": min(req.max_tokens for req in chunk),
                "skip_special_tokens": False,
                "return_token_ids": True,
            }
            stop_ids = chunk[0].prompt.stop_token_ids
            if stop_ids:
                body["stop_token_ids"] = list(stop_ids)

            t0 = time.perf_counter()
            if chunk[0].is_long_context:
                async with active_long_ctx_sem:
                    async with active_general_sem:
                        resp = await client.post(
                            "/v1/completions",
                            json=body,
                            timeout=self._request_timeout,
                        )
                        resp.raise_for_status()
            else:
                async with active_general_sem:
                    resp = await client.post(
                        "/v1/completions",
                        json=body,
                        timeout=self._request_timeout,
                    )
                    resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_req_ms = elapsed_ms / max(1, len(chunk))

            try:
                data = resp.json()
            except ValueError as exc:
                _record_chunk_error(_chunk_idx, chunk, exc, elapsed_ms)
                return

            if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
                _record_chunk_error(
                    _chunk_idx,
                    chunk,
                    ValueError("malformed /v1/completions response: missing choices list"),
                    elapsed_ms,
                )
                return

            choices_by_index: dict[int, dict[str, Any]] = {}
            for pos, choice in enumerate(data["choices"]):
                if not isinstance(choice, dict):
                    continue
                idx_val = choice.get("index", pos)
                if isinstance(idx_val, int):
                    choices_by_index[idx_val] = choice

            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            single_comp_tokens: int | None = None
            if len(chunk) == 1 and isinstance(usage.get("completion_tokens"), int):
                single_comp_tokens = int(usage["completion_tokens"])

            pending_count_indices: list[int] = []
            pending_count_texts: list[str] = []
            staged: list[tuple[EncodedRequest, str, str | None, StopReason, int | None]] = []

            for local_idx, req in enumerate(chunk):
                choice = choices_by_index.get(local_idx)
                if choice is None:
                    staged.append(
                        (
                            req,
                            "",
                            f"HTTPError: missing choice index {local_idx} in /v1/completions response",
                            "error",
                            0,
                        )
                    )
                    continue

                raw_choice_text = choice.get("text")
                if raw_choice_text is None or not isinstance(raw_choice_text, str):
                    staged.append(
                        (
                            req,
                            "",
                            "HTTPError: null or non-string text in /v1/completions choice",
                            "error",
                            0,
                        )
                    )
                    continue

                clean_text = strip_inkling_envelope(raw_choice_text) if uses_inkling else raw_choice_text
                stop_reason: StopReason = (
                    "length" if choice.get("finish_reason") == "length" else "stop"
                )
                comp_toks = _extract_choice_completion_tokens(
                    choice,
                    single_usage_completion_tokens=single_comp_tokens,
                )
                if comp_toks is None:
                    pending_count_indices.append(len(staged))
                    pending_count_texts.append(clean_text)
                staged.append((req, clean_text, None, stop_reason, comp_toks))

            if pending_count_texts:
                if self._token_encoder is not None:
                    counted = self._token_encoder.count_output_tokens(pending_count_texts)
                else:
                    counted = [0] * len(pending_count_texts)
                for staged_idx, tok_count in zip(pending_count_indices, counted, strict=True):
                    req, clean_text, err, stop_reason, _ = staged[staged_idx]
                    staged[staged_idx] = (req, clean_text, err, stop_reason, int(tok_count))

            for req, clean_text, err, stop_reason, comp_toks in staged:
                results_by_uid[req.unique_idx] = RawGeneration(
                    unique_idx=req.unique_idx,
                    raw_text=clean_text,
                    error=err,
                    stop_reason=stop_reason,
                    latency_ms=per_req_ms,
                    prompt_tokens=req.prompt_token_count,
                    completion_tokens=int(comp_toks or 0),
                )

        await _run_fixed_pool_with_backoff(
            chunks,
            worker_count=self._concurrency,
            max_retries=self._max_retries,
            retry_initial_delay=self._retry_initial_delay,
            retry_max_delay=self._retry_max_delay,
            retry_jitter=self._retry_jitter,
            attempt_fn=_attempt_chunk,
            on_final_error=_record_chunk_error,
        )

        ordered = tuple(results_by_uid[req.unique_idx] for req in batch.requests)
        return CompletedWindow(window_seq=batch.window_seq, generations=ordered)

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        return EngineMetricsSnapshot(
            backend_kind="completions",
            engine_version=f"httpx-{httpx.__version__}",
            gpu_name="remote",
            peak_gpu_memory_mb=0.0,
            model_load_seconds=0.0,
        )


class OnlineChatBackend:
    """OpenAI-compatible /v1/chat/completions backend with bounded pool and null-content guards."""

    def __init__(
        self,
        *,
        vllm_url: str,
        served_name: str,
        profile: ModelProfile,
        concurrency: int = 256,
        request_timeout: float = 300.0,
        max_retries: int = 3,
        max_in_flight_windows: int = 2,
        retry_initial_delay: float = 0.5,
        retry_max_delay: float = 30.0,
        retry_jitter: float = 0.5,
        prompt_template: PromptTemplateKind = "stock_137",
    ) -> None:
        if concurrency <= 0 or max_retries <= 0 or max_in_flight_windows <= 0:
            raise ValueError("concurrency, retries, and window limits must be positive")
        if prompt_template not in VALID_PROMPT_TEMPLATES:
            raise ValueError(f"Unsupported prompt_template {prompt_template!r}")
        self._vllm_url = vllm_url
        self._served_name = served_name
        self._profile = profile
        self._concurrency = concurrency
        self._request_timeout = request_timeout
        self._max_retries = max_retries
        self._max_in_flight_windows = max_in_flight_windows
        self._retry_initial_delay = retry_initial_delay
        self._retry_max_delay = retry_max_delay
        self._retry_jitter = retry_jitter
        self._prompt_template: PromptTemplateKind = prompt_template

    def open(self) -> None:
        return

    def close(self) -> None:
        return

    def __enter__(self) -> OnlineChatBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        limits = httpx.Limits(
            max_connections=self._concurrency,
            max_keepalive_connections=self._concurrency,
        )

        def _client_factory() -> httpx.AsyncClient:
            return httpx.AsyncClient(base_url=self._vllm_url, limits=limits)

        shared_sem: asyncio.Semaphore | None = None

        async def _run_window_shared(
            client: httpx.AsyncClient,
            batch: WindowBatch,
        ) -> CompletedWindow:
            nonlocal shared_sem
            if shared_sem is None:
                shared_sem = asyncio.Semaphore(self._concurrency)
            return await self._run_window(client, batch, sem=shared_sem)

        return _stream_async_windows(
            windows,
            max_in_flight_windows=self._max_in_flight_windows,
            client_factory=_client_factory,
            run_window_fn=_run_window_shared,
        )

    async def _run_window(
        self,
        client: httpx.AsyncClient,
        batch: WindowBatch,
        *,
        sem: asyncio.Semaphore | None = None,
    ) -> CompletedWindow:
        if not batch.requests:
            return CompletedWindow(window_seq=batch.window_seq, generations=())

        results_by_uid: dict[int, RawGeneration] = {}
        active_sem = sem if sem is not None else asyncio.Semaphore(self._concurrency)
        uses_inkling = self._profile.uses_inkling_envelope
        default_template_kwargs = self._profile.chat_template_kwargs_dict()

        def _record_error(
            _idx: int,
            req: EncodedRequest,
            exc: BaseException,
            elapsed_ms: float,
        ) -> None:
            results_by_uid[req.unique_idx] = RawGeneration(
                unique_idx=req.unique_idx,
                raw_text="",
                error=f"HTTPError: {type(exc).__name__}: {exc}",
                stop_reason="error",
                latency_ms=elapsed_ms,
                prompt_tokens=0,
                completion_tokens=0,
            )

        async def _attempt_req(
            _idx: int,
            req: EncodedRequest,
            _attempt: int,
        ) -> None:
            if isinstance(req.prompt, ChatPrompt):
                messages = list(req.prompt.messages)
                template_kwargs = req.prompt.chat_template_kwargs_dict() or default_template_kwargs
            else:
                messages = build_messages(req.statement, prompt_template=self._prompt_template)
                template_kwargs = default_template_kwargs

            body: dict[str, Any] = {
                "model": self._served_name,
                "messages": messages,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if template_kwargs:
                body["chat_template_kwargs"] = dict(template_kwargs)

            t0 = time.perf_counter()
            async with active_sem:
                resp = await client.post(
                    "/v1/chat/completions",
                    json=body,
                    timeout=self._request_timeout,
                )
                resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            try:
                data = resp.json()
            except ValueError as exc:
                _record_error(_idx, req, exc, elapsed_ms)
                return

            if not isinstance(data, dict):
                _record_error(
                    _idx,
                    req,
                    ValueError("malformed /v1/chat/completions response: expected JSON object"),
                    elapsed_ms,
                )
                return

            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)

            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                results_by_uid[req.unique_idx] = RawGeneration(
                    unique_idx=req.unique_idx,
                    raw_text="",
                    error="HTTPError: malformed /v1/chat/completions response: missing choices[0]",
                    stop_reason="error",
                    latency_ms=elapsed_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                return

            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, dict):
                results_by_uid[req.unique_idx] = RawGeneration(
                    unique_idx=req.unique_idx,
                    raw_text="",
                    error="HTTPError: malformed /v1/chat/completions response: missing message object",
                    stop_reason="error",
                    latency_ms=elapsed_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                return

            content = message.get("content")
            if content is None:
                results_by_uid[req.unique_idx] = RawGeneration(
                    unique_idx=req.unique_idx,
                    raw_text="",
                    error="HTTPError: null message content in /v1/chat/completions response",
                    stop_reason="error",
                    latency_ms=elapsed_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                return

            raw_text = content if isinstance(content, str) else str(content)
            if uses_inkling:
                raw_text = strip_inkling_envelope(raw_text)
            stop_reason: StopReason = (
                "length" if choice.get("finish_reason") == "length" else "stop"
            )
            results_by_uid[req.unique_idx] = RawGeneration(
                unique_idx=req.unique_idx,
                raw_text=raw_text,
                error=None,
                stop_reason=stop_reason,
                latency_ms=elapsed_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        await _run_fixed_pool_with_backoff(
            batch.requests,
            worker_count=self._concurrency,
            max_retries=self._max_retries,
            retry_initial_delay=self._retry_initial_delay,
            retry_max_delay=self._retry_max_delay,
            retry_jitter=self._retry_jitter,
            attempt_fn=_attempt_req,
            on_final_error=_record_error,
        )

        ordered = tuple(results_by_uid[req.unique_idx] for req in batch.requests)
        return CompletedWindow(window_seq=batch.window_seq, generations=ordered)

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        return EngineMetricsSnapshot(
            backend_kind="chat",
            engine_version=f"httpx-{httpx.__version__}",
            gpu_name="remote",
            peak_gpu_memory_mb=0.0,
            model_load_seconds=0.0,
        )
