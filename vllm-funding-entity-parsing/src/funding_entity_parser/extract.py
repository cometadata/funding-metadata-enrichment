"""Async extraction client over vLLM's OpenAI-compatible /v1/chat/completions API."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any, Mapping

import httpx

from .codecs import PromptTemplateKind
from .models import StatementExtraction, parse_funders_json
from .profiles import DEFAULT_PROFILE, get_profile
from .prompt import build_messages
from .tokenization import strip_inkling_envelope

logger = logging.getLogger(__name__)

_RETRYABLE_STATUSES = frozenset((408, 425, 429, 500, 502, 503, 504))


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUSES
    return isinstance(exc, httpx.TransportError)


def _backoff_seconds(
    attempt: int,
    *,
    initial_delay: float = 0.5,
    max_delay: float = 30.0,
    jitter: float = 0.5,
) -> float:
    base = min(max_delay, initial_delay * (2 ** max(0, attempt - 1)))
    return base + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)


async def _post_chat_completions(
    client: httpx.AsyncClient,
    *,
    served_name: str,
    statement: str,
    temperature: float,
    max_tokens: int,
    request_timeout: float,
    chat_template_kwargs: Mapping[str, object] | None = None,
    prompt_template: PromptTemplateKind = "stock_137",
) -> httpx.Response:
    body: dict[str, Any] = {
        "model": served_name,
        "messages": build_messages(statement, prompt_template=prompt_template),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if chat_template_kwargs:
        body["chat_template_kwargs"] = dict(chat_template_kwargs)
    resp = await client.post(
        "/v1/chat/completions",
        json=body,
        timeout=request_timeout,
    )
    resp.raise_for_status()
    return resp


def _parse_chat_response(
    resp: httpx.Response,
    *,
    t0: float,
    strip_inkling: bool = False,
) -> StatementExtraction:
    latency_ms = (time.perf_counter() - t0) * 1000.0
    try:
        data = resp.json()
    except ValueError as exc:
        return StatementExtraction(
            funders=None,
            raw="",
            error=f"HTTPError: InvalidJSON: {exc}",
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
        )

    if not isinstance(data, dict):
        return StatementExtraction(
            funders=None,
            raw="",
            error="HTTPError: InvalidResponse: expected JSON object",
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
        )

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return StatementExtraction(
            funders=None,
            raw="",
            error="HTTPError: InvalidResponse: missing choices[0]",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    message = choices[0].get("message")
    if not isinstance(message, dict):
        return StatementExtraction(
            funders=None,
            raw="",
            error="HTTPError: InvalidResponse: missing message object",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    content = message.get("content")
    if content is None:
        return StatementExtraction(
            funders=None,
            raw="",
            error="ParseError: null message content",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    raw = content if isinstance(content, str) else str(content)
    if strip_inkling:
        raw = strip_inkling_envelope(raw)

    funders, parse_error = parse_funders_json(raw)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return StatementExtraction(
        funders=funders,
        raw=raw,
        error=parse_error,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


async def extract_one(
    client: httpx.AsyncClient,
    *,
    statement: str,
    served_name: str = DEFAULT_PROFILE,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    request_timeout: float = 60.0,
    max_retries: int = 3,
    max_input_chars: int | None = None,
    chat_template_kwargs: Mapping[str, object] | None = None,
    prompt_template: PromptTemplateKind = "stock_137",
) -> StatementExtraction:
    """Send one chat-completion for one statement and return a StatementExtraction.

    Retries transient HTTP errors with exponential backoff and jitter. After
    max_retries are exhausted, records the HTTP error in StatementExtraction.error
    and returns instead of raising, so callers can persist partial results.
    """
    t0 = time.perf_counter()

    if max_input_chars is not None and len(statement) > max_input_chars:
        return StatementExtraction(
            funders=None,
            raw="",
            error=f"InputTooLong: {len(statement)} chars > {max_input_chars}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            completion_tokens=0,
        )

    attempts = max(1, max_retries)
    for attempt in range(1, attempts + 1):
        try:
            resp = await _post_chat_completions(
                client,
                served_name=served_name,
                statement=statement,
                temperature=temperature,
                max_tokens=max_tokens,
                request_timeout=request_timeout,
                chat_template_kwargs=chat_template_kwargs,
                prompt_template=prompt_template,
            )
            return _parse_chat_response(resp, t0=t0, strip_inkling=True)
        except Exception as exc:
            if attempt < attempts and _is_retryable(exc):
                await asyncio.sleep(_backoff_seconds(attempt))
                continue
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return StatementExtraction(
                funders=None,
                raw="",
                error=f"HTTPError: {type(exc).__name__}: {exc}",
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
            )

    raise AssertionError("unreachable")


async def extract_statements(
    statements: list[str],
    *,
    vllm_url: str,
    served_name: str | None = None,
    concurrency: int = 256,
    max_retries: int = 3,
    request_timeout: float = 60.0,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_input_chars: int | None = None,
    profile: str | None = DEFAULT_PROFILE,
    chat_template_kwargs: Mapping[str, object] | None = None,
    prompt_template: PromptTemplateKind = "stock_137",
) -> list[StatementExtraction]:
    """Run extraction over statements using a fixed worker pool with bounded concurrency.

    Returns a list of StatementExtraction in the exact order of statements.
    Releases concurrency slots before retry backoff sleeps so transient errors
    never stall healthy requests.
    """
    if not statements:
        return []
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")

    strip_inkling = True
    if profile is not None:
        prof = get_profile(profile)
        resolved_served_name = served_name if served_name is not None else prof.served_name
        resolved_kwargs: Mapping[str, object] | None = (
            dict(chat_template_kwargs)
            if chat_template_kwargs is not None
            else (prof.chat_template_kwargs_dict() or None)
        )
        strip_inkling = prof.uses_inkling_envelope
    else:
        resolved_served_name = served_name if served_name is not None else DEFAULT_PROFILE
        resolved_kwargs = dict(chat_template_kwargs) if chat_template_kwargs is not None else None

    results: list[StatementExtraction | None] = [None] * len(statements)
    work_q: asyncio.Queue[tuple[int, str, int, float] | None] = asyncio.Queue()
    pending = 0

    for idx, stmt in enumerate(statements):
        if max_input_chars is not None and len(stmt) > max_input_chars:
            results[idx] = StatementExtraction(
                funders=None,
                raw="",
                error=f"InputTooLong: {len(stmt)} chars > {max_input_chars}",
                latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
            )
            continue
        work_q.put_nowait((idx, stmt, 1, time.perf_counter()))
        pending += 1

    if pending == 0:
        return [r for r in results if r is not None]

    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )
    sem = asyncio.Semaphore(concurrency)
    n_workers = min(concurrency, pending)
    attempts = max(1, max_retries)
    loop = asyncio.get_running_loop()
    timers: set[asyncio.TimerHandle] = set()

    def _finish_one() -> None:
        nonlocal pending
        pending -= 1
        if pending == 0:
            for _ in range(n_workers):
                work_q.put_nowait(None)

    def _schedule_retry(
        idx: int,
        stmt: str,
        next_attempt: int,
        t0: float,
        delay: float,
    ) -> None:
        handle_box: list[asyncio.TimerHandle] = []

        def _requeue() -> None:
            if handle_box:
                timers.discard(handle_box[0])
            work_q.put_nowait((idx, stmt, next_attempt, t0))

        handle = loop.call_later(delay, _requeue)
        handle_box.append(handle)
        timers.add(handle)

    async with httpx.AsyncClient(base_url=vllm_url, limits=limits) as client:
        async def _worker() -> None:
            while True:
                entry = await work_q.get()
                if entry is None:
                    return
                idx, stmt, attempt, t0 = entry
                try:
                    async with sem:
                        resp = await _post_chat_completions(
                            client,
                            served_name=resolved_served_name,
                            statement=stmt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            request_timeout=request_timeout,
                            chat_template_kwargs=resolved_kwargs,
                            prompt_template=prompt_template,
                        )
                    results[idx] = _parse_chat_response(
                        resp,
                        t0=t0,
                        strip_inkling=strip_inkling,
                    )
                    _finish_one()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if attempt < attempts and _is_retryable(exc):
                        _schedule_retry(
                            idx,
                            stmt,
                            attempt + 1,
                            t0,
                            _backoff_seconds(attempt),
                        )
                    else:
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        results[idx] = StatementExtraction(
                            funders=None,
                            raw="",
                            error=f"HTTPError: {type(exc).__name__}: {exc}",
                            latency_ms=latency_ms,
                            prompt_tokens=0,
                            completion_tokens=0,
                        )
                        _finish_one()

        try:
            await asyncio.gather(*(_worker() for _ in range(n_workers)))
        finally:
            for handle in list(timers):
                handle.cancel()
            timers.clear()

    return [r for r in results]  # type: ignore[return-value]
