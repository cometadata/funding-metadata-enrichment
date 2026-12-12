from __future__ import annotations

import asyncio
import json
import sys
import time
import types
from typing import Any, Sequence

import httpx
import pytest
import respx

from funding_entity_extractor.backends import (
    BackendConnectionSpec,
    InferenceBackend,
    open_backend,
)
from funding_entity_extractor.backends.http_online import (
    OnlineChatBackend,
    OnlineCompletionsBackend,
    pack_ljf_micro_batches,
)
from funding_entity_extractor.backends.vllm_offline import (
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
    assert_inkling_vllm_runtime,
    make_loop_guard_logits_processor,
)
from funding_entity_extractor.extract import extract_one, extract_statements
from funding_entity_extractor.models import ChatPrompt, EncodedRequest, TokenPrompt
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import (
    AssistantPrefillMode,
    LoopGuardSpec,
    VllmEngineSpec,
    get_profile,
)
from funding_entity_extractor.prompt import build_messages


def _tok_req(
    uid: int,
    *,
    tokens: tuple[int, ...] = (10, 20, 30),
    max_tokens: int = 128,
    temperature: float = 0.0,
    stop_ids: tuple[int, ...] = (200010, 200006),
    is_long_context: bool = False,
    statement: str | None = None,
) -> EncodedRequest:
    return EncodedRequest(
        unique_idx=uid,
        statement=statement or f"stmt-{uid}",
        prompt=TokenPrompt(token_ids=tokens, stop_token_ids=stop_ids),
        prompt_token_count=len(tokens),
        max_tokens=max_tokens,
        temperature=temperature,
        is_long_context=is_long_context,
    )


class _DummyTokenEncoder:
    def __init__(self) -> None:
        self.counted_batches: list[list[str]] = []

    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return AssistantPrefillMode.DIRECT_TEXT

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return (200010, 200006)

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        return [(1, 2, 3) for _ in statements]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        batch = list(texts)
        self.counted_batches.append(batch)
        return [max(1, len(t) // 4) for t in batch]


def test_pack_ljf_micro_batches_isolates_long_context_and_sampling_params():
    reqs = [
        _tok_req(0, is_long_context=True, max_tokens=2048),
        _tok_req(1, is_long_context=True, max_tokens=2048),
        _tok_req(2, is_long_context=True, max_tokens=1024),
        _tok_req(3, is_long_context=False, max_tokens=4096),
        _tok_req(4, is_long_context=False, max_tokens=4096),
        _tok_req(5, is_long_context=False, temperature=0.2, max_tokens=4096),
        _tok_req(6, is_long_context=False, temperature=0.2, stop_ids=(200006,), max_tokens=4096),
    ]
    chunks = pack_ljf_micro_batches(reqs, micro_batch_size=4, long_context_batch_size=2)
    assert [[r.unique_idx for r in c] for c in chunks] == [
        [0, 1],
        [2],
        [3, 4],
        [5],
        [6],
    ]
    for chunk in chunks:
        assert len({r.is_long_context for r in chunk}) == 1
        assert len({(r.temperature, r.prompt.stop_token_ids, r.max_tokens) for r in chunk}) == 1


def test_online_completions_remaps_choice_index_counts_fallback_and_strips_envelope():
    profile = get_profile("inkling-2-mini")
    encoder = _DummyTokenEncoder()
    backend = OnlineCompletionsBackend(
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        profile=profile,
        token_encoder=encoder,
        concurrency=2,
        micro_batch_size=3,
        max_retries=1,
    )
    assert isinstance(backend, InferenceBackend)

    batch = WindowBatch(
        window_seq=0,
        requests=(
            _tok_req(0, tokens=(1, 2, 3, 4), max_tokens=150),
            _tok_req(1, tokens=(1, 2, 3), max_tokens=150),
            _tok_req(2, tokens=(1, 2), max_tokens=150),
        ),
    )

    seen_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        seen_bodies.append(body)
        # Return choices intentionally out of order and omit token_ids on index 1.
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 2,
                        "text": "<|content_text|>[]<|end_message|>",
                        "finish_reason": "stop",
                        "token_ids": [69231],
                    },
                    {
                        "index": 0,
                        "text": '[{"funder_name":"NSF","awards":[]}]',
                        "finish_reason": "stop",
                        "token_ids": [1, 2, 3, 4, 5],
                    },
                    {
                        "index": 1,
                        "text": '[{"funder_name":"NIH","awards":[]}]',
                        "finish_reason": "length",
                    },
                ]
            },
        )

    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/completions").mock(side_effect=_handler)
        completed = list(backend.generate_windows([batch]))

    assert len(seen_bodies) == 1
    assert seen_bodies[0]["prompt"] == [[1, 2, 3, 4], [1, 2, 3], [1, 2]]
    assert seen_bodies[0]["max_tokens"] == 150
    assert seen_bodies[0]["stop_token_ids"] == [200010, 200006]
    assert seen_bodies[0]["skip_special_tokens"] is False
    assert seen_bodies[0]["return_token_ids"] is True

    assert len(completed) == 1
    gens = completed[0].generations
    assert [g.unique_idx for g in gens] == [0, 1, 2]
    assert gens[0].raw_text == '[{"funder_name":"NSF","awards":[]}]'
    assert gens[0].prompt_tokens == 4
    assert gens[0].completion_tokens == 5
    assert gens[0].stop_reason == "stop"

    assert gens[1].raw_text == '[{"funder_name":"NIH","awards":[]}]'
    assert gens[1].stop_reason == "length"
    assert gens[1].completion_tokens == len('[{"funder_name":"NIH","awards":[]}]') // 4
    assert encoder.counted_batches == [['[{"funder_name":"NIH","awards":[]}]']]

    assert gens[2].raw_text == "[]"
    assert gens[2].completion_tokens == 1


def test_online_completions_releases_semaphore_before_retry_backoff_sleep():
    profile = get_profile("inkling-2-mini")
    backend = OnlineCompletionsBackend(
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        profile=profile,
        concurrency=1,
        micro_batch_size=1,
        max_retries=2,
        retry_initial_delay=0.25,
        retry_max_delay=0.25,
        retry_jitter=0.0,
    )
    batch = WindowBatch(
        window_seq=0,
        requests=(
            _tok_req(0, tokens=(10, 10)),
            _tok_req(1, tokens=(20, 20)),
        ),
    )

    events: list[tuple[str, float]] = []
    req0_attempts = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        prompt_id = body["prompt"][0][0]
        now = time.monotonic()
        if prompt_id == 10:
            req0_attempts["n"] += 1
            events.append((f"req0_attempt{req0_attempts['n']}", now))
            if req0_attempts["n"] == 1:
                return httpx.Response(503, text="busy")
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "text": "[]", "finish_reason": "stop", "token_ids": [1]}]},
            )
        events.append(("req1_ok", now))
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "text": "[]", "finish_reason": "stop", "token_ids": [1]}]},
        )

    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/completions").mock(side_effect=_handler)
        completed = list(backend.generate_windows([batch]))

    assert [name for name, _ in events] == ["req0_attempt1", "req1_ok", "req0_attempt2"]
    assert completed[0].generations[0].error is None
    assert completed[0].generations[1].error is None


def test_online_chat_backend_null_content_invalid_json_and_template_kwargs():
    profile = get_profile("inkling-2-mini")
    backend = OnlineChatBackend(
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        profile=profile,
        concurrency=2,
        max_retries=1,
    )

    batch = WindowBatch(
        window_seq=0,
        requests=(
            EncodedRequest(
                unique_idx=0,
                statement="ok-stmt",
                prompt=ChatPrompt(
                    messages=tuple(build_messages("ok-stmt")),
                    chat_template_kwargs=(("reasoning_effort", "none"),),
                ),
                prompt_token_count=20,
                max_tokens=128,
                temperature=0.0,
                is_long_context=False,
            ),
            # TokenPrompt fallback to build_messages + profile chat_template_kwargs
            _tok_req(1, statement="null-content-stmt"),
            _tok_req(2, statement="invalid-json-stmt"),
        ),
    )

    captured_kwargs: list[Any] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        captured_kwargs.append(body.get("chat_template_kwargs"))
        user_msg = body["messages"][1]["content"]
        if "null-content-stmt" in user_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": None}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 0},
                },
            )
        if "invalid-json-stmt" in user_msg:
            return httpx.Response(200, content=b"not valid json {{{", headers={"content-type": "application/json"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 1},
            },
        )

    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=_handler)
        completed = list(backend.generate_windows([batch]))

    assert all(kw == {"reasoning_effort": "none"} for kw in captured_kwargs)
    gens = completed[0].generations
    assert gens[0].error is None and gens[0].raw_text == "[]"
    assert gens[1].stop_reason == "error"
    assert gens[1].error is not None and gens[1].error.startswith("HTTPError:")
    assert gens[2].stop_reason == "error"
    assert gens[2].error is not None and gens[2].error.startswith("HTTPError:")


def test_loop_guard_and_runtime_arch_check(monkeypatch):
    spec = LoopGuardSpec(enabled=True, min_period_tokens=8, min_consecutive_repeats=3)
    guard = make_loop_guard_logits_processor(spec, eos_token_id=2)

    non_repeating = list(range(30))
    logits = [1.0, 2.0, 0.5, 3.0]
    out = guard(non_repeating, logits)
    assert guard.triggered is False
    assert out == [1.0, 2.0, 0.5, 3.0]

    cycle = [10, 11, 12, 13, 14, 15, 16, 17]
    repeating = [1, 2, 3] + cycle * 3
    out2 = guard(repeating, [1.0, 2.0, 0.5, 3.0])
    assert guard.triggered is True
    assert out2[2] == 0.0
    assert out2[0] == float("-inf")
    assert out2[1] == float("-inf")
    assert out2[3] == float("-inf")

    registry_mod = types.ModuleType("vllm.model_executor.models.registry")

    class _Registry:
        @staticmethod
        def get_supported_archs() -> list[str]:
            return ["Inkling2LoopForConditionalGeneration", "LlamaForCausalLM"]

    registry_mod.ModelRegistry = _Registry  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", registry_mod)

    assert_inkling_vllm_runtime("Inkling2LoopForConditionalGeneration")
    assert_inkling_vllm_runtime(None)
    with pytest.raises(RuntimeError, match="does not register architecture"):
        assert_inkling_vllm_runtime("MissingCustomArch")


def test_offline_vllm_backend_mock_tokens_prompt_uniform_vs_clamped_and_loop_guard(monkeypatch):
    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    generate_calls: list[tuple[list[Any], Any]] = []

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs

        def generate(self, prompts: list[Any], sampling_params: Any, use_tqdm: bool = False) -> list[Any]:
            generate_calls.append((prompts, sampling_params))
            outs = []
            for idx, prompt in enumerate(prompts):
                sp = sampling_params[idx] if isinstance(sampling_params, list) else sampling_params
                lps = sp.kwargs.get("logits_processors") or []
                if lps and idx == 1:
                    lps[0]([10, 11, 12, 13, 14, 15, 16, 17] * 3, [0.0] * 10)
                text = (
                    "<|message_model|><|content_text|>[]<|end_message|>"
                    if idx == 0
                    else '[{"funder_name":"NSF","awards":[]}]'
                )
                finish = "length" if idx == 1 and not lps else "stop"
                outs.append(
                    types.SimpleNamespace(
                        prompt_token_ids=prompt.prompt_token_ids,
                        outputs=[
                            types.SimpleNamespace(
                                text=text,
                                token_ids=[100, 101, 102],
                                finish_reason=finish,
                            )
                        ],
                    )
                )
            return outs

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    vllm_mod.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    vllm_inputs = types.ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = _FakeTokensPrompt  # type: ignore[attr-defined]
    registry_mod = types.ModuleType("vllm.model_executor.models.registry")
    registry_mod.ModelRegistry = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_supported_archs=lambda: ["Inkling2LoopForConditionalGeneration"]
    )

    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", registry_mod)

    profile = get_profile("inkling-2-mini")
    backend = open_backend(BackendConnectionSpec(kind="offline"), profile=profile)
    assert isinstance(backend, OfflineVllmBackend)

    win0 = WindowBatch(
        window_seq=0,
        requests=(
            _tok_req(0, tokens=(1, 2, 3), max_tokens=4096),
            _tok_req(1, tokens=(4, 5, 6, 7), max_tokens=4096),
        ),
    )
    win1 = WindowBatch(
        window_seq=1,
        requests=(
            _tok_req(0, tokens=(1, 2), max_tokens=4096),
            _tok_req(1, tokens=(3, 4, 5), max_tokens=1024),
        ),
    )

    with backend:
        results = list(backend.generate_windows([win0, win1]))
        snap = backend.metrics_snapshot()

    assert [w.window_seq for w in results] == [0, 1]
    assert not isinstance(generate_calls[0][1], list)  # uniform fast-path on win0
    assert isinstance(generate_calls[1][1], list)  # clamped max_tokens per-request list on win1
    assert isinstance(generate_calls[0][0][0], _FakeTokensPrompt)
    assert results[0].generations[0].raw_text == "[]"
    assert results[0].generations[0].prompt_tokens == 3
    assert results[0].generations[0].completion_tokens == 3
    assert results[0].generations[1].stop_reason == "length"
    assert snap.engine_version == "0.34.1rc1.dev353"

    # Loop guard enabled forces per-request SamplingParams and maps stop_reason='loop_guard'.
    guard_win = WindowBatch(
        window_seq=0,
        requests=(
            _tok_req(0, tokens=(1, 2, 3), max_tokens=4096, stop_ids=(2,)),
            _tok_req(1, tokens=(4, 5, 6, 7), max_tokens=4096, stop_ids=(2,)),
        ),
    )
    guard_engine = VllmEngineSpec(
        loop_guard=LoopGuardSpec(enabled=True, min_period_tokens=8, min_consecutive_repeats=3)
    )
    guard_backend = OfflineVllmBackend(profile=profile, engine=guard_engine)
    with guard_backend:
        guarded = list(guard_backend.generate_windows([guard_win]))
    assert guarded[0].generations[1].stop_reason == "loop_guard"


def test_offline_vllm_async_backend_strict_window_seq_ordering(monkeypatch):
    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncLLM:
        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            return cls()

        async def generate(self, *, prompt: _FakeTokensPrompt, sampling_params: Any, request_id: str):
            # Make window 0 (token 100) slower than window 1 (token 200) to prove strict reordering.
            if prompt.prompt_token_ids[0] == 100:
                await asyncio.sleep(0.12)
            else:
                await asyncio.sleep(0.01)
            yield types.SimpleNamespace(
                prompt_token_ids=prompt.prompt_token_ids,
                outputs=[
                    types.SimpleNamespace(
                        text=f'[{{"funder_name":"F{prompt.prompt_token_ids[0]}","awards":[]}}]',
                        token_ids=[1, 2],
                        finish_reason="stop",
                    )
                ],
            )

        def shutdown(self) -> None:
            return

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    vllm_inputs = types.ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = _FakeTokensPrompt  # type: ignore[attr-defined]
    arg_utils = types.ModuleType("vllm.engine.arg_utils")
    arg_utils.AsyncEngineArgs = _FakeAsyncEngineArgs  # type: ignore[attr-defined]
    async_llm_mod = types.ModuleType("vllm.v1.engine.async_llm")
    async_llm_mod.AsyncLLM = _FakeAsyncLLM  # type: ignore[attr-defined]
    registry_mod = types.ModuleType("vllm.model_executor.models.registry")
    registry_mod.ModelRegistry = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_supported_archs=lambda: ["Inkling2LoopForConditionalGeneration"]
    )

    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", async_llm_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", registry_mod)

    profile = get_profile("inkling-2-mini")
    backend = open_backend(
        BackendConnectionSpec(kind="offline-async", max_in_flight_windows=2),
        profile=profile,
    )
    assert isinstance(backend, OfflineVllmAsyncBackend)

    windows = [
        WindowBatch(window_seq=5, requests=(_tok_req(0, tokens=(100, 1)),)),
        WindowBatch(window_seq=6, requests=(_tok_req(0, tokens=(200, 2)),)),
    ]
    with backend:
        completed = list(backend.generate_windows(windows))

    assert [w.window_seq for w in completed] == [5, 6]
    assert "F100" in completed[0].generations[0].raw_text
    assert "F200" in completed[1].generations[0].raw_text


@pytest.mark.asyncio
async def test_extract_one_and_statements_profile_null_content_and_default_max_tokens():
    seen_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        seen_bodies.append(body)
        if "null-case" in body["messages"][1]["content"]:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": None}}], "usage": {}},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<|message_model|><|content_text|>[]<|end_message|>"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            },
        )

    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=_handler)
        async with httpx.AsyncClient(base_url="http://vllm.test") as client:
            r_null = await extract_one(
                client,
                statement="null-case",
                chat_template_kwargs={"reasoning_effort": "none"},
            )
            r_wrapped = await extract_one(
                client,
                statement="wrapped-case",
            )
        results = await extract_statements(
            ["stmt-a", "null-case"],
            vllm_url="http://vllm.test",
            concurrency=2,
            max_retries=1,
        )

    assert r_null.funders is None
    assert r_null.error == "ParseError: null message content"
    assert seen_bodies[0]["model"] == "inkling-2-mini"
    assert seen_bodies[0]["max_tokens"] == 4096
    assert seen_bodies[0]["chat_template_kwargs"] == {"reasoning_effort": "none"}

    assert r_wrapped.error is None
    assert r_wrapped.funders == []
    assert r_wrapped.raw == "[]"
    assert seen_bodies[1]["model"] == "inkling-2-mini"

    assert seen_bodies[2]["model"] == "inkling-2-mini"
    assert seen_bodies[2]["chat_template_kwargs"] == {"reasoning_effort": "none"}
    assert results[0].funders == []
    assert results[0].raw == "[]"
    assert results[1].error == "ParseError: null message content"
