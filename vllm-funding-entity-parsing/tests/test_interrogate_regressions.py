"""Regression tests for findings from multi-model adversarial review."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
import types
from typing import Any, Iterable, Iterator, Sequence

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import respx

from funding_entity_parser import runtime
from funding_entity_parser.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_parser.backends.http_online import (
    OnlineChatBackend,
    OnlineCompletionsBackend,
    _is_retryable_http_error,
    pack_ljf_micro_batches,
)
from funding_entity_parser.backends.vllm_offline import (
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
)
from funding_entity_parser.eval_runner import (
    V5_EVAL_SUITES,
    EvalConfig,
    EvalGateThresholds,
    run_eval_suite,
    verify_eval_gates,
)
from funding_entity_parser.extract import _is_retryable
from funding_entity_parser.models import EncodedRequest, RawGeneration, TokenPrompt
from funding_entity_parser.parquet_io import (
    WindowedParquetSink,
    discover_resume_state,
    iter_input_rows,
    parts_dir_for,
)
from funding_entity_parser.planner import (
    WindowBatch,
    WindowPlanner,
    finalize_window_outputs,
    normalize_row_statements,
)
from funding_entity_parser.profiles import (
    AssistantPrefillMode,
    LoopGuardSpec,
    TokenBudget,
    VllmEngineSpec,
    get_profile,
)
from funding_entity_parser.run_driver import RunConfig, execute_parquet_pipeline
from funding_entity_parser.runtime import (
    HubUploadSpec,
    ManagedVllmServer,
    commit_artifacts_to_hub,
    is_protected_cometadata_repo,
)
from funding_entity_parser.schema import TextFieldMode, output_schema_with_extraction
from funding_entity_parser.serve import ServeConfig
from funding_entity_parser.tokenization import InklingPromptEncoder, strip_inkling_envelope

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HF_JOBS_DIR = _REPO_ROOT / "hf_jobs" / "jobs" / "funding_entity_parser"


def _load_script_module(script_name: str, module_name: str) -> Any:
    path = _HF_JOBS_DIR / script_name
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


funding_entity_parse_hf_job = _load_script_module("funding_entity_parse_hf_job.py", "funding_entity_parse_hf_job_reg_mod")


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


def _list_input_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("row_idx", pa.int64()),
            pa.field("predicted_statements", pa.list_(pa.string())),
        ]
    )


def _make_out_row(arxiv_id: str, row_idx: int, funder: str = "NSF") -> dict[str, Any]:
    return {
        "arxiv_id": arxiv_id,
        "row_idx": row_idx,
        "predicted_statements": [f"Funded by {funder}."],
        "extracted_funders": [
            [
                {
                    "funder_name": funder,
                    "awards": [
                        {"award_ids": ["G-1"], "funding_scheme": [], "award_title": []}
                    ],
                }
            ]
        ],
        "extraction_raw": [
            f'[{{"funder_name": "{funder}", "awards": [{{"award_ids": ["G-1"], "funding_scheme": [], "award_title": []}}]}}]'
        ],
        "extraction_error": [None],
        "extraction_latency_ms": [10.0],
        "extraction_prompt_tokens": [140],
        "extraction_completion_tokens": [18],
    }


def test_strip_inkling_envelope_preserves_literal_thinking_tag_in_json_and_is_idempotent():
    award_title_json = (
        '[{"funder_name":"NSF","awards":[{"award_ids":["1"],'
        '"funding_scheme":[],"award_title":["Probing <|content_thinking|> tokens"]}]}]'
    )
    assert strip_inkling_envelope(award_title_json) == award_title_json
    assert strip_inkling_envelope(strip_inkling_envelope(award_title_json)) == award_title_json

    both_tags_json = '[{"funder_name":"A <|content_thinking|> B <|end_message|> C","awards":[]}]'
    assert strip_inkling_envelope(both_tags_json) == both_tags_json

    wrapped_both = f"<|message_model|><|content_text|>{both_tags_json}<|end_message|>"
    assert strip_inkling_envelope(wrapped_both) == both_tags_json
    assert strip_inkling_envelope(strip_inkling_envelope(wrapped_both)) == both_tags_json

    repeated_envelope = (
        "<|begin_of_text|><|message_model|><|content_text|>"
        "<|message_model|><|content_text|>[]<|end_message|>"
    )
    once = strip_inkling_envelope(repeated_envelope)
    assert once == "[]"
    assert strip_inkling_envelope(once) == "[]"

    multi_thinking = (
        "<|begin_of_text|><|message_model|><|content_thinking|>first<|end_message|>"
        "<|message_model|><|content_thinking|>second<|end_message|>"
        "<|message_model|><|content_text|>[]<|end_message|><|content_model_end_sampling|>"
    )
    assert strip_inkling_envelope(multi_thinking) == "[]"


def test_windowed_parquet_sink_finalize_idempotent_after_surviving_parts(tmp_path: Path):
    out_path = tmp_path / "out.parquet"
    out_schema = output_schema_with_extraction(_list_input_schema())
    sink = WindowedParquetSink(out_path, schema=out_schema, row_group_size=1)

    p0 = sink.commit_window(0, [_make_out_row("A", 0)])
    p1 = sink.commit_window(1, [_make_out_row("B", 1)])
    assert p0 is not None and p1 is not None

    backup_dir = tmp_path / "parts_backup"
    shutil.copytree(sink.parts_dir, backup_dir)

    sink.finalize()
    assert pq.read_table(out_path).num_rows == 2
    assert not sink.parts_dir.exists()

    # Simulate SIGKILL between os.replace(..., output_path) and part deletion.
    shutil.copytree(backup_dir, sink.parts_dir)

    # Calling finalize directly must unlink and ignore already-compacted parts.
    sink_direct = WindowedParquetSink(out_path, schema=out_schema)
    sink_direct.finalize()
    assert pq.read_table(out_path).column("arxiv_id").to_pylist() == ["A", "B"]
    assert not sink.parts_dir.exists()

    # Simulate surviving parts before discover_resume_state as well.
    shutil.copytree(backup_dir, sink.parts_dir)
    resume = discover_resume_state(
        out_path,
        key_fields=["arxiv_id", "row_idx"],
        expected_schema=out_schema,
    )
    assert resume.output_exists is True
    assert resume.existing_parts == ()
    assert resume.next_part_seq == 2
    assert resume.completed_keys == frozenset({("A", 0), ("B", 1)})
    assert not (sink.parts_dir / "part-000000.parquet").exists()
    assert not (sink.parts_dir / "part-000001.parquet").exists()

    sink_next = WindowedParquetSink(
        out_path,
        schema=out_schema,
        start_part_seq=resume.next_part_seq,
    )
    sink_next.commit_window(resume.next_part_seq, [_make_out_row("C", 2)])
    sink_next.finalize()
    assert pq.read_table(out_path).column("arxiv_id").to_pylist() == ["A", "B", "C"]


def test_windowed_parquet_sink_single_part_stamps_max_seq_and_reordered_resume_compacts(
    tmp_path: Path,
):
    out_path = tmp_path / "single_and_reordered.parquet"
    out_schema = output_schema_with_extraction(_list_input_schema())

    # Single-part promotion stamps max_compacted_part_seq while preserving O(1) rename.
    sink = WindowedParquetSink(out_path, schema=out_schema)
    p0 = sink.commit_window(0, [_make_out_row("A", 0)])
    assert p0 is not None
    saved_p0 = tmp_path / "part-000000.parquet"
    shutil.copy2(p0, saved_p0)
    sink.finalize()

    parts_dir = parts_dir_for(out_path)
    parts_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(saved_p0, parts_dir / "part-000000.parquet")
    resume = discover_resume_state(
        out_path,
        key_fields=["arxiv_id", "row_idx"],
        expected_schema=out_schema,
    )
    assert resume.next_part_seq == 1
    assert resume.existing_parts == ()

    # Existing output with reversed column order must validate upfront and compact cleanly.
    reordered_path = tmp_path / "reordered.parquet"
    reordered_schema = pa.schema([out_schema.field(name) for name in reversed(out_schema.names)])
    reordered_table = pa.Table.from_pylist([_make_out_row("R0", 0)], schema=reordered_schema)
    pq.write_table(reordered_table, reordered_path)

    resume_reordered = discover_resume_state(
        reordered_path,
        key_fields=["arxiv_id", "row_idx"],
        expected_schema=out_schema,
    )
    assert resume_reordered.completed_keys == frozenset({("R0", 0)})

    sink_reord = WindowedParquetSink(
        reordered_path,
        schema=out_schema,
        start_part_seq=resume_reordered.next_part_seq,
    )
    sink_reord.commit_window(resume_reordered.next_part_seq, [_make_out_row("R1", 1)])
    sink_reord.finalize()

    final_tbl = pq.read_table(reordered_path)
    assert final_tbl.column_names == out_schema.names
    assert final_tbl.column("arxiv_id").to_pylist() == ["R0", "R1"]


def test_execute_parquet_pipeline_rejects_same_input_output_and_missing_output_columns(
    tmp_path: Path,
):
    in_path = tmp_path / "data.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["p1"],
                "row_idx": [0],
                "predicted_statements": [["Funded by NSF."]],
            },
            schema=_list_input_schema(),
        ),
        in_path,
    )

    same_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(in_path),
    )
    with pytest.raises(ValueError, match="Input and output paths must differ"):
        execute_parquet_pipeline(same_cfg)

    # Existing output lacking the 6 extraction columns must fail upfront instead of no-oping.
    bad_out = tmp_path / "wrong_schema.parquet"
    shutil.copy2(in_path, bad_out)
    bad_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(bad_out),
    )
    with pytest.raises(ValueError, match="missing required output columns"):
        execute_parquet_pipeline(bad_cfg)


def test_online_completions_immediate_cancellation_and_shared_semaphore():
    profile = get_profile("inkling-2-mini")
    backend = OnlineCompletionsBackend(
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        profile=profile,
        concurrency=2,
        micro_batch_size=1,
        max_retries=1,
        max_in_flight_windows=2,
    )

    win0 = WindowBatch(window_seq=0, requests=(_tok_req(0, tokens=(1, 2)),))
    win1 = WindowBatch(window_seq=1, requests=(_tok_req(0, tokens=(9, 9)),))

    win1_started = threading.Event()
    win1_cancelled = threading.Event()

    async def _cancel_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        if body["prompt"][0][0] == 9:
            win1_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                win1_cancelled.set()
                raise
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "text": "[]", "finish_reason": "stop", "token_ids": [1]}]},
        )

    with respx.mock(base_url="http://vllm.test", assert_all_called=False) as mock:
        mock.post("/v1/completions").mock(side_effect=_cancel_handler)
        stream = backend.generate_windows([win0, win1])
        first = next(stream)
        assert first.window_seq == 0
        win1_started.wait(timeout=2.0)
        t0 = time.monotonic()
        stream.close()
        elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert win1_cancelled.wait(timeout=1.0)

    # Verify global semaphore sharing caps total in-flight requests across concurrent windows.
    active = 0
    peak_active = 0

    async def _concurrency_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "text": "[]", "finish_reason": "stop", "token_ids": [1]}]},
        )

    w_a = WindowBatch(
        window_seq=0,
        requests=tuple(_tok_req(i, tokens=(1, i)) for i in range(4)),
    )
    w_b = WindowBatch(
        window_seq=1,
        requests=tuple(_tok_req(i, tokens=(2, i)) for i in range(4)),
    )
    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/completions").mock(side_effect=_concurrency_handler)
        done = list(backend.generate_windows([w_a, w_b]))
    assert len(done) == 2
    assert peak_active <= 2


def test_online_chat_backend_shares_semaphore_across_windows():
    profile = get_profile("inkling-2-mini")
    backend = OnlineChatBackend(
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        profile=profile,
        concurrency=2,
        max_retries=1,
        max_in_flight_windows=2,
    )

    active = 0
    peak_active = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    w_a = WindowBatch(window_seq=0, requests=tuple(_tok_req(i) for i in range(3)))
    w_b = WindowBatch(window_seq=1, requests=tuple(_tok_req(i) for i in range(3)))
    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=_handler)
        done = list(backend.generate_windows([w_a, w_b]))
    assert len(done) == 2
    assert peak_active <= 2


def test_pack_ljf_micro_batches_isolates_clamped_max_tokens():
    reqs = [
        _tok_req(0, is_long_context=True, max_tokens=512),
        _tok_req(1, is_long_context=True, max_tokens=3992),
        _tok_req(2, is_long_context=True, max_tokens=3992),
        _tok_req(3, is_long_context=False, max_tokens=4096),
        _tok_req(4, is_long_context=False, max_tokens=2048),
    ]
    chunks = pack_ljf_micro_batches(reqs, micro_batch_size=8, long_context_batch_size=4)
    assert [[r.unique_idx for r in c] for c in chunks] == [
        [0],
        [1, 2],
        [3],
        [4],
    ]
    assert chunks[0][0].max_tokens == 512
    assert all(r.max_tokens == 3992 for r in chunks[1])


def test_offline_vllm_async_persistent_loop_cancellation_engine_dead_and_v1_loop_guard(
    monkeypatch,
):
    class EngineDeadError(RuntimeError):
        pass

    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            if kwargs.get("logits_processors"):
                raise ValueError(
                    "vLLM V1 does not support per request user provided logits processors"
                )
            self.kwargs = kwargs

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    loop_ids: list[int] = []
    slow_started = threading.Event()
    slow_cancelled = threading.Event()
    mode_box = {"mode": "normal"}

    class _FakeAsyncLLM:
        def __init__(self) -> None:
            self.errored = False
            self.shutdown_loop_id: int | None = None

        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            loop_ids.append(id(asyncio.get_running_loop()))
            return cls()

        async def generate(self, *, prompt: _FakeTokensPrompt, sampling_params: Any, request_id: str):
            loop_ids.append(id(asyncio.get_running_loop()))
            tok0 = prompt.prompt_token_ids[0]
            if mode_box["mode"] == "dead":
                self.errored = True
                raise EngineDeadError("EngineCore died")
            if mode_box["mode"] == "cancel" and tok0 == 999:
                slow_started.set()
                try:
                    await asyncio.sleep(30.0)
                except asyncio.CancelledError:
                    slow_cancelled.set()
                    raise
            if mode_box["mode"] == "loop_repeat":
                cycle = [10, 11, 12, 13, 14, 15, 16, 17]
                out_ids = [1, 2] + cycle * 3
            else:
                out_ids = [1, 2]
            yield types.SimpleNamespace(
                prompt_token_ids=prompt.prompt_token_ids,
                outputs=[
                    types.SimpleNamespace(
                        text="[]",
                        token_ids=out_ids,
                        finish_reason="stop",
                    )
                ],
            )

        async def shutdown(self) -> None:
            self.shutdown_loop_id = id(asyncio.get_running_loop())

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.v1 = types.ModuleType("vllm.v1")  # type: ignore[attr-defined]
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
    engine_spec = VllmEngineSpec(
        loop_guard=LoopGuardSpec(enabled=True, min_period_tokens=8, min_consecutive_repeats=3)
    )
    backend = OfflineVllmAsyncBackend(
        profile=profile,
        engine=engine_spec,
        max_in_flight_windows=2,
    )

    with backend:
        # Two sequential generate_windows calls must share the persistent loop and detect V1 loop repeats.
        mode_box["mode"] = "loop_repeat"
        res1 = list(backend.generate_windows([WindowBatch(0, (_tok_req(0, tokens=(1, 2)),))]))
        assert res1[0].generations[0].stop_reason == "loop_guard"

        mode_box["mode"] = "normal"
        res2 = list(backend.generate_windows([WindowBatch(1, (_tok_req(0, tokens=(3, 4)),))]))
        assert res2[0].generations[0].stop_reason == "stop"

        # Breaking early cancels in-flight async engine requests immediately (< 1.0s).
        mode_box["mode"] = "cancel"
        stream = backend.generate_windows(
            [
                WindowBatch(0, (_tok_req(0, tokens=(1, 2)),)),
                WindowBatch(1, (_tok_req(0, tokens=(999, 1)),)),
            ]
        )
        got0 = next(stream)
        assert got0.window_seq == 0
        slow_started.wait(timeout=2.0)
        t0 = time.monotonic()
        stream.close()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert slow_cancelled.wait(timeout=1.0)

        # Fatal EngineDeadError must propagate instead of becoming EngineError rows.
        mode_box["mode"] = "dead"
        with pytest.raises(EngineDeadError, match="EngineCore died"):
            list(backend.generate_windows([WindowBatch(2, (_tok_req(0, tokens=(5, 6)),))]))

        engine_ref = backend._async_llm

    assert len(set(loop_ids)) == 1
    assert engine_ref is not None and engine_ref.shutdown_loop_id == loop_ids[0]


def test_offline_vllm_v1_loop_guard_avoids_logits_processors_and_detects_token_repeats(
    monkeypatch,
):
    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            if kwargs.get("logits_processors"):
                raise ValueError(
                    "vLLM V1 does not support per request user provided logits processors"
                )
            self.kwargs = kwargs

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs

        def generate(self, prompts: list[Any], sampling_params: Any, use_tqdm: bool = False):
            cycle = [10, 11, 12, 13, 14, 15, 16, 17]
            return [
                types.SimpleNamespace(
                    prompt_token_ids=prompts[0].prompt_token_ids,
                    outputs=[
                        types.SimpleNamespace(
                            text="[]",
                            token_ids=[1, 2, 3],
                            finish_reason="stop",
                        )
                    ],
                ),
                types.SimpleNamespace(
                    prompt_token_ids=prompts[1].prompt_token_ids,
                    outputs=[
                        types.SimpleNamespace(
                            text='[{"funder_name":"LOOP"',
                            token_ids=[5, 6] + cycle * 3 + [200010],
                            finish_reason="stop",
                        )
                    ],
                ),
            ]

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.v1 = types.ModuleType("vllm.v1")  # type: ignore[attr-defined]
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
    engine_spec = VllmEngineSpec(
        loop_guard=LoopGuardSpec(enabled=True, min_period_tokens=8, min_consecutive_repeats=3)
    )
    backend = OfflineVllmBackend(profile=profile, engine=engine_spec)
    batch = WindowBatch(
        window_seq=0,
        requests=(
            _tok_req(0, tokens=(1, 2, 3), stop_ids=(200010,)),
            _tok_req(1, tokens=(4, 5, 6), stop_ids=(200010,)),
        ),
    )
    with backend:
        out = list(backend.generate_windows([batch]))
    assert out[0].generations[0].stop_reason == "stop"
    assert out[0].generations[1].stop_reason == "loop_guard"


def test_nullable_list_elements_preserve_alignment_and_filter_all_null_rows(tmp_path: Path):
    assert normalize_row_statements(
        {"predicted_statements": [None]},
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
    ) == []
    assert normalize_row_statements(
        {"predicted_statements": [None, ""]},
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
    ) == []
    assert normalize_row_statements(
        {"predicted_statements": ["Funded by NSF.", None, ""]},
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
    ) == ["Funded by NSF.", None, ""]

    in_path = tmp_path / "nullable_elems.parquet"
    out_path = tmp_path / "nullable_elems_out.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["p1", "p2", "p3"],
                "row_idx": [0, 1, 2],
                "predicted_statements": [
                    ["Funded by NSF.", None],
                    [None],
                    [None, ""],
                ],
            },
            schema=_list_input_schema(),
        ),
        in_path,
    )

    assert [r["arxiv_id"] for r in iter_input_rows(in_path)] == ["p1"]

    class _CharBpe:
        def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
            return [[10 + (ord(c) % 100) for c in t] for t in texts]

    encoder = InklingPromptEncoder(_CharBpe(), verify_prefix=False)
    planner = WindowPlanner(
        budget=TokenBudget(max_model_len=1024, max_output_tokens=256, min_output_reserve=64),
        token_encoder=encoder,
    )
    planned_windows = list(
        planner.plan_rows(
            iter(
                [
                    {"arxiv_id": "p1", "row_idx": 0, "predicted_statements": ["Funded by NSF.", None]},
                    {"arxiv_id": "p2", "row_idx": 1, "predicted_statements": [None]},
                ]
            ),
            text_field="predicted_statements",
            mode=TextFieldMode.LIST_OF_STRINGS,
        )
    )
    assert len(planned_windows) == 1
    pw = planned_windows[0]
    assert len(pw.batch.requests) == 1
    assert pw.batch.requests[0].statement == "Funded by NSF."

    out_rows, flat = finalize_window_outputs(
        pw,
        [
            RawGeneration(
                unique_idx=0,
                raw_text='[{"funder_name":"NSF","awards":[]}]',
                error=None,
                stop_reason="stop",
                latency_ms=5.0,
                prompt_tokens=150,
                completion_tokens=10,
            )
        ],
        strip_inkling_envelope=True,
    )
    assert len(out_rows) == 1
    assert out_rows[0]["extracted_funders"] == [[{"funder_name": "NSF", "awards": []}], []]
    assert out_rows[0]["extraction_raw"] == ['[{"funder_name":"NSF","awards":[]}]', ""]
    assert out_rows[0]["extraction_error"] == [None, None]
    assert out_rows[0]["extraction_latency_ms"] == [5.0, 0.0]
    assert out_rows[0]["extraction_prompt_tokens"] == [150, 0]
    assert out_rows[0]["extraction_completion_tokens"] == [10, 0]
    assert len(flat) == 2

    # End-to-end through execute_parquet_pipeline with chat backend.
    cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(out_path),
        backend="chat",
        vllm_url="http://vllm.test",
        concurrency=2,
        max_retries=1,
        max_tokens=64,
    )
    with respx.mock(base_url="http://vllm.test") as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": '[{"funder_name":"NSF","awards":[]}]'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                },
            )
        )
        tel = execute_parquet_pipeline(cfg)

    assert route.call_count == 1
    assert tel.rows_seen == 1
    assert tel.rows_written == 1
    res_tbl = pq.read_table(out_path)
    assert res_tbl.num_rows == 1
    assert res_tbl.column("extracted_funders").to_pylist() == [
        [[{"funder_name": "NSF", "awards": []}], []]
    ]
    assert res_tbl.column("extraction_error").to_pylist() == [[None, None]]


def test_upfront_budget_encoder_and_baseline_validation_fail_before_backend_open(tmp_path: Path):
    in_path = tmp_path / "in.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["p1"],
                "row_idx": [0],
                "predicted_statements": [["Funded by NSF."]],
            },
            schema=_list_input_schema(),
        ),
        in_path,
    )

    class _PoisonBackend:
        def open(self) -> None:
            raise AssertionError("backend.open() must not be reached")

        def close(self) -> None:
            raise AssertionError("backend.close() must not be reached")

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            raise AssertionError("generate_windows() must not be reached")

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            raise AssertionError("metrics_snapshot() must not be reached")

    # Deprecated Llama profile raises upfront before opening backend.
    bad_profile_cfg = RunConfig(
        input=str(in_path),
        output=str(tmp_path / "out1.parquet"),
        profile="llama-3.1-8b-lora",
        backend="chat",
    )
    with pytest.raises(KeyError, match="llama-3.1-8b-funding-entity-extraction"):
        execute_parquet_pipeline(bad_profile_cfg, backend_override=_PoisonBackend())

    # Invalid max_model_len <= max_tokens raises upfront instead of mutating budget.
    bad_budget_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(tmp_path / "out2.parquet"),
        backend="chat",
        max_model_len=4096,
        max_tokens=4096,
    )
    with pytest.raises(ValueError, match="max_model_len"):
        execute_parquet_pipeline(bad_budget_cfg, backend_override=_PoisonBackend())

    # Eval suite upfront baseline, budget, and profile checks fail before backend.open().
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    single_suite = (V5_EVAL_SUITES[0],)
    (splits_dir / single_suite[0].gold_filename).write_text(
        json.dumps({"row_key": "k1", "funding_statement": "NSF"}) + "\n",
        encoding="utf-8",
    )

    missing_base_cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=tmp_path / "eval_out",
        baselines={"tinker_v5": tmp_path / "no_such_baseline"},
        suites=single_suite,
    )
    with pytest.raises(FileNotFoundError, match="Baseline directory"):
        run_eval_suite(missing_base_cfg, backend_override=_PoisonBackend())

    incomplete_base = tmp_path / "incomplete_base"
    incomplete_base.mkdir()
    incomplete_base_cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=tmp_path / "eval_out",
        baselines={"tinker_v5": incomplete_base},
        suites=single_suite,
    )
    with pytest.raises(FileNotFoundError, match="Missing baseline predictions"):
        run_eval_suite(incomplete_base_cfg, backend_override=_PoisonBackend())

    bad_eval_budget = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=tmp_path / "eval_out",
        backend="chat",
        max_model_len=2048,
        max_tokens=2048,
        suites=single_suite,
    )
    with pytest.raises(ValueError, match="max_model_len"):
        run_eval_suite(bad_eval_budget, backend_override=_PoisonBackend())

    bad_eval_profile = EvalConfig(
        splits_dir=splits_dir,
        eval_dir=tmp_path / "eval_out",
        profile="llama-3.1-8b-lora",
        backend="chat",
        suites=single_suite,
    )
    with pytest.raises(KeyError, match="llama-3.1-8b-funding-entity-extraction"):
        run_eval_suite(bad_eval_profile, backend_override=_PoisonBackend())


def test_verify_eval_gates_fails_on_empty_report_and_missing_suites_or_baselines():
    ok_empty, failures_empty = verify_eval_gates({}, EvalGateThresholds())
    assert ok_empty is False
    assert any("neither suites nor award_ownership" in msg for msg in failures_empty)

    ok_blank, _ = verify_eval_gates({"suites": {}, "award_ownership": {}}, EvalGateThresholds())
    assert ok_blank is False

    partial_report = {
        "suites": {
            "bare/test": {
                "output_quality": {"examples": 100, "schema_valid_arrays": 100},
                "modes": {"balanced": {"funder": {"f1": 0.92}, "award_id": {"f1": 0.90}}},
            }
        }
    }
    ok_missing_suite, failures_suite = verify_eval_gates(
        partial_report,
        EvalGateThresholds(),
        expected_suites=("bare/test", "degraded/test", "award_ownership"),
    )
    assert ok_missing_suite is False
    assert any("degraded/test" in msg for msg in failures_suite)
    assert any("award_ownership" in msg for msg in failures_suite)

    ok_missing_base, failures_base = verify_eval_gates(
        partial_report,
        EvalGateThresholds(),
        expected_suites=("bare/test",),
        expected_baselines=("tinker_v5",),
    )
    assert ok_missing_base is False
    assert any("Missing paired_comparisons for baseline 'tinker_v5'" in msg for msg in failures_base)

    nan_report = {
        "suites": {
            "bare/test": {
                "output_quality": {"examples": 100, "schema_valid_arrays": 100},
                "modes": {"balanced": {"funder": {"f1": float("nan")}, "award_id": {"f1": 0.90}}},
            }
        }
    }
    ok_nan, failures_nan = verify_eval_gates(
        nan_report,
        EvalGateThresholds(),
        expected_suites=("bare/test",),
    )
    assert ok_nan is False
    assert any("non-finite" in msg for msg in failures_nan)


def test_hub_guard_case_insensitive_and_transport_error_retries(tmp_path: Path):
    assert is_protected_cometadata_repo("cometadata/foo") is True
    assert is_protected_cometadata_repo("CoMetadata/foo") is True
    assert is_protected_cometadata_repo("COMETADATA/bar") is True
    assert is_protected_cometadata_repo("  CoMetadata / baz ") is True
    assert is_protected_cometadata_repo("other-org/cometadata") is False

    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")

    spec_mixed = HubUploadSpec(repo_id="CoMetadata/private-staging")
    with pytest.raises(PermissionError, match="cometadata/"):
        commit_artifacts_to_hub({"metrics.json": artifact}, spec_mixed, commit_message="test")

    shard_args = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(tmp_path / "in.parquet"),
            "--push-to-hub",
            "CoMetadata/foo",
        ]
    )
    with pytest.raises(PermissionError, match="cometadata/"):
        funding_entity_parse_hf_job._build_hub_upload_spec(shard_args, "r1")

    # Retry create_repo on OSError and create_commit on httpx.TransportError.
    class _FlakyHfApi:
        def __init__(self) -> None:
            self.repo_calls = 0
            self.commit_calls = 0

        def create_repo(self, **kwargs: Any) -> None:
            self.repo_calls += 1
            if self.repo_calls == 1:
                raise OSError("temporary DNS failure")

        def create_commit(self, **kwargs: Any) -> Any:
            self.commit_calls += 1
            if self.commit_calls == 1:
                raise httpx.ConnectError("reset by peer")
            if self.commit_calls == 2:
                raise OSError("connection aborted")
            return types.SimpleNamespace(
                commit_url="https://huggingface.co/datasets/u/r/commit/ok"
            )

    flaky_api = _FlakyHfApi()
    spec_ok = HubUploadSpec(
        repo_id="private-user/staging",
        max_attempts=5,
        initial_backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    url = commit_artifacts_to_hub(
        {"metrics.json": artifact},
        spec_ok,
        commit_message="retry test",
        api=flaky_api,
    )
    assert url.endswith("/ok")
    assert flaky_api.repo_calls == 2
    assert flaky_api.commit_calls == 3

    # Verify broadened httpx.TransportError retry classification.
    for exc in (
        httpx.WriteError("write broken"),
        httpx.CloseError("close broken"),
        httpx.ProxyError("proxy dropped"),
    ):
        assert _is_retryable(exc) is True
        assert _is_retryable_http_error(exc) is True


def test_managed_vllm_server_close_kills_pgrp_even_when_main_exited(monkeypatch, tmp_path: Path):
    cfg = ServeConfig.for_profile("inkling-2-mini", port=8999)
    srv = ManagedVllmServer(cfg, log_path=tmp_path / "srv.log", auto_wait=False)
    srv._proc = types.SimpleNamespace(pid=424242, poll=lambda: 1)  # type: ignore[assignment]

    killed: list[tuple[int, int]] = []

    def _fake_killpg(pgid: int, sig: int) -> None:
        killed.append((pgid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(runtime.os, "killpg", _fake_killpg)
    srv.close()
    assert killed == [(424242, signal.SIGKILL)]


def test_verify_predictions_parquet_error_policy(tmp_path: Path):
    schema = pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("row_idx", pa.int64()),
            pa.field("extraction_error", pa.list_(pa.string())),
        ]
    )

    def _write_preds(name: str, errors: list[str | None]) -> tuple[Path, set[tuple[str, int]]]:
        rows = [
            {"arxiv_id": f"p{i}", "row_idx": i, "extraction_error": [err]}
            for i, err in enumerate(errors)
        ]
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
        keys = {(f"p{i}", i) for i in range(len(errors))}
        return path, keys

    # 1 ParseError in 100 statements (1%) is allowed.
    p_ok, k_ok = _write_preds("ok_parse", ["ParseError: malformed"] + [None] * 99)
    res = funding_entity_parse_hf_job._verify_predictions_parquet(
        p_ok,
        expected_total_rows=100,
        row_id_fields=["arxiv_id", "row_idx"],
        expected_keys=k_ok,
    )
    assert res["verified"] is True
    assert res["parse_errors"] == 1
    assert res["fatal_errors"] == 0

    # 1 HTTPError in 100 statements fails immediately.
    p_http, k_http = _write_preds("fail_http", ["HTTPError: timeout"] + [None] * 99)
    with pytest.raises(RuntimeError, match="fatal HTTPError/EngineError"):
        funding_entity_parse_hf_job._verify_predictions_parquet(
            p_http,
            expected_total_rows=100,
            row_id_fields=["arxiv_id", "row_idx"],
            expected_keys=k_http,
        )

    # 1 EngineError in 100 statements fails immediately.
    p_eng, k_eng = _write_preds("fail_eng", ["EngineError: worker crash"] + [None] * 99)
    with pytest.raises(RuntimeError, match="fatal HTTPError/EngineError"):
        funding_entity_parse_hf_job._verify_predictions_parquet(
            p_eng,
            expected_total_rows=100,
            row_id_fields=["arxiv_id", "row_idx"],
            expected_keys=k_eng,
        )

    # 3 ParseErrors in 100 statements (3% > 2%) fails.
    p_rate, k_rate = _write_preds("fail_rate", ["ParseError: bad"] * 3 + [None] * 97)
    with pytest.raises(RuntimeError, match="ParseError rate"):
        funding_entity_parse_hf_job._verify_predictions_parquet(
            p_rate,
            expected_total_rows=100,
            row_id_fields=["arxiv_id", "row_idx"],
            expected_keys=k_rate,
        )


def test_ensure_package_on_sys_path_checks_runtime_submodule(monkeypatch):
    def _missing_runtime(name: str):
        if name == "funding_entity_parser.runtime":
            return None
        return object()

    monkeypatch.setattr(importlib.util, "find_spec", _missing_runtime)
    orig_path = list(sys.path)
    orig_modules = {
        k: v
        for k, v in sys.modules.items()
        if k == "funding_entity_parser" or k.startswith("funding_entity_parser.")
    }
    try:
        found1 = funding_entity_parse_hf_job.ensure_package_on_sys_path()
        assert found1 is not None and (found1 / "funding_entity_parser" / "runtime.py").is_file()
    finally:
        sys.path[:] = orig_path
        sys.modules.update(orig_modules)


def test_run_driver_closes_stream_before_backend_close_on_sink_error(monkeypatch, tmp_path: Path):
    in_path = tmp_path / "in.parquet"
    out_path = tmp_path / "out.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": [f"p{i}" for i in range(6)],
                "row_idx": list(range(6)),
                "predicted_statements": [[f"Funded by NSF {i}."] for i in range(6)],
            },
            schema=_list_input_schema(),
        ),
        in_path,
    )

    events: list[str] = []

    class _StreamOrderBackend:
        def open(self) -> None:
            events.append("open")

        def close(self) -> None:
            events.append("backend_close")

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            try:
                for batch in windows:
                    gens = tuple(
                        RawGeneration(
                            unique_idx=req.unique_idx,
                            raw_text="[]",
                            error=None,
                            stop_reason="stop",
                            latency_ms=1.0,
                            prompt_tokens=10,
                            completion_tokens=1,
                        )
                        for req in batch.requests
                    )
                    yield CompletedWindow(window_seq=batch.window_seq, generations=gens)
            finally:
                events.append("stream_close")

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("chat", "mock", "cpu", 0.0, 0.0)

    def _fail_commit(self: WindowedParquetSink, part_seq: int, rows: Sequence[dict[str, Any]]) -> Path:
        raise OSError("No space left on device")

    monkeypatch.setattr(WindowedParquetSink, "commit_window", _fail_commit)

    cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(out_path),
        backend="chat",
        window_max_rows=1,
    )
    t0 = time.monotonic()
    with pytest.raises(OSError, match="No space left on device"):
        execute_parquet_pipeline(cfg, backend_override=_StreamOrderBackend())
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert events == ["open", "stream_close", "backend_close"]

