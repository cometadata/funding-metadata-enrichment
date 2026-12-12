from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import time
import types
from typing import Any, Iterable, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_extractor.backends.vllm_offline import (
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
)
from funding_entity_extractor.eval_runner import V5_EVAL_SUITES, EvalConfig, run_eval_suite
from funding_entity_extractor.models import EncodedRequest, RawGeneration, TokenPrompt
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import (
    AssistantPrefillMode,
    LoopGuardSpec,
    VllmEngineSpec,
    get_profile,
)
from funding_entity_extractor.run_driver import (
    RunConfig,
    _iter_unseen_nonempty_rows,
    _prescan_input_counts,
    execute_parquet_pipeline,
)
from funding_entity_extractor.schema import TextFieldMode
from funding_entity_extractor.tokenization import (
    INKLING_SPECIAL_TOKEN_START,
    InklingControlTokens,
    InklingPromptEncoder,
    NativeH200kOrdinaryBpe,
    TiktokenOrdinaryBpe,
    strip_inkling_envelope,
    strip_inkling_special_token_ids,
)


def _make_byte_tiktoken_bpe(tmp_path: Path) -> TiktokenOrdinaryBpe:
    tiktoken_dir = tmp_path / "tiktoken"
    tiktoken_dir.mkdir(exist_ok=True)
    lines = [f"{base64.b64encode(bytes([i])).decode('ascii')} {i}" for i in range(256)]
    lines.append(f"{base64.b64encode(b'<|end_message|>').decode('ascii')} 200010")
    (tiktoken_dir / "tokenizer.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tok_json = {
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"\s+|\S+"}, "behavior": "Isolated"}
            ],
        }
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    return TiktokenOrdinaryBpe.from_model(tmp_path, num_threads=2)


def test_strip_inkling_special_token_ids_edge_cases():
    ct = InklingControlTokens
    assert strip_inkling_special_token_ids([]) == []
    assert strip_inkling_special_token_ids([10, 20, int(ct.END_MESSAGE), int(ct.END_SAMPLING)]) == [10, 20]
    assert strip_inkling_special_token_ids([int(ct.MESSAGE_MODEL), int(ct.CONTENT_TEXT), 91, 93, int(ct.END_MESSAGE)]) == [91, 93]
    # Closed thinking block discarded cleanly.
    assert strip_inkling_special_token_ids(
        [
            int(ct.MESSAGE_MODEL),
            int(ct.CONTENT_THINKING),
            1, 2, 3,
            int(ct.END_MESSAGE),
            int(ct.MESSAGE_MODEL),
            int(ct.CONTENT_TEXT),
            91, 93,
            int(ct.END_MESSAGE),
        ]
    ) == [91, 93]
    # Multiple thinking blocks discarded.
    assert strip_inkling_special_token_ids(
        [
            int(ct.CONTENT_THINKING), 10, int(ct.END_MESSAGE),
            int(ct.CONTENT_THINKING), 20, int(ct.END_MESSAGE),
            91, 93,
        ]
    ) == [91, 93]
    # Unclosed thinking tail discarded matching _THINKING_BLOCK_RE.
    assert strip_inkling_special_token_ids([int(ct.MESSAGE_MODEL), int(ct.CONTENT_THINKING), 5, 6, 7]) == []
    # Negative or out-of-range special IDs dropped.
    assert strip_inkling_special_token_ids([-1, 0, 42, INKLING_SPECIAL_TOKEN_START, 200500, 99]) == [0, 42, 99]


def test_batch_token_decode_parity_with_envelope_stripping(tmp_path: Path):
    bpe = _make_byte_tiktoken_bpe(tmp_path)
    enc = InklingPromptEncoder(bpe, verify_prefix=False)
    ct = InklingControlTokens

    samples = [
        '[{"funder_name":"NSF","awards":[]}]',
        '[{"funder_name":"日本語 <|content_thinking|> 基金","awards":[]}]',
        "[]",
    ]
    encoded = bpe.encode_ordinary_batch(samples)

    token_batches = [
        [int(ct.MESSAGE_MODEL), int(ct.CONTENT_TEXT), *encoded[0], int(ct.END_MESSAGE), int(ct.END_SAMPLING)],
        [
            int(ct.MESSAGE_MODEL),
            int(ct.CONTENT_THINKING),
            *list(b"internal chain of thought"),
            int(ct.END_MESSAGE),
            int(ct.MESSAGE_MODEL),
            int(ct.CONTENT_TEXT),
            *encoded[1],
            int(ct.END_MESSAGE),
        ],
        [int(ct.MESSAGE_MODEL), int(ct.CONTENT_THINKING), *list(b"unclosed thinking")],
        [*encoded[2], int(ct.END_MESSAGE)],
    ]
    decoded = enc.decode_output_ids_batch(token_batches)
    expected = [
        strip_inkling_envelope(f"<|message_model|><|content_text|>{samples[0]}<|end_message|><|content_model_end_sampling|>"),
        strip_inkling_envelope(f"<|message_model|><|content_thinking|>internal chain of thought<|end_message|><|message_model|><|content_text|>{samples[1]}<|end_message|>"),
        strip_inkling_envelope("<|message_model|><|content_thinking|>unclosed thinking"),
        strip_inkling_envelope(f"{samples[2]}<|end_message|>"),
    ]
    assert decoded == expected
    assert enc.decode_output_ids_batch([]) == []
    assert bpe.decode_ordinary_batch([]) == []

    class _NativeSingle:
        def encode_ordinary(self, text: str) -> list[int]:
            return list(text.encode("utf-8"))

        def decode(self, ids: list[int]) -> str:
            return bytes(ids).decode("utf-8")

    class _NativeBatch:
        def encode_ordinary_batch(self, texts: list[str]) -> list[list[int]]:
            return [list(t.encode("utf-8")) for t in texts]

        def decode_batch(self, batches: list[list[int]]) -> list[str]:
            return [bytes(b).decode("utf-8") for b in batches]

    assert NativeH200kOrdinaryBpe(_NativeSingle()).decode_ordinary_batch([list(b"hi"), []]) == ["hi", ""]
    assert NativeH200kOrdinaryBpe(_NativeBatch()).decode_ordinary_batch([list(b"ok")]) == ["ok"]
    assert NativeH200kOrdinaryBpe(_NativeBatch()).decode_ordinary_batch([]) == []


def _tok_req(uid: int, tokens: tuple[int, ...] = (1, 2, 3)) -> EncodedRequest:
    return EncodedRequest(
        unique_idx=uid,
        statement=f"stmt-{uid}",
        prompt=TokenPrompt(token_ids=tokens, stop_token_ids=(200010, 200006)),
        prompt_token_count=len(tokens),
        max_tokens=128,
        temperature=0.0,
        is_long_context=False,
    )


def test_offline_sync_and_async_batch_detok_final_only_and_strict_sp_signature(
    monkeypatch,
    tmp_path: Path,
):
    bpe = _make_byte_tiktoken_bpe(tmp_path)
    base_enc = InklingPromptEncoder(bpe, verify_prefix=False)
    decode_calls: list[int] = []

    class _CountingEncoder:
        @property
        def prefill_mode(self) -> AssistantPrefillMode:
            return base_enc.prefill_mode

        @property
        def stop_token_ids(self) -> tuple[int, ...]:
            return base_enc.stop_token_ids

        def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
            return base_enc.encode_prompt_ids_batch(statements)

        def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
            return base_enc.count_output_tokens(texts)

        def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
            decode_calls.append(len(token_batches))
            return base_enc.decode_output_ids_batch(token_batches)

    encoder = _CountingEncoder()
    ct = InklingControlTokens
    tok_out_0 = [int(ct.CONTENT_TEXT), *list(b"[]"), int(ct.END_MESSAGE)]
    tok_out_1 = [int(ct.CONTENT_THINKING), *list(b"hmm"), int(ct.END_MESSAGE), *list(b'[{"funder_name":"NSF","awards":[]}]')]

    seen_sp_instances: list[Any] = []

    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(
            self,
            *,
            temperature: float,
            max_tokens: int,
            stop_token_ids: list[int],
            skip_special_tokens: bool = False,
            detokenize: bool = True,
            output_kind: Any = None,
        ) -> None:
            self.temperature = temperature
            self.max_tokens = max_tokens
            self.stop_token_ids = stop_token_ids
            self.skip_special_tokens = skip_special_tokens
            self.detokenize = detokenize
            self.output_kind = output_kind

    class _FakeRequestOutputKind:
        FINAL_ONLY = "FINAL_ONLY_SENTINEL"

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def generate(self, prompts: list[Any], sampling_params: Any, use_tqdm: bool = False):
            seen_sp_instances.append(sampling_params)
            return [
                types.SimpleNamespace(
                    prompt_token_ids=prompts[0].prompt_token_ids,
                    outputs=[types.SimpleNamespace(text="", token_ids=tok_out_0, finish_reason="stop")],
                ),
                types.SimpleNamespace(
                    prompt_token_ids=prompts[1].prompt_token_ids,
                    outputs=[types.SimpleNamespace(text="", token_ids=tok_out_1, finish_reason="stop")],
                ),
            ]

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncLLM:
        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            return cls()

        async def generate(self, *, prompt: Any, sampling_params: Any, request_id: str):
            seen_sp_instances.append(sampling_params)
            toks = tok_out_0 if prompt.prompt_token_ids[0] == 1 else tok_out_1
            yield types.SimpleNamespace(
                prompt_token_ids=prompt.prompt_token_ids,
                outputs=[types.SimpleNamespace(text="", token_ids=toks, finish_reason="stop")],
            )

        def shutdown(self) -> None:
            return None

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    vllm_mod.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    vllm_inputs = types.ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = _FakeTokensPrompt  # type: ignore[attr-defined]
    vllm_sp = types.ModuleType("vllm.sampling_params")
    vllm_sp.RequestOutputKind = _FakeRequestOutputKind  # type: ignore[attr-defined]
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
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", vllm_sp)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", async_llm_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", registry_mod)

    profile = get_profile("inkling-2-mini")
    batch = WindowBatch(0, (_tok_req(0, (1, 2)), _tok_req(1, (2, 3))))

    with OfflineVllmBackend(profile=profile, token_encoder=encoder) as sync_b:
        sync_res = list(sync_b.generate_windows([batch]))
    assert seen_sp_instances[0].detokenize is False
    assert [g.raw_text for g in sync_res[0].generations] == ["[]", '[{"funder_name":"NSF","awards":[]}]']
    assert decode_calls == [2]

    seen_sp_instances.clear()
    decode_calls.clear()
    with OfflineVllmAsyncBackend(profile=profile, token_encoder=encoder) as async_b:
        assert async_b._max_in_flight_windows == 3
        async_res = list(async_b.generate_windows([batch]))
    assert len(seen_sp_instances) == 2
    assert seen_sp_instances[0] is seen_sp_instances[1]  # cached uniform SamplingParams
    assert seen_sp_instances[0].detokenize is False
    assert seen_sp_instances[0].output_kind == "FINAL_ONLY_SENTINEL"
    assert [g.raw_text for g in async_res[0].generations] == ["[]", '[{"funder_name":"NSF","awards":[]}]']
    assert decode_calls == [2]  # one batched decode call for the whole window

    # Strict SamplingParams without detokenize or output_kind must not raise TypeError.
    class _StrictSamplingParams:
        def __init__(
            self,
            *,
            temperature: float,
            max_tokens: int,
            stop_token_ids: list[int],
            skip_special_tokens: bool = False,
        ) -> None:
            self.temperature = temperature

    vllm_mod.SamplingParams = _StrictSamplingParams  # type: ignore[attr-defined]
    with OfflineVllmAsyncBackend(profile=profile, token_encoder=encoder) as strict_b:
        strict_res = list(strict_b.generate_windows([batch]))
    assert [g.raw_text for g in strict_res[0].generations] == ["[]", '[{"funder_name":"NSF","awards":[]}]']

    # Loop guard enabled disables detokenize=False.
    vllm_mod.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    seen_sp_instances.clear()
    guard_eng = VllmEngineSpec(loop_guard=LoopGuardSpec(enabled=True))
    with OfflineVllmAsyncBackend(profile=profile, engine=guard_eng, token_encoder=encoder) as lg_b:
        list(lg_b.generate_windows([batch]))
    assert seen_sp_instances[0].detokenize is True


def test_inference_wall_seconds_excludes_open_and_close_sleep(tmp_path: Path):
    class _SlowLifecycleBackend:
        def open(self) -> None:
            time.sleep(0.15)

        def close(self) -> None:
            time.sleep(0.25)

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                gens = tuple(
                    RawGeneration(
                        unique_idx=req.unique_idx,
                        raw_text="[]",
                        error=None,
                        stop_reason="stop",
                        latency_ms=1.0,
                        prompt_tokens=req.prompt_token_count,
                        completion_tokens=2,
                    )
                    for req in batch.requests
                )
                yield CompletedWindow(window_seq=batch.window_seq, generations=gens)

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline", "mock", "Mock H200", 1000.0, 0.15)

    class _MinimalEncoder:
        @property
        def prefill_mode(self) -> AssistantPrefillMode:
            return AssistantPrefillMode.DIRECT_TEXT

        @property
        def stop_token_ids(self) -> tuple[int, ...]:
            return (200010, 200006)

        def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
            return [(1, 2, 3) for _ in statements]

        def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
            return [1 for _ in texts]

        def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
            return ["[]" for _ in token_batches]

    in_path = tmp_path / "in.parquet"
    out_path = tmp_path / "out.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["p1"],
                "row_idx": [0],
                "predicted_statements": [["Funded by NSF."]],
            },
            schema=pa.schema(
                [
                    pa.field("arxiv_id", pa.string()),
                    pa.field("row_idx", pa.int64()),
                    pa.field("predicted_statements", pa.list_(pa.string())),
                ]
            ),
        ),
        in_path,
    )
    tel = execute_parquet_pipeline(
        RunConfig.for_profile("inkling-2-mini", input=str(in_path), output=str(out_path)),
        token_encoder=_MinimalEncoder(),
        backend_override=_SlowLifecycleBackend(),
    )
    assert tel.wall_seconds >= 0.35
    assert 0.0 < tel.inference_wall_seconds < 0.15
    assert tel.to_dict()["inference_wall_seconds"] == pytest.approx(tel.inference_wall_seconds)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    suite = V5_EVAL_SUITES[0]
    (splits_dir / suite.gold_filename).write_text(
        json.dumps({"row_key": "k1", "funding_statement": "Funded by NSF."}) + "\n",
        encoding="utf-8",
    )
    rep = run_eval_suite(
        EvalConfig.for_profile(
            "inkling-2-mini",
            splits_dir=splits_dir,
            eval_dir=tmp_path / "eval_out",
            suites=(suite,),
        ),
        token_encoder=_MinimalEncoder(),
        backend_override=_SlowLifecycleBackend(),
    )
    assert rep.wall_seconds >= 0.35
    assert 0.0 < rep.inference_wall_seconds < 0.15
    assert rep.to_dict()["inference_wall_seconds"] == pytest.approx(rep.inference_wall_seconds)


def test_vectorized_prescan_and_row_iteration_scalar_and_list_modes(tmp_path: Path):
    # LIST_OF_STRINGS fast path (all list elements non-empty) + fallback path (null/empty elems).
    list_fast = tmp_path / "list_fast.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["a", "b", "c", "d"],
                "row_idx": [0, 1, 2, 3],
                "predicted_statements": [["S1"], [], None, ["S2", "S3"]],
            },
            schema=pa.schema(
                [
                    pa.field("arxiv_id", pa.string()),
                    pa.field("row_idx", pa.int64()),
                    pa.field("predicted_statements", pa.list_(pa.string())),
                ]
            ),
        ),
        list_fast,
    )
    assert _prescan_input_counts(
        list_fast,
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
        row_id_fields=("arxiv_id", "row_idx"),
        completed_keys=frozenset(),
    ) == (2, 0, 2)
    assert _prescan_input_counts(
        list_fast,
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
        row_id_fields=("arxiv_id", "row_idx"),
        completed_keys=frozenset({("a", 0)}),
    ) == (2, 1, 1)
    assert [
        r["arxiv_id"]
        for r in _iter_unseen_nonempty_rows(
            list_fast,
            text_field="predicted_statements",
            mode=TextFieldMode.LIST_OF_STRINGS,
            row_id_fields=("arxiv_id", "row_idx"),
            completed_keys=frozenset({("a", 0)}),
        )
    ] == ["d"]

    list_mixed = tmp_path / "list_mixed.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["a", "b", "c", "d"],
                "row_idx": [0, 1, 2, 3],
                "predicted_statements": [[None], [None, ""], ["", "ok"], []],
            },
            schema=pa.schema(
                [
                    pa.field("arxiv_id", pa.string()),
                    pa.field("row_idx", pa.int64()),
                    pa.field("predicted_statements", pa.list_(pa.string())),
                ]
            ),
        ),
        list_mixed,
    )
    assert _prescan_input_counts(
        list_mixed,
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
        row_id_fields=("arxiv_id", "row_idx"),
        completed_keys=frozenset(),
    ) == (1, 0, 1)
    assert [
        r["arxiv_id"]
        for r in _iter_unseen_nonempty_rows(
            list_mixed,
            text_field="predicted_statements",
            mode=TextFieldMode.LIST_OF_STRINGS,
            row_id_fields=("arxiv_id", "row_idx"),
            completed_keys=frozenset(),
        )
    ] == ["c"]

    scalar_path = tmp_path / "scalar.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["a", "b", "c", "d"],
                "row_idx": [0, 1, 2, 3],
                "stmt": ["hello", "", None, "world"],
            }
        ),
        scalar_path,
    )
    assert _prescan_input_counts(
        scalar_path,
        text_field="stmt",
        mode=TextFieldMode.SCALAR_STRING,
        row_id_fields=("arxiv_id", "row_idx"),
        completed_keys=frozenset({("a", 0)}),
    ) == (2, 1, 1)
