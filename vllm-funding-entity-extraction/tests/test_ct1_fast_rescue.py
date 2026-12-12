from __future__ import annotations

import base64
from dataclasses import replace
import json
from pathlib import Path
import sys
import types
from typing import Any, Sequence

import pytest

from funding_entity_extractor.backends.vllm_offline import (
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
    _ct1_fast_pass_max_tokens,
    _finalize_ct1_rescued_generation,
    _is_valid_ct1_text,
    _needs_ct1_rescue,
)
from funding_entity_extractor.codecs import (
    CompactTupleV1Codec,
    decode_ct1_to_dicts,
    encode_funders_to_ct1,
    salvage_truncated_ct1,
)
from funding_entity_extractor.models import EncodedRequest, RawGeneration, TokenPrompt
from funding_entity_extractor.planner import (
    WindowBatch,
    WindowLimits,
    WindowPlanner,
    finalize_window_outputs,
)
from funding_entity_extractor.profiles import (
    AssistantPrefillMode,
    TokenBudget,
    get_profile,
)
from funding_entity_extractor.tokenization import (
    InklingControlTokens,
    InklingPromptEncoder,
    TiktokenOrdinaryBpe,
)


def _award(
    ids: list[str] | None = None,
    scheme: list[str] | None = None,
    title: list[str] | None = None,
) -> dict[str, list[str]]:
    return {
        "award_ids": list(ids or []),
        "funding_scheme": list(scheme or []),
        "award_title": list(title or []),
    }


def _funder(name: str | None, awards: list[dict[str, list[str]]]) -> dict[str, Any]:
    return {"funder_name": name, "awards": awards}


def _tok_req(
    uid: int,
    *,
    prompt_len: int = 128,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    stop_ids: tuple[int, ...] = (200010, 200006),
    statement: str | None = None,
) -> EncodedRequest:
    # Put uid in token 0 so fake engines can route per request deterministically.
    tokens = (uid + 1,) + (7,) * max(0, prompt_len - 1)
    return EncodedRequest(
        unique_idx=uid,
        statement=statement or f"stmt-{uid}",
        prompt=TokenPrompt(token_ids=tokens, stop_token_ids=stop_ids),
        prompt_token_count=len(tokens),
        max_tokens=max_tokens,
        temperature=temperature,
        is_long_context=prompt_len >= 4096,
    )


def _make_byte_encoder(tmp_path: Path) -> InklingPromptEncoder:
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
    bpe = TiktokenOrdinaryBpe.from_model(tmp_path, num_threads=2)
    return InklingPromptEncoder(bpe, verify_prefix=False)


def _encode_bytes_as_tokens(text: str) -> list[int]:
    return [
        int(InklingControlTokens.CONTENT_TEXT),
        *list(text.encode("utf-8")),
        int(InklingControlTokens.END_MESSAGE),
    ]


# ---------------------------------------------------------------------------
# 1. Pure salvage_truncated_ct1 tests
# ---------------------------------------------------------------------------


def test_salvage_truncated_ct1_already_valid_and_empty():
    valid = '[["NSF","DMS-1234567"],["NIH",["R01-1","R01-2"]]]'
    assert salvage_truncated_ct1(valid) == valid
    assert salvage_truncated_ct1(f"  {valid} \n") == valid
    assert salvage_truncated_ct1(f"<|message_model|><|content_text|>{valid}<|end_message|>") == valid
    assert salvage_truncated_ct1("[]") == "[]"
    assert salvage_truncated_ct1("  <|content_text|>[]<|end_message|>  ") == "[]"
    assert salvage_truncated_ct1("[] trailing garbage text") is None


def test_salvage_truncated_ct1_mid_award_multi_funder():
    truncated = (
        '[["NSF","DMS-1"],'
        '["NIH",[[["R01-1"],["Grant"],["Title"]]]],'
        '["DOE",["DE-SC00'
    )
    salvaged = salvage_truncated_ct1(truncated)
    assert salvaged == '[["NSF","DMS-1"],["NIH",[[["R01-1"],["Grant"],["Title"]]]]]'
    assert decode_ct1_to_dicts(salvaged) == [
        _funder("NSF", [_award(["DMS-1"])]),
        _funder("NIH", [_award(["R01-1"], ["Grant"], ["Title"])]),
    ]


def test_salvage_truncated_ct1_deduplicates_30x_repetition_loop():
    repeated_record = '["National Science Foundation","DMS-2024001"]'
    looped = "[" + ",".join([repeated_record] * 30) + ',["National Science Foundation","DMS-202'
    salvaged = salvage_truncated_ct1(looped)
    assert salvaged == '[["National Science Foundation","DMS-2024001"]]'
    assert decode_ct1_to_dicts(salvaged) == [
        _funder("National Science Foundation", [_award(["DMS-2024001"])])
    ]

    # Alternating two-funder loop collapses while preserving first-seen order.
    alt_loop = (
        "["
        + ",".join(['["NSF","A1"]', '["NIH","B2"]'] * 15)
        + ',["NSF","A'
    )
    assert salvage_truncated_ct1(alt_loop) == '[["NSF","A1"],["NIH","B2"]]'


def test_salvage_truncated_ct1_escaped_quotes_and_brackets_in_names():
    # Funder name contains escaped quotes, literal square brackets, and trailing escaped backslash.
    escaped_rec = '["Center \\"Alpha\\" [2024] \\\\","GR-1"]'
    second_rec = '["Inst [Beta] \\"B\\"",[[["A-1"],["Scheme [X]"],["Title \\"Y\\""]]]]'
    truncated = f"[{escaped_rec},{second_rec},[\"Broken \\\"Name\\\" [99"

    salvaged = salvage_truncated_ct1(truncated)
    assert salvaged is not None
    decoded = decode_ct1_to_dicts(salvaged)
    assert decoded == [
        _funder('Center "Alpha" [2024] \\', [_award(["GR-1"])]),
        _funder(
            'Inst [Beta] "B"',
            [_award(["A-1"], ["Scheme [X]"], ['Title "Y"'])],
        ),
    ]


def test_salvage_truncated_ct1_stops_at_corrupted_record_and_rejects_garbage():
    # Stop at the first invalid record; do not skip past corruption.
    corrupted_mid = '[["NSF","1"],[12345],["NIH","2"]]'
    assert salvage_truncated_ct1(corrupted_mid) == '[["NSF","1"]]'

    # Stop at non-comma delimiter between records.
    bad_delim = '[["NSF","1"] ["NIH","2"]]'
    assert salvage_truncated_ct1(bad_delim) == '[["NSF","1"]]'

    # Completely invalid non-CT1 garbage returns None.
    for garbage in (
        "",
        "   ",
        "not json at all",
        '{"funder_name": "NSF"}',
        '["NSF", "DMS-1"]',
        "[",
        "[[",
        "[[]]",
        "[[123]]",
        '[["NSF", "truncated_never_closed',
        "<|content_thinking|>still thinking forever",
    ):
        assert salvage_truncated_ct1(garbage) is None


# ---------------------------------------------------------------------------
# 2. Pure helper unit tests
# ---------------------------------------------------------------------------


def test_ct1_fast_pass_max_tokens_three_bucket_quantization(
    monkeypatch: pytest.MonkeyPatch,
):
    # Default proportional mode (INKLING_CT1_PROPORTIONAL_PASS1 unset -> "1"):
    # body = max(8, prompt_len - 64) -> 80/128/224/352/512.
    monkeypatch.delenv("INKLING_CT1_PROPORTIONAL_PASS1", raising=False)
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=64, max_tokens=1536, temperature=0.0)) == 80
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=88, max_tokens=1536, temperature=0.0)) == 80
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=89, max_tokens=1536, temperature=0.0)) == 128
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=112, max_tokens=1536, temperature=0.0)) == 128
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=113, max_tokens=1536, temperature=0.0)) == 224
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=160, max_tokens=1536, temperature=0.0)) == 224
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=161, max_tokens=4096, temperature=0.0)) == 352
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=256, max_tokens=4096, temperature=0.0)) == 352
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=257, max_tokens=1536, temperature=0.0)) == 512
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=2048, max_tokens=4096, temperature=0.0)) == 512

    # Warmup / smaller budgets stay untouched.
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=128, max_tokens=24, temperature=0.0)) == 24
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=128, max_tokens=128, temperature=0.0)) == 128
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=300, max_tokens=200, temperature=0.0)) == 200
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=700, max_tokens=400, temperature=0.0)) == 400

    # Non-zero temperature stays untouched.
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=128, max_tokens=1536, temperature=0.2)) == 1536
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=900, max_tokens=2048, temperature=0.7)) == 2048

    # INKLING_CT1_PROPORTIONAL_PASS1=0 restores legacy 128/256/512 buckets.
    monkeypatch.setenv("INKLING_CT1_PROPORTIONAL_PASS1", "0")
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=64, max_tokens=1536, temperature=0.0)) == 128
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=256, max_tokens=4096, temperature=0.0)) == 128
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=257, max_tokens=1536, temperature=0.0)) == 256
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=512, max_tokens=4096, temperature=0.0)) == 256
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=513, max_tokens=1536, temperature=0.0)) == 512
    assert _ct1_fast_pass_max_tokens(_tok_req(0, prompt_len=2048, max_tokens=4096, temperature=0.0)) == 512


def test_needs_ct1_rescue_and_finalize_helpers():
    assert _is_valid_ct1_text("[]") is True
    assert _is_valid_ct1_text('[["NSF","1"]]') is True
    assert _is_valid_ct1_text('[["NSF","1') is False
    assert _is_valid_ct1_text("not json") is False

    req = _tok_req(0, prompt_len=100, max_tokens=1536, temperature=0.0)
    fast_cap = _ct1_fast_pass_max_tokens(req)
    assert fast_cap == 128

    # Clean valid CT1 does not trigger rescue.
    ok_gen = RawGeneration(0, '[["NSF","1"]]', None, "stop", 1.5, 100, 12)
    assert _needs_ct1_rescue(req, ok_gen, fast_cap) is False

    # Engine errors are never masked by rescue.
    err_gen = RawGeneration(0, "", "EngineError: boom", "error", 2.0, 100, 0)
    assert _needs_ct1_rescue(req, err_gen, fast_cap) is False

    # Clean non-looping output hitting length under fast cap triggers pure-greedy Pass-2.
    len_gen = RawGeneration(0, '[["NSF","1"],["NIH","R01', None, "length", 5.0, 100, 128)
    assert _needs_ct1_rescue(req, len_gen, fast_cap) is True

    # Looped length-truncated output does NOT trigger Pass-2 (salvaged immediately on CPU).
    loop_text = "[" + ",".join(['["NSF","DMS-999"]'] * 6) + ',["NSF","D'
    loop_gen = RawGeneration(0, loop_text, None, "length", 5.0, 100, 128)
    assert _needs_ct1_rescue(req, loop_gen, fast_cap) is False

    # Syntax glitch with stop_reason != "length" does NOT trigger Pass-2 (salvaged on CPU).
    syntax_gen = RawGeneration(0, '[["NSF","1', None, "stop", 2.0, 100, 18)
    assert _needs_ct1_rescue(req, syntax_gen, fast_cap) is False

    # Corner case: req.max_tokens <= fast_max_tokens does NOT trigger Pass-2 (salvaged on CPU).
    small_req = _tok_req(1, prompt_len=100, max_tokens=128, temperature=0.0)
    small_fast = _ct1_fast_pass_max_tokens(small_req)
    assert small_fast == 128
    bad_small_gen = RawGeneration(1, '[["NSF","1', None, "length", 2.0, 100, 128)
    assert _needs_ct1_rescue(small_req, bad_small_gen, small_fast) is False

    # Finalize prefers valid Pass 2 and sums tokens/latency honestly.
    gen2_ok = RawGeneration(0, '[["NSF","1"],["NIH","2"]]', None, "stop", 7.5, 100, 34)
    merged = _finalize_ct1_rescued_generation(req, len_gen, gen2_ok)
    assert merged.raw_text == '[["NSF","1"],["NIH","2"]]'
    assert merged.error is None
    assert merged.stop_reason == "stop"
    assert merged.completion_tokens == 128 + 34
    assert merged.latency_ms == pytest.approx(12.5)

    # Finalize falls back to Pass-1 salvage when Pass 2 errors, keeping gen1 stop_reason.
    gen1_partial = RawGeneration(0, '[["NSF","1"],["NIH","trun', None, "length", 4.0, 100, 128)
    gen2_err = RawGeneration(0, "", "EngineError: timeout", "error", 3.0, 100, 0)
    salvaged_from_p1 = _finalize_ct1_rescued_generation(req, gen1_partial, gen2_err)
    assert salvaged_from_p1.raw_text == '[["NSF","1"]]'
    assert salvaged_from_p1.error is None
    assert salvaged_from_p1.stop_reason == "length"
    assert salvaged_from_p1.prompt_tokens == req.prompt_token_count
    assert salvaged_from_p1.completion_tokens == 128
    assert salvaged_from_p1.latency_ms == pytest.approx(7.0)

    # Finalize preserves raw un-salvageable text so downstream reports ParseError instead of fabricating "[]".
    gen1_garbage = RawGeneration(0, "nonsense", None, "stop", 1.0, 100, 10)
    gen2_garbage = RawGeneration(0, "more nonsense", None, "stop", 2.0, 100, 15)
    fallback_raw = _finalize_ct1_rescued_generation(req, gen1_garbage, gen2_garbage)
    assert fallback_raw.raw_text == "more nonsense"
    assert fallback_raw.error is None
    assert fallback_raw.stop_reason == "stop"
    assert fallback_raw.completion_tokens == 25
    assert fallback_raw.latency_ms == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 3. Sync & Async vLLM backend integration tests with lightweight stubs
# ---------------------------------------------------------------------------


def _install_fake_vllm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    respond_fn: Any,
    reject_repetition_penalty: bool = False,
    support_repetition_penalty_kwarg: bool = True,
) -> dict[str, Any]:
    """Install fake vllm sync/async modules capturing every SamplingParams call."""
    records: dict[str, Any] = {
        "sync_calls": [],
        "async_calls": [],
        "sp_instances": [],
    }

    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    if support_repetition_penalty_kwarg:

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
                repetition_penalty: float | None = None,
            ) -> None:
                self.temperature = temperature
                self.max_tokens = max_tokens
                self.stop_token_ids = stop_token_ids
                self.skip_special_tokens = skip_special_tokens
                self.detokenize = detokenize
                self.output_kind = output_kind
                self.repetition_penalty = repetition_penalty
                records["sp_instances"].append(self)

    else:

        class _FakeSamplingParams:  # type: ignore[no-redef]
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
                self.repetition_penalty = None
                records["sp_instances"].append(self)

    class _FakeRequestOutputKind:
        FINAL_ONLY = "FINAL_ONLY_SENTINEL"

    def _make_req_output(prompt: _FakeTokensPrompt, sp: Any) -> Any:
        if reject_repetition_penalty and getattr(sp, "repetition_penalty", None) is not None:
            raise ValueError("Speculative decoding does not support repetition_penalty")
        uid = prompt.prompt_token_ids[0] - 1
        text, finish_reason, comp_tok_count = respond_fn(uid, sp)
        if getattr(sp, "detokenize", True) is False:
            tok_ids = _encode_bytes_as_tokens(text)
            if comp_tok_count is not None and len(tok_ids) < comp_tok_count:
                # Pad with harmless trailing stop token IDs (stripped by decode_output_ids_batch).
                tok_ids = tok_ids + [int(InklingControlTokens.END_MESSAGE)] * (
                    comp_tok_count - len(tok_ids)
                )
            comp_text = ""
        else:
            tok_ids = [1] * (comp_tok_count if comp_tok_count is not None else max(1, len(text)))
            comp_text = text
        return types.SimpleNamespace(
            prompt_token_ids=prompt.prompt_token_ids,
            outputs=[
                types.SimpleNamespace(
                    text=comp_text,
                    token_ids=tok_ids,
                    finish_reason=finish_reason,
                )
            ],
        )

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def generate(self, prompts: list[Any], sampling_params: Any, use_tqdm: bool = False):
            records["sync_calls"].append(
                {
                    "num_prompts": len(prompts),
                    "uids": [p.prompt_token_ids[0] - 1 for p in prompts],
                    "sampling_params": sampling_params,
                }
            )
            if isinstance(sampling_params, list):
                sp_list = sampling_params
            else:
                sp_list = [sampling_params] * len(prompts)
            return [_make_req_output(p, sp) for p, sp in zip(prompts, sp_list, strict=True)]

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncLLM:
        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            return cls()

        async def generate(self, *, prompt: Any, sampling_params: Any, request_id: str):
            records["async_calls"].append(
                {
                    "uid": prompt.prompt_token_ids[0] - 1,
                    "request_id": request_id,
                    "sampling_params": sampling_params,
                }
            )
            yield _make_req_output(prompt, sampling_params)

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
    return records


def _ct1_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "ct1_model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "wire_codec.json").write_text(
        '{"wire_codec": "ct1", "prompt_template": "ct1_b64"}\n',
        encoding="utf-8",
    )
    return model_dir


@pytest.mark.parametrize("backend_kind", ["sync", "async"])
def test_ct1_fast_pass_zero_rescue_when_valid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend_kind: str,
):
    encoder = _make_byte_encoder(tmp_path)
    model_dir = _ct1_model_dir(tmp_path)
    profile = get_profile("inkling-2-mini")

    def respond(uid: int, sp: Any) -> tuple[str, str, int]:
        return (f'[["Funder-{uid}","ID-{uid}"]]', "stop", 18)

    rec = _install_fake_vllm(monkeypatch, respond_fn=respond)
    batch = WindowBatch(
        0,
        (
            _tok_req(0, prompt_len=90, max_tokens=1536),
            _tok_req(1, prompt_len=100, max_tokens=1536),
            _tok_req(2, prompt_len=112, max_tokens=4096),
        ),
    )

    backend_cls = OfflineVllmBackend if backend_kind == "sync" else OfflineVllmAsyncBackend
    with backend_cls(
        profile=profile,
        model_path_or_repo=str(model_dir),
        token_encoder=encoder,
    ) as backend:
        assert backend._wire_codec == "ct1"
        windows = list(backend.generate_windows([batch]))

    assert len(windows) == 1
    gens = windows[0].generations
    assert [g.raw_text for g in gens] == [
        '[["Funder-0","ID-0"]]',
        '[["Funder-1","ID-1"]]',
        '[["Funder-2","ID-2"]]',
    ]
    assert all(g.error is None and g.stop_reason == "stop" for g in gens)

    if backend_kind == "sync":
        # Exactly 1 generate call (0 Pass-2 calls), uniform SamplingParams with max_tokens=128 and detokenize=False.
        assert len(rec["sync_calls"]) == 1
        sp = rec["sync_calls"][0]["sampling_params"]
        assert not isinstance(sp, list)
        assert sp.max_tokens == 128
        assert sp.temperature == 0.0
        assert sp.detokenize is False
        assert sp.repetition_penalty is None
    else:
        # Exactly 3 Pass-1 requests (0 Pass-2 calls), all sharing 1 cached SamplingParams(max_tokens=128).
        assert len(rec["async_calls"]) == 3
        sps = [c["sampling_params"] for c in rec["async_calls"]]
        assert sps[0] is sps[1] is sps[2]
        assert sps[0].max_tokens == 128
        assert sps[0].temperature == 0.0
        assert sps[0].detokenize is False
        assert sps[0].output_kind == "FINAL_ONLY_SENTINEL"
        assert sps[0].repetition_penalty is None


@pytest.mark.parametrize("backend_kind", ["sync", "async"])
def test_ct1_legitimate_long_output_rescued_pure_greedy_zero_draft_logits_poisoning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend_kind: str,
):
    encoder = _make_byte_encoder(tmp_path)
    model_dir = _ct1_model_dir(tmp_path)
    profile = get_profile("inkling-2-mini")

    fifteen_funders = [
        _funder(f"Agency-{i}", [_award([f"G-{i:03d}"])]) for i in range(15)
    ]
    full_ct1 = encode_funders_to_ct1(fifteen_funders)
    truncated_pass1 = full_ct1[:110]  # cut mid-record at 128-token Pass-1 cap (non-looping)

    def respond(uid: int, sp: Any) -> tuple[str, str, int]:
        # Pure greedy invariant: NEVER pass repetition_penalty or nonzero temperature!
        assert sp.temperature == 0.0
        assert sp.repetition_penalty is None
        if uid == 0:
            return ('[["NSF","DMS-1"]]', "stop", 24)
        if uid in (1, 2):
            if sp.max_tokens <= 352:
                return (truncated_pass1, "length", 352)
            return (full_ct1, "stop", 410)
        raise AssertionError(f"Unexpected uid {uid}")

    rec = _install_fake_vllm(
        monkeypatch,
        respond_fn=respond,
        reject_repetition_penalty=True,
    )
    batch = WindowBatch(
        0,
        (
            _tok_req(0, prompt_len=150, max_tokens=1536),
            _tok_req(1, prompt_len=200, max_tokens=1536),  # rescue max_tokens -> 512 bucket
            _tok_req(2, prompt_len=244, max_tokens=4096),  # rescue max_tokens -> 1024 bucket
        ),
    )

    backend_cls = OfflineVllmBackend if backend_kind == "sync" else OfflineVllmAsyncBackend
    with backend_cls(
        profile=profile,
        model_path_or_repo=str(model_dir),
        token_encoder=encoder,
    ) as backend:
        windows = list(backend.generate_windows([batch]))

    gens = windows[0].generations
    assert gens[0].raw_text == '[["NSF","DMS-1"]]'
    assert gens[0].completion_tokens == 24

    for idx in (1, 2):
        assert gens[idx].raw_text == full_ct1
        assert gens[idx].error is None
        assert gens[idx].stop_reason == "stop"
        assert decode_ct1_to_dicts(gens[idx].raw_text) == fifteen_funders
        assert gens[idx].completion_tokens == 352 + 410

    if backend_kind == "sync":
        assert len(rec["sync_calls"]) == 2
        assert rec["sync_calls"][0]["uids"] == [0, 1, 2]
        pass1_sps = rec["sync_calls"][0]["sampling_params"]
        assert isinstance(pass1_sps, list) and [sp.max_tokens for sp in pass1_sps] == [224, 352, 352]
        assert pass1_sps[1] is pass1_sps[2]
        assert rec["sync_calls"][1]["uids"] == [1, 2]
        rescue_sps = rec["sync_calls"][1]["sampling_params"]
        assert isinstance(rescue_sps, list) and len(rescue_sps) == 2
        assert [sp.max_tokens for sp in rescue_sps] == [512, 1024]
        assert all(sp.temperature == 0.0 for sp in rescue_sps)
        assert all(sp.repetition_penalty is None for sp in rescue_sps)
        assert all(sp.detokenize is False for sp in rescue_sps)
    else:
        assert len(rec["async_calls"]) == 5  # 3 Pass-1 + 2 Pass-2
        rescue_calls = [c for c in rec["async_calls"] if c["request_id"].startswith("w-rescue-")]
        assert sorted(c["uid"] for c in rescue_calls) == [1, 2]
        by_uid = {c["uid"]: c["sampling_params"] for c in rescue_calls}
        assert by_uid[1].max_tokens == 512
        assert by_uid[2].max_tokens == 1024
        assert by_uid[1].temperature == 0.0
        assert by_uid[2].temperature == 0.0
        assert by_uid[1].repetition_penalty is None
        assert by_uid[2].repetition_penalty is None
        assert by_uid[1].detokenize is False
        assert by_uid[1].output_kind == "FINAL_ONLY_SENTINEL"


@pytest.mark.parametrize("backend_kind", ["sync", "async"])
def test_ct1_loops_syntax_errors_and_small_cap_salvaged_instantly_with_zero_pass2_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend_kind: str,
):
    encoder = _make_byte_encoder(tmp_path)
    model_dir = _ct1_model_dir(tmp_path)
    profile = get_profile("inkling-2-mini")

    looped_pass1 = "[" + ",".join(['["NSF","DMS-999"]'] * 6) + ',["NSF","D'
    assert len(_encode_bytes_as_tokens(looped_pass1)) <= 128

    def respond(uid: int, sp: Any) -> tuple[str, str, int]:
        assert sp.temperature == 0.0
        assert sp.repetition_penalty is None
        if uid == 0:
            # Periodic greedy tail loop at fast cap -> instant CPU salvage (0 Pass-2 GPU calls!).
            return (looped_pass1, "length", 128)
        if uid == 1:
            # Syntax glitch / non-CT1 garbage on stop -> instant CPU salvage to "[]" (0 Pass-2 calls!).
            return ("garbage output pass 1", "stop", 30)
        if uid == 2:
            # Corner case: req.max_tokens (128) <= fast_max_tokens (128) -> instant CPU salvage (0 Pass-2 calls!).
            return ('[["DOE","DE-1"],["NIH","trun', "length", 128)
        raise AssertionError(f"Unexpected uid {uid}")

    rec = _install_fake_vllm(monkeypatch, respond_fn=respond)

    # Plan through WindowPlanner so we verify end-to-end finalize_window_outputs(..., wire_codec="ct1").
    planner = WindowPlanner(
        budget=TokenBudget(max_model_len=4096, max_output_tokens=1536, min_output_reserve=64),
        limits=WindowLimits(enable_ljf_sort=False),
        token_encoder=encoder,
        prompt_template="ct1_b64",
    )
    planned = planner.plan_flat_statements(["stmt-loop", "stmt-garbage", "stmt-small-cap"])
    reqs = (
        _tok_req(0, prompt_len=120, max_tokens=1536, statement=planned.batch.requests[0].statement),
        _tok_req(1, prompt_len=120, max_tokens=1536, statement=planned.batch.requests[1].statement),
        _tok_req(2, prompt_len=120, max_tokens=128, statement=planned.batch.requests[2].statement),
    )
    planned_patched = replace(planned, batch=WindowBatch(0, reqs))

    backend_cls = OfflineVllmBackend if backend_kind == "sync" else OfflineVllmAsyncBackend
    with backend_cls(
        profile=profile,
        model_path_or_repo=str(model_dir),
        token_encoder=encoder,
    ) as backend:
        windows = list(backend.generate_windows([planned_patched.batch]))

    # ZERO Pass-2 GPU calls for loops, syntax errors, and small-cap requests!
    if backend_kind == "sync":
        assert len(rec["sync_calls"]) == 1
    else:
        assert len(rec["async_calls"]) == 3
        assert not any(c["request_id"].startswith("w-rescue-") for c in rec["async_calls"])

    gens = windows[0].generations
    assert gens[0].raw_text == '[["NSF","DMS-999"]]'
    assert gens[0].error is None
    assert gens[0].stop_reason == "length"
    assert gens[0].prompt_tokens == 120
    assert gens[0].completion_tokens == 128
    assert gens[1].raw_text == "garbage output pass 1"
    assert gens[1].error is None
    assert gens[1].stop_reason == "stop"
    assert gens[1].prompt_tokens == 120
    assert gens[1].completion_tokens == 30
    assert gens[2].raw_text == '[["DOE","DE-1"]]'
    assert gens[2].error is None
    assert gens[2].stop_reason == "length"
    assert gens[2].prompt_tokens == 120
    assert gens[2].completion_tokens == 128

    _, parsed = finalize_window_outputs(
        planned_patched,
        gens,
        strip_inkling_envelope=True,
        wire_codec="ct1",
    )
    assert parsed[0].error is None and parsed[0].strict_json_ok is True
    assert parsed[1].error is not None and parsed[1].error.startswith("ParseError:")
    assert parsed[1].funders_dicts is None and parsed[1].strict_json_ok is False
    assert parsed[2].error is None and parsed[2].strict_json_ok is True
    assert parsed[0].funders_dicts == [_funder("NSF", [_award(["DMS-999"])])]
    assert parsed[2].funders_dicts == [_funder("DOE", [_award(["DE-1"])])]


@pytest.mark.parametrize("backend_kind", ["sync", "async"])
def test_ct1_mixed_window_salvages_loop_locally_and_runs_pure_greedy_pass2_only_for_clean_long(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend_kind: str,
):
    encoder = _make_byte_encoder(tmp_path)
    model_dir = _ct1_model_dir(tmp_path)
    profile = get_profile("inkling-2-mini")
    looped_pass1 = "[" + ",".join(['["NSF","DMS-999"]'] * 6) + ',["NSF","D'

    def respond(uid: int, sp: Any) -> tuple[str, str, int]:
        assert sp.temperature == 0.0
        assert sp.repetition_penalty is None
        if uid == 0:
            # Looped output (prompt_len=100 -> proportional cap 128) -> instant CPU salvage, NEVER in Pass-2.
            assert sp.max_tokens == 128
            return (looped_pass1, "length", 128)
        if uid == 1:
            # Clean long output (prompt_len=244 -> proportional cap 352) -> Pass-2 pure greedy at 1024!
            if sp.max_tokens == 352:
                return ('[["NSF","1"],["NIH","R01-GM', "length", 352)
            assert sp.max_tokens == 1024
            return ('[["NSF","1"],["NIH","R01-GM12345"]]', "stop", 320)
        if uid == 2:
            # Long prompt (>256 -> proportional cap 512) -> valid on Pass-1.
            assert sp.max_tokens == 512
            return ('[["ERC","101001"]]', "stop", 40)
        raise AssertionError(f"Unexpected uid {uid}")

    rec = _install_fake_vllm(
        monkeypatch,
        respond_fn=respond,
        reject_repetition_penalty=True,
    )
    batch = WindowBatch(
        0,
        (
            _tok_req(0, prompt_len=100, max_tokens=1536),
            _tok_req(1, prompt_len=244, max_tokens=1536),
            _tok_req(2, prompt_len=700, max_tokens=1536),
        ),
    )

    backend_cls = OfflineVllmBackend if backend_kind == "sync" else OfflineVllmAsyncBackend
    with backend_cls(
        profile=profile,
        model_path_or_repo=str(model_dir),
        token_encoder=encoder,
    ) as backend:
        windows = list(backend.generate_windows([batch]))

    gens = windows[0].generations
    assert gens[0].raw_text == '[["NSF","DMS-999"]]'
    assert gens[0].completion_tokens == 128
    assert gens[1].raw_text == '[["NSF","1"],["NIH","R01-GM12345"]]'
    assert gens[1].completion_tokens == 352 + 320
    assert gens[2].raw_text == '[["ERC","101001"]]'
    assert gens[2].completion_tokens == 40

    if backend_kind == "sync":
        assert len(rec["sync_calls"]) == 2
        assert [sp.max_tokens for sp in rec["sync_calls"][0]["sampling_params"]] == [128, 352, 512]
        assert rec["sync_calls"][1]["uids"] == [1]
        sp2 = rec["sync_calls"][1]["sampling_params"]
        assert sp2.temperature == 0.0
        assert sp2.repetition_penalty is None
        assert sp2.max_tokens == 1024
    else:
        rescue_calls = [c for c in rec["async_calls"] if c["request_id"].startswith("w-rescue-")]
        assert [c["uid"] for c in rescue_calls] == [1]
        assert rescue_calls[0]["sampling_params"].temperature == 0.0
        assert rescue_calls[0]["sampling_params"].repetition_penalty is None
        assert rescue_calls[0]["sampling_params"].max_tokens == 1024


@pytest.mark.parametrize("backend_kind", ["sync", "async"])
def test_json_wire_codec_models_do_not_clamp_or_run_ct1_rescue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend_kind: str,
):
    encoder = _make_byte_encoder(tmp_path)
    profile = get_profile("inkling-2-mini")
    assert profile.wire_codec == "json"

    def respond(uid: int, sp: Any) -> tuple[str, str, int]:
        # Even invalid/length-truncated output must NOT trigger CT1 rescue on json models.
        return ('[{"funder_name":"NSF","awards":[', "length", 1536)

    rec = _install_fake_vllm(monkeypatch, respond_fn=respond)
    batch = WindowBatch(0, (_tok_req(0, prompt_len=128, max_tokens=1536),))

    backend_cls = OfflineVllmBackend if backend_kind == "sync" else OfflineVllmAsyncBackend
    with backend_cls(profile=profile, token_encoder=encoder) as backend:
        assert backend._wire_codec == "json"
        windows = list(backend.generate_windows([batch]))

    gen = windows[0].generations[0]
    assert gen.raw_text == '[{"funder_name":"NSF","awards":['
    assert gen.stop_reason == "length"
    assert gen.completion_tokens == 1536

    if backend_kind == "sync":
        assert len(rec["sync_calls"]) == 1
        assert rec["sync_calls"][0]["sampling_params"].max_tokens == 1536
    else:
        assert len(rec["async_calls"]) == 1
        assert rec["async_calls"][0]["sampling_params"].max_tokens == 1536


@pytest.mark.parametrize("backend_kind", ["sync", "async"])
def test_ct1_rescue_works_with_strict_sampling_params_without_repetition_penalty_kwarg(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend_kind: str,
):
    encoder = _make_byte_encoder(tmp_path)
    model_dir = _ct1_model_dir(tmp_path)
    profile = get_profile("inkling-2-mini")

    def respond(uid: int, sp: Any) -> tuple[str, str, int]:
        if sp.max_tokens <= 224:
            return ('[["NSF","1"],["NIH","tr', "length", 224)
        assert sp.temperature == 0.0
        assert sp.repetition_penalty is None
        return ('[["NSF","1"],["NIH","2"]]', "stop", 32)

    _install_fake_vllm(
        monkeypatch,
        respond_fn=respond,
        support_repetition_penalty_kwarg=False,
    )
    batch = WindowBatch(0, (_tok_req(0, prompt_len=128, max_tokens=1536),))

    backend_cls = OfflineVllmBackend if backend_kind == "sync" else OfflineVllmAsyncBackend
    with backend_cls(
        profile=profile,
        model_path_or_repo=str(model_dir),
        token_encoder=encoder,
    ) as backend:
        windows = list(backend.generate_windows([batch]))

    gen = windows[0].generations[0]
    assert gen.raw_text == '[["NSF","1"],["NIH","2"]]'
    assert gen.stop_reason == "stop"
    assert gen.completion_tokens == 224 + 32


def test_has_greedy_tail_loop_detects_mid_cycle_cutoffs_without_false_positives():
    from funding_entity_extractor.backends.vllm_offline import _has_greedy_tail_loop

    unit = ',["NSF";[["DMS-1234567"];[];[]]]'
    # Truncated mid-cycle at arbitrary offsets 0..len(unit)-1 must still be detected.
    for cut in (0, 3, 11, len(unit) - 1):
        looped = '[["NIH";[["R01-1"];[];[]]]' + (unit * 3) + unit[:cut]
        assert _has_greedy_tail_loop(looped) is True

    # Single-char and short-unit loops >= 32 chars must also be detected.
    assert _has_greedy_tail_loop("[" * 40) is True

    # Distinct sequential award IDs or distinct funders must NEVER false-positive.
    distinct_awards = '[["NIH";[[' + ",".join(f'"R01-GM{i:06d}"' for i in range(25))
    assert _has_greedy_tail_loop(distinct_awards) is False


def test_w7_loop_leak_closure_record_dedup_restarted_tail_and_proportional_caps():
    from funding_entity_extractor.backends.vllm_offline import (
        _ct1_rescue_max_tokens,
        _has_greedy_tail_loop,
        _triage_ct1_pass1_generations,
    )

    # 1. 2.2-copy ~150-char repeating funder record at 128 tokens (period > n // 3):
    #    detected as loop and salvaged on CPU with 0 Pass-2 requests.
    rec_150 = (
        '["National Natural Science Foundation of China",'
        '[[["62072345"],["General Program"],'
        '["Distributed Machine Learning Systems for Large Scientific Graphs"]]]]'
    )
    assert 140 <= len(rec_150) <= 170
    loop_2p2 = f"[{rec_150},{rec_150},{rec_150[:32]}"
    assert len(rec_150) > len(loop_2p2) // 3
    assert _has_greedy_tail_loop(loop_2p2) is True

    req_long_prompt = _tok_req(0, prompt_len=244, max_tokens=2048)
    gens_2p2 = [RawGeneration(0, loop_2p2, None, "length", 5.0, 244, 128)]
    rescue_2p2 = _triage_ct1_pass1_generations([req_long_prompt], gens_2p2, [128])
    assert rescue_2p2 == []
    assert gens_2p2[0].raw_text == f"[{rec_150}]"

    # 2. 1.5-copy ~220-char restarted funder record truncated at char 350 -> 0 Pass-2 requests.
    rec_220_semi = (
        '["Long Funder Name International Research Council for Advanced Computational Physics";'
        '[["62072345"];[];'
        '["Long Title Covering High-Performance Quantum Simulation and Adaptive Mesh Refinement Methods"]]]'
    )
    assert len(rec_220_semi) >= 200
    restarted_semi = f"[{rec_220_semi},{rec_220_semi}"[:350]
    assert _has_greedy_tail_loop(restarted_semi) is True

    rec_220_ct1 = (
        '["Long Funder Name International Research Council for Advanced Computational Physics",'
        '[[["62072345"],[],'
        '["Long Title Covering High-Performance Quantum Simulation and Adaptive Mesh Refinement Methods"]]]]'
    )
    assert len(rec_220_ct1) >= 200
    restarted_ct1 = f"[{rec_220_ct1},{rec_220_ct1}"[:350]
    assert _has_greedy_tail_loop(restarted_ct1) is True
    gens_1p5 = [RawGeneration(1, restarted_ct1, None, "length", 5.0, 244, 128)]
    rescue_1p5 = _triage_ct1_pass1_generations([_tok_req(1, prompt_len=244, max_tokens=2048)], gens_1p5, [128])
    assert rescue_1p5 == []
    assert gens_1p5[0].raw_text == f"[{rec_220_ct1}]"

    # 3. Two DISTINCT funders sharing the same 60-char collaborative title -> zero false positives.
    shared_title_semi = (
        '[["NSF";[["111"];[];["Collaborative Research on Quantum Computing Systems"]]],'
        '["NIH";[["222"];[];["Collaborative Research on Quantum Computing Systems"]]]]'
    )
    shared_title_ct1 = (
        '[["NSF",[[["111"],[],["Collaborative Research on Quantum Computing Systems"]]]],'
        '["NIH",[[["222"],[],["Collaborative Research on Quantum Computing Systems"]]]]]'
    )
    assert _has_greedy_tail_loop(shared_title_semi) is False
    assert _has_greedy_tail_loop(shared_title_ct1) is False
    assert _has_greedy_tail_loop(shared_title_ct1[:-15]) is False

    # 4. Short 25-token bare prompt (prompt_token_count = 89 <= 96) hitting length at 128 tokens
    #    even with non-periodic incrementing digits -> rescue_cap == 128 == fast_max -> 0 Pass-2 requests.
    short_req = _tok_req(2, prompt_len=89, max_tokens=2048)
    assert _ct1_fast_pass_max_tokens(short_req) == 128
    assert _ct1_rescue_max_tokens(short_req) == 128
    non_periodic = '[["NSF",[' + ",".join(f'"{i}"' for i in range(1, 50))
    assert _has_greedy_tail_loop(non_periodic) is False
    gens_short = [RawGeneration(2, non_periodic, None, "length", 3.0, 89, 128)]
    assert _needs_ct1_rescue(short_req, gens_short[0], 128) is False
    rescue_short = _triage_ct1_pass1_generations([short_req], gens_short, [128])
    assert rescue_short == []
    assert gens_short[0].raw_text == non_periodic

    # Also verify a short prompt whose Pass-1 has 1 complete record + truncated non-periodic tail salvages cleanly.
    gens_short_salvage = [
        RawGeneration(2, '[["NSF","DMS-1"],["NIH",[' + ",".join(f'"{i}"' for i in range(1, 30)), None, "length", 3.0, 89, 128)
    ]
    assert _triage_ct1_pass1_generations([short_req], gens_short_salvage, [128]) == []
    assert gens_short_salvage[0].raw_text == '[["NSF","DMS-1"]]'

    # 5. Genuine 180-token multi-funder bare prompt (prompt_token_count = 244) hitting length at 128 tokens
    #    enters Pass-2 with rescue cap 1024 (512 for prompt_token_count = 200), NEVER 2048!
    req_244 = _tok_req(3, prompt_len=244, max_tokens=4096)
    req_200 = _tok_req(4, prompt_len=200, max_tokens=4096)
    req_ctx = _tok_req(5, prompt_len=900, max_tokens=4096)
    assert _ct1_rescue_max_tokens(req_244) == 1024
    assert _ct1_rescue_max_tokens(req_200) == 512
    assert _ct1_rescue_max_tokens(req_ctx) == 1024

    distinct_multi = (
        '[["NSF","DMS-1001"],["NIH","R01-2002"],["DOE","DE-SC3003"],'
        '["ERC","10104004"],["DFG","SFB-5005"],["NSFC","6206'
    )
    assert _has_greedy_tail_loop(distinct_multi) is False
    gens_multi = [
        RawGeneration(3, distinct_multi, None, "length", 4.0, 244, 128),
        RawGeneration(4, distinct_multi, None, "length", 4.0, 200, 128),
    ]
    rescue_multi = _triage_ct1_pass1_generations([req_244, req_200], gens_multi, [128, 128])
    assert rescue_multi == [0, 1]


def test_w9_sampling_params_msgspec_struct_detection_pooling_and_single_pass_ct1_finalize(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    import inspect

    from funding_entity_extractor import planner as planner_mod
    from funding_entity_extractor.backends import vllm_offline
    from funding_entity_extractor.profiles import LoopGuardSpec, VllmEngineSpec
    from funding_entity_extractor.sm90 import ENV_FORCE_SM90_FOR_TESTS

    # 1. msgspec.Struct-like C extension class where inspect.signature raises ValueError.
    class _FakeMsgspecStructSP:
        __struct_fields__ = (
            "temperature",
            "max_tokens",
            "stop_token_ids",
            "skip_special_tokens",
            "detokenize",
            "ignore_eos",
            "output_kind",
        )

        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeNoSigAttrSP:
        detokenize = True
        ignore_eos = False

    real_signature = inspect.signature

    def _raising_signature(obj: Any, *args: Any, **kwargs: Any) -> Any:
        if obj in (_FakeMsgspecStructSP, _FakeNoSigAttrSP):
            raise ValueError("no signature found for C extension type")
        return real_signature(obj, *args, **kwargs)

    monkeypatch.setattr(vllm_offline.inspect, "signature", _raising_signature)

    assert vllm_offline._sampling_params_supports_kwarg(_FakeMsgspecStructSP, "detokenize") is True
    assert vllm_offline._sampling_params_supports_kwarg(_FakeMsgspecStructSP, "ignore_eos") is True
    assert vllm_offline._sampling_params_supports_kwarg(_FakeMsgspecStructSP, "output_kind") is True
    assert vllm_offline._sampling_params_supports_kwarg(_FakeMsgspecStructSP, "nonexistent") is False

    assert vllm_offline._sampling_params_supports_kwarg(_FakeNoSigAttrSP, "detokenize") is True
    assert vllm_offline._sampling_params_supports_kwarg(_FakeNoSigAttrSP, "ignore_eos") is True
    assert vllm_offline._sampling_params_supports_kwarg(_FakeNoSigAttrSP, "missing_kw") is False

    # Verify _warmup_sm90_jit_kernels passes ignore_eos=True and detokenize=False on msgspec.Struct.
    monkeypatch.delenv(ENV_FORCE_SM90_FOR_TESTS, raising=False)
    monkeypatch.setattr(vllm_offline.sm90_registry, "_is_sm90_runtime", lambda: True)
    warm_captured: dict[str, Any] = {}

    class _WarmTP:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _WarmLLM:
        def generate(self, prompts: list[Any], sp: Any, *, use_tqdm: bool = True) -> list[Any]:
            warm_captured["sp"] = sp
            return []

        def reset_prefix_cache(self) -> None:
            return None

    monkeypatch.setattr(
        vllm_offline,
        "_import_vllm_prompt_types",
        lambda: (_WarmTP, _FakeMsgspecStructSP),
    )
    vllm_offline._warmup_sm90_jit_kernels(_WarmLLM(), VllmEngineSpec(max_num_seqs=16))
    assert isinstance(warm_captured["sp"], list)
    assert len(warm_captured["sp"]) == 16
    assert {s.max_tokens for s in warm_captured["sp"]} == {16, 24}
    assert all(s.ignore_eos is True and s.detokenize is False for s in warm_captured["sp"])

    # 2. SamplingParams pooling in _build_sampling_params_for_window and _build_ct1_rescue_sampling_params_for_window.
    instantiations: list[dict[str, Any]] = []

    class _CountingSP:
        def __init__(self, **kwargs: Any) -> None:
            instantiations.append(kwargs)
            self.max_tokens = kwargs["max_tokens"]
            self.temperature = kwargs["temperature"]
            self.detokenize = kwargs.get("detokenize")

    reqs = [
        _tok_req(i, prompt_len=(80 if i % 4 == 0 else (100 if i % 4 == 1 else (140 if i % 4 == 2 else 220))), max_tokens=1536)
        for i in range(40)
    ]
    overrides = [_ct1_fast_pass_max_tokens(r) for r in reqs]
    assert set(overrides) == {80, 128, 224, 352}

    sp_list, guards = vllm_offline._build_sampling_params_for_window(
        reqs,
        loop_guard=LoopGuardSpec(enabled=False),
        sampling_params_cls=_CountingSP,
        detokenize=False,
        max_tokens_overrides=overrides,
    )
    assert len(sp_list) == 40
    assert guards == [None] * 40
    assert len(instantiations) == 4
    assert len({id(sp) for sp in sp_list}) == 4
    assert sp_list[0] is sp_list[4] is sp_list[8]
    assert sp_list[1] is sp_list[5]
    assert all(sp.detokenize is False for sp in sp_list)

    # Uniform window still returns a single SamplingParams object (1 instantiation).
    instantiations.clear()
    uniform_sp, _ = vllm_offline._build_sampling_params_for_window(
        reqs[:5],
        loop_guard=LoopGuardSpec(enabled=False),
        sampling_params_cls=_CountingSP,
        detokenize=False,
        max_tokens_overrides=[128] * 5,
    )
    assert isinstance(uniform_sp, _CountingSP)
    assert len(instantiations) == 1

    # Rescue pooling: 20 requests across 3 rescue caps -> 3 instantiations.
    instantiations.clear()
    rescue_reqs = [
        _tok_req(i, prompt_len=(80 if i % 3 == 0 else (140 if i % 3 == 1 else 244)), max_tokens=1536)
        for i in range(21)
    ]
    rescue_sps = vllm_offline._build_ct1_rescue_sampling_params_for_window(
        rescue_reqs,
        sampling_params_cls=_CountingSP,
        detokenize=False,
    )
    assert isinstance(rescue_sps, list) and len(rescue_sps) == 21
    assert len(instantiations) == 3
    assert len({id(sp) for sp in rescue_sps}) == 3
    assert rescue_sps[0] is rescue_sps[3]
    assert rescue_sps[1] is rescue_sps[4]
    assert rescue_sps[2] is rescue_sps[5]

    # 3. Single-pass CT1 finalize_window_outputs skips parse_funders_dicts entirely.
    encoder = _make_byte_encoder(tmp_path)
    planner = WindowPlanner(
        budget=TokenBudget(max_model_len=4096, max_output_tokens=1536, min_output_reserve=64),
        limits=WindowLimits(enable_ljf_sort=False),
        token_encoder=encoder,
        prompt_template="ct1_b64",
    )
    planned = planner.plan_flat_statements(["valid-ct1", "invalid-ct1", "loop-ct1"])
    gens = [
        RawGeneration(0, '<|content_text|>[["NSF","DMS-42"]]<|end_message|>', None, "stop", 2.0, 80, 12),
        RawGeneration(1, "not valid ct1", None, "stop", 2.0, 80, 8),
        RawGeneration(2, '[["NIH","R01-1"]]', None, "loop_guard", 2.0, 80, 10),
    ]

    def _forbid_double_parse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("parse_funders_dicts must not be called for wire_codec='ct1'")

    monkeypatch.setattr(planner_mod, "parse_funders_dicts", _forbid_double_parse)
    out_rows, flat = finalize_window_outputs(
        planned,
        gens,
        strip_inkling_envelope=True,
        wire_codec="ct1",
    )
    assert len(out_rows) == 3
    assert flat[0].error is None and flat[0].strict_json_ok is True
    assert flat[0].funders_dicts == [_funder("NSF", [_award(["DMS-42"])])]
    assert flat[0].raw_text == (
        '[{"funder_name":"NSF","awards":[{"award_ids":["DMS-42"],"funding_scheme":[],"award_title":[]}]}]'
    )
    assert flat[1].funders_dicts is None and flat[1].strict_json_ok is False
    assert flat[1].error is not None and flat[1].error.startswith("ParseError: Invalid CT1 output:")
    assert flat[2].funders_dicts is None and flat[2].strict_json_ok is False
    assert flat[2].error == "LoopGuardError: generation aborted due to repetition loop"


def test_cross_model_audit_regressions(tmp_path: Path):
    import logging
    import pyarrow as pa
    import pyarrow.parquet as pq

    pkg_root = str(Path(__file__).resolve().parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

    from funding_entity_extractor.backends.vllm_offline import _MoeKernelLogCapture
    from scripts.adapt_ct1.leakage_guard import LeakageGuard

    # 1. _MoeKernelLogCapture must capture SM90 digest without misparsing spec JSON as selected_kernel.
    cap = _MoeKernelLogCapture()
    rec_sm90 = logging.LogRecord(
        "vllm",
        logging.INFO,
        "registry.py",
        205,
        'INKLING_SM90_PATCHES_ACTIVE=df111da926e60c42 pid=2317 spec={"moe_mode":"humming_w8a8_per_channel","unlock_sm90_fp8_kv":false}',
        (),
        None,
    )
    cap.emit(rec_sm90)
    assert cap.selected_sm90_patch_digest == "df111da926e60c42"
    assert cap.selected_kernel is None

    rec_moe = logging.LogRecord(
        "vllm",
        logging.INFO,
        "moe.py",
        42,
        "Selected FusedMoE Cutlass FP8 kernel",
        (),
        None,
    )
    cap.emit(rec_moe)
    assert cap.selected_kernel == "Selected FusedMoE Cutlass"

    # 2. LeakageGuard directory mode must recursively scan nested split subdirectories.
    nested_split = tmp_path / "eval_root" / "splits" / "bare" / "test.jsonl"
    nested_split.parent.mkdir(parents=True)
    nested_split.write_text('{"funding_statement": "Supported by Nested Eval Grant 12345."}\n', encoding="utf-8")

    bench_pq = tmp_path / "bench.parquet"
    pq.write_table(
        pa.table({"predicted_statements": [["Supported by Benchmark Grant 67890."]]}),
        bench_pq,
    )
    guard = LeakageGuard.from_eval_and_benchmark(tmp_path / "eval_root", bench_pq)
    assert guard.is_allowed("Supported by Nested Eval Grant 12345.") == (False, "stmt_sha256_overlap")
    assert guard.is_allowed("Supported by Fresh Disjoint Grant 99999.") == (True, None)
