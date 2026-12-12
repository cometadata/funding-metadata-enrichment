"""CPU unit tests for Unit 3B SM90 optimizations:
1. Block-aligned 64-token CT1 static prefix and wire_codec.json manifest auto-detection.
2. Fused BF16->FP32 target logit softcap and zero-copy BF16 handoff from FP8 LM head.
3. Fast vllm._custom_ops.scaled_fp8_quant for w13 in HummingFp8W8A8Experts.
4. Native vLLM V1 EngineCore._should_throttle_prefills hysteresis scheduler patch.
5. Optional INKLING_VLLM_INPROC=1 toggle in OfflineVllmBackend.open().
6. Clean zero-torch/triton/vllm import hygiene.
"""

from __future__ import annotations

import ast
import base64
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import types
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from funding_entity_extractor import (
    CT1_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
    VALID_PROMPT_TEMPLATES,
    WireCodecManifest,
    build_messages,
    detect_model_prompt_template,
    read_model_wire_manifest,
)
from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot, open_backend
from funding_entity_extractor.backends import BackendConnectionSpec
from funding_entity_extractor.backends.vllm_offline import (
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
)
from funding_entity_extractor.eval_runner import V5_EVAL_SUITES, EvalConfig, run_eval_suite
from funding_entity_extractor.models import ChatPrompt, RawGeneration
from funding_entity_extractor.planner import WindowBatch, WindowPlanner
from funding_entity_extractor.profiles import AssistantPrefillMode, TokenBudget, get_profile
from funding_entity_extractor.run_driver import RunConfig, execute_parquet_pipeline
from funding_entity_extractor.sm90 import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90PatchSpec,
    bootstrap_pythonpath_entries,
    build_bootstrap_env,
    linear_fp8_sm90,
    logits_dspark,
    moe_fp8_sm90,
    registry,
    scheduler_sm90,
)
from funding_entity_extractor.tokenization import (
    INKLING_CT1_STATIC_PREFIX_62,
    INKLING_CT1_STATIC_PREFIX_64,
    INKLING_STATIC_PREFIX_135,
    INKLING_STATIC_PREFIX_137,
    INKLING_SUFFIX_DIRECT_TEXT,
    InklingControlTokens,
    InklingPromptEncoder,
)


# ---------------------------------------------------------------------------
# Lightweight pure-Python tensor and fake-torch helpers for CPU testing
# ---------------------------------------------------------------------------


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16_round(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        b16 = (bits >> 16) & 0xFFFF
    else:
        rbits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        b16 = (rbits >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", b16 << 16))[0]


def _prod(shape: tuple[int, ...]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _cast(val: float, dtype: str) -> float:
    if dtype == "bfloat16":
        return _bf16_round(float(val))
    if dtype == "float32":
        return _f32(float(val))
    if dtype == "float8_e4m3fn":
        return float(max(-448.0, min(448.0, float(val))))
    if dtype in ("uint8", "int32", "int64"):
        return float(int(val))
    return float(val)


class _CpuTensor:
    """Minimal pure-Python tensor supporting strides, views, arithmetic, and dtypes."""

    def __init__(
        self,
        storage: list[float],
        shape: tuple[int, ...],
        dtype: str = "float32",
        *,
        strides: tuple[int, ...] | None = None,
        offset: int = 0,
    ) -> None:
        self._storage = storage
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self._strides = _contiguous_strides(self.shape) if strides is None else tuple(strides)
        self._offset = int(offset)
        self.device = types.SimpleNamespace(type="cpu")

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def data(self) -> _CpuTensor:
        return self

    def numel(self) -> int:
        return _prod(self.shape)

    def stride(self, dim: int | None = None) -> Any:
        if dim is None:
            return self._strides
        return self._strides[dim]

    def is_contiguous(self) -> bool:
        return self._strides == _contiguous_strides(self.shape)

    def _iter_offsets(self) -> list[int]:
        if self.numel() == 0:
            return []
        if not self.shape:
            return [self._offset]
        offsets: list[int] = []
        ndim = len(self.shape)
        idx = [0] * ndim
        while True:
            off = self._offset
            for d in range(ndim):
                off += idx[d] * self._strides[d]
            offsets.append(off)
            for d in range(ndim - 1, -1, -1):
                idx[d] += 1
                if idx[d] < self.shape[d]:
                    break
                idx[d] = 0
            else:
                break
        return offsets

    def to_flat_list(self) -> list[float]:
        return [self._storage[o] for o in self._iter_offsets()]

    def item(self) -> float:
        assert self.numel() == 1
        return self._storage[self._offset]

    def contiguous(self) -> _CpuTensor:
        if self.is_contiguous() and self._offset == 0 and len(self._storage) == self.numel():
            return self
        return _CpuTensor(self.to_flat_list(), self.shape, self.dtype)

    def to(self, dtype: str) -> _CpuTensor:
        return _CpuTensor([_cast(v, dtype) for v in self.to_flat_list()], self.shape, dtype)

    def copy_(self, src: _CpuTensor) -> _CpuTensor:
        vals = src.to_flat_list()
        offs = self._iter_offsets()
        assert len(vals) == len(offs)
        for off, v in zip(offs, vals):
            self._storage[off] = _cast(v, self.dtype)
        return self

    def fill_(self, val: float) -> _CpuTensor:
        c = _cast(val, self.dtype)
        for off in self._iter_offsets():
            self._storage[off] = c
        return self

    def zero_(self) -> _CpuTensor:
        return self.fill_(0.0)

    def _resolve_shape(self, dims: tuple[Any, ...]) -> tuple[int, ...]:
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        total = self.numel()
        out = list(dims)
        neg_idx = -1
        known = 1
        for i, d in enumerate(out):
            if d == -1:
                neg_idx = i
            else:
                known *= int(d)
        if neg_idx != -1:
            out[neg_idx] = total // known
        return tuple(int(d) for d in out)

    def view(self, *dims: Any) -> _CpuTensor:
        new_shape = self._resolve_shape(dims)
        if self.is_contiguous():
            return _CpuTensor(
                self._storage,
                new_shape,
                self.dtype,
                strides=_contiguous_strides(new_shape),
                offset=self._offset,
            )
        return _CpuTensor(self.to_flat_list(), new_shape, self.dtype)

    def reshape(self, *dims: Any) -> _CpuTensor:
        return self.view(*dims)

    def t(self) -> _CpuTensor:
        assert self.ndim == 2
        return _CpuTensor(
            self._storage,
            (self.shape[1], self.shape[0]),
            self.dtype,
            strides=(self._strides[1], self._strides[0]),
            offset=self._offset,
        )

    def unsqueeze(self, dim: int) -> _CpuTensor:
        d = dim if dim >= 0 else self.ndim + 1 + dim
        new_shape = list(self.shape)
        new_shape.insert(d, 1)
        new_strides = list(self._strides)
        new_strides.insert(d, self._strides[d] if d < len(self._strides) else 1)
        return _CpuTensor(
            self._storage,
            tuple(new_shape),
            self.dtype,
            strides=tuple(new_strides),
            offset=self._offset,
        )

    def squeeze(self, dim: int) -> _CpuTensor:
        d = dim if dim >= 0 else self.ndim + dim
        assert self.shape[d] == 1
        new_shape = self.shape[:d] + self.shape[d + 1 :]
        new_strides = self._strides[:d] + self._strides[d + 1 :]
        return _CpuTensor(
            self._storage,
            new_shape,
            self.dtype,
            strides=new_strides,
            offset=self._offset,
        )

    def abs(self) -> _CpuTensor:
        return _CpuTensor([abs(v) for v in self.to_flat_list()], self.shape, self.dtype)

    def clamp(self, min: float | None = None, max: float | None = None) -> _CpuTensor:
        out: list[float] = []
        for v in self.to_flat_list():
            if min is not None and v < min:
                v = float(min)
            if max is not None and v > max:
                v = float(max)
            out.append(_cast(v, self.dtype))
        return _CpuTensor(out, self.shape, self.dtype)

    def amax(self, dim: int, keepdim: bool = False) -> _CpuTensor:
        d = dim if dim >= 0 else self.ndim + dim
        assert d == self.ndim - 1
        inner = self.shape[-1]
        vals = self.to_flat_list()
        outer_shape = self.shape[:-1]
        n_outer = _prod(outer_shape)
        res = [max(vals[i * inner : (i + 1) * inner]) for i in range(n_outer)]
        out_shape = (*outer_shape, 1) if keepdim else outer_shape
        return _CpuTensor(res, out_shape, self.dtype)

    def _broadcast_op(self, other: Any, fn: Any) -> _CpuTensor:
        if isinstance(other, (int, float)):
            return _CpuTensor(
                [_cast(fn(v, float(other)), self.dtype) for v in self.to_flat_list()],
                self.shape,
                self.dtype,
            )
        assert isinstance(other, _CpuTensor)
        a_vals = self.to_flat_list()
        b_vals = other.to_flat_list()
        if other.shape == self.shape:
            return _CpuTensor(
                [_cast(fn(a, b), self.dtype) for a, b in zip(a_vals, b_vals)],
                self.shape,
                self.dtype,
            )
        if other.ndim == self.ndim and other.shape[:-1] == self.shape[:-1] and other.shape[-1] == 1:
            inner = self.shape[-1]
            out = [
                _cast(fn(a_vals[i], b_vals[i // inner]), self.dtype)
                for i in range(len(a_vals))
            ]
            return _CpuTensor(out, self.shape, self.dtype)
        raise NotImplementedError(f"Unsupported broadcast {self.shape} vs {other.shape}")

    def __sub__(self, other: Any) -> _CpuTensor:
        return self._broadcast_op(other, lambda a, b: a - b)

    def __mul__(self, other: Any) -> _CpuTensor:
        return self._broadcast_op(other, lambda a, b: a * b)

    def __truediv__(self, other: Any) -> _CpuTensor:
        return self._broadcast_op(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> _CpuTensor:
        assert isinstance(other, (int, float))
        return _CpuTensor(
            [_cast(float(other) / v, self.dtype) for v in self.to_flat_list()],
            self.shape,
            self.dtype,
        )

    def div_(self, scalar: float) -> _CpuTensor:
        for off in self._iter_offsets():
            self._storage[off] = _cast(self._storage[off] / float(scalar), self.dtype)
        return self

    def mul_(self, scalar: float) -> _CpuTensor:
        for off in self._iter_offsets():
            self._storage[off] = _cast(self._storage[off] * float(scalar), self.dtype)
        return self

    def __getitem__(self, key: Any) -> _CpuTensor:
        if not isinstance(key, tuple):
            key = (key,)
        if Ellipsis in key:
            eidx = key.index(Ellipsis)
            missing = self.ndim - (len(key) - 1)
            key = key[:eidx] + (slice(None),) * missing + key[eidx + 1 :]
        if len(key) < self.ndim:
            key = key + (slice(None),) * (self.ndim - len(key))

        new_shape: list[int] = []
        new_strides: list[int] = []
        new_offset = self._offset
        for dim_size, dim_stride, k in zip(self.shape, self._strides, key):
            if isinstance(k, int):
                idx = k if k >= 0 else dim_size + k
                new_offset += idx * dim_stride
            elif isinstance(k, slice):
                start, stop, step = k.indices(dim_size)
                length = len(range(start, stop, step))
                new_offset += start * dim_stride
                new_shape.append(length)
                new_strides.append(dim_stride * step)
            else:
                raise TypeError(f"Unsupported index {k!r}")
        return _CpuTensor(
            self._storage,
            tuple(new_shape),
            self.dtype,
            strides=tuple(new_strides),
            offset=new_offset,
        )


def _make_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float32 = "float32"  # type: ignore[attr-defined]
    mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    mod.float8_e4m3fn = "float8_e4m3fn"  # type: ignore[attr-defined]
    mod.uint8 = "uint8"  # type: ignore[attr-defined]
    mod.int32 = "int32"  # type: ignore[attr-defined]
    mod.int64 = "int64"  # type: ignore[attr-defined]
    mod.Tensor = _CpuTensor  # type: ignore[attr-defined]

    def _empty(shape: Any, *, dtype: str = "float32", device: Any = None) -> _CpuTensor:
        s = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        return _CpuTensor([0.0] * _prod(s), s, dtype)

    def _zeros(shape: Any, *, dtype: str = "float32", device: Any = None) -> _CpuTensor:
        return _empty(shape, dtype=dtype, device=device)

    def _full(shape: Any, fill_value: float, *, dtype: str = "float32", device: Any = None) -> _CpuTensor:
        s = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        return _CpuTensor([_cast(fill_value, dtype)] * _prod(s), s, dtype)

    def _exp2(t: _CpuTensor) -> _CpuTensor:
        return _CpuTensor([_cast(math.ldexp(1.0, int(v)) if float(v).is_integer() else 2.0 ** v, t.dtype) for v in t.to_flat_list()], t.shape, t.dtype)

    def _tanh(t: _CpuTensor, *, out: _CpuTensor | None = None) -> _CpuTensor:
        res = [_cast(math.tanh(v), t.dtype) for v in t.to_flat_list()]
        if out is not None:
            for off, v in zip(out._iter_offsets(), res):
                out._storage[off] = v
            return out
        return _CpuTensor(res, t.shape, t.dtype)

    def _allclose(a: _CpuTensor, b: _CpuTensor, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        av = a.to_flat_list()
        bv = b.to_flat_list()
        return a.shape == b.shape and all(
            math.isfinite(x) and math.isfinite(y) and abs(x - y) <= atol + rtol * abs(y)
            for x, y in zip(av, bv)
        )

    mod.empty = _empty  # type: ignore[attr-defined]
    mod.zeros = _zeros  # type: ignore[attr-defined]
    mod.full = _full  # type: ignore[attr-defined]
    mod.exp2 = _exp2  # type: ignore[attr-defined]
    mod.tanh = _tanh  # type: ignore[attr-defined]
    mod.allclose = _allclose  # type: ignore[attr-defined]
    return mod


# ---------------------------------------------------------------------------
# 1. Block-Aligned 64-Token CT1 Static Prefix & Wire Manifest Auto-Detection
# ---------------------------------------------------------------------------


_STOCK_SYS_SLICE = list(INKLING_STATIC_PREFIX_135[2:115])
_CT1_SYS_SLICE = list(INKLING_CT1_STATIC_PREFIX_62[2:42])
_EFFORT_SLICE = list(INKLING_STATIC_PREFIX_135[118:125])
_USER_HEAD_SLICE = list(INKLING_STATIC_PREFIX_135[128:135])
_USER_FULL_SLICE = list(INKLING_STATIC_PREFIX_137[128:137])


class _FakeH200kBpe:
    def __init__(self, *, overrides: dict[str, list[int]] | None = None) -> None:
        self._overrides = overrides or {}
        self.calls: list[list[str]] = []

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        batch = list(texts)
        self.calls.append(batch)
        user_full = USER_TEMPLATE.format(statement="")
        user_head = user_full[:-3]
        out: list[list[int]] = []
        for text in batch:
            if text in self._overrides:
                out.append(list(self._overrides[text]))
            elif text == SYSTEM_PROMPT:
                out.append(list(_STOCK_SYS_SLICE))
            elif text == CT1_SYSTEM_PROMPT:
                out.append(list(_CT1_SYS_SLICE))
            elif text == "Thinking effort level: 0":
                out.append(list(_EFFORT_SLICE))
            elif text == user_head:
                out.append(list(_USER_HEAD_SLICE))
            elif text == user_full:
                out.append(list(_USER_FULL_SLICE))
            else:
                out.append([100 + (b % 256) for b in text.encode("utf-8")])
        return out

    def decode_ordinary_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        return ["" for _ in token_batches]


def test_ct1_b64_prefix_constants_invariants_and_encoding():
    assert len(INKLING_CT1_STATIC_PREFIX_62) == 62
    assert len(INKLING_CT1_STATIC_PREFIX_64) == 64
    assert INKLING_CT1_STATIC_PREFIX_64[:62] == INKLING_CT1_STATIC_PREFIX_62
    assert INKLING_CT1_STATIC_PREFIX_64[62:] == (25, 68014)
    assert INKLING_CT1_STATIC_PREFIX_64[:31] == INKLING_STATIC_PREFIX_135[:31]
    assert INKLING_CT1_STATIC_PREFIX_64[31:62] == INKLING_STATIC_PREFIX_135[104:]
    assert CT1_SYSTEM_PROMPT == (
        "You are an expert at extracting structured funding metadata from academic papers. "
        "Given a funding statement, extract all funders and their associated awards."
        "Return ONLY the JSON array, no other text."
    )

    assert build_messages("NSF DMS-1") == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(statement="NSF DMS-1")},
    ]
    assert build_messages("NSF DMS-1", prompt_template="ct1_b64") == [
        {"role": "system", "content": CT1_SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(statement="NSF DMS-1")},
    ]
    with pytest.raises(ValueError, match="Unsupported prompt_template"):
        build_messages("x", prompt_template="bad")  # type: ignore[arg-type]

    bpe = _FakeH200kBpe()
    enc_stock = InklingPromptEncoder(bpe, prompt_template="stock_137", verify_prefix=True)
    enc_b64 = InklingPromptEncoder(bpe, prompt_template="ct1_b64", verify_prefix=True)
    assert enc_stock.prompt_template == "stock_137"
    assert enc_b64.prompt_template == "ct1_b64"

    stmts = ["NSF DMS-1", "\nLeading newline", "\rLeading CR", "/Leading slash", ""]
    stock_ids = enc_stock.encode_prompt_ids_batch(stmts)
    b64_ids = enc_b64.encode_prompt_ids_batch(stmts)

    assert b64_ids[0][:64] == INKLING_CT1_STATIC_PREFIX_64
    assert b64_ids[0][-3:] == INKLING_SUFFIX_DIRECT_TEXT
    assert len(stock_ids[0]) - len(b64_ids[0]) == 137 - 64

    for idx in (1, 2, 3):
        assert b64_ids[idx][:62] == INKLING_CT1_STATIC_PREFIX_62
        assert b64_ids[idx][-3:] == INKLING_SUFFIX_DIRECT_TEXT
        assert len(stock_ids[idx]) - len(b64_ids[idx]) == 135 - 62

    assert b64_ids[4] == INKLING_CT1_STATIC_PREFIX_64 + INKLING_SUFFIX_DIRECT_TEXT

    # Corrupted CT1 system slice must fail _verify_invariants even for stock_137.
    bad_ct1_bpe = _FakeH200kBpe(overrides={CT1_SYSTEM_PROMPT: [999] * len(_CT1_SYS_SLICE)})
    with pytest.raises(ValueError, match="62-token"):
        InklingPromptEncoder(bad_ct1_bpe, verify_prefix=True)

    with pytest.raises(ValueError, match="Unsupported prompt_template"):
        InklingPromptEncoder(bpe, verify_prefix=False, prompt_template="bad")  # type: ignore[arg-type]


def test_from_model_and_chat_pipeline_autodetect_ct1_b64_manifest(tmp_path: Path, monkeypatch):
    # Create a minimal local checkpoint with tiktoken files + wire_codec.json (ct1_b64).
    ckpt = tmp_path / "ct1_b64_model"
    (ckpt / "tiktoken").mkdir(parents=True)
    lines = [f"{base64.b64encode(bytes([i])).decode('ascii')} {i}" for i in range(256)]
    (ckpt / "tiktoken" / "tokenizer.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tok_json = {
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"\s+|\S+"}, "behavior": "Isolated"}
            ],
        }
    }
    (ckpt / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (ckpt / "wire_codec.json").write_text(
        json.dumps({"wire_codec": "ct1", "prompt_template": "ct1_b64", "version": 1}) + "\n",
        encoding="utf-8",
    )

    assert read_model_wire_manifest(ckpt) == WireCodecManifest("ct1", "ct1_b64", 1)
    assert detect_model_prompt_template(ckpt) == "ct1_b64"

    # Auto-detect ct1_b64 when prompt_template=None in InklingPromptEncoder.from_model.
    enc_auto = InklingPromptEncoder.from_model(ckpt, verify_prefix=False)
    assert enc_auto.prompt_template == "ct1_b64"
    encoded_auto = enc_auto.encode_prompt_ids("NSF")
    assert encoded_auto[:64] == INKLING_CT1_STATIC_PREFIX_64

    # Explicit override beats manifest.
    enc_override = InklingPromptEncoder.from_model(
        ckpt, verify_prefix=False, prompt_template="stock_137"
    )
    assert enc_override.prompt_template == "stock_137"
    assert enc_override.encode_prompt_ids("NSF")[:137] == INKLING_STATIC_PREFIX_137

    # Verify WindowPlanner + run_driver + eval_runner pass CT1_SYSTEM_PROMPT on chat backend.
    seen_chat_prompts: list[ChatPrompt] = []

    class _CapturingChatBackend:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Any) -> Any:
            for batch in windows:
                gens = []
                for req in batch.requests:
                    assert isinstance(req.prompt, ChatPrompt)
                    seen_chat_prompts.append(req.prompt)
                    gens.append(
                        RawGeneration(
                            unique_idx=req.unique_idx,
                            raw_text='[["NSF","DMS-1"]]',
                            error=None,
                            stop_reason="stop",
                            latency_ms=1.0,
                            prompt_tokens=req.prompt_token_count,
                            completion_tokens=6,
                        )
                    )
                yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("chat", "mock", "Mock", 0.0, 0.0)

    in_path = tmp_path / "in.parquet"
    out_path = tmp_path / "out.parquet"
    pq.write_table(
        pa.table(
            {"arxiv_id": ["p1"], "row_idx": [0], "predicted_statements": [["NSF DMS-1"]]},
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
    run_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(out_path),
        backend="chat",
        model_path_or_repo=str(ckpt),
    )
    tel = execute_parquet_pipeline(run_cfg, backend_override=_CapturingChatBackend())
    assert tel.parse_ok == 1
    assert len(seen_chat_prompts) == 1
    assert seen_chat_prompts[0].messages[0] == {"role": "system", "content": CT1_SYSTEM_PROMPT}

    # Eval runner chat backend also auto-detects ct1_b64.
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    suite = V5_EVAL_SUITES[0]
    (splits_dir / suite.gold_filename).write_text(
        json.dumps({"row_key": "k1", "funding_statement": "NSF DMS-1"}) + "\n",
        encoding="utf-8",
    )
    eval_cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=tmp_path / "eval_out",
        backend="chat",
        model_path_or_repo=str(ckpt),
        suites=(suite,),
    )
    report = run_eval_suite(eval_cfg, backend_override=_CapturingChatBackend())
    assert report.passed is True
    assert len(seen_chat_prompts) == 2
    assert seen_chat_prompts[1].messages[0] == {"role": "system", "content": CT1_SYSTEM_PROMPT}

    # OnlineChatBackend instantiated via open_backend also detects ct1_b64.
    chat_backend = open_backend(
        BackendConnectionSpec(kind="chat", model_path_or_repo=str(ckpt)),
        profile=get_profile("inkling-2-mini"),
    )
    assert getattr(chat_backend, "_prompt_template") == "ct1_b64"

    # WindowPlanner chat token overhead reflects 64 vs 137.
    budget = TokenBudget(max_model_len=1024, max_output_tokens=256, min_output_reserve=64)
    p_stock = WindowPlanner(budget=budget, prompt_template="stock_137").plan_flat_statements(["abcd"])
    p_b64 = WindowPlanner(budget=budget, prompt_template="ct1_b64").plan_flat_statements(["abcd"])
    assert p_stock.batch.requests[0].prompt_token_count - p_b64.batch.requests[0].prompt_token_count == 137 - 64


# ---------------------------------------------------------------------------
# 2. Fused BF16->FP32 Softcap & Zero-Copy BF16 LM-Head Handoff
# ---------------------------------------------------------------------------


def _ref_bf16_to_fp32_softcap(
    x_bf16: _CpuTensor,
    cap: float,
    valid_cols: int | None = None,
) -> _CpuTensor:
    """Reference semantics of `_bf16_to_fp32_softcap_kernel` matching `inplace_fp32_softcap_`."""
    rows, n = x_bf16.shape
    vc = n if valid_cols is None else max(0, min(n, int(valid_cols)))
    sc = _f32(float(cap))
    inv_sc = _f32(1.0 / sc) if sc > 0.0 else 0.0
    in_vals = x_bf16.to_flat_list()
    out_vals: list[float] = []
    for r in range(rows):
        for c in range(n):
            v = _f32(in_vals[r * n + c])
            if sc > 0.0 and c < vc:
                out_vals.append(_f32(math.tanh(_f32(v * inv_sc)) * sc))
            else:
                out_vals.append(v)
    return _CpuTensor(out_vals, (rows, n), "float32")


def test_bf16_to_fp32_softcap_math_parity_tail_cols_and_triton_ast():
    # Verify AST hygiene (no __future__.annotations) and kernel definitions.
    triton_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "funding_entity_extractor"
        / "sm90"
        / "_logits_triton.py"
    )
    tree = ast.parse(triton_path.read_text(encoding="utf-8"), filename="_logits_triton.py")
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert "annotations" not in [a.name for a in node.names]
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"_bf16_to_fp32_softcap_kernel", "bf16_to_fp32_softcap", "inplace_fp32_softcap_"} <= defs

    # Extreme values (including +/-10000 where naive exp(2z) overflows) + tail columns >= valid_cols.
    row0 = [_bf16_round(v) for v in (0.0, 15.0, -30.0, 10000.0, -10000.0, 42.5, -99.0)]
    row1 = [_bf16_round(v) for v in (1e-4, -1e-4, 60.0, -60.0, 300.0, 7.25, 123.0)]
    x_bf16 = _CpuTensor(row0 + row1, (2, 7), "bfloat16")

    fused_out = _ref_bf16_to_fp32_softcap(x_bf16, cap=30.0, valid_cols=5)
    assert fused_out.dtype == "float32"
    assert fused_out.shape == (2, 7)

    # Compare against separate BF16->FP32 cast + in-place softcap on valid_cols=5.
    fp32_cast = x_bf16.to("float32")
    expected_vals = fp32_cast.to_flat_list()
    for r in range(2):
        for c in range(5):
            idx = r * 7 + c
            expected_vals[idx] = _f32(math.tanh(_f32(expected_vals[idx] * _f32(1.0 / 30.0))) * _f32(30.0))
    assert fused_out.to_flat_list() == pytest.approx(expected_vals, rel=1e-6, abs=1e-6)
    # Extreme values saturate cleanly to +/-30.0 without NaN/Inf.
    assert fused_out.to_flat_list()[3] == pytest.approx(30.0)
    assert fused_out.to_flat_list()[4] == pytest.approx(-30.0)
    # Tail columns [5, 6] copied unchanged as FP32.
    assert fused_out.to_flat_list()[5] == pytest.approx(_bf16_round(42.5))
    assert fused_out.to_flat_list()[6] == pytest.approx(_bf16_round(-99.0))
    assert fused_out.to_flat_list()[12] == pytest.approx(_bf16_round(7.25))
    assert fused_out.to_flat_list()[13] == pytest.approx(_bf16_round(123.0))


def test_logits_triton_bf16_and_inplace_wrapper_dispatch_and_fallbacks(monkeypatch):
    import importlib

    fake_torch = _make_fake_torch()
    launches: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        def __init__(self, name: str) -> None:
            self._name = name

        def __getitem__(self, grid: Any) -> Any:
            def _launch(*args: Any, **kwargs: Any) -> None:
                launches.append((self._name, grid, args, kwargs))

            return _launch

    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = types.SimpleNamespace(constexpr=object)  # type: ignore[attr-defined]
    triton_utils.tldevice = types.SimpleNamespace(tanh=math.tanh)  # type: ignore[attr-defined]
    triton_utils.triton = types.SimpleNamespace(  # type: ignore[attr-defined]
        jit=lambda fn: _FakeKernel(fn.__name__),
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length() if n > 0 else 1,
    )
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []  # type: ignore[attr-defined]
    vllm_pkg.triton_utils = triton_utils  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    monkeypatch.delitem(sys.modules, "funding_entity_extractor.sm90._logits_triton", raising=False)

    lt = importlib.import_module("funding_entity_extractor.sm90._logits_triton")
    monkeypatch.setitem(sys.modules, "funding_entity_extractor.sm90._logits_triton", lt)

    # 1. Row-strided 2D BF16 slice (stride(0)=10, stride(1)=1) with valid_cols < N.
    raw = _CpuTensor([_bf16_round(float(i - 5)) for i in range(20)], (2, 10), "bfloat16")
    sliced = raw[:, :8]
    assert sliced.stride() == (10, 1)
    out = lt.bf16_to_fp32_softcap(sliced, 30.0, valid_cols=6)
    assert out.shape == (2, 8) and out.dtype == "float32"
    name, grid, args, kw = launches[-1]
    assert name == "_bf16_to_fp32_softcap_kernel"
    assert grid == (2, 1)
    assert args[2] == 10 and args[3] == 8  # stride_in_row=10, stride_out_row=8
    assert args[4] == 8 and args[5] == 6  # N=8, valid_cols=6
    assert kw["HAS_TAIL"] is True

    # 2. Contiguous 2D with valid_cols=None sets HAS_TAIL=False.
    lt.bf16_to_fp32_softcap(raw, 30.0)
    assert launches[-1][3]["HAS_TAIL"] is False
    assert launches[-1][2][4] == 10 and launches[-1][2][5] == 10

    # 3. Non-unit last stride fallback computes exact FP32 softcap with tail parity.
    transposed = _CpuTensor([_bf16_round(v) for v in (0.0, 30.0, 60.0, -30.0, 15.0, 99.0)], (3, 2), "bfloat16").t()
    assert transposed.stride(1) != 1
    out_fb = lt.bf16_to_fp32_softcap(transposed, 30.0, valid_cols=2)
    assert out_fb.dtype == "float32" and out_fb.shape == (2, 3)
    # Row 0: [0.0, 60.0, 15.0] -> softcap first 2, keep 15.0 unchanged.
    assert out_fb.to_flat_list()[:3] == pytest.approx([0.0, math.tanh(2.0) * 30.0, 15.0], rel=1e-5)
    # Row 1: [30.0, -30.0, 99.0] -> softcap first 2, keep 99.0 unchanged.
    assert out_fb.to_flat_list()[3:] == pytest.approx(
        [math.tanh(1.0) * 30.0, math.tanh(-1.0) * 30.0, 99.0], rel=1e-5
    )

    # 4. cap <= 0 copies BF16->FP32 unchanged without launching kernel.
    n_before = len(launches)
    out_nocap = lt.bf16_to_fp32_softcap(raw, 0.0)
    assert len(launches) == n_before
    assert out_nocap.dtype == "float32"
    assert out_nocap.to_flat_list() == pytest.approx(raw.to("float32").to_flat_list())

    # 5. inplace_fp32_softcap_ passes valid_cols cleanly to _inplace_fp32_softcap_kernel.
    fp32_in = _CpuTensor([10.0] * 20, (2, 10), "float32")
    lt.inplace_fp32_softcap_(fp32_in, 30.0, valid_cols=7)
    assert launches[-1][0] == "_inplace_fp32_softcap_kernel"
    assert launches[-1][2][2] == 7  # eff_n == valid_cols == 7

    # 6. Lazy __getattr__ exposes bf16_to_fp32_softcap on logits_dspark.
    assert logits_dspark.bf16_to_fp32_softcap is lt.bf16_to_fp32_softcap


def test_zero_copy_bf16_handoff_between_fp8_lm_head_and_softcap(monkeypatch):
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    linear_calls: list[tuple[int, str | None]] = []
    bf16_softcap_calls: list[tuple[tuple[int, int], float, int | None]] = []
    inplace_softcap_calls: list[tuple[tuple[int, int], float, int | None]] = []

    def _fake_fp8_linear(x: _CpuTensor, fp8_w: Any, out: Any = None, out_dtype: Any = None) -> _CpuTensor:
        linear_calls.append((fp8_w.logical_n, out_dtype))
        dt = out_dtype or "bfloat16"
        rows = x.shape[0]
        vals = [_cast(float((r * 7 + c) - 10), dt) for r in range(rows) for c in range(fp8_w.logical_n)]
        return _CpuTensor(vals, (rows, fp8_w.logical_n), dt)

    def _fake_bf16_softcap(x_bf16: _CpuTensor, cap: float, valid_cols: int | None = None) -> _CpuTensor:
        assert x_bf16.dtype == "bfloat16"
        bf16_softcap_calls.append((x_bf16.shape, cap, valid_cols))
        return _ref_bf16_to_fp32_softcap(x_bf16, cap, valid_cols=valid_cols)

    def _fake_inplace_softcap(logits: _CpuTensor, cap: float, valid_cols: int | None = None) -> _CpuTensor:
        inplace_softcap_calls.append((logits.shape, cap, valid_cols))
        n = logits.shape[-1]
        vc = n if valid_cols is None else min(n, valid_cols)
        target = logits if vc == n else logits[..., :vc]
        target.div_(cap)
        fake_torch.tanh(target, out=target)
        target.mul_(cap)
        return logits

    class _FakeLMHead:
        def __init__(self) -> None:
            self.weight = _CpuTensor([0.25] * (32 * 16), (32, 16), "bfloat16")

    class _FakeGenModel:
        def __init__(self) -> None:
            self.lm_head = _FakeLMHead()

        def load_weights(self, weights: Any) -> set[str]:
            return {"lm_head.weight"}

    class _BaseLP:
        def __init__(
            self,
            vocab_size: int,
            org_vocab_size: int | None = None,
            soft_cap: float | None = None,
            *,
            slice_in_get_logits: bool = True,
            scale: float = 1.0,
        ) -> None:
            self.vocab_size = vocab_size
            self.org_vocab_size = org_vocab_size
            self.soft_cap = soft_cap
            self.head_dtype = "float32"
            self.scale = scale
            self._slice_in_get_logits = slice_in_get_logits

        def _apply_head(self, lm_head: Any, hidden_states: _CpuTensor, embedding_bias: Any) -> _CpuTensor:
            # Stock fallback returns FP32 logits.
            rows = hidden_states.shape[0]
            return _CpuTensor([5.0] * (rows * self.vocab_size), (rows, self.vocab_size), "float32")

        def _get_logits(self, hidden_states: _CpuTensor, lm_head: Any, embedding_bias: Any) -> _CpuTensor:
            logits = self._apply_head(lm_head, hidden_states, embedding_bias)
            if self._slice_in_get_logits and self.org_vocab_size is not None:
                logits = logits[:, : self.org_vocab_size]
            return logits

        def forward(self, lm_head: Any, hidden_states: _CpuTensor, embedding_bias: Any = None) -> _CpuTensor:
            assert self.soft_cap is None, "stock 3-pass soft_cap must be bypassed"
            return self._get_logits(hidden_states, lm_head, embedding_bias)

    class _FakeInkling2LP(_BaseLP):
        pass

    model_mod = types.ModuleType("vllm.models.inkling2.nvidia.model")
    model_mod.Inkling2ForConditionalGeneration = _FakeGenModel  # type: ignore[attr-defined]
    model_mod.Inkling2LogitsProcessor = _FakeInkling2LP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.model", model_mod)

    # Install LM head FP8 BEFORE softcap -> verify runtime flag check works regardless of order!
    assert linear_fp8_sm90.apply_lm_head_fp8_w8a8_model(linear_fn=_fake_fp8_linear) is True
    gen = _FakeGenModel()
    gen.load_weights([])

    x = _CpuTensor([1.0] * (2 * 16), (2, 16), "bfloat16")
    # Without apply_fast_logit_softcap, _apply_head outputs float32.
    lp_no_softcap_patch = _FakeInkling2LP(32, org_vocab_size=28, soft_cap=None)
    assert getattr(lp_no_softcap_patch, "_sm90_accepts_bf16_head", False) is False
    out_before = lp_no_softcap_patch._apply_head(gen.lm_head, x, None)
    assert out_before.dtype == "float32"
    assert linear_calls[-1] == (32, "float32")

    # Now install apply_fast_logit_softcap -> advertises _sm90_accepts_bf16_head = True!
    assert (
        logits_dspark.apply_fast_logit_softcap(
            softcap_fn=_fake_inplace_softcap,
            bf16_softcap_fn=_fake_bf16_softcap,
        )
        is True
    )
    assert getattr(_FakeInkling2LP, "_sm90_accepts_bf16_head", False) is True

    # Case A: Sliced [2, 28] BF16 handoff + soft_cap=30.0 -> 1-pass bf16_to_fp32_softcap (valid_cols=None).
    lp_sliced = _FakeInkling2LP(32, org_vocab_size=28, soft_cap=30.0, slice_in_get_logits=True)
    out_sliced = lp_sliced.forward(gen.lm_head, x)
    assert linear_calls[-1] == (32, "bfloat16")
    assert bf16_softcap_calls[-1] == ((2, 28), 30.0, None)
    assert out_sliced.dtype == "float32" and out_sliced.shape == (2, 28)
    assert inplace_softcap_calls == []

    # Case B: Unsliced [2, 32] BF16 handoff with org_vocab_size=28 -> passes valid_cols=28.
    lp_unsliced = _FakeInkling2LP(32, org_vocab_size=28, soft_cap=30.0, slice_in_get_logits=False)
    out_unsliced = lp_unsliced.forward(gen.lm_head, x)
    assert linear_calls[-1] == (32, "bfloat16")
    assert bf16_softcap_calls[-1] == ((2, 32), 30.0, 28)
    assert out_unsliced.dtype == "float32" and out_unsliced.shape == (2, 32)

    # Case C: soft_cap=None with BF16 handoff -> casts BF16 -> FP32 cleanly without calling softcap.
    bf16_count_before = len(bf16_softcap_calls)
    lp_none = _FakeInkling2LP(32, org_vocab_size=28, soft_cap=None, slice_in_get_logits=True)
    out_none = lp_none.forward(gen.lm_head, x)
    assert linear_calls[-1] == (32, "bfloat16")
    assert len(bf16_softcap_calls) == bf16_count_before
    assert out_none.dtype == "float32" and out_none.shape == (2, 28)

    # Case D: Stock FP32 head fallback (e.g., embedding_bias != None) -> invokes inplace_fp32_softcap_.
    out_fp32_bias = lp_unsliced.forward(gen.lm_head, x, embedding_bias="bias")
    assert out_fp32_bias.dtype == "float32"
    assert inplace_softcap_calls[-1] == ((2, 32), 30.0, 28)
    assert out_fp32_bias.to_flat_list()[0] == pytest.approx(math.tanh(5.0 / 30.0) * 30.0)
    assert out_fp32_bias.to_flat_list()[28] == pytest.approx(5.0)  # tail col untouched

    # Case E: Non-unit scale != 1.0 stays in FP32 so scale multiply never loses BF16 precision.
    lp_scaled = _FakeInkling2LP(32, org_vocab_size=28, soft_cap=30.0, scale=0.5)
    lp_scaled.forward(gen.lm_head, x)
    assert linear_calls[-1] == (32, "float32")


# ---------------------------------------------------------------------------
# 3. Fast vllm._custom_ops.scaled_fp8_quant for w13 in HummingFp8W8A8Experts
# ---------------------------------------------------------------------------


def _setup_humming_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fake_torch: types.ModuleType,
    w13_scale_mode: str,
    w13_scale_ndim: int = 2,
    w13_pad_k: int = 0,
    w13_has_group: bool = False,
    ops_fn: Any = None,
) -> dict[str, Any]:
    may_process_calls: list[tuple[str, tuple[int, ...]]] = []
    ops_calls: list[tuple[tuple[int, ...], bool]] = []
    humming_calls: list[dict[str, Any]] = []

    def _register_pkg_tree(name: str, mod: types.ModuleType) -> None:
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent_name = ".".join(parts[:i])
            if parent_name not in sys.modules:
                pkg = types.ModuleType(parent_name)
                pkg.__path__ = []  # type: ignore[attr-defined]
                monkeypatch.setitem(sys.modules, parent_name, pkg)
        monkeypatch.setitem(sys.modules, name, mod)
        if len(parts) > 1:
            setattr(sys.modules[".".join(parts[:-1])], parts[-1], mod)

    class _FakeSchema:
        def convert_humming(self, *, tensors: dict[str, Any], **kw: Any) -> tuple[Any, dict[str, Any]]:
            return self, tensors

    class _FakeBaseWeightSchema:
        @staticmethod
        def from_config(cfg: dict[str, Any]) -> _FakeSchema:
            return _FakeSchema()

    class _FakeGemmType:
        INDEXED = types.SimpleNamespace(value="indexed")

    def _prepare_tensors(*, tensors: dict[str, Any], shape_n: int, shape_k: int, **kw: Any) -> tuple[Any, dict[str, Any]]:
        is_w13 = shape_k == 64
        mode = types.SimpleNamespace(
            has_group_scale=w13_has_group if is_w13 else False,
            has_secondary_scale=False,
        )
        cfg = types.SimpleNamespace(
            shape_n=shape_n,
            shape_k=shape_k + (w13_pad_k if is_w13 else 0),
            pad_shape_n=0,
            pad_shape_k=w13_pad_k if is_w13 else 0,
            input_quant_mode=mode,
            a_dtype=types.SimpleNamespace(num_bits=8),
            name="w13" if is_w13 else "w2",
        )
        return cfg, tensors

    def _get_heuristics(**kw: Any) -> list[Any]:
        return [(0, 100000, {"block_shape": [64, 128], "use_stream_k": False})]

    def _quant_direct(x: _CpuTensor) -> tuple[_CpuTensor, _CpuTensor]:
        rows, k = x.shape
        vals = x.to_flat_list()
        q_vals: list[float] = []
        s_vals: list[float] = []
        for r in range(rows):
            row = vals[r * k : (r + 1) * k]
            amax = max(max(abs(v) for v in row), 1e-12)
            sc = _f32(amax / 448.0)
            s_vals.append(sc)
            q_vals.extend(_cast(v / sc, "float8_e4m3fn") for v in row)
        return _CpuTensor(q_vals, (rows, k), "float8_e4m3fn"), _CpuTensor(s_vals, (rows, 1), "float32")

    def _may_process_input(config: Any, *, inputs: _CpuTensor) -> tuple[Any, Any, Any]:
        may_process_calls.append((config.name, inputs.shape))
        q, sc = _quant_direct(inputs)
        if config.name == "w13":
            if w13_scale_mode == "reciprocal":
                sc = 1.0 / sc
            elif w13_scale_mode == "mismatch":
                sc = sc * 3.5
            if w13_scale_ndim == 1:
                sc = sc.reshape(inputs.shape[0])
            if w13_has_group:
                return q, sc, None
        return q, None, sc

    def _humming_forward(config: Any, **kwargs: Any) -> _CpuTensor:
        humming_calls.append({"name": config.name, **kwargs})
        return kwargs["outputs"]

    vllm_envs = types.ModuleType("vllm.envs")
    vllm_envs.VLLM_BATCH_INVARIANT = False  # type: ignore[attr-defined]
    vllm_humming = types.ModuleType("vllm.utils.humming")
    vllm_humming.BaseWeightSchema = _FakeBaseWeightSchema  # type: ignore[attr-defined]
    vllm_humming.GemmType = _FakeGemmType  # type: ignore[attr-defined]
    vllm_humming.get_heuristics_config = _get_heuristics  # type: ignore[attr-defined]
    vllm_humming.may_process_input = _may_process_input  # type: ignore[attr-defined]
    vllm_humming.prepare_and_transform_humming_tensors = _prepare_tensors  # type: ignore[attr-defined]
    vllm_humming.humming_forward = _humming_forward  # type: ignore[attr-defined]

    quant_utils = types.ModuleType("vllm.model_executor.layers.quantization.utils.quant_utils")
    quant_utils.kFp8DynamicTokenSym = "kFp8DynamicTokenSym"  # type: ignore[attr-defined]
    quant_utils.kFp8Dynamic128Sym = "kFp8Dynamic128Sym"  # type: ignore[attr-defined]
    humming_schema = types.ModuleType("vllm.model_executor.layers.quantization.utils.humming.schema")
    humming_schema.quant_key_to_input_schema = lambda key: f"schema:{key}"  # type: ignore[attr-defined]
    align_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.moe_align_block_size")
    align_mod.moe_align_block_size = lambda ids, bs, ne, ignore_invalid_experts=True: ("s", "e", "n")  # type: ignore[attr-defined]

    fake_moe_triton = types.ModuleType("funding_entity_extractor.sm90._moe_triton")

    def _fake_situ(gate_up: _CpuTensor, weights: Any, src2dst: Any, gc: float, uc: float, *, scale_is_2d: bool, invert_scale: bool):
        rows, n = gate_up.shape[0], gate_up.shape[1] // 2
        q = fake_torch.zeros((rows, n), dtype="float8_e4m3fn")
        sc = fake_torch.zeros((rows, 1) if scale_is_2d else (rows,), dtype="float32").fill_(1.0)
        return q, sc

    fake_moe_triton.situ_quantize_fp8_per_token = _fake_situ  # type: ignore[attr-defined]

    _register_pkg_tree("vllm.envs", vllm_envs)
    _register_pkg_tree("vllm.utils.humming", vllm_humming)
    _register_pkg_tree("vllm.model_executor.layers.quantization.utils.quant_utils", quant_utils)
    _register_pkg_tree("vllm.model_executor.layers.quantization.utils.humming.schema", humming_schema)
    _register_pkg_tree("vllm.model_executor.layers.fused_moe.moe_align_block_size", align_mod)
    monkeypatch.setitem(sys.modules, "funding_entity_extractor.sm90._moe_triton", fake_moe_triton)

    if ops_fn is not None:
        custom_ops = types.ModuleType("vllm._custom_ops")

        def _wrapped_ops(x: _CpuTensor, scale: Any, *, use_per_token_if_dynamic: bool = False):
            ops_calls.append((x.shape, x.is_contiguous()))
            return ops_fn(x, scale, use_per_token_if_dynamic=use_per_token_if_dynamic, quant_direct=_quant_direct)

        custom_ops.scaled_fp8_quant = _wrapped_ops  # type: ignore[attr-defined]
        _register_pkg_tree("vllm._custom_ops", custom_ops)
    else:
        monkeypatch.delitem(sys.modules, "vllm._custom_ops", raising=False)
        if "vllm" in sys.modules and hasattr(sys.modules["vllm"], "_custom_ops"):
            monkeypatch.delattr(sys.modules["vllm"], "_custom_ops", raising=False)

    return {
        "may_process_calls": may_process_calls,
        "ops_calls": ops_calls,
        "humming_calls": humming_calls,
    }


def _make_dummy_moe_weights() -> dict[str, tuple[_CpuTensor, _CpuTensor]]:
    return {
        "w13": (
            _CpuTensor([1.0] * (2 * 64 * 64), (2, 64, 64), "float8_e4m3fn"),
            _CpuTensor([127.0] * (2 * 64 * 2), (2, 64, 2), "uint8"),
        ),
        "w2": (
            _CpuTensor([1.0] * (2 * 64 * 32), (2, 64, 32), "float8_e4m3fn"),
            _CpuTensor([127.0] * (2 * 64 * 1), (2, 64, 1), "uint8"),
        ),
    }


def test_humming_w13_fast_ops_quant_direct_reciprocal_and_off_fallbacks(monkeypatch):
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _standard_ops(x: _CpuTensor, scale: Any, *, use_per_token_if_dynamic: bool, quant_direct: Any):
        assert scale is None and use_per_token_if_dynamic is True
        return quant_direct(x)

    # 1. Direct mode (2D scale) with non-contiguous runtime activation input.
    rec_direct = _setup_humming_mocks(
        monkeypatch, fake_torch=fake_torch, w13_scale_mode="direct", w13_scale_ndim=2, ops_fn=_standard_ops
    )
    exp_direct = moe_fp8_sm90.HummingFp8W8A8Experts(_make_dummy_moe_weights(), ((64, 64), (64, 32)))
    assert exp_direct._w13_fast_ops_quant_mode == "direct"
    assert exp_direct._w13_scale_is_2d is True
    rec_direct["may_process_calls"].clear()
    rec_direct["ops_calls"].clear()

    # Non-contiguous [3, 64] view (transpose of [64, 3]).
    x_noncontig = _CpuTensor([float((i % 9) + 1) * 4.48 for i in range(64 * 3)], (64, 3), "bfloat16").t()
    assert not x_noncontig.is_contiguous()
    ids = _CpuTensor([0.0] * (3 * 8), (3, 8), "int32")
    exp_direct(x_noncontig, ids, None, None, num_global_experts=2, gate_cap=4.0, up_cap=25.0)
    assert rec_direct["may_process_calls"] == []
    assert rec_direct["ops_calls"] == [((3, 64), True)]
    w13_call = rec_direct["humming_calls"][0]
    assert w13_call["name"] == "w13"
    assert w13_call["input_scale"].shape == (3, 1)
    assert "input_scale_2" not in w13_call

    # 2. Reciprocal mode (1D scale) verifies scale inversion & 1D reshape.
    rec_recip = _setup_humming_mocks(
        monkeypatch, fake_torch=fake_torch, w13_scale_mode="reciprocal", w13_scale_ndim=1, ops_fn=_standard_ops
    )
    exp_recip = moe_fp8_sm90.HummingFp8W8A8Experts(_make_dummy_moe_weights(), ((64, 64), (64, 32)))
    assert exp_recip._w13_fast_ops_quant_mode == "reciprocal"
    assert exp_recip._w13_scale_is_2d is False
    rec_recip["may_process_calls"].clear()
    rec_recip["ops_calls"].clear()

    x_const = _CpuTensor([44.8] * (4 * 64), (4, 64), "bfloat16")
    ids4 = _CpuTensor([0.0] * (4 * 8), (4, 8), "int32")
    exp_recip(x_const, ids4, None, None, num_global_experts=2, gate_cap=4.0, up_cap=25.0)
    assert rec_recip["may_process_calls"] == []
    assert rec_recip["ops_calls"] == [((4, 64), True)]
    w13_recip_scale = rec_recip["humming_calls"][0]["input_scale"]
    assert w13_recip_scale.shape == (4,)
    # amax=44.8 => direct scale ~ 0.1 => reciprocal scale ~ 10.0.
    assert w13_recip_scale.to_flat_list() == pytest.approx([10.0] * 4, rel=1e-2)

    # 3. Fallback to "off": mismatched scales, non-zero pad_shape_k, group scales, or ops raising.
    _setup_humming_mocks(
        monkeypatch, fake_torch=fake_torch, w13_scale_mode="mismatch", ops_fn=_standard_ops
    )
    exp_mismatch = moe_fp8_sm90.HummingFp8W8A8Experts(_make_dummy_moe_weights(), ((64, 64), (64, 32)))
    assert exp_mismatch._w13_fast_ops_quant_mode == "off"

    _setup_humming_mocks(
        monkeypatch, fake_torch=fake_torch, w13_scale_mode="direct", w13_pad_k=16, ops_fn=_standard_ops
    )
    exp_padded = moe_fp8_sm90.HummingFp8W8A8Experts(_make_dummy_moe_weights(), ((64, 64), (64, 32)))
    assert exp_padded._w13_fast_ops_quant_mode == "off"

    _setup_humming_mocks(
        monkeypatch, fake_torch=fake_torch, w13_scale_mode="direct", w13_has_group=True, ops_fn=_standard_ops
    )
    exp_group = moe_fp8_sm90.HummingFp8W8A8Experts(_make_dummy_moe_weights(), ((64, 64), (64, 32)))
    assert exp_group._w13_fast_ops_quant_mode == "off"

    def _failing_ops(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("CUDA ops unavailable")

    rec_fail = _setup_humming_mocks(
        monkeypatch, fake_torch=fake_torch, w13_scale_mode="direct", ops_fn=_failing_ops
    )
    exp_fail = moe_fp8_sm90.HummingFp8W8A8Experts(_make_dummy_moe_weights(), ((64, 64), (64, 32)))
    assert exp_fail._w13_fast_ops_quant_mode == "off"
    rec_fail["may_process_calls"].clear()
    exp_fail(x_const, ids4, None, None, num_global_experts=2, gate_cap=4.0, up_cap=25.0)
    assert rec_fail["may_process_calls"] == [("w13", (4, 64))]


# ---------------------------------------------------------------------------
# 4. Native vLLM V1 EngineCore._should_throttle_prefills Hysteresis Gating
# ---------------------------------------------------------------------------


def test_sm90_patch_spec_scheduler_fields_validation_and_defaults():
    u1 = Sm90PatchSpec.unit1_default()
    u2 = Sm90PatchSpec.unit2_default()
    u3 = Sm90PatchSpec.unit3_default()
    verified = Sm90PatchSpec.sm90_verified_default()

    for sp in (u1, u2, u3):
        assert sp.prefill_throttle_low_ratio is None
        assert sp.prefill_throttle_high_ratio == pytest.approx(0.90)
        assert sp.has_scheduler_flags is False

    assert verified.prefill_throttle_low_ratio == pytest.approx(0.50)
    assert verified.prefill_throttle_high_ratio == pytest.approx(0.90)
    assert verified.has_scheduler_flags is True
    assert Sm90PatchSpec.from_json(verified.to_json()) == verified
    assert Sm90PatchSpec.from_dict(verified.to_dict()) == verified

    # Backwards-compatible deserialization of older spec dicts without scheduler keys.
    legacy_dict = {
        k: v
        for k, v in u3.to_dict().items()
        if k not in ("prefill_throttle_low_ratio", "prefill_throttle_high_ratio")
    }
    assert Sm90PatchSpec.from_dict(legacy_dict) == u3

    # Validation checks.
    for bad_low in (0.0, -0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="prefill_throttle_low_ratio"):
            Sm90PatchSpec(prefill_throttle_low_ratio=bad_low)  # type: ignore[arg-type]
    for bad_high in (0.0, -0.5, 1.5, float("nan"), False):
        with pytest.raises(ValueError, match="prefill_throttle_high_ratio"):
            Sm90PatchSpec(prefill_throttle_high_ratio=bad_high)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefill_throttle_low_ratio must be <="):
        Sm90PatchSpec(prefill_throttle_low_ratio=0.95, prefill_throttle_high_ratio=0.90)


def test_prefill_throttle_hysteresis_state_machine_and_registry_hook(monkeypatch):
    orig_return = {"value": False}

    class _FakeScheduler:
        def __init__(self, max_reqs: int = 100) -> None:
            self.max_num_active_reqs = max_reqs
            self.running: list[int] = []
            self.waiting: list[int] = []
            self.kv_holding_waiting: list[int] = []
            self.async_kv_waiting: list[int] = []

    class _FakeEngineCore:
        def __init__(self, sched: Any) -> None:
            self.scheduler = sched

        def _should_throttle_prefills(self) -> bool:
            return orig_return["value"]

    core_mod = types.ModuleType("vllm.v1.engine.core")
    core_mod.EngineCore = _FakeEngineCore  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core", core_mod)

    # Disabled when prefill_throttle_low_ratio is None.
    assert scheduler_sm90.apply_prefill_throttle_hysteresis(Sm90PatchSpec.unit3_default()) is False

    # Apply with low=0.50 (wm=50), high=0.90 (wm=90) at max_reqs=100.
    spec = Sm90PatchSpec.sm90_verified_default()
    assert scheduler_sm90.apply_prefill_throttle_hysteresis(spec) is True
    assert scheduler_sm90.apply_prefill_throttle_hysteresis(spec) is False  # idempotent

    sched = _FakeScheduler(max_reqs=100)
    ec = _FakeEngineCore(sched)

    # 1. 0 running -> always open (never throttle when GPU idle), even if orig returns True.
    sched.running = []
    sched.waiting = [1, 2, 3]
    orig_return["value"] = True
    assert ec._should_throttle_prefills() is False
    assert getattr(ec, "_sm90_refill_open") is True
    orig_return["value"] = False

    # 2. Refilling: 30 (<50) -> open; 70 (between 50 and 90 while open) -> stays open.
    sched.running = list(range(30))
    assert ec._should_throttle_prefills() is False
    sched.running = list(range(70))
    assert ec._should_throttle_prefills() is False
    assert getattr(ec, "_sm90_refill_open") is True

    # 3. Reaches high_wm (90) -> closes refill and throttles!
    sched.running = list(range(90))
    assert ec._should_throttle_prefills() is True
    assert getattr(ec, "_sm90_refill_open") is False

    # 4. Drains to 70 and 50 (still >= low_wm=50) -> stays throttled (hysteresis)!
    sched.running = list(range(70))
    assert ec._should_throttle_prefills() is True
    sched.running = list(range(50))
    assert ec._should_throttle_prefills() is True

    # 5. Drops below low_wm (49 < 50) -> re-opens refill burst!
    sched.running = list(range(49))
    assert ec._should_throttle_prefills() is False
    assert getattr(ec, "_sm90_refill_open") is True

    # 6. Native orig_fn True is still respected when n_run > 0 and refill is open.
    orig_return["value"] = True
    assert ec._should_throttle_prefills() is True
    orig_return["value"] = False

    # 7. kv_holding_waiting / async_kv_waiting count as waiting queues.
    sched.waiting = []
    sched.kv_holding_waiting = [1]
    sched.running = list(range(90))
    assert ec._should_throttle_prefills() is True

    # 8. All waiting queues empty -> closes refill and delegates cleanly to orig_fn (False).
    sched.kv_holding_waiting = []
    sched.async_kv_waiting = []
    sched.running = list(range(90))
    assert ec._should_throttle_prefills() is False
    assert getattr(ec, "_sm90_refill_open") is False

    # 9. Live spec update via re-applying a tighter spec updates thresholds.
    tighter = Sm90PatchSpec(enabled=True, prefill_throttle_low_ratio=0.20, prefill_throttle_high_ratio=0.60)
    assert scheduler_sm90.apply_prefill_throttle_hysteresis(tighter) is False
    sched.waiting = [1]
    sched.running = list(range(60))
    assert ec._should_throttle_prefills() is True
    sched.running = list(range(25))
    assert ec._should_throttle_prefills() is True
    sched.running = list(range(19))
    assert ec._should_throttle_prefills() is False


def test_subprocess_sitecustomize_patches_engine_core_without_importing_torch(tmp_path: Path):
    fake_root = tmp_path / "fake_vllm_core"
    core_dir = fake_root / "vllm" / "v1" / "engine"
    core_dir.mkdir(parents=True)
    for pkg in (fake_root / "vllm", fake_root / "vllm" / "v1", core_dir):
        (pkg / "__init__.py").write_text("", encoding="utf-8")
    (core_dir / "core.py").write_text(
        "class EngineCore:\n"
        "    def __init__(self, scheduler): self.scheduler = scheduler\n"
        "    def _should_throttle_prefills(self): return False\n",
        encoding="utf-8",
    )

    spec = Sm90PatchSpec.sm90_verified_default()
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    base_env["PYTHONPATH"] = str(fake_root)
    base_env[ENV_FORCE_SM90_FOR_TESTS] = "1"
    boot_env = build_bootstrap_env(spec, base_env)

    probe = (
        "import json, os, sys, types\n"
        "import vllm.v1.engine.core as ec_mod\n"
        "sched = types.SimpleNamespace(running=list(range(460)), waiting=[1], max_num_active_reqs=512)\n"
        "ec = ec_mod.EngineCore(sched)\n"
        "print(json.dumps({\n"
        "    'patched': getattr(ec_mod.EngineCore, '_sm90_patched_prefill_throttle', False),\n"
        "    'throttled_at_460': ec._should_throttle_prefills(),\n"
        "    'torch_loaded': 'torch' in sys.modules,\n"
        "    'triton_loaded': 'triton' in sys.modules,\n"
        "    'inkling_loaded': any(m.startswith('vllm.models.inkling2') for m in sys.modules),\n"
        "    'digest': os.environ.get('INKLING_SM90_ACTIVE_DIGEST'),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=boot_env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["patched"] is True
    assert data["throttled_at_460"] is True
    assert data["torch_loaded"] is False
    assert data["triton_loaded"] is False
    assert data["inkling_loaded"] is False
    assert data["digest"] == spec.digest()


# ---------------------------------------------------------------------------
# 5. Optional In-Process V1 Engine Toggle (INKLING_VLLM_INPROC=1)
# ---------------------------------------------------------------------------


def test_offline_vllm_backend_inproc_env_toggle_and_restore(monkeypatch):
    observed_env: list[str | None] = []
    should_raise = {"boom": False}

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            observed_env.append(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"))
            if should_raise["boom"]:
                raise RuntimeError("init failed")

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncLLM:
        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            observed_env.append(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"))
            return cls()

        def shutdown(self) -> None:
            return None

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    arg_utils = types.ModuleType("vllm.engine.arg_utils")
    arg_utils.AsyncEngineArgs = _FakeAsyncEngineArgs  # type: ignore[attr-defined]
    async_llm_mod = types.ModuleType("vllm.v1.engine.async_llm")
    async_llm_mod.AsyncLLM = _FakeAsyncLLM  # type: ignore[attr-defined]
    reg_mod = types.ModuleType("vllm.model_executor.models.registry")
    reg_mod.ModelRegistry = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_supported_archs=lambda: ["Inkling2LoopForConditionalGeneration"]
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", async_llm_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", reg_mod)

    prof = get_profile("inkling-2-mini")
    try:
        # 1. INKLING_VLLM_INPROC unset -> VLLM_ENABLE_V1_MULTIPROCESSING stays unset.
        monkeypatch.delenv("INKLING_VLLM_INPROC", raising=False)
        monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
        with OfflineVllmBackend(profile=prof):
            pass
        assert observed_env[-1] is None
        assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ

        # 2. INKLING_VLLM_INPROC=1 -> temporarily sets VLLM_ENABLE_V1_MULTIPROCESSING="0" and restores.
        monkeypatch.setenv("INKLING_VLLM_INPROC", "1")
        with OfflineVllmBackend(profile=prof):
            pass
        assert observed_env[-1] == "0"
        assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ

        # 3. Exception during open() still restores os.environ cleanly.
        should_raise["boom"] = True
        with pytest.raises(RuntimeError, match="init failed"):
            OfflineVllmBackend(profile=prof).open()
        assert observed_env[-1] == "0"
        assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ
        should_raise["boom"] = False

        # 4. Explicit VLLM_ENABLE_V1_MULTIPROCESSING="1" is never overridden.
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
        with OfflineVllmBackend(profile=prof):
            pass
        assert observed_env[-1] == "1"
        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"

        # 5. OfflineVllmAsyncBackend is unaffected by INKLING_VLLM_INPROC=1.
        monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
        with OfflineVllmAsyncBackend(profile=prof):
            pass
        assert observed_env[-1] is None
        assert "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ
    finally:
        registry.reset_registry_for_tests()


# ---------------------------------------------------------------------------
# 6. Clean Import Hygiene (Zero torch / triton / vllm on top-level import)
# ---------------------------------------------------------------------------


def test_clean_import_unit3b_exports_zero_torch_triton_vllm():
    _, src_dir = bootstrap_pythonpath_entries()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    env["PYTHONPATH"] = src_dir
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import funding_entity_extractor as fee\n"
                "from funding_entity_extractor.sm90 import scheduler_sm90\n"
                "assert fee.VALID_PROMPT_TEMPLATES == frozenset(('stock_137', 'ct1_b64'))\n"
                "assert fee.WireCodecManifest().prompt_template == 'stock_137'\n"
                "assert callable(fee.read_model_wire_manifest)\n"
                "assert callable(fee.detect_model_prompt_template)\n"
                "assert callable(scheduler_sm90.apply_prefill_throttle_hysteresis)\n"
                "assert 'torch' not in sys.modules, 'torch leaked'\n"
                "assert 'triton' not in sys.modules, 'triton leaked'\n"
                "assert 'vllm' not in sys.modules, 'vllm leaked'\n"
                "print('OK')\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"
