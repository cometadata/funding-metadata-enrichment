"""CPU unit tests for W6B/W7 runtime checks:
1. Fused 1D `bias_1d` in `fused_add_softcap_argmax` + exact BF16 rounding equivalence.
2. Regression: `apply_lm_head_fp8_w8a8_dspark` quantizes `lm_head._sm90_fp8_weight`
   while leaving `Inkling2MarkovHead.fold` / `step` unquantized and `speculator` unpatched.
3. Subprocess sitecustomize registry checks and unchanged
   `Sm90PatchSpec.sm90_verified_default().digest() == "df111da926e60c42"`.
4. `VllmEngineSpec.gpu_replicas`, `INKLING_GPU_REPLICAS`, and `MultiReplicaOfflineVllmBackend`
   sequential open, rollback, strided sharding, concurrent execution, and exact order reassembly.
"""

from __future__ import annotations

from dataclasses import replace
import importlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import threading
import time
import types
from typing import Any

import pytest

from funding_entity_extractor.backends import BackendConnectionSpec, open_backend
from funding_entity_extractor.backends.vllm_offline import (
    MultiReplicaOfflineVllmBackend,
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
)
from funding_entity_extractor.models import EncodedRequest, TokenPrompt
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import VllmEngineSpec, get_profile
from funding_entity_extractor.sm90 import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    Sm90PatchSpec,
    bootstrap_pythonpath_entries,
    build_bootstrap_env,
    linear_fp8_sm90,
    logits_dspark,
)


# ---------------------------------------------------------------------------
# Lightweight CPU tensor & fake torch/triton helpers
# ---------------------------------------------------------------------------


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16_round(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        if bits & 0x7FFFFF:
            return float("nan")
        return x
    rbits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rbits))[0]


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
    if dtype in ("int32", "int64"):
        return float(int(val))
    return float(val)


class _Tensor:
    """Minimal strided pure-Python tensor supporting views, slicing, copy_, and ops."""

    def __init__(
        self,
        storage: list[float],
        shape: tuple[int, ...],
        dtype: str = "bfloat16",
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
    def data(self) -> _Tensor:
        return self

    @property
    def T(self) -> _Tensor:
        return self.t()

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
        idx = [0] * len(self.shape)
        while True:
            off = self._offset
            for d, i in enumerate(idx):
                off += i * self._strides[d]
            offsets.append(off)
            for d in range(len(self.shape) - 1, -1, -1):
                idx[d] += 1
                if idx[d] < self.shape[d]:
                    break
                idx[d] = 0
            else:
                break
        return offsets

    def to_flat_list(self) -> list[float]:
        return [self._storage[o] for o in self._iter_offsets()]

    def contiguous(self) -> _Tensor:
        if self.is_contiguous() and self._offset == 0 and len(self._storage) == self.numel():
            return self
        return _Tensor(self.to_flat_list(), self.shape, self.dtype)

    def to(self, dtype: str) -> _Tensor:
        return _Tensor([_cast(v, dtype) for v in self.to_flat_list()], self.shape, dtype)

    def copy_(self, src: _Tensor) -> _Tensor:
        vals = src.to_flat_list()
        offs = self._iter_offsets()
        assert len(vals) == len(offs)
        for o, v in zip(offs, vals, strict=True):
            self._storage[o] = _cast(v, self.dtype)
        return self

    def fill_(self, val: float) -> _Tensor:
        c = _cast(val, self.dtype)
        for o in self._iter_offsets():
            self._storage[o] = c
        return self

    def zero_(self) -> _Tensor:
        return self.fill_(0.0)

    def t(self) -> _Tensor:
        assert self.ndim == 2
        return _Tensor(
            self._storage,
            (self.shape[1], self.shape[0]),
            self.dtype,
            strides=(self._strides[1], self._strides[0]),
            offset=self._offset,
        )

    def view(self, *dims: Any) -> _Tensor:
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        out = list(dims)
        neg = -1
        known = 1
        for i, d in enumerate(out):
            if d == -1:
                neg = i
            else:
                known *= int(d)
        if neg != -1:
            out[neg] = self.numel() // known
        new_shape = tuple(int(d) for d in out)
        if self.is_contiguous():
            return _Tensor(
                self._storage,
                new_shape,
                self.dtype,
                strides=_contiguous_strides(new_shape),
                offset=self._offset,
            )
        return _Tensor(self.to_flat_list(), new_shape, self.dtype)

    def reshape(self, *dims: Any) -> _Tensor:
        return self.view(*dims)

    def abs(self) -> _Tensor:
        return _Tensor([abs(v) for v in self.to_flat_list()], self.shape, self.dtype)

    def amax(self, dim: int = -1, keepdim: bool = False) -> _Tensor:
        assert self.ndim == 2 and dim in (-1, 1)
        rows, cols = self.shape
        flat = self.to_flat_list()
        vals = [max(flat[r * cols : (r + 1) * cols]) for r in range(rows)]
        return _Tensor(vals, (rows, 1) if keepdim else (rows,), self.dtype)

    def clamp(self, min: float | None = None, max: float | None = None) -> _Tensor:
        vals: list[float] = []
        for v in self.to_flat_list():
            if min is not None and v < min:
                v = min
            if max is not None and v > max:
                v = max
            vals.append(_cast(v, self.dtype))
        return _Tensor(vals, self.shape, self.dtype)

    def squeeze(self, dim: int = -1) -> _Tensor:
        if dim < 0:
            dim += self.ndim
        assert self.shape[dim] == 1
        new_shape = self.shape[:dim] + self.shape[dim + 1 :]
        new_strides = self._strides[:dim] + self._strides[dim + 1 :]
        return _Tensor(self._storage, new_shape, self.dtype, strides=new_strides, offset=self._offset)

    def new_zeros(self, *shape: int) -> _Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _Tensor([0.0] * _prod(shape), tuple(shape), self.dtype)

    def __mul__(self, other: float) -> _Tensor:
        return _Tensor([_cast(v * float(other), self.dtype) for v in self.to_flat_list()], self.shape, self.dtype)

    def __truediv__(self, other: _Tensor) -> _Tensor:
        assert self.ndim == 2 and other.ndim == 2 and other.shape[1] == 1
        rows, cols = self.shape
        a = self.to_flat_list()
        b = other.to_flat_list()
        out = [_cast(a[r * cols + c] / b[r], self.dtype) for r in range(rows) for c in range(cols)]
        return _Tensor(out, self.shape, self.dtype)

    def __add__(self, other: _Tensor) -> _Tensor:
        if self.ndim == 2 and other.ndim == 1 and self.shape[1] == other.shape[0]:
            rows, cols = self.shape
            a = self.to_flat_list()
            b = other.to_flat_list()
            out = [_cast(a[r * cols + c] + b[c], self.dtype) for r in range(rows) for c in range(cols)]
            return _Tensor(out, self.shape, self.dtype)
        raise NotImplementedError

    def __getitem__(self, key: Any) -> _Tensor:
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            new_len = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)
            new_shape = (new_len, *self.shape[1:])
            new_strides = (self._strides[0] * step, *self._strides[1:])
            return _Tensor(
                self._storage,
                new_shape,
                self.dtype,
                strides=new_strides,
                offset=self._offset + start * self._strides[0],
            )
        if isinstance(key, int):
            if key < 0:
                key += self.shape[0]
            return _Tensor(
                self._storage,
                self.shape[1:],
                self.dtype,
                strides=self._strides[1:],
                offset=self._offset + key * self._strides[0],
            )
        if isinstance(key, list):
            assert self.ndim in (1, 2)
            if self.ndim == 1:
                flat = self.to_flat_list()
                return _Tensor([flat[int(i)] for i in key], (len(key),), self.dtype)
            cols = self.shape[1]
            flat = self.to_flat_list()
            out: list[float] = []
            for i in key:
                row_i = int(i)
                out.extend(flat[row_i * cols : (row_i + 1) * cols])
            return _Tensor(out, (len(key), cols), self.dtype)
        if isinstance(key, tuple) and len(key) == 2:
            k0, k1 = key
            if isinstance(k0, slice) and isinstance(k1, int):
                # Supports base_logits[:, i] on 3D tensor preserving non-contiguous row stride & unit col stride.
                r_start, r_stop, r_step = k0.indices(self.shape[0])
                r_len = max(0, (r_stop - r_start + r_step - 1) // r_step)
                if k1 < 0:
                    k1 += self.shape[1]
                new_shape = (r_len, *self.shape[2:])
                new_strides = (self._strides[0] * r_step, *self._strides[2:])
                return _Tensor(
                    self._storage,
                    new_shape,
                    self.dtype,
                    strides=new_strides,
                    offset=self._offset + r_start * self._strides[0] + k1 * self._strides[1],
                )
            if isinstance(k0, slice) and isinstance(k1, slice):
                r0, r1, rs = k0.indices(self.shape[0])
                c0, c1, cs = k1.indices(self.shape[1])
                r_len = max(0, (r1 - r0 + rs - 1) // rs)
                c_len = max(0, (c1 - c0 + cs - 1) // cs)
                return _Tensor(
                    self._storage,
                    (r_len, c_len),
                    self.dtype,
                    strides=(self._strides[0] * rs, self._strides[1] * cs),
                    offset=self._offset + r0 * self._strides[0] + c0 * self._strides[1],
                )
        raise NotImplementedError(f"Unsupported __getitem__ key: {key!r}")

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], slice) and isinstance(key[1], int):
            r0, r1, rs = key[0].indices(self.shape[0])
            col = key[1]
            vals = value.to_flat_list() if isinstance(value, _Tensor) else list(value)
            for idx_pos, row in enumerate(range(r0, r1, rs)):
                off = self._offset + row * self._strides[0] + col * self._strides[1]
                self._storage[off] = _cast(vals[idx_pos], self.dtype)
            return
        raise NotImplementedError(f"Unsupported __setitem__ key: {key!r}")


def _make_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float32 = "float32"  # type: ignore[attr-defined]
    mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    mod.float8_e4m3fn = "float8_e4m3fn"  # type: ignore[attr-defined]
    mod.int32 = "int32"  # type: ignore[attr-defined]
    mod.int64 = "int64"  # type: ignore[attr-defined]
    mod.Tensor = _Tensor  # type: ignore[attr-defined]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> None:
            return None

    def _empty(shape: tuple[int, ...], *, dtype: str = "float32", device: Any = None) -> _Tensor:
        return _Tensor([0.0] * _prod(shape), tuple(shape), dtype)

    def _cat(tensors: list[_Tensor], dim: int = -1) -> _Tensor:
        assert dim in (-1, 1) and all(t.ndim == 2 for t in tensors)
        rows = tensors[0].shape[0]
        total_cols = sum(t.shape[1] for t in tensors)
        flats = [t.to_flat_list() for t in tensors]
        out: list[float] = []
        for r in range(rows):
            for t, f in zip(tensors, flats, strict=True):
                c = t.shape[1]
                out.extend(f[r * c : (r + 1) * c])
        return _Tensor(out, (rows, total_cols), tensors[0].dtype)

    def _addmm(bias: _Tensor, mat1: _Tensor, mat2: _Tensor, *, out_dtype: str | None = None) -> _Tensor:
        m, k = mat1.shape
        k2, n = mat2.shape
        assert k == k2
        dt = out_dtype or bias.dtype
        a = mat1.to_flat_list()
        b = mat2.to_flat_list()
        bias_vals = bias.to_flat_list()
        out: list[float] = []
        for r in range(m):
            for c in range(n):
                acc = bias_vals[r * n + c] if bias.ndim == 2 else bias_vals[c]
                for kk in range(k):
                    acc += a[r * k + kk] * b[kk * n + c]
                out.append(_cast(acc, dt))
        return _Tensor(out, (m, n), dt)

    mod.no_grad = _NoGrad  # type: ignore[attr-defined]
    mod.empty = _empty  # type: ignore[attr-defined]
    mod.cat = _cat  # type: ignore[attr-defined]
    mod.addmm = _addmm  # type: ignore[attr-defined]
    return mod


# ---------------------------------------------------------------------------
# 1. Fused 1D `bias_1d` in `fused_add_softcap_argmax`
# ---------------------------------------------------------------------------


def _ref_stock_addmm_and_argmax_row(
    base_row: list[float],
    delta_row: list[float],
    bias_1d: list[float] | None,
    softcap: float | None,
    vocab_size: int,
) -> int:
    """Reference matching `addmm(fold_bias, latent, fold_weight.T)` BF16 + `add_softcap` + `greedy_argmax`."""
    best_val = float("-inf")
    best_idx = 0
    for idx in range(vocab_size):
        b = _f32(delta_row[idx])
        if bias_1d is not None:
            b = _bf16_round(_f32(b + _f32(bias_1d[idx])))
        x = _bf16_round(_f32(_f32(base_row[idx]) + b))
        if softcap is not None and softcap > 0.0:
            sc = _f32(softcap)
            val = _bf16_round(_f32(math.tanh(_f32(x / sc)) * sc))
        else:
            val = x
        if math.isnan(val):
            val = float("-inf")
        if val > best_val:
            best_val = val
            best_idx = idx
    return best_idx


def _ref_fused_stage1_stage2_with_bias1d(
    base_row: list[float],
    delta_row: list[float],
    bias_1d: list[float] | None,
    softcap: float | None,
    vocab_size: int,
    *,
    block_v: int = 8,
) -> int:
    """Exact mirror of `_fused_add_softcap_argmax_stage1_kernel` (with `HAS_BIAS_1D`) + stage2."""
    num_chunks = (vocab_size + block_v - 1) // block_v
    apply_sc = softcap is not None and softcap > 0.0
    sc = _f32(softcap) if apply_sc else _f32(1.0)
    inv_sc = _f32(1.0 / sc) if apply_sc else _f32(1.0)
    chunk_vals: list[float] = []
    chunk_idxs: list[int] = []
    for chunk_id in range(num_chunks):
        chunk_start = chunk_id * block_v
        vals: list[float] = []
        for lane in range(block_v):
            col = chunk_start + lane
            if col >= vocab_size:
                vals.append(float("-inf"))
                continue
            a = _f32(base_row[col])
            b = _f32(delta_row[col])
            if bias_1d is not None:
                b1 = _f32(bias_1d[col])
                b = _bf16_round(_f32(b + b1))
            x = _bf16_round(_f32(a + b))
            if apply_sc:
                v = _bf16_round(_f32(math.tanh(_f32(x * inv_sc)) * sc))
            else:
                v = x
            if math.isnan(v):
                v = float("-inf")
            vals.append(v)
        c_max = vals[0]
        c_local = 0
        for lane in range(1, block_v):
            if vals[lane] > c_max:
                c_max = vals[lane]
                c_local = lane
        chunk_vals.append(c_max)
        chunk_idxs.append(chunk_start + c_local)
    best_chunk = 0
    best_val = chunk_vals[0]
    for c in range(1, num_chunks):
        if chunk_vals[c] > best_val:
            best_val = chunk_vals[c]
            best_chunk = c
    return chunk_idxs[best_chunk]


def test_fused_add_softcap_argmax_bias_1d_rounding_and_launch_signature(monkeypatch: pytest.MonkeyPatch):
    rng = random.Random(2026)
    vocab_size = 37
    padded_vocab = 48

    # 1. Exact BF16 rounding equivalence with bias_1d across random inputs, ties, NaNs, and padded tails.
    for _ in range(30):
        base = [_bf16_round(rng.uniform(-25.0, 25.0)) for _ in range(padded_vocab)]
        delta = [_bf16_round(rng.uniform(-25.0, 25.0)) for _ in range(padded_vocab)]
        b1 = [_bf16_round(rng.uniform(-10.0, 10.0)) for _ in range(padded_vocab)]
        for p in range(vocab_size, padded_vocab):
            base[p] = 500.0
            delta[p] = 500.0
            b1[p] = 500.0
        for sc in (30.0, None):
            stock = _ref_stock_addmm_and_argmax_row(base, delta, b1, sc, vocab_size)
            fused = _ref_fused_stage1_stage2_with_bias1d(base, delta, b1, sc, vocab_size, block_v=8)
            assert fused == stock
            assert 0 <= fused < vocab_size

    # Tie introduced by bias_1d saturating two columns across different chunks -> leftmost wins.
    base_t = [0.0] * padded_vocab
    delta_t = [0.0] * padded_vocab
    b1_t = [0.0] * padded_vocab
    b1_t[11] = 200.0
    b1_t[27] = 260.0
    assert _ref_fused_stage1_stage2_with_bias1d(base_t, delta_t, b1_t, 30.0, vocab_size, block_v=8) == 11

    # 2. Verify Triton kernel launch args in `_logits_triton.fused_add_softcap_argmax`.
    fake_torch = _make_fake_torch()
    launches: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: Any) -> Any:
            def _launch(*args: Any, **kwargs: Any) -> None:
                launches.append((self.name, grid, args, kwargs))

            return _launch

    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = types.SimpleNamespace(constexpr=object)  # type: ignore[attr-defined]
    triton_utils.tldevice = types.SimpleNamespace()  # type: ignore[attr-defined]
    triton_utils.triton = types.SimpleNamespace(  # type: ignore[attr-defined]
        jit=lambda fn: _FakeKernel(fn.__name__),
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length() if n > 0 else 1,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    monkeypatch.delitem(sys.modules, "funding_entity_extractor.sm90._logits_triton", raising=False)

    lt = importlib.import_module("funding_entity_extractor.sm90._logits_triton")

    base_t2 = _Tensor([1.0] * (4 * 64), (4, 64), "bfloat16")
    delta_t2 = _Tensor([0.5] * (4 * 64), (4, 64), "bfloat16")
    b1_vec = _Tensor([0.25] * 64, (64,), "bfloat16")

    # Backward-compatible 4-arg call (bias_1d=None) -> HAS_BIAS_1D=False.
    out0 = lt.fused_add_softcap_argmax(base_t2, delta_t2, 30.0, 58)
    assert out0.shape == (4,) and out0.dtype == "int64"
    s1_name, s1_grid, s1_args, s1_kw = launches[-2]
    assert s1_name == "_fused_add_softcap_argmax_stage1_kernel"
    assert s1_grid == (4, 1)
    assert s1_args[0] is base_t2 and s1_args[1] is delta_t2 and s1_args[2] is delta_t2
    assert s1_kw["HAS_BIAS_1D"] is False
    assert s1_kw["APPLY_SOFTCAP"] is True

    # Fused 1D bias call -> HAS_BIAS_1D=True and Bias1D is b1_vec.
    out1 = lt.fused_add_softcap_argmax(base_t2, delta_t2, 30.0, 58, bias_1d=b1_vec)
    assert out1.shape == (4,) and out1.dtype == "int64"
    s1_name, _, s1_args, s1_kw = launches[-2]
    assert s1_name == "_fused_add_softcap_argmax_stage1_kernel"
    assert s1_args[2] is b1_vec
    assert s1_kw["HAS_BIAS_1D"] is True

    # Invalid bias_1d shapes/strides are rejected cleanly.
    with pytest.raises(AssertionError):
        lt.fused_add_softcap_argmax(base_t2, delta_t2, 30.0, 58, bias_1d=_Tensor([0.0] * 32, (32,), "bfloat16"))
    with pytest.raises(AssertionError):
        lt.fused_add_softcap_argmax(base_t2, delta_t2, 30.0, 58, bias_1d=_Tensor([0.0] * 64, (1, 64), "bfloat16"))


# ---------------------------------------------------------------------------
# 2. Regression: FP8 LM head stays active while Markov fold/step remain unquantized
# ---------------------------------------------------------------------------


def test_apply_lm_head_fp8_dspark_quantizes_lm_head_only_leaving_markov_unquantized(
    monkeypatch: pytest.MonkeyPatch,
):
    from funding_entity_extractor.sm90 import registry

    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert not hasattr(logits_dspark, "apply_fuse_dspark_speculator_argmax")
    assert "vllm.models.inkling2.speculator" not in registry.TARGET_MODULES

    fp8_linear_calls: list[tuple[tuple[int, ...], int, int, str | None]] = []
    orig_fold_calls = 0
    orig_step_calls = 0

    def _fake_fp8_linear(
        x: _Tensor,
        fp8_w: linear_fp8_sm90.Fp8LinearWeight,
        out: Any = None,
        out_dtype: Any = None,
    ) -> _Tensor:
        fp8_linear_calls.append((x.shape, fp8_w.logical_n, fp8_w.k, out_dtype))
        dt = out_dtype or "bfloat16"
        return _Tensor([0.5] * (x.shape[0] * fp8_w.logical_n), (x.shape[0], fp8_w.logical_n), dt)

    class _FakeMarkovHead:
        def __init__(self, rank: int = 16, padded_vocab: int = 64) -> None:
            self.markov_rank = rank
            self.padded_vocab = padded_vocab
            self.fold_weight: _Tensor | None = None
            self.fold_bias: _Tensor | None = None

        def fold(self, lm_head_weight: _Tensor) -> None:
            nonlocal orig_fold_calls
            orig_fold_calls += 1
            num_rows = lm_head_weight.shape[0]
            self.fold_weight = _Tensor([0.5] * (num_rows * self.markov_rank), (num_rows, self.markov_rank), "bfloat16")
            self.fold_bias = _Tensor([1.25] * num_rows, (num_rows,), "bfloat16")

        def step(self, state: _Tensor, prev_tokens: _Tensor, context: _Tensor) -> tuple[_Tensor, _Tensor]:
            nonlocal orig_step_calls
            orig_step_calls += 1
            return state, _Tensor([0.0] * (state.shape[0] * self.padded_vocab), (state.shape[0], self.padded_vocab), "bfloat16")

    class _FakeDSparkModel:
        def __init__(self, rank: int = 16, padded_vocab: int = 64, vocab_size: int = 58) -> None:
            self.config = types.SimpleNamespace(
                markov_rank=rank,
                vocab_size=vocab_size,
                final_logit_softcapping=30.0,
            )
            self.model = types.SimpleNamespace(markov_head=_FakeMarkovHead(rank=rank, padded_vocab=padded_vocab))
            self.lm_head: Any = None

        def attach_target(self, target_model: Any) -> None:
            self.lm_head = target_model.lm_head
            self.refresh_derived_weights()

        def refresh_derived_weights(self) -> None:
            self.model.markov_head.fold(self.lm_head.weight)

        def compute_base_logits(self, hidden: _Tensor) -> _Tensor:
            return _Tensor([0.2] * (hidden.shape[0] * 64), (hidden.shape[0], 64), "bfloat16")

        def markov_argmax(self, base_logits: _Tensor, bias: _Tensor) -> _Tensor:
            return _Tensor([0.0] * base_logits.shape[0], (base_logits.shape[0],), "int64")

    dspark_mod = types.ModuleType("vllm.models.inkling2.nvidia.dspark")
    dspark_mod.Inkling2MarkovHead = _FakeMarkovHead  # type: ignore[attr-defined]
    dspark_mod.Inkling2DSparkModel = _FakeDSparkModel  # type: ignore[attr-defined]
    dspark_mod.get_tensor_model_parallel_world_size = lambda: 1  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.dspark", dspark_mod)

    assert linear_fp8_sm90.apply_lm_head_fp8_w8a8_dspark(linear_fn=_fake_fp8_linear) is True
    assert linear_fp8_sm90.apply_lm_head_fp8_w8a8_dspark(linear_fn=_fake_fp8_linear) is False

    # Markov head methods must remain unpatched and unquantized.
    assert getattr(_FakeMarkovHead, "_sm90_patched_fp8_fold", False) is False
    assert getattr(_FakeMarkovHead, "_sm90_patched_fp8_step", False) is False
    assert not hasattr(_FakeMarkovHead, "step_fp8_unbiased")

    model = _FakeDSparkModel(rank=16, padded_vocab=64, vocab_size=58)
    target = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=_Tensor([0.5] * (64 * 32), (64, 32), "bfloat16"))
    )
    model.attach_target(target)

    fp8_lm = getattr(model.lm_head, "_sm90_fp8_weight", None)
    assert isinstance(fp8_lm, linear_fp8_sm90.Fp8LinearWeight)
    assert (fp8_lm.logical_n, fp8_lm.k, fp8_lm.padded_n) == (64, 32, 64)
    assert getattr(model.model.markov_head, "_sm90_fp8_fold_weight", None) is None
    assert orig_fold_calls == 1

    hidden = _Tensor([0.25] * (4 * 32), (4, 32), "bfloat16")
    out = model.compute_base_logits(hidden)
    assert out.shape == (4, 64) and out.dtype == "bfloat16"
    assert fp8_linear_calls == [((4, 32), 64, 32, "bfloat16")]

    # Markov head step runs stock implementation directly with no FP8 fold weight.
    state0 = _Tensor([0.0] * (2 * 16), (2, 16), "bfloat16")
    prev0 = _Tensor([1.0, 2.0], (2,), "int64")
    ctx0 = _Tensor([0.0] * (2 * 48), (2, 48), "float32")
    model.model.markov_head.step(state0, prev0, ctx0)
    assert orig_step_calls == 1


def test_registry_patches_dspark_model_without_touching_markov_head_or_speculator(tmp_path: Path):
    spec = Sm90PatchSpec.sm90_verified_default()
    # Digest MUST stay pinned to df111da926e60c42!
    assert spec.digest() == "df111da926e60c42"

    fake_root = tmp_path / "fake_vllm_w7"
    ink = fake_root / "vllm" / "models" / "inkling2"
    nv = ink / "nvidia"
    ops = nv / "ops"
    ops.mkdir(parents=True)
    for pkg in (fake_root / "vllm", fake_root / "vllm" / "models", ink, nv, ops):
        (pkg / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "vllm" / "distributed.py").write_text(
        "def get_tensor_model_parallel_world_size(): return 1\n", encoding="utf-8"
    )
    (ops / "attention.py").write_text(
        "def plan_decode_attention(*a, **kw): return 0\n", encoding="utf-8"
    )
    (ink / "speculator.py").write_text(
        "class Inkling2DSparkSpeculator:\n"
        "    def _sample_sequential(self, num_reqs, head_hidden): return None\n",
        encoding="utf-8",
    )
    (nv / "dspark.py").write_text(
        "from vllm.distributed import get_tensor_model_parallel_world_size\n"
        "from .ops.attention import plan_decode_attention\n"
        "class Inkling2DraftSelfAttention:\n"
        "    def forward(self, positions, x, cos_sin_cache): return None\n"
        "    def store_context_kv(self, context, positions, cos_sin_cache, slot_mapping): pass\n"
        "class Inkling2DraftMLP:\n"
        "    def forward(self, x): return None\n"
        "class Inkling2MarkovHead:\n"
        "    def fold(self, lm_head_weight): pass\n"
        "    def step(self, state, prev_tokens, context): return state, None\n"
        "class Inkling2DSparkModel:\n"
        "    def load_weights(self, weights): return set()\n"
        "    def attach_target(self, target_model): pass\n"
        "    def refresh_derived_weights(self): pass\n"
        "    def compute_base_logits(self, hidden_states): return None\n"
        "    def markov_argmax(self, base_logits, bias): return None\n",
        encoding="utf-8",
    )

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    base_env["PYTHONPATH"] = str(fake_root)
    base_env[ENV_FORCE_SM90_FOR_TESTS] = "1"
    boot_env = build_bootstrap_env(spec, base_env)

    probe = (
        "import json, os, sys\n"
        "import vllm.models.inkling2.speculator as sp_mod\n"
        "import vllm.models.inkling2.nvidia.dspark as ds_mod\n"
        "print(json.dumps({\n"
        "    'digest': os.environ.get('INKLING_SM90_ACTIVE_DIGEST'),\n"
        "    'torch_loaded': 'torch' in sys.modules,\n"
        "    'spec_patched': getattr(sp_mod.Inkling2DSparkSpeculator, '_sm90_patched_sample_sequential', False),\n"
        "    'argmax_patched': getattr(ds_mod.Inkling2DSparkModel, '_sm90_patched_markov_argmax', False),\n"
        "    'lm_head_patched': getattr(ds_mod.Inkling2DSparkModel, '_sm90_patched_lm_head_fp8_base_logits', False),\n"
        "    'fold_patched': getattr(ds_mod.Inkling2MarkovHead, '_sm90_patched_fp8_fold', False),\n"
        "    'step_patched': getattr(ds_mod.Inkling2MarkovHead, '_sm90_patched_fp8_step', False),\n"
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
    assert data["digest"] == "df111da926e60c42"
    assert data["torch_loaded"] is False
    assert data["spec_patched"] is False
    assert data["argmax_patched"] is True
    assert data["lm_head_patched"] is True
    assert data["fold_patched"] is False
    assert data["step_patched"] is False


# ---------------------------------------------------------------------------
# 3. `gpu_replicas` / `INKLING_GPU_REPLICAS` & `MultiReplicaOfflineVllmBackend`
# ---------------------------------------------------------------------------


def _make_tok_req(uid: int, prompt_len: int = 128) -> EncodedRequest:
    tokens = (uid + 1,) + (7,) * max(0, prompt_len - 1)
    return EncodedRequest(
        unique_idx=uid,
        statement=f"stmt-{uid}",
        prompt=TokenPrompt(token_ids=tokens, stop_token_ids=(200010, 200006)),
        prompt_token_count=len(tokens),
        max_tokens=256,
        temperature=0.0,
        is_long_context=False,
    )


def _install_multi_replica_fake_vllm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_on_open_index: int | None = None,
    sleep_per_generate_s: float = 0.0,
) -> dict[str, Any]:
    lock = threading.Lock()
    state: dict[str, Any] = {
        "open_events": [],
        "close_events": [],
        "init_kwargs": [],
        "reset_calls": [],
        "replica_batches": {},
        "max_concurrent_exec": 0,
        "cur_concurrent_exec": 0,
    }
    counter = {"idx": 0}

    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            with lock:
                rid = counter["idx"]
                counter["idx"] += 1
                self.rid = rid
                state["init_kwargs"].append(dict(kwargs))
                state["open_events"].append(("start", rid))
            if fail_on_open_index is not None and self.rid == fail_on_open_index:
                raise RuntimeError(f"Replica {self.rid} OOM during init")
            time.sleep(0.01)
            with lock:
                state["open_events"].append(("end", rid))
            self.llm_engine = types.SimpleNamespace(
                engine_core=types.SimpleNamespace(
                    shutdown=lambda: state["close_events"].append(self.rid)
                )
            )

        def reset_prefix_cache(self) -> None:
            with lock:
                state["reset_calls"].append(self.rid)

        def generate(self, prompts: list[Any], sampling_params: Any, use_tqdm: bool = False):
            uids = [p.prompt_token_ids[0] - 1 for p in prompts]
            with lock:
                state["cur_concurrent_exec"] += 1
                state["max_concurrent_exec"] = max(
                    state["max_concurrent_exec"], state["cur_concurrent_exec"]
                )
                state["replica_batches"].setdefault(self.rid, []).append(uids)
            try:
                if sleep_per_generate_s > 0.0:
                    time.sleep(sleep_per_generate_s)
                return [
                    types.SimpleNamespace(
                        prompt_token_ids=p.prompt_token_ids,
                        outputs=[
                            types.SimpleNamespace(
                                text=f"r{self.rid}-u{p.prompt_token_ids[0] - 1}",
                                token_ids=[1, 2, 3],
                                finish_reason="stop",
                            )
                        ],
                    )
                    for p in prompts
                ]
            finally:
                with lock:
                    state["cur_concurrent_exec"] -= 1

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncLLM:
        def __init__(self, rid: int) -> None:
            self.rid = rid

        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            with lock:
                rid = counter["idx"]
                counter["idx"] += 1
                state["init_kwargs"].append(dict(args.kwargs))
                state["open_events"].append(("start", rid))
            if fail_on_open_index is not None and rid == fail_on_open_index:
                raise RuntimeError(f"Replica {rid} OOM during init")
            time.sleep(0.01)
            with lock:
                state["open_events"].append(("end", rid))
            return cls(rid)

        async def reset_prefix_cache(self) -> None:
            with lock:
                state["reset_calls"].append(self.rid)

        async def generate(self, *, prompt: Any, sampling_params: Any, request_id: str):
            uid = prompt.prompt_token_ids[0] - 1
            with lock:
                state["replica_batches"].setdefault(self.rid, []).append(uid)
            yield types.SimpleNamespace(
                prompt_token_ids=prompt.prompt_token_ids,
                outputs=[
                    types.SimpleNamespace(
                        text=f"r{self.rid}-u{uid}",
                        token_ids=[1, 2],
                        finish_reason="stop",
                    )
                ],
            )

        def shutdown(self) -> None:
            with lock:
                state["close_events"].append(self.rid)

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    vllm_mod.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    vllm_inputs = types.ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = _FakeTokensPrompt  # type: ignore[attr-defined]
    arg_utils = types.ModuleType("vllm.engine.arg_utils")
    arg_utils.AsyncEngineArgs = _FakeAsyncEngineArgs  # type: ignore[attr-defined]
    async_llm_mod = types.ModuleType("vllm.v1.engine.async_llm")
    async_llm_mod.AsyncLLM = _FakeAsyncLLM  # type: ignore[attr-defined]
    reg_mod = types.ModuleType("vllm.model_executor.models.registry")
    reg_mod.ModelRegistry = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_supported_archs=lambda: ["Inkling2LoopForConditionalGeneration"]
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", async_llm_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", reg_mod)
    return state


def test_gpu_replicas_validation_and_open_backend_selection(monkeypatch: pytest.MonkeyPatch):
    prof = get_profile("inkling-2-mini")
    assert prof.engine.gpu_replicas == 1

    with pytest.raises(ValueError, match="gpu_replicas"):
        VllmEngineSpec(gpu_replicas=0)
    with pytest.raises(ValueError, match="gpu_replicas"):
        VllmEngineSpec(gpu_replicas=-2)
    with pytest.raises(ValueError, match="gpu_replicas"):
        VllmEngineSpec(gpu_replicas=True)  # type: ignore[arg-type]

    monkeypatch.delenv("INKLING_GPU_REPLICAS", raising=False)
    b1 = open_backend(BackendConnectionSpec(kind="offline"), profile=prof)
    assert isinstance(b1, OfflineVllmBackend)
    b1a = open_backend(BackendConnectionSpec(kind="offline-async"), profile=prof)
    assert isinstance(b1a, OfflineVllmAsyncBackend)

    # Engine spec gpu_replicas=2 -> MultiReplicaOfflineVllmBackend with auto-capped 0.44 util.
    eng2 = replace(prof.engine, gpu_replicas=2, gpu_memory_utilization=0.92)
    b2 = open_backend(BackendConnectionSpec(kind="offline-async", engine=eng2), profile=prof)
    assert isinstance(b2, MultiReplicaOfflineVllmBackend)
    assert len(b2._replicas) == 2
    assert all(isinstance(r, OfflineVllmAsyncBackend) for r in b2._replicas)
    assert all(r._engine.gpu_memory_utilization == pytest.approx(0.44) for r in b2._replicas)

    # Lower explicit util (0.35 < 0.44) is preserved rather than raised.
    eng2_low = replace(prof.engine, gpu_replicas=2, gpu_memory_utilization=0.35)
    b2_low = open_backend(BackendConnectionSpec(kind="offline", engine=eng2_low), profile=prof)
    assert isinstance(b2_low, MultiReplicaOfflineVllmBackend)
    assert all(isinstance(r, OfflineVllmBackend) for r in b2_low._replicas)
    assert all(r._engine.gpu_memory_utilization == pytest.approx(0.35) for r in b2_low._replicas)

    # INKLING_GPU_REPLICAS env override overrides engine.gpu_replicas=1; "0" falls back to engine.
    monkeypatch.setenv("INKLING_GPU_REPLICAS", "2")
    b_env = open_backend(BackendConnectionSpec(kind="offline"), profile=prof)
    assert isinstance(b_env, MultiReplicaOfflineVllmBackend)
    assert len(b_env._replicas) == 2

    monkeypatch.setenv("INKLING_GPU_REPLICAS", "0")
    b_env0 = open_backend(BackendConnectionSpec(kind="offline"), profile=prof)
    assert isinstance(b_env0, OfflineVllmBackend)


@pytest.mark.parametrize("backend_kind", ["offline", "offline-async"])
@pytest.mark.parametrize("n_replicas", [2, 3])
def test_multi_replica_strided_sharding_exact_order_and_sequential_open(
    monkeypatch: pytest.MonkeyPatch,
    backend_kind: str,
    n_replicas: int,
):
    monkeypatch.delenv("INKLING_GPU_REPLICAS", raising=False)
    prof = get_profile("inkling-2-mini")
    state = _install_multi_replica_fake_vllm(
        monkeypatch,
        sleep_per_generate_s=0.04 if backend_kind == "offline" else 0.0,
    )

    eng = replace(prof.engine, gpu_replicas=n_replicas, gpu_memory_utilization=0.92)
    backend = open_backend(
        BackendConnectionSpec(kind=backend_kind, engine=eng),  # type: ignore[arg-type]
        profile=prof,
    )
    assert isinstance(backend, MultiReplicaOfflineVllmBackend)

    with backend:
        # 1. Replicas opened strictly sequentially (start_0, end_0, start_1, end_1, ...).
        expected_open = []
        for i in range(n_replicas):
            expected_open.extend([("start", i), ("end", i)])
        assert state["open_events"] == expected_open
        expected_util = round(0.88 / n_replicas, 3)
        assert [kw["gpu_memory_utilization"] for kw in state["init_kwargs"]] == [
            pytest.approx(expected_util)
        ] * n_replicas

        # 2. Empty batch yields empty CompletedWindow.
        empty_out = list(backend.generate_windows([WindowBatch(0, ())]))
        assert len(empty_out) == 1 and empty_out[0].generations == ()

        # 3. Tiny batch (< n_replicas * 8) routes directly to replica 0.
        tiny_reqs = tuple(_make_tok_req(i) for i in range(n_replicas * 8 - 1))
        tiny_out = list(backend.generate_windows([WindowBatch(1, tiny_reqs)]))[0]
        assert [g.unique_idx for g in tiny_out.generations] == list(range(len(tiny_reqs)))
        assert all(g.raw_text.startswith("r0-") for g in tiny_out.generations)
        assert all(r not in state["replica_batches"] for r in range(1, n_replicas))

        state["replica_batches"].clear()

        # 4. Full batch (>= n_replicas * 8) uses strided interleaving [k::n_replicas]
        #    and reassembles generations back into exact original index order!
        total = 53
        full_reqs = tuple(_make_tok_req(i, prompt_len=500 - i * 4) for i in range(total))
        comp = list(backend.generate_windows([WindowBatch(2, full_reqs)]))[0]
        assert comp.window_seq == 2
        assert len(comp.generations) == total
        assert [g.unique_idx for g in comp.generations] == list(range(total))
        for idx, gen in enumerate(comp.generations):
            expected_rid = idx % n_replicas
            assert gen.raw_text == f"r{expected_rid}-u{idx}"

        # Confirm strided partitioning across replicas and concurrent execution on sync backend.
        for rid in range(n_replicas):
            expected_uids = list(range(rid, total, n_replicas))
            if backend_kind == "offline":
                assert state["replica_batches"][rid] == [expected_uids]
            else:
                assert sorted(state["replica_batches"][rid]) == expected_uids
        if backend_kind == "offline":
            assert state["max_concurrent_exec"] >= 2

        # 5. metrics_snapshot aggregates across replicas cleanly.
        snap = backend.metrics_snapshot()
        assert snap.backend_kind == backend_kind
        assert snap.engine_version == "0.34.1rc1.dev353"

    # All replicas closed cleanly on exit.
    assert sorted(state["close_events"]) == list(range(n_replicas))


def test_multi_replica_open_rollback_closes_prior_replicas_on_failure(monkeypatch: pytest.MonkeyPatch):
    prof = get_profile("inkling-2-mini")
    state = _install_multi_replica_fake_vllm(monkeypatch, fail_on_open_index=1)
    backend = MultiReplicaOfflineVllmBackend(
        backend_kind="offline",
        n_replicas=2,
        profile=prof,
    )
    with pytest.raises(RuntimeError, match="Replica 1 OOM"):
        backend.open()
    # Replica 0 was opened and then rolled back via close()!
    assert state["close_events"] == [0]
    assert backend._is_open is False


def test_zero_gpu_import_hygiene_after_w6b_changes():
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
                "import funding_entity_extractor\n"
                "from funding_entity_extractor.backends import open_backend, BackendConnectionSpec\n"
                "from funding_entity_extractor.backends.vllm_offline import MultiReplicaOfflineVllmBackend\n"
                "from funding_entity_extractor.sm90 import logits_dspark, linear_fp8_sm90, registry\n"
                "from funding_entity_extractor.sm90.spec import Sm90PatchSpec\n"
                "assert Sm90PatchSpec.sm90_verified_default().digest() == 'df111da926e60c42'\n"
                "for banned in ('torch', 'triton', 'vllm'):\n"
                "    assert banned not in sys.modules, f'{banned} leaked'\n"
                "print('ZERO_GPU_IMPORTS_OK')\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "ZERO_GPU_IMPORTS_OK"
