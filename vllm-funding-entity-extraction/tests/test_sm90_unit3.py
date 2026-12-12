"""Comprehensive CPU unit tests for Unit 3 SM90 W8A8 FP8 MoE, _situ, pruner, and dense linears."""

from __future__ import annotations

import ast
import bisect
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import types
from typing import Any

import pytest

from funding_entity_extractor.sm90 import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90PatchSpec,
    bootstrap_pythonpath_entries,
    build_bootstrap_env,
)
from funding_entity_extractor.sm90 import linear_fp8_sm90, moe_fp8_sm90


# ---------------------------------------------------------------------------
# Exact IEEE-754 BF16 and OCP FP8 E4M3FN arithmetic helpers + lightweight tensor
# ---------------------------------------------------------------------------


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16_bits(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        return (bits >> 16) & 0xFFFF
    rbits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return (rbits >> 16) & 0xFFFF


def _bf16_round(x: float) -> float:
    b16 = _bf16_bits(x)
    return struct.unpack("<f", struct.pack("<I", b16 << 16))[0]


def _build_e4m3fn_table() -> list[float]:
    vals: list[float] = []
    for code in range(127):  # 0x00 .. 0x7E (0x7F is NaN)
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            v = (2.0 ** -6) * (mant / 8.0)
        else:
            v = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        vals.append(v)
    return vals


_E4M3FN_POS = _build_e4m3fn_table()


def _e4m3fn_round(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    sign = -1.0 if math.copysign(1.0, x) < 0 else 1.0
    ax = abs(x)
    if ax >= 448.0:
        return sign * 448.0
    idx = bisect.bisect_left(_E4M3FN_POS, ax)
    if idx == 0:
        return sign * 0.0
    if idx >= len(_E4M3FN_POS):
        return sign * _E4M3FN_POS[-1]
    lo = _E4M3FN_POS[idx - 1]
    hi = _E4M3FN_POS[idx]
    d_lo = ax - lo
    d_hi = hi - ax
    if d_lo < d_hi:
        chosen = lo
    elif d_hi < d_lo:
        chosen = hi
    else:
        # Round to nearest even (even code index).
        chosen = lo if ((idx - 1) & 1) == 0 else hi
    return sign * chosen


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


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


def _cast_scalar(val: float, dtype: str) -> float:
    if dtype == "float8_e4m3fn":
        return _e4m3fn_round(float(val))
    if dtype == "bfloat16":
        return _bf16_round(float(val))
    if dtype == "float32":
        return _f32(float(val))
    if dtype == "uint8":
        return float(int(val) & 0xFF)
    if dtype in ("int32", "int64"):
        return float(int(val))
    return float(val)


class _MiniDevice:
    def __init__(self, device_type: str = "cpu") -> None:
        self.type = device_type


class _MiniTensor:
    """Minimal pure-Python multi-dim tensor with real E4M3FN/BF16 rounding, strides, and view/slice aliasing."""

    def __init__(
        self,
        storage: list[float],
        shape: tuple[int, ...],
        dtype: str = "float32",
        *,
        strides: tuple[int, ...] | None = None,
        offset: int = 0,
        device: _MiniDevice | None = None,
    ) -> None:
        self._storage = storage
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self._strides = _contiguous_strides(self.shape) if strides is None else tuple(strides)
        self._offset = int(offset)
        self.device = device or _MiniDevice("cpu")

    @property
    def data(self) -> _MiniTensor:
        return self

    @data.setter
    def data(self, other: _MiniTensor) -> None:
        self._storage = other._storage
        self.shape = other.shape
        self.dtype = other.dtype
        self._strides = other._strides
        self._offset = other._offset
        self.device = other.device

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return _prod(self.shape)

    def data_ptr(self) -> int:
        return id(self._storage) + self._offset * 2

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

    def contiguous(self) -> _MiniTensor:
        if self.is_contiguous() and self._offset == 0 and len(self._storage) == self.numel():
            return self
        vals = self.to_flat_list()
        return _MiniTensor(vals, self.shape, self.dtype, device=self.device)

    def clone(self) -> _MiniTensor:
        return _MiniTensor(self.to_flat_list(), self.shape, self.dtype, device=self.device)

    def to(self, dtype: str) -> _MiniTensor:
        vals = [_cast_scalar(v, dtype) for v in self.to_flat_list()]
        return _MiniTensor(vals, self.shape, dtype, device=self.device)

    def _resolve_shape(self, dims: tuple[int, ...]) -> tuple[int, ...]:
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        total = self.numel()
        neg_idx = -1
        known = 1
        out = list(dims)
        for i, d in enumerate(out):
            if d == -1:
                assert neg_idx == -1
                neg_idx = i
            else:
                known *= d
        if neg_idx != -1:
            assert known > 0 and total % known == 0
            out[neg_idx] = total // known
        assert _prod(tuple(out)) == total
        return tuple(out)

    def view(self, *dims: Any) -> _MiniTensor:
        new_shape = self._resolve_shape(dims)
        if self.is_contiguous():
            return _MiniTensor(
                self._storage,
                new_shape,
                self.dtype,
                strides=_contiguous_strides(new_shape),
                offset=self._offset,
                device=self.device,
            )
        return _MiniTensor(self.to_flat_list(), new_shape, self.dtype, device=self.device)

    def reshape(self, *dims: Any) -> _MiniTensor:
        return self.view(*dims)

    def t(self) -> _MiniTensor:
        assert self.ndim == 2
        return _MiniTensor(
            self._storage,
            (self.shape[1], self.shape[0]),
            self.dtype,
            strides=(self._strides[1], self._strides[0]),
            offset=self._offset,
            device=self.device,
        )

    def squeeze(self, dim: int) -> _MiniTensor:
        if dim < 0:
            dim += self.ndim
        assert self.shape[dim] == 1
        new_shape = self.shape[:dim] + self.shape[dim + 1 :]
        new_strides = self._strides[:dim] + self._strides[dim + 1 :]
        return _MiniTensor(
            self._storage,
            new_shape,
            self.dtype,
            strides=new_strides,
            offset=self._offset,
            device=self.device,
        )

    def unsqueeze(self, dim: int) -> _MiniTensor:
        if dim < 0:
            dim += self.ndim + 1
        new_shape = self.shape[:dim] + (1,) + self.shape[dim:]
        new_strides = self._strides[:dim] + (0,) + self._strides[dim:]
        return _MiniTensor(
            self._storage,
            new_shape,
            self.dtype,
            strides=new_strides,
            offset=self._offset,
            device=self.device,
        )

    def __getitem__(self, key: Any) -> _MiniTensor:
        if not isinstance(key, tuple):
            key = (key,)
        full_key = key + (slice(None),) * (self.ndim - len(key))
        new_shape: list[int] = []
        new_strides: list[int] = []
        off = self._offset
        for d, k in enumerate(full_key):
            size = self.shape[d]
            st = self._strides[d]
            if isinstance(k, int):
                if k < 0:
                    k += size
                assert 0 <= k < size
                off += k * st
            elif isinstance(k, slice):
                start, stop, step = k.indices(size)
                assert step == 1
                off += start * st
                new_shape.append(max(0, stop - start))
                new_strides.append(st)
            else:
                raise TypeError(f"Unsupported index {k!r}")
        return _MiniTensor(
            self._storage,
            tuple(new_shape),
            self.dtype,
            strides=tuple(new_strides),
            offset=off,
            device=self.device,
        )

    def copy_(self, src: _MiniTensor) -> _MiniTensor:
        assert self.shape == src.shape, f"{self.shape} != {src.shape}"
        src_vals = src.to_flat_list()
        dst_offs = self._iter_offsets()
        for off, val in zip(dst_offs, src_vals):
            self._storage[off] = _cast_scalar(val, self.dtype)
        return self

    def zero_(self) -> _MiniTensor:
        for off in self._iter_offsets():
            self._storage[off] = 0.0
        return self

    def fill_(self, val: float) -> _MiniTensor:
        v = _cast_scalar(val, self.dtype)
        for off in self._iter_offsets():
            self._storage[off] = v
        return self

    def new_empty(self, shape: tuple[int, ...], *, dtype: str | None = None) -> _MiniTensor:
        dt = self.dtype if dtype is None else dtype
        return _MiniTensor([0.0] * _prod(shape), shape, dt, device=self.device)

    def new_zeros(self, shape: tuple[int, ...], *, dtype: str | None = None) -> _MiniTensor:
        return self.new_empty(shape, dtype=dtype)

    def split(self, split_sizes: list[int], dim: int = -1) -> tuple[_MiniTensor, ...]:
        if dim < 0:
            dim += self.ndim
        assert dim == self.ndim - 1
        out: list[_MiniTensor] = []
        pos = 0
        for sz in split_sizes:
            idx = (slice(None),) * dim + (slice(pos, pos + sz),)
            out.append(self[idx])
            pos += sz
        return tuple(out)

    def abs(self) -> _MiniTensor:
        return _MiniTensor([abs(v) for v in self.to_flat_list()], self.shape, self.dtype, device=self.device)

    def clamp(self, min: float | None = None, max: float | None = None) -> _MiniTensor:
        vals = []
        for v in self.to_flat_list():
            if min is not None and v < min:
                v = min
            if max is not None and v > max:
                v = max
            vals.append(_cast_scalar(v, self.dtype))
        return _MiniTensor(vals, self.shape, self.dtype, device=self.device)

    def amax(self, dim: int | tuple[int, ...], keepdim: bool = False) -> _MiniTensor:
        dims = (dim,) if isinstance(dim, int) else tuple(dim)
        norm_dims = {d + self.ndim if d < 0 else d for d in dims}
        out_shape = tuple(
            1 if d in norm_dims else s
            for d, s in enumerate(self.shape)
            if keepdim or d not in norm_dims
        )
        # Group elements by non-reduced coordinates.
        groups: dict[tuple[int, ...], float] = {}
        flat = self.to_flat_list()
        ndim = self.ndim
        idx = [0] * ndim
        pos = 0
        while True:
            key = tuple(0 if d in norm_dims else idx[d] for d in range(ndim) if keepdim or d not in norm_dims)
            val = flat[pos]
            if key not in groups or val > groups[key]:
                groups[key] = val
            pos += 1
            for d in range(ndim - 1, -1, -1):
                idx[d] += 1
                if idx[d] < self.shape[d]:
                    break
                idx[d] = 0
            else:
                break
        # Emit in row-major order of out_shape.
        res: list[float] = []
        if not out_shape:
            res = [groups[()]]
        else:
            o_idx = [0] * len(out_shape)
            while True:
                res.append(groups[tuple(o_idx)])
                for d in range(len(out_shape) - 1, -1, -1):
                    o_idx[d] += 1
                    if o_idx[d] < out_shape[d]:
                        break
                    o_idx[d] = 0
                else:
                    break
        return _MiniTensor(res, out_shape, self.dtype, device=self.device)

    def _broadcast_binop(self, other: Any, fn: Any) -> _MiniTensor:
        if isinstance(other, (int, float)):
            return _MiniTensor(
                [_cast_scalar(fn(v, float(other)), self.dtype) for v in self.to_flat_list()],
                self.shape,
                self.dtype,
                device=self.device,
            )
        assert isinstance(other, _MiniTensor)
        ndim = max(self.ndim, other.ndim)
        s1 = (1,) * (ndim - self.ndim) + self.shape
        st1 = (0,) * (ndim - self.ndim) + self._strides
        s2 = (1,) * (ndim - other.ndim) + other.shape
        st2 = (0,) * (ndim - other.ndim) + other._strides
        out_shape = []
        for a, b in zip(s1, s2):
            assert a == b or a == 1 or b == 1, f"Broadcast mismatch {self.shape} vs {other.shape}"
            out_shape.append(max(a, b))
        out_shape_t = tuple(out_shape)
        res: list[float] = []
        idx = [0] * ndim
        while True:
            o1 = self._offset + sum((0 if s1[d] == 1 else idx[d]) * st1[d] for d in range(ndim))
            o2 = other._offset + sum((0 if s2[d] == 1 else idx[d]) * st2[d] for d in range(ndim))
            res.append(_cast_scalar(fn(self._storage[o1], other._storage[o2]), self.dtype))
            for d in range(ndim - 1, -1, -1):
                idx[d] += 1
                if idx[d] < out_shape_t[d]:
                    break
                idx[d] = 0
            else:
                break
        return _MiniTensor(res, out_shape_t, self.dtype, device=self.device)

    def __sub__(self, other: Any) -> _MiniTensor:
        return self._broadcast_binop(other, lambda a, b: a - b)

    def __mul__(self, other: Any) -> _MiniTensor:
        return self._broadcast_binop(other, lambda a, b: a * b)

    def __truediv__(self, other: Any) -> _MiniTensor:
        return self._broadcast_binop(other, lambda a, b: a / b)


def _make_fake_torch_module() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float32 = "float32"  # type: ignore[attr-defined]
    mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    mod.float16 = "float16"  # type: ignore[attr-defined]
    mod.float8_e4m3fn = "float8_e4m3fn"  # type: ignore[attr-defined]
    mod.uint8 = "uint8"  # type: ignore[attr-defined]
    mod.int32 = "int32"  # type: ignore[attr-defined]
    mod.int64 = "int64"  # type: ignore[attr-defined]
    mod.Tensor = _MiniTensor  # type: ignore[attr-defined]

    def _empty(shape: Any, *rest: Any, dtype: str = "float32", device: Any = None) -> _MiniTensor:
        if isinstance(shape, int):
            shape = (shape, *rest)
        shape_t = tuple(int(d) for d in shape)
        return _MiniTensor([0.0] * _prod(shape_t), shape_t, dtype, device=device)

    def _zeros(shape: Any, *rest: Any, dtype: str = "float32", device: Any = None) -> _MiniTensor:
        return _empty(shape, *rest, dtype=dtype, device=device)

    def _full(
        shape: tuple[int, ...], fill_value: float, *, dtype: str = "float32", device: Any = None
    ) -> _MiniTensor:
        v = _cast_scalar(fill_value, dtype)
        return _MiniTensor([v] * _prod(shape), shape, dtype, device=device)

    def _exp2(t: _MiniTensor) -> _MiniTensor:
        return _MiniTensor([_f32(2.0 ** v) for v in t.to_flat_list()], t.shape, "float32", device=t.device)

    mod.empty = _empty  # type: ignore[attr-defined]
    mod.zeros = _zeros  # type: ignore[attr-defined]
    mod.full = _full  # type: ignore[attr-defined]
    mod.exp2 = _exp2  # type: ignore[attr-defined]
    return mod


def _quant_ref_per_token(x_2d: _MiniTensor) -> tuple[_MiniTensor, _MiniTensor]:
    rows, k = x_2d.shape
    x_f32 = x_2d.to("float32")
    amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    sc = amax * (1.0 / 448.0)
    q = (x_f32 / sc).clamp(-448.0, 448.0).to("float8_e4m3fn")
    return q, sc


def _scaled_mm_ref(
    q_x: _MiniTensor,
    w_colmajor: _MiniTensor,
    x_scale: _MiniTensor,
    w_scale: _MiniTensor,
) -> _MiniTensor:
    m, k = q_x.shape
    k2, n = w_colmajor.shape
    assert k == k2
    assert w_colmajor.stride() == (1, k), f"Expected column-major stride (1, {k}), got {w_colmajor.stride()}"
    assert x_scale.shape == (m, 1) and x_scale.dtype == "float32"
    assert w_scale.shape == (1, n) and w_scale.dtype == "float32"

    qx_vals = q_x.to_flat_list()
    # w_colmajor is (K, N) with stride (1, K) -> w_colmajor[kk, nn] = storage[offset + nn * K + kk]
    w_flat = w_colmajor._storage
    w_off = w_colmajor._offset
    sa = x_scale.to_flat_list()
    sb = w_scale.to_flat_list()
    out: list[float] = []
    for r in range(m):
        r_base = r * k
        sr = sa[r]
        for c in range(n):
            c_base = w_off + c * k
            acc = 0.0
            for kk in range(k):
                acc += qx_vals[r_base + kk] * w_flat[c_base + kk]
            out.append(_bf16_round(acc * sr * sb[c]))
    return _MiniTensor(out, (m, n), "bfloat16", device=q_x.device)


# ---------------------------------------------------------------------------
# 1. MXFP8 -> Per-Channel FP8 and 128x128 Block-FP8 chunked conversion tests
# ---------------------------------------------------------------------------


def test_chunked_mxfp8_to_per_channel_and_block128_fp8_accuracy(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    rng = random.Random(2026)
    e, n, k = 7, 128, 128  # E=7 not divisible by chunk_size=3; N,K exact multiples of 128
    raw_w_vals: list[float] = []
    raw_s_vals: list[float] = []
    ref_fp32: list[float] = []

    for _ex in range(e):
        for _row in range(n):
            # Realistic row magnitude with mild inter-block variation (typical trained transformer row).
            row_base_exp = rng.randint(121, 126)
            for _blk in range(k // 32):
                exp_u8 = row_base_exp + rng.choice((-1, 0, 0, 1))
                raw_s_vals.append(float(exp_u8))
                descale = 2.0 ** (exp_u8 - 127)
                for _i in range(32):
                    q_val = _e4m3fn_round(rng.uniform(-16.0, 16.0))
                    raw_w_vals.append(q_val)
                    ref_fp32.append(_f32(q_val * descale))

    raw_w = _MiniTensor(raw_w_vals, (e, n, k), "float8_e4m3fn")
    raw_s = _MiniTensor(raw_s_vals, (e, n, k // 32), "uint8")

    # 1a. Per-channel FP8 conversion with chunk_size=3 vs chunk_size=16 (must be bitwise identical).
    w_pc_3, s_pc_3 = moe_fp8_sm90.convert_mxfp8_to_per_channel_fp8(raw_w, raw_s, chunk_size=3)
    w_pc_16, s_pc_16 = moe_fp8_sm90.convert_mxfp8_to_per_channel_fp8(raw_w, raw_s, chunk_size=16)
    assert w_pc_3.shape == (e, n, k) and w_pc_3.dtype == "float8_e4m3fn"
    assert s_pc_3.shape == (e, n, 1) and s_pc_3.dtype == "float32"
    assert w_pc_3.to_flat_list() == w_pc_16.to_flat_list()
    assert s_pc_3.to_flat_list() == s_pc_16.to_flat_list()

    deq_pc = (w_pc_3.to("float32") * s_pc_3).to_flat_list()
    cos_pc = _cosine_similarity(ref_fp32, deq_pc)
    assert cos_pc > 0.9995, f"per-channel cosine similarity too low: {cos_pc}"
    max_abs_ref = max(abs(v) for v in ref_fp32)
    max_rel_pc = max(abs(a - b) for a, b in zip(ref_fp32, deq_pc)) / max_abs_ref
    assert max_rel_pc < 0.05, f"per-channel max relative error too high: {max_rel_pc}"

    # 1b. 128x128 block-FP8 conversion with chunk_size=3 vs chunk_size=16.
    w_blk_3, s_blk_3 = moe_fp8_sm90.convert_mxfp8_to_block128_fp8(raw_w, raw_s, chunk_size=3)
    w_blk_16, s_blk_16 = moe_fp8_sm90.convert_mxfp8_to_block128_fp8(raw_w, raw_s, chunk_size=16)
    assert w_blk_3.shape == (e, n, k) and w_blk_3.dtype == "float8_e4m3fn"
    assert s_blk_3.shape == (e, n // 128, k // 128) and s_blk_3.dtype == "float32"
    assert w_blk_3.to_flat_list() == w_blk_16.to_flat_list()
    assert s_blk_3.to_flat_list() == s_blk_16.to_flat_list()

    # Dequantize 128x128 block-FP8: each (128, 128) tile multiplies by s_blk_3[ex, nb, kb].
    deq_blk = (
        w_blk_3.to("float32").view(e, n // 128, 128, k // 128, 128)
        * s_blk_3.unsqueeze(2).unsqueeze(4)
    ).reshape(e, n, k).to_flat_list()
    cos_blk = _cosine_similarity(ref_fp32, deq_blk)
    assert cos_blk > 0.995, f"block128 cosine similarity too low: {cos_blk}"
    max_rel_blk = max(abs(a - b) for a, b in zip(ref_fp32, deq_blk)) / max_abs_ref
    assert max_rel_blk < 0.08, f"block128 max relative error too high: {max_rel_blk}"


# ---------------------------------------------------------------------------
# 2. Exact Inkling2 _situ + dynamic per-token FP8 quantization math tests
# ---------------------------------------------------------------------------


def _pack_interleaved_bf16_u32(gates: list[float], ups: list[float]) -> list[int]:
    """Pack interleaved (gate, up) BF16 pairs into little-endian uint32 words matching ops/activation.py."""
    assert len(gates) == len(ups)
    return [_bf16_bits(g) | (_bf16_bits(u) << 16) for g, u in zip(gates, ups)]


def _ref_situ_fp8_per_token_row(
    pairs_u32: list[int],
    gamma: float,
    src2dst_val: int,
    gate_cap: float,
    up_cap: float,
    sentinel_q: float = -999.0,
) -> tuple[list[float], float, list[float]]:
    """Pure-Python exact mirror of `_situ_fp8_per_token_kernel` for one row."""
    n = len(pairs_u32)
    if src2dst_val < 0:
        return [sentinel_q] * n, 1.0, [0.0] * n

    vals_bf16_f32: list[float] = []
    for word in pairs_u32:
        gate = struct.unpack("<f", struct.pack("<I", (word << 16) & 0xFFFFFFFF))[0]
        up = struct.unpack("<f", struct.pack("<I", word & 0xFFFF0000))[0]
        sigmoid = _f32(1.0 / (1.0 + math.exp(-gate)))
        gate_sc = _f32(gate_cap * math.tanh(_f32(gate / gate_cap))) if gate_cap > 0 else gate
        up_sc = _f32(up_cap * math.tanh(_f32(up / up_cap))) if up_cap > 0 else up
        v = _bf16_round(_f32(_f32(_f32(gate_sc * sigmoid) * up_sc) * gamma))
        vals_bf16_f32.append(v)

    amax = max(max(abs(v) for v in vals_bf16_f32), 1e-12)
    scale = _f32(amax * (1.0 / 448.0))
    out_q = [_e4m3fn_round(max(-448.0, min(448.0, _f32(v / scale)))) for v in vals_bf16_f32]
    return out_q, scale, vals_bf16_f32


def test_exact_inkling2_situ_formula_interleaved_pairs_negative_gates_and_skip():
    # 1. Verify exact Inkling2 _situ diverges sharply from wrong silu(softcap(gate)) on negative gates!
    gates = [-12.0, -8.0, -4.0, -1.0, 0.0, 1.5, 4.0, 10.0]
    ups = [2.0, 3.0, -5.0, 10.0, 1.0, -2.5, 20.0, 40.0]
    pairs = _pack_interleaved_bf16_u32(gates, ups)
    gamma = 1.25
    out_q, scale, situ_vals = _ref_situ_fp8_per_token_row(
        pairs, gamma=gamma, src2dst_val=0, gate_cap=4.0, up_cap=25.0
    )

    for idx, (g, u, got) in enumerate(zip(gates, ups, situ_vals)):
        g_b = _bf16_round(g)
        u_b = _bf16_round(u)
        expected_inkling = _bf16_round(
            (4.0 * math.tanh(g_b / 4.0)) * (1.0 / (1.0 + math.exp(-g_b))) * (25.0 * math.tanh(u_b / 25.0)) * gamma
        )
        assert got == pytest.approx(expected_inkling, rel=1e-3, abs=1e-4)

        if g <= -6.0:
            # Wrong formula: silu(softcap(gate)) = softcap(gate) * sigmoid(softcap(gate))
            g_sc = 4.0 * math.tanh(g_b / 4.0)
            wrong_silu_of_softcap = g_sc * (1.0 / (1.0 + math.exp(-g_sc))) * (25.0 * math.tanh(u_b / 25.0)) * gamma
            # At g=-8.0, Inkling _situ is ~60x smaller in magnitude than wrong silu(softcap(g)).
            assert abs(wrong_silu_of_softcap) > 20.0 * abs(got), (
                f"Expected large divergence from wrong silu(softcap) at idx={idx}, g={g}"
            )

    # 2. Verify dequantized FP8 matches exact BF16 _situ with cosine similarity > 0.9995 across 1152 cols.
    rng = random.Random(77)
    g_1152 = [rng.uniform(-6.0, 6.0) for _ in range(1152)]
    u_1152 = [rng.uniform(-20.0, 20.0) for _ in range(1152)]
    pairs_1152 = _pack_interleaved_bf16_u32(g_1152, u_1152)
    q_1152, sc_1152, exact_1152 = _ref_situ_fp8_per_token_row(
        pairs_1152, gamma=1.1, src2dst_val=5, gate_cap=4.0, up_cap=25.0
    )
    deq_1152 = [q * sc_1152 for q in q_1152]
    assert _cosine_similarity(exact_1152, deq_1152) > 0.9995

    # 3. Verify Src2Dst < 0 row writes OutScale = 1.0 and skips compute (OutQ untouched).
    q_skip, sc_skip, _ = _ref_situ_fp8_per_token_row(
        pairs, gamma=gamma, src2dst_val=-1, gate_cap=4.0, up_cap=25.0, sentinel_q=-999.0
    )
    assert sc_skip == 1.0
    assert all(v == -999.0 for v in q_skip)


# ---------------------------------------------------------------------------
# 3. Power-of-2 TOPK=8 -1-masked MoE pruning reference & wrapper tests
# ---------------------------------------------------------------------------


def _ref_select_pruned_row(
    ids: list[int],
    weights: list[float],
    *,
    route_scale: float,
    k_keep: int,
    mass_thresh: float | None,
    lo: int,
    hi: int,
    is_padding: bool = False,
    token_idx: int = 0,
) -> tuple[list[int], list[float], list[int]]:
    """Exact pure-Python mirror of `_select_pruned_kernel` for TOPK=8."""
    topk = len(ids)
    assert topk == 8
    keep = [slot < k_keep for slot in range(topk)]
    if mass_thresh is not None:
        norm_w = [w * (1.0 / route_scale) for w in weights]
        cum = 0.0
        for slot in range(topk):
            cum_before = cum
            cum += norm_w[slot]
            keep[slot] = keep[slot] and (slot == 0 or cum_before < mass_thresh)
    kept_w = [w if k else 0.0 for w, k in zip(weights, keep)]
    w_sum = max(sum(kept_w), 1e-12)
    renorm_w = [w * (route_scale / w_sum) for w in kept_w]

    out_local: list[int] = []
    out_w: list[float] = []
    out_src2dst: list[int] = []
    for slot in range(topk):
        eid = ids[slot]
        local = (eid - lo) if (not is_padding and lo <= eid < hi) else -1
        if not keep[slot]:
            local = -1
        row = token_idx * topk + slot
        out_local.append(local)
        out_w.append(renorm_w[slot] if keep[slot] else 0.0)
        out_src2dst.append(row if local >= 0 else -1)
    return out_local, out_w, out_src2dst


def test_select_pruned_reference_topk8_masking_renorm_and_slot0_invariant():
    ids = [10, 42, 7, 99, 15, 3, 88, 120]
    raw_probs = [0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02]  # sum == 1.0

    for route_scale in (2.5, 8.0):
        weights = [p * route_scale for p in raw_probs]

        # Fixed k_keep=5: slots 0..4 kept, slots 5..7 masked to -1 / 0.0, sum == route_scale.
        local, w, s2d = _ref_select_pruned_row(
            ids, weights, route_scale=route_scale, k_keep=5, mass_thresh=None, lo=0, hi=128
        )
        assert len(local) == len(w) == len(s2d) == 8
        assert local[:5] == ids[:5]
        assert local[5:] == [-1, -1, -1]
        assert s2d[:5] == [0, 1, 2, 3, 4]
        assert s2d[5:] == [-1, -1, -1]
        assert all(v == 0.0 for v in w[5:])
        assert sum(w) == pytest.approx(route_scale, rel=1e-5)

        # Dynamic mass threshold 0.72: cum_before=[0.0, 0.35, 0.60, 0.75, ...] -> keeps slots 0,1,2!
        local_m, w_m, s2d_m = _ref_select_pruned_row(
            ids, weights, route_scale=route_scale, k_keep=8, mass_thresh=0.72, lo=0, hi=128
        )
        assert local_m[:3] == ids[:3]
        assert local_m[3:] == [-1] * 5
        assert s2d_m[3:] == [-1] * 5
        assert sum(w_m) == pytest.approx(route_scale, rel=1e-5)

        # Tiny mass threshold (1e-6): slot 0 MUST ALWAYS survive!
        local_tiny, w_tiny, s2d_tiny = _ref_select_pruned_row(
            ids, weights, route_scale=route_scale, k_keep=8, mass_thresh=1e-6, lo=0, hi=128
        )
        assert local_tiny[0] == ids[0]
        assert local_tiny[1:] == [-1] * 7
        assert s2d_tiny[0] == 0
        assert s2d_tiny[1:] == [-1] * 7
        assert w_tiny[0] == pytest.approx(route_scale, rel=1e-5)
        assert all(v == 0.0 for v in w_tiny[1:])

        # Padding token masks every slot to -1.
        local_pad, _, s2d_pad = _ref_select_pruned_row(
            ids, weights, route_scale=route_scale, k_keep=6, mass_thresh=None, lo=0, hi=128, is_padding=True
        )
        assert local_pad == [-1] * 8
        assert s2d_pad == [-1] * 8


def test_moe_wrapper_48_visit_indexing_valid_rows_scaling_and_stream_k(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 48-visit schedule: entry(0..5)=8, loop pass0(6..17)=7, pass1(18..29)=6, pass2(30..41)=5, exit(42..47)=8.
    schedule = tuple([8] * 6 + [7] * 12 + [6] * 12 + [5] * 12 + [8] * 6)
    assert len(schedule) == 48
    spec = Sm90PatchSpec(
        enabled=True,
        moe_mode="stock_w8a16",
        moe_use_stream_k=True,
        moe_visit_topk=schedule,
        moe_mass_prune_threshold=0.95,
    )

    humming_valid_rows_seen: list[int] = []
    pruned_calls: list[tuple[int, int, float | None]] = []
    stock_calls: list[int] = []

    class _FakeHummingExperts:
        def __init__(self, num_experts: int = 128) -> None:
            self.num_experts = num_experts
            self.tunings = {
                "w13": [(0, 4096, {"block_shape": [64, 128], "use_stream_k": False})],
                "w2": [(0, 4096, {"block_shape": [64, 128], "use_stream_k": False})],
            }
            self.tuning_strs = {k: json.dumps(v) for k, v in self.tunings.items()}

        def _block_m(self, name: str, rows: int) -> int:
            return 64

        def _gemm(self, name: str, x: Any, rows: int, alignment: Any, top_k: int, valid_rows: int) -> Any:
            if name == "w13":
                humming_valid_rows_seen.append(valid_rows)
            return x

        def __call__(self, x: Any, ids: Any, weights: Any, src2dst: Any, num_global: int, gc: float, uc: float) -> Any:
            tokens, topk = ids.shape
            humming_valid_rows_seen.append(tokens * topk)
            return x

    ops_moe_sm90 = types.ModuleType("vllm.models.inkling2.nvidia.ops.moe_sm90")
    ops_moe_sm90.HummingExperts = _FakeHummingExperts  # type: ignore[attr-defined]
    ops_moe_sm90.moe_align_block_size = lambda ids, bs, ne, ignore_invalid_experts=True: (None, None, None)  # type: ignore[attr-defined]
    ops_moe_sm90.swiglu = lambda g, w, s, gc, uc: g  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.ops.moe_sm90", ops_moe_sm90)

    class _FakeExperts:
        def __init__(self) -> None:
            self.sm100 = False
            self.sm120 = False
            self.nvfp4 = False
            self.num_experts = 128
            self.ep_size = 1
            self.topk = 8
            self.gate_cap = 4.0
            self.up_cap = 25.0
            self.expert_bounds = None
            self.humming: Any = None

        def process_weights_after_loading(self) -> None:
            self.humming = _FakeHummingExperts(128)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

        def forward(self, x: Any, routing: Any, quantized: Any, plan: Any, reduce: bool = True, push: Any = None) -> Any:
            ids, gammas, src2dst = routing
            return self.humming(x, ids, gammas, src2dst, self.num_experts * self.ep_size, self.gate_cap, self.up_cap)

    class _FakeMoE:
        def __init__(self, visit_ids: list[int]) -> None:
            self.gate = types.SimpleNamespace(weight=None, bias=None, topk=8, route_scale=8.0)
            self.experts = _FakeExperts()
            self.experts.process_weights_after_loading()
            self.routing_captures = [types.SimpleNamespace(layer_id=v, capture_fn=None) for v in visit_ids]

        def forward(self, x: Any, reduce: bool = True, push: Any = None, lora: Any = None, pass_idx: int = 0) -> Any:
            stock_calls.append(self.routing_captures[pass_idx].layer_id)
            ids = _MiniTensor([0.0] * (x.shape[0] * 8), (x.shape[0], 8), "int32")
            return self.experts(x, (ids, None, None), None, None, reduce, push)

    moe_mod = types.ModuleType("vllm.models.inkling2.nvidia.moe")
    moe_mod.Inkling2Experts = _FakeExperts  # type: ignore[attr-defined]
    moe_mod.Inkling2MoE = _FakeMoE  # type: ignore[attr-defined]
    moe_mod.combine = lambda down, src2dst, topk, dtype: down  # type: ignore[attr-defined]
    moe_mod.combine_push = lambda *a, **kw: None  # type: ignore[attr-defined]
    moe_mod.envs = types.SimpleNamespace(VLLM_MOE_SKIP_PADDING=False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.moe", moe_mod)

    def _fake_select_pruned(x: Any, gw: Any, bias: Any, topk: int, rs: float, bounds: Any, *, k_keep: int, mass_thresh: float | None, is_padding: Any) -> Any:
        assert topk == 8  # MUST ALWAYS remain power-of-2!
        pruned_calls.append((topk, k_keep, mass_thresh))
        ids = _MiniTensor([0.0] * (x.shape[0] * topk), (x.shape[0], topk), "int32")
        return ids, None, None

    assert moe_fp8_sm90.apply_moe_fp8_sm90(spec, select_pruned_fn=_fake_select_pruned) is True
    assert moe_fp8_sm90.apply_moe_fp8_sm90(spec, select_pruned_fn=_fake_select_pruned) is False  # idempotent

    # Build Inkling2Loop layers: entry 0..5, 12-layer core 6..17 (3 passes), exit 18..23 -> 48 visits 0..47.
    def _visit_ids(layer_id: int) -> list[int]:
        if layer_id < 6:
            return [layer_id]
        if layer_id >= 18:
            return [layer_id + 24]
        return [layer_id + p * 12 for p in range(3)]

    layers = [_FakeMoE(_visit_ids(i)) for i in range(24)]
    # Verify stream_k was enabled and re-serialized on stock HummingExperts!
    assert layers[0].experts.humming.tunings["w13"][0][2]["use_stream_k"] is True
    assert json.loads(layers[0].experts.humming.tuning_strs["w13"])[0][2]["use_stream_k"] is True

    x_in = _MiniTensor([0.0] * (512 * 16), (512, 16), "bfloat16")
    # Execute all 48 visits in execution order: prelude, 3x core passes, coda.
    visits = [(i, 0) for i in range(6)]
    visits += [(i, p) for p in range(3) for i in range(6, 18)]
    visits += [(i, 0) for i in range(18, 24)]
    for visit_idx, (layer_id, pass_idx) in enumerate(visits):
        assert layers[layer_id].routing_captures[pass_idx].layer_id == visit_idx
        layers[layer_id].forward(x_in, pass_idx=pass_idx)

    assert len(pruned_calls) == 48
    assert [k for _, k, _ in pruned_calls] == list(schedule)
    # Verify valid_rows scaled down by expected_k_eff = k_keep * 0.85 for tokens=512, EP=1!
    expected_vrows = [
        moe_fp8_sm90.compute_valid_rows(512, moe_fp8_sm90.compute_expected_k_eff(k, 0.95), 128, 128)
        for k in schedule
    ]
    assert humming_valid_rows_seen == expected_vrows
    assert humming_valid_rows_seen[0] == math.ceil(512 * 8.0 * 0.85)  # 3482 < 4096
    assert humming_valid_rows_seen[30] == math.ceil(512 * 5.0 * 0.85)  # 2176

    # Also verify k_keep=8 with mass_thresh=None takes stock path with zero pruning calls!
    spec_no_prune_visit0 = Sm90PatchSpec(
        enabled=True,
        moe_mode="stock_w8a16",
        moe_visit_topk=schedule,
        moe_mass_prune_threshold=None,
    )
    _FakeMoE._sm90_prune_spec = spec_no_prune_visit0  # type: ignore[attr-defined]
    pruned_calls.clear()
    stock_calls.clear()
    layers[0].forward(x_in, pass_idx=0)  # visit 0 has k_keep=8, mass_thresh=None -> stock!
    layers[6].forward(x_in, pass_idx=2)  # visit 30 has k_keep=5 -> pruned!
    assert stock_calls == [0]
    assert pruned_calls == [(8, 5, None)]


def test_humming_fp8_w8a8_experts_conversion_probe_and_runtime_dispatch(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    probe_and_runtime_inputs: list[tuple[str, tuple[int, ...]]] = []
    humming_forward_calls: list[dict[str, Any]] = []
    situ_calls: list[dict[str, Any]] = []

    class _FakeMode:
        has_group_scale = False
        has_secondary_scale = False

    class _FakeSchema:
        def __init__(self, cfg: dict[str, Any]) -> None:
            self.cfg = cfg

        def convert_humming(self, *, tensors: dict[str, Any], shape_n_stacks: list[int], shape_k_stacks: list[int], param_dtype: Any, num_experts: int):
            assert tensors["weight"].dtype == "float8_e4m3fn"
            # Verify 2D fallback works when 3D scale is rejected!
            if tensors["weight_scale"].ndim == 3:
                raise ValueError("expect 2D scale")
            return self, tensors

    class _FakeBaseWeightSchema:
        @staticmethod
        def from_config(cfg: dict[str, Any]) -> _FakeSchema:
            return _FakeSchema(cfg)

    class _FakeGemmType:
        INDEXED = types.SimpleNamespace(value="indexed")

    def _prepare_tensors(*, tensors: dict[str, Any], shape_n: int, shape_k: int, pad_n_to_multiple: int, pad_k_to_multiple: int, input_schema: Any, weight_schema: Any, num_experts: int, torch_dtype: Any, device: Any):
        cfg = types.SimpleNamespace(
            shape_n=shape_n,
            shape_k=shape_k,
            pad_shape_n=0,
            pad_shape_k=0,
            input_quant_mode=_FakeMode(),
            a_dtype=types.SimpleNamespace(num_bits=8),
            name=f"{shape_n}x{shape_k}",
        )
        return cfg, tensors

    def _get_heuristics(*, layer_config: Any, use_f16_accum: bool, use_batch_invariant: bool, gemm_type: Any):
        return [(0, 100000, {"block_shape": [64, 128], "use_stream_k": True})]

    def _may_process_input(config: Any, *, inputs: _MiniTensor):
        probe_and_runtime_inputs.append((config.name, inputs.shape))
        q, sc = _quant_ref_per_token(inputs)
        return q, None, sc

    def _humming_forward(config: Any, **kwargs: Any):
        humming_forward_calls.append({"cfg": config.name, **kwargs})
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
    humming_schema.quant_key_to_input_schema = lambda key: f"input_schema:{key}"  # type: ignore[attr-defined]

    align_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.moe_align_block_size")
    align_mod.moe_align_block_size = lambda ids, bs, ne, ignore_invalid_experts=True: ("s", "e", "n")  # type: ignore[attr-defined]

    fake_moe_triton = types.ModuleType("funding_entity_extractor.sm90._moe_triton")

    def _fake_situ(gate_up: _MiniTensor, weights: Any, src2dst: Any, gc: float, uc: float, *, scale_is_2d: bool, invert_scale: bool):
        situ_calls.append({"shape": gate_up.shape, "scale_is_2d": scale_is_2d, "invert_scale": invert_scale})
        rows, n = gate_up.shape[0], gate_up.shape[1] // 2
        q = fake_torch.zeros((rows, n), dtype="float8_e4m3fn")
        sc = fake_torch.zeros((rows, 1) if scale_is_2d else (rows,), dtype="float32").fill_(1.0)
        return q, sc

    fake_moe_triton.situ_quantize_fp8_per_token = _fake_situ  # type: ignore[attr-defined]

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

    _register_pkg_tree("vllm.envs", vllm_envs)
    _register_pkg_tree("vllm.utils.humming", vllm_humming)
    _register_pkg_tree("vllm.model_executor.layers.quantization.utils.quant_utils", quant_utils)
    _register_pkg_tree("vllm.model_executor.layers.quantization.utils.humming.schema", humming_schema)
    _register_pkg_tree("vllm.model_executor.layers.fused_moe.moe_align_block_size", align_mod)
    monkeypatch.setitem(sys.modules, "funding_entity_extractor.sm90._moe_triton", fake_moe_triton)

    released: list[str] = []
    raw_weights = {
        "w13": (
            _MiniTensor([1.0] * (4 * 64 * 64), (4, 64, 64), "float8_e4m3fn"),
            _MiniTensor([127.0] * (4 * 64 * 2), (4, 64, 2), "uint8"),
        ),
        "w2": (
            _MiniTensor([1.0] * (4 * 64 * 32), (4, 64, 32), "float8_e4m3fn"),
            _MiniTensor([127.0] * (4 * 64 * 1), (4, 64, 1), "uint8"),
        ),
    }

    experts = moe_fp8_sm90.HummingFp8W8A8Experts(
        raw_weights,
        ((64, 64), (64, 32)),
        moe_mode="humming_w8a8_per_channel",
        use_stream_k=False,
        chunk_size=2,
        release_raw_cb=released.append,
    )
    assert released == ["w13", "w2"]
    assert experts._w2_scale_is_2d is True
    assert experts._invert_scale == {"w13": False, "w2": False}
    # Both w13 and w2 probed once at __init__ on 2-row dummy tensors.
    assert probe_and_runtime_inputs == [("64x64", (2, 64)), ("64x32", (2, 32))]
    assert experts.tunings["w13"][0][2]["use_stream_k"] is False

    # Runtime call: T=5 tokens, topk=8 -> w13 quantizes ONCE on (5, 64) (not 40 rows!),
    # w2 runs fused situ_quantize_fp8_per_token on (40, 64) -> (40, 32).
    probe_and_runtime_inputs.clear()
    x = _MiniTensor([0.5] * (5 * 64), (5, 64), "bfloat16")
    ids = _MiniTensor([0.0] * (5 * 8), (5, 8), "int32")
    out = experts(x, ids, None, None, num_global_experts=4, gate_cap=4.0, up_cap=25.0, expected_k_eff=6.0)
    assert out.shape == (40, 64)
    assert probe_and_runtime_inputs == [("64x64", (5, 64))]
    assert situ_calls == [{"shape": (40, 64), "scale_is_2d": True, "invert_scale": False}]
    assert len(humming_forward_calls) == 2
    assert humming_forward_calls[0]["top_k"] == 8
    assert humming_forward_calls[0]["valid_shape_m"] == 30  # 5 * 6.0
    assert humming_forward_calls[1]["top_k"] == 1
    assert humming_forward_calls[1]["valid_shape_m"] == 30

    # Verify triton_w8a8_block128 cleanly falls back to humming_w8a8_per_channel if Humming rejects block128 on SM90.
    raw_block_weights = {
        "w13": (
            _MiniTensor([1.0] * (2 * 128 * 128), (2, 128, 128), "float8_e4m3fn"),
            _MiniTensor([127.0] * (2 * 128 * 4), (2, 128, 4), "uint8"),
        ),
        "w2": (
            _MiniTensor([1.0] * (2 * 128 * 128), (2, 128, 128), "float8_e4m3fn"),
            _MiniTensor([127.0] * (2 * 128 * 4), (2, 128, 4), "uint8"),
        ),
    }

    def _prepare_reject_block128(**kwargs: Any):
        if kwargs["input_schema"] == "input_schema:kFp8Dynamic128Sym":
            return types.SimpleNamespace(a_dtype=types.SimpleNamespace(num_bits=16)), kwargs["tensors"]
        return _prepare_tensors(**kwargs)

    vllm_humming.prepare_and_transform_humming_tensors = _prepare_reject_block128  # type: ignore[attr-defined]
    blk_experts = moe_fp8_sm90.HummingFp8W8A8Experts(
        raw_block_weights,
        ((128, 128), (128, 128)),
        moe_mode="triton_w8a8_block128",
        use_stream_k=False,
        chunk_size=2,
    )
    assert blk_experts.effective_modes == {
        "w13": "humming_w8a8_per_channel",
        "w2": "humming_w8a8_per_channel",
    }


# ---------------------------------------------------------------------------
# 4. Fp8LinearWeight 16-col padding, fp8_linear, Attention / DSpark / LM head
# ---------------------------------------------------------------------------


def test_fp8_linear_weight_16_col_padding_slicing_out_buffer_and_accuracy(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    linear_fp8_sm90.reset_backend_probes_for_tests()

    assert linear_fp8_sm90.padded_n_16(8600) == 8608
    assert linear_fp8_sm90.padded_n_16(6552) == 6560
    assert linear_fp8_sm90.padded_n_16(1024) == 1024
    assert linear_fp8_sm90.padded_n_16(2304) == 2304

    rng = random.Random(314)
    # Non-multiple-of-16 logical N (40 -> padded 48) with K=32.
    logical_n, k = 40, 32
    w_vals = [_bf16_round(rng.uniform(-1.5, 1.5)) for _ in range(logical_n * k)]
    w_bf16 = _MiniTensor(w_vals, (logical_n, k), "bfloat16")
    fp8_w = linear_fp8_sm90.Fp8LinearWeight.from_bf16(w_bf16, row_chunk=16)

    assert fp8_w.logical_n == 40
    assert fp8_w.k == 32
    assert fp8_w.padded_n == 48
    assert fp8_w.w_colmajor.shape == (32, 48)
    assert fp8_w.w_colmajor.stride() == (1, 32)
    assert fp8_w.w_colmajor.dtype == "float8_e4m3fn"
    assert fp8_w.w_scale.shape == (1, 48)
    assert fp8_w.w_scale.dtype == "float32"
    # Verify padded tail columns [40:48] have weight=0.0 and scale=1.0.
    assert fp8_w.w_scale[0, 40:].to_flat_list() == [1.0] * 8
    assert all(v == 0.0 for v in fp8_w.w_colmajor[:, 40:].to_flat_list())

    # Verify numerical accuracy + output slicing + out_dtype + 3D reshape + in-place out= copy contract.
    m = 5
    x_vals = [_bf16_round(rng.uniform(-2.0, 2.0)) for _ in range(m * k)]
    x_2d = _MiniTensor(x_vals, (m, k), "bfloat16")
    y = linear_fp8_sm90.fp8_linear(
        x_2d, fp8_w, _quant_fn=_quant_ref_per_token, _mm_fn=_scaled_mm_ref
    )
    assert y.shape == (m, logical_n)
    assert y.dtype == "bfloat16"

    ref_y: list[float] = []
    for r in range(m):
        for c in range(logical_n):
            ref_y.append(sum(x_vals[r * k + kk] * w_vals[c * k + kk] for kk in range(k)))
    assert _cosine_similarity(ref_y, y.to_flat_list()) > 0.999

    # FP32 cast for LM head logits.
    y_f32 = linear_fp8_sm90.fp8_linear(
        x_2d, fp8_w, out_dtype="float32", _quant_fn=_quant_ref_per_token, _mm_fn=_scaled_mm_ref
    )
    assert y_f32.shape == (m, logical_n) and y_f32.dtype == "float32"

    # In-place out= buffer contract returns the EXACT same buffer object filled in place.
    prealloc = _MiniTensor([-7.0] * (m * logical_n), (m, logical_n), "bfloat16")
    ret = linear_fp8_sm90.fp8_linear(
        x_2d, fp8_w, out=prealloc, _quant_fn=_quant_ref_per_token, _mm_fn=_scaled_mm_ref
    )
    assert ret is prealloc
    assert prealloc.to_flat_list() == y.to_flat_list()

    # 3D input shape (2, 3, 32) -> (2, 3, 40) and empty M=0 batch.
    x_3d = _MiniTensor([0.5] * (2 * 3 * k), (2, 3, k), "bfloat16")
    y_3d = linear_fp8_sm90.fp8_linear(
        x_3d, fp8_w, _quant_fn=_quant_ref_per_token, _mm_fn=_scaled_mm_ref
    )
    assert y_3d.shape == (2, 3, logical_n)

    x_empty = _MiniTensor([], (0, k), "bfloat16")
    y_empty = linear_fp8_sm90.fp8_linear(
        x_empty, fp8_w, _quant_fn=_quant_ref_per_token, _mm_fn=_scaled_mm_ref
    )
    assert y_empty.shape == (0, logical_n) and y_empty.numel() == 0


def test_dense_fp8_attention_no_dataptr_collision_and_out_buffer(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fp8_calls: list[tuple[int, int, bool]] = []
    lora_calls: list[tuple[str, Any]] = []
    stock_calls: list[str] = []

    def _fake_add_lora(layer: Any, out: Any, x: Any, slices: Any = None) -> None:
        lora_calls.append((layer.name, list(slices) if slices is not None else None))

    def _fake_fp8_linear(x: _MiniTensor, fp8_w: linear_fp8_sm90.Fp8LinearWeight, out: Any = None, out_dtype: Any = None) -> _MiniTensor:
        fp8_calls.append((fp8_w.logical_n, fp8_w.padded_n, out is not None))
        res = _MiniTensor([1.0] * (x.shape[0] * fp8_w.logical_n), (x.shape[0], fp8_w.logical_n), "bfloat16")
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Use scaled-down Inkling2 proportions where q_side % 16 == 8 and total % 16 == 8
    # (exact same non-multiple-of-16 alignment as 6552 and 8600!).
    # split_sizes = [32, 16, 32, 8, 16, 16] -> q_side = 88 (88 % 16 == 8 -> 96), total = 120 (120 % 16 == 8 -> 128)
    class _FakeInkling2Attention:
        def __init__(self, is_local: bool) -> None:
            self.is_local = is_local
            self.split_sizes = [32, 16, 32, 8, 16, 16]
            self.q_side_splits = [32, 16, 32, 8, 0]
            self.qkvr = types.SimpleNamespace(
                name="qkvr",
                weight=_MiniTensor([0.25] * (120 * 32), (120, 32), "bfloat16"),
            )
            self.wo_ud = types.SimpleNamespace(
                name="wo_ud",
                weight=_MiniTensor([0.25] * (32 * 32), (32, 32), "bfloat16"),
            )
            self.k_sconv = types.SimpleNamespace(dynamic_taps=lambda x: None)
            self.v_sconv = types.SimpleNamespace(dynamic_taps=lambda x: None)
            self.rel_shifted_called = False

        def process_weights_after_loading(self) -> None:
            self.rel_shifted_called = True

        def _project(self, x_q: Any, x_k: Any, x_v: Any) -> list[Any]:
            stock_calls.append("project")
            return [x_q] * 6

        def _attention(self, positions: Any, q: Any, r: Any, gate: Any, sinks: Any, k: Any, v: Any, kd: Any, vd: Any, tau: Any, output: _MiniTensor, pass_idx: int) -> None:
            output.fill_(2.0)

        def forward(self, positions: Any, x_q: Any, x_k: Any = None, x_v: Any = None, tau: Any = None, out: Any = None, pass_idx: int = 0) -> Any:
            stock_calls.append("forward")
            return out

    attn_mod = types.ModuleType("vllm.models.inkling2.nvidia.attention")
    attn_mod.Inkling2Attention = _FakeInkling2Attention  # type: ignore[attr-defined]
    attn_mod.add_linear_lora = _fake_add_lora  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.attention", attn_mod)

    assert linear_fp8_sm90.apply_dense_fp8_w8a8(linear_fn=_fake_fp8_linear) is True
    assert linear_fp8_sm90.apply_dense_fp8_w8a8(linear_fn=_fake_fp8_linear) is False  # idempotent

    layer = _FakeInkling2Attention(is_local=True)
    layer.process_weights_after_loading()
    assert layer.rel_shifted_called is True

    # Verify w and w[:q_side_padded] share data_ptr() yet get DISTINCT module-owned FP8 buffers!
    w = layer.qkvr.weight.data
    assert w.data_ptr() == w[:88].data_ptr()
    assert layer._sm90_fp8_qkvr_full.logical_n == 120  # type: ignore[attr-defined]
    assert layer._sm90_fp8_qkvr_full.padded_n == 128  # type: ignore[attr-defined]
    assert layer._sm90_fp8_qkvr_q.logical_n == 88  # type: ignore[attr-defined]
    assert layer._sm90_fp8_qkvr_q.padded_n == 96  # type: ignore[attr-defined]
    assert layer._sm90_fp8_qkvr_k.logical_n == 16  # type: ignore[attr-defined]
    assert layer._sm90_fp8_qkvr_v.logical_n == 16  # type: ignore[attr-defined]
    assert layer._sm90_fp8_wo_ud.logical_n == 32  # type: ignore[attr-defined]

    x_q = _MiniTensor([1.0] * (4 * 32), (4, 32), "bfloat16")
    x_k = _MiniTensor([1.0] * (4 * 32), (4, 32), "bfloat16")
    x_v = _MiniTensor([1.0] * (4 * 32), (4, 32), "bfloat16")

    # 1. Local pass 0 (x_k is x_q and x_v is x_q) -> uses full qkvr (120 -> 128) + wo_ud with in-place out=!
    out_buf = _MiniTensor([-5.0] * (4 * 32), (4, 32), "bfloat16")
    ret = layer.forward(None, x_q, out=out_buf)
    assert ret is out_buf
    assert all(v == 1.0 for v in out_buf.to_flat_list())
    assert fp8_calls == [(120, 128, False), (32, 32, True)]
    assert lora_calls == [("qkvr", [0, 1, 2, 3, 4, 5]), ("wo_ud", None)]

    # 2. Full layer / loop pass 1-2 (x_k is not x_q) -> uses split q(88->96), k(16->16), v(16->16)!
    fp8_calls.clear()
    lora_calls.clear()
    q, r, gate, sinks, k, v = layer._project(x_q, x_k, x_v)
    assert (q.shape, r.shape, gate.shape, sinks.shape, k.shape, v.shape) == (
        (4, 32), (4, 16), (4, 32), (4, 8), (4, 16), (4, 16),
    )
    assert fp8_calls == [(88, 96, False), (16, 16, False), (16, 16, False)]
    assert lora_calls == [("qkvr", [0, 1, 2, 3]), ("qkvr", [4]), ("qkvr", [5])]

    # 3. Active LoRA falls back cleanly to original BF16 path.
    layer.qkvr.lora_a_stacked = ("dummy",)
    layer._project(x_q, x_q, x_q)
    assert stock_calls == ["project"]


def test_dspark_and_lm_head_fp8_preserves_bf16_weight_for_attach_target(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fp8_calls: list[tuple[int, Any]] = []
    tp_state = {"world_size": 1}

    def _fake_fp8_linear(x: _MiniTensor, fp8_w: linear_fp8_sm90.Fp8LinearWeight, out: Any = None, out_dtype: Any = None) -> _MiniTensor:
        fp8_calls.append((fp8_w.logical_n, out_dtype))
        dt = out_dtype or "bfloat16"
        return _MiniTensor([1.0] * (x.shape[0] * fp8_w.logical_n), (x.shape[0], fp8_w.logical_n), dt)

    # Mock target model & logits processor.
    class _FakeLMHead:
        def __init__(self) -> None:
            self.weight = _MiniTensor([0.5] * (64 * 32), (64, 32), "bfloat16")

    class _FakeGenModel:
        def __init__(self) -> None:
            self.lm_head = _FakeLMHead()
            self.model = types.SimpleNamespace(embed_norm="norm")

        def load_weights(self, weights: Any) -> set[str]:
            return {"lm_head.weight"}

    class _FakeLogitsProcessor:
        def __init__(self) -> None:
            self.head_dtype = "float32"
            self.orig_called = 0

        def _apply_head(self, lm_head: Any, hidden_states: Any, embedding_bias: Any) -> str:
            self.orig_called += 1
            return "orig_head"

    model_mod = types.ModuleType("vllm.models.inkling2.nvidia.model")
    model_mod.Inkling2ForConditionalGeneration = _FakeGenModel  # type: ignore[attr-defined]
    model_mod.Inkling2LogitsProcessor = _FakeLogitsProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.model", model_mod)

    # Mock DSpark draft model.
    class _FakeDraftAttn:
        def __init__(self) -> None:
            self.q_size, self.kv_size = 32, 16
            self.num_heads, self.num_kv_heads, self.head_dim = 4, 2, 8
            self.eps, self.block, self.is_local, self.window = 1e-6, 8, False, 0
            self.qkv_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (64 * 32), (64, 32), "bfloat16"))
            self.kv_proj_ctx = types.SimpleNamespace(weight=_MiniTensor([0.1] * (32 * 32), (32, 32), "bfloat16"))
            self.o_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (32 * 32), (32, 32), "bfloat16"))
            self.q_norm = types.SimpleNamespace(weight=None)
            self.k_norm = types.SimpleNamespace(weight=None)
            self.k_norm_ctx = lambda t: t
            self.attn = types.SimpleNamespace(kv_cache=_MiniTensor([], (0,), "bfloat16"))

        def _metadata(self) -> Any:
            return None

        def forward(self, positions: Any, x: Any, cos_sin_cache: Any) -> str:
            return "orig_attn"

        def store_context_kv(self, context: Any, positions: Any, cos_sin_cache: Any, slot_mapping: Any) -> None:
            pass

    class _FakeDraftMLP:
        def __init__(self) -> None:
            self.gate_up_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (64 * 32), (64, 32), "bfloat16"))
            self.down_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (32 * 32), (32, 32), "bfloat16"))

        def forward(self, x: Any) -> str:
            return "orig_mlp"

    class _FakeDSparkModel:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(
                layers=[types.SimpleNamespace(self_attn=_FakeDraftAttn(), mlp=_FakeDraftMLP())],
                embed_norm=None,
                markov_head=types.SimpleNamespace(fold_calls=0, fold=self._fold),
            )
            self.lm_head: _FakeLMHead | None = None
            self.orig_base_calls = 0

        def _fold(self, lm_weight: _MiniTensor) -> None:
            # Exact dspark.py:490 invariant: lm_head.weight MUST remain BF16!
            assert lm_weight.dtype == "bfloat16"
            self.model.markov_head.fold_calls += 1

        def load_weights(self, weights: Any) -> set[str]:
            return {"draft"}

        def attach_target(self, target_model: _FakeGenModel) -> None:
            assert self.lm_head is not None and self.lm_head.weight.dtype == "bfloat16"
            self.model.embed_norm = target_model.model.embed_norm
            self.refresh_derived_weights()

        def refresh_derived_weights(self) -> None:
            assert self.lm_head is not None
            self.model.markov_head.fold(self.lm_head.weight)

        def compute_base_logits(self, hidden_states: Any) -> str:
            self.orig_base_calls += 1
            return "orig_base"

    dspark_mod = types.ModuleType("vllm.models.inkling2.nvidia.dspark")
    dspark_mod.Inkling2DraftSelfAttention = _FakeDraftAttn  # type: ignore[attr-defined]
    dspark_mod.Inkling2DraftMLP = _FakeDraftMLP  # type: ignore[attr-defined]
    dspark_mod.Inkling2DSparkModel = _FakeDSparkModel  # type: ignore[attr-defined]
    dspark_mod.get_tensor_model_parallel_world_size = lambda: tp_state["world_size"]  # type: ignore[attr-defined]
    dspark_mod.qk_norm_rope_ = lambda *a, **kw: None  # type: ignore[attr-defined]
    dspark_mod.rope_ = lambda *a, **kw: None  # type: ignore[attr-defined]
    dspark_mod.silu_and_mul = lambda x: _MiniTensor([1.0] * (x.shape[0] * (x.shape[1] // 2)), (x.shape[0], x.shape[1] // 2), "bfloat16")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.dspark", dspark_mod)

    # Install BOTH DSpark FP8 and LM head FP8 (and verify idempotency).
    assert linear_fp8_sm90.apply_dspark_fp8_w8a8(linear_fn=_fake_fp8_linear) is True
    assert linear_fp8_sm90.apply_dspark_fp8_w8a8(linear_fn=_fake_fp8_linear) is False
    assert linear_fp8_sm90.apply_lm_head_fp8_w8a8(linear_fn=_fake_fp8_linear) is True
    assert linear_fp8_sm90.apply_lm_head_fp8_w8a8(linear_fn=_fake_fp8_linear) is False

    # 1. Target load_weights attaches sibling _sm90_fp8_weight while preserving BF16 lm_head.weight!
    target = _FakeGenModel()
    assert target.load_weights([]) == {"lm_head.weight"}
    assert target.lm_head.weight.dtype == "bfloat16"
    first_fp8_lm = getattr(target.lm_head, "_sm90_fp8_weight")
    assert isinstance(first_fp8_lm, linear_fp8_sm90.Fp8LinearWeight)
    assert first_fp8_lm.logical_n == 64

    # 2. DSpark load_weights builds layer FP8 weights BEFORE forward / CUDA graph capture;
    #    attach_target preserves BF16 lm_head.weight invariant and avoids redundant rebuild!
    draft = _FakeDSparkModel()
    draft.load_weights([])
    layer0 = draft.model.layers[0]
    assert isinstance(layer0.self_attn._sm90_fp8_qkv, linear_fp8_sm90.Fp8LinearWeight)
    assert isinstance(layer0.self_attn._sm90_fp8_kv_ctx, linear_fp8_sm90.Fp8LinearWeight)
    assert isinstance(layer0.self_attn._sm90_fp8_o, linear_fp8_sm90.Fp8LinearWeight)
    assert isinstance(layer0.mlp._sm90_fp8_gate_up, linear_fp8_sm90.Fp8LinearWeight)
    assert isinstance(layer0.mlp._sm90_fp8_down, linear_fp8_sm90.Fp8LinearWeight)

    draft.lm_head = target.lm_head
    draft.attach_target(target)
    assert draft.model.markov_head.fold_calls == 1
    assert target.lm_head.weight.dtype == "bfloat16"
    assert getattr(target.lm_head, "_sm90_fp8_weight") is first_fp8_lm

    # Reload via refresh_derived_weights() refreshes _sm90_fp8_weight cleanly!
    draft.refresh_derived_weights()
    assert draft.model.markov_head.fold_calls == 2
    assert getattr(target.lm_head, "_sm90_fp8_weight") is not first_fp8_lm

    # 3. Runtime dispatch: DSpark attn, ctx_kv, mlp, compute_base_logits (BF16), and target _apply_head (FP32).
    x = _MiniTensor([1.0] * (8 * 32), (8, 32), "bfloat16")
    layer0.self_attn.forward(None, x, None)
    layer0.self_attn.store_context_kv(x, None, None, None)
    layer0.mlp.forward(x)
    base_out = draft.compute_base_logits(x)
    assert base_out.dtype == "bfloat16" and base_out.shape == (8, 64)

    lp = _FakeLogitsProcessor()
    head_out = lp._apply_head(target.lm_head, x, None)
    assert head_out.dtype == "float32" and head_out.shape == (8, 64)
    assert lp._apply_head(target.lm_head, x, "bias") == "orig_head"
    assert lp.orig_called == 1

    # TP > 1 falls back to original compute_base_logits.
    tp_state["world_size"] = 2
    assert draft.compute_base_logits(x) == "orig_base"
    assert draft.orig_base_calls == 1

    assert fp8_calls == [
        (64, None),       # draft qkv_proj
        (32, None),       # draft o_proj
        (32, None),       # draft kv_proj_ctx
        (64, None),       # draft gate_up_proj
        (32, None),       # draft down_proj
        (64, "bfloat16"), # draft compute_base_logits
        (64, "float32"),  # target _apply_head
    ]


def test_dense_and_dspark_fp8_small_m_bf16_crossover_thresholds(monkeypatch):
    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # Verify default threshold resolution: explicit > test override > SM90 defaults.
    monkeypatch.delenv(ENV_FORCE_SM90_FOR_TESTS, raising=False)
    assert linear_fp8_sm90._resolve_fp8_min_tokens(None, 1024, linear_fn=None) == 1024
    assert linear_fp8_sm90._resolve_fp8_min_tokens(None, 2049, linear_fn=None) == 2049
    assert linear_fp8_sm90._resolve_fp8_min_tokens(None, 1025, linear_fn=None) == 1025
    assert linear_fp8_sm90._resolve_fp8_min_tokens(None, 1024, linear_fn=lambda *a: None) == 0
    assert linear_fp8_sm90._resolve_fp8_min_tokens(1025, 1024, linear_fn=lambda *a: None) == 1025
    monkeypatch.setenv(ENV_FORCE_SM90_FOR_TESTS, "1")
    assert linear_fp8_sm90._resolve_fp8_min_tokens(None, 1024, linear_fn=None) == 0
    assert linear_fp8_sm90._resolve_fp8_min_tokens(1025, 1024, linear_fn=None) == 1025

    fp8_calls: list[tuple[int, int]] = []
    stock_calls: list[str] = []

    def _spy_fp8_linear(
        x: _MiniTensor,
        fp8_w: linear_fp8_sm90.Fp8LinearWeight,
        out: Any = None,
        out_dtype: Any = None,
    ) -> _MiniTensor:
        fp8_calls.append((linear_fp8_sm90._token_count(x), fp8_w.logical_n))
        res = _MiniTensor([1.0] * (x.shape[0] * fp8_w.logical_n), (x.shape[0], fp8_w.logical_n), "bfloat16")
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _make_fake_attn_cls() -> type[Any]:
        class _FakeAttn:
            def __init__(self) -> None:
                self.is_local = True
                self.split_sizes = [16, 16, 16, 8, 16, 16]
                self.q_side_splits = [16, 16, 16, 8, 0]
                self.qkvr = types.SimpleNamespace(
                    name="qkvr",
                    weight=_MiniTensor([0.25] * (88 * 16), (88, 16), "bfloat16"),
                )
                self.wo_ud = types.SimpleNamespace(
                    name="wo_ud",
                    weight=_MiniTensor([0.25] * (16 * 16), (16, 16), "bfloat16"),
                )
                self.k_sconv = types.SimpleNamespace(dynamic_taps=lambda x: None)
                self.v_sconv = types.SimpleNamespace(dynamic_taps=lambda x: None)

            def process_weights_after_loading(self) -> None:
                pass

            def _project(self, x_q: Any, x_k: Any, x_v: Any) -> list[Any]:
                stock_calls.append("dense_project")
                return [x_q] * 6

            def _attention(
                self,
                positions: Any,
                q: Any,
                r: Any,
                gate: Any,
                sinks: Any,
                k: Any,
                v: Any,
                kd: Any,
                vd: Any,
                tau: Any,
                output: _MiniTensor,
                pass_idx: int,
            ) -> None:
                pass

            def forward(
                self,
                positions: Any,
                x_q: Any,
                x_k: Any = None,
                x_v: Any = None,
                tau: Any = None,
                out: Any = None,
                pass_idx: int = 0,
            ) -> Any:
                if self.is_local and x_k is None:
                    x_k = x_v = x_q
                self._project(x_q, x_k, x_v)
                stock_calls.append("dense_wo_ud")
                return out

        return _FakeAttn

    # 1. Uniform threshold 1025 on both dense attention and DSpark draft.
    attn_cls = _make_fake_attn_cls()
    attn_mod = types.ModuleType("vllm.models.inkling2.nvidia.attention")
    attn_mod.Inkling2Attention = attn_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.attention", attn_mod)

    class _FakeDraftAttn:
        def __init__(self) -> None:
            self.q_size, self.kv_size = 16, 16
            self.num_heads, self.num_kv_heads, self.head_dim = 2, 2, 8
            self.eps, self.block, self.is_local, self.window = 1e-6, 8, False, 0
            self.qkv_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (48 * 16), (48, 16), "bfloat16"))
            self.kv_proj_ctx = types.SimpleNamespace(weight=_MiniTensor([0.1] * (32 * 16), (32, 16), "bfloat16"))
            self.o_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (16 * 16), (16, 16), "bfloat16"))
            self.q_norm = types.SimpleNamespace(weight=None)
            self.k_norm = types.SimpleNamespace(weight=None)
            self.k_norm_ctx = lambda t: t
            self.attn = types.SimpleNamespace(kv_cache=_MiniTensor([], (0,), "bfloat16"))

        def _metadata(self) -> Any:
            return None

        def forward(self, positions: Any, x: Any, cos_sin_cache: Any) -> str:
            stock_calls.append("dspark_attn")
            return "orig_attn"

        def store_context_kv(self, context: Any, positions: Any, cos_sin_cache: Any, slot_mapping: Any) -> None:
            stock_calls.append("dspark_ctx")

    class _FakeDraftMLP:
        def __init__(self) -> None:
            self.gate_up_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (32 * 16), (32, 16), "bfloat16"))
            self.down_proj = types.SimpleNamespace(weight=_MiniTensor([0.1] * (16 * 16), (16, 16), "bfloat16"))

        def forward(self, x: Any) -> str:
            stock_calls.append("dspark_mlp")
            return "orig_mlp"

    class _FakeDSparkModel:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(
                layers=[types.SimpleNamespace(self_attn=_FakeDraftAttn(), mlp=_FakeDraftMLP())]
            )

        def load_weights(self, weights: Any) -> set[str]:
            return {"draft"}

        def attach_target(self, target_model: Any) -> None:
            pass

    dspark_mod = types.ModuleType("vllm.models.inkling2.nvidia.dspark")
    dspark_mod.Inkling2DraftSelfAttention = _FakeDraftAttn  # type: ignore[attr-defined]
    dspark_mod.Inkling2DraftMLP = _FakeDraftMLP  # type: ignore[attr-defined]
    dspark_mod.Inkling2DSparkModel = _FakeDSparkModel  # type: ignore[attr-defined]
    dspark_mod.qk_norm_rope_ = lambda *a, **kw: None  # type: ignore[attr-defined]
    dspark_mod.rope_ = lambda *a, **kw: None  # type: ignore[attr-defined]
    dspark_mod.silu_and_mul = lambda x: _MiniTensor([1.0] * (x.shape[0] * (x.shape[1] // 2)), (x.shape[0], x.shape[1] // 2), "bfloat16")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.dspark", dspark_mod)

    assert linear_fp8_sm90.apply_dense_fp8_w8a8(
        linear_fn=_spy_fp8_linear,
        min_tokens_qkvr=1025,
        min_tokens_wo_ud=1025,
    ) is True
    assert linear_fp8_sm90.apply_dspark_fp8_w8a8(
        linear_fn=_spy_fp8_linear,
        min_tokens=1025,
    ) is True

    attn = attn_cls()
    attn.process_weights_after_loading()
    draft = _FakeDSparkModel()
    draft.load_weights([])
    dlayer = draft.model.layers[0]

    # Small-M (M=64 < 1025): all dense and DSpark ops delegate to original BF16 methods (0 FP8 calls).
    x64 = _MiniTensor([0.5] * (64 * 16), (64, 16), "bfloat16")
    out64 = _MiniTensor([0.0] * (64 * 16), (64, 16), "bfloat16")
    assert attn.forward(None, x64, out=out64) is out64
    assert dlayer.self_attn.forward(None, x64, None) == "orig_attn"
    dlayer.self_attn.store_context_kv(x64, None, None, None)
    assert dlayer.mlp.forward(x64) == "orig_mlp"
    assert fp8_calls == []
    assert stock_calls == ["dense_project", "dense_wo_ud", "dspark_attn", "dspark_ctx", "dspark_mlp"]

    # Large-M (M=2048 >= 1025): all dense and DSpark ops invoke fp8_linear (0 new BF16 fallbacks).
    stock_calls.clear()
    x2048 = _MiniTensor([0.5] * (2048 * 16), (2048, 16), "bfloat16")
    out2048 = _MiniTensor([0.0] * (2048 * 16), (2048, 16), "bfloat16")
    assert attn.forward(None, x2048, out=out2048) is out2048
    dlayer.self_attn.forward(None, x2048, None)
    dlayer.self_attn.store_context_kv(x2048, None, None, None)
    dlayer.mlp.forward(x2048)
    assert stock_calls == []
    assert fp8_calls == [
        (2048, 88),  # dense qkvr
        (2048, 16),  # dense wo_ud
        (2048, 48),  # dspark qkv_proj
        (2048, 16),  # dspark o_proj
        (2048, 32),  # dspark kv_proj_ctx
        (2048, 32),  # dspark gate_up_proj
        (2048, 16),  # dspark down_proj
    ]

    # Default SM90 thresholds are 0 so all M >= 1 use W8A8 FP8 across 24 layers.
    assert linear_fp8_sm90._FP8_MIN_TOKENS_QKVR == 0
    assert linear_fp8_sm90._FP8_MIN_TOKENS_WO_UD == 0
    assert linear_fp8_sm90._FP8_MIN_TOKENS_DSPARK == 0

    # Env overrides can raise thresholds explicitly when needed.
    monkeypatch.setenv("INKLING_SM90_FP8_MIN_QKVR", "512")
    monkeypatch.setenv("INKLING_SM90_FP8_MIN_WO_UD", "768")
    monkeypatch.setenv("INKLING_SM90_FP8_MIN_DSPARK", "256")
    assert (
        linear_fp8_sm90._resolve_fp8_min_tokens(
            None,
            linear_fp8_sm90._FP8_MIN_TOKENS_QKVR,
            linear_fn=None,
            env_var=linear_fp8_sm90._ENV_FP8_MIN_QKVR,
        )
        == 512
    )
    assert (
        linear_fp8_sm90._resolve_fp8_min_tokens(
            None,
            linear_fp8_sm90._FP8_MIN_TOKENS_WO_UD,
            linear_fn=None,
            env_var=linear_fp8_sm90._ENV_FP8_MIN_WO_UD,
        )
        == 768
    )
    assert (
        linear_fp8_sm90._resolve_fp8_min_tokens(
            None,
            linear_fp8_sm90._FP8_MIN_TOKENS_DSPARK,
            linear_fn=None,
            env_var=linear_fp8_sm90._ENV_FP8_MIN_DSPARK,
        )
        == 256
    )
    monkeypatch.delenv("INKLING_SM90_FP8_MIN_QKVR")
    monkeypatch.delenv("INKLING_SM90_FP8_MIN_WO_UD")
    monkeypatch.delenv("INKLING_SM90_FP8_MIN_DSPARK")

    # 2. Split crossover: explicit qkvr=1024, wo_ud=2049 -> M=1024 runs FP8 qkvr + BF16 wo_ud via orig_forward!
    fp8_calls.clear()
    stock_calls.clear()
    split_attn_cls = _make_fake_attn_cls()
    split_attn_mod = types.ModuleType("vllm.models.inkling2.nvidia.attention")
    split_attn_mod.Inkling2Attention = split_attn_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.attention", split_attn_mod)
    assert linear_fp8_sm90.apply_dense_fp8_w8a8(
        linear_fn=_spy_fp8_linear,
        min_tokens_qkvr=1024,
        min_tokens_wo_ud=2049,
    ) is True
    split_attn = split_attn_cls()
    split_attn.process_weights_after_loading()

    x1024 = _MiniTensor([0.5] * (1024 * 16), (1024, 16), "bfloat16")
    out1024 = _MiniTensor([0.0] * (1024 * 16), (1024, 16), "bfloat16")
    assert split_attn.forward(None, x1024, out=out1024) is out1024
    assert fp8_calls == [(1024, 88)]
    assert stock_calls == ["dense_wo_ud"]

    fp8_calls.clear()
    stock_calls.clear()
    x2049 = _MiniTensor([0.5] * (2049 * 16), (2049, 16), "bfloat16")
    out2049 = _MiniTensor([0.0] * (2049 * 16), (2049, 16), "bfloat16")
    assert split_attn.forward(None, x2049, out=out2049) is out2049
    assert fp8_calls == [(2049, 88), (2049, 16)]
    assert stock_calls == []


# ---------------------------------------------------------------------------
# 5. AST no-__future__.annotations + subprocess sitecustomize + clean import
# ---------------------------------------------------------------------------


def test_triton_moe_kernel_module_parses_cleanly_without_future_annotations():
    sm90_dir = (
        Path(__file__).resolve().parents[1] / "src" / "funding_entity_extractor" / "sm90"
    )
    expected_defs = {
        "_per_token_fp8_quant_kernel",
        "per_token_fp8_quant",
        "_situ_fp8_per_token_kernel",
        "_situ_fp8_head_tail_kernel",
        "situ_quantize_fp8_per_token",
        "_select_pruned_kernel",
        "select_experts_pruned",
    }
    triton_files = sorted(sm90_dir.glob("_*_triton.py"))
    assert any(p.name == "_moe_triton.py" for p in triton_files)
    for path in triton_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=path.name)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                names = [alias.name for alias in node.names]
                assert "annotations" not in names, (
                    f"{path.name} must not use `from __future__ import annotations`"
                )
        if path.name == "_moe_triton.py":
            top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            assert expected_defs <= top_defs
        if path.name == "_logits_triton.py":
            top_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            assert "_fast_tanh" in top_defs
            assert "fused_markov_gemm_add_argmax" not in top_defs
            assert "_fused_markov_gemm_add_argmax_stage1_kernel" not in top_defs
            assert "tl.exp(-2.0 * ax)" in src
            assert "tanh.approx.f32" not in src
            assert "tldevice.tanh" not in src


def _create_unit3_fake_vllm_tree(root: Path) -> Path:
    (root / "torch").mkdir(parents=True)
    (root / "torch" / "__init__.py").write_text(
        "float32 = 'float32'\nbfloat16 = 'bfloat16'\nint64 = 'int64'\nint32 = 'int32'\n"
        "float8_e4m3fn = 'float8_e4m3fn'\nuint8 = 'uint8'\n"
        "class Tensor: pass\n"
        "def empty(*a, **kw): return None\n",
        encoding="utf-8",
    )

    vllm_dir = root / "vllm"
    for rel in ("compilation", "utils", "models/inkling2/nvidia/ops"):
        (vllm_dir / rel).mkdir(parents=True, exist_ok=True)

    (vllm_dir / "__init__.py").write_text("__version__ = '0.34.1rc1.dev353'\n", encoding="utf-8")
    (vllm_dir / "platforms.py").write_text(
        "class _Platform:\n"
        "    def is_device_capability_family(self, cap): return cap == 90\n"
        "    def is_device_capability(self, cap): return cap == 90\n"
        "    def has_device_capability(self, cap): return cap <= 90\n"
        "    def is_arch_support_pdl(self): return False\n"
        "current_platform = _Platform()\n",
        encoding="utf-8",
    )
    (vllm_dir / "config.py").write_text(
        "from types import SimpleNamespace\n"
        "_CFG = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype='fp8_e4m3'))\n"
        "def get_current_vllm_config(): return _CFG\n",
        encoding="utf-8",
    )
    (vllm_dir / "forward_context.py").write_text(
        "def get_forward_context(): return None\n"
        "def is_forward_context_available(): return False\n",
        encoding="utf-8",
    )
    (vllm_dir / "distributed.py").write_text(
        "def get_tensor_model_parallel_world_size(): return 1\n", encoding="utf-8"
    )
    (vllm_dir / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (vllm_dir / "utils" / "platform_utils.py").write_text(
        "def num_compute_units(): return 132\n", encoding="utf-8"
    )
    (vllm_dir / "triton_utils.py").write_text(
        "class _TL:\n"
        "    constexpr = object\n"
        "class _Triton:\n"
        "    @staticmethod\n"
        "    def jit(fn=None, **kw): return fn if fn is not None else (lambda f: f)\n"
        "    @staticmethod\n"
        "    def cdiv(a, b): return (a + b - 1) // b\n"
        "    @staticmethod\n"
        "    def next_power_of_2(n):\n"
        "        p = 1\n"
        "        while p < n: p <<= 1\n"
        "        return p\n"
        "tl = _TL()\ntldevice = object()\ntriton = _Triton()\n",
        encoding="utf-8",
    )
    (vllm_dir / "compilation" / "__init__.py").write_text("", encoding="utf-8")
    (vllm_dir / "compilation" / "breakable_cudagraph.py").write_text(
        "import functools\n"
        "def eager_break_during_capture(fn):\n"
        "    @functools.wraps(fn)\n"
        "    def wrapper(*args, **kwargs): return fn(*args, **kwargs)\n"
        "    wrapper._eager_break_decorated = True\n"
        "    return wrapper\n",
        encoding="utf-8",
    )

    ink = vllm_dir / "models" / "inkling2"
    (vllm_dir / "models" / "__init__.py").write_text("", encoding="utf-8")
    (ink / "__init__.py").write_text("PACKAGE_LOADED = True\n", encoding="utf-8")
    (ink / "speculator_config.py").write_text(
        "from vllm.platforms import current_platform\n"
        "class Inkling2DSparkSpeculatorConfig:\n"
        "    @classmethod\n"
        "    def adapt_draft_model_config(cls, spec):\n"
        "        if current_platform.is_device_capability_family(120):\n"
        "            if spec.kv_cache_dtype is None: spec.kv_cache_dtype = 'auto'\n",
        encoding="utf-8",
    )

    nv = ink / "nvidia"
    ops = nv / "ops"
    (nv / "__init__.py").write_text("", encoding="utf-8")
    (ops / "__init__.py").write_text("def use_sm100_kernels(): return False\n", encoding="utf-8")
    (ops / "norm.py").write_text("def _l2_clip(*a, **kw): pass\n", encoding="utf-8")
    (ops / "sconv.py").write_text(
        "def _kv_conv_tile(*a, **kw): pass\n"
        "def _prologue_block_t(n): return 4\n"
        "def _prologue_qr_tokens(n): return 0\n",
        encoding="utf-8",
    )
    (ops / "attention_sm90.py").write_text(
        "MODE_OUT_LSE = 0\nMODE_GATED = 1\nMODE_PARTIAL = 2\n"
        "def _block_m(q, g): return 16\n"
        "def _load_fp8_kv(*a, **kw): pass\n"
        "def _sigmoid(x): return x\n",
        encoding="utf-8",
    )
    (ops / "attention.py").write_text(
        "_VERIFY_BLOCK_M = 64\n"
        "def _rel_decode_combine_kernel(*a, **kw): pass\n"
        "def gate_sink(*a, **kw): pass\n"
        "def plan_decode_attention(is_local, num_reqs, max_query_len, num_heads, num_kv_heads, rel_extent): return 0\n",
        encoding="utf-8",
    )
    (ops / "moe_sm90.py").write_text(
        "class HummingExperts:\n"
        "    def __call__(self, *a, **kw): return None\n",
        encoding="utf-8",
    )
    (nv / "sconv.py").write_text("def conv_metadata(cs): return None\n", encoding="utf-8")
    (nv / "moe.py").write_text(
        "class Inkling2Experts:\n"
        "    def process_weights_after_loading(self): pass\n"
        "    def forward(self, *a, **kw): return None\n"
        "class Inkling2MoE:\n"
        "    def forward(self, *a, **kw): return None\n",
        encoding="utf-8",
    )
    (nv / "attention.py").write_text(
        "from vllm.compilation.breakable_cudagraph import eager_break_during_capture\n"
        "from vllm.config import get_current_vllm_config\n"
        "from vllm.platforms import current_platform\n"
        "from .ops.attention import plan_decode_attention\n"
        "def add_linear_lora(*a, **kw): pass\n"
        "class Inkling2Attention:\n"
        "    def __init__(self):\n"
        "        cache_dtype = get_current_vllm_config().cache_config.cache_dtype\n"
        "        if cache_dtype not in ('auto', 'bfloat16'): raise ValueError('bad kv')\n"
        "        self.fp8_kv = cache_dtype in ('fp8', 'fp8_e4m3')\n"
        "    def process_weights_after_loading(self): pass\n"
        "    def _project(self, x_q, x_k, x_v): return []\n"
        "    def forward(self, *a, **kw): return None\n"
        "    @eager_break_during_capture\n"
        "    def _attention(self, *a, **kw): return 'stock'\n",
        encoding="utf-8",
    )
    (nv / "model.py").write_text(
        "from .attention import Inkling2Attention\n"
        "from .moe import Inkling2MoE\n"
        "class _BaseLP:\n"
        "    def __init__(self, vocab_size, org_vocab_size=None, soft_cap=None):\n"
        "        self.soft_cap = soft_cap\n"
        "    def forward(self, lm_head, hidden_states): return hidden_states\n"
        "class Inkling2LogitsProcessor(_BaseLP):\n"
        "    def _apply_head(self, lm_head, hidden_states, embedding_bias): return 'stock'\n"
        "class Inkling2ForConditionalGeneration:\n"
        "    def load_weights(self, weights): return set()\n",
        encoding="utf-8",
    )
    (nv / "loop.py").write_text(
        "from .model import Inkling2ForConditionalGeneration\n"
        "class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration): pass\n",
        encoding="utf-8",
    )
    (nv / "dspark.py").write_text(
        "from vllm.distributed import get_tensor_model_parallel_world_size\n"
        "from ..speculator_config import Inkling2DSparkSpeculatorConfig\n"
        "from .ops.attention import plan_decode_attention\n"
        "class Inkling2DraftSelfAttention:\n"
        "    def forward(self, positions, x, cos_sin_cache): return 'stock'\n"
        "    def store_context_kv(self, context, positions, cos_sin_cache, slot_mapping): pass\n"
        "class Inkling2DraftMLP:\n"
        "    def forward(self, x): return 'stock'\n"
        "class Inkling2DSparkModel:\n"
        "    def load_weights(self, weights): return set()\n"
        "    def attach_target(self, target_model): pass\n"
        "    def refresh_derived_weights(self): pass\n"
        "    def compute_base_logits(self, hidden_states): return 'stock'\n"
        "    def markov_argmax(self, base_logits, bias): return 'stock'\n",
        encoding="utf-8",
    )
    return root


def test_unit3_default_spec_roundtrip_and_subprocess_sitecustomize_activation(tmp_path: Path):
    spec = Sm90PatchSpec.unit3_default()
    assert spec.enabled is True
    assert spec.fix_decode_attention_plan is True
    assert spec.unlock_sm90_fp8_kv is True
    assert spec.onthefly_rel_bias is True
    assert spec.fast_logit_softcap is True
    assert spec.fuse_dspark_markov_argmax is True
    assert spec.moe_mode == "humming_w8a8_per_channel"
    assert spec.moe_use_stream_k is False
    assert spec.moe_visit_topk is None
    assert spec.moe_mass_prune_threshold is None
    assert spec.dense_fp8_w8a8 is True
    assert spec.dspark_fp8_w8a8 is True
    assert spec.lm_head_fp8_w8a8 is True
    assert spec.has_unit2_flags is True
    assert spec.has_unit3_flags is True
    assert Sm90PatchSpec.from_json(spec.to_json()) == spec
    assert Sm90PatchSpec.from_dict(spec.to_dict()) == spec
    assert len(spec.digest()) == 16
    assert spec.digest() != Sm90PatchSpec.unit2_default().digest()

    fake_root = _create_unit3_fake_vllm_tree(tmp_path / "fake_u3")
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    base_env["PYTHONPATH"] = str(fake_root)
    base_env[ENV_FORCE_SM90_FOR_TESTS] = "1"
    boot_env = build_bootstrap_env(spec, base_env)

    probe = (
        "import json, logging, os, sys\n"
        "records = []\n"
        "class H(logging.Handler):\n"
        "    def emit(self, rec): records.append(rec.getMessage())\n"
        "logging.getLogger('vllm').setLevel(logging.INFO)\n"
        "logging.getLogger('vllm').addHandler(H())\n"
        "import vllm.models.inkling2.speculator_config as sc\n"
        "nvidia_after_sc = any(m.startswith('vllm.models.inkling2.nvidia') for m in sys.modules)\n"
        "torch_after_sc = 'torch' in sys.modules\n"
        "triton_after_sc = 'triton' in sys.modules\n"
        "import vllm.models.inkling2.nvidia.loop as nv_loop\n"
        "import vllm.models.inkling2.nvidia.moe as nv_moe\n"
        "import vllm.models.inkling2.nvidia.attention as nv_attn\n"
        "import vllm.models.inkling2.nvidia.model as nv_model\n"
        "import vllm.models.inkling2.nvidia.dspark as nv_dspark\n"
        "print(json.dumps({\n"
        "    'digest': os.environ.get('INKLING_SM90_ACTIVE_DIGEST'),\n"
        "    'nvidia_after_sc': nvidia_after_sc,\n"
        "    'torch_after_sc': torch_after_sc,\n"
        "    'triton_after_sc': triton_after_sc,\n"
        "    'moe_patched': getattr(nv_moe.Inkling2Experts, '_sm90_patched_moe_fp8', False),\n"
        "    'attn_dense_patched': getattr(nv_attn.Inkling2Attention, '_sm90_patched_dense_fp8_w8a8', False),\n"
        "    'attn_u2_onthefly': getattr(nv_attn.Inkling2Attention, '_sm90_patched_onthefly_rel_bias', False),\n"
        "    'attn_eager_break': getattr(nv_attn.Inkling2Attention._attention, '_eager_break_decorated', False),\n"
        "    'lm_load_patched': getattr(nv_model.Inkling2ForConditionalGeneration, '_sm90_patched_lm_head_fp8_load', False),\n"
        "    'lp_apply_head_patched': getattr(nv_model.Inkling2LogitsProcessor, '_sm90_patched_lm_head_fp8_apply_head', False),\n"
        "    'lp_u2_softcap': getattr(nv_model.Inkling2LogitsProcessor, '_sm90_patched_fast_logit_softcap', False),\n"
        "    'dspark_attn_patched': getattr(nv_dspark.Inkling2DraftSelfAttention, '_sm90_patched_dspark_fp8_attn', False),\n"
        "    'dspark_mlp_patched': getattr(nv_dspark.Inkling2DraftMLP, '_sm90_patched_dspark_fp8_mlp', False),\n"
        "    'dspark_base_logits_patched': getattr(nv_dspark.Inkling2DSparkModel, '_sm90_patched_lm_head_fp8_base_logits', False),\n"
        "    'dspark_u2_argmax': getattr(nv_dspark.Inkling2DSparkModel, '_sm90_patched_markov_argmax', False),\n"
        "    'active_log_count': sum(1 for m in records if '" + SM90_ACTIVE_LOG_PREFIX + "' in m),\n"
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
    assert data["digest"] == spec.digest()
    assert data["nvidia_after_sc"] is False
    assert data["torch_after_sc"] is False
    assert data["triton_after_sc"] is False
    assert data["moe_patched"] is True
    assert data["attn_dense_patched"] is True
    assert data["attn_u2_onthefly"] is True
    assert data["attn_eager_break"] is True
    assert data["lm_load_patched"] is True
    assert data["lp_apply_head_patched"] is True
    assert data["lp_u2_softcap"] is True
    assert data["dspark_attn_patched"] is True
    assert data["dspark_mlp_patched"] is True
    assert data["dspark_base_logits_patched"] is True
    assert data["dspark_u2_argmax"] is True
    assert data["active_log_count"] == 1


def test_clean_import_funding_entity_extractor_imports_zero_torch_triton_vllm():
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
                "import sys, funding_entity_extractor\n"
                "from funding_entity_extractor.sm90 import moe_fp8_sm90, linear_fp8_sm90\n"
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


# ---------------------------------------------------------------------------
# 6. Wave 8C SM90 tests: 16k prefill buckets, fused Markov GEMM+argmax,
#    target logit modes, speculator hook, and proportional Pass-1 buckets
# ---------------------------------------------------------------------------


def test_w8c_cudagraph_v2_prefill_16384_buckets():
    from funding_entity_extractor.profiles import CudagraphV2Spec

    default_spec = CudagraphV2Spec()
    assert default_spec.max_prefill_tokens == 8192

    spec_16k = CudagraphV2Spec(max_prefill_tokens=16384)
    cfg_1024 = spec_16k.to_compilation_config_dict(
        max_num_seqs=1024,
        max_num_batched_tokens=16384,
        num_speculative_tokens=7,
    )
    assert cfg_1024["max_prefill_cudagraph_capture_tokens"] == 16384
    prefill_1024 = cfg_1024["prefill_cudagraph_capture_token_sizes"]
    assert isinstance(prefill_1024, list)
    assert prefill_1024[-3:] == [8192, 12288, 16384]

    cfg_768 = spec_16k.to_compilation_config_dict(
        max_num_seqs=768,
        max_num_batched_tokens=16384,
        num_speculative_tokens=7,
    )
    assert cfg_768["max_decode_cudagraph_capture_requests"] == 768
    assert cfg_768["max_decode_cudagraph_capture_tokens"] == 6144
    assert cfg_768["max_prefill_cudagraph_capture_tokens"] == 16384
    assert cfg_768["prefill_cudagraph_capture_token_sizes"][-3:] == [8192, 12288, 16384]  # type: ignore[index]


def test_w9_situ_head_tail_dispatch_and_logits_fast_tanh_subtraction(
    monkeypatch: pytest.MonkeyPatch,
):
    import importlib

    fake_torch = _make_fake_torch_module()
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
    triton_utils.triton = types.SimpleNamespace(  # type: ignore[attr-defined]
        jit=lambda fn: _FakeKernel(fn.__name__),
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length() if n > 0 else 1,
    )
    act_mod = types.ModuleType("vllm.models.inkling2.nvidia.ops.activation")
    act_mod._sigmoid_approx = lambda x: x  # type: ignore[attr-defined]
    act_mod._softcap = lambda x, cap: x  # type: ignore[attr-defined]
    lin_mod = types.ModuleType("vllm.models.inkling2.nvidia.ops.linear")
    lin_mod.k_group_partials = lambda x, w: x  # type: ignore[attr-defined]
    moe_ops_mod = types.ModuleType("vllm.models.inkling2.nvidia.ops.moe")
    moe_ops_mod._load_bias = lambda *a: None  # type: ignore[attr-defined]
    moe_ops_mod._local_experts = lambda *a: None  # type: ignore[attr-defined]
    moe_ops_mod._select_experts = lambda *a: (None, None)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.ops.activation", act_mod)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.ops.linear", lin_mod)
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.ops.moe", moe_ops_mod)
    monkeypatch.delitem(sys.modules, "funding_entity_extractor.sm90._logits_triton", raising=False)
    monkeypatch.delitem(sys.modules, "funding_entity_extractor.sm90._moe_triton", raising=False)

    lt = importlib.import_module("funding_entity_extractor.sm90._logits_triton")
    mt = importlib.import_module("funding_entity_extractor.sm90._moe_triton")

    # 1. Subtracted fused Markov GEMM kernel no longer exists; skip_monotonic_softcap still works.
    assert not hasattr(lt, "fused_markov_gemm_add_argmax")
    assert not hasattr(lt, "_fused_markov_gemm_add_argmax_stage1_kernel")
    assert hasattr(lt, "_fast_tanh")

    base_a = _MiniTensor([0.5] * (4 * 64), (4, 64), "bfloat16")
    bias_a = _MiniTensor([0.2] * (4 * 64), (4, 64), "bfloat16")
    lt.fused_add_softcap_argmax(base_a, bias_a, 30.0, 58, skip_monotonic_softcap=True)
    assert launches[-2][0] == "_fused_add_softcap_argmax_stage1_kernel"
    assert launches[-2][3]["APPLY_SOFTCAP"] is False

    # 2. situ_quantize_fp8_per_token dispatches _situ_fp8_head_tail_kernel for N=1152 (HEAD=1024, TAIL=128, num_warps=4)
    #    and _situ_fp8_per_token_kernel for N=896 and N=1024.
    m = 16
    w = _MiniTensor([1.0] * m, (m,), "float32")
    s2d = _MiniTensor(list(range(m)), (m,), "int32")

    gu_1152 = _MiniTensor([0.1] * (m * 2304), (m, 2304), "bfloat16")
    q_1152, sc_1152 = mt.situ_quantize_fp8_per_token(gu_1152, w, s2d, 4.0, 25.0)
    assert q_1152.shape == (m, 1152) and sc_1152.shape == (m, 1)
    name, grid, _, kw = launches[-1]
    assert name == "_situ_fp8_head_tail_kernel"
    assert grid == (m,)
    assert kw["N"] == 1152 and kw["HEAD"] == 1024 and kw["TAIL"] == 128
    assert kw["num_warps"] == 4 and kw["INVERT_SCALE"] is False

    gu_896 = _MiniTensor([0.1] * (m * 1792), (m, 1792), "bfloat16")
    q_896, _ = mt.situ_quantize_fp8_per_token(gu_896, w, s2d, 4.0, 25.0)
    assert q_896.shape == (m, 896)
    name, grid, _, kw = launches[-1]
    assert name == "_situ_fp8_per_token_kernel"
    assert grid == (m,)
    assert kw["N"] == 896 and kw["BLOCK"] == 1024 and kw["SINGLE_PASS"] is True and kw["num_warps"] == 4

    gu_1024 = _MiniTensor([0.1] * (m * 2048), (m, 2048), "bfloat16")
    q_1024, _ = mt.situ_quantize_fp8_per_token(gu_1024, w, s2d, 4.0, 25.0)
    assert q_1024.shape == (m, 1024)
    name, grid, _, kw = launches[-1]
    assert name == "_situ_fp8_per_token_kernel"
    assert grid == (m,)
    assert kw["N"] == 1024 and kw["BLOCK"] == 1024 and kw["SINGLE_PASS"] is True and kw["num_warps"] == 4


def test_w8c_target_logits_modes_and_dspark_skip_tanh(
    monkeypatch: pytest.MonkeyPatch,
):
    from funding_entity_extractor.sm90 import logits_dspark

    assert not hasattr(logits_dspark, "_patch_dspark_speculator_fused_markov")
    with pytest.raises(AttributeError):
        getattr(logits_dspark, "fused_markov_gemm_add_argmax")

    fake_torch = _make_fake_torch_module()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 1. Target logits modes: fp32_softcap (default), fp32_nosoftcap, bf16_nosoftcap.
    bf16_sc_calls: list[tuple[Any, float, int | None]] = []
    fp32_sc_calls: list[tuple[Any, float]] = []

    class _BaseLP:
        def __init__(self, vocab_size: int, org_vocab_size: int | None = None, soft_cap: float | None = None) -> None:
            self.vocab_size = vocab_size
            self.org_vocab_size = org_vocab_size
            self.soft_cap = soft_cap
            self.head_dtype = "float32"

        def forward(self, lm_head: Any, hidden_states: _MiniTensor) -> _MiniTensor:
            return hidden_states

    class _Inkling2LP(_BaseLP):
        pass

    model_mod = types.ModuleType("vllm.models.inkling2.nvidia.model")
    model_mod.Inkling2LogitsProcessor = _Inkling2LP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.model", model_mod)

    def _spy_bf16_sc(x: _MiniTensor, cap: float, valid_cols: int | None = None) -> _MiniTensor:
        bf16_sc_calls.append((x, cap, valid_cols))
        return x.to("float32")

    def _spy_fp32_sc(x: _MiniTensor, cap: float, valid_cols: int | None = None) -> _MiniTensor:
        fp32_sc_calls.append((x, cap))
        return x

    assert logits_dspark.apply_fast_logit_softcap(
        softcap_fn=_spy_fp32_sc,
        bf16_softcap_fn=_spy_bf16_sc,
    ) is True

    lp = _Inkling2LP(64, org_vocab_size=58, soft_cap=30.0)
    x_bf16 = _MiniTensor([1.5] * 64, (1, 64), "bfloat16")

    monkeypatch.delenv("INKLING_SM90_TARGET_LOGITS_MODE", raising=False)
    out_default = lp.forward(None, x_bf16)
    assert out_default.dtype == "float32" and len(bf16_sc_calls) == 1

    monkeypatch.setenv("INKLING_SM90_TARGET_LOGITS_MODE", "fp32_nosoftcap")
    out_fp32_ns = lp.forward(None, x_bf16)
    assert out_fp32_ns.dtype == "float32" and len(bf16_sc_calls) == 1 and len(fp32_sc_calls) == 0

    monkeypatch.setenv("INKLING_SM90_TARGET_LOGITS_MODE", "bf16_nosoftcap")
    out_bf16_ns = lp.forward(None, x_bf16)
    assert out_bf16_ns is x_bf16 and out_bf16_ns.dtype == "bfloat16"
    assert len(bf16_sc_calls) == 1 and len(fp32_sc_calls) == 0

    # 2. DSpark markov_argmax INKLING_SM90_SKIP_DSPARK_TANH=1 passes softcap=None.
    tp_state = {"world_size": 1}
    argmax_calls: list[tuple[Any, Any, float | None, int]] = []

    class _FakeDSparkModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(
                vocab_size=58,
                markov_rank=16,
                final_logit_softcapping=30.0,
            )

        def markov_argmax(self, base_logits: Any, bias: Any) -> str:
            return "orig_argmax"

    dspark_mod = types.ModuleType("vllm.models.inkling2.nvidia.dspark")
    dspark_mod.Inkling2DSparkModel = _FakeDSparkModel  # type: ignore[attr-defined]
    dspark_mod.get_tensor_model_parallel_world_size = lambda: tp_state["world_size"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.nvidia.dspark", dspark_mod)

    def _spy_argmax(base: Any, bias: Any, sc: float | None, vocab_size: int) -> str:
        argmax_calls.append((base, bias, sc, vocab_size))
        return "fused_argmax"

    monkeypatch.setenv("INKLING_SM90_SKIP_DSPARK_TANH", "1")
    assert logits_dspark.apply_fuse_dspark_markov_argmax(fused_argmax_fn=_spy_argmax) is True
    assert logits_dspark.apply_fuse_dspark_markov_argmax(fused_argmax_fn=_spy_argmax) is False

    dm = _FakeDSparkModel()
    t_b = _MiniTensor([0.1] * (4 * 64), (4, 64), "bfloat16")
    assert dm.markov_argmax(t_b, t_b) == "fused_argmax"
    assert argmax_calls[-1][2] is None and argmax_calls[-1][3] == 58

    monkeypatch.delenv("INKLING_SM90_SKIP_DSPARK_TANH", raising=False)
    assert dm.markov_argmax(t_b, t_b) == "fused_argmax"
    assert argmax_calls[-1][2] == 30.0 and argmax_calls[-1][3] == 58


def test_w8c_ct1_proportional_pass1_and_offline_window_stats(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from funding_entity_extractor.backends.vllm_offline import (
        OfflineVllmBackend,
        _ct1_fast_pass_max_tokens,
    )
    from funding_entity_extractor.models import EncodedRequest, TokenPrompt
    from funding_entity_extractor.planner import WindowBatch
    from funding_entity_extractor.profiles import get_profile

    def _req(uid: int, plen: int, max_tokens: int = 1536, temp: float = 0.0) -> EncodedRequest:
        toks = (uid + 1,) + (7,) * max(0, plen - 1)
        return EncodedRequest(
            unique_idx=uid,
            statement=f"s-{uid}",
            prompt=TokenPrompt(token_ids=toks, stop_token_ids=(200010, 200006)),
            prompt_token_count=len(toks),
            max_tokens=max_tokens,
            temperature=temp,
            is_long_context=False,
        )

    # Default on (unset): proportional body = max(8, prompt_len - 64) -> 80/128/224/352/512.
    monkeypatch.delenv("INKLING_CT1_PROPORTIONAL_PASS1", raising=False)
    assert _ct1_fast_pass_max_tokens(_req(0, 64)) == 80    # body=8 <= 24
    assert _ct1_fast_pass_max_tokens(_req(1, 88)) == 80    # body=24 <= 24
    assert _ct1_fast_pass_max_tokens(_req(2, 89)) == 128   # body=25 <= 48
    assert _ct1_fast_pass_max_tokens(_req(3, 112)) == 128  # body=48 <= 48
    assert _ct1_fast_pass_max_tokens(_req(4, 113)) == 224  # body=49 <= 96
    assert _ct1_fast_pass_max_tokens(_req(5, 160)) == 224  # body=96 <= 96
    assert _ct1_fast_pass_max_tokens(_req(6, 161)) == 352  # body=97 <= 192
    assert _ct1_fast_pass_max_tokens(_req(7, 256)) == 352  # body=192 <= 192
    assert _ct1_fast_pass_max_tokens(_req(8, 257)) == 512  # body=193 > 192
    assert _ct1_fast_pass_max_tokens(_req(9, 80, max_tokens=64)) == 64
    assert _ct1_fast_pass_max_tokens(_req(10, 80, max_tokens=1536, temp=0.3)) == 1536

    # Explicit opt-out restores legacy 128/256/512.
    monkeypatch.setenv("INKLING_CT1_PROPORTIONAL_PASS1", "0")
    assert _ct1_fast_pass_max_tokens(_req(0, 80)) == 128
    assert _ct1_fast_pass_max_tokens(_req(1, 200)) == 128
    assert _ct1_fast_pass_max_tokens(_req(2, 300)) == 256
    assert _ct1_fast_pass_max_tokens(_req(3, 600)) == 512
    monkeypatch.delenv("INKLING_CT1_PROPORTIONAL_PASS1", raising=False)

    # OfflineVllmBackend records _last_window_stats and _total_window_stats.
    model_dir = tmp_path / "ct1_m"
    model_dir.mkdir()
    (model_dir / "wire_codec.json").write_text('{"wire_codec": "ct1"}\n', encoding="utf-8")

    class _FakeTP:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSP:
        def __init__(self, **kw: Any) -> None:
            self.max_tokens = kw["max_tokens"]
            self.temperature = kw["temperature"]

    class _FakeLLM:
        def __init__(self, **kw: Any) -> None:
            pass

        def generate(self, prompts: list[Any], sp: Any, use_tqdm: bool = False) -> list[Any]:
            sps = sp if isinstance(sp, list) else [sp] * len(prompts)
            outs = []
            for p, s in zip(prompts, sps, strict=True):
                uid = p.prompt_token_ids[0] - 1
                if uid == 1 and s.max_tokens <= 80:
                    text, fr = '[["NSF","1"],["NIH","R01', "length"
                else:
                    text, fr = '[["NSF","1"],["NIH","R01-9"]]', "stop"
                outs.append(
                    types.SimpleNamespace(
                        prompt_token_ids=p.prompt_token_ids,
                        outputs=[types.SimpleNamespace(text=text, token_ids=[1] * 20, finish_reason=fr)],
                    )
                )
            return outs

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1"  # type: ignore[attr-defined]
    vllm_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    vllm_mod.SamplingParams = _FakeSP  # type: ignore[attr-defined]
    vllm_inputs = types.ModuleType("vllm.inputs")
    vllm_inputs.TokensPrompt = _FakeTP  # type: ignore[attr-defined]
    reg_mod = types.ModuleType("vllm.model_executor.models.registry")
    reg_mod.ModelRegistry = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_supported_archs=lambda: ["Inkling2LoopForConditionalGeneration"]
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.inputs", vllm_inputs)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", reg_mod)

    prof = get_profile("inkling-2-mini")
    batch = WindowBatch(0, (_req(0, 80), _req(1, 80)))
    with OfflineVllmBackend(profile=prof, model_path_or_repo=str(model_dir)) as backend:
        wins = list(backend.generate_windows([batch]))
        stats = dict(backend._last_window_stats)
        tot = dict(backend._total_window_stats)

    assert len(wins) == 1
    assert stats["n_requests"] == 2
    assert stats["n_length_pass1"] == 1
    assert stats["n_rescue"] == 1
    assert stats["pass1_ms"] >= 0.0 and stats["rescue_ms"] >= 0.0
    assert tot["n_windows"] == 1 and tot["n_rescue"] == 1

