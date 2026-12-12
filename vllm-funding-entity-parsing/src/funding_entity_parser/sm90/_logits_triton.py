"""Triton kernels for 1-pass target logit softcap and fused DSpark Markov argmax."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _fast_tanh(x):
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    signed = tl.where(x >= 0.0, t, -t)
    return tl.where(x == x, signed, x)


@triton.jit
def _inplace_fp32_softcap_kernel(
    Logits,
    stride_row,
    N,
    softcap,
    inv_softcap,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    ptrs = Logits + row * stride_row + cols
    x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    y = _fast_tanh(x * inv_softcap) * softcap
    tl.store(ptrs, y.to(Logits.dtype.element_ty), mask=mask)


def inplace_fp32_softcap_(
    logits: torch.Tensor,
    softcap: float,
    valid_cols: int | None = None,
) -> torch.Tensor:
    """Apply `softcap * tanh(x / softcap)` in-place in a single HBM pass.

    Supports row-strided 2D slices (such as `logits[:, :org_vocab_size]`) without
    requiring a contiguous copy. When `valid_cols` is provided and smaller than
    the last dimension, only columns `[0, valid_cols)` are modified.
    """
    sc = float(softcap)
    if sc <= 0.0 or logits.numel() == 0:
        return logits
    inv_sc = 1.0 / sc
    if logits.ndim == 2 and logits.stride(1) == 1:
        rows, n = logits.shape
        eff_n = n if valid_cols is None else max(0, min(n, int(valid_cols)))
        if rows == 0 or eff_n == 0:
            return logits
        block = 2048
        _inplace_fp32_softcap_kernel[(rows, triton.cdiv(eff_n, block))](
            logits,
            logits.stride(0),
            eff_n,
            sc,
            inv_sc,
            BLOCK=block,
            num_warps=8,
        )
        return logits
    if logits.ndim == 1 and logits.stride(0) == 1:
        n = logits.shape[0]
        eff_n = n if valid_cols is None else max(0, min(n, int(valid_cols)))
        if eff_n == 0:
            return logits
        block = 2048
        _inplace_fp32_softcap_kernel[(1, triton.cdiv(eff_n, block))](
            logits,
            n,
            eff_n,
            sc,
            inv_sc,
            BLOCK=block,
            num_warps=8,
        )
        return logits
    if logits.ndim > 2 and logits.is_contiguous():
        view2d = logits.view(-1, logits.shape[-1])
        rows, n = view2d.shape
        eff_n = n if valid_cols is None else max(0, min(n, int(valid_cols)))
        if rows > 0 and eff_n > 0:
            block = 2048
            _inplace_fp32_softcap_kernel[(rows, triton.cdiv(eff_n, block))](
                view2d,
                view2d.stride(0),
                eff_n,
                sc,
                inv_sc,
                BLOCK=block,
                num_warps=8,
            )
        return logits
    n = logits.shape[-1]
    eff_n = n if valid_cols is None else max(0, min(n, int(valid_cols)))
    if eff_n == 0:
        return logits
    target = logits if eff_n == n else logits[..., :eff_n]
    target.div_(sc)
    torch.tanh(target, out=target)
    target.mul_(sc)
    return logits


@triton.jit
def _bf16_to_fp32_softcap_kernel(
    In,
    Out,
    stride_in_row,
    stride_out_row,
    N,
    valid_cols,
    softcap,
    inv_softcap,
    HAS_TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    in_ptrs = In + row * stride_in_row + cols
    out_ptrs = Out + row * stride_out_row + cols
    x = tl.load(in_ptrs, mask=mask, other=0.0).to(tl.float32)
    y = _fast_tanh(x * inv_softcap) * softcap
    if HAS_TAIL:
        y = tl.where(cols < valid_cols, y, x)
    tl.store(out_ptrs, y, mask=mask)


def bf16_to_fp32_softcap(
    x_bf16: torch.Tensor,
    cap: float,
    valid_cols: int | None = None,
) -> torch.Tensor:
    """Fuse BF16->FP32 cast and `cap * tanh(x / cap)` into one streaming HBM pass.

    Tail columns `[valid_cols, N)` (when `valid_cols < N`) are cast to FP32 unchanged
    to match `inplace_fp32_softcap_` column parity exactly.
    """
    out = torch.empty(x_bf16.shape, dtype=torch.float32, device=x_bf16.device)
    if x_bf16.numel() == 0:
        return out
    sc = float(cap)
    if sc <= 0.0:
        out.copy_(x_bf16)
        return out
    inv_sc = 1.0 / sc
    if x_bf16.ndim == 2 and x_bf16.stride(1) == 1:
        rows, n = x_bf16.shape
        if rows == 0 or n == 0:
            return out
        vc = n if valid_cols is None else max(0, min(n, int(valid_cols)))
        block = 2048
        _bf16_to_fp32_softcap_kernel[(rows, triton.cdiv(n, block))](
            x_bf16,
            out,
            x_bf16.stride(0),
            out.stride(0),
            n,
            vc,
            sc,
            inv_sc,
            HAS_TAIL=vc < n,
            BLOCK=block,
            num_warps=8,
        )
        return out
    if x_bf16.ndim == 1 and x_bf16.stride(0) == 1:
        n = x_bf16.shape[0]
        vc = n if valid_cols is None else max(0, min(n, int(valid_cols)))
        block = 2048
        _bf16_to_fp32_softcap_kernel[(1, triton.cdiv(n, block))](
            x_bf16,
            out,
            n,
            n,
            n,
            vc,
            sc,
            inv_sc,
            HAS_TAIL=vc < n,
            BLOCK=block,
            num_warps=8,
        )
        return out
    if x_bf16.ndim > 2 and x_bf16.is_contiguous():
        in2d = x_bf16.view(-1, x_bf16.shape[-1])
        out2d = out.view(-1, out.shape[-1])
        rows, n = in2d.shape
        if rows > 0 and n > 0:
            vc = n if valid_cols is None else max(0, min(n, int(valid_cols)))
            block = 2048
            _bf16_to_fp32_softcap_kernel[(rows, triton.cdiv(n, block))](
                in2d,
                out2d,
                in2d.stride(0),
                out2d.stride(0),
                n,
                vc,
                sc,
                inv_sc,
                HAS_TAIL=vc < n,
                BLOCK=block,
                num_warps=8,
            )
        return out
    out.copy_(x_bf16)
    n = out.shape[-1]
    vc = n if valid_cols is None else max(0, min(n, int(valid_cols)))
    if vc > 0:
        target = out if vc == n else out[..., :vc]
        target.div_(sc)
        torch.tanh(target, out=target)
        target.mul_(sc)
    return out


@triton.jit
def _fused_add_softcap_argmax_stage1_kernel(
    BaseLogits,
    Bias,
    Bias1D,
    ChunkVals,
    ChunkIdxs,
    stride_base,
    stride_bias,
    num_chunks,
    vocab_size,
    softcap,
    inv_softcap,
    APPLY_SOFTCAP: tl.constexpr,
    HAS_BIAS_1D: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk_id = tl.program_id(1)
    chunk_start = chunk_id * BLOCK_V
    cols = chunk_start + tl.arange(0, BLOCK_V)
    mask = cols < vocab_size
    a = tl.load(BaseLogits + row * stride_base + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    b = tl.load(Bias + row * stride_bias + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS_1D:
        b1 = tl.load(Bias1D + cols, mask=mask, other=0.0).to(tl.float32)
        b = (b + b1).to(tl.bfloat16).to(tl.float32)
    x = (a + b).to(tl.bfloat16).to(tl.float32)
    if APPLY_SOFTCAP:
        val = (_fast_tanh(x * inv_softcap) * softcap).to(tl.bfloat16).to(tl.float32)
    else:
        val = x
    # Match greedy_argmax: NaN and out-of-bounds slots map to -inf; ties pick lowest index.
    val = tl.where(mask & (val == val), val, float("-inf"))
    max_val = tl.max(val, axis=0)
    local_idx = tl.argmax(val, axis=0, tie_break_left=True).to(tl.int32)
    out_off = row * num_chunks + chunk_id
    tl.store(ChunkVals + out_off, max_val)
    tl.store(ChunkIdxs + out_off, chunk_start + local_idx)


@triton.jit
def _fused_add_softcap_argmax_stage2_kernel(
    ChunkVals,
    ChunkIdxs,
    Out,
    num_chunks,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    mask = c < num_chunks
    vals = tl.load(ChunkVals + row * num_chunks + c, mask=mask, other=float("-inf"))
    best_chunk = tl.argmax(vals, axis=0, tie_break_left=True).to(tl.int32)
    best_idx = tl.load(ChunkIdxs + row * num_chunks + best_chunk).to(tl.int64)
    tl.store(Out + row, best_idx)


def fused_add_softcap_argmax(
    base_logits: torch.Tensor,
    bias: torch.Tensor,
    softcap: float | None,
    vocab_size: int,
    *,
    bias_1d: torch.Tensor | None = None,
    skip_monotonic_softcap: bool = False,
) -> torch.Tensor:
    """2-stage CUDA-graph-safe fused `greedy_argmax(add_softcap(base, bias + bias_1d)[:, :vocab_size])`.

    Eliminates materializing `[B, 201024]` BF16 logits in HBM (and an extra bias-add
    pass when `bias_1d` is supplied) while matching stock FP32 `tl.exp` tanh and BF16
    rounding, NaN-as--inf handling, and lowest-index tie-breaking. Set
    `skip_monotonic_softcap=True` to omit `tanh` when saturation tie-breaking is unneeded.
    """
    rows, padded_vocab = base_logits.shape
    assert bias.shape == base_logits.shape
    assert base_logits.stride(1) == 1 and bias.stride(1) == 1
    assert 0 < vocab_size <= padded_vocab
    has_bias_1d = bias_1d is not None
    if bias_1d is not None:
        assert bias_1d.ndim == 1
        assert bias_1d.shape[0] >= vocab_size
        assert bias_1d.stride(0) == 1
    out = torch.empty((rows,), dtype=torch.int64, device=base_logits.device)
    if rows == 0:
        return out
    block_v = 4096
    num_chunks = triton.cdiv(vocab_size, block_v)
    chunk_vals = torch.empty((rows, num_chunks), dtype=torch.float32, device=base_logits.device)
    chunk_idxs = torch.empty((rows, num_chunks), dtype=torch.int32, device=base_logits.device)
    apply_softcap = (
        not skip_monotonic_softcap and softcap is not None and float(softcap) > 0.0
    )
    sc = float(softcap) if apply_softcap else 1.0
    inv_sc = (1.0 / sc) if apply_softcap else 1.0
    _fused_add_softcap_argmax_stage1_kernel[(rows, num_chunks)](
        base_logits,
        bias,
        bias_1d if has_bias_1d else bias,
        chunk_vals,
        chunk_idxs,
        base_logits.stride(0),
        bias.stride(0),
        num_chunks,
        vocab_size,
        sc,
        inv_sc,
        APPLY_SOFTCAP=apply_softcap,
        HAS_BIAS_1D=has_bias_1d,
        BLOCK_V=block_v,
        num_warps=8,
    )
    block_c = max(64, triton.next_power_of_2(num_chunks))
    _fused_add_softcap_argmax_stage2_kernel[(rows,)](
        chunk_vals,
        chunk_idxs,
        out,
        num_chunks,
        BLOCK_C=block_c,
        num_warps=1 if block_c <= 128 else 4,
    )
    return out


__all__ = [
    "_bf16_to_fp32_softcap_kernel",
    "_fast_tanh",
    "_fused_add_softcap_argmax_stage1_kernel",
    "_fused_add_softcap_argmax_stage2_kernel",
    "_inplace_fp32_softcap_kernel",
    "bf16_to_fp32_softcap",
    "fused_add_softcap_argmax",
    "inplace_fp32_softcap_",
]
