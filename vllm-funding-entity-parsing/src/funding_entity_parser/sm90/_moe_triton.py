"""Triton kernels for SM90 fused _situ FP8 quantization, per-token FP8 quant, and -1-masked top-k pruning."""

import torch

from vllm.models.inkling2.nvidia.ops.activation import _sigmoid_approx, _softcap
from vllm.models.inkling2.nvidia.ops.linear import k_group_partials
from vllm.models.inkling2.nvidia.ops.moe import (
    _load_bias,
    _local_experts,
    _select_experts,
)
from vllm.triton_utils import tl, triton

_FP8_E4M3_MAX = 448.0
_SCALE_EPS = 1e-12
_SINGLE_PASS_MAX_COLS = 4096


@triton.jit
def _per_token_fp8_quant_kernel(
    X,
    OutQ,
    OutScale,
    stride_x,
    stride_q,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    INVERT_SCALE: tl.constexpr,
):
    """1-CTA-per-row dynamic per-token symmetric E4M3 quantization."""
    row = tl.program_id(0).to(tl.int64)
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        mask = cols < K
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x, 0.0)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
        scale = amax * (1.0 / 448.0)
        q = tl.clamp(x / scale, -448.0, 448.0).to(OutQ.dtype.element_ty)
        stored_scale = (1.0 / scale) if INVERT_SCALE else scale
        tl.store(OutScale + row, stored_scale)
        tl.store(OutQ + row * stride_q + cols, q, mask=mask)
    else:
        amax = tl.zeros((), dtype=tl.float32) + 1e-12
        for start in range(0, K, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < K
            x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.where(mask, x, 0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
        scale = amax * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        stored_scale = inv_scale if INVERT_SCALE else scale
        tl.store(OutScale + row, stored_scale)
        for start in range(0, K, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < K
            x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_scale, -448.0, 448.0).to(OutQ.dtype.element_ty)
            tl.store(OutQ + row * stride_q + cols, q, mask=mask)


def per_token_fp8_quant(
    x: torch.Tensor,
    *,
    scale_ndim: int = 2,
    invert_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[M, K]` activations to `float8_e4m3fn` + `float32` per-token scale."""
    assert x.ndim == 2
    rows, k = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    out_q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale_shape = (rows, 1) if scale_ndim == 2 else (rows,)
    out_scale = torch.empty(scale_shape, dtype=torch.float32, device=x.device)
    if rows == 0 or k == 0:
        if rows > 0:
            out_scale.fill_(1.0)
        return out_q, out_scale
    single_pass = k <= _SINGLE_PASS_MAX_COLS
    block = max(128, triton.next_power_of_2(k)) if single_pass else 2048
    num_warps = 4 if block <= 1024 else 8
    _per_token_fp8_quant_kernel[(rows,)](
        x,
        out_q,
        out_scale,
        x.stride(0),
        out_q.stride(0),
        K=k,
        BLOCK=block,
        SINGLE_PASS=single_pass,
        INVERT_SCALE=invert_scale,
        num_warps=num_warps,
    )
    return out_q, out_scale


@triton.jit
def _situ_fp8_per_token_kernel(
    GateUp,
    Weights,
    Src2Dst,
    OutQ,
    OutScale,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    INVERT_SCALE: tl.constexpr,
):
    """Fused 1-CTA-per-row exact Inkling2 `_situ` activation + dynamic per-token FP8 quantization.

    Reads interleaved `(gate, up)` BF16 pairs as `uint32` words and computes
    `(((_softcap(gate, GATE_CAP) * _sigmoid_approx(gate)) * _softcap(up, UP_CAP)) * gamma)`
    rounded through BF16, then quantizes the full row to E4M3 in registers.
    """
    row = tl.program_id(0).to(tl.int64)
    if tl.load(Src2Dst + row) < 0:
        tl.store(OutScale + row, tl.zeros((), dtype=tl.float32) + 1.0)
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            tl.store(
                OutQ + row * N + cols,
                tl.zeros((BLOCK,), dtype=tl.float32).to(OutQ.dtype.element_ty),
                mask=cols < N,
            )
        return
    gamma = tl.load(Weights + row)
    pairs_ptr = GateUp.to(tl.pointer_type(tl.uint32)) + row * N
    if SINGLE_PASS:
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        pairs = tl.load(pairs_ptr + cols, mask=mask, other=0)
        gate = (pairs << 16).to(tl.float32, bitcast=True)
        up = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
        sigmoid = _sigmoid_approx(gate)
        gate_sc = _softcap(gate, GATE_CAP)
        up_sc = _softcap(up, UP_CAP)
        val = (((gate_sc * sigmoid) * up_sc) * gamma).to(tl.bfloat16).to(tl.float32)
        val = tl.where(mask, val, 0.0)
        amax = tl.maximum(tl.max(tl.abs(val), axis=0), 1e-12)
        scale = amax * (1.0 / 448.0)
        q = tl.clamp(val / scale, -448.0, 448.0).to(OutQ.dtype.element_ty)
        stored_scale = (1.0 / scale) if INVERT_SCALE else scale
        tl.store(OutScale + row, stored_scale)
        tl.store(OutQ + row * N + cols, q, mask=mask)
    else:
        amax = tl.zeros((), dtype=tl.float32) + 1e-12
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < N
            pairs = tl.load(pairs_ptr + cols, mask=mask, other=0)
            gate = (pairs << 16).to(tl.float32, bitcast=True)
            up = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
            sigmoid = _sigmoid_approx(gate)
            gate_sc = _softcap(gate, GATE_CAP)
            up_sc = _softcap(up, UP_CAP)
            val = (((gate_sc * sigmoid) * up_sc) * gamma).to(tl.bfloat16).to(tl.float32)
            val = tl.where(mask, val, 0.0)
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = amax * (1.0 / 448.0)
        inv_scale = 1.0 / scale
        stored_scale = inv_scale if INVERT_SCALE else scale
        tl.store(OutScale + row, stored_scale)
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < N
            pairs = tl.load(pairs_ptr + cols, mask=mask, other=0)
            gate = (pairs << 16).to(tl.float32, bitcast=True)
            up = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
            sigmoid = _sigmoid_approx(gate)
            gate_sc = _softcap(gate, GATE_CAP)
            up_sc = _softcap(up, UP_CAP)
            val = (((gate_sc * sigmoid) * up_sc) * gamma).to(tl.bfloat16).to(tl.float32)
            q = tl.clamp(val * inv_scale, -448.0, 448.0).to(OutQ.dtype.element_ty)
            tl.store(OutQ + row * N + cols, q, mask=mask)


@triton.jit
def _situ_fp8_head_tail_kernel(
    GateUp,
    Weights,
    Src2Dst,
    OutQ,
    OutScale,
    N: tl.constexpr,
    HEAD: tl.constexpr,
    TAIL: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    INVERT_SCALE: tl.constexpr,
):
    """Fused 1-CTA-per-row unmasked HEAD+TAIL Inkling2 `_situ` + dynamic per-token FP8 quant.

    Handles exact two-power-of-two widths `N = HEAD + TAIL` (e.g. Inkling 2 Mini's
    `1152 = 1024 + 128`) without masked-out padding columns or double-width CTAs.
    """
    row = tl.program_id(0).to(tl.int64)
    if tl.load(Src2Dst + row) < 0:
        tl.store(OutScale + row, tl.zeros((), dtype=tl.float32) + 1.0)
        tl.store(
            OutQ + row * N + tl.arange(0, HEAD),
            tl.zeros((HEAD,), dtype=tl.float32).to(OutQ.dtype.element_ty),
        )
        tl.store(
            OutQ + row * N + HEAD + tl.arange(0, TAIL),
            tl.zeros((TAIL,), dtype=tl.float32).to(OutQ.dtype.element_ty),
        )
        return
    gamma = tl.load(Weights + row)
    pairs_ptr = GateUp.to(tl.pointer_type(tl.uint32)) + row * N

    cols_h = tl.arange(0, HEAD)
    pairs_h = tl.load(pairs_ptr + cols_h)
    gate_h = (pairs_h << 16).to(tl.float32, bitcast=True)
    up_h = (pairs_h & 0xFFFF0000).to(tl.float32, bitcast=True)
    val_h = (
        (((_softcap(gate_h, GATE_CAP) * _sigmoid_approx(gate_h)) * _softcap(up_h, UP_CAP)) * gamma)
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    cols_t = HEAD + tl.arange(0, TAIL)
    pairs_t = tl.load(pairs_ptr + cols_t)
    gate_t = (pairs_t << 16).to(tl.float32, bitcast=True)
    up_t = (pairs_t & 0xFFFF0000).to(tl.float32, bitcast=True)
    val_t = (
        (((_softcap(gate_t, GATE_CAP) * _sigmoid_approx(gate_t)) * _softcap(up_t, UP_CAP)) * gamma)
        .to(tl.bfloat16)
        .to(tl.float32)
    )

    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(val_h), axis=0), tl.max(tl.abs(val_t), axis=0)),
        1e-12,
    )
    scale = amax * (1.0 / 448.0)
    inv_scale = 1.0 / scale
    stored_scale = inv_scale if INVERT_SCALE else scale
    tl.store(OutScale + row, stored_scale)

    q_h = tl.clamp(val_h * inv_scale, -448.0, 448.0).to(OutQ.dtype.element_ty)
    q_t = tl.clamp(val_t * inv_scale, -448.0, 448.0).to(OutQ.dtype.element_ty)
    out_row = OutQ + row * N
    tl.store(out_row + cols_h, q_h)
    tl.store(out_row + cols_t, q_t)


def situ_quantize_fp8_per_token(
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    src2dst: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    scale_is_2d: bool = True,
    invert_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Inkling2 `_situ` and per-token E4M3 quantization in one pass per row.

    Dispatches an unmasked `HEAD + TAIL` fast-path for exact two-power-of-two widths
    such as Inkling 2 Mini's `N = 1152 = 1024 + 128` (`num_warps = 4`), single-block
    masked CTAs for other `N <= 4096` (such as `N = 896` with `BLOCK = 1024`), and a
    2-pass loop only when `N > 4096`.
    """
    assert gate_up.ndim == 2 and gate_up.shape[1] % 2 == 0
    if not gate_up.is_contiguous():
        gate_up = gate_up.contiguous()
    rows, n = gate_up.shape[0], gate_up.shape[1] // 2
    out_q = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=gate_up.device)
    scale_shape = (rows, 1) if scale_is_2d else (rows,)
    out_scale = torch.empty(scale_shape, dtype=torch.float32, device=gate_up.device)
    if rows == 0 or n == 0:
        if rows > 0:
            out_scale.fill_(1.0)
        return out_q, out_scale
    if 128 < n <= _SINGLE_PASS_MAX_COLS:
        head = 1 << (n.bit_length() - 1)
        tail = n - head
        if tail >= 32 and (tail & (tail - 1)) == 0:
            num_warps = 4 if head <= 1024 else 8
            _situ_fp8_head_tail_kernel[(rows,)](
                gate_up,
                weights,
                src2dst,
                out_q,
                out_scale,
                N=n,
                HEAD=head,
                TAIL=tail,
                GATE_CAP=float(gate_cap),
                UP_CAP=float(up_cap),
                INVERT_SCALE=invert_scale,
                num_warps=num_warps,
            )
            return out_q, out_scale
    single_pass = n <= _SINGLE_PASS_MAX_COLS
    block = max(128, triton.next_power_of_2(n)) if single_pass else 1024
    num_warps = 4 if block <= 1024 else 8
    _situ_fp8_per_token_kernel[(rows,)](
        gate_up,
        weights,
        src2dst,
        out_q,
        out_scale,
        N=n,
        BLOCK=block,
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        SINGLE_PASS=single_pass,
        INVERT_SCALE=invert_scale,
        num_warps=num_warps,
    )
    return out_q, out_scale


@triton.jit
def _select_pruned_kernel(
    Partials,
    Bias,
    ExpertBounds,
    IsPadding,
    Ids,
    Weights,
    Src2Dst,
    T,
    route_scale,
    k_keep,
    mass_thresh,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    GROUPS: tl.constexpr,
    TOPK: tl.constexpr,
    SORT: tl.constexpr,
    HAS_MASS_THRESH: tl.constexpr,
):
    """Power-of-2 `TOPK` router that masks pruned slots with `local = -1`, `src2dst = -1`, `w = 0.0`."""
    token = tl.program_id(0) + tl.arange(0, 1)
    bias = _load_bias(Bias, E, E_POW2)
    ids, weights = _select_experts(
        Partials, bias, token, T, route_scale, E, E_POW2, GROUPS, TOPK, SORT
    )
    padding = None
    if IsPadding is not None:
        padding = tl.load(IsPadding + token)

    slots = tl.arange(0, TOPK)[None, :]
    keep = slots < k_keep
    if HAS_MASS_THRESH:
        norm_w = weights * (1.0 / route_scale)
        cum_before = tl.cumsum(norm_w, axis=1) - norm_w
        keep = keep & ((slots == 0) | (cum_before < mass_thresh))

    kept_w = tl.where(keep, weights, 0.0)
    w_sum = tl.maximum(tl.sum(kept_w, axis=1)[:, None], 1e-12)
    renorm_w = kept_w * (route_scale / w_sum)

    local = _local_experts(
        ids, tl.load(ExpertBounds), tl.load(ExpertBounds + 1), padding
    )
    local = tl.where(keep, local, -1)
    final_w = tl.where(keep, renorm_w, 0.0)

    rows = token[:, None] * TOPK + slots
    tl.store(Ids + rows, local)
    tl.store(Weights + rows, final_w)
    tl.store(Src2Dst + rows, tl.where(local >= 0, rows, -1))


def select_experts_pruned(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    expert_bounds: torch.Tensor,
    *,
    k_keep: int,
    mass_thresh: float | None = None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run power-of-2 `topk` routing with `-1`-masked slot pruning and `route_scale` renormalization."""
    assert topk > 0 and (topk & (topk - 1) == 0), f"topk must be power of 2, got {topk}"
    eff_k_keep = max(1, min(int(k_keep), topk))
    tokens = x.shape[0]
    experts = gate_weight.shape[0]
    ids = torch.empty((tokens, topk), dtype=torch.int32, device=x.device)
    weights = torch.empty(tokens * topk, dtype=torch.float32, device=x.device)
    src2dst = torch.empty(tokens * topk, dtype=torch.int32, device=x.device)
    if tokens == 0:
        return ids, weights, src2dst
    partials = k_group_partials(x, gate_weight)
    has_mass = mass_thresh is not None
    eff_mass = float(mass_thresh) if has_mass else 1.0
    _select_pruned_kernel[(tokens,)](
        partials,
        bias,
        expert_bounds,
        is_padding,
        ids,
        weights,
        src2dst,
        tokens,
        float(route_scale),
        eff_k_keep,
        eff_mass,
        E=experts,
        E_POW2=triton.next_power_of_2(experts),
        GROUPS=partials.shape[0],
        TOPK=topk,
        SORT=tokens <= 128,
        HAS_MASS_THRESH=has_mass,
        num_warps=4 if tokens <= 256 else 1,
    )
    return ids, weights, src2dst


__all__ = [
    "_per_token_fp8_quant_kernel",
    "_select_pruned_kernel",
    "_situ_fp8_head_tail_kernel",
    "_situ_fp8_per_token_kernel",
    "per_token_fp8_quant",
    "select_experts_pruned",
    "situ_quantize_fp8_per_token",
]
