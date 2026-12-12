"""Triton kernels for SM90 compact attention prologue and on-the-fly relative bias."""

import torch

from vllm.models.inkling2.nvidia.ops.attention import (
    _VERIFY_BLOCK_M,
    _rel_decode_combine_kernel,
)
from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
    MODE_GATED,
    MODE_OUT_LSE,
    MODE_PARTIAL,
    _block_m,
    _load_fp8_kv,
    _sigmoid,
)
from vllm.models.inkling2.nvidia.ops.norm import _l2_clip
from vllm.models.inkling2.nvidia.ops.sconv import (
    _kv_conv_tile,
    _prologue_block_t,
    _prologue_qr_tokens,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _qr_clip_only_tokens(
    t0,
    num_t: tl.constexpr,
    chunk,
    T,
    Q,
    R,
    QScale,
    RScale,
    Tau,
    QOut,
    ROut,
    stride_q,
    stride_r,
    q_threshold,
    r_threshold,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per-head L2 clipping of `q * q_scale` (`chunk < 0`) or `r * r_scale` (`chunk >= 0`).

    Writes compact `[T, H, D_REL]` clipped `r` directly instead of materializing
    the `[T + 128, H, E + 256]` sheared relative-logit matrix in HBM.
    """
    heads = tl.arange(0, BLOCK_H)[:, None]
    h_mask = heads < H
    q_cols = tl.arange(0, D)[None, :]
    r_cols = tl.arange(0, D_REL)[None, :]
    for i in tl.static_range(num_t):
        t = (t0 + i).to(tl.int64)
        if t < T and chunk < 0:
            tau = tl.load(Tau + t) if HAS_TAU else 1.0
            q = _l2_clip(
                Q + t * stride_q,
                QScale,
                heads,
                q_cols,
                h_mask,
                q_threshold,
                eps,
                tau,
                HAS_TAU,
            )
            tl.store(QOut + t * H * D + heads * D + q_cols, q, h_mask)
        elif t < T:
            tau = tl.load(Tau + t) if HAS_TAU else 1.0
            r = _l2_clip(
                R + t * stride_r,
                RScale,
                heads,
                r_cols,
                h_mask,
                r_threshold,
                eps,
                tau,
                HAS_TAU,
            )
            tl.store(ROut + t * H * D_REL + heads * D_REL + r_cols, r, h_mask)


@triton.jit(do_not_specialize_on_alignment=["T"])
def _attn_prologue_compact_r_kernel(
    k_ptr,
    v_ptr,
    wk_ptr,
    wv_ptr,
    dk_ptr,
    dv_ptr,
    cache_ptr,
    key_cache_ptr,
    value_cache_ptr,
    kv_slot_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    T,
    stride_k,
    stride_v,
    stride_w0,
    stride_w1,
    stride_dk,
    stride_dv,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    stride_kv_blk,
    stride_kv_n,
    stride_kv_h,
    kv_block_size,
    stride_bt,
    max_blocks,
    N,
    scale,
    clip_threshold,
    clip_eps,
    norm_eps,
    q_ptr,
    r_ptr,
    q_scale_ptr,
    r_scale_ptr,
    tau_ptr,
    q_out_ptr,
    r_out_ptr,
    stride_q,
    stride_r,
    rel_threshold,
    W: tl.constexpr,
    D: tl.constexpr,
    DYNAMIC: tl.constexpr,
    BT: tl.constexpr,
    HQ: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    QR_TOKENS: tl.constexpr,
    FUSE_QR: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    # Programs (tile, head, 0 | 1) run K | V conv of one KV head; programs
    # (tile, head, 2) clip q and (tile, head, 3) clip r for QR_TOKENS tokens.
    if FUSE_QR and tl.program_id(2) >= 2:
        if tl.program_id(1) * QR_TOKENS < BT:
            _qr_clip_only_tokens(
                tl.program_id(0) * BT + tl.program_id(1) * QR_TOKENS,
                QR_TOKENS,
                tl.program_id(2) - 3,
                T,
                q_ptr,
                r_ptr,
                q_scale_ptr,
                r_scale_ptr,
                tau_ptr,
                q_out_ptr,
                r_out_ptr,
                stride_q,
                stride_r,
                clip_threshold,
                rel_threshold,
                clip_eps,
                HQ,
                D,
                D_REL,
                HAS_TAU,
                BLOCK_HQ,
            )
    else:
        _kv_conv_tile(
            k_ptr,
            v_ptr,
            wk_ptr,
            wv_ptr,
            dk_ptr,
            dv_ptr,
            cache_ptr,
            key_cache_ptr,
            value_cache_ptr,
            kv_slot_ptr,
            pos_ptr,
            seq_idx_ptr,
            slot_ptr,
            block_table_ptr,
            qstart_ptr,
            T,
            stride_k,
            stride_v,
            stride_w0,
            stride_w1,
            stride_dk,
            stride_dv,
            stride_c_blk,
            stride_c_h,
            stride_c_n,
            stride_kv_blk,
            stride_kv_n,
            stride_kv_h,
            kv_block_size,
            stride_bt,
            max_blocks,
            N,
            scale,
            clip_threshold,
            clip_eps,
            norm_eps,
            W,
            D,
            DYNAMIC,
            BT,
        )


@triton.jit(do_not_specialize_on_alignment=["T"])
def _qr_clip_only_kernel(
    q_ptr,
    r_ptr,
    q_scale_ptr,
    r_scale_ptr,
    tau_ptr,
    q_out_ptr,
    r_out_ptr,
    T,
    stride_q,
    stride_r,
    clip_threshold,
    rel_threshold,
    clip_eps,
    HQ: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    QR_TOKENS: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    _qr_clip_only_tokens(
        tl.program_id(0) * QR_TOKENS,
        QR_TOKENS,
        tl.program_id(1) - 1,
        T,
        q_ptr,
        r_ptr,
        q_scale_ptr,
        r_scale_ptr,
        tau_ptr,
        q_out_ptr,
        r_out_ptr,
        stride_q,
        stride_r,
        clip_threshold,
        rel_threshold,
        clip_eps,
        HQ,
        D,
        D_REL,
        HAS_TAU,
        BLOCK_HQ,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_wait()


def attention_prologue_compact_r(
    q: torch.Tensor,
    r: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dynamic: torch.Tensor | None,
    v_dynamic: torch.Tensor | None,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    r_out: torch.Tensor,
    *,
    clip_threshold: float,
    rel_threshold: float,
    norm_eps: float,
    clip_eps: float = 1e-6,
) -> None:
    """SM90 compact attention prologue writing clipped Q `[T, HQ, D]` and R `[T, HQ, D_REL]`."""
    num_tokens = kv_slot_mapping.shape[0]
    if num_tokens == 0:
        return
    num_heads, head_dim = key_cache.shape[2:]
    num_q_heads, d_rel = r.shape[1:]
    assert k.stride(1) == v.stride(1) == 1 and cache.stride(3) == 1
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert k_weight.stride() == v_weight.stride()
    assert q.shape[1:] == (num_q_heads, head_dim)
    assert q_out.shape == q.shape and r_out.shape == r.shape
    assert q.stride(2) == 1 and q.stride(1) == head_dim
    assert r.stride(2) == 1 and r.stride(1) == d_rel
    assert q_out.is_contiguous() and r_out.is_contiguous()
    assert q_scale.is_contiguous() and r_scale.is_contiguous()
    assert d_rel >= 16
    for size in (head_dim, d_rel):
        assert size & (size - 1) == 0, "tile sizes must be powers of 2"
    dynamic = k_dynamic is not None
    if dynamic:
        assert k_dynamic is not None and v_dynamic is not None
        width = k_weight.shape[0]
        assert k_dynamic.stride(1) == v_dynamic.stride(1) == 1
        dyn_strides = (k_dynamic.stride(0), v_dynamic.stride(0))
    else:
        width = k_weight.shape[1]
        dyn_strides = (0, 0)
    block_t = _prologue_block_t(num_tokens)
    qr_tokens = _prologue_qr_tokens(num_tokens)
    qr_blocks = 2
    grid = (
        triton.cdiv(num_tokens, block_t),
        num_heads,
        2 + (0 if qr_tokens else qr_blocks),
    )
    use_pdl = current_platform.is_arch_support_pdl()
    block_hq = max(triton.next_power_of_2(num_q_heads), 16)
    _attn_prologue_compact_r_kernel[grid](
        k,
        v,
        k_weight,
        v_weight,
        k_dynamic if dynamic else k_weight,
        v_dynamic if dynamic else v_weight,
        cache,
        key_cache,
        value_cache,
        kv_slot_mapping,
        positions,
        seq_idx,
        slot_mapping,
        block_table,
        query_start,
        num_tokens,
        k.stride(0),
        v.stride(0),
        k_weight.stride(0),
        k_weight.stride(1),
        *dyn_strides,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.shape[1],
        block_table.stride(0),
        block_table.shape[1],
        cache.shape[2],
        (width * (2 if dynamic else 1) + 1) ** -0.5,
        clip_threshold,
        clip_eps,
        norm_eps,
        q,
        r,
        q_scale,
        r_scale,
        tau,
        q_out,
        r_out,
        q.stride(0),
        r.stride(0),
        rel_threshold,
        W=width,
        D=head_dim,
        DYNAMIC=dynamic,
        BT=block_t,
        HQ=num_q_heads,
        D_REL=d_rel,
        HAS_TAU=tau is not None,
        BLOCK_HQ=block_hq,
        QR_TOKENS=triton.cdiv(block_t, num_heads),
        FUSE_QR=not qr_tokens,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=use_pdl,
    )
    if qr_tokens:
        _qr_clip_only_kernel[(triton.cdiv(num_tokens, qr_tokens), qr_blocks)](
            q,
            r,
            q_scale,
            r_scale,
            tau,
            q_out,
            r_out,
            num_tokens,
            q.stride(0),
            r.stride(0),
            clip_threshold,
            rel_threshold,
            clip_eps,
            HQ=num_q_heads,
            D=head_dim,
            D_REL=d_rel,
            HAS_TAU=tau is not None,
            BLOCK_HQ=block_hq,
            QR_TOKENS=qr_tokens,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=use_pdl,
        )


@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])
def _rel_attention_onthefly_kernel(
    Q,
    K,
    V,
    ClippedR,
    RelProj,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_r_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    # Preload ClippedR into registers ONCE before the KV loop so zero ClippedR
    # HBM loads occur inside the loop; RelProj ([16, 1024] BF16 = 32 KiB) stays L1-resident.
    if not DRAFT:
        if SINGLE_TOKEN:
            offs_r = tl.arange(0, D_REL)
            r_mat = tl.load(
                ClippedR
                + token[:, None] * stride_r_t
                + head[:, None] * D_REL
                + offs_r[None, :],
                mask=row_valid[:, None],
                other=0.0,
            )
        else:
            tl.static_assert(D_REL == 16)
            r_base = ClippedR + token * stride_r_t + head * D_REL
            r0 = tl.load(r_base + 0, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r1 = tl.load(r_base + 1, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r2 = tl.load(r_base + 2, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r3 = tl.load(r_base + 3, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r4 = tl.load(r_base + 4, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r5 = tl.load(r_base + 5, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r6 = tl.load(r_base + 6, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r7 = tl.load(r_base + 7, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r8 = tl.load(r_base + 8, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r9 = tl.load(r_base + 9, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r10 = tl.load(r_base + 10, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r11 = tl.load(r_base + 11, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r12 = tl.load(r_base + 12, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r13 = tl.load(r_base + 13, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r14 = tl.load(r_base + 14, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r15 = tl.load(r_base + 15, mask=row_valid, other=0.0).to(tl.float32)[:, None]
            r_tuple = (
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                r6,
                r7,
                r8,
                r9,
                r10,
                r11,
                r12,
                r13,
                r14,
                r15,
            )

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h
    for i in range(num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        if K.dtype.element_ty.primitive_bitwidth == 8:
            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T
        else:
            k = tl.load(
                K + kv_ptrs[None, :] + offs_d[:, None],
                mask=key_valid[None, :],
                other=0.0,
            ).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if not DRAFT:
            if pos_lo < (n + 1) * BLOCK_N - 1 + E:
                in_extent = visible & (dist < E) & row_valid[:, None]
                if SINGLE_TOKEN:
                    dist_1d = pos_lo - keys
                    in_ext_1d = (dist_1d >= 0) & (dist_1d < E) & key_valid
                    safe_dist_1d = tl.where(in_ext_1d, dist_1d, 0)
                    proj_blk = tl.load(
                        RelProj + offs_r[:, None] * E + safe_dist_1d[None, :],
                        mask=in_ext_1d[None, :],
                        other=0.0,
                    ).to(r_mat.dtype)
                    bias = tl.dot(r_mat, proj_blk).to(tl.bfloat16).to(tl.float32)
                    bias = tl.where(in_extent, bias, 0.0)
                else:
                    safe_dist = tl.where(in_extent, dist, 0)
                    bias = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
                    for d in tl.static_range(16):
                        p_d = tl.load(
                            RelProj + d * E + safe_dist,
                            mask=in_extent,
                            other=0.0,
                        ).to(tl.float32)
                        bias = tl.fma(r_tuple[d], p_d, bias)
                    bias = tl.where(
                        in_extent, bias.to(tl.bfloat16).to(tl.float32), 0.0
                    )
                s += bias * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if V.dtype.element_ty.primitive_bitwidth == 8:
            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)
        else:
            v = tl.load(
                V + kv_ptrs[:, None] + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid(gate.to(tl.float32))
            o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def rel_attention_onthefly(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    clipped_r: torch.Tensor | None,
    rel_proj: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
) -> None:
    """Launch `_rel_attention_onthefly_kernel` over requests in `cu_seqlens_q`."""
    num_tokens, num_heads, head_dim = q.shape
    num_reqs = cache_seqlens.shape[0]
    if num_tokens == 0 or num_reqs == 0 or max_query_len == 0:
        return
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert mode != MODE_GATED or num_splits == 1
    draft = clipped_r is None
    if draft:
        d_rel = 16
        extent = 0
        r_tensor = q
        proj_tensor = q
        stride_r_t = 0
    else:
        assert rel_proj is not None
        if not rel_proj.is_contiguous():
            rel_proj = rel_proj.contiguous()
        d_rel, extent = rel_proj.shape
        assert d_rel == 16
        assert clipped_r.shape[0] >= num_tokens and clipped_r.shape[1:] == (num_heads, d_rel)
        assert clipped_r.stride(1) == d_rel and clipped_r.stride(2) == 1
        r_tensor = clipped_r
        proj_tensor = rel_proj
        stride_r_t = clipped_r.stride(0)
    if mode == MODE_GATED and not draft:
        assert gate is not None and sinks is not None
        assert gate.stride(1) == sinks.stride(1) == 1
    gate_tensor = q if gate is None else gate
    sinks_tensor = q if sinks is None else sinks
    lse_tensor = out if lse is None else lse

    block_m = _block_m(max_query_len, group)
    tokens_per_tile = block_m // group
    single_token = (max_query_len == 1) or (tokens_per_tile == 1)
    grid = (
        triton.cdiv(max_query_len, tokens_per_tile),
        num_kv_heads * num_splits,
        num_reqs,
    )
    if mode == MODE_OUT_LSE:
        out_strides = (
            out.stride(0),
            out.stride(1),
            lse_tensor.stride(0),
            lse_tensor.stride(1),
        )
    elif mode == MODE_GATED:
        assert out.is_contiguous()
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        assert out.is_contiguous() and lse_tensor.is_contiguous()
        out_strides = (0, 0, 0, 0)
    _rel_attention_onthefly_kernel[grid](
        q,
        key_cache,
        value_cache,
        r_tensor,
        proj_tensor,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse_tensor,
        gate_tensor,
        sinks_tensor,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        stride_r_t,
        block_table.stride(0),
        *out_strides,
        gate_tensor.stride(0),
        sinks_tensor.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        D_REL=d_rel,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        SINGLE_TOKEN=single_token,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=2,
    )


def rel_decode_attention_onthefly(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    clipped_r: torch.Tensor,
    rel_proj: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    is_local: bool,
    num_splits: int,
) -> None:
    """SM90 decode/verify attention reading compact `clipped_r` and `rel_proj` on the fly."""
    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return
    num_kv_heads = key_cache.shape[2]
    group = num_heads // num_kv_heads
    extent = rel_proj.shape[1]
    window = extent if is_local else 0
    assert max_query_len <= _VERIFY_BLOCK_M // group
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(1) == head_dim and q.stride(2) == 1
    assert out.is_contiguous()
    assert gate.stride(1) == sinks.stride(1) == 1
    fuse_gate = num_splits == 1
    if fuse_gate:
        rel_attention_onthefly(
            q,
            key_cache,
            value_cache,
            out,
            None,
            clipped_r,
            rel_proj,
            gate,
            sinks,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max_query_len,
            softmax_scale=softmax_scale,
            window=window,
            num_splits=1,
            mode=MODE_GATED,
        )
        out[num_actual_tokens:].zero_()
        return

    o_part = q.new_empty((num_splits, *q.shape), dtype=torch.float32)
    lse_part = q.new_empty((num_splits, num_tokens, num_heads), dtype=torch.float32)
    rel_attention_onthefly(
        q,
        key_cache,
        value_cache,
        o_part,
        lse_part,
        clipped_r,
        rel_proj,
        gate,
        sinks,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        window=window,
        num_splits=num_splits,
        mode=MODE_PARTIAL,
    )
    if num_tokens * num_heads >= 512:
        block_d, num_warps = head_dim, 2 if num_splits > 32 else 1
    else:
        block_d, num_warps = 32, 4
    _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
        o_part,
        lse_part,
        gate,
        sinks,
        out,
        num_tokens,
        num_actual_tokens,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        D=head_dim,
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        BLOCK_D=block_d,
        GATED=True,
        num_warps=num_warps,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )


__all__ = [
    "MODE_GATED",
    "MODE_OUT_LSE",
    "MODE_PARTIAL",
    "_attn_prologue_compact_r_kernel",
    "_qr_clip_only_kernel",
    "_qr_clip_only_tokens",
    "_rel_attention_onthefly_kernel",
    "attention_prologue_compact_r",
    "rel_attention_onthefly",
    "rel_decode_attention_onthefly",
]
