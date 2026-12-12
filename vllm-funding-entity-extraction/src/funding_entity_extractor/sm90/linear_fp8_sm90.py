"""SM90 Hopper W8A8 FP8 module-owned dense linears (attention, DSpark draft, LM head)."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib
import logging
import os
import sys
from typing import Any, Callable

from .spec import ENV_FORCE_SM90_FOR_TESTS

logger = logging.getLogger(__name__)

_ATTENTION_MODULE = "vllm.models.inkling2.nvidia.attention"
_MODEL_MODULE = "vllm.models.inkling2.nvidia.model"
_DSPARK_MODULE = "vllm.models.inkling2.nvidia.dspark"

_FP8_E4M3_MAX = 448.0
_SCALE_EPS = 1e-12

# Default token thresholds for SM90 W8A8 FP8 dense linears on H200.
# Across 24 layers, BF16 qkvr + wo_ud is ~922 MB (>> 50 MB H200 L2), so keeping
# W8A8 FP8 active for all M >= 1 halves HBM weight bandwidth during decode.
_FP8_MIN_TOKENS_QKVR = 0
_FP8_MIN_TOKENS_WO_UD = 0
_FP8_MIN_TOKENS_DSPARK = 0

_ENV_FP8_MIN_QKVR = "INKLING_SM90_FP8_MIN_QKVR"
_ENV_FP8_MIN_WO_UD = "INKLING_SM90_FP8_MIN_WO_UD"
_ENV_FP8_MIN_DSPARK = "INKLING_SM90_FP8_MIN_DSPARK"

# Cached backend selections resolved ONCE at weight-prep time (never inside CUDA graph capture).
_SCALED_MM_BACKEND: str | None = None
_QUANT_BACKEND: str | None = None


def padded_n_16(logical_n: int) -> int:
    """Round output column count `logical_n` up to a multiple of 16 for FP8 Tensor Cores."""
    return ((int(logical_n) + 15) // 16) * 16


def _token_count(x: Any) -> int:
    """Return flattened row count from static leading tensor dims without GPU sync."""
    shape = getattr(x, "shape", None)
    if not shape or len(shape) < 2:
        return 0
    n = 1
    for d in shape[:-1]:
        n *= int(d)
    return n


def _resolve_fp8_min_tokens(
    explicit: int | None,
    default: int,
    *,
    linear_fn: Callable[..., Any] | None,
    env_var: str | None = None,
) -> int:
    if explicit is not None:
        return int(explicit)
    if env_var is not None:
        raw = os.environ.get(env_var, "").strip()
        if raw:
            try:
                return max(0, int(raw))
            except ValueError:
                logger.warning("Ignoring invalid %s=%r; using default %d", env_var, raw, default)
    if linear_fn is not None or os.environ.get(ENV_FORCE_SM90_FOR_TESTS) == "1":
        return 0
    return default


def _ensure_backends_probed(device: Any) -> None:
    """Probe SM90 FP8 quantizer and scaled_mm backends once at weight-load time for M=1 and M=32."""
    global _SCALED_MM_BACKEND, _QUANT_BACKEND

    if _SCALED_MM_BACKEND is not None and _QUANT_BACKEND is not None:
        return
    if getattr(device, "type", None) != "cuda":
        return

    import torch

    if _QUANT_BACKEND is None:
        quant_ok = False
        try:
            from vllm import _custom_ops as ops

            for m in (1, 32):
                dummy = torch.zeros((m, 64), dtype=torch.bfloat16, device=device)
                q_x, sc = ops.scaled_fp8_quant(dummy, None, use_per_token_if_dynamic=True)
                assert q_x.dtype == torch.float8_e4m3fn
                assert sc.dtype == torch.float32 and sc.numel() == m
            quant_ok = True
        except Exception as exc:
            logger.debug("vLLM ops.scaled_fp8_quant probe failed (%s); using Triton quantizer", exc)
        _QUANT_BACKEND = "vllm_ops" if quant_ok else "triton"

    if _SCALED_MM_BACKEND is None:
        cutlass_ok = False
        try:
            from vllm import _custom_ops as ops

            w_col = torch.zeros((64, 64), dtype=torch.float8_e4m3fn, device=device).t()
            sb = torch.ones((1, 64), dtype=torch.float32, device=device)
            for m in (1, 32):
                qa = torch.zeros((m, 64), dtype=torch.float8_e4m3fn, device=device)
                sa = torch.ones((m, 1), dtype=torch.float32, device=device)
                y = ops.cutlass_scaled_mm(
                    qa,
                    w_col,
                    out_dtype=torch.bfloat16,
                    scale_a=sa,
                    scale_b=sb,
                )
                assert y.shape == (m, 64) and y.dtype == torch.bfloat16
            cutlass_ok = True
        except Exception as exc:
            logger.debug("vLLM ops.cutlass_scaled_mm probe failed (%s); falling back to torch._scaled_mm", exc)

        if cutlass_ok:
            _SCALED_MM_BACKEND = "cutlass"
        else:
            w_col = torch.zeros((64, 64), dtype=torch.float8_e4m3fn, device=device).t()
            sb = torch.ones((1, 64), dtype=torch.float32, device=device)
            for m in (1, 32):
                qa = torch.zeros((m, 64), dtype=torch.float8_e4m3fn, device=device)
                sa = torch.ones((m, 1), dtype=torch.float32, device=device)
                y = torch._scaled_mm(
                    qa,
                    w_col,
                    scale_a=sa,
                    scale_b=sb,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=True,
                )
                if isinstance(y, tuple):
                    y = y[0]
                assert y.shape == (m, 64) and y.dtype == torch.bfloat16
            _SCALED_MM_BACKEND = "torch"


def _quantize_activations_fp8(x_2d: Any) -> tuple[Any, Any]:
    """Dynamically quantize 2D contiguous activations `[M, K]` to per-token E4M3 + `[M, 1]` FP32 scale."""
    global _QUANT_BACKEND
    if _QUANT_BACKEND is None:
        _ensure_backends_probed(x_2d.device)

    if _QUANT_BACKEND == "vllm_ops":
        from vllm import _custom_ops as ops

        q_x, x_scale = ops.scaled_fp8_quant(x_2d, None, use_per_token_if_dynamic=True)
        if x_scale.ndim == 1:
            x_scale = x_scale.unsqueeze(-1)
        return q_x, x_scale

    from ._moe_triton import per_token_fp8_quant

    return per_token_fp8_quant(x_2d, scale_ndim=2)


def _run_scaled_mm(q_x: Any, w_colmajor: Any, x_scale: Any, w_scale: Any) -> Any:
    """Execute Hopper W8A8 FP8 Tensor Core GEMM returning `[M, padded_n]` BF16."""
    global _SCALED_MM_BACKEND
    import torch

    if _SCALED_MM_BACKEND is None:
        _ensure_backends_probed(q_x.device)

    if _SCALED_MM_BACKEND == "cutlass":
        from vllm import _custom_ops as ops

        return ops.cutlass_scaled_mm(
            q_x,
            w_colmajor,
            out_dtype=torch.bfloat16,
            scale_a=x_scale,
            scale_b=w_scale,
        )

    y = torch._scaled_mm(
        q_x,
        w_colmajor,
        scale_a=x_scale,
        scale_b=w_scale,
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )
    return y[0] if isinstance(y, tuple) else y


@dataclass(frozen=True, slots=True)
class Fp8LinearWeight:
    """Module-owned 16-column-padded per-channel E4M3 weight for SM90 W8A8 dense linears."""

    logical_n: int
    k: int
    padded_n: int
    w_colmajor: Any
    w_scale: Any

    @classmethod
    def from_bf16(
        cls,
        weight: Any,
        *,
        row_chunk: int = 16384,
    ) -> Fp8LinearWeight:
        """Quantize a 2D `[N, K]` BF16 weight matrix to 16-col-padded column-major E4M3 + `[1, padded_n]` scale."""
        import torch

        assert weight.ndim == 2, f"Expected 2D weight, got shape {tuple(weight.shape)}"
        n, k = int(weight.shape[0]), int(weight.shape[1])
        assert k % 16 == 0, f"FP8 linear K={k} must be a multiple of 16"

        dev = weight.device
        _ensure_backends_probed(dev)

        pad_n = padded_n_16(n)
        q_padded = torch.empty((pad_n, k), dtype=torch.float8_e4m3fn, device=dev)
        sc_padded = torch.empty((pad_n,), dtype=torch.float32, device=dev)

        for r0 in range(0, n, row_chunk):
            r1 = min(r0 + row_chunk, n)
            w_f32 = weight[r0:r1].to(torch.float32)
            amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=_SCALE_EPS)
            sc = amax * (1.0 / _FP8_E4M3_MAX)
            q = (w_f32 / sc).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            q_padded[r0:r1].copy_(q)
            sc_padded[r0:r1].copy_(sc.squeeze(-1))
            del w_f32, amax, sc, q

        if pad_n > n:
            q_padded[n:].zero_()
            sc_padded[n:].fill_(1.0)

        w_colmajor = q_padded.t()
        w_scale = sc_padded.view(1, pad_n).contiguous()
        return cls(
            logical_n=n,
            k=k,
            padded_n=pad_n,
            w_colmajor=w_colmajor,
            w_scale=w_scale,
        )


def fp8_linear(
    x: Any,
    fp8_w: Fp8LinearWeight,
    out: Any = None,
    out_dtype: Any = None,
    *,
    _quant_fn: Callable[[Any], tuple[Any, Any]] | None = None,
    _mm_fn: Callable[[Any, Any, Any, Any], Any] | None = None,
) -> Any:
    """Compute `x @ weight.T` via Hopper SM90 W8A8 FP8 Tensor Core GEMM with 16-col pad slicing."""
    import torch

    target_dtype = out_dtype if out_dtype is not None else (
        out.dtype if out is not None else torch.bfloat16
    )
    orig_shape = tuple(x.shape)
    assert orig_shape[-1] == fp8_w.k, (
        f"fp8_linear input K={orig_shape[-1]} != weight K={fp8_w.k}"
    )

    if x.numel() == 0:
        empty = torch.empty((*orig_shape[:-1], fp8_w.logical_n), dtype=target_dtype, device=x.device)
        if out is not None:
            out.copy_(empty)
            return out
        return empty

    x_2d = x.reshape(-1, fp8_w.k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    quant_fn = _quantize_activations_fp8 if _quant_fn is None else _quant_fn
    mm_fn = _run_scaled_mm if _mm_fn is None else _mm_fn

    q_x, x_scale = quant_fn(x_2d)
    y = mm_fn(q_x, fp8_w.w_colmajor, x_scale, fp8_w.w_scale)

    if fp8_w.padded_n != fp8_w.logical_n:
        y = y[:, : fp8_w.logical_n]
    if target_dtype != y.dtype:
        y = y.to(target_dtype)
    if len(orig_shape) != 2:
        y = y.reshape(*orig_shape[:-1], fp8_w.logical_n)

    if out is not None:
        out.copy_(y)
        return out
    return y


def _build_attention_fp8_weights(
    attn_layer: Any,
    *,
    weight_builder: Callable[[Any], Fp8LinearWeight] = Fp8LinearWeight.from_bf16,
) -> None:
    """Attach module-owned FP8 weights for full/split `qkvr` and `wo_ud` on `Inkling2Attention`."""
    qkvr = getattr(attn_layer, "qkvr", None)
    wo_ud = getattr(attn_layer, "wo_ud", None)
    if qkvr is None or wo_ud is None:
        return
    w_qkvr = getattr(qkvr, "weight", None)
    w_wo = getattr(wo_ud, "weight", None)
    if w_qkvr is None or w_wo is None:
        return
    if int(w_qkvr.shape[1]) % 16 != 0 or int(w_wo.shape[1]) % 16 != 0:
        return

    w = w_qkvr.data
    q_side_padded = sum(attn_layer.q_side_splits)
    q_side = sum(attn_layer.split_sizes[:4])
    kv_size = attn_layer.split_sizes[4]
    k_end = q_side + kv_size

    attn_layer._sm90_fp8_qkvr_full = weight_builder(w)
    attn_layer._sm90_fp8_qkvr_q = weight_builder(w[:q_side_padded])
    attn_layer._sm90_fp8_qkvr_k = weight_builder(w[q_side:k_end])
    attn_layer._sm90_fp8_qkvr_v = weight_builder(w[k_end : k_end + kv_size])
    attn_layer._sm90_fp8_wo_ud = weight_builder(w_wo.data)


def apply_dense_fp8_w8a8(
    *,
    linear_fn: Callable[..., Any] | None = None,
    weight_builder: Callable[[Any], Fp8LinearWeight] | None = None,
    min_tokens_qkvr: int | None = None,
    min_tokens_wo_ud: int | None = None,
) -> bool:
    """Patch `Inkling2Attention` `qkvr` (full + split) and `wo_ud` to module-owned W8A8 FP8."""
    attn_mod = sys.modules.get(_ATTENTION_MODULE)
    if attn_mod is None:
        attn_mod = importlib.import_module(_ATTENTION_MODULE)
    attn_cls = getattr(attn_mod, "Inkling2Attention", None)
    if (
        attn_cls is None
        or not hasattr(attn_cls, "process_weights_after_loading")
        or not hasattr(attn_cls, "_project")
        or not hasattr(attn_cls, "forward")
    ):
        return False
    if getattr(attn_cls, "_sm90_patched_dense_fp8_w8a8", False):
        return False

    run_linear = fp8_linear if linear_fn is None else linear_fn
    build_weight = Fp8LinearWeight.from_bf16 if weight_builder is None else weight_builder
    eff_min_qkvr = _resolve_fp8_min_tokens(
        min_tokens_qkvr,
        _FP8_MIN_TOKENS_QKVR,
        linear_fn=linear_fn,
        env_var=_ENV_FP8_MIN_QKVR,
    )
    eff_min_wo_ud = _resolve_fp8_min_tokens(
        min_tokens_wo_ud,
        _FP8_MIN_TOKENS_WO_UD,
        linear_fn=linear_fn,
        env_var=_ENV_FP8_MIN_WO_UD,
    )

    orig_process = attn_cls.process_weights_after_loading
    orig_project = attn_cls._project
    orig_forward = attn_cls.forward

    def _add_lora(layer: Any, out: Any, x: Any, slices: Any = None) -> None:
        fn = getattr(attn_mod, "add_linear_lora", None)
        if callable(fn):
            if slices is None:
                fn(layer, out, x)
            else:
                fn(layer, out, x, slices)

    @functools.wraps(orig_process)
    def _patched_process_weights_after_loading(self: Any) -> None:
        orig_process(self)
        _build_attention_fp8_weights(self, weight_builder=build_weight)

    @functools.wraps(orig_project)
    def _patched_project(self: Any, x_q: Any, x_k: Any, x_v: Any) -> list[Any]:
        fp8_full = getattr(self, "_sm90_fp8_qkvr_full", None)
        if (
            fp8_full is None
            or getattr(self.qkvr, "lora_a_stacked", None) is not None
            or _token_count(x_q) < eff_min_qkvr
        ):
            return orig_project(self, x_q, x_k, x_v)
        if x_k is x_q and x_v is x_q:
            projected = run_linear(x_q, fp8_full)
            _add_lora(self.qkvr, projected, x_q, range(6))
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        projected = run_linear(x_q, self._sm90_fp8_qkvr_q)
        k = run_linear(x_k, self._sm90_fp8_qkvr_k)
        v = run_linear(x_v, self._sm90_fp8_qkvr_v)
        _add_lora(self.qkvr, projected, x_q, range(4))
        _add_lora(self.qkvr, k, x_k, [4])
        _add_lora(self.qkvr, v, x_v, [5])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    @functools.wraps(orig_forward)
    def _patched_forward(
        self: Any,
        positions: Any,
        x_q: Any,
        x_k: Any = None,
        x_v: Any = None,
        tau: Any = None,
        out: Any = None,
        pass_idx: int = 0,
    ) -> Any:
        fp8_wo = getattr(self, "_sm90_fp8_wo_ud", None)
        if (
            fp8_wo is None
            or getattr(self.wo_ud, "lora_a_stacked", None) is not None
            or _token_count(x_q) < eff_min_wo_ud
        ):
            return orig_forward(self, positions, x_q, x_k, x_v, tau, out, pass_idx)
        import torch

        if self.is_local and x_k is None:
            x_k = x_v = x_q
        assert x_k is not None and x_v is not None
        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
        output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
        self._attention(
            positions,
            q,
            r,
            gate,
            sinks,
            k,
            v,
            self.k_sconv.dynamic_taps(x_k),
            self.v_sconv.dynamic_taps(x_v),
            tau,
            output,
            pass_idx,
        )
        out = run_linear(output, fp8_wo, out=out)
        _add_lora(self.wo_ud, out, output)
        return out

    setattr(attn_cls, "_sm90_orig_process_weights_after_loading", orig_process)
    setattr(attn_cls, "_sm90_orig_project", orig_project)
    setattr(attn_cls, "_sm90_orig_forward", orig_forward)
    setattr(
        attn_cls,
        "process_weights_after_loading",
        _patched_process_weights_after_loading,
    )
    setattr(attn_cls, "_project", _patched_project)
    setattr(attn_cls, "forward", _patched_forward)
    setattr(attn_cls, "_sm90_patched_dense_fp8_w8a8", True)
    return True


def _prepare_dspark_fp8_weights(
    dspark_model: Any,
    *,
    force_rebuild: bool = False,
    weight_builder: Callable[[Any], Fp8LinearWeight] = Fp8LinearWeight.from_bf16,
) -> None:
    """Build module-owned FP8 weights on every DSpark draft layer before CUDA graph capture."""
    inner = getattr(dspark_model, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if not layers:
        return
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and (force_rebuild or getattr(attn, "_sm90_fp8_qkv", None) is None):
            attn._sm90_fp8_qkv = weight_builder(attn.qkv_proj.weight.data)
            attn._sm90_fp8_kv_ctx = weight_builder(attn.kv_proj_ctx.weight.data)
            attn._sm90_fp8_o = weight_builder(attn.o_proj.weight.data)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and (force_rebuild or getattr(mlp, "_sm90_fp8_gate_up", None) is None):
            mlp._sm90_fp8_gate_up = weight_builder(mlp.gate_up_proj.weight.data)
            mlp._sm90_fp8_down = weight_builder(mlp.down_proj.weight.data)


def apply_dspark_fp8_w8a8(
    *,
    linear_fn: Callable[..., Any] | None = None,
    weight_builder: Callable[[Any], Fp8LinearWeight] | None = None,
    min_tokens: int | None = None,
) -> bool:
    """Patch DSpark 3-layer draft self-attention & MLP dense projections to module-owned W8A8 FP8."""
    dspark_mod = sys.modules.get(_DSPARK_MODULE)
    if dspark_mod is None:
        dspark_mod = importlib.import_module(_DSPARK_MODULE)

    attn_cls = getattr(dspark_mod, "Inkling2DraftSelfAttention", None)
    mlp_cls = getattr(dspark_mod, "Inkling2DraftMLP", None)
    model_cls = getattr(dspark_mod, "Inkling2DSparkModel", None)
    if attn_cls is None or mlp_cls is None or model_cls is None:
        return False

    run_linear = fp8_linear if linear_fn is None else linear_fn
    build_weight = Fp8LinearWeight.from_bf16 if weight_builder is None else weight_builder
    eff_min_dspark = _resolve_fp8_min_tokens(
        min_tokens,
        _FP8_MIN_TOKENS_DSPARK,
        linear_fn=linear_fn,
        env_var=_ENV_FP8_MIN_DSPARK,
    )
    patched = False

    if not getattr(model_cls, "_sm90_patched_dspark_fp8_load_weights", False):
        orig_load_weights = model_cls.load_weights

        @functools.wraps(orig_load_weights)
        def _patched_load_weights(self: Any, weights: Any) -> Any:
            loaded = orig_load_weights(self, weights)
            _prepare_dspark_fp8_weights(
                self, force_rebuild=True, weight_builder=build_weight
            )
            return loaded

        setattr(model_cls, "_sm90_orig_dspark_load_weights", orig_load_weights)
        setattr(model_cls, "load_weights", _patched_load_weights)
        setattr(model_cls, "_sm90_patched_dspark_fp8_load_weights", True)
        patched = True

    if not getattr(model_cls, "_sm90_patched_dspark_fp8_attach_target", False):
        orig_attach_target = model_cls.attach_target

        @functools.wraps(orig_attach_target)
        def _patched_attach_target(self: Any, target_model: Any) -> None:
            orig_attach_target(self, target_model)
            _prepare_dspark_fp8_weights(
                self, force_rebuild=False, weight_builder=build_weight
            )

        setattr(model_cls, "_sm90_orig_dspark_attach_target", orig_attach_target)
        setattr(model_cls, "attach_target", _patched_attach_target)
        setattr(model_cls, "_sm90_patched_dspark_fp8_attach_target", True)
        patched = True

    if not getattr(attn_cls, "_sm90_patched_dspark_fp8_attn", False):
        orig_attn_forward = attn_cls.forward
        orig_store_ctx = attn_cls.store_context_kv

        @functools.wraps(orig_attn_forward)
        def _patched_attn_forward(
            self: Any, positions: Any, x: Any, cos_sin_cache: Any
        ) -> Any:
            fp8_qkv = getattr(self, "_sm90_fp8_qkv", None)
            fp8_o = getattr(self, "_sm90_fp8_o", None)
            if fp8_qkv is None or fp8_o is None or _token_count(x) < eff_min_dspark:
                return orig_attn_forward(self, positions, x, cos_sin_cache)

            qkv = run_linear(x, fp8_qkv)
            dspark_mod.qk_norm_rope_(
                qkv,
                positions,
                self.q_norm.weight,
                self.k_norm.weight,
                cos_sin_cache,
                self.num_heads,
                self.num_kv_heads,
                self.eps,
            )
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            out = q.new_zeros((q.shape[0], self.q_size))
            md = self._metadata()
            if md is not None:
                self._write_kv(
                    k.view(-1, self.num_kv_heads, self.head_dim),
                    v.view(-1, self.num_kv_heads, self.head_dim),
                    md.slot_mapping[: q.shape[0]],
                )
                key_cache, value_cache = self.attn.kv_cache.transpose(1, 2).split(
                    self.head_dim, dim=-1
                )
                num_reqs = min(q.shape[0] // self.block, md.seq_lens.shape[0])
                num_tokens = num_reqs * self.block
                num_splits = max(
                    1,
                    dspark_mod.plan_decode_attention(
                        self.is_local,
                        num_reqs,
                        self.block,
                        self.num_heads,
                        self.num_kv_heads,
                        self.window,
                    ),
                )
                dspark_mod.block_decode_attention(
                    q[:num_tokens].view(num_tokens, self.num_heads, self.head_dim),
                    dspark_mod.canonicalize_singleton_dim_strides(key_cache),
                    dspark_mod.canonicalize_singleton_dim_strides(value_cache),
                    out[:num_tokens],
                    block_table=md.block_table[:num_reqs],
                    cache_seqlens=md.seq_lens[:num_reqs],
                    cu_seqlens_q=self.cu_seqlens_q[: num_reqs + 1],
                    block=self.block,
                    window=self.window,
                    num_splits=num_splits,
                )
            return run_linear(out, fp8_o)

        @functools.wraps(orig_store_ctx)
        def _patched_store_context_kv(
            self: Any,
            context: Any,
            positions: Any,
            cos_sin_cache: Any,
            slot_mapping: Any,
        ) -> None:
            fp8_kv_ctx = getattr(self, "_sm90_fp8_kv_ctx", None)
            if fp8_kv_ctx is None or _token_count(context) < eff_min_dspark:
                orig_store_ctx(self, context, positions, cos_sin_cache, slot_mapping)
                return
            k, v = run_linear(context, fp8_kv_ctx).split(
                [self.kv_size, self.kv_size], -1
            )
            k = self.k_norm_ctx(k.reshape(-1, self.head_dim))
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            dspark_mod.rope_(k, positions, cos_sin_cache)
            if slot_mapping is not None and self.attn.kv_cache.numel() > 0:
                self._write_kv(
                    k, v.view(-1, self.num_kv_heads, self.head_dim), slot_mapping
                )

        setattr(attn_cls, "_sm90_orig_forward", orig_attn_forward)
        setattr(attn_cls, "_sm90_orig_store_context_kv", orig_store_ctx)
        setattr(attn_cls, "forward", _patched_attn_forward)
        setattr(attn_cls, "store_context_kv", _patched_store_context_kv)
        setattr(attn_cls, "_sm90_patched_dspark_fp8_attn", True)
        patched = True

    if not getattr(mlp_cls, "_sm90_patched_dspark_fp8_mlp", False):
        orig_mlp_forward = mlp_cls.forward

        @functools.wraps(orig_mlp_forward)
        def _patched_mlp_forward(self: Any, x: Any) -> Any:
            fp8_gate_up = getattr(self, "_sm90_fp8_gate_up", None)
            fp8_down = getattr(self, "_sm90_fp8_down", None)
            if fp8_gate_up is None or fp8_down is None or _token_count(x) < eff_min_dspark:
                return orig_mlp_forward(self, x)
            hidden = dspark_mod.silu_and_mul(run_linear(x, fp8_gate_up))
            return run_linear(hidden, fp8_down)

        setattr(mlp_cls, "_sm90_orig_forward", orig_mlp_forward)
        setattr(mlp_cls, "forward", _patched_mlp_forward)
        setattr(mlp_cls, "_sm90_patched_dspark_fp8_mlp", True)
        patched = True

    return patched


def _attach_lm_head_fp8_weight(
    lm_head: Any,
    *,
    weight_builder: Callable[[Any], Fp8LinearWeight] = Fp8LinearWeight.from_bf16,
) -> Fp8LinearWeight | None:
    """Attach sibling `_sm90_fp8_weight` onto `ParallelLMHead` while preserving BF16 `lm_head.weight`."""
    if lm_head is None:
        return None
    weight = getattr(lm_head, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None
    if int(weight.shape[1]) % 16 != 0:
        return None
    fp8_w = weight_builder(weight.data)
    setattr(lm_head, "_sm90_fp8_weight", fp8_w)
    return fp8_w


def apply_lm_head_fp8_w8a8_model(
    *,
    linear_fn: Callable[..., Any] | None = None,
    weight_builder: Callable[[Any], Fp8LinearWeight] | None = None,
) -> bool:
    """Patch `Inkling2ForConditionalGeneration.load_weights` & `Inkling2LogitsProcessor._apply_head`."""
    model_mod = sys.modules.get(_MODEL_MODULE)
    if model_mod is None:
        model_mod = importlib.import_module(_MODEL_MODULE)

    run_linear = fp8_linear if linear_fn is None else linear_fn
    build_weight = Fp8LinearWeight.from_bf16 if weight_builder is None else weight_builder
    patched = False

    gen_cls = getattr(model_mod, "Inkling2ForConditionalGeneration", None)
    if (
        gen_cls is not None
        and hasattr(gen_cls, "load_weights")
        and not getattr(gen_cls, "_sm90_patched_lm_head_fp8_load", False)
    ):
        orig_load_weights = gen_cls.load_weights

        @functools.wraps(orig_load_weights)
        def _patched_load_weights(self: Any, weights: Any) -> Any:
            loaded = orig_load_weights(self, weights)
            _attach_lm_head_fp8_weight(
                getattr(self, "lm_head", None), weight_builder=build_weight
            )
            return loaded

        setattr(gen_cls, "_sm90_orig_load_weights", orig_load_weights)
        setattr(gen_cls, "load_weights", _patched_load_weights)
        setattr(gen_cls, "_sm90_patched_lm_head_fp8_load", True)
        patched = True

    lp_cls = getattr(model_mod, "Inkling2LogitsProcessor", None)
    if (
        lp_cls is not None
        and hasattr(lp_cls, "_apply_head")
        and not getattr(lp_cls, "_sm90_patched_lm_head_fp8_apply_head", False)
    ):
        orig_apply_head = lp_cls._apply_head

        @functools.wraps(orig_apply_head)
        def _patched_apply_head(
            self: Any,
            lm_head: Any,
            hidden_states: Any,
            embedding_bias: Any,
        ) -> Any:
            fp8_w = getattr(lm_head, "_sm90_fp8_weight", None)
            if (
                embedding_bias is None
                and fp8_w is not None
                and int(hidden_states.shape[-1]) == fp8_w.k
            ):
                import torch

                if (
                    getattr(self, "_sm90_accepts_bf16_head", False)
                    and float(getattr(self, "scale", 1.0)) == 1.0
                ):
                    target_dtype = torch.bfloat16
                else:
                    target_dtype = getattr(self, "head_dtype", None) or torch.float32
                return run_linear(hidden_states, fp8_w, out_dtype=target_dtype)
            return orig_apply_head(self, lm_head, hidden_states, embedding_bias)

        setattr(lp_cls, "_sm90_orig_apply_head", orig_apply_head)
        setattr(lp_cls, "_apply_head", _patched_apply_head)
        setattr(lp_cls, "_sm90_patched_lm_head_fp8_apply_head", True)
        patched = True

    return patched


def apply_lm_head_fp8_w8a8_dspark(
    *,
    linear_fn: Callable[..., Any] | None = None,
    weight_builder: Callable[[Any], Fp8LinearWeight] | None = None,
) -> bool:
    """Patch `Inkling2DSparkModel` for W8A8 FP8 LM head `compute_base_logits`."""
    dspark_mod = sys.modules.get(_DSPARK_MODULE)
    if dspark_mod is None:
        dspark_mod = importlib.import_module(_DSPARK_MODULE)

    model_cls = getattr(dspark_mod, "Inkling2DSparkModel", None)
    if model_cls is None:
        return False

    run_linear = fp8_linear if linear_fn is None else linear_fn
    build_weight = Fp8LinearWeight.from_bf16 if weight_builder is None else weight_builder
    patched = False

    if (
        model_cls is not None
        and hasattr(model_cls, "attach_target")
        and not getattr(model_cls, "_sm90_patched_lm_head_fp8_attach_target", False)
    ):
        orig_attach = model_cls.attach_target

        @functools.wraps(orig_attach)
        def _patched_attach_target(self: Any, target_model: Any) -> None:
            # Mark attach in progress so refresh_derived_weights doesn't double-quantize
            # an lm_head that target.load_weights() already quantized.
            self._sm90_in_attach_target = True
            try:
                orig_attach(self, target_model)
            finally:
                self._sm90_in_attach_target = False
            lm_head = getattr(self, "lm_head", None)
            if lm_head is not None and getattr(lm_head, "_sm90_fp8_weight", None) is None:
                _attach_lm_head_fp8_weight(lm_head, weight_builder=build_weight)

        setattr(model_cls, "_sm90_orig_lm_head_attach_target", orig_attach)
        setattr(model_cls, "attach_target", _patched_attach_target)
        setattr(model_cls, "_sm90_patched_lm_head_fp8_attach_target", True)
        patched = True

    if (
        model_cls is not None
        and hasattr(model_cls, "refresh_derived_weights")
        and not getattr(model_cls, "_sm90_patched_lm_head_fp8_refresh", False)
    ):
        orig_refresh = model_cls.refresh_derived_weights

        @functools.wraps(orig_refresh)
        def _patched_refresh_derived_weights(self: Any) -> None:
            orig_refresh(self)
            lm_head = getattr(self, "lm_head", None)
            if lm_head is None:
                return
            in_attach = bool(getattr(self, "_sm90_in_attach_target", False))
            has_fp8 = getattr(lm_head, "_sm90_fp8_weight", None) is not None
            if in_attach and has_fp8:
                return
            _attach_lm_head_fp8_weight(lm_head, weight_builder=build_weight)

        setattr(model_cls, "_sm90_orig_lm_head_refresh", orig_refresh)
        setattr(model_cls, "refresh_derived_weights", _patched_refresh_derived_weights)
        setattr(model_cls, "_sm90_patched_lm_head_fp8_refresh", True)
        patched = True

    if (
        model_cls is not None
        and hasattr(model_cls, "compute_base_logits")
        and not getattr(model_cls, "_sm90_patched_lm_head_fp8_base_logits", False)
    ):
        orig_compute = model_cls.compute_base_logits

        @functools.wraps(orig_compute)
        def _patched_compute_base_logits(self: Any, hidden_states: Any) -> Any:
            get_tp = getattr(dspark_mod, "get_tensor_model_parallel_world_size", None)
            if get_tp is None:
                from vllm.distributed import (
                    get_tensor_model_parallel_world_size as get_tp,
                )
            lm_head = getattr(self, "lm_head", None)
            fp8_w = (
                getattr(lm_head, "_sm90_fp8_weight", None)
                if lm_head is not None
                else None
            )
            if (
                get_tp() == 1
                and fp8_w is not None
                and int(hidden_states.shape[-1]) == fp8_w.k
            ):
                import torch

                return run_linear(hidden_states, fp8_w, out_dtype=torch.bfloat16)
            return orig_compute(self, hidden_states)

        setattr(model_cls, "_sm90_orig_compute_base_logits", orig_compute)
        setattr(model_cls, "compute_base_logits", _patched_compute_base_logits)
        setattr(model_cls, "_sm90_patched_lm_head_fp8_base_logits", True)
        patched = True

    return patched


def apply_lm_head_fp8_w8a8(
    *,
    linear_fn: Callable[..., Any] | None = None,
    weight_builder: Callable[[Any], Fp8LinearWeight] | None = None,
) -> bool:
    """Install LM head sibling FP8 hooks across loaded target model and DSpark modules."""
    patched = False
    has_model = _MODEL_MODULE in sys.modules
    has_dspark = _DSPARK_MODULE in sys.modules
    if has_model or not has_dspark:
        try:
            patched = (
                apply_lm_head_fp8_w8a8_model(
                    linear_fn=linear_fn, weight_builder=weight_builder
                )
                or patched
            )
        except ImportError:
            if has_model:
                raise
    if has_dspark or not has_model:
        try:
            patched = (
                apply_lm_head_fp8_w8a8_dspark(
                    linear_fn=linear_fn, weight_builder=weight_builder
                )
                or patched
            )
        except ImportError:
            if has_dspark:
                raise
    return patched


def reset_backend_probes_for_tests() -> None:
    """Reset cached CUDA quant/scaled_mm backend probes for unit tests."""
    global _SCALED_MM_BACKEND, _QUANT_BACKEND
    _SCALED_MM_BACKEND = None
    _QUANT_BACKEND = None


__all__ = [
    "Fp8LinearWeight",
    "apply_dense_fp8_w8a8",
    "apply_dspark_fp8_w8a8",
    "apply_lm_head_fp8_w8a8",
    "apply_lm_head_fp8_w8a8_dspark",
    "apply_lm_head_fp8_w8a8_model",
    "fp8_linear",
    "padded_n_16",
    "reset_backend_probes_for_tests",
]
