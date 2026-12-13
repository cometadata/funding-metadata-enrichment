"""SM90 Hopper attention, FP8 KV cache unlock, and on-the-fly relative bias patches."""

from __future__ import annotations

import functools
import importlib
import sys
from typing import Any, cast

from .registry import _is_sm90_runtime

_FA4_BLOCK_N = 128
_VERIFY_BLOCK_M = 64

_SPECULATOR_CONFIG_MODULE = "vllm.models.inkling2.speculator_config"
_OPS_ATTENTION_MODULE = "vllm.models.inkling2.nvidia.ops.attention"
_ATTENTION_MODULE = "vllm.models.inkling2.nvidia.attention"
_DSPARK_MODULE = "vllm.models.inkling2.nvidia.dspark"


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def plan_decode_attention_sm90(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
    *,
    num_sms: int | None = None,
) -> int:
    """SM90-fixed split planner for `rel_decode_attention`.

    Preserves the `max_query_len > _VERIFY_BLOCK_M // (num_heads // num_kv_heads)`
    prefill guard (returning 0) and the local-layer heuristic, while flooring
    full-attention decode batches at 1 split instead of 0 when
    `6 * num_sms < num_reqs * num_kv_heads` (e.g. `num_reqs >= 100` on H200).
    """
    group = num_heads // num_kv_heads
    if max_query_len > _VERIFY_BLOCK_M // group:
        return 0
    work = num_reqs * num_kv_heads
    if work <= 0:
        return 0
    if num_sms is None:
        from vllm.utils.platform_utils import num_compute_units

        num_sms = int(num_compute_units())
    if is_local:
        if work <= (16 if max_query_len <= 2 else 8):
            return _cdiv(rel_extent - 1, _FA4_BLOCK_N) + 1
        return 5 if work <= 16 else 3 if work <= 32 else 2 if work <= 64 else 1
    return max(1, num_sms // work, min(num_sms // 8, 6 * num_sms // work))


def _patched_plan_decode_attention(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
) -> int:
    return plan_decode_attention_sm90(
        is_local,
        num_reqs,
        max_query_len,
        num_heads,
        num_kv_heads,
        rel_extent,
    )


def apply_fix_decode_attention_plan() -> bool:
    """Patch `plan_decode_attention` across loaded Inkling2 attention modules idempotently."""
    target_names = (_OPS_ATTENTION_MODULE, _ATTENTION_MODULE, _DSPARK_MODULE)
    modules: list[Any] = [sys.modules[name] for name in target_names if name in sys.modules]
    if not modules:
        for name in (_OPS_ATTENTION_MODULE, _ATTENTION_MODULE):
            try:
                modules.append(importlib.import_module(name))
            except ImportError:
                pass

    patched_any = False
    for mod in modules:
        if getattr(mod, "_sm90_patched_plan_decode_attention", False):
            continue
        if not hasattr(mod, "plan_decode_attention"):
            continue
        setattr(mod, "_sm90_orig_plan_decode_attention", getattr(mod, "plan_decode_attention"))
        setattr(mod, "plan_decode_attention", _patched_plan_decode_attention)
        setattr(mod, "_sm90_patched_plan_decode_attention", True)
        patched_any = True
    return patched_any


def _is_sm90_platform(platform: Any) -> bool:
    is_fam = getattr(platform, "is_device_capability_family", None)
    if callable(is_fam):
        try:
            if bool(is_fam(90)):
                return True
        except Exception:
            pass
    is_cap = getattr(platform, "is_device_capability", None)
    if callable(is_cap):
        try:
            if bool(is_cap(90)):
                return True
        except Exception:
            pass
    is_sm120 = False
    if callable(is_fam):
        try:
            is_sm120 = bool(is_fam(120))
        except Exception:
            is_sm120 = False
    if is_sm120:
        return False
    has_cap = getattr(platform, "has_device_capability", None)
    if callable(has_cap):
        try:
            is_sm100 = bool(callable(is_fam) and is_fam(100))
            if bool(has_cap(90)) and not is_sm100:
                return True
        except Exception:
            pass
    return _is_sm90_runtime()


def apply_unlock_sm90_fp8_kv_speculator_config() -> bool:
    """Protect Inkling2 DSpark draft KV as BF16 on SM90 without importing nvidia.model."""
    spec_mod = sys.modules.get(_SPECULATOR_CONFIG_MODULE)
    if spec_mod is None:
        spec_mod = importlib.import_module(_SPECULATOR_CONFIG_MODULE)
    cfg_cls = getattr(spec_mod, "Inkling2DSparkSpeculatorConfig", None)
    if cfg_cls is None:
        return False
    if getattr(cfg_cls, "_sm90_patched_adapt_draft_model_config", False):
        return False

    raw_attr = cfg_cls.__dict__.get("adapt_draft_model_config")
    is_cm = isinstance(raw_attr, classmethod)
    orig_func = raw_attr.__func__ if is_cm else cfg_cls.adapt_draft_model_config

    @classmethod
    def _patched_adapt_draft_model_config(cls: Any, spec: Any) -> None:
        if is_cm:
            orig_func(cls, spec)
        else:
            orig_func(spec)
        platform = getattr(spec_mod, "current_platform", None)
        if platform is None:
            from vllm.platforms import current_platform as platform
        if _is_sm90_platform(platform):
            if spec.kv_cache_dtype is None:
                spec.kv_cache_dtype = "auto"
            elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                raise ValueError("Inkling2 DSpark on SM90 requires BF16 draft KV")

    setattr(cfg_cls, "_sm90_orig_adapt_draft_model_config", raw_attr or orig_func)
    setattr(cfg_cls, "adapt_draft_model_config", _patched_adapt_draft_model_config)
    setattr(cfg_cls, "_sm90_patched_adapt_draft_model_config", True)
    return True


def apply_unlock_sm90_fp8_kv_attention() -> bool:
    """Allow `fp8` / `fp8_e4m3` target KV cache in `Inkling2Attention.__init__` on SM90."""
    attn_mod = sys.modules.get(_ATTENTION_MODULE)
    if attn_mod is None:
        attn_mod = importlib.import_module(_ATTENTION_MODULE)
    attn_cls = getattr(attn_mod, "Inkling2Attention", None)
    if attn_cls is None:
        return False
    if getattr(attn_cls, "_sm90_patched_fp8_kv_init", False):
        return False

    orig_init = attn_cls.__init__

    @functools.wraps(orig_init)
    def _patched_attn_init(self: Any, *args: Any, **kwargs: Any) -> None:
        get_cfg = getattr(attn_mod, "get_current_vllm_config", None)
        if get_cfg is None:
            from vllm.config import get_current_vllm_config as get_cfg
        vllm_cfg = get_cfg()
        cache_cfg = vllm_cfg.cache_config
        orig_cache_dtype = cache_cfg.cache_dtype
        platform = getattr(attn_mod, "current_platform", None)
        if platform is None:
            from vllm.platforms import current_platform as platform
        is_sm120 = False
        is_fam = getattr(platform, "is_device_capability_family", None)
        if callable(is_fam):
            try:
                is_sm120 = bool(is_fam(120))
            except Exception:
                is_sm120 = False
        if orig_cache_dtype in ("fp8", "fp8_e4m3") and not is_sm120:
            cache_cfg.cache_dtype = "bfloat16"
            try:
                orig_init(self, *args, **kwargs)
            finally:
                cache_cfg.cache_dtype = orig_cache_dtype
            self.fp8_kv = True
            return
        orig_init(self, *args, **kwargs)

    setattr(attn_cls, "_sm90_orig_fp8_kv_init", orig_init)
    setattr(attn_cls, "__init__", _patched_attn_init)
    setattr(attn_cls, "_sm90_patched_fp8_kv_init", True)
    return True


def apply_unlock_sm90_fp8_kv() -> bool:
    """Install both SM90 FP8 KV patches (speculator draft guard + target attention init)."""
    patched = False
    has_spec = _SPECULATOR_CONFIG_MODULE in sys.modules
    has_attn = _ATTENTION_MODULE in sys.modules
    if has_spec or not has_attn:
        try:
            patched = apply_unlock_sm90_fp8_kv_speculator_config() or patched
        except ImportError:
            if has_spec:
                raise
    if has_attn or not has_spec:
        try:
            patched = apply_unlock_sm90_fp8_kv_attention() or patched
        except ImportError:
            if has_attn:
                raise
    return patched


def apply_onthefly_rel_bias() -> bool:
    """Replace `Inkling2Attention._attention` with compact-R on-the-fly relative bias on SM90."""
    attn_mod = sys.modules.get(_ATTENTION_MODULE)
    if attn_mod is None:
        attn_mod = importlib.import_module(_ATTENTION_MODULE)
    attn_cls = getattr(attn_mod, "Inkling2Attention", None)
    if attn_cls is None:
        return False
    if getattr(attn_cls, "_sm90_patched_onthefly_rel_bias", False):
        return False

    import torch
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
    from vllm.models.inkling2.nvidia.ops.attention import gate_sink
    from vllm.models.inkling2.nvidia.sconv import conv_metadata

    from ._attention_triton import (
        MODE_OUT_LSE,
        attention_prologue_compact_r,
        rel_attention_onthefly,
        rel_decode_attention_onthefly,
    )

    orig_attention = attn_cls._attention
    orig_attention_unwrapped = getattr(orig_attention, "__wrapped__", orig_attention)

    @eager_break_during_capture
    def _attention_sm90_onthefly(
        self: Any,
        positions: torch.Tensor,
        q: torch.Tensor,
        r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_dynamic: torch.Tensor | None,
        v_dynamic: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        pass_idx: int = 0,
    ) -> None:
        if use_sm100_kernels() or self.d_rel != 16:
            orig_attention_unwrapped(
                self,
                positions,
                q,
                r,
                gate,
                sinks,
                k,
                v,
                k_dynamic,
                v_dynamic,
                tau,
                output,
                pass_idx,
            )
            return

        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        attn_metadata = get_forward_context().attn_metadata
        layer_name, kv_cache = self._pass_cache(pass_idx)
        conv_state = self.conv_states[pass_idx]
        md = None
        if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
            md = attn_metadata[layer_name]
        num_decodes, num_decode_tokens, decode_splits = 0, 0, 0
        if md is not None:
            num_decodes, num_decode_tokens, decode_splits = self._plan_decode(
                md, num_tokens
            )
        clipped_q = q.new_empty(q.shape)
        clipped_r = q.new_empty((num_tokens, self.num_heads, self.d_rel))
        key_cache = value_cache = None
        if md is not None:
            conv_md = conv_metadata(conv_state)
            assert conv_md is not None
            key_cache, value_cache = self._split_kv_cache(kv_cache)
            attention_prologue_compact_r(
                q,
                r.view(num_tokens, self.num_heads, self.d_rel),
                k,
                v,
                self.q_scale,
                self.r_scale,
                tau,
                self.k_sconv.conv_weight,
                self.v_sconv.conv_weight,
                k_dynamic,
                v_dynamic,
                conv_state.kv_cache,
                positions,
                conv_md.block_table,
                conv_md.seq_idx,
                conv_md.slot_mapping,
                conv_md.query_start,
                key_cache,
                value_cache,
                md.slot_mapping,
                clipped_q,
                clipped_r,
                clip_threshold=self.qk_clip,
                rel_threshold=self.rel_clip,
                norm_eps=self.eps,
            )
        rel_proj = self.rel_logits_proj
        if not rel_proj.is_contiguous():
            rel_proj = rel_proj.contiguous()
        if decode_splits:
            assert md is not None and key_cache is not None and value_cache is not None
            mixed = num_decodes < md.seq_lens.shape[0]
            decode_actual_tokens = (
                md.num_decode_tokens if mixed else md.num_actual_tokens
            )
            decode_max_q = (
                min(self.max_decode_query_len, decode_actual_tokens - num_decodes + 1)
                if mixed
                else md.max_query_len
            )
            rel_decode_attention_onthefly(
                clipped_q[:num_decode_tokens],
                key_cache,
                value_cache,
                clipped_r[:num_decode_tokens],
                rel_proj,
                gate[:num_decode_tokens],
                sinks[:num_decode_tokens],
                output[:num_decode_tokens],
                block_table=md.block_table[:num_decodes],
                cache_seqlens=md.seq_lens[:num_decodes],
                cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                max_query_len=decode_max_q,
                num_actual_tokens=decode_actual_tokens,
                softmax_scale=self.scaling,
                is_local=self.is_local,
                num_splits=decode_splits,
            )
        if num_decode_tokens < num_tokens:
            out = q.new_empty(
                (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                dtype=torch.float32,
            )
            lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
            if md is not None:
                assert key_cache is not None and value_cache is not None
                prefill_offset = md.num_decode_tokens if num_decodes else 0
                nt = md.num_actual_tokens - prefill_offset
                cu_seqlens_q = md.query_start_loc[num_decodes:]
                if num_decodes:
                    cu_seqlens_q = cu_seqlens_q - prefill_offset
                if nt > 0 and md.seq_lens.shape[0] > num_decodes:
                    rel_attention_onthefly(
                        clipped_q[num_decode_tokens : num_decode_tokens + nt],
                        key_cache,
                        value_cache,
                        out,
                        lse,
                        clipped_r[num_decode_tokens : num_decode_tokens + nt],
                        rel_proj,
                        block_table=md.block_table[num_decodes:],
                        cache_seqlens=md.seq_lens[num_decodes:],
                        cu_seqlens_q=cu_seqlens_q,
                        max_query_len=md.max_query_len,
                        softmax_scale=self.scaling,
                        window=self.sliding_window if self.is_local else 0,
                        num_splits=1,
                        mode=MODE_OUT_LSE,
                    )
                out[nt:].zero_()
                lse[:, nt:].zero_()
            else:
                out.zero_()
                lse.zero_()
            gate_sink(
                out,
                gate[num_decode_tokens:],
                lse.t(),
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
            )

    setattr(attn_cls, "_sm90_orig_attention", orig_attention)
    setattr(attn_cls, "_attention", _attention_sm90_onthefly)
    setattr(attn_cls, "_sm90_patched_onthefly_rel_bias", True)
    return True


def __getattr__(name: str) -> Any:
    if name in (
        "attention_prologue_compact_r",
        "rel_attention_onthefly",
        "rel_decode_attention_onthefly",
    ):
        from . import _attention_triton

        return cast(Any, getattr(_attention_triton, name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "apply_fix_decode_attention_plan",
    "apply_onthefly_rel_bias",
    "apply_unlock_sm90_fp8_kv",
    "apply_unlock_sm90_fp8_kv_attention",
    "apply_unlock_sm90_fp8_kv_speculator_config",
    "plan_decode_attention_sm90",
]
