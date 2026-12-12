"""SM90 patches for 1-pass target logit softcap and fused DSpark Markov argmax."""

from __future__ import annotations

import functools
import importlib
import inspect
import os
import sys
from typing import Any, Callable, cast

_MODEL_MODULE = "vllm.models.inkling2.nvidia.model"
_DSPARK_MODULE = "vllm.models.inkling2.nvidia.dspark"

_ENV_TARGET_LOGITS_MODE = "INKLING_SM90_TARGET_LOGITS_MODE"
_ENV_SKIP_DSPARK_TANH = "INKLING_SM90_SKIP_DSPARK_TANH"


def _resolve_inplace_softcap_fn() -> Callable[..., Any]:
    from ._logits_triton import inplace_fp32_softcap_

    return inplace_fp32_softcap_


def _resolve_bf16_softcap_fn() -> Callable[..., Any]:
    from ._logits_triton import bf16_to_fp32_softcap

    return bf16_to_fp32_softcap


def _resolve_fused_argmax_fn() -> Callable[..., Any]:
    from ._logits_triton import fused_add_softcap_argmax

    return fused_add_softcap_argmax


def _fn_accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _fn_accepts_valid_cols(fn: Callable[..., Any]) -> bool:
    return _fn_accepts_kwarg(fn, "valid_cols")


def apply_fast_logit_softcap(
    *,
    softcap_fn: Callable[..., Any] | None = None,
    bf16_softcap_fn: Callable[..., Any] | None = None,
) -> bool:
    """Replace 3-pass PyTorch softcap on `Inkling2LogitsProcessor` with 1-pass Triton kernels.

    Also advertises `_sm90_accepts_bf16_head = True` so FP8 LM-head callers can hand off
    BF16 logits directly into fused `bf16_to_fp32_softcap` without an intermediate FP32 copy.
    """
    model_mod = sys.modules.get(_MODEL_MODULE)
    if model_mod is None:
        model_mod = importlib.import_module(_MODEL_MODULE)
    lp_cls = getattr(model_mod, "Inkling2LogitsProcessor", None)
    if lp_cls is None:
        return False
    if getattr(lp_cls, "_sm90_patched_fast_logit_softcap", False):
        return False

    orig_init = lp_cls.__init__
    orig_forward = lp_cls.forward
    fn_cache: list[Callable[..., Any] | None] = [softcap_fn]
    bf16_fn_cache: list[Callable[..., Any] | None] = [bf16_softcap_fn]
    fn_valid_cols_cache: list[bool | None] = [
        _fn_accepts_valid_cols(softcap_fn) if softcap_fn is not None else None
    ]
    if "torch" in sys.modules:
        if fn_cache[0] is None:
            try:
                fn_cache[0] = _resolve_inplace_softcap_fn()
                fn_valid_cols_cache[0] = True
            except ImportError:
                pass
        if bf16_fn_cache[0] is None:
            try:
                bf16_fn_cache[0] = _resolve_bf16_softcap_fn()
            except ImportError:
                pass

    @functools.wraps(orig_init)
    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        sc = getattr(self, "soft_cap", None)
        if sc is not None:
            self._sm90_soft_cap = float(sc)
            self.soft_cap = None
        else:
            self._sm90_soft_cap = None

    @functools.wraps(orig_forward)
    def _patched_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not hasattr(self, "_sm90_soft_cap"):
            sc_attr = getattr(self, "soft_cap", None)
            if sc_attr is not None:
                self._sm90_soft_cap = float(sc_attr)
                self.soft_cap = None
            else:
                self._sm90_soft_cap = None
        soft_cap = self._sm90_soft_cap
        logits = orig_forward(self, *args, **kwargs)
        if logits is None:
            return None

        logits_dtype = getattr(logits, "dtype", None)
        torch_mod = sys.modules.get("torch")
        bf16_dtype = (
            getattr(torch_mod, "bfloat16", None)
            if torch_mod is not None
            else "bfloat16"
        )
        fp32_dtype = (
            getattr(torch_mod, "float32", None)
            if torch_mod is not None
            else "float32"
        )

        org_vocab = getattr(self, "org_vocab_size", None)
        valid_cols: int | None = None
        if (
            isinstance(org_vocab, int)
            and org_vocab > 0
            and hasattr(logits, "shape")
            and len(logits.shape) >= 1
            and org_vocab < int(logits.shape[-1])
        ):
            valid_cols = org_vocab

        mode = os.environ.get(_ENV_TARGET_LOGITS_MODE, "fp32_softcap").strip().lower()

        if bf16_dtype is not None and logits_dtype == bf16_dtype:
            if mode == "bf16_nosoftcap":
                return logits
            if mode == "fp32_nosoftcap" or soft_cap is None:
                target_fp32 = getattr(self, "head_dtype", None) or fp32_dtype
                return logits.to(target_fp32)
            bf16_fn = bf16_fn_cache[0]
            if bf16_fn is None:
                bf16_fn = _resolve_bf16_softcap_fn()
                bf16_fn_cache[0] = bf16_fn
            return bf16_fn(logits, float(soft_cap), valid_cols=valid_cols)

        if mode in ("fp32_nosoftcap", "bf16_nosoftcap"):
            return logits

        if soft_cap is not None:
            fn = fn_cache[0]
            if fn is None:
                fn = _resolve_inplace_softcap_fn()
                fn_cache[0] = fn
                fn_valid_cols_cache[0] = True
            if valid_cols is not None:
                accepts_vc = fn_valid_cols_cache[0]
                if accepts_vc is None:
                    accepts_vc = _fn_accepts_valid_cols(fn)
                    fn_valid_cols_cache[0] = accepts_vc
                if accepts_vc:
                    fn(logits, float(soft_cap), valid_cols=valid_cols)
                else:
                    fn(logits[..., :valid_cols], float(soft_cap))
            else:
                fn(logits, float(soft_cap))
        return logits

    setattr(lp_cls, "_sm90_orig_init", orig_init)
    setattr(lp_cls, "_sm90_orig_forward", orig_forward)
    setattr(lp_cls, "__init__", _patched_init)
    setattr(lp_cls, "forward", _patched_forward)
    setattr(lp_cls, "_sm90_accepts_bf16_head", True)
    setattr(lp_cls, "_sm90_patched_fast_logit_softcap", True)
    return True


def apply_fuse_dspark_markov_argmax(
    *,
    fused_argmax_fn: Callable[..., Any] | None = None,
) -> bool:
    """Replace `Inkling2DSparkModel.markov_argmax` with 2-stage fused add+softcap+argmax at TP=1."""
    dspark_mod = sys.modules.get(_DSPARK_MODULE)
    if dspark_mod is None:
        dspark_mod = importlib.import_module(_DSPARK_MODULE)
    model_cls = getattr(dspark_mod, "Inkling2DSparkModel", None)
    if model_cls is None:
        return False
    if getattr(model_cls, "_sm90_patched_markov_argmax", False):
        return False

    orig_markov_argmax = model_cls.markov_argmax
    fn_cache: list[Callable[..., Any] | None] = [fused_argmax_fn]
    if fn_cache[0] is None and "torch" in sys.modules:
        try:
            fn_cache[0] = _resolve_fused_argmax_fn()
        except ImportError:
            pass

    @functools.wraps(orig_markov_argmax)
    def _patched_markov_argmax(
        self: Any,
        base_logits: Any,
        bias: Any,
    ) -> Any:
        get_tp_size = getattr(dspark_mod, "get_tensor_model_parallel_world_size", None)
        if get_tp_size is None:
            from vllm.distributed import (
                get_tensor_model_parallel_world_size as get_tp_size,
            )
        if get_tp_size() == 1:
            vocab_size = int(self.config.vocab_size)
            if (
                base_logits.ndim == 2
                and bias.shape == base_logits.shape
                and 0 < vocab_size <= base_logits.shape[1]
                and base_logits.stride(1) == 1
                and bias.stride(1) == 1
            ):
                fn = fn_cache[0]
                if fn is None:
                    fn = _resolve_fused_argmax_fn()
                    fn_cache[0] = fn
                softcap = (
                    None
                    if os.environ.get(_ENV_SKIP_DSPARK_TANH) == "1"
                    else self.config.final_logit_softcapping
                )
                return fn(
                    base_logits,
                    bias,
                    softcap,
                    vocab_size,
                )
        return orig_markov_argmax(self, base_logits, bias)

    setattr(model_cls, "_sm90_orig_markov_argmax", orig_markov_argmax)
    setattr(model_cls, "markov_argmax", _patched_markov_argmax)
    setattr(model_cls, "_sm90_patched_markov_argmax", True)
    return True


def __getattr__(name: str) -> Any:
    if name in (
        "inplace_fp32_softcap_",
        "bf16_to_fp32_softcap",
        "fused_add_softcap_argmax",
    ):
        from . import _logits_triton

        return cast(Any, getattr(_logits_triton, name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "apply_fast_logit_softcap",
    "apply_fuse_dspark_markov_argmax",
]
