"""In-process vLLM V1 backends (synchronous LLM and continuous-streaming AsyncLLM)."""

from __future__ import annotations

import asyncio
from collections import deque
import concurrent.futures
from dataclasses import replace
import gc
import inspect
import logging
import os
import queue
import re
import threading
import time
from typing import Any, Iterable, Iterator, Literal, Sequence
import uuid

from ..codecs import (
    CompactTupleV1Codec,
    WireCodecKind,
    detect_model_wire_codec,
    salvage_truncated_ct1,
)
from ..models import ChatPrompt, EncodedRequest, RawGeneration, StopReason, TokenPrompt
from ..planner import WindowBatch
from ..profiles import LoopGuardSpec, ModelProfile, VllmEngineSpec
from ..runtime import GpuMemoryMonitor
from ..sm90 import registry as sm90_registry
from ..sm90.bootstrap import Sm90BootstrapContext
from ..sm90.spec import ENV_FORCE_SM90_FOR_TESTS, SM90_ACTIVE_LOG_PREFIX
from ..tokenization import InklingControlTokens, TokenPromptEncoder, strip_inkling_envelope
from . import CompletedWindow, EngineMetricsSnapshot

logger = logging.getLogger(__name__)

_LOOP_GUARD_MAX_PERIOD = 128
_CT1_FAST_PASS_SHORT_PROMPT_THRESHOLD = 256
_CT1_FAST_PASS_MEDIUM_PROMPT_THRESHOLD = 512
_CT1_FAST_PASS_SHORT_MAX_TOKENS = 128
_CT1_FAST_PASS_MEDIUM_MAX_TOKENS = 256
_CT1_FAST_PASS_LONG_MAX_TOKENS = 512
_CT1_RESCUE_MAX_TOKENS_CAP = 1024
_MOE_KERNEL_RE = re.compile(
    r"(?:Using|Selected|MoE|FusedMoE)[^\n]*?"
    r"(Marlin|Cutlass|Triton|FlashInfer|DeepGemm|MXFP8|Fp8|FP8)[A-Za-z0-9_.-]*",
    re.IGNORECASE,
)
_SM90_ACTIVE_RE = re.compile(re.escape(SM90_ACTIVE_LOG_PREFIX) + r"([0-9a-fA-F]+)")


def assert_inkling_vllm_runtime(expected_arch: str | None) -> None:
    """Verify the installed vLLM registers expected_arch before loading model weights."""
    if expected_arch is None:
        return

    try:
        from vllm.model_executor.models.registry import ModelRegistry
    except ImportError:
        try:
            from vllm.model_executor.models import ModelRegistry  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "Could not import vllm ModelRegistry to verify architecture "
                f"{expected_arch!r}: {exc}"
            ) from exc

    supported = ModelRegistry.get_supported_archs()
    if expected_arch not in supported:
        raise RuntimeError(
            f"Installed vLLM does not register architecture {expected_arch!r}. "
            "Run inside the pinned Inkling vLLM container image."
        )


def _has_cyclic_repeat(
    token_ids: Sequence[int],
    *,
    min_period: int,
    min_repeats: int,
) -> bool:
    n = len(token_ids)
    max_period = min(_LOOP_GUARD_MAX_PERIOD, n // min_repeats)
    if max_period < min_period:
        return False

    for period in range(min_period, max_period + 1):
        tail_start = n - period
        block = token_ids[tail_start:n]
        matched = True
        for rep in range(2, min_repeats + 1):
            seg_start = n - rep * period
            seg_end = seg_start + period
            if token_ids[seg_start:seg_end] != block:
                matched = False
                break
        if matched:
            return True
    return False


def _has_cyclic_repeat_with_optional_stop(
    token_ids: Sequence[int],
    spec: LoopGuardSpec,
    *,
    stop_token_ids: Sequence[int] = (),
) -> bool:
    if _has_cyclic_repeat(
        token_ids,
        min_period=spec.min_period_tokens,
        min_repeats=spec.min_consecutive_repeats,
    ):
        return True
    if stop_token_ids and token_ids:
        stop_set = set(stop_token_ids)
        trimmed_end = len(token_ids)
        while trimmed_end > 0 and token_ids[trimmed_end - 1] in stop_set:
            trimmed_end -= 1
        if 0 < trimmed_end < len(token_ids):
            return _has_cyclic_repeat(
                token_ids[:trimmed_end],
                min_period=spec.min_period_tokens,
                min_repeats=spec.min_consecutive_repeats,
            )
    return False


def _is_vllm_v1() -> bool:
    try:
        import vllm
    except ImportError:
        return False
    return hasattr(vllm, "v1")


def _is_fatal_engine_error(engine: Any, exc: BaseException) -> bool:
    if getattr(engine, "errored", False):
        return True
    return any(
        cls.__name__ in ("EngineDeadError", "MQEngineDeadError")
        for cls in type(exc).__mro__
    )


class LoopGuardLogitsProcessor:
    """Per-request logits processor that forces EOS when a cyclic suffix repeats."""

    def __init__(self, spec: LoopGuardSpec, *, eos_token_id: int) -> None:
        self._min_period = spec.min_period_tokens
        self._min_repeats = spec.min_consecutive_repeats
        self._eos_token_id = eos_token_id
        self._triggered = False

    @property
    def triggered(self) -> bool:
        return self._triggered

    def _has_cyclic_repeat(self, token_ids: Sequence[int]) -> bool:
        return _has_cyclic_repeat(
            token_ids,
            min_period=self._min_period,
            min_repeats=self._min_repeats,
        )

    def __call__(self, token_ids: Sequence[int], logits: Any) -> Any:
        if not self._triggered and self._has_cyclic_repeat(token_ids):
            self._triggered = True

        if self._triggered:
            fill_fn = getattr(logits, "fill_", None)
            if callable(fill_fn):
                fill_fn(float("-inf"))
                logits[self._eos_token_id] = 0.0
            else:
                for idx in range(len(logits)):
                    logits[idx] = float("-inf")
                logits[self._eos_token_id] = 0.0
        return logits


def make_loop_guard_logits_processor(
    spec: LoopGuardSpec,
    *,
    eos_token_id: int,
) -> LoopGuardLogitsProcessor:
    """Build a per-request repetition loop guard logits processor forcing eos_token_id."""
    return LoopGuardLogitsProcessor(spec, eos_token_id=eos_token_id)


class _MoeKernelLogCapture(logging.Handler):
    """Temporary handler attached to vllm logger during engine init to capture kernel & SM90 info."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.selected_kernel: str | None = None
        self.selected_sm90_patch_digest: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if self.selected_kernel is not None and self.selected_sm90_patch_digest is not None:
            return
        try:
            msg = record.getMessage()
        except Exception:
            return
        if self.selected_sm90_patch_digest is None:
            sm90_match = _SM90_ACTIVE_RE.search(msg)
            if sm90_match is not None:
                self.selected_sm90_patch_digest = sm90_match.group(1)
                return
        if SM90_ACTIVE_LOG_PREFIX in msg:
            return
        if self.selected_kernel is None:
            match = _MOE_KERNEL_RE.search(msg)
            if match is not None:
                self.selected_kernel = match.group(0).strip()


def _sampling_params_supports_kwarg(sampling_params_cls: Any, name: str) -> bool:
    struct_fields = getattr(sampling_params_cls, "__struct_fields__", None)
    if isinstance(struct_fields, (tuple, list, set, frozenset)):
        return name in struct_fields
    try:
        sig = inspect.signature(sampling_params_cls)
    except (TypeError, ValueError):
        return isinstance(sampling_params_cls, type) and hasattr(sampling_params_cls, name)
    if name in sig.parameters:
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())


def _get_final_only_output_kind() -> Any | None:
    try:
        from vllm.sampling_params import RequestOutputKind
    except ImportError:
        return None
    return getattr(RequestOutputKind, "FINAL_ONLY", None)


def _can_use_batch_detok(
    token_encoder: TokenPromptEncoder | None,
    loop_guard: LoopGuardSpec,
) -> bool:
    return (
        token_encoder is not None
        and callable(getattr(token_encoder, "decode_output_ids_batch", None))
        and not loop_guard.enabled
    )


def _resolve_active_sm90_digest(
    captured: str | None,
    engine: VllmEngineSpec,
) -> str | None:
    if captured is not None:
        return captured
    if engine.sm90_patches is not None and engine.sm90_patches.enabled:
        active = sm90_registry.get_active_digest()
        if active == engine.sm90_patches.digest():
            return active
    return None


def _batch_decode_window_outputs(
    outputs: Sequence[Any],
    *,
    token_encoder: TokenPromptEncoder | None,
) -> dict[int, str]:
    """Batch-decode completion token IDs via Rust BPE when vLLM skipped detokenization."""
    if token_encoder is None:
        return {}
    decode_fn = getattr(token_encoder, "decode_output_ids_batch", None)
    if not callable(decode_fn):
        return {}

    indices: list[int] = []
    token_batches: list[Sequence[int]] = []
    for idx, output in enumerate(outputs):
        if output is None:
            continue
        completions = getattr(output, "outputs", None)
        if not completions:
            continue
        comp = completions[0]
        raw_text = getattr(comp, "text", None)
        if isinstance(raw_text, str) and raw_text:
            continue
        comp_token_ids = getattr(comp, "token_ids", None)
        if comp_token_ids:
            indices.append(idx)
            token_batches.append(comp_token_ids)

    if not indices:
        return {}

    decoded_texts = decode_fn(token_batches)
    return dict(zip(indices, decoded_texts, strict=True))


def _build_engine_kwargs(
    *,
    profile: ModelProfile,
    engine: VllmEngineSpec,
    model_path_or_repo: str | None,
    max_model_len: int | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model_path_or_repo or profile.model_repo,
        "dtype": engine.dtype,
        "max_model_len": max_model_len if max_model_len is not None else profile.budget.max_model_len,
        "gpu_memory_utilization": engine.gpu_memory_utilization,
        "tensor_parallel_size": engine.tensor_parallel_size,
        "max_num_seqs": engine.max_num_seqs,
        "max_num_batched_tokens": engine.max_num_batched_tokens,
        "enable_prefix_caching": engine.enable_prefix_caching,
        "enforce_eager": engine.enforce_eager,
        "seed": engine.seed,
    }
    if engine.language_model_only:
        kwargs["language_model_only"] = True
    if engine.kv_cache_dtype != "auto":
        kwargs["kv_cache_dtype"] = engine.kv_cache_dtype
    comp_cfg = engine.compilation_config_dict()
    if comp_cfg is not None:
        kwargs["compilation_config"] = comp_cfg
    if engine.speculative is not None:
        kwargs["speculative_config"] = engine.speculative.to_vllm_dict()
    return kwargs


def _import_vllm_prompt_types() -> tuple[Any, Any]:
    import vllm

    sampling_params_cls = vllm.SamplingParams
    try:
        from vllm.inputs import TokensPrompt as tokens_prompt_cls
    except ImportError:
        tokens_prompt_cls = getattr(vllm, "TokensPrompt")
    return tokens_prompt_cls, sampling_params_cls


def _build_prompt_input(req: EncodedRequest, tokens_prompt_cls: Any) -> Any:
    if isinstance(req.prompt, TokenPrompt):
        return tokens_prompt_cls(prompt_token_ids=list(req.prompt.token_ids))
    if isinstance(req.prompt, ChatPrompt):
        raise TypeError(
            "Offline vLLM backend requires TokenPrompt inputs; configure a TokenPromptEncoder "
            "or select an online chat backend"
        )
    raise TypeError(f"Unsupported prompt type: {type(req.prompt).__name__}")


def _eos_id_for_request(req: EncodedRequest) -> int:
    if req.prompt.stop_token_ids:
        return req.prompt.stop_token_ids[0]
    return int(InklingControlTokens.END_MESSAGE)


def _ct1_fast_pass_max_tokens(req: EncodedRequest) -> int:
    """Quantize CT1 Pass-1 max_tokens into buckets (default proportional 80/128/224/352/512; optional legacy 128/256/512)."""
    prompt_len = req.prompt_token_count or 0
    if os.environ.get("INKLING_CT1_PROPORTIONAL_PASS1", "1") != "0":
        body = max(8, prompt_len - 64)
        if body <= 24:
            cap = 80
        elif body <= 48:
            cap = 128
        elif body <= 96:
            cap = 224
        elif body <= 192:
            cap = 352
        else:
            cap = 512
    elif prompt_len <= _CT1_FAST_PASS_SHORT_PROMPT_THRESHOLD:
        cap = _CT1_FAST_PASS_SHORT_MAX_TOKENS
    elif prompt_len <= _CT1_FAST_PASS_MEDIUM_PROMPT_THRESHOLD:
        cap = _CT1_FAST_PASS_MEDIUM_MAX_TOKENS
    else:
        cap = _CT1_FAST_PASS_LONG_MAX_TOKENS
    if req.temperature == 0.0 and req.max_tokens > cap:
        return cap
    return req.max_tokens


def _has_duplicate_or_restarted_ct1_record(raw_text: str) -> bool:
    """Detect repeated or restarted top-level CT1 funder records in truncated output."""
    s = raw_text.lstrip()
    if not s.startswith("["):
        return False

    depth = 1
    in_quote = False
    escaped = False
    rec_start: int | None = None
    seen_records: set[str] = set()

    for idx in range(1, len(s)):
        ch = s[idx]
        if in_quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
        elif ch == "[":
            depth += 1
            if depth == 2:
                rec_start = idx
        elif ch == "]":
            depth -= 1
            if depth == 1 and rec_start is not None:
                rec = s[rec_start : idx + 1]
                rec_start = None
                if len(rec) >= 12 and rec in seen_records:
                    return True
                seen_records.add(rec)
            elif depth == 0:
                break

    if rec_start is not None and seen_records:
        tail = s[rec_start:]
        if (len(tail) >= 48 or ("];[[" in tail and len(tail) >= 32)) and any(
            rec.startswith(tail) for rec in seen_records
        ):
            return True
    return False


def _has_greedy_tail_loop(raw_text: str) -> bool:
    """Detect duplicate/restarted CT1 records or periodic trailing character loops."""
    if _has_duplicate_or_restarted_ct1_record(raw_text):
        return True
    n = len(raw_text)
    if n < 24:
        return False
    for period in range(1, n // 2 + 1):
        if period < 12:
            reps = 4
            min_span = 24
        elif period < 20:
            reps = 3
            min_span = 36
        else:
            reps = 2
            min_span = 40
        span = period * reps
        if span > n or span < min_span:
            continue
        if raw_text[n - span : n] == raw_text[n - period : n] * reps:
            return True
    return False


def _ct1_rescue_max_tokens(req: EncodedRequest) -> int:
    """Return statement-proportional bucketed Pass-2 max_tokens (capped at 1024)."""
    prompt_len = req.prompt_token_count or 0
    if 0 < prompt_len <= _CT1_FAST_PASS_MEDIUM_PROMPT_THRESHOLD:
        body_tokens = max(8, prompt_len - 64)
        plausible = 3 * body_tokens + 32
        if plausible <= _CT1_FAST_PASS_SHORT_MAX_TOKENS:
            cap = _CT1_FAST_PASS_SHORT_MAX_TOKENS
        elif plausible <= 256:
            cap = 256
        elif plausible <= 512:
            cap = 512
        else:
            cap = _CT1_RESCUE_MAX_TOKENS_CAP
        return min(req.max_tokens, cap)
    return min(req.max_tokens, _CT1_RESCUE_MAX_TOKENS_CAP)


def _is_valid_ct1_text(raw_text: str) -> bool:
    """Return True iff raw_text strictly decodes as valid CT1 output."""
    try:
        CompactTupleV1Codec.decode_to_dicts(raw_text)
    except ValueError:
        return False
    return True


def _needs_ct1_rescue(
    req: EncodedRequest,
    gen: RawGeneration,
    fast_max_tokens: int,
) -> bool:
    """Return True iff Pass-1 is a clean non-looping truncated output needing pure-greedy Pass-2."""
    if gen.error is not None or gen.stop_reason == "error":
        return False
    return (
        gen.stop_reason == "length"
        and _ct1_rescue_max_tokens(req) > fast_max_tokens
        and not _has_greedy_tail_loop(gen.raw_text)
    )


def _triage_ct1_pass1_generations(
    requests: Sequence[EncodedRequest],
    gens: list[RawGeneration],
    fast_max_tokens_list: Sequence[int],
) -> list[int]:
    """Salvage loops/syntax errors on CPU immediately; return indices needing pure-greedy Pass-2."""
    rescue_indices: list[int] = []
    for idx, (req, gen, fast_max) in enumerate(
        zip(requests, gens, fast_max_tokens_list, strict=True)
    ):
        if gen.error is not None or gen.stop_reason == "error":
            continue
        rescue_cap = _ct1_rescue_max_tokens(req)
        truncated_under_fast_cap = gen.stop_reason == "length" and req.max_tokens > fast_max
        if _is_valid_ct1_text(gen.raw_text) and not truncated_under_fast_cap:
            continue
        if (
            truncated_under_fast_cap
            and rescue_cap > fast_max
            and not _has_greedy_tail_loop(gen.raw_text)
        ):
            rescue_indices.append(idx)
        else:
            salvaged = salvage_truncated_ct1(gen.raw_text)
            if salvaged is not None:
                gens[idx] = RawGeneration(
                    unique_idx=gen.unique_idx,
                    raw_text=salvaged,
                    error=None,
                    stop_reason=gen.stop_reason,
                    latency_ms=gen.latency_ms,
                    prompt_tokens=gen.prompt_tokens,
                    completion_tokens=gen.completion_tokens,
                )
    return rescue_indices


def _finalize_ct1_rescued_generation(
    orig_req: EncodedRequest,
    gen1: RawGeneration,
    gen2: RawGeneration,
) -> RawGeneration:
    """Combine CT1 Pass-1 and Pass-2 results, falling back to valid prefix salvage or raw text."""
    total_completion_tokens = gen1.completion_tokens + gen2.completion_tokens
    total_latency_ms = gen1.latency_ms + gen2.latency_ms
    gen2_ok = gen2.error is None and gen2.stop_reason != "error"
    if gen2_ok and _is_valid_ct1_text(gen2.raw_text):
        return RawGeneration(
            unique_idx=orig_req.unique_idx,
            raw_text=gen2.raw_text,
            error=None,
            stop_reason=gen2.stop_reason,
            latency_ms=total_latency_ms,
            prompt_tokens=orig_req.prompt_token_count,
            completion_tokens=total_completion_tokens,
        )

    salvaged = (
        salvage_truncated_ct1(gen2.raw_text) if gen2_ok else None
    ) or salvage_truncated_ct1(gen1.raw_text)
    final_raw = salvaged if salvaged is not None else (gen2.raw_text if gen2_ok else gen1.raw_text)
    final_stop_reason: StopReason = gen2.stop_reason if gen2_ok else gen1.stop_reason
    return RawGeneration(
        unique_idx=orig_req.unique_idx,
        raw_text=final_raw,
        error=None,
        stop_reason=final_stop_reason,
        latency_ms=total_latency_ms,
        prompt_tokens=orig_req.prompt_token_count,
        completion_tokens=total_completion_tokens,
    )


def _make_ct1_rescue_sampling_params_one(
    req: EncodedRequest,
    *,
    sampling_params_cls: Any,
    detokenize: bool | None = None,
    output_kind: Any | None = None,
) -> Any:
    """Build pure-greedy Pass-2 SamplingParams (no repetition_penalty, no temp override)."""
    sp_kwargs: dict[str, Any] = {
        "temperature": req.temperature,
        "max_tokens": _ct1_rescue_max_tokens(req),
        "stop_token_ids": list(req.prompt.stop_token_ids),
        "skip_special_tokens": False,
    }
    if detokenize is not None:
        sp_kwargs["detokenize"] = detokenize
    if output_kind is not None:
        sp_kwargs["output_kind"] = output_kind
    return sampling_params_cls(**sp_kwargs)


def _build_ct1_rescue_sampling_params_for_window(
    requests: Sequence[EncodedRequest],
    *,
    sampling_params_cls: Any,
    detokenize: bool | None = None,
) -> Any:
    """Return uniform SamplingParams or a pooled per-request list for pure-greedy CT1 Pass-2 continuation."""
    sp_cache: dict[tuple[Any, ...], Any] = {}
    params_list: list[Any] = []
    for req in requests:
        key = (req.temperature, _ct1_rescue_max_tokens(req), req.prompt.stop_token_ids)
        sp = sp_cache.get(key)
        if sp is None:
            sp = _make_ct1_rescue_sampling_params_one(
                req,
                sampling_params_cls=sampling_params_cls,
                detokenize=detokenize,
            )
            sp_cache[key] = sp
        params_list.append(sp)
    if len(sp_cache) == 1:
        return params_list[0]
    return params_list


def _build_sampling_params_for_window(
    requests: Sequence[EncodedRequest],
    *,
    loop_guard: LoopGuardSpec,
    sampling_params_cls: Any,
    use_logits_processor: bool | None = None,
    detokenize: bool | None = None,
    max_tokens_overrides: Sequence[int] | None = None,
) -> tuple[Any, list[LoopGuardLogitsProcessor | None]]:
    """Return (uniform_or_list_sampling_params, per_request_loop_guards)."""
    if max_tokens_overrides is not None and len(max_tokens_overrides) != len(requests):
        raise ValueError(
            f"max_tokens_overrides length ({len(max_tokens_overrides)}) "
            f"must match requests length ({len(requests)})"
        )
    eff_max_tokens = (
        list(max_tokens_overrides)
        if max_tokens_overrides is not None
        else [req.max_tokens for req in requests]
    )

    extra_sp_kwargs: dict[str, Any] = {}
    if detokenize is not None:
        extra_sp_kwargs["detokenize"] = detokenize

    attach_lp = (
        (loop_guard.enabled and not _is_vllm_v1())
        if use_logits_processor is None
        else (loop_guard.enabled and use_logits_processor)
    )
    if attach_lp:
        params_list: list[Any] = []
        guards: list[LoopGuardLogitsProcessor | None] = []
        for req, max_tok in zip(requests, eff_max_tokens, strict=True):
            guard = make_loop_guard_logits_processor(
                loop_guard,
                eos_token_id=_eos_id_for_request(req),
            )
            guards.append(guard)
            params_list.append(
                sampling_params_cls(
                    temperature=req.temperature,
                    max_tokens=max_tok,
                    stop_token_ids=list(req.prompt.stop_token_ids),
                    skip_special_tokens=False,
                    logits_processors=[guard],
                    **extra_sp_kwargs,
                )
            )
        return params_list, guards

    guards = [None] * len(requests)
    sp_cache: dict[tuple[Any, ...], Any] = {}
    params_list = []
    for req, max_tok in zip(requests, eff_max_tokens, strict=True):
        key = (req.temperature, max_tok, req.prompt.stop_token_ids)
        sp = sp_cache.get(key)
        if sp is None:
            sp = sampling_params_cls(
                temperature=req.temperature,
                max_tokens=max_tok,
                stop_token_ids=list(req.prompt.stop_token_ids),
                skip_special_tokens=False,
                **extra_sp_kwargs,
            )
            sp_cache[key] = sp
        params_list.append(sp)
    if len(sp_cache) == 1:
        return params_list[0], guards
    return params_list, guards


def _output_to_raw_generation(
    req: EncodedRequest,
    output: Any,
    *,
    uses_inkling_envelope: bool,
    loop_guard: LoopGuardLogitsProcessor | None,
    loop_guard_spec: LoopGuardSpec | None = None,
    fallback_latency_ms: float,
    decoded_text_override: str | None = None,
) -> RawGeneration:
    completions = getattr(output, "outputs", None)
    if not completions:
        return RawGeneration(
            unique_idx=req.unique_idx,
            raw_text="",
            error="EngineError: vLLM returned empty outputs list",
            stop_reason="error",
            latency_ms=fallback_latency_ms,
            prompt_tokens=req.prompt_token_count,
            completion_tokens=0,
        )

    comp = completions[0]
    if decoded_text_override is not None:
        raw_text = decoded_text_override
    else:
        raw_text = comp.text if isinstance(comp.text, str) else ""
        if uses_inkling_envelope:
            raw_text = strip_inkling_envelope(raw_text)

    prompt_token_ids = getattr(output, "prompt_token_ids", None)
    prompt_tokens = (
        len(prompt_token_ids) if prompt_token_ids is not None else req.prompt_token_count
    )
    comp_token_ids = getattr(comp, "token_ids", None)
    completion_tokens = len(comp_token_ids) if comp_token_ids is not None else 0

    guard_triggered = bool(loop_guard is not None and loop_guard.triggered)
    if (
        not guard_triggered
        and loop_guard_spec is not None
        and loop_guard_spec.enabled
        and comp_token_ids is not None
    ):
        guard_triggered = _has_cyclic_repeat_with_optional_stop(
            comp_token_ids,
            loop_guard_spec,
            stop_token_ids=req.prompt.stop_token_ids,
        )

    if guard_triggered:
        stop_reason: StopReason = "loop_guard"
    elif getattr(comp, "finish_reason", None) == "length":
        stop_reason = "length"
    else:
        stop_reason = "stop"

    latency_ms = fallback_latency_ms
    metrics = getattr(output, "metrics", None)
    if metrics is not None:
        arrival = getattr(metrics, "arrival_time", None)
        finished = getattr(metrics, "finished_time", None)
        if (
            isinstance(arrival, (int, float))
            and isinstance(finished, (int, float))
            and finished >= arrival
        ):
            latency_ms = (finished - arrival) * 1000.0

    return RawGeneration(
        unique_idx=req.unique_idx,
        raw_text=raw_text,
        error=None,
        stop_reason=stop_reason,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def _warmup_sm90_jit_kernels(llm: Any, engine: VllmEngineSpec) -> None:
    """Pre-compile speculative decode and SM90 TMA Triton kernels during open(), then clear APC."""
    explicitly_disabled = (
        engine.sm90_patches is not None
        and not engine.sm90_patches.enabled
        and engine.speculative is None
    )
    if (
        explicitly_disabled
        or os.environ.get(ENV_FORCE_SM90_FOR_TESTS) == "1"
        or not sm90_registry._is_sm90_runtime()
    ):
        return
    gen_fn = getattr(llm, "generate", None)
    if not callable(gen_fn):
        return
    try:
        tokens_prompt_cls, sampling_params_cls = _import_vllm_prompt_types()
        n_warm = min(2048, max(1, int(engine.max_num_seqs)))
        prompts = [
            tokens_prompt_cls(
                prompt_token_ids=[
                    200 + (i % 64),
                    300 + (i // 64),
                    *(400 + ((i * 7 + j) % 512) for j in range(14)),
                ]
            )
            for i in range(n_warm)
        ]
        sp_kwargs_24: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": 24,
            "skip_special_tokens": False,
        }
        if _sampling_params_supports_kwarg(sampling_params_cls, "detokenize"):
            sp_kwargs_24["detokenize"] = False
        if _sampling_params_supports_kwarg(sampling_params_cls, "ignore_eos"):
            sp_kwargs_24["ignore_eos"] = True
        sp_24 = sampling_params_cls(**sp_kwargs_24)
        if n_warm >= 2:
            sp_16 = sampling_params_cls(**{**sp_kwargs_24, "max_tokens": 16})
            sp_arg: Any = [sp_24 if (i & 1) == 0 else sp_16 for i in range(n_warm)]
        else:
            sp_arg = sp_24
        gen_fn(prompts, sp_arg, use_tqdm=False)
        reset_fn = getattr(llm, "reset_prefix_cache", None)
        if callable(reset_fn):
            reset_fn()
    except Exception:
        logger.warning("SM90 JIT kernel warmup failed during open()", exc_info=True)


class OfflineVllmBackend:
    """In-process synchronous vllm.LLM backend using direct TokensPrompt inputs."""

    def __init__(
        self,
        *,
        profile: ModelProfile,
        engine: VllmEngineSpec | None = None,
        model_path_or_repo: str | None = None,
        max_model_len: int | None = None,
        token_encoder: TokenPromptEncoder | None = None,
    ) -> None:
        self._profile = profile
        self._engine = engine if engine is not None else profile.engine
        self._model_path_or_repo = model_path_or_repo
        self._max_model_len = max_model_len
        self._token_encoder = token_encoder
        self._wire_codec: WireCodecKind = detect_model_wire_codec(
            self._model_path_or_repo,
            self._profile.wire_codec,
        )
        self._llm: Any | None = None
        self._monitor: GpuMemoryMonitor | None = None
        self._engine_version: str = "unknown"
        self._model_load_seconds: float = 0.0
        self._selected_moe_kernel: str | None = None
        self._selected_sm90_patch_digest: str | None = None
        self._gpu_name: str = "unknown"
        self._peak_gpu_memory_mb: float = 0.0
        self._last_window_stats: dict[str, Any] = {}
        self._total_window_stats: dict[str, Any] = {
            "pass1_ms": 0.0,
            "rescue_ms": 0.0,
            "n_requests": 0,
            "n_rescue": 0,
            "n_length_pass1": 0,
            "n_windows": 0,
        }

    def open(self) -> None:
        if self._llm is not None:
            return

        set_inproc = (
            os.environ.get("INKLING_VLLM_INPROC") == "1"
            and "VLLM_ENABLE_V1_MULTIPROCESSING" not in os.environ
        )
        if set_inproc:
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        try:
            import vllm
            from vllm import LLM

            assert_inkling_vllm_runtime(self._profile.expected_vllm_architecture)
            self._engine_version = str(getattr(vllm, "__version__", "unknown"))

            kwargs = _build_engine_kwargs(
                profile=self._profile,
                engine=self._engine,
                model_path_or_repo=self._model_path_or_repo,
                max_model_len=self._max_model_len,
            )

            self._monitor = GpuMemoryMonitor()
            self._monitor.start()

            vllm_logger = logging.getLogger("vllm")
            log_capture = _MoeKernelLogCapture()
            vllm_logger.addHandler(log_capture)
            t0 = time.perf_counter()
            try:
                with Sm90BootstrapContext(self._engine.sm90_patches):
                    self._llm = LLM(**kwargs)
                _warmup_sm90_jit_kernels(self._llm, self._engine)
            except BaseException:
                self._monitor.stop()
                self._monitor = None
                raise
            finally:
                vllm_logger.removeHandler(log_capture)
        finally:
            if set_inproc:
                os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)

        self._model_load_seconds = time.perf_counter() - t0
        self._selected_moe_kernel = log_capture.selected_kernel
        self._selected_sm90_patch_digest = _resolve_active_sm90_digest(
            log_capture.selected_sm90_patch_digest,
            self._engine,
        )
        self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._gpu_name = self._monitor.gpu_name
            self._peak_gpu_memory_mb = self._monitor.peak_memory_mb
            self._monitor = None

        llm = self._llm
        self._llm = None
        if llm is not None:
            llm_engine = getattr(llm, "llm_engine", None)
            engine_core = getattr(llm_engine, "engine_core", None)
            shutdown = getattr(engine_core, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    logger.warning("Offline vLLM engine_core shutdown failed", exc_info=True)
            del llm
            gc.collect()

    def __enter__(self) -> OfflineVllmBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        if self._llm is None:
            raise RuntimeError("OfflineVllmBackend is not open; call open() before generate_windows()")

        tokens_prompt_cls, sampling_params_cls = _import_vllm_prompt_types()
        uses_inkling = self._profile.uses_inkling_envelope
        is_ct1 = self._wire_codec == "ct1"
        detokenize_arg = (
            False
            if (
                _can_use_batch_detok(self._token_encoder, self._engine.loop_guard)
                and _sampling_params_supports_kwarg(sampling_params_cls, "detokenize")
            )
            else None
        )

        for batch in windows:
            if not batch.requests:
                self._last_window_stats = {
                    "pass1_ms": 0.0,
                    "rescue_ms": 0.0,
                    "n_requests": 0,
                    "n_rescue": 0,
                    "n_length_pass1": 0,
                }
                yield CompletedWindow(window_seq=batch.window_seq, generations=())
                continue

            prompts = [_build_prompt_input(req, tokens_prompt_cls) for req in batch.requests]
            fast_max_tokens_list = (
                [_ct1_fast_pass_max_tokens(req) for req in batch.requests] if is_ct1 else None
            )
            sampling_params, guards = _build_sampling_params_for_window(
                batch.requests,
                loop_guard=self._engine.loop_guard,
                sampling_params_cls=sampling_params_cls,
                detokenize=detokenize_arg,
                max_tokens_overrides=fast_max_tokens_list,
            )

            t0 = time.perf_counter()
            outputs = self._llm.generate(prompts, sampling_params, use_tqdm=False)
            window_ms = (time.perf_counter() - t0) * 1000.0
            per_req_ms = window_ms / max(1, len(batch.requests))

            if self._monitor is not None:
                self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

            if len(outputs) != len(batch.requests):
                raise RuntimeError(
                    f"vLLM returned {len(outputs)} outputs for {len(batch.requests)} requests "
                    f"in window {batch.window_seq}"
                )

            decoded_overrides = _batch_decode_window_outputs(
                outputs,
                token_encoder=self._token_encoder,
            )
            gens_list = [
                _output_to_raw_generation(
                    req,
                    out,
                    uses_inkling_envelope=uses_inkling,
                    loop_guard=guard,
                    loop_guard_spec=self._engine.loop_guard,
                    fallback_latency_ms=per_req_ms,
                    decoded_text_override=decoded_overrides.get(idx),
                )
                for idx, (req, out, guard) in enumerate(
                    zip(batch.requests, outputs, guards, strict=True)
                )
            ]

            n_length_pass1 = sum(1 for g in gens_list if g.stop_reason == "length")
            rescue_ms = 0.0
            n_rescue = 0

            if is_ct1:
                assert fast_max_tokens_list is not None
                rescue_indices = _triage_ct1_pass1_generations(
                    batch.requests,
                    gens_list,
                    fast_max_tokens_list,
                )
                n_rescue = len(rescue_indices)
                if rescue_indices:
                    rescue_requests = [batch.requests[i] for i in rescue_indices]
                    rescue_prompts = [prompts[i] for i in rescue_indices]
                    rescue_sp = _build_ct1_rescue_sampling_params_for_window(
                        rescue_requests,
                        sampling_params_cls=sampling_params_cls,
                        detokenize=detokenize_arg,
                    )

                    t_rescue = time.perf_counter()
                    rescue_outputs = self._llm.generate(
                        rescue_prompts,
                        rescue_sp,
                        use_tqdm=False,
                    )
                    rescue_ms = (time.perf_counter() - t_rescue) * 1000.0
                    rescue_per_req_ms = rescue_ms / max(1, len(rescue_requests))

                    if self._monitor is not None:
                        self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

                    if len(rescue_outputs) != len(rescue_requests):
                        raise RuntimeError(
                            f"vLLM returned {len(rescue_outputs)} rescue outputs for "
                            f"{len(rescue_requests)} requests in window {batch.window_seq}"
                        )

                    rescue_decoded = _batch_decode_window_outputs(
                        rescue_outputs,
                        token_encoder=self._token_encoder,
                    )
                    for r_idx, (orig_idx, req, out) in enumerate(
                        zip(rescue_indices, rescue_requests, rescue_outputs, strict=True)
                    ):
                        gen2 = _output_to_raw_generation(
                            req,
                            out,
                            uses_inkling_envelope=uses_inkling,
                            loop_guard=None,
                            loop_guard_spec=None,
                            fallback_latency_ms=rescue_per_req_ms,
                            decoded_text_override=rescue_decoded.get(r_idx),
                        )
                        gens_list[orig_idx] = _finalize_ct1_rescued_generation(
                            req, gens_list[orig_idx], gen2
                        )

            self._last_window_stats = {
                "pass1_ms": window_ms,
                "rescue_ms": rescue_ms,
                "n_requests": len(batch.requests),
                "n_rescue": n_rescue,
                "n_length_pass1": n_length_pass1,
            }
            self._total_window_stats["pass1_ms"] += window_ms
            self._total_window_stats["rescue_ms"] += rescue_ms
            self._total_window_stats["n_requests"] += len(batch.requests)
            self._total_window_stats["n_rescue"] += n_rescue
            self._total_window_stats["n_length_pass1"] += n_length_pass1
            self._total_window_stats["n_windows"] += 1

            yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens_list))

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        if self._monitor is not None:
            self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()
        return EngineMetricsSnapshot(
            backend_kind="offline",
            engine_version=self._engine_version,
            gpu_name=self._gpu_name,
            peak_gpu_memory_mb=self._peak_gpu_memory_mb,
            model_load_seconds=self._model_load_seconds,
            selected_moe_kernel=self._selected_moe_kernel,
            selected_sm90_patch_digest=self._selected_sm90_patch_digest,
        )


_DONE_SENTINEL = object()


class _AsyncRunnerError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class OfflineVllmAsyncBackend:
    """Continuous-streaming in-process backend backed by vLLM V1 AsyncLLM."""

    def __init__(
        self,
        *,
        profile: ModelProfile,
        engine: VllmEngineSpec | None = None,
        model_path_or_repo: str | None = None,
        max_model_len: int | None = None,
        max_in_flight_windows: int = 3,
        token_encoder: TokenPromptEncoder | None = None,
    ) -> None:
        if max_in_flight_windows <= 0:
            raise ValueError("max_in_flight_windows must be positive")
        self._profile = profile
        self._engine = engine if engine is not None else profile.engine
        self._model_path_or_repo = model_path_or_repo
        self._max_model_len = max_model_len
        self._max_in_flight_windows = max_in_flight_windows
        self._token_encoder = token_encoder
        self._wire_codec: WireCodecKind = detect_model_wire_codec(
            self._model_path_or_repo,
            self._profile.wire_codec,
        )
        self._async_llm: Any | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._monitor: GpuMemoryMonitor | None = None
        self._engine_version: str = "unknown"
        self._model_load_seconds: float = 0.0
        self._selected_moe_kernel: str | None = None
        self._selected_sm90_patch_digest: str | None = None
        self._gpu_name: str = "unknown"
        self._peak_gpu_memory_mb: float = 0.0
        self._last_window_stats: dict[str, Any] = {}
        self._total_window_stats: dict[str, Any] = {
            "pass1_ms": 0.0,
            "rescue_ms": 0.0,
            "n_requests": 0,
            "n_rescue": 0,
            "n_length_pass1": 0,
            "n_windows": 0,
        }

    def _start_loop_thread(self) -> asyncio.AbstractEventLoop:
        loop_ready = threading.Event()
        holder: dict[str, Any] = {"loop": None}

        def _loop_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            holder["loop"] = loop
            loop_ready.set()
            try:
                loop.run_forever()
            finally:
                try:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:
                    logger.warning("Error cleaning up AsyncLLM event loop", exc_info=True)
                finally:
                    loop.close()

        thread = threading.Thread(
            target=_loop_main,
            name="vllm-async-engine-loop",
            daemon=True,
        )
        thread.start()
        loop_ready.wait()
        loop = holder["loop"]
        assert isinstance(loop, asyncio.AbstractEventLoop)
        self._loop = loop
        self._loop_thread = thread
        return loop

    def _stop_loop_thread(self) -> None:
        loop = self._loop
        thread = self._loop_thread
        self._loop = None
        self._loop_thread = None
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=10.0)

    def open(self) -> None:
        if self._async_llm is not None:
            return

        import vllm

        assert_inkling_vllm_runtime(self._profile.expected_vllm_architecture)
        self._engine_version = str(getattr(vllm, "__version__", "unknown"))

        try:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
        except ImportError as exc:
            raise RuntimeError(
                "Installed vLLM build lacks vllm.v1.engine.async_llm.AsyncLLM; "
                "use --backend offline instead"
            ) from exc

        from_engine_args = getattr(AsyncLLM, "from_engine_args", None)
        if not callable(from_engine_args):
            raise RuntimeError(
                "AsyncLLM.from_engine_args is unavailable in this vLLM build; "
                "use --backend offline instead"
            )

        kwargs = _build_engine_kwargs(
            profile=self._profile,
            engine=self._engine,
            model_path_or_repo=self._model_path_or_repo,
            max_model_len=self._max_model_len,
        )

        self._monitor = GpuMemoryMonitor()
        self._monitor.start()

        vllm_logger = logging.getLogger("vllm")
        log_capture = _MoeKernelLogCapture()
        vllm_logger.addHandler(log_capture)
        t0 = time.perf_counter()
        loop = self._start_loop_thread()

        async def _init_engine() -> Any:
            engine_args = AsyncEngineArgs(**kwargs)
            return from_engine_args(engine_args)

        try:
            with Sm90BootstrapContext(self._engine.sm90_patches):
                self._async_llm = asyncio.run_coroutine_threadsafe(_init_engine(), loop).result()
        except BaseException:
            self._monitor.stop()
            self._monitor = None
            self._stop_loop_thread()
            raise
        finally:
            vllm_logger.removeHandler(log_capture)

        self._model_load_seconds = time.perf_counter() - t0
        self._selected_moe_kernel = log_capture.selected_kernel
        self._selected_sm90_patch_digest = _resolve_active_sm90_digest(
            log_capture.selected_sm90_patch_digest,
            self._engine,
        )
        self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._gpu_name = self._monitor.gpu_name
            self._peak_gpu_memory_mb = self._monitor.peak_memory_mb
            self._monitor = None

        engine = self._async_llm
        self._async_llm = None
        try:
            if engine is not None:
                shutdown = getattr(engine, "shutdown", None)
                if callable(shutdown):
                    loop = self._loop
                    thread = self._loop_thread

                    async def _shutdown_engine() -> None:
                        res = shutdown()
                        if asyncio.iscoroutine(res):
                            await res

                    if (
                        loop is not None
                        and not loop.is_closed()
                        and thread is not None
                        and thread.is_alive()
                    ):
                        try:
                            asyncio.run_coroutine_threadsafe(
                                _shutdown_engine(), loop
                            ).result(timeout=30.0)
                        except Exception:
                            logger.warning(
                                "AsyncLLM shutdown failed on persistent loop",
                                exc_info=True,
                            )
                    else:
                        try:
                            res = shutdown()
                            if asyncio.iscoroutine(res):
                                asyncio.run(res)
                        except Exception:
                            logger.warning("AsyncLLM shutdown failed", exc_info=True)
                del engine
                gc.collect()
        finally:
            self._stop_loop_thread()

    def __enter__(self) -> OfflineVllmAsyncBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        if self._async_llm is None or self._loop is None or self._loop.is_closed():
            raise RuntimeError(
                "OfflineVllmAsyncBackend is not open; call open() before generate_windows()"
            )

        tokens_prompt_cls, sampling_params_cls = _import_vllm_prompt_types()
        out_q: queue.Queue[Any] = queue.Queue()
        stop_flag = threading.Event()
        task_ready = threading.Event()
        task_holder: dict[str, Any] = {"task": None}
        loop = self._loop

        async def _run_driver() -> None:
            task_holder["task"] = asyncio.current_task()
            task_ready.set()
            try:
                if stop_flag.is_set():
                    return
                await self._drive_async(
                    windows=windows,
                    out_q=out_q,
                    stop_flag=stop_flag,
                    tokens_prompt_cls=tokens_prompt_cls,
                    sampling_params_cls=sampling_params_cls,
                )
            except asyncio.CancelledError:
                if not stop_flag.is_set():
                    out_q.put(_AsyncRunnerError(asyncio.CancelledError()))
            except BaseException as exc:
                if not stop_flag.is_set():
                    out_q.put(_AsyncRunnerError(exc))
            finally:
                out_q.put(_DONE_SENTINEL)

        future = asyncio.run_coroutine_threadsafe(_run_driver(), loop)

        def _on_future_done(_done_fut: Any) -> None:
            if not task_ready.is_set():
                task_ready.set()
                out_q.put(_DONE_SENTINEL)

        future.add_done_callback(_on_future_done)

        try:
            while True:
                item = out_q.get()
                if item is _DONE_SENTINEL:
                    break
                if isinstance(item, _AsyncRunnerError):
                    raise item.exc
                yield item
        finally:
            stop_flag.set()
            task_ready.wait(timeout=5.0)
            root_task = task_holder["task"]
            if not future.done() and not loop.is_closed():
                try:
                    if root_task is not None:
                        loop.call_soon_threadsafe(root_task.cancel)
                    else:
                        future.cancel()
                except RuntimeError:
                    pass
            try:
                future.result(timeout=10.0)
            except BaseException:
                pass

    async def _drive_async(
        self,
        *,
        windows: Iterable[WindowBatch],
        out_q: queue.Queue[Any],
        stop_flag: threading.Event,
        tokens_prompt_cls: Any,
        sampling_params_cls: Any,
    ) -> None:
        assert self._async_llm is not None
        engine = self._async_llm
        uses_inkling = self._profile.uses_inkling_envelope
        is_ct1 = self._wire_codec == "ct1"
        window_sem = asyncio.Semaphore(self._max_in_flight_windows)
        req_limit = max(1, int(2.5 * self._engine.max_num_seqs))
        req_sem = asyncio.Semaphore(req_limit)

        pass_detokenize_false = _can_use_batch_detok(
            self._token_encoder, self._engine.loop_guard
        ) and _sampling_params_supports_kwarg(sampling_params_cls, "detokenize")
        final_only_kind = _get_final_only_output_kind()
        pass_output_kind = final_only_kind is not None and _sampling_params_supports_kwarg(
            sampling_params_cls, "output_kind"
        )
        sp_cache: dict[tuple[float, int, tuple[int, ...]], Any] = {}

        def _get_sampling_params(
            req: EncodedRequest,
            *,
            max_tokens_override: int | None = None,
        ) -> Any:
            max_tokens = req.max_tokens if max_tokens_override is None else max_tokens_override
            key = (req.temperature, max_tokens, req.prompt.stop_token_ids)
            cached = sp_cache.get(key)
            if cached is not None:
                return cached
            sp_kwargs: dict[str, Any] = {
                "temperature": req.temperature,
                "max_tokens": max_tokens,
                "stop_token_ids": list(req.prompt.stop_token_ids),
                "skip_special_tokens": False,
            }
            if pass_detokenize_false:
                sp_kwargs["detokenize"] = False
            if pass_output_kind:
                sp_kwargs["output_kind"] = final_only_kind
            sp = sampling_params_cls(**sp_kwargs)
            sp_cache[key] = sp
            return sp

        root_task = asyncio.current_task()
        expected_seqs: deque[int] = deque()
        ready_by_seq: dict[int, CompletedWindow] = {}
        active_tasks: set[asyncio.Task[None]] = set()
        first_error: BaseException | None = None
        in_dispatch_loop = True

        def _flush_ready() -> None:
            while expected_seqs and expected_seqs[0] in ready_by_seq:
                seq = expected_seqs.popleft()
                out_q.put(ready_by_seq.pop(seq))

        async def _run_one_request(
            req: EncodedRequest,
            *,
            max_tokens_override: int | None = None,
        ) -> tuple[Any | None, float, str | None]:
            prompt = _build_prompt_input(req, tokens_prompt_cls)
            sampling_params = _get_sampling_params(
                req,
                max_tokens_override=max_tokens_override,
            )
            request_id = f"w-{uuid.uuid4().hex}-{req.unique_idx}"

            async with req_sem:
                t0 = time.perf_counter()
                try:
                    final_out: Any = None
                    async for out in engine.generate(
                        prompt=prompt,
                        sampling_params=sampling_params,
                        request_id=request_id,
                    ):
                        final_out = out
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if final_out is None:
                        return None, elapsed_ms, "EngineError: AsyncLLM produced no output"
                    return final_out, elapsed_ms, None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _is_fatal_engine_error(engine, exc):
                        raise
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return None, elapsed_ms, f"EngineError: {type(exc).__name__}: {exc}"

        async def _run_one_rescue_request(
            req: EncodedRequest,
        ) -> tuple[Any | None, float, str | None]:
            prompt = _build_prompt_input(req, tokens_prompt_cls)
            sampling_params = _get_sampling_params(
                req,
                max_tokens_override=_ct1_rescue_max_tokens(req),
            )
            request_id = f"w-rescue-{uuid.uuid4().hex}-{req.unique_idx}"

            async with req_sem:
                t0 = time.perf_counter()
                try:
                    final_out: Any = None
                    async for out in engine.generate(
                        prompt=prompt,
                        sampling_params=sampling_params,
                        request_id=request_id,
                    ):
                        final_out = out
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if final_out is None:
                        return None, elapsed_ms, "EngineError: AsyncLLM produced no output"
                    return final_out, elapsed_ms, None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _is_fatal_engine_error(engine, exc):
                        raise
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return None, elapsed_ms, f"EngineError: {type(exc).__name__}: {exc}"

        async def _run_window(batch: WindowBatch) -> None:
            nonlocal first_error
            try:
                if not batch.requests:
                    completed = CompletedWindow(window_seq=batch.window_seq, generations=())
                else:
                    fast_max_tokens_list = (
                        [_ct1_fast_pass_max_tokens(req) for req in batch.requests]
                        if is_ct1
                        else None
                    )
                    req_tasks = [
                        asyncio.create_task(
                            _run_one_request(
                                req,
                                max_tokens_override=(
                                    fast_max_tokens_list[idx]
                                    if fast_max_tokens_list is not None
                                    else None
                                ),
                            )
                        )
                        for idx, req in enumerate(batch.requests)
                    ]
                    try:
                        raw_results = await asyncio.gather(*req_tasks)
                    except BaseException:
                        for rt in req_tasks:
                            if not rt.done():
                                rt.cancel()
                        await asyncio.gather(*req_tasks, return_exceptions=True)
                        raise

                    decoded_overrides = _batch_decode_window_outputs(
                        [item[0] for item in raw_results],
                        token_encoder=self._token_encoder,
                    )
                    gens: list[RawGeneration] = []
                    for idx, (req, (final_out, elapsed_ms, err_msg)) in enumerate(
                        zip(batch.requests, raw_results, strict=True)
                    ):
                        if err_msg is not None or final_out is None:
                            gens.append(
                                RawGeneration(
                                    unique_idx=req.unique_idx,
                                    raw_text="",
                                    error=err_msg or "EngineError: AsyncLLM produced no output",
                                    stop_reason="error",
                                    latency_ms=elapsed_ms,
                                    prompt_tokens=req.prompt_token_count,
                                    completion_tokens=0,
                                )
                            )
                        else:
                            gens.append(
                                _output_to_raw_generation(
                                    req,
                                    final_out,
                                    uses_inkling_envelope=uses_inkling,
                                    loop_guard=None,
                                    loop_guard_spec=self._engine.loop_guard,
                                    fallback_latency_ms=elapsed_ms,
                                    decoded_text_override=decoded_overrides.get(idx),
                                )
                            )

                    if is_ct1:
                        assert fast_max_tokens_list is not None
                        rescue_indices = _triage_ct1_pass1_generations(
                            batch.requests,
                            gens,
                            fast_max_tokens_list,
                        )
                        if rescue_indices:
                            rescue_requests = [batch.requests[i] for i in rescue_indices]
                            rescue_tasks = [
                                asyncio.create_task(_run_one_rescue_request(req))
                                for req in rescue_requests
                            ]
                            try:
                                rescue_raw_results = await asyncio.gather(*rescue_tasks)
                            except BaseException:
                                for rt in rescue_tasks:
                                    if not rt.done():
                                        rt.cancel()
                                await asyncio.gather(*rescue_tasks, return_exceptions=True)
                                raise

                            rescue_decoded = _batch_decode_window_outputs(
                                [item[0] for item in rescue_raw_results],
                                token_encoder=self._token_encoder,
                            )
                            for r_idx, (
                                orig_idx,
                                req,
                                (final_out, elapsed_ms, err_msg),
                            ) in enumerate(
                                zip(
                                    rescue_indices,
                                    rescue_requests,
                                    rescue_raw_results,
                                    strict=True,
                                )
                            ):
                                if err_msg is not None or final_out is None:
                                    gen2 = RawGeneration(
                                        unique_idx=req.unique_idx,
                                        raw_text="",
                                        error=err_msg
                                        or "EngineError: AsyncLLM produced no output",
                                        stop_reason="error",
                                        latency_ms=elapsed_ms,
                                        prompt_tokens=req.prompt_token_count,
                                        completion_tokens=0,
                                    )
                                else:
                                    gen2 = _output_to_raw_generation(
                                        req,
                                        final_out,
                                        uses_inkling_envelope=uses_inkling,
                                        loop_guard=None,
                                        loop_guard_spec=None,
                                        fallback_latency_ms=elapsed_ms,
                                        decoded_text_override=rescue_decoded.get(r_idx),
                                    )
                                gens[orig_idx] = _finalize_ct1_rescued_generation(
                                    req, gens[orig_idx], gen2
                                )

                    completed = CompletedWindow(
                        window_seq=batch.window_seq,
                        generations=tuple(gens),
                    )
                if self._monitor is not None:
                    self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()
                ready_by_seq[batch.window_seq] = completed
                if not stop_flag.is_set():
                    _flush_ready()
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and first_error is None:
                    first_error = exc
                    current = asyncio.current_task()
                    for other in list(active_tasks):
                        if other is not current:
                            other.cancel()
                    if in_dispatch_loop and root_task is not None and not root_task.done():
                        root_task.cancel()
                raise
            finally:
                window_sem.release()

        window_iter = iter(windows)

        def _next_batch() -> WindowBatch | None:
            try:
                return next(window_iter)
            except StopIteration:
                return None

        try:
            while not stop_flag.is_set() and first_error is None:
                await window_sem.acquire()
                if stop_flag.is_set() or first_error is not None:
                    window_sem.release()
                    break
                batch = await asyncio.to_thread(_next_batch)
                if batch is None:
                    window_sem.release()
                    break
                if stop_flag.is_set() or first_error is not None:
                    window_sem.release()
                    break
                expected_seqs.append(batch.window_seq)
                task = asyncio.create_task(_run_window(batch))
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)
        except asyncio.CancelledError:
            if not stop_flag.is_set() and first_error is None:
                raise
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        finally:
            in_dispatch_loop = False
            if active_tasks and (stop_flag.is_set() or first_error is not None):
                for task in list(active_tasks):
                    task.cancel()

        if active_tasks:
            pending_tasks = list(active_tasks)
            try:
                results = await asyncio.gather(*pending_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                for task in pending_tasks:
                    task.cancel()
                results = await asyncio.gather(*pending_tasks, return_exceptions=True)
                if not stop_flag.is_set() and first_error is None:
                    raise
            for res in results:
                if (
                    isinstance(res, BaseException)
                    and not isinstance(res, asyncio.CancelledError)
                    and first_error is None
                ):
                    first_error = res

        if not stop_flag.is_set():
            _flush_ready()
        if first_error is not None and not stop_flag.is_set():
            raise first_error

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        if self._monitor is not None:
            self._gpu_name, self._peak_gpu_memory_mb = self._monitor.sample_once()
        return EngineMetricsSnapshot(
            backend_kind="offline-async",
            engine_version=self._engine_version,
            gpu_name=self._gpu_name,
            peak_gpu_memory_mb=self._peak_gpu_memory_mb,
            model_load_seconds=self._model_load_seconds,
            selected_moe_kernel=self._selected_moe_kernel,
            selected_sm90_patch_digest=self._selected_sm90_patch_digest,
        )


class MultiReplicaOfflineVllmBackend:
    """Co-resident multi-replica wrapper running N offline vLLM engines on the same GPU."""

    def __init__(
        self,
        *,
        backend_kind: Literal["offline", "offline-async"] = "offline-async",
        n_replicas: int = 2,
        profile: ModelProfile,
        engine: VllmEngineSpec | None = None,
        model_path_or_repo: str | None = None,
        max_model_len: int | None = None,
        max_in_flight_windows: int = 3,
        token_encoder: TokenPromptEncoder | None = None,
    ) -> None:
        if isinstance(n_replicas, bool) or n_replicas < 2:
            raise ValueError(f"MultiReplicaOfflineVllmBackend requires n_replicas >= 2, got {n_replicas!r}")
        if backend_kind not in ("offline", "offline-async"):
            raise ValueError(
                f"MultiReplicaOfflineVllmBackend supports 'offline' or 'offline-async', "
                f"got {backend_kind!r}"
            )
        base_engine = engine if engine is not None else profile.engine
        per_replica_util = min(
            base_engine.gpu_memory_utilization,
            round(0.88 / n_replicas, 3),
        )
        if per_replica_util < 0.1:
            raise ValueError(
                f"Cannot fit {n_replicas} replicas with per-replica "
                f"gpu_memory_utilization={per_replica_util} (< 0.1)"
            )
        replica_engine = replace(
            base_engine,
            gpu_memory_utilization=per_replica_util,
            gpu_replicas=1,
        )
        self._backend_kind: Literal["offline", "offline-async"] = backend_kind
        self._n_replicas = n_replicas
        self._profile = profile
        self._engine = replica_engine
        self._replicas: list[OfflineVllmBackend | OfflineVllmAsyncBackend] = []
        for _ in range(n_replicas):
            if backend_kind == "offline":
                self._replicas.append(
                    OfflineVllmBackend(
                        profile=profile,
                        engine=replica_engine,
                        model_path_or_repo=model_path_or_repo,
                        max_model_len=max_model_len,
                        token_encoder=token_encoder,
                    )
                )
            else:
                self._replicas.append(
                    OfflineVllmAsyncBackend(
                        profile=profile,
                        engine=replica_engine,
                        model_path_or_repo=model_path_or_repo,
                        max_model_len=max_model_len,
                        max_in_flight_windows=max_in_flight_windows,
                        token_encoder=token_encoder,
                    )
                )
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._is_open: bool = False
        self._model_load_seconds: float = 0.0

    def open(self) -> None:
        if self._is_open:
            return
        opened: list[OfflineVllmBackend | OfflineVllmAsyncBackend] = []
        t0 = time.perf_counter()
        try:
            for replica in self._replicas:
                replica.open()
                opened.append(replica)
        except BaseException:
            for replica in reversed(opened):
                try:
                    replica.close()
                except Exception:
                    logger.warning("Failed to close replica during open rollback", exc_info=True)
            raise
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self._replicas),
            thread_name_prefix="vllm-replica",
        )
        self._model_load_seconds = time.perf_counter() - t0
        self._is_open = True

    def close(self) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        for replica in reversed(self._replicas):
            try:
                replica.close()
            except Exception:
                logger.warning("Failed to close co-resident vLLM replica", exc_info=True)
        self._is_open = False

    def __enter__(self) -> MultiReplicaOfflineVllmBackend:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        if not self._is_open or self._executor is None:
            raise RuntimeError(
                "MultiReplicaOfflineVllmBackend is not open; call open() before generate_windows()"
            )

        n = len(self._replicas)
        min_shard_batch = n * 8

        def _run_shard(
            replica: OfflineVllmBackend | OfflineVllmAsyncBackend,
            shard_batch: WindowBatch,
        ) -> CompletedWindow:
            completed_list = list(replica.generate_windows([shard_batch]))
            if len(completed_list) != 1:
                raise RuntimeError(
                    f"Replica returned {len(completed_list)} windows for window {shard_batch.window_seq}"
                )
            return completed_list[0]

        for batch in windows:
            total = len(batch.requests)
            if total == 0:
                yield CompletedWindow(window_seq=batch.window_seq, generations=())
                continue

            if total < min_shard_batch:
                yield _run_shard(self._replicas[0], batch)
                continue

            shards = [batch.requests[k::n] for k in range(n)]
            futures = [
                self._executor.submit(
                    _run_shard,
                    replica,
                    WindowBatch(window_seq=batch.window_seq, requests=shard),
                )
                for replica, shard in zip(self._replicas, shards, strict=True)
            ]
            concurrent.futures.wait(futures)
            completed_shards = [fut.result() for fut in futures]

            reordered: list[RawGeneration | None] = [None] * total
            for k, comp in enumerate(completed_shards):
                expected_len = len(shards[k])
                if len(comp.generations) != expected_len:
                    raise RuntimeError(
                        f"Replica {k} returned {len(comp.generations)} generations for "
                        f"{expected_len} requests in window {batch.window_seq}"
                    )
                for j, gen in enumerate(comp.generations):
                    reordered[k + j * n] = gen

            yield CompletedWindow(
                window_seq=batch.window_seq,
                generations=tuple(gen for gen in reordered if gen is not None),
            )

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        snaps = [replica.metrics_snapshot() for replica in self._replicas]
        first = snaps[0]
        gpu_name = next((s.gpu_name for s in snaps if s.gpu_name != "unknown"), first.gpu_name)
        peak_mem = max(s.peak_gpu_memory_mb for s in snaps)
        selected_moe = next(
            (s.selected_moe_kernel for s in snaps if s.selected_moe_kernel is not None),
            None,
        )
        selected_sm90 = next(
            (s.selected_sm90_patch_digest for s in snaps if s.selected_sm90_patch_digest is not None),
            None,
        )
        load_s = self._model_load_seconds if self._model_load_seconds > 0.0 else sum(
            s.model_load_seconds for s in snaps
        )
        return EngineMetricsSnapshot(
            backend_kind=self._backend_kind,
            engine_version=first.engine_version,
            gpu_name=gpu_name,
            peak_gpu_memory_mb=peak_mem,
            model_load_seconds=load_s,
            selected_moe_kernel=selected_moe,
            selected_sm90_patch_digest=selected_sm90,
        )
