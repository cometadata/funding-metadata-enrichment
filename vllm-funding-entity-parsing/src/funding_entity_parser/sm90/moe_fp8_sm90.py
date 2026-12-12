"""SM90 Hopper W8A8 FP8 Humming MoE, chunked MXFP8 conversion, and -1-masked top-k pruner."""

from __future__ import annotations

import functools
import importlib
import json
import logging
import math
import sys
from typing import Any, Callable, Literal

from .spec import Sm90PatchSpec

logger = logging.getLogger(__name__)

_MOE_MODULE = "vllm.models.inkling2.nvidia.moe"
_OPS_MOE_SM90_MODULE = "vllm.models.inkling2.nvidia.ops.moe_sm90"
_DEFAULT_BLOCK_M = 64
_FP8_E4M3_MAX = 448.0
_SCALE_EPS = 1e-12


def compute_expected_k_eff(k_keep: int, mass_thresh: float | None) -> float:
    """Estimate expected active experts per token for Humming `valid_rows` tile sizing."""
    return float(k_keep) * (0.85 if mass_thresh is not None and mass_thresh < 0.98 else 1.0)


def compute_valid_rows(
    tokens: int,
    expected_k_eff: float,
    num_local_experts: int,
    num_global_experts: int,
) -> int:
    """Compute local expected active rows for Humming tile selection."""
    if tokens <= 0:
        return 0
    return max(1, math.ceil(tokens * expected_k_eff * num_local_experts / num_global_experts))


def resolve_visit_k_keep(
    spec: Sm90PatchSpec,
    visit_id: int,
    default_topk: int,
) -> int:
    """Look up the active expert budget `1..default_topk` for global layer visit `0..47`."""
    schedule = spec.moe_visit_topk
    if schedule is None:
        return int(default_topk)
    if 0 <= visit_id < len(schedule):
        return max(1, min(int(schedule[visit_id]), int(default_topk)))
    return int(default_topk)


def convert_mxfp8_to_per_channel_fp8(
    raw_weight: Any,
    raw_scale: Any,
    *,
    chunk_size: int = 16,
) -> tuple[Any, Any]:
    """Convert `[E, N, K]` MXFP8 + `[E, N, K//32]` UE8M0 scales to per-channel E4M3 in chunks.

    Processes `chunk_size` experts at a time so temporary FP32 VRAM stays bounded
    (< 340 MiB on Inkling 2 Mini `[128, 2304, 2304]`).
    """
    import torch

    assert raw_weight.ndim == 3 and raw_scale.ndim == 3
    num_experts, n, k = raw_weight.shape
    assert k % 32 == 0, f"MXFP8 K={k} must be divisible by 32"
    assert raw_scale.shape == (num_experts, n, k // 32), (
        f"Expected scale shape {(num_experts, n, k // 32)}, got {tuple(raw_scale.shape)}"
    )
    assert chunk_size > 0

    dev = raw_weight.device
    w_fp8 = torch.empty((num_experts, n, k), dtype=torch.float8_e4m3fn, device=dev)
    w_scale = torch.empty((num_experts, n, 1), dtype=torch.float32, device=dev)
    for e0 in range(0, num_experts, chunk_size):
        e1 = min(e0 + chunk_size, num_experts)
        c = e1 - e0
        descale = torch.exp2(raw_scale[e0:e1].to(torch.float32) - 127.0)
        w_fp32 = (
            raw_weight[e0:e1].to(torch.float32).view(c, n, k // 32, 32)
            * descale.unsqueeze(-1)
        ).view(c, n, k)
        amax = w_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=_SCALE_EPS)
        sc = amax * (1.0 / _FP8_E4M3_MAX)
        q = (w_fp32 / sc).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        w_fp8[e0:e1].copy_(q)
        w_scale[e0:e1].copy_(sc)
        del descale, w_fp32, amax, sc, q
    return w_fp8, w_scale


def convert_mxfp8_to_block128_fp8(
    raw_weight: Any,
    raw_scale: Any,
    *,
    chunk_size: int = 16,
    block_n: int = 128,
    block_k: int = 128,
) -> tuple[Any, Any]:
    """Convert `[E, N, K]` MXFP8 + `[E, N, K//32]` UE8M0 scales to `[128, 128]` block-FP8 in chunks."""
    import torch

    assert raw_weight.ndim == 3 and raw_scale.ndim == 3
    num_experts, n, k = raw_weight.shape
    assert k % 32 == 0, f"MXFP8 K={k} must be divisible by 32"
    assert n % block_n == 0 and k % block_k == 0, (
        f"Block FP8 requires N={n} % {block_n} == 0 and K={k} % {block_k} == 0"
    )
    assert raw_scale.shape == (num_experts, n, k // 32), (
        f"Expected scale shape {(num_experts, n, k // 32)}, got {tuple(raw_scale.shape)}"
    )
    assert chunk_size > 0

    nb, kb = n // block_n, k // block_k
    dev = raw_weight.device
    w_fp8 = torch.empty((num_experts, n, k), dtype=torch.float8_e4m3fn, device=dev)
    w_scale_inv = torch.empty((num_experts, nb, kb), dtype=torch.float32, device=dev)
    for e0 in range(0, num_experts, chunk_size):
        e1 = min(e0 + chunk_size, num_experts)
        c = e1 - e0
        descale = torch.exp2(raw_scale[e0:e1].to(torch.float32) - 127.0)
        w_fp32 = (
            raw_weight[e0:e1].to(torch.float32).view(c, n, k // 32, 32)
            * descale.unsqueeze(-1)
        ).view(c, nb, block_n, kb, block_k)
        amax = w_fp32.abs().amax(dim=(2, 4)).clamp(min=_SCALE_EPS)
        sc = amax * (1.0 / _FP8_E4M3_MAX)
        q = (
            (w_fp32 / sc.unsqueeze(2).unsqueeze(4))
            .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .reshape(c, n, k)
        )
        w_fp8[e0:e1].copy_(q)
        w_scale_inv[e0:e1].copy_(sc)
        del descale, w_fp32, amax, sc, q
    return w_fp8, w_scale_inv


def _scales_close(
    a: Any,
    b: Any,
    *,
    rtol: float = 1e-2,
    atol: float = 1e-5,
) -> bool:
    """Compare two 1D scale tensors within (rtol, atol), supporting both torch and mock tensors."""
    import torch

    allclose_fn = getattr(torch, "allclose", None)
    if callable(allclose_fn):
        return bool(allclose_fn(a, b, rtol=rtol, atol=atol))
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    n_a = int(a_flat.numel())
    n_b = int(b_flat.numel())
    if n_a != n_b:
        return False
    for idx in range(n_a):
        va = float(a_flat[idx].item())
        vb = float(b_flat[idx].item())
        if not (math.isfinite(va) and math.isfinite(vb)):
            return False
        if abs(va - vb) > atol + rtol * abs(vb):
            return False
    return True


def _set_humming_stream_k(humming_obj: Any, use_stream_k: bool) -> None:
    """Update `use_stream_k` on all tuning entries and re-serialize `tuning_strs`."""
    tunings = getattr(humming_obj, "tunings", None)
    tuning_strs = getattr(humming_obj, "tuning_strs", None)
    if not isinstance(tunings, dict) or not isinstance(tuning_strs, dict):
        return
    flag = bool(use_stream_k)
    for name, tuning in tunings.items():
        for _, _, kernel_config in tuning:
            kernel_config["use_stream_k"] = flag
        tuning_strs[name] = json.dumps(tuning)


class HummingFp8W8A8Experts:
    """SM90 Hopper W8A8 FP8 Indexed MoE backed by Humming WGMMA FP8 Tensor Cores.

    Converts MXFP8 checkpoint expert weights in bounded 16-expert chunks to per-channel
    E4M3 (`weight_scale_group_size == 0`) paired with dynamic per-token E4M3 activations,
    eliminating BF16 software weight unpacking on Hopper SM90.
    """

    def __init__(
        self,
        raw_weights: dict[str, tuple[Any, Any]],
        shapes: tuple[tuple[int, int], tuple[int, int]],
        *,
        moe_mode: str = "humming_w8a8_per_channel",
        use_stream_k: bool = False,
        chunk_size: int = 16,
        release_raw_cb: Callable[[str], None] | None = None,
    ) -> None:
        import torch
        import vllm.envs as envs
        from vllm.model_executor.layers.quantization.utils.humming.schema import (
            quant_key_to_input_schema,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8Dynamic128Sym,
            kFp8DynamicTokenSym,
        )
        from vllm.utils.humming import (
            BaseWeightSchema,
            GemmType,
            get_heuristics_config,
            may_process_input,
            prepare_and_transform_humming_tensors,
        )

        self.moe_mode = moe_mode
        self.effective_modes: dict[str, str] = {}
        self.configs: dict[str, Any] = {}
        self.tensors: dict[str, dict[str, Any]] = {}
        self.tunings: dict[str, list[Any]] = {}
        self.tuning_strs: dict[str, str] = {}
        self.unpadded_shapes: dict[str, tuple[int, int]] = {}
        self._has_group_scale: dict[str, bool] = {}
        self._has_secondary_scale: dict[str, bool] = {}
        self._scale_ndim: dict[str, int] = {}
        self._scale_dtype: dict[str, Any] = {}
        self._invert_scale: dict[str, bool] = {}
        self._w13_fast_ops_quant_mode: Literal["off", "direct", "reciprocal"] = "off"

        num_experts = 0
        dev: Any = None
        for name, (n, k) in zip(("w13", "w2"), shapes):
            raw_weight, raw_scale = raw_weights[name]
            num_experts = int(raw_weight.shape[0])
            dev = raw_weight.device
            self.unpadded_shapes[name] = (n, k)

            config = None
            h_tensors = None
            tuning = None
            effective_mode = "humming_w8a8_per_channel"

            if moe_mode == "triton_w8a8_block128" and n % 128 == 0 and k % 128 == 0:
                try:
                    w_fp8_b, w_scale_b = convert_mxfp8_to_block128_fp8(
                        raw_weight, raw_scale, chunk_size=chunk_size
                    )
                    source_b = BaseWeightSchema.from_config(
                        {"quant_method": "fp8", "weight_block_size": [128, 128]}
                    )
                    try:
                        schema_b, conv_tensors_b = source_b.convert_humming(
                            tensors={"weight": w_fp8_b, "weight_scale_inv": w_scale_b},
                            shape_n_stacks=[n],
                            shape_k_stacks=[k],
                            param_dtype=torch.bfloat16,
                            num_experts=num_experts,
                        )
                    except (AssertionError, KeyError, ValueError, RuntimeError):
                        schema_b, conv_tensors_b = source_b.convert_humming(
                            tensors={"weight": w_fp8_b, "weight_scale": w_scale_b},
                            shape_n_stacks=[n],
                            shape_k_stacks=[k],
                            param_dtype=torch.bfloat16,
                            num_experts=num_experts,
                        )
                    del w_fp8_b, w_scale_b
                    input_schema_b = quant_key_to_input_schema(kFp8Dynamic128Sym)
                    cand_cfg, cand_tensors = prepare_and_transform_humming_tensors(
                        tensors=conv_tensors_b,
                        shape_n=n,
                        shape_k=k,
                        pad_n_to_multiple=256,
                        pad_k_to_multiple=128,
                        input_schema=input_schema_b,
                        weight_schema=schema_b,
                        num_experts=num_experts,
                        torch_dtype=torch.bfloat16,
                        device=dev,
                    )
                    del conv_tensors_b
                    a_dtype = getattr(cand_cfg, "a_dtype", None)
                    if a_dtype is None or getattr(a_dtype, "num_bits", 16) != 8:
                        raise RuntimeError(
                            f"Humming SM90 fell back to non-FP8 activation ({a_dtype}) for block128"
                        )
                    cand_tuning = get_heuristics_config(
                        layer_config=cand_cfg,
                        use_f16_accum=False,
                        use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
                        gemm_type=GemmType.INDEXED,
                    )
                    config = cand_cfg
                    h_tensors = cand_tensors
                    tuning = cand_tuning
                    effective_mode = "triton_w8a8_block128"
                    if release_raw_cb is not None:
                        release_raw_cb(name)
                    del raw_weight, raw_scale
                except Exception as exc:
                    logger.warning(
                        "SM90 MoE block128 FP8 unavailable for %s (%s); falling back to "
                        "humming_w8a8_per_channel",
                        name,
                        exc,
                    )
                    config = None
                    h_tensors = None
                    tuning = None

            if config is None:
                w_fp8, w_scale = convert_mxfp8_to_per_channel_fp8(
                    raw_weight, raw_scale, chunk_size=chunk_size
                )
                if release_raw_cb is not None:
                    release_raw_cb(name)
                del raw_weight, raw_scale
                source = BaseWeightSchema.from_config(
                    {
                        "quant_method": "compressed-tensors",
                        "format": "float-quantized",
                        "type": "float",
                        "num_bits": 8,
                        "symmetric": True,
                        "strategy": "channel",
                    }
                )
                try:
                    schema, conv_tensors = source.convert_humming(
                        tensors={"weight": w_fp8, "weight_scale": w_scale},
                        shape_n_stacks=[n],
                        shape_k_stacks=[k],
                        param_dtype=torch.bfloat16,
                        num_experts=num_experts,
                    )
                except (AssertionError, ValueError, RuntimeError):
                    schema, conv_tensors = source.convert_humming(
                        tensors={"weight": w_fp8, "weight_scale": w_scale.squeeze(-1)},
                        shape_n_stacks=[n],
                        shape_k_stacks=[k],
                        param_dtype=torch.bfloat16,
                        num_experts=num_experts,
                    )
                del w_fp8, w_scale
                input_schema = quant_key_to_input_schema(kFp8DynamicTokenSym)
                config, h_tensors = prepare_and_transform_humming_tensors(
                    tensors=conv_tensors,
                    shape_n=n,
                    shape_k=k,
                    pad_n_to_multiple=256,
                    pad_k_to_multiple=128,
                    input_schema=input_schema,
                    weight_schema=schema,
                    num_experts=num_experts,
                    torch_dtype=torch.bfloat16,
                    device=dev,
                )
                del conv_tensors
                tuning = get_heuristics_config(
                    layer_config=config,
                    use_f16_accum=False,
                    use_batch_invariant=envs.VLLM_BATCH_INVARIANT,
                    gemm_type=GemmType.INDEXED,
                )
                effective_mode = "humming_w8a8_per_channel"

            assert h_tensors is not None and tuning is not None
            for _, _, kernel_config in tuning:
                kernel_config["use_stream_k"] = bool(use_stream_k)

            # Probe may_process_input ONCE at load time (never inside CUDA graph capture)
            # to confirm FP8 output dtype, input_scale rank/dtype, and scale convention.
            probe_k = int(config.shape_k) - int(getattr(config, "pad_shape_k", 0) or 0)
            dummy = torch.full((2, probe_k), 44.8, dtype=torch.bfloat16, device=dev)
            q_dummy, group_s, tok_s = may_process_input(config, inputs=dummy)
            mode = getattr(config, "input_quant_mode", None)
            has_group = bool(getattr(mode, "has_group_scale", False))
            has_secondary = bool(getattr(mode, "has_secondary_scale", False))
            probed_scale = group_s if has_group else tok_s
            assert q_dummy.dtype == torch.float8_e4m3fn, (
                f"Humming may_process_input({name}) returned {q_dummy.dtype}, expected float8_e4m3fn"
            )
            assert probed_scale is not None, (
                f"Humming may_process_input({name}) returned None input_scale"
            )
            scale_val = float(probed_scale.reshape(-1)[0].item())

            self.effective_modes[name] = effective_mode
            self.configs[name] = config
            self.tensors[name] = h_tensors
            self.tunings[name] = tuning
            self.tuning_strs[name] = json.dumps(tuning)
            self._has_group_scale[name] = has_group
            self._has_secondary_scale[name] = has_secondary
            self._scale_ndim[name] = int(probed_scale.ndim)
            self._scale_dtype[name] = probed_scale.dtype
            self._invert_scale[name] = bool(scale_val > 1.0)

            if (
                name == "w13"
                and not has_group
                and not has_secondary
                and int(getattr(config, "pad_shape_k", 0) or 0) == 0
                and probed_scale.dtype == torch.float32
                and tok_s is not None
            ):
                try:
                    from vllm import _custom_ops as ops

                    q_ops, sc_ops = ops.scaled_fp8_quant(
                        dummy, None, use_per_token_if_dynamic=True
                    )
                    if (
                        q_ops.shape == q_dummy.shape
                        and q_ops.dtype == torch.float8_e4m3fn
                        and sc_ops.dtype == torch.float32
                        and int(sc_ops.numel()) == int(tok_s.numel())
                    ):
                        sc_ops_flat = sc_ops.reshape(-1)
                        tok_s_flat = tok_s.reshape(-1)
                        if _scales_close(sc_ops_flat, tok_s_flat, rtol=1e-2, atol=1e-5):
                            self._w13_fast_ops_quant_mode = "direct"
                        elif _scales_close(
                            1.0 / sc_ops_flat.clamp(min=_SCALE_EPS),
                            tok_s_flat,
                            rtol=1e-2,
                            atol=1e-5,
                        ):
                            self._w13_fast_ops_quant_mode = "reciprocal"
                except Exception as exc:
                    logger.debug(
                        "vLLM ops.scaled_fp8_quant w13 probe failed (%s); falling back to may_process_input",
                        exc,
                    )
                    self._w13_fast_ops_quant_mode = "off"

            del dummy, q_dummy, group_s, tok_s

        self._w13_scale_is_2d = self._scale_ndim.get("w13", 2) == 2
        self._w2_scale_is_2d = self._scale_ndim.get("w2", 2) == 2
        self.num_experts = num_experts
        self.compute_config = json.dumps(
            {
                "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
                "use_f16_accum": False,
                "gemm_type": GemmType.INDEXED.value,
            }
        )
        self.locks = torch.zeros(2048, dtype=torch.int32, device=dev)

    def _block_m(self, name: str, rows: int) -> int:
        for lower, upper, config in self.tunings[name]:
            if lower < rows <= upper:
                return int(config["block_shape"][0])
        return _DEFAULT_BLOCK_M

    def _gemm(
        self,
        name: str,
        inputs: Any,
        input_scale: Any,
        input_scale_2: Any,
        rows: int,
        alignment: tuple[Any, Any, Any],
        top_k: int,
        valid_rows: int,
    ) -> Any:
        import torch
        from vllm.utils.humming import humming_forward

        config = self.configs[name]
        tensors = self.tensors[name]
        out = torch.empty(
            (rows, config.shape_n), dtype=torch.bfloat16, device=inputs.device
        )
        sorted_ids, expert_ids, num_tokens_padded = alignment
        kwargs: dict[str, Any] = {
            "inputs": inputs,
            "input_scale": input_scale,
            "weight": tensors["weight"],
            "weight_scale": tensors.get("weight_scale"),
            "weight_scale_2": tensors.get("weight_scale_2"),
            "outputs": out,
            "locks": self.locks,
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "top_k": top_k,
            "valid_shape_m": valid_rows,
            "compute_config": self.compute_config,
            "tuning_config": self.tuning_strs[name],
        }
        if input_scale_2 is not None:
            kwargs["input_scale_2"] = input_scale_2
        res = humming_forward(config, **kwargs)
        unpadded_n = self.unpadded_shapes[name][0]
        if res.shape[1] != unpadded_n:
            res = res[:, :unpadded_n]
        return res

    def __call__(
        self,
        x: Any,
        ids: Any,
        weights: Any,
        src2dst: Any,
        num_global_experts: int,
        gate_cap: float,
        up_cap: float,
        *,
        expected_k_eff: float | None = None,
    ) -> Any:
        import torch
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )
        from vllm.utils.humming import may_process_input

        from ._moe_triton import situ_quantize_fp8_per_token

        tokens, topk = ids.shape
        rows = tokens * topk
        if tokens == 0:
            return torch.empty(
                (0, self.unpadded_shapes["w2"][0]), dtype=torch.bfloat16, device=x.device
            )

        eff_k = float(topk) if expected_k_eff is None else float(expected_k_eff)
        valid_rows = compute_valid_rows(
            tokens, eff_k, self.num_experts, num_global_experts
        )
        block_m = {name: self._block_m(name, valid_rows) for name in ("w13", "w2")}
        alignments = {
            size: moe_align_block_size(
                ids, size, self.num_experts, ignore_invalid_experts=True
            )[:3]
            for size in set(block_m.values())
        }

        # Quantize w13 activations ONCE per token ([T, hidden]), not topk times.
        if self._w13_fast_ops_quant_mode != "off":
            from vllm import _custom_ops as ops

            x_contig = x if x.is_contiguous() else x.contiguous()
            q_x, x_scale = ops.scaled_fp8_quant(
                x_contig, None, use_per_token_if_dynamic=True
            )
            if self._w13_fast_ops_quant_mode == "reciprocal":
                x_scale = 1.0 / x_scale.clamp(min=_SCALE_EPS)
            x_scale = (
                x_scale.reshape(tokens, 1)
                if self._w13_scale_is_2d
                else x_scale.reshape(tokens)
            )
            x_scale_2 = None
        else:
            q_x, x_group_s, x_tok_s = may_process_input(self.configs["w13"], inputs=x)
            x_scale = x_group_s if self._has_group_scale["w13"] else x_tok_s
            x_scale_2 = x_tok_s if self._has_secondary_scale["w13"] else None
        gate_up = self._gemm(
            "w13",
            q_x,
            x_scale,
            x_scale_2,
            rows,
            alignments[block_m["w13"]],
            topk,
            valid_rows,
        )

        # Fused 1-CTA-per-row exact Inkling2 _situ + per-token FP8 quant before w2.
        if not self._has_group_scale["w2"] and self._scale_dtype["w2"] == torch.float32:
            q_act, act_scale = situ_quantize_fp8_per_token(
                gate_up,
                weights,
                src2dst,
                gate_cap,
                up_cap,
                scale_is_2d=self._w2_scale_is_2d,
                invert_scale=self._invert_scale["w2"],
            )
            act_scale_2 = None
        else:
            from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu

            activated = swiglu(gate_up, weights, src2dst, gate_cap, up_cap)
            q_act, act_group_s, act_tok_s = may_process_input(
                self.configs["w2"], inputs=activated
            )
            act_scale = act_group_s if self._has_group_scale["w2"] else act_tok_s
            act_scale_2 = act_tok_s if self._has_secondary_scale["w2"] else None
            del activated

        del gate_up
        return self._gemm(
            "w2",
            q_act,
            act_scale,
            act_scale_2,
            rows,
            alignments[block_m["w2"]],
            1,
            valid_rows,
        )


def _patch_stock_humming_experts_valid_rows() -> bool:
    """Allow stock `HummingExperts.__call__` to scale `valid_rows` by `expected_k_eff`."""
    ops_mod = sys.modules.get(_OPS_MOE_SM90_MODULE)
    if ops_mod is None:
        try:
            ops_mod = importlib.import_module(_OPS_MOE_SM90_MODULE)
        except ImportError:
            return False
    cls = getattr(ops_mod, "HummingExperts", None)
    if cls is None:
        return False
    if getattr(cls, "_sm90_patched_expected_k_eff", False):
        return False

    orig_call = cls.__call__

    @functools.wraps(orig_call)
    def _patched_call(
        self: Any,
        x: Any,
        ids: Any,
        weights: Any,
        src2dst: Any,
        num_global_experts: int,
        gate_cap: float,
        up_cap: float,
        *,
        expected_k_eff: float | None = None,
    ) -> Any:
        if expected_k_eff is None:
            return orig_call(
                self, x, ids, weights, src2dst, num_global_experts, gate_cap, up_cap
            )
        tokens, topk = ids.shape
        rows = tokens * topk
        valid_rows = compute_valid_rows(
            tokens, float(expected_k_eff), self.num_experts, num_global_experts
        )
        block_m = {name: self._block_m(name, valid_rows) for name in ("w13", "w2")}
        alignments = {
            size: ops_mod.moe_align_block_size(
                ids, size, self.num_experts, ignore_invalid_experts=True
            )[:3]
            for size in set(block_m.values())
        }
        gate_up = self._gemm(
            "w13", x, rows, alignments[block_m["w13"]], topk, valid_rows
        )
        activated = ops_mod.swiglu(gate_up, weights, src2dst, gate_cap, up_cap)
        del gate_up
        return self._gemm(
            "w2", activated, rows, alignments[block_m["w2"]], 1, valid_rows
        )

    setattr(cls, "_sm90_orig_call", orig_call)
    setattr(cls, "__call__", _patched_call)
    setattr(cls, "_sm90_patched_expected_k_eff", True)
    return True


def apply_moe_fp8_sm90(
    spec: Sm90PatchSpec,
    *,
    select_pruned_fn: Callable[..., tuple[Any, Any, Any]] | None = None,
) -> bool:
    """Install SM90 W8A8 FP8 MoE conversion and/or -1-masked TOPK=8 pruning idempotently."""
    want_weights = spec.moe_mode != "stock_w8a16" or spec.moe_use_stream_k
    want_prune = (
        spec.moe_visit_topk is not None or spec.moe_mass_prune_threshold is not None
    )
    if not want_weights and not want_prune:
        return False

    moe_mod = sys.modules.get(_MOE_MODULE)
    if moe_mod is None:
        moe_mod = importlib.import_module(_MOE_MODULE)

    experts_cls = getattr(moe_mod, "Inkling2Experts", None)
    moe_cls = getattr(moe_mod, "Inkling2MoE", None)
    patched = False

    if want_weights and experts_cls is not None:
        if not getattr(experts_cls, "_sm90_patched_moe_fp8", False):
            orig_process = experts_cls.process_weights_after_loading

            @functools.wraps(orig_process)
            def _patched_process_weights_after_loading(self: Any) -> None:
                active_spec: Sm90PatchSpec = getattr(
                    experts_cls, "_sm90_moe_spec", spec
                )
                if (
                    self.sm100
                    or self.sm120
                    or self.nvfp4
                    or active_spec.moe_mode == "stock_w8a16"
                ):
                    orig_process(self)
                    if (
                        not (self.sm100 or self.sm120 or self.nvfp4)
                        and active_spec.moe_use_stream_k
                        and getattr(self, "humming", None) is not None
                    ):
                        _set_humming_stream_k(self.humming, True)
                    return

                raw_weights = {
                    name: (
                        getattr(self, f"{name}_weight").data,
                        getattr(self, f"{name}_weight_scale").data,
                    )
                    for name in ("w13", "w2")
                }

                def _release_raw(proj_name: str) -> None:
                    raw_weights.pop(proj_name, None)
                    for suffix in ("weight", "weight_scale"):
                        param = getattr(self, f"{proj_name}_{suffix}")
                        param.data = param.data.new_empty((0,))

                self.humming = HummingFp8W8A8Experts(
                    raw_weights,
                    self.shapes,
                    moe_mode=active_spec.moe_mode,
                    use_stream_k=active_spec.moe_use_stream_k,
                    chunk_size=16,
                    release_raw_cb=_release_raw,
                )

            setattr(experts_cls, "_sm90_orig_process_weights_after_loading", orig_process)
            setattr(experts_cls, "_sm90_moe_spec", spec)
            setattr(
                experts_cls,
                "process_weights_after_loading",
                _patched_process_weights_after_loading,
            )
            setattr(experts_cls, "_sm90_patched_moe_fp8", True)
            patched = True

    if want_prune and experts_cls is not None and moe_cls is not None:
        _patch_stock_humming_experts_valid_rows()

        if not getattr(experts_cls, "_sm90_patched_moe_experts_forward", False):
            orig_experts_forward = experts_cls.forward

            @functools.wraps(orig_experts_forward)
            def _patched_experts_forward(
                self: Any,
                x: Any,
                routing: Any,
                quantized: Any,
                plan: Any,
                reduce: bool = True,
                push: Any = None,
                *,
                expected_k_eff: float | None = None,
            ) -> Any:
                if self.sm100 or self.sm120 or expected_k_eff is None:
                    return orig_experts_forward(
                        self, x, routing, quantized, plan, reduce, push
                    )
                assert self.humming is not None, "process_weights_after_loading"
                ids, gammas, src2dst = routing
                down = self.humming(
                    x,
                    ids,
                    gammas,
                    src2dst,
                    self.num_experts * self.ep_size,
                    self.gate_cap,
                    self.up_cap,
                    expected_k_eff=expected_k_eff,
                )
                if push is not None:
                    moe_mod.combine_push(down, src2dst, self.topk, push)
                    return None
                if not reduce:
                    return down, src2dst
                out = moe_mod.combine(down, src2dst, self.topk, x.dtype)
                return (
                    out
                    if self.ep_size == 1
                    else moe_mod.tensor_model_parallel_all_reduce(out)
                )

            setattr(experts_cls, "_sm90_orig_experts_forward", orig_experts_forward)
            setattr(experts_cls, "forward", _patched_experts_forward)
            setattr(experts_cls, "_sm90_patched_moe_experts_forward", True)
            patched = True

        if not getattr(moe_cls, "_sm90_patched_moe_prune", False):
            orig_moe_forward = moe_cls.forward
            fn_cache: list[Callable[..., tuple[Any, Any, Any]] | None] = [
                select_pruned_fn
            ]

            @functools.wraps(orig_moe_forward)
            def _patched_moe_forward(
                self: Any,
                x: Any,
                reduce: bool = True,
                push: Any = None,
                lora: Any = None,
                pass_idx: int = 0,
            ) -> Any:
                experts = self.experts
                if experts.sm100 or experts.sm120:
                    return orig_moe_forward(
                        self, x, reduce=reduce, push=push, lora=lora, pass_idx=pass_idx
                    )
                active_spec: Sm90PatchSpec = getattr(moe_cls, "_sm90_prune_spec", spec)
                visit_id = int(self.routing_captures[pass_idx].layer_id)
                gate = self.gate
                k_keep = resolve_visit_k_keep(active_spec, visit_id, int(gate.topk))
                mass_thresh = active_spec.moe_mass_prune_threshold
                if k_keep >= int(gate.topk) and mass_thresh is None:
                    return orig_moe_forward(
                        self, x, reduce=reduce, push=push, lora=lora, pass_idx=pass_idx
                    )

                capture_fn = self.routing_captures[pass_idx].capture_fn
                if capture_fn is not None:
                    capture_fn(self.routed_expert_ids(x.contiguous()))
                if lora is not None:
                    raise NotImplementedError(
                        "Inkling2 expert LoRA needs BF16 experts; the NVFP4 / MXFP8 "
                        "experts do not support it"
                    )
                x = x.contiguous()
                is_padding = None
                envs_mod = getattr(moe_mod, "envs", None)
                is_fc_avail = getattr(moe_mod, "is_forward_context_available", None)
                get_fc = getattr(moe_mod, "get_forward_context", None)
                if (
                    envs_mod is not None
                    and getattr(envs_mod, "VLLM_MOE_SKIP_PADDING", False)
                    and callable(is_fc_avail)
                    and is_fc_avail()
                    and callable(get_fc)
                ):
                    is_padding = get_fc().is_padding

                pruned_selector = fn_cache[0]
                if pruned_selector is None:
                    from ._moe_triton import select_experts_pruned

                    pruned_selector = select_experts_pruned
                    fn_cache[0] = pruned_selector

                selected = pruned_selector(
                    x,
                    gate.weight,
                    gate.bias,
                    gate.topk,
                    gate.route_scale,
                    experts.expert_bounds,
                    k_keep=k_keep,
                    mass_thresh=mass_thresh,
                    is_padding=is_padding,
                )
                expected_k_eff = compute_expected_k_eff(k_keep, mass_thresh)
                return experts(
                    x,
                    selected,
                    None,
                    None,
                    reduce,
                    push,
                    expected_k_eff=expected_k_eff,
                )

            setattr(moe_cls, "_sm90_orig_forward", orig_moe_forward)
            setattr(moe_cls, "_sm90_prune_spec", spec)
            setattr(moe_cls, "forward", _patched_moe_forward)
            setattr(moe_cls, "_sm90_patched_moe_prune", True)
            patched = True

    return patched


__all__ = [
    "HummingFp8W8A8Experts",
    "apply_moe_fp8_sm90",
    "compute_expected_k_eff",
    "compute_valid_rows",
    "convert_mxfp8_to_block128_fp8",
    "convert_mxfp8_to_per_channel_fp8",
    "resolve_visit_k_keep",
]
