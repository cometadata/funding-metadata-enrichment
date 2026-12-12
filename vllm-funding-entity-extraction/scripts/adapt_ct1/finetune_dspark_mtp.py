#!/usr/bin/env python3
"""Fine-tune the 3-layer DSpark draft (mtp.safetensors) on CT1 target aux hidden states (5, 23, 41, 48)."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import gc
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence


def _ensure_package_on_sys_path() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src"
    if (src_dir / "funding_entity_extractor" / "codecs.py").is_file():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


_ensure_package_on_sys_path()

from funding_entity_extractor.profiles import AssistantPrefillMode, get_profile
from funding_entity_extractor.sm90.bootstrap import Sm90BootstrapContext
from funding_entity_extractor.tokenization import InklingPromptEncoder

try:
    from .leakage_guard import iter_jsonl
    from .train_and_export_ct1 import (
        DIRECT_VLLM_OVERRIDES_FILENAME,
        INKLING_END_MESSAGE_ID,
        _candidate_hf_suffixes_for_direct_vllm_key,
        _verify_layer6_loop_passes,
        build_homogeneous_dtype_adamw_param_groups,
        configure_hf_config_for_ct1_distill,
        create_adamw_optimizer,
        encode_ct1_training_examples,
        install_fast_causal_conv1d_patch,
        match_direct_vllm_key,
        read_model_prompt_template,
        sync_vllm_router_and_norm_state,
    )
except ImportError:  # pragma: no cover - direct script execution
    from leakage_guard import iter_jsonl  # type: ignore[no-redef]
    from train_and_export_ct1 import (  # type: ignore[no-redef]
        DIRECT_VLLM_OVERRIDES_FILENAME,
        INKLING_END_MESSAGE_ID,
        _candidate_hf_suffixes_for_direct_vllm_key,
        _verify_layer6_loop_passes,
        build_homogeneous_dtype_adamw_param_groups,
        configure_hf_config_for_ct1_distill,
        create_adamw_optimizer,
        encode_ct1_training_examples,
        install_fast_causal_conv1d_patch,
        match_direct_vllm_key,
        read_model_prompt_template,
        sync_vllm_router_and_norm_state,
    )

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DSparkDraftSpec:
    """Architecture specification parsed from Inkling2 config.json mtp_config + text_config."""

    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    final_logit_softcapping: float = 30.0

    @classmethod
    def from_model_config(cls, config_path: Path) -> DSparkDraftSpec:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        mtp = data.get("mtp_config")
        text = data.get("text_config", {})
        if not isinstance(mtp, dict):
            raise ValueError(f"Missing mtp_config in {config_path}")
        padded_vocab = int(text.get("vocab_size", 201024))
        unpadded_vocab = int(text.get("unpadded_vocab_size") or padded_vocab)
        softcap = float(text.get("final_logit_softcapping", 30.0))
        return cls(
            hidden_size=int(mtp["hidden_size"]),
            num_hidden_layers=int(mtp["num_hidden_layers"]),
            num_attention_heads=int(mtp["num_attention_heads"]),
            num_key_value_heads=int(mtp["num_key_value_heads"]),
            head_dim=int(mtp["head_dim"]),
            intermediate_size=int(mtp["intermediate_size"]),
            rms_norm_eps=float(mtp.get("rms_norm_eps", 1e-6)),
            rope_theta=float(mtp.get("rope_theta", 1_000_000.0)),
            local_layer_ids=tuple(int(i) for i in mtp.get("local_layer_ids", ())),
            sliding_window_size=int(mtp.get("sliding_window_size", 1024)),
            block_size=int(mtp.get("block_size", 8)),
            markov_rank=int(mtp.get("markov_rank", 256)),
            target_layer_ids=tuple(int(i) for i in mtp.get("target_layer_ids", (5, 23, 41, 48))),
            vocab_size=unpadded_vocab,
            padded_vocab_size=padded_vocab,
            final_logit_softcapping=softcap,
        )


def expected_mtp_tensor_shapes(spec: DSparkDraftSpec) -> dict[str, tuple[int, ...]]:
    """Return the exact 54 BF16 safetensors keys and shapes expected by Inkling2DSparkModel."""
    h = spec.hidden_size
    q_dim = spec.num_attention_heads * spec.head_dim
    kv_dim = spec.num_key_value_heads * spec.head_dim
    inter = spec.intermediate_size
    r = spec.markov_rank
    n_taps = len(spec.target_layer_ids)

    shapes: dict[str, tuple[int, ...]] = {
        "fuse_weight": (spec.num_hidden_layers + 1, n_taps),
        "mask_embed": (h,),
        "norm.weight": (h,),
        "markov_head.dflare_norm.weight": (h,),
        "markov_head.markov_w1.weight": (spec.padded_vocab_size, r),
        "markov_head.rnn_proj.weight": (3 * r, 2 * r + 2 * h),
        "markov_head.rnn_proj.bias": (3 * r,),
        "markov_head.hidden_out.weight": (h, r),
        "markov_head.hidden_out.bias": (h,),
    }
    for i in range(spec.num_hidden_layers):
        p = f"layers.{i}"
        shapes.update(
            {
                f"{p}.dflare_norm.weight": (h,),
                f"{p}.input_layernorm.weight": (h,),
                f"{p}.post_attention_layernorm.weight": (h,),
                f"{p}.self_attn.q_proj.weight": (q_dim, h),
                f"{p}.self_attn.k_proj.weight": (kv_dim, h),
                f"{p}.self_attn.v_proj.weight": (kv_dim, h),
                f"{p}.self_attn.k_proj_ctx.weight": (kv_dim, h),
                f"{p}.self_attn.v_proj_ctx.weight": (kv_dim, h),
                f"{p}.self_attn.o_proj.weight": (h, q_dim),
                f"{p}.self_attn.q_norm.weight": (spec.head_dim,),
                f"{p}.self_attn.k_norm.weight": (spec.head_dim,),
                f"{p}.self_attn.k_norm_ctx.weight": (spec.head_dim,),
                f"{p}.mlp.gate_proj.weight": (inter, h),
                f"{p}.mlp.up_proj.weight": (inter, h),
                f"{p}.mlp.down_proj.weight": (h, inter),
            }
        )
    return shapes


def visible_context_range(
    *,
    context_len: int,
    is_local: bool,
    sliding_window_size: int,
) -> tuple[int, int]:
    """Return [start, end) slice of context KV visible to all 8 draft block queries.

    Matches ops/attention_sm90.py:119-123,170-173 & dspark.py:173:
    All block queries sit at effective pos = context_len + block_size - 1 with
    window = sliding_window_size + block_size for local layers, so every block
    query sees context positions [max(0, context_len - sliding_window_size), context_len)
    plus all `block_size` block positions bidirectionally.
    """
    if context_len <= 0:
        raise ValueError("context_len must be positive")
    if not is_local or sliding_window_size <= 0:
        return 0, context_len
    return max(0, context_len - sliding_window_size), context_len


def build_draft_blocks_for_sequence(
    *,
    prompt_len: int,
    completion_ids: Sequence[int],
    block_size: int = 8,
    stride: int = 4,
    pad_prev_token_id: int = INKLING_END_MESSAGE_ID,
) -> list[dict[str, Any]]:
    """Construct anchor + (block_size - 1) teacher-forced draft supervision blocks along a completion."""
    if prompt_len <= 0:
        raise ValueError("prompt_len must be positive")
    if block_size < 2:
        raise ValueError("block_size must be >= 2")
    n_spec = block_size - 1
    comp = [int(t) for t in completion_ids]
    if len(comp) < 2:
        return []

    blocks: list[dict[str, Any]] = []
    step = max(1, stride)
    for offset in range(0, len(comp) - 1, step):
        context_len = prompt_len + offset
        anchor_id = comp[offset]
        target_ids: list[int] = []
        prev_ids: list[int] = [anchor_id]
        for s in range(n_spec):
            t_idx = offset + 1 + s
            if t_idx < len(comp):
                tok = comp[t_idx]
                target_ids.append(tok)
                if s + 1 < n_spec:
                    prev_ids.append(tok)
            else:
                target_ids.append(-100)
                if s + 1 < n_spec:
                    prev_ids.append(int(pad_prev_token_id))
        blocks.append(
            {
                "context_len": context_len,
                "anchor_id": anchor_id,
                "target_ids": target_ids,
                "prev_ids": prev_ids,
            }
        )
    return blocks


def select_faster_mtp(
    stock_metrics: Mapping[str, Any],
    finetuned_metrics: Mapping[str, Any],
    *,
    max_schema_rate_drop: float = 0.001,
) -> dict[str, Any]:
    """Automatic prod_1000 A/B throughput gate: keep fine-tuned mtp.safetensors only if strictly faster."""
    stock_stmts_s = float(stock_metrics.get("raw_stmts_per_sec", 0.0))
    ft_stmts_s = float(finetuned_metrics.get("raw_stmts_per_sec", 0.0))
    stock_tok_s = float(stock_metrics.get("completion_tokens_per_sec", 0.0))
    ft_tok_s = float(finetuned_metrics.get("completion_tokens_per_sec", 0.0))
    stock_schema = float(stock_metrics.get("schema_valid_rate", 1.0))
    ft_schema = float(finetuned_metrics.get("schema_valid_rate", 1.0))

    schema_ok = ft_schema >= (stock_schema - max_schema_rate_drop)
    strictly_faster = (ft_stmts_s > stock_stmts_s) and (ft_tok_s > stock_tok_s)
    keep_finetuned = schema_ok and strictly_faster

    if not schema_ok:
        reason = f"schema_valid_rate regressed ({ft_schema:.4f} < {stock_schema:.4f})"
    elif keep_finetuned:
        reason = (
            f"finetuned beat stock ({ft_stmts_s:.1f} vs {stock_stmts_s:.1f} stmts/s; "
            f"{ft_tok_s:.1f} vs {stock_tok_s:.1f} tok/s)"
        )
    else:
        reason = (
            f"stock faster or tied ({stock_stmts_s:.1f} vs {ft_stmts_s:.1f} stmts/s; "
            f"{stock_tok_s:.1f} vs {ft_tok_s:.1f} tok/s)"
        )

    return {
        "selected": "finetuned" if keep_finetuned else "stock",
        "keep_finetuned": keep_finetuned,
        "reason": reason,
        "stmts_per_sec_delta": ft_stmts_s - stock_stmts_s,
        "tokens_per_sec_delta": ft_tok_s - stock_tok_s,
        "stock": dict(stock_metrics),
        "finetuned": dict(finetuned_metrics),
    }


def select_rich_mtp_examples(
    encoded_all: Sequence[dict[str, list[int]]],
    *,
    max_samples: int,
    rich_fraction: float = 0.85,
    min_rich_completion_tokens: int = 6,
    rng: random.Random | None = None,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Prioritize multi-token completions (>= min_rich_completion_tokens) up to rich_fraction of max_samples."""
    if max_samples <= 0 or not encoded_all:
        return [], {
            "total_candidates": len(encoded_all),
            "rich_candidates": 0,
            "short_candidates": 0,
            "selected_total": 0,
            "selected_rich": 0,
            "selected_short": 0,
        }
    local_rng = rng if rng is not None else random.Random(42)
    rich: list[dict[str, list[int]]] = []
    short: list[dict[str, list[int]]] = []
    for ex in encoded_all:
        comp_len = len(ex["input_ids"]) - int(ex["prompt_len"][0])
        if comp_len >= min_rich_completion_tokens:
            rich.append(ex)
        else:
            short.append(ex)
    local_rng.shuffle(rich)
    local_rng.shuffle(short)

    rich_cap = int(round(max_samples * rich_fraction))
    chosen_rich = list(rich[:rich_cap])
    rem_for_short = max(0, max_samples - len(chosen_rich))
    chosen_short = list(short[:rem_for_short])

    # If short pool was smaller than remainder, top up from remaining rich examples.
    still_needed = max_samples - (len(chosen_rich) + len(chosen_short))
    if still_needed > 0 and len(rich) > len(chosen_rich):
        chosen_rich.extend(rich[len(chosen_rich) : len(chosen_rich) + still_needed])

    selected = chosen_rich + chosen_short
    local_rng.shuffle(selected)
    stats = {
        "total_candidates": len(encoded_all),
        "rich_candidates": len(rich),
        "short_candidates": len(short),
        "selected_total": len(selected),
        "selected_rich": len(chosen_rich),
        "selected_short": len(chosen_short),
    }
    return selected, stats


def make_length_clustered_block_batches(
    blocks: Sequence[tuple[int, dict[str, Any]]],
    *,
    batch_blocks: int,
    rng: random.Random,
    cluster_window_mult: int = 8,
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Shuffle blocks, sort within (cluster_window_mult * batch_blocks) windows by context_len, then shuffle chunks."""
    if not blocks:
        return []
    eff_bsz = max(1, int(batch_blocks))
    indices = list(range(len(blocks)))
    rng.shuffle(indices)
    window_size = max(eff_bsz, eff_bsz * max(1, int(cluster_window_mult)))
    batches: list[list[tuple[int, dict[str, Any]]]] = []
    for start in range(0, len(indices), window_size):
        window = indices[start : start + window_size]
        window.sort(key=lambda idx: int(blocks[idx][1]["context_len"]))
        for b_start in range(0, len(window), eff_bsz):
            batches.append([blocks[i] for i in window[b_start : b_start + eff_bsz]])
    rng.shuffle(batches)
    return batches


def is_dspark_backbone_param(name: str) -> bool:
    """Return True for pretrained DSpark backbone/embedding params frozen in Phase 1 and 0.2x LR in Phase 2."""
    return (
        ".self_attn." in name
        or ".mlp." in name
        or name.startswith("markov_head.markov_w1.")
        or ".markov_w1." in name
    )


def resolve_warmup_head_steps(steps: int, warmup_head_steps: int = -1) -> int:
    """Resolve Phase-1 head/norm warmup steps (-1 => min(400, max(100, steps // 4)) if steps >= 200 else 0)."""
    eff_steps = max(0, int(steps))
    if int(warmup_head_steps) < 0:
        if eff_steps >= 200:
            return min(400, max(100, eff_steps // 4))
        return 0
    return min(int(warmup_head_steps), eff_steps)


def configure_dspark_phase(draft: Any, *, phase: int) -> tuple[list[Any], list[Any]]:
    """Configure parameter requires_grad for Phase 1 (head/norms only) or Phase 2 (all 54 params)."""
    if phase not in (1, 2):
        raise ValueError(f"Unsupported DSpark training phase {phase!r}; expected 1 or 2")
    head_params: list[Any] = []
    backbone_params: list[Any] = []
    for name, param in draft.named_parameters():
        is_backbone = is_dspark_backbone_param(name)
        if phase == 1:
            param.requires_grad_(not is_backbone)
        else:
            param.requires_grad_(True)
        if is_backbone:
            backbone_params.append(param)
        else:
            head_params.append(param)
    return head_params, backbone_params


def build_dspark_phase_optimizer(
    draft: Any,
    *,
    phase: int,
    lr: float,
    device: Any,
    backbone_scale: float = 0.2,
    head_scale: float = 1.0,
    weight_decay: float = 0.01,
) -> tuple[Any, list[dict[str, Any]], float]:
    """Build homogeneous-dtype FP32 AdamW optimizer for Phase 1 or Phase 2 (differential 2-group LR)."""
    head_params, backbone_params = configure_dspark_phase(draft, phase=phase)
    if phase == 1:
        lr_head_phase1 = max(float(lr) * 3.0, 1.0e-3)
        param_specs = [(p, lr_head_phase1, float(weight_decay)) for p in head_params]
        base_display_lr = lr_head_phase1
    else:
        lr_backbone = float(lr) * float(backbone_scale)
        lr_head = float(lr) * float(head_scale)
        param_specs = [
            (p, lr_backbone, float(weight_decay)) for p in backbone_params
        ] + [
            (p, lr_head, float(weight_decay)) for p in head_params
        ]
        base_display_lr = lr_head

    param_groups = build_homogeneous_dtype_adamw_param_groups(param_specs)
    prefer_fused = getattr(device, "type", str(device)) == "cuda"
    optimizer, _ = create_adamw_optimizer(
        param_groups,
        betas=(0.9, 0.95),
        prefer_fused=prefer_fused,
    )
    return optimizer, param_groups, base_display_lr


def compute_expected_accept_len(
    pred_ids: Any,
    target_ids: Any,
    valid_mask: Any,
) -> tuple[float, float, int]:
    """Compute 1.0 + mean consecutive prefix acceptance over blocks with >=1 valid slot.

    Returns (expected_accept_len, accepted_draft_sum, num_valid_blocks).
    """
    import torch

    valid_bool = valid_mask.to(dtype=torch.bool)
    has_valid = valid_bool.any(dim=1)
    n_valid_blocks = int(has_valid.sum().item())
    if n_valid_blocks == 0:
        return 1.0, 0.0, 0
    slot_match = valid_bool & (pred_ids == target_ids)
    prefix_match = torch.cumprod(slot_match.to(dtype=torch.long), dim=1)
    accepted_draft_per_block = prefix_match.sum(dim=1).float()
    accepted_sum = float(accepted_draft_per_block[has_valid].sum().item())
    return 1.0 + (accepted_sum / float(n_valid_blocks)), accepted_sum, n_valid_blocks


def compute_dspark_distill_loss_and_backward(
    *,
    draft: Any,
    draft_h_valid: Any,
    target_out_h_valid: Any,
    weights_valid: Any,
    lm_head_weight: Any,
    grad_accum: int = 1,
    temperature: float = 2.0,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
    chunk_rows: int = 256,
    autocast_ctx_fn: Any = None,
) -> float:
    """Chunked memory-efficient soft-logit KL + student-argmax CE distillation loss with exact backprop."""
    import torch
    import torch.nn.functional as F

    n_valid = int(draft_h_valid.shape[0])
    if n_valid == 0:
        return 0.0
    ctx_fn = autocast_ctx_fn if autocast_ctx_fn is not None else contextlib.nullcontext
    eff_chunk = max(1, int(chunk_rows))
    denom = weights_valid.float().sum().clamp_min(1e-8) * float(max(1, int(grad_accum)))
    kd_t = float(temperature)
    t_sq = kd_t * kd_t

    needs_grad = bool(draft_h_valid.requires_grad)
    grad_accum_buf = torch.zeros_like(draft_h_valid) if needs_grad else None
    total_loss_val = 0.0

    for c_start in range(0, n_valid, eff_chunk):
        c_end = min(n_valid, c_start + eff_chunk)
        w_chunk = weights_valid[c_start:c_end].float()
        with torch.no_grad():
            with ctx_fn():
                t_logits = draft.compute_softcapped_logits(target_out_h_valid[c_start:c_end], lm_head_weight)
            t_argmax = t_logits.argmax(dim=-1)
            t_probs = F.softmax(t_logits / kd_t, dim=-1)

        if needs_grad:
            h_chunk = draft_h_valid[c_start:c_end].detach().requires_grad_(True)
        else:
            h_chunk = draft_h_valid[c_start:c_end]

        with ctx_fn():
            d_logits = draft.compute_softcapped_logits(h_chunk, lm_head_weight)

        kl_row = F.kl_div(
            F.log_softmax(d_logits / kd_t, dim=-1),
            t_probs,
            reduction="none",
        ).sum(dim=-1)
        ce_row = F.cross_entropy(d_logits, t_argmax, reduction="none")
        loss_row = (float(kl_weight) * t_sq) * kl_row + float(ce_weight) * ce_row
        chunk_loss = (loss_row * w_chunk).sum() / denom
        if needs_grad:
            chunk_loss.backward()
            assert grad_accum_buf is not None and h_chunk.grad is not None
            grad_accum_buf[c_start:c_end].copy_(h_chunk.grad)
        total_loss_val += float(chunk_loss.item())

    if needs_grad:
        assert grad_accum_buf is not None
        draft_h_valid.backward(grad_accum_buf)
    return total_loss_val


# ---------------------------------------------------------------------------
# Pure-PyTorch DSpark 3-layer draft training module (exact match to dspark.py)
# ---------------------------------------------------------------------------

def _build_dspark_torch_module(spec: DSparkDraftSpec) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x_f * inv * weight.float()).to(x.dtype)

    def apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, rope_theta: float) -> torch.Tensor:
        # Supports [T, H, D] with positions [T] AND [B, T, H, D] with positions [B, T] or [1, T] or [T].
        d = x.shape[-1]
        half = d // 2
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half))
        )
        if x.ndim == 3:
            freqs = torch.outer(positions.float(), inv_freq)  # [T, D/2]
            cos = freqs.cos().unsqueeze(1)  # [T, 1, D/2]
            sin = freqs.sin().unsqueeze(1)
        elif x.ndim == 4:
            pos_2d = positions.unsqueeze(0) if positions.ndim == 1 else positions
            freqs = pos_2d.float().unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B|1, T, D/2]
            cos = freqs.cos().unsqueeze(2)  # [B|1, T, 1, D/2]
            sin = freqs.sin().unsqueeze(2)
        else:
            raise ValueError(f"apply_neox_rope expects 3D or 4D tensor, got shape {tuple(x.shape)}")
        x_f = x.float()
        x1 = x_f[..., :half]
        x2 = x_f[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        return torch.cat([out1, out2], dim=-1).to(x.dtype)

    class _DraftSelfAttn(nn.Module):
        def __init__(self, is_local: bool) -> None:
            super().__init__()
            h = spec.hidden_size
            q_dim = spec.num_attention_heads * spec.head_dim
            kv_dim = spec.num_key_value_heads * spec.head_dim
            self.is_local = is_local
            self.q_proj = nn.Linear(h, q_dim, bias=False)
            self.k_proj = nn.Linear(h, kv_dim, bias=False)
            self.v_proj = nn.Linear(h, kv_dim, bias=False)
            self.k_proj_ctx = nn.Linear(h, kv_dim, bias=False)
            self.v_proj_ctx = nn.Linear(h, kv_dim, bias=False)
            self.o_proj = nn.Linear(q_dim, h, bias=False)
            self.q_norm = nn.Module()
            self.q_norm.weight = nn.Parameter(torch.ones(spec.head_dim))
            self.k_norm = nn.Module()
            self.k_norm.weight = nn.Parameter(torch.ones(spec.head_dim))
            self.k_norm_ctx = nn.Module()
            self.k_norm_ctx.weight = nn.Parameter(torch.ones(spec.head_dim))

        def forward(
            self,
            x: torch.Tensor,
            block_positions: torch.Tensor,
            ctx_hidden: torch.Tensor,
            ctx_positions: torch.Tensor,
        ) -> torch.Tensor:
            # x: [B_blk, H], ctx_hidden: [C_vis, H]
            b_len = x.shape[0]
            c_len = ctx_hidden.shape[0]
            nh = spec.num_attention_heads
            nkv = spec.num_key_value_heads
            hd = spec.head_dim
            eps = spec.rms_norm_eps

            w_dtype = self.q_proj.weight.dtype
            x_in = x.to(w_dtype)
            ctx_in = ctx_hidden.to(w_dtype)

            q = self.q_proj(x_in).view(b_len, nh, hd)
            k_blk = self.k_proj(x_in).view(b_len, nkv, hd)
            v_blk = self.v_proj(x_in).view(b_len, nkv, hd)

            q = apply_neox_rope(rms_norm(q, self.q_norm.weight, eps), block_positions, spec.rope_theta)
            k_blk = apply_neox_rope(rms_norm(k_blk, self.k_norm.weight, eps), block_positions, spec.rope_theta)

            k_ctx = self.k_proj_ctx(ctx_in).view(c_len, nkv, hd)
            v_ctx = self.v_proj_ctx(ctx_in).view(c_len, nkv, hd)
            k_ctx = apply_neox_rope(rms_norm(k_ctx, self.k_norm_ctx.weight, eps), ctx_positions, spec.rope_theta)

            # All 8 block queries attend to visible context KV + all 8 block KV (DRAFT=True bidirectional block).
            v_all = torch.cat([v_ctx, v_blk], dim=0)
            k_all = torch.cat([k_ctx, k_blk], dim=0).to(v_all.dtype)
            q = q.to(v_all.dtype)

            rep = nh // nkv
            if rep > 1:
                k_all = k_all.repeat_interleave(rep, dim=1)
                v_all = v_all.repeat_interleave(rep, dim=1)

            q_t = q.transpose(0, 1).unsqueeze(0)        # [1, nh, B_blk, hd]
            k_t = k_all.transpose(0, 1).unsqueeze(0)    # [1, nh, K, hd]
            v_t = v_all.transpose(0, 1).unsqueeze(0)    # [1, nh, K, hd]
            attn_out = F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=None, is_causal=False, scale=hd**-0.5
            )
            attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().view(b_len, nh * hd)
            if not torch.is_autocast_enabled() and attn_out.dtype != self.o_proj.weight.dtype:
                attn_out = attn_out.to(self.o_proj.weight.dtype)
            return self.o_proj(attn_out)

        def forward_batched(
            self,
            x: torch.Tensor,                # [B, blk, H]
            block_positions: torch.Tensor,  # [B, blk]
            ctx_hidden: torch.Tensor,       # [B, C_max, H]
            ctx_positions: torch.Tensor,    # [C_max] or [1, C_max]
            attn_mask: torch.Tensor,        # [B, 1, blk, C_max + blk] bool
        ) -> torch.Tensor:
            bsz, b_len, _ = x.shape
            c_max = ctx_hidden.shape[1]
            nh = spec.num_attention_heads
            nkv = spec.num_key_value_heads
            hd = spec.head_dim
            eps = spec.rms_norm_eps

            w_dtype = self.q_proj.weight.dtype
            x_in = x.to(w_dtype)
            ctx_in = ctx_hidden.to(w_dtype)

            q = self.q_proj(x_in).view(bsz, b_len, nh, hd)
            k_blk = self.k_proj(x_in).view(bsz, b_len, nkv, hd)
            v_blk = self.v_proj(x_in).view(bsz, b_len, nkv, hd)

            q = apply_neox_rope(rms_norm(q, self.q_norm.weight, eps), block_positions, spec.rope_theta)
            k_blk = apply_neox_rope(rms_norm(k_blk, self.k_norm.weight, eps), block_positions, spec.rope_theta)

            k_ctx = self.k_proj_ctx(ctx_in).view(bsz, c_max, nkv, hd)
            v_ctx = self.v_proj_ctx(ctx_in).view(bsz, c_max, nkv, hd)
            k_ctx = apply_neox_rope(rms_norm(k_ctx, self.k_norm_ctx.weight, eps), ctx_positions, spec.rope_theta)

            v_all = torch.cat([v_ctx, v_blk], dim=1)                  # [B, C_max + blk, nkv, hd]
            k_all = torch.cat([k_ctx, k_blk], dim=1).to(v_all.dtype)  # [B, C_max + blk, nkv, hd]
            q = q.to(v_all.dtype)

            rep = nh // nkv
            if rep > 1:
                k_all = k_all.repeat_interleave(rep, dim=2)
                v_all = v_all.repeat_interleave(rep, dim=2)

            q_t = q.transpose(1, 2)       # [B, nh, blk, hd]
            k_t = k_all.transpose(1, 2)   # [B, nh, C_max + blk, hd]
            v_t = v_all.transpose(1, 2)   # [B, nh, C_max + blk, hd]
            attn_out = F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False, scale=hd**-0.5
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, b_len, nh * hd)
            if not torch.is_autocast_enabled() and attn_out.dtype != self.o_proj.weight.dtype:
                attn_out = attn_out.to(self.o_proj.weight.dtype)
            return self.o_proj(attn_out)

    class _DraftMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
            self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
            self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_in = x.to(self.gate_proj.weight.dtype)
            gate = self.gate_proj(x_in).float()
            up = self.up_proj(x_in).float()
            act = (F.silu(gate) * up).to(self.down_proj.weight.dtype)
            return self.down_proj(act)

    class _DraftLayer(nn.Module):
        def __init__(self, is_local: bool) -> None:
            super().__init__()
            h = spec.hidden_size
            self.input_layernorm = nn.Module()
            self.input_layernorm.weight = nn.Parameter(torch.ones(h))
            self.post_attention_layernorm = nn.Module()
            self.post_attention_layernorm.weight = nn.Parameter(torch.ones(h))
            self.dflare_norm = nn.Module()
            self.dflare_norm.weight = nn.Parameter(torch.ones(h))
            self.self_attn = _DraftSelfAttn(is_local=is_local)
            self.mlp = _DraftMLP()

        def forward(
            self,
            x: torch.Tensor,
            block_positions: torch.Tensor,
            ctx_hidden: torch.Tensor,
            ctx_positions: torch.Tensor,
        ) -> torch.Tensor:
            h = rms_norm(x, self.input_layernorm.weight, spec.rms_norm_eps)
            x = x + self.self_attn(h, block_positions, ctx_hidden, ctx_positions)
            h = rms_norm(x, self.post_attention_layernorm.weight, spec.rms_norm_eps)
            x = x + self.mlp(h)
            return x

        def forward_batched(
            self,
            x: torch.Tensor,
            block_positions: torch.Tensor,
            ctx_hidden: torch.Tensor,
            ctx_positions: torch.Tensor,
            attn_mask: torch.Tensor,
        ) -> torch.Tensor:
            h = rms_norm(x, self.input_layernorm.weight, spec.rms_norm_eps)
            x = x + self.self_attn.forward_batched(h, block_positions, ctx_hidden, ctx_positions, attn_mask)
            h = rms_norm(x, self.post_attention_layernorm.weight, spec.rms_norm_eps)
            x = x + self.mlp(h)
            return x

    class _MarkovHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            h, r = spec.hidden_size, spec.markov_rank
            self.dflare_norm = nn.Module()
            self.dflare_norm.weight = nn.Parameter(torch.ones(h))
            self.markov_w1 = nn.Embedding(spec.padded_vocab_size, r)
            self.rnn_proj = nn.Linear(2 * r + 2 * h, 3 * r, bias=True)
            self.hidden_out = nn.Linear(r, h, bias=True)

        def step(
            self,
            state: torch.Tensor,
            prev_token: torch.Tensor,
            draft_hidden: torch.Tensor,
            f_rnn: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Inputs all 2D [B, dim], prev_token [B]
            w_dtype = self.rnn_proj.weight.dtype
            tok_emb = self.markov_w1(prev_token).to(w_dtype)
            cat_in = torch.cat(
                [state.to(w_dtype), tok_emb, draft_hidden.to(w_dtype), f_rnn.to(w_dtype)],
                dim=-1,
            )
            raw = self.rnn_proj(cat_in).float()
            r = spec.markov_rank
            gate_raw, cand_raw, out_raw = raw[..., :r], raw[..., r : 2 * r], raw[..., 2 * r :]
            gate = torch.sigmoid(gate_raw)
            cand = torch.tanh(cand_raw)
            new_state = (gate * state.float() + (1.0 - gate) * cand).to(w_dtype)
            latent = torch.tanh(out_raw).to(self.hidden_out.weight.dtype)
            delta_hidden = self.hidden_out(latent)
            return new_state, delta_hidden

    class TrainableDSparkDraft(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spec = spec
            self.layers = nn.ModuleList(
                _DraftLayer(is_local=(i in spec.local_layer_ids))
                for i in range(spec.num_hidden_layers)
            )
            self.norm = nn.Module()
            self.norm.weight = nn.Parameter(torch.ones(spec.hidden_size))
            self.markov_head = _MarkovHead()
            self.fuse_weight = nn.Parameter(
                torch.zeros(spec.num_hidden_layers + 1, len(spec.target_layer_ids))
            )
            self.mask_embed = nn.Parameter(torch.zeros(spec.hidden_size))

        def mix_features(self, features: torch.Tensor, row: int, norm_weight: torch.Tensor) -> torch.Tensor:
            # features: [..., n_taps, H] (supports both [L, n_taps, H] and [B, C_max, n_taps, H])
            alpha = torch.softmax(self.fuse_weight[row].float(), dim=-1)
            alpha_shape = [1] * (features.ndim - 2) + [-1, 1]
            mixed = (features.float() * alpha.view(*alpha_shape)).sum(dim=-2)
            inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + spec.rms_norm_eps)
            return (mixed * inv * norm_weight.float()).to(norm_weight.dtype)

        def forward_backbone_batched(
            self,
            *,
            context_features_padded: torch.Tensor,  # [B, C_max, n_taps, H]
            context_lens: torch.Tensor,             # [B] long (1 <= c_len <= C_max)
            anchor_embeds_normed: torch.Tensor,     # [B, H]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Run 3-layer batched draft transformer and return (sample_hidden [B, n_spec, H], f_rnn [B, H])."""
            bsz = int(context_features_padded.shape[0])
            c_max = int(context_features_padded.shape[1])
            block = spec.block_size
            device = context_features_padded.device
            c_lens = context_lens.to(device=device, dtype=torch.long)

            x = self.mask_embed.view(1, 1, -1).expand(bsz, block, -1).clone()
            x[:, 0, :] = anchor_embeds_normed.to(device=x.device, dtype=x.dtype)
            block_positions = c_lens.unsqueeze(1) + torch.arange(block, device=device, dtype=torch.long).unsqueeze(0)
            ctx_positions = torch.arange(c_max, device=device, dtype=torch.long)
            key_idx = ctx_positions.unsqueeze(0)  # [1, C_max]
            blk_valid = torch.ones((bsz, block), device=device, dtype=torch.bool)

            for i, layer in enumerate(self.layers):
                is_local = i in spec.local_layer_ids
                if is_local and spec.sliding_window_size > 0:
                    ctx_starts = (c_lens - spec.sliding_window_size).clamp_min(0)
                else:
                    ctx_starts = torch.zeros_like(c_lens)
                ctx_valid = (key_idx >= ctx_starts.unsqueeze(1)) & (key_idx < c_lens.unsqueeze(1))
                attn_mask = (
                    torch.cat([ctx_valid, blk_valid], dim=1)
                    .unsqueeze(1)
                    .unsqueeze(2)
                    .expand(bsz, 1, block, c_max + block)
                )
                ctx_mixed = self.mix_features(context_features_padded, i, layer.dflare_norm.weight)
                x = layer.forward_batched(x, block_positions, ctx_mixed, ctx_positions, attn_mask)

            head_hidden = rms_norm(x, self.norm.weight, spec.rms_norm_eps)  # [B, block, H]
            sample_hidden = head_hidden[:, 1:, :]  # [B, n_spec, H]

            batch_idx = torch.arange(bsz, device=device, dtype=torch.long)
            last_ctx = context_features_padded[batch_idx, c_lens - 1].unsqueeze(1)  # [B, 1, n_taps, H]
            f_rnn = self.mix_features(
                last_ctx,
                spec.num_hidden_layers,
                self.markov_head.dflare_norm.weight,
            ).squeeze(1)  # [B, H]
            return sample_hidden, f_rnn

        def forward_hidden_batched(
            self,
            *,
            context_features_padded: torch.Tensor,  # [B, C_max, n_taps, H]
            context_lens: torch.Tensor,             # [B] long (1 <= c_len <= C_max)
            anchor_embeds_normed: torch.Tensor,     # [B, H]
            prev_ids: torch.Tensor,                 # [B, n_spec] long
        ) -> torch.Tensor:
            """Batched teacher-forced forward returning [B, n_spec, H] combined pre-lm_head hidden states."""
            sample_hidden, f_rnn = self.forward_backbone_batched(
                context_features_padded=context_features_padded,
                context_lens=context_lens,
                anchor_embeds_normed=anchor_embeds_normed,
            )
            bsz = int(sample_hidden.shape[0])
            n_spec = spec.block_size - 1
            state = sample_hidden.new_zeros((bsz, spec.markov_rank), dtype=self.markov_head.rnn_proj.weight.dtype)
            prev_dev = prev_ids.to(device=sample_hidden.device, dtype=torch.long)
            combined_hiddens: list[torch.Tensor] = []
            for s in range(n_spec):
                state, delta_h = self.markov_head.step(
                    state=state,
                    prev_token=prev_dev[:, s],
                    draft_hidden=sample_hidden[:, s, :],
                    f_rnn=f_rnn,
                )
                combined_hiddens.append(sample_hidden[:, s, :].float() + delta_h.float())
            return torch.stack(combined_hiddens, dim=1)  # [B, n_spec, H]

        @torch.no_grad()
        def rollout_greedy_batched(
            self,
            *,
            context_features_padded: torch.Tensor,  # [B, C_max, n_taps, H]
            context_lens: torch.Tensor,             # [B] long (1 <= c_len <= C_max)
            anchor_ids: torch.Tensor,               # [B] long
            anchor_embeds_normed: torch.Tensor,     # [B, H]
            lm_head_weight: torch.Tensor,           # [V_valid, H]
        ) -> torch.Tensor:
            """Autoregressive greedy 7-step rollout matching Inkling2DSparkSpeculator._sample_sequential."""
            sample_hidden, f_rnn = self.forward_backbone_batched(
                context_features_padded=context_features_padded,
                context_lens=context_lens,
                anchor_embeds_normed=anchor_embeds_normed,
            )
            bsz = int(sample_hidden.shape[0])
            n_spec = spec.block_size - 1
            lm_w = lm_head_weight[: spec.vocab_size]
            state = sample_hidden.new_zeros((bsz, spec.markov_rank), dtype=self.markov_head.rnn_proj.weight.dtype)
            prev = anchor_ids.to(device=sample_hidden.device, dtype=torch.long)
            softcap = spec.final_logit_softcapping
            preds: list[torch.Tensor] = []
            for s in range(n_spec):
                sh_s = sample_hidden[:, s, :]
                state, delta_h = self.markov_head.step(
                    state=state,
                    prev_token=prev,
                    draft_hidden=sh_s,
                    f_rnn=f_rnn,
                )
                base_logits_s = F.linear(sh_s.to(lm_w.dtype), lm_w)
                delta_logits_s = F.linear(delta_h.to(lm_w.dtype), lm_w)
                raw_logits = base_logits_s.float() + delta_logits_s.float()
                if softcap and softcap > 0.0:
                    logits_s = softcap * torch.tanh(raw_logits / softcap)
                else:
                    logits_s = raw_logits
                prev = logits_s.argmax(dim=-1)
                preds.append(prev)
            return torch.stack(preds, dim=1)  # [B, n_spec]

        def forward_hidden_only(
            self,
            *,
            context_features: torch.Tensor,  # [C, n_taps, H] BF16 or FP32
            anchor_embed_normed: torch.Tensor,  # [H] BF16 or FP32
            prev_ids: torch.Tensor,  # [n_spec] long (teacher-forced prev tokens starting with anchor)
        ) -> torch.Tensor:
            # Returns combined pre-lm_head hidden states [n_spec, H] for batched lm_head projection.
            c_len = context_features.shape[0]
            block = spec.block_size
            device = context_features.device

            x = self.mask_embed.unsqueeze(0).expand(block, -1).clone()
            x[0] = anchor_embed_normed.to(device=x.device, dtype=x.dtype)
            block_positions = torch.arange(c_len, c_len + block, device=device, dtype=torch.long)

            for i, layer in enumerate(self.layers):
                ctx_start, ctx_end = visible_context_range(
                    context_len=c_len,
                    is_local=(i in spec.local_layer_ids),
                    sliding_window_size=spec.sliding_window_size,
                )
                ctx_slice = context_features[ctx_start:ctx_end]
                ctx_pos = torch.arange(ctx_start, ctx_end, device=device, dtype=torch.long)
                ctx_mixed = self.mix_features(ctx_slice, i, layer.dflare_norm.weight)
                x = layer(x, block_positions, ctx_mixed, ctx_pos)

            head_hidden = rms_norm(x, self.norm.weight, spec.rms_norm_eps)  # [8, H]
            # sample_from_anchor=False: slots 1..7 predict target tokens 1..7.
            sample_hidden = head_hidden[1:]  # [7, H]

            f_rnn = self.mix_features(
                context_features[-1:].contiguous(),
                spec.num_hidden_layers,
                self.markov_head.dflare_norm.weight,
            )  # [1, H]

            state = sample_hidden.new_zeros((1, spec.markov_rank), dtype=self.markov_head.rnn_proj.weight.dtype)
            combined_hiddens: list[torch.Tensor] = []
            for s in range(block - 1):
                state, delta_h = self.markov_head.step(
                    state=state,
                    prev_token=prev_ids[s : s + 1],
                    draft_hidden=sample_hidden[s : s + 1],
                    f_rnn=f_rnn,
                )
                # Exact algebra: lm_head(sample_hidden) + lm_head(delta_h) == lm_head(sample_hidden + delta_h).
                combined_hiddens.append(sample_hidden[s : s + 1].float() + delta_h.float())

            return torch.cat(combined_hiddens, dim=0)  # [7, H]

        def compute_softcapped_logits(
            self,
            hidden: torch.Tensor,
            lm_head_weight: torch.Tensor,
        ) -> torch.Tensor:
            raw_logits = F.linear(hidden.to(lm_head_weight.dtype), lm_head_weight)
            softcap = spec.final_logit_softcapping
            if softcap and softcap > 0.0:
                return softcap * torch.tanh(raw_logits.float() / softcap)
            return raw_logits.float()

        def forward_block_logits(
            self,
            *,
            context_features: torch.Tensor,  # [C, n_taps, H] BF16 or FP32
            anchor_embed_normed: torch.Tensor,  # [H] BF16 or FP32
            prev_ids: torch.Tensor,  # [n_spec] long (teacher-forced prev tokens starting with anchor)
            lm_head_weight: torch.Tensor,  # [V_valid, H] BF16 or FP32 (frozen target CT1 lm_head)
        ) -> torch.Tensor:
            stacked_h = self.forward_hidden_only(
                context_features=context_features,
                anchor_embed_normed=anchor_embed_normed,
                prev_ids=prev_ids,
            )
            return self.compute_softcapped_logits(stacked_h, lm_head_weight)

    return TrainableDSparkDraft()


def _load_target_embed_and_head(
    ct1_vllm_dir: Path,
    spec: DSparkDraftSpec,
    device: Any,
) -> tuple[Any, Any, Any]:
    """Load frozen target embed_tokens, embed_norm, and unembed (lm_head) weights from vLLM shards."""
    from safetensors import safe_open
    import torch

    index_path = ct1_vllm_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = {}

    wanted = {
        "embed": "model.llm.embed.weight",
        "embed_norm": "model.llm.embed_norm.weight",
        "unembed": "model.llm.unembed.weight",
    }
    loaded: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for alias, key in wanted.items():
        shard = weight_map.get(key, "model.safetensors")
        by_shard.setdefault(shard, []).append((alias, key))

    for shard_name, items in by_shard.items():
        with safe_open(ct1_vllm_dir / shard_name, framework="pt", device="cpu") as sf:
            for alias, key in items:
                loaded[alias] = sf.get_tensor(key).to(device=device, dtype=torch.bfloat16)

    embed_weight = loaded["embed"]
    embed_norm_weight = loaded["embed_norm"]
    lm_head_weight = loaded["unembed"][: spec.vocab_size].contiguous()
    return embed_weight, embed_norm_weight, lm_head_weight


def _slice_aligned_prefill_features(
    captured: Sequence[tuple[Any, Any | None]],
    seqs: Sequence[Sequence[int]],
    *,
    require_id_verification: bool = True,
) -> list[Any] | None:
    """Slice prefill aux features with exact embed_tokens input_ids verification (handling reordering safely)."""
    import torch

    needed = sum(len(s) for s in seqs)
    if needed <= 0:
        return []
    prefill_entry = next((entry for entry in captured if int(entry[0].shape[0]) >= needed), None)
    if prefill_entry is None:
        return None
    prefill_tensor, captured_ids = prefill_entry

    if captured_ids is None:
        if require_id_verification:
            return None
        offset = 0
        out_unverified: list[torch.Tensor] = []
        for s in seqs:
            n = len(s)
            out_unverified.append(prefill_tensor[offset : offset + n].clone())
            offset += n
        return out_unverified

    cap_flat = captured_ids.reshape(-1).cpu()
    expected_flat = torch.tensor([int(tok) for s in seqs for tok in s], dtype=cap_flat.dtype)
    if int(cap_flat.shape[0]) >= needed and bool(torch.equal(cap_flat[:needed], expected_flat)):
        offset = 0
        out_fast: list[torch.Tensor] = []
        for s in seqs:
            n = len(s)
            out_fast.append(prefill_tensor[offset : offset + n].clone())
            offset += n
        return out_fast

    if len(seqs) <= 1 or int(cap_flat.shape[0]) < needed:
        return None

    # Attempt exact permutation-aligned matching if vLLM reordered requests inside the prefill batch.
    cap_list = cap_flat[:needed].tolist()
    seq_lists = [list(int(t) for t in s) for s in seqs]
    order_by_len = sorted(range(len(seq_lists)), key=lambda i: -len(seq_lists[i]))
    matched_offsets: dict[int, int] = {}
    used: set[int] = set()
    pos = 0
    while pos < needed:
        found_idx: int | None = None
        for idx in order_by_len:
            if idx in used:
                continue
            s_toks = seq_lists[idx]
            n = len(s_toks)
            if pos + n <= needed and cap_list[pos : pos + n] == s_toks:
                found_idx = idx
                break
        if found_idx is None:
            return None
        matched_offsets[found_idx] = pos
        used.add(found_idx)
        pos += len(seq_lists[found_idx])

    if len(matched_offsets) != len(seq_lists):
        return None
    return [
        prefill_tensor[matched_offsets[i] : matched_offsets[i] + len(seq_lists[i])].clone()
        for i in range(len(seq_lists))
    ]


def _verify_inprocess_vllm_speculator_parity(
    worker: Any,
    draft_module: Any,
    stock_state: Mapping[str, Any],
    sample_features: Any,
    sample_example: Mapping[str, Any],
    embed_w: Any,
    embed_norm_w: Any,
    lm_head_w: Any,
    spec: DSparkDraftSpec,
) -> dict[str, Any]:
    """Verify TrainableDSparkDraft mix, compute_f_rnn, and markov_head against live vLLM Inkling2DSparkSpeculator."""
    import torch

    model_runner = getattr(worker, "model_runner", None)
    speculator = getattr(model_runner, "speculator", None)
    if speculator is None:
        logger.warning("In-process vLLM DSpark parity skipped: worker.model_runner.speculator is None")
        return {"verified": False, "reason": "speculator_missing"}

    try:
        vllm_dspark = speculator.model
        vllm_decoder = vllm_dspark.model
        vllm_markov = vllm_decoder.markov_head

        vllm_device = next(vllm_decoder.parameters()).device
        draft_module = draft_module.to(device=vllm_device, dtype=torch.float32)
        draft_module.load_state_dict(
            {k: v.to(device=vllm_device, dtype=torch.float32) for k, v in stock_state.items()},
            strict=True,
        )
        draft_module.eval()

        prompt_len = int(sample_example["prompt_len"][0])
        input_ids = [int(t) for t in sample_example["input_ids"]]
        comp_ids = input_ids[prompt_len:]
        blocks = build_draft_blocks_for_sequence(
            prompt_len=prompt_len,
            completion_ids=comp_ids,
            block_size=spec.block_size,
            stride=1,
        )
        if blocks:
            blk = blocks[0]
            c_len = int(blk["context_len"])
            anchor_id = int(blk["anchor_id"])
            prev_ids = [int(t) for t in blk["prev_ids"]]
        else:
            c_len = max(1, min(prompt_len, int(sample_features.shape[0]) - 1))
            anchor_id = input_ids[min(c_len, len(input_ids) - 1)]
            prev_ids = [anchor_id] * (spec.block_size - 1)

        with torch.no_grad():
            ctx_feats = sample_features[:c_len].to(device=vllm_device, dtype=torch.bfloat16).contiguous()
            ctx_flat = ctx_feats.reshape(c_len, -1).contiguous()

            mix_max_diff = 0.0
            for i in range(spec.num_hidden_layers):
                vllm_mixed = vllm_decoder.mix(ctx_flat, i, vllm_decoder.layers[i].dflare_norm)
                ours_mixed = draft_module.mix_features(ctx_feats, i, draft_module.layers[i].dflare_norm.weight)
                diff = float((vllm_mixed.float() - ours_mixed.float()).abs().max().item())
                mix_max_diff = max(mix_max_diff, diff)

            last_flat = ctx_feats[-1:].reshape(1, -1).contiguous()
            vllm_f_rnn = vllm_dspark.compute_f_rnn(last_flat)
            ours_f_rnn = draft_module.mix_features(
                ctx_feats[-1:].contiguous(),
                spec.num_hidden_layers,
                draft_module.markov_head.dflare_norm.weight,
            )
            f_rnn_max_diff = float((vllm_f_rnn.float() - ours_f_rnn.float()).abs().max().item())

            # Run draft backbone on this block to produce realistic sample_hidden [n_spec, H] for markov_head parity.
            emb_row = embed_w[anchor_id].to(device=vllm_device, dtype=torch.float32)
            emb_norm = embed_norm_w.reshape(-1).to(device=vllm_device, dtype=torch.float32)
            inv = torch.rsqrt(emb_row.pow(2).mean() + spec.rms_norm_eps)
            anchor_embed_normed = (emb_row * inv * emb_norm).to(torch.bfloat16).unsqueeze(0)  # [1, H]
            sample_hidden, _ = draft_module.forward_backbone_batched(
                context_features_padded=ctx_feats.unsqueeze(0),
                context_lens=torch.tensor([c_len], dtype=torch.long, device=vllm_device),
                anchor_embeds_normed=anchor_embed_normed,
            )
            sample_hidden_bf16 = sample_hidden[0].to(dtype=torch.bfloat16).contiguous()  # [n_spec, H]
            n_spec = spec.block_size - 1

            vllm_base_logits = vllm_dspark.compute_base_logits(sample_hidden_bf16).view(1, n_spec, -1)
            vllm_ctx = vllm_markov.context(sample_hidden_bf16, vllm_f_rnn)
            vllm_state = sample_hidden_bf16.new_zeros((1, spec.markov_rank))
            ours_state = sample_hidden_bf16.new_zeros(
                (1, spec.markov_rank), dtype=draft_module.markov_head.rnn_proj.weight.dtype
            )
            prev_t = torch.tensor(prev_ids, dtype=torch.long, device=vllm_device)
            lm_head_dev = lm_head_w[: spec.vocab_size].to(device=vllm_device, dtype=torch.bfloat16)

            logits_max_diff = 0.0
            top1_matches = 0
            for s in range(n_spec):
                vllm_state, vllm_bias = vllm_markov.step(vllm_state, prev_t[s : s + 1], vllm_ctx[s])
                vllm_logits_s = vllm_dspark.markov_logits(vllm_base_logits[:, s], vllm_bias)

                ours_state, ours_delta_h = draft_module.markov_head.step(
                    ours_state,
                    prev_t[s : s + 1],
                    sample_hidden_bf16[s : s + 1],
                    ours_f_rnn,
                )
                ours_combined_h = sample_hidden_bf16[s : s + 1].float() + ours_delta_h.float()
                ours_logits_s = draft_module.compute_softcapped_logits(ours_combined_h, lm_head_dev)

                step_diff = float((vllm_logits_s.float() - ours_logits_s.float()).abs().max().item())
                logits_max_diff = max(logits_max_diff, step_diff)
                if int(vllm_logits_s.argmax(dim=-1).item()) == int(ours_logits_s.argmax(dim=-1).item()):
                    top1_matches += 1

            top1_match = float(top1_matches) / float(max(1, n_spec))

        logger.info(
            "In-process vLLM DSpark speculator parity: mix_max_diff=%.3e | f_rnn_max_diff=%.3e | "
            "logits_max_diff=%.3e | top1_match=%.4f (%d/%d)",
            mix_max_diff,
            f_rnn_max_diff,
            logits_max_diff,
            top1_match,
            top1_matches,
            n_spec,
        )
        return {
            "verified": True,
            "mix_max_diff": mix_max_diff,
            "f_rnn_max_diff": f_rnn_max_diff,
            "logits_max_diff": logits_max_diff,
            "top1_match": top1_match,
            "top1_matches": top1_matches,
            "n_spec": n_spec,
        }
    except Exception as exc:
        logger.warning("In-process vLLM DSpark speculator parity check warning: %s", exc)
        return {"verified": False, "reason": f"{type(exc).__name__}: {exc}"}


def _extract_target_aux_features_vllm(
    ct1_vllm_dir: Path,
    sequences: Sequence[Sequence[int]],
    spec: DSparkDraftSpec,
    max_seq_len: int,
    *,
    sample_examples: Sequence[Mapping[str, Any]] | None = None,
    stock_state: Mapping[str, Any] | None = None,
    parity_report_out: dict[str, Any] | None = None,
) -> list[Any] | None:
    """Capture exact (5, 23, 41, 48) aux hidden states via in-process vLLM Inkling2LoopModel."""
    import torch

    prev_mp = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    llm = None
    hook_handle = None
    embed_hook_handle = None
    try:
        import vllm
        from vllm.inputs import TokensPrompt

        sm90_patches = get_profile("inkling-2-mini").engine.sm90_patches
        with Sm90BootstrapContext(sm90_patches):
            llm = vllm.LLM(
                model=str(ct1_vllm_dir),
                language_model_only=True,
                enforce_eager=True,
                enable_prefix_caching=False,
                max_model_len=max_seq_len + 16,
                max_num_seqs=64,
                max_num_batched_tokens=max(16384, max_seq_len * 4),
                gpu_memory_utilization=0.55,
                speculative_config={"method": "dspark", "num_speculative_tokens": spec.block_size - 1},
                seed=0,
            )

        # Locate in-process Inkling2LoopModel inside vLLM V1 EngineCore.
        ec = llm.llm_engine.engine_core
        while hasattr(ec, "engine_core"):
            ec = ec.engine_core
        driver = ec.model_executor.driver_worker
        worker = getattr(driver, "worker", driver)
        root_model = worker.model_runner.model
        lm = root_model.get_language_model() if hasattr(root_model, "get_language_model") else root_model
        loop_model = getattr(lm, "model", lm)
        loop_model.aux_hidden_state_layers = spec.target_layer_ids

        last_embed_ids: list[torch.Tensor | None] = [None]
        embed_mod = getattr(loop_model, "embed_tokens", None) or getattr(lm, "embed_tokens", None)
        if embed_mod is not None:

            def _embed_pre_hook(_mod: Any, args: Any) -> None:
                if args and isinstance(args[0], torch.Tensor):
                    last_embed_ids[0] = args[0].detach().cpu()

            embed_hook_handle = embed_mod.register_forward_pre_hook(_embed_pre_hook)

        captured: list[tuple[torch.Tensor, torch.Tensor | None]] = []

        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], list):
                taps = output[1]
                if len(taps) == len(spec.target_layer_ids):
                    stacked = torch.stack([t.detach().to(torch.bfloat16) for t in taps], dim=1)
                    ids_snap = last_embed_ids[0]
                    captured.append(
                        (stacked.cpu(), ids_snap.reshape(-1).clone() if ids_snap is not None else None)
                    )

        hook_handle = loop_model.register_forward_hook(_hook)
        sp = vllm.SamplingParams(temperature=0.0, max_tokens=1)
        features_by_seq: list[torch.Tensor] = []

        # Flush whenever >= 48 seqs OR tokens exceed max(8192, max_seq_len * 2) so every flush runs in 1 prefill pass.
        batch_seqs: list[list[int]] = []
        batch_toks = 0
        seq_cap = 48
        token_cap = max(8192, max_seq_len * 2)
        fallback_warned = False

        def _flush_batch(seqs: list[list[int]]) -> None:
            nonlocal fallback_warned
            if not seqs:
                return
            captured.clear()
            last_embed_ids[0] = None
            prompts = [TokensPrompt(prompt_token_ids=list(s)) for s in seqs]
            llm.generate(prompts, sp, use_tqdm=False)
            if not captured:
                raise RuntimeError("vLLM aux hidden state hook did not capture any forward output")
            aligned = _slice_aligned_prefill_features(
                captured,
                seqs,
                require_id_verification=(embed_hook_handle is not None),
            )
            if aligned is not None:
                features_by_seq.extend(aligned)
                return

            if len(seqs) > 1:
                if not fallback_warned:
                    logger.warning(
                        "vLLM prefill input_ids alignment fell back to single-sequence flush "
                        "(batch=%d, captured_shapes=%s)",
                        len(seqs),
                        [tuple(c[0].shape) for c in captured],
                    )
                    fallback_warned = True
                for single in seqs:
                    _flush_batch([single])
                return

            needed = len(seqs[0])
            raise RuntimeError(
                f"Single-sequence vLLM aux prefill alignment failed for len={needed}; "
                f"captured shapes={[tuple(c[0].shape) for c in captured]}"
            )

        for seq in sequences:
            s_list = list(seq)
            if batch_seqs and (len(batch_seqs) >= seq_cap or batch_toks + len(s_list) > token_cap):
                _flush_batch(batch_seqs)
                batch_seqs = []
                batch_toks = 0
            batch_seqs.append(s_list)
            batch_toks += len(s_list)
        _flush_batch(batch_seqs)

        # In-process live vLLM DSpark speculator parity verification right before tearing down llm.
        if features_by_seq and sample_examples:
            sample_idx = next(
                (
                    idx
                    for idx, ex in enumerate(sample_examples)
                    if (len(ex["input_ids"]) - int(ex["prompt_len"][0])) >= 2
                ),
                0,
            )
            eff_stock_state = stock_state
            if eff_stock_state is None:
                stock_mtp_path = ct1_vllm_dir / "mtp.safetensors"
                if stock_mtp_path.is_file():
                    from safetensors import safe_open

                    loaded_stock: dict[str, torch.Tensor] = {}
                    with safe_open(stock_mtp_path, framework="pt", device="cpu") as sf:
                        for k in sf.keys():
                            loaded_stock[k] = sf.get_tensor(k).to(dtype=torch.float32)
                    eff_stock_state = loaded_stock
            if eff_stock_state is not None:
                embed_w = getattr(getattr(loop_model, "embed_tokens", None), "weight", None)
                embed_norm_w = getattr(getattr(loop_model, "embed_norm", None), "weight", None)
                lm_head_w = getattr(getattr(lm, "lm_head", None), "weight", None)
                if embed_w is None or embed_norm_w is None or lm_head_w is None:
                    embed_w, embed_norm_w, lm_head_w = _load_target_embed_and_head(
                        ct1_vllm_dir, spec, torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    )
                parity_draft = _build_dspark_torch_module(spec)
                parity_res = _verify_inprocess_vllm_speculator_parity(
                    worker,
                    parity_draft,
                    eff_stock_state,
                    features_by_seq[sample_idx],
                    sample_examples[sample_idx],
                    embed_w,
                    embed_norm_w,
                    lm_head_w,
                    spec,
                )
                if parity_report_out is not None:
                    parity_report_out.update(parity_res)
                del parity_draft

        return features_by_seq
    except Exception as exc:
        logger.warning("In-process vLLM aux feature extraction unavailable (%s); will try HF fallback", exc)
        return None
    finally:
        if embed_hook_handle is not None:
            embed_hook_handle.remove()
        if hook_handle is not None:
            hook_handle.remove()
        if llm is not None:
            del llm
        if prev_mp is None:
            os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
        else:
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = prev_mp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def _read_target_passes_and_topk_from_config(ct1_vllm_dir: Path | None) -> tuple[int | None, int | None]:
    if ct1_vllm_dir is None:
        return None, None
    cfg_path = ct1_vllm_dir / "config.json"
    if not cfg_path.is_file():
        return None, None
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None, None
    text_cfg = data.get("text_config")
    if not isinstance(text_cfg, dict):
        return None, None
    target_topk = (
        int(text_cfg["num_experts_per_tok"])
        if text_cfg.get("num_experts_per_tok") is not None
        else None
    )
    loop_cfg = text_cfg.get("loop_config")
    target_num_passes = (
        int(loop_cfg["num_passes"])
        if isinstance(loop_cfg, dict) and loop_cfg.get("num_passes") is not None
        else None
    )
    return target_num_passes, target_topk


def _apply_direct_overrides_by_suffix(model: Any, overrides_path: Path) -> int:
    """Apply direct_vllm_overrides.safetensors onto merged HF model by exact suffix + shape match."""
    import torch
    from safetensors import safe_open

    if not overrides_path.is_file():
        return 0
    named_params = list(model.named_parameters())
    applied = 0
    with safe_open(overrides_path, framework="pt", device="cpu") as ovf:
        for vllm_key in ovf.keys():
            matched = match_direct_vllm_key(vllm_key)
            if matched is None:
                continue
            kind, layer_idx, _ = matched
            ov_tensor = ovf.get_tensor(vllm_key)
            suffixes = _candidate_hf_suffixes_for_direct_vllm_key(kind, layer_idx)
            for suffix in suffixes:
                found_param = None
                for name, param in named_params:
                    if ".visual." in name or ".mlp.experts" in name or ".lora_" in name:
                        continue
                    if (name == suffix or name.endswith("." + suffix)) and tuple(param.shape) == tuple(
                        ov_tensor.shape
                    ):
                        found_param = param
                        break
                if found_param is not None:
                    with torch.no_grad():
                        found_param.copy_(ov_tensor.to(device=found_param.device, dtype=found_param.dtype))
                    applied += 1
                    break
    return applied


def _extract_target_aux_features_hf(
    *,
    base_hf_dir: Path,
    v5_peft_dir: Path,
    ct1_adapter_dir: Path,
    sequences: Sequence[Sequence[int]],
    spec: DSparkDraftSpec,
    ct1_vllm_dir: Path | None = None,
) -> list[Any]:
    """Fallback target aux feature extractor via HF transformers merged v5 + CT1 LoRA."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText

    hf_config = None
    try:
        from transformers import Inkling2LoopConfig

        hf_config = Inkling2LoopConfig.from_pretrained(str(base_hf_dir))
    except Exception:
        hf_config = AutoConfig.from_pretrained(str(base_hf_dir))

    target_num_passes, target_topk = _read_target_passes_and_topk_from_config(ct1_vllm_dir)
    if target_num_passes is not None or target_topk is not None:
        text_cfg = getattr(hf_config, "text_config", hf_config)
        eff_passes = (
            target_num_passes
            if target_num_passes is not None
            else int(getattr(text_cfg, "loop_config", {}).get("num_passes", 3))
        )
        eff_topk = (
            target_topk
            if target_topk is not None
            else int(getattr(text_cfg, "num_experts_per_tok", 8))
        )
        configure_hf_config_for_ct1_distill(
            hf_config,
            target_num_passes=eff_passes,
            target_topk=eff_topk,
        )

    device_map = {"": "cuda"} if torch.cuda.is_available() else None
    try:
        base = AutoModelForImageTextToText.from_pretrained(
            str(base_hf_dir),
            config=hf_config,
            dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation="eager",
            experts_implementation="grouped_mm",
        )
    except (ValueError, NotImplementedError, RuntimeError, TypeError):
        base = AutoModelForImageTextToText.from_pretrained(
            str(base_hf_dir),
            config=hf_config,
            dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation="eager",
            experts_implementation="eager",
        )

    install_fast_causal_conv1d_patch()

    v5_model = PeftModel.from_pretrained(
        base,
        str(v5_peft_dir),
        strict_adapter_check="error",
        device_map=device_map,
    ).merge_and_unload()
    model = PeftModel.from_pretrained(
        v5_model,
        str(ct1_adapter_dir),
        strict_adapter_check="error",
        device_map=device_map,
    ).merge_and_unload()

    if ct1_vllm_dir is not None:
        sync_report = sync_vllm_router_and_norm_state(model, ct1_vllm_dir)
        logger.info(
            "Synced %d/%d router/norm tensors onto HF MTP feature extractor (buffers=%d)",
            sync_report["synced_count"],
            sync_report["candidate_count"],
            sync_report["synced_buffers_count"],
        )

    overrides_path = ct1_adapter_dir / DIRECT_VLLM_OVERRIDES_FILENAME
    if overrides_path.is_file():
        applied_ov = _apply_direct_overrides_by_suffix(model, overrides_path)
        logger.info("Applied %d direct router/norm overrides onto HF MTP feature extractor", applied_ov)

    model.eval()
    device = next(model.parameters()).device
    if target_num_passes is not None and target_topk is not None:
        _verify_layer6_loop_passes(
            model,
            target_num_passes=target_num_passes,
            target_topk=target_topk,
            device=device,
        )

    features_by_seq: list[torch.Tensor] = []
    with torch.no_grad():
        for seq in sequences:
            input_ids = torch.tensor([list(seq)], dtype=torch.long, device=device)
            outputs = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
            hs = outputs.hidden_states
            if hs is None or len(hs) < max(spec.target_layer_ids[:-1]) + 1:
                raise RuntimeError(
                    f"HF model returned insufficient hidden_states ({0 if hs is None else len(hs)}) "
                    f"for target_layer_ids={spec.target_layer_ids}"
                )
            taps = [
                hs[-1][0] if tid >= len(hs) else hs[tid][0]
                for tid in spec.target_layer_ids
            ]
            stacked = torch.stack([t.detach().to(torch.bfloat16) for t in taps], dim=1).cpu()
            features_by_seq.append(stacked)

    del model, v5_model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return features_by_seq


def finetune_dspark_mtp(
    *,
    ct1_vllm_dir: Path,
    train_jsonl: Path,
    output_mtp_path: Path,
    base_hf_dir: Path | None = None,
    v5_peft_dir: Path | None = None,
    ct1_adapter_dir: Path | None = None,
    max_samples: int = 2500,
    max_seq_len: int = 1024,
    steps: int = 800,
    lr: float = 3e-4,
    batch_blocks: int = 32,
    grad_accum: int = 1,
    block_stride: int = 4,
    eval_every: int = 200,
    warmup_head_steps: int = -1,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune all 54 DSpark tensors via batched forward, target soft-logit KL + argmax CE, and 2-phase schedule."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    eff_batch_blocks = max(1, int(batch_blocks))
    eff_grad_accum = max(1, int(grad_accum))
    eff_warmup_head_steps = resolve_warmup_head_steps(steps, warmup_head_steps)

    spec = DSparkDraftSpec.from_model_config(ct1_vllm_dir / "config.json")
    expected_shapes = expected_mtp_tensor_shapes(spec)
    stock_mtp_path = ct1_vllm_dir / "mtp.safetensors"
    if not stock_mtp_path.is_file():
        raise FileNotFoundError(f"Stock mtp.safetensors not found in {ct1_vllm_dir}")

    stock_state: dict[str, torch.Tensor] = {}
    with safe_open(stock_mtp_path, framework="pt", device="cpu") as sf:
        for k in sf.keys():
            stock_state[k] = sf.get_tensor(k).to(dtype=torch.float32)
    if set(stock_state.keys()) != set(expected_shapes.keys()):
        raise ValueError(
            f"Stock mtp.safetensors keys mismatch: extra={set(stock_state) - set(expected_shapes)}, "
            f"missing={set(expected_shapes) - set(stock_state)}"
        )

    prompt_template = read_model_prompt_template(ct1_vllm_dir, default="stock_137")
    encoder = InklingPromptEncoder.from_model(
        ct1_vllm_dir,
        prefill_mode=AssistantPrefillMode.DIRECT_TEXT,
    )
    raw_rows = list(iter_jsonl(train_jsonl))
    rng.shuffle(raw_rows)
    encoded_all, _ = encode_ct1_training_examples(
        raw_rows,
        encoder,
        max_seq_len=max_seq_len,
        prompt_template=prompt_template,
    )
    selected_examples, sample_selection_stats = select_rich_mtp_examples(
        encoded_all,
        max_samples=max_samples,
        rich_fraction=0.85,
        min_rich_completion_tokens=6,
        rng=rng,
    )
    if not selected_examples:
        raise ValueError(f"No valid CT1 examples <= {max_seq_len} tokens for DSpark MTP training")

    sequences = [ex["input_ids"] for ex in selected_examples]
    logger.info(
        "Extracting target aux hidden states %s (prompt_template=%s) for %d CT1 sequences "
        "(rich=%d, short=%d)...",
        spec.target_layer_ids,
        prompt_template,
        len(sequences),
        sample_selection_stats["selected_rich"],
        sample_selection_stats["selected_short"],
    )

    vllm_parity_report: dict[str, Any] = {}
    features_by_seq = _extract_target_aux_features_vllm(
        ct1_vllm_dir=ct1_vllm_dir,
        sequences=sequences,
        spec=spec,
        max_seq_len=max_seq_len,
        sample_examples=selected_examples,
        stock_state=stock_state,
        parity_report_out=vllm_parity_report,
    )
    extractor_used = "vllm_inprocess"
    if features_by_seq is None:
        if base_hf_dir is None or v5_peft_dir is None or ct1_adapter_dir is None:
            raise RuntimeError(
                "In-process vLLM aux feature extraction failed and HF fallback paths were not supplied"
            )
        extractor_used = "hf_fallback"
        features_by_seq = _extract_target_aux_features_hf(
            base_hf_dir=base_hf_dir,
            v5_peft_dir=v5_peft_dir,
            ct1_adapter_dir=ct1_adapter_dir,
            sequences=sequences,
            spec=spec,
            ct1_vllm_dir=ct1_vllm_dir,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embed_weight, embed_norm_weight, lm_head_weight = _load_target_embed_and_head(
        ct1_vllm_dir, spec, device
    )

    # Keep trainable DSpark weights in FP32 master precision so AdamW updates never underflow BF16 ULP.
    draft = _build_dspark_torch_module(spec).to(device=device, dtype=torch.float32)
    draft.load_state_dict(
        {k: v.to(device=device, dtype=torch.float32) for k, v in stock_state.items()},
        strict=True,
    )

    # Build flat list of (seq_idx, block_spec) training samples.
    block_items: list[tuple[int, dict[str, Any]]] = []
    for seq_idx, ex in enumerate(selected_examples):
        prompt_len = ex["prompt_len"][0]
        comp_ids = ex["input_ids"][prompt_len:]
        for blk in build_draft_blocks_for_sequence(
            prompt_len=prompt_len,
            completion_ids=comp_ids,
            block_size=spec.block_size,
            stride=block_stride,
        ):
            block_items.append((seq_idx, blk))
    if not block_items:
        raise ValueError("No draft training blocks constructed from selected CT1 examples")

    n_taps = len(spec.target_layer_ids)
    n_spec = spec.block_size - 1
    h_dim = spec.hidden_size
    slot_weights_1d = torch.tensor(
        [0.85**s for s in range(n_spec)],
        device=device,
        dtype=torch.float32,
    )

    def _embed_normed_batch(anchor_ids_dev: torch.Tensor) -> torch.Tensor:
        emb = embed_weight[anchor_ids_dev].float()
        inv = torch.rsqrt(emb.pow(2).mean(dim=-1, keepdim=True) + spec.rms_norm_eps)
        return (emb * inv * embed_norm_weight.reshape(1, -1).float()).to(torch.bfloat16)

    def _autocast_ctx() -> Any:
        if device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _collate_block_chunk(
        chunk: Sequence[tuple[int, dict[str, Any]]],
    ) -> dict[str, torch.Tensor]:
        bsz = len(chunk)
        c_lens_list = [int(blk["context_len"]) for _, blk in chunk]
        c_max = max(c_lens_list)
        ctx_padded = torch.zeros((bsz, c_max, n_taps, h_dim), dtype=torch.bfloat16)
        target_out_h = torch.zeros((bsz, n_spec, h_dim), dtype=torch.bfloat16)
        prev_ids = torch.zeros((bsz, n_spec), dtype=torch.long)
        target_ids = torch.full((bsz, n_spec), -100, dtype=torch.long)
        anchor_ids = torch.zeros((bsz,), dtype=torch.long)

        for b, (seq_idx, blk) in enumerate(chunk):
            c_len = int(blk["context_len"])
            seq_feats = features_by_seq[seq_idx]
            ctx_padded[b, :c_len].copy_(seq_feats[:c_len])
            anchor_ids[b] = int(blk["anchor_id"])
            prev_ids[b] = torch.tensor(blk["prev_ids"], dtype=torch.long)
            t_ids = blk["target_ids"]
            for s in range(n_spec):
                tok = int(t_ids[s])
                target_ids[b, s] = tok
                if tok != -100 and (c_len + s) < int(seq_feats.shape[0]):
                    target_out_h[b, s].copy_(seq_feats[c_len + s, -1, :])

        anchor_ids_dev = anchor_ids.to(device=device)
        return {
            "context_features_padded": ctx_padded.to(device=device),
            "context_lens": torch.tensor(c_lens_list, dtype=torch.long, device=device),
            "anchor_ids": anchor_ids_dev,
            "anchor_embeds_normed": _embed_normed_batch(anchor_ids_dev),
            "prev_ids": prev_ids.to(device=device),
            "target_ids": target_ids.to(device=device),
            "target_out_h": target_out_h.to(device=device),
        }

    # Hold out up to 256 blocks for unbiased teacher-forced top-1 and autoregressive expected accept-len eval.
    rng.shuffle(block_items)
    n_val_blocks = min(256, max(1, len(block_items) // 10))
    val_blocks = sorted(block_items[:n_val_blocks], key=lambda item: int(item[1]["context_len"]))
    train_blocks = list(block_items[n_val_blocks:]) if len(block_items) > n_val_blocks else list(block_items)

    # Precompute frozen student target_argmax for every held-out validation chunk once.
    val_chunks: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    with torch.no_grad():
        for start in range(0, len(val_blocks), eff_batch_blocks):
            chunk = val_blocks[start : start + eff_batch_blocks]
            batch = _collate_block_chunk(chunk)
            valid_mask = batch["target_ids"] != -100
            target_argmax_grid = torch.full_like(batch["target_ids"], -100)
            if bool(valid_mask.any().item()):
                t_out_valid = batch["target_out_h"][valid_mask]
                argmax_chunks: list[torch.Tensor] = []
                for c_s in range(0, int(t_out_valid.shape[0]), 256):
                    c_e = min(int(t_out_valid.shape[0]), c_s + 256)
                    with _autocast_ctx():
                        t_logits = draft.compute_softcapped_logits(t_out_valid[c_s:c_e], lm_head_weight)
                    argmax_chunks.append(t_logits.argmax(dim=-1))
                target_argmax_grid[valid_mask] = torch.cat(argmax_chunks, dim=0)
            # Keep val batch features on CPU between evals to avoid holding extra GPU memory.
            batch_cpu = {k: v.cpu() for k, v in batch.items()}
            val_chunks.append((batch_cpu, target_argmax_grid.cpu()))

    def _eval_draft_metrics() -> dict[str, float]:
        draft.eval()
        tf_correct = 0
        tf_total = 0
        accepted_draft_sum = 0.0
        valid_blocks_count = 0
        with torch.no_grad():
            for batch_cpu, target_argmax_cpu in val_chunks:
                ctx_p = batch_cpu["context_features_padded"].to(device=device)
                c_lens = batch_cpu["context_lens"].to(device=device)
                anchor_ids = batch_cpu["anchor_ids"].to(device=device)
                anchor_emb = batch_cpu["anchor_embeds_normed"].to(device=device)
                prev_ids = batch_cpu["prev_ids"].to(device=device)
                target_ids = batch_cpu["target_ids"].to(device=device)
                target_argmax = target_argmax_cpu.to(device=device)
                valid_mask = target_ids != -100

                # 1. Teacher-forced val_top1_acc against student target_argmax.
                with _autocast_ctx():
                    h_batched = draft.forward_hidden_batched(
                        context_features_padded=ctx_p,
                        context_lens=c_lens,
                        anchor_embeds_normed=anchor_emb,
                        prev_ids=prev_ids,
                    )
                if bool(valid_mask.any().item()):
                    h_valid = h_batched[valid_mask]
                    t_arg_valid = target_argmax[valid_mask]
                    for c_s in range(0, int(h_valid.shape[0]), 256):
                        c_e = min(int(h_valid.shape[0]), c_s + 256)
                        with _autocast_ctx():
                            d_logits = draft.compute_softcapped_logits(h_valid[c_s:c_e], lm_head_weight)
                        preds = d_logits.argmax(dim=-1)
                        tf_correct += int((preds == t_arg_valid[c_s:c_e]).sum().item())
                        tf_total += int(c_e - c_s)

                # 2. Autoregressive rollout val_expected_accept_len against student target_argmax.
                with _autocast_ctx():
                    ar_preds = draft.rollout_greedy_batched(
                        context_features_padded=ctx_p,
                        context_lens=c_lens,
                        anchor_ids=anchor_ids,
                        anchor_embeds_normed=anchor_emb,
                        lm_head_weight=lm_head_weight,
                    )
                _, chunk_acc_sum, chunk_valid_blocks = compute_expected_accept_len(
                    ar_preds, target_argmax, valid_mask
                )
                accepted_draft_sum += chunk_acc_sum
                valid_blocks_count += chunk_valid_blocks

        draft.train()
        val_top1 = (float(tf_correct) / float(tf_total)) if tf_total else 0.0
        val_accept = (
            1.0 + (accepted_draft_sum / float(valid_blocks_count)) if valid_blocks_count else 1.0
        )
        return {
            "val_top1_acc": val_top1,
            "val_expected_accept_len": val_accept,
            "correct": float(tf_correct),
            "total": float(tf_total),
            "val_blocks": float(valid_blocks_count),
        }

    stock_eval = _eval_draft_metrics()
    stock_top1_acc = stock_eval["val_top1_acc"]
    stock_expected_accept_len = stock_eval["val_expected_accept_len"]
    logger.info(
        "Stock mtp.safetensors CT1 held-out eval (extractor=%s): val_expected_accept_len=%.4f | "
        "val_top1_acc=%.4f (%d/%d across %d blocks)",
        extractor_used,
        stock_expected_accept_len,
        stock_top1_acc,
        int(stock_eval["correct"]),
        int(stock_eval["total"]),
        int(stock_eval["val_blocks"]),
    )
    if extractor_used == "hf_fallback" and stock_top1_acc < 0.20:
        raise RuntimeError(
            f"HF fallback aux hidden states produced low stock DSpark accuracy ({stock_top1_acc:.4f} < 0.20); "
            "aborting MTP fine-tune to avoid training on mismatched AttnRes taps"
        )

    def _snapshot_fp32_cpu() -> dict[str, torch.Tensor]:
        return {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in draft.state_dict().items()
        }

    best_val_expected_accept_len = stock_expected_accept_len
    best_val_top1_acc = stock_top1_acc
    best_step = 0
    best_state_cpu = _snapshot_fp32_cpu()
    val_history: list[dict[str, float]] = [
        {
            "step": 0.0,
            "val_expected_accept_len": stock_expected_accept_len,
            "val_top1_acc": stock_top1_acc,
            "correct": stock_eval["correct"],
            "total": stock_eval["total"],
        }
    ]

    # Build infinite stream of context-length-clustered block batches.
    def _clustered_batch_stream() -> Any:
        epoch = 0
        while True:
            epoch_rng = random.Random(seed + epoch * 10007)
            for chunk in make_length_clustered_block_batches(
                train_blocks,
                batch_blocks=eff_batch_blocks,
                rng=epoch_rng,
                cluster_window_mult=8,
            ):
                yield chunk
            epoch += 1

    batch_iter = _clustered_batch_stream()

    # 2-Phase training schedule: Phase 1 aligns fuse_weight + mask_embed + norms + markov_head.{rnn_proj,hidden_out};
    # Phase 2 unfreezes all 54 params with 0.2x backbone LR and 1.0x head/norm LR.
    draft.train()
    current_phase = 1 if eff_warmup_head_steps > 0 else 2
    optimizer, _, phase_base_lr = build_dspark_phase_optimizer(
        draft,
        phase=current_phase,
        lr=lr,
        device=device,
        backbone_scale=0.2,
        head_scale=1.0,
        weight_decay=0.01,
    )
    active_params = [p for p in draft.parameters() if p.requires_grad]
    p1_warmup = max(1, int(0.10 * eff_warmup_head_steps)) if eff_warmup_head_steps > 0 else 1
    p2_total = max(1, steps - eff_warmup_head_steps)
    p2_warmup = max(1, int(0.08 * p2_total))
    final_loss = 0.0

    logger.info(
        "Starting DSpark MTP training: steps=%d, warmup_head_steps=%d, batch_blocks=%d, "
        "grad_accum=%d, lr=%.2e (phase1_lr=%.2e, phase2_backbone_lr=%.2e)",
        steps,
        eff_warmup_head_steps,
        eff_batch_blocks,
        eff_grad_accum,
        lr,
        max(lr * 3.0, 1.0e-3),
        lr * 0.2,
    )

    for step in range(1, steps + 1):
        if eff_warmup_head_steps > 0 and step == eff_warmup_head_steps + 1:
            current_phase = 2
            del optimizer
            optimizer, _, phase_base_lr = build_dspark_phase_optimizer(
                draft,
                phase=2,
                lr=lr,
                device=device,
                backbone_scale=0.2,
                head_scale=1.0,
                weight_decay=0.01,
            )
            active_params = [p for p in draft.parameters() if p.requires_grad]
            logger.info(
                "Transitioned to DSpark MTP Phase 2 at step %d/%d: unfroze all %d tensors "
                "(backbone_lr=%.2e, head_lr=%.2e)",
                step,
                steps,
                len(active_params),
                lr * 0.2,
                lr,
            )

        if current_phase == 1:
            if step <= p1_warmup:
                lr_mult = float(step) / float(p1_warmup)
            else:
                prog = float(step - p1_warmup) / float(max(1, eff_warmup_head_steps - p1_warmup))
                min_ratio = min(1.0, lr / phase_base_lr) if phase_base_lr > 0.0 else 0.1
                lr_mult = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        else:
            p2_step = step - eff_warmup_head_steps
            if p2_step <= p2_warmup:
                lr_mult = float(p2_step) / float(p2_warmup)
            else:
                prog = float(p2_step - p2_warmup) / float(max(1, p2_total - p2_warmup))
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        for group in optimizer.param_groups:
            group["lr"] = float(group.get("base_lr", phase_base_lr)) * lr_mult
        cur_lr = phase_base_lr * lr_mult

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(eff_grad_accum):
            chunk = next(batch_iter)
            batch = _collate_block_chunk(chunk)
            valid_mask = batch["target_ids"] != -100
            if not bool(valid_mask.any().item()):
                continue

            with _autocast_ctx():
                h_batched = draft.forward_hidden_batched(
                    context_features_padded=batch["context_features_padded"],
                    context_lens=batch["context_lens"],
                    anchor_embeds_normed=batch["anchor_embeds_normed"],
                    prev_ids=batch["prev_ids"],
                )
            draft_h_valid = h_batched[valid_mask]
            target_out_h_valid = batch["target_out_h"][valid_mask]
            weights_valid = slot_weights_1d.unsqueeze(0).expand_as(valid_mask)[valid_mask]

            micro_loss = compute_dspark_distill_loss_and_backward(
                draft=draft,
                draft_h_valid=draft_h_valid,
                target_out_h_valid=target_out_h_valid,
                weights_valid=weights_valid,
                lm_head_weight=lm_head_weight,
                grad_accum=eff_grad_accum,
                temperature=2.0,
                kl_weight=0.7,
                ce_weight=0.3,
                chunk_rows=256,
                autocast_ctx_fn=_autocast_ctx,
            )
            step_loss += micro_loss

        torch.nn.utils.clip_grad_norm_(active_params, max_norm=1.0)
        optimizer.step()
        final_loss = step_loss
        if step == 1 or step % 50 == 0 or step == eff_warmup_head_steps or step == steps:
            logger.info(
                "DSpark MTP step %d/%d (phase=%d) | loss=%.4f | lr=%.2e | batch_blocks=%d",
                step,
                steps,
                current_phase,
                step_loss,
                cur_lr,
                eff_batch_blocks,
            )

        should_eval = (
            (eval_every > 0 and step % eval_every == 0)
            or (eff_warmup_head_steps > 0 and step == eff_warmup_head_steps)
            or step == steps
        )
        if should_eval:
            val_metrics = _eval_draft_metrics()
            val_acc = val_metrics["val_top1_acc"]
            val_accept = val_metrics["val_expected_accept_len"]
            val_history.append(
                {
                    "step": float(step),
                    "val_expected_accept_len": val_accept,
                    "val_top1_acc": val_acc,
                    "correct": val_metrics["correct"],
                    "total": val_metrics["total"],
                }
            )
            if (val_accept > best_val_expected_accept_len) or (
                val_accept == best_val_expected_accept_len and val_acc > best_val_top1_acc
            ):
                best_val_expected_accept_len = val_accept
                best_val_top1_acc = val_acc
                best_step = step
                best_state_cpu = _snapshot_fp32_cpu()
            logger.info(
                "DSpark MTP val @ step %d/%d (phase=%d) | accept_len=%.4f | top1=%.4f (%d/%d) | "
                "best_accept=%.4f (top1=%.4f) @ step %d",
                step,
                steps,
                current_phase,
                val_accept,
                val_acc,
                int(val_metrics["correct"]),
                int(val_metrics["total"]),
                best_val_expected_accept_len,
                best_val_top1_acc,
                best_step,
            )

    # Restore best FP32 checkpoint by held-out val_expected_accept_len (tie-breaking by val_top1_acc) before export.
    draft.load_state_dict(
        {k: v.to(device=device, dtype=torch.float32) for k, v in best_state_cpu.items()},
        strict=True,
    )
    ft_top1_acc = best_val_top1_acc
    ft_expected_accept_len = best_val_expected_accept_len
    logger.info(
        "Restored best DSpark MTP state from step %d (val_expected_accept_len=%.4f, val_top1_acc=%.4f)",
        best_step,
        ft_expected_accept_len,
        ft_top1_acc,
    )

    # Save strictly verified 54 BF16 tensors matching stock mtp.safetensors keys & shapes.
    out_tensors: dict[str, torch.Tensor] = {}
    for key, exp_shape in sorted(expected_shapes.items()):
        t = draft.state_dict()[key].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"MTP tensor {key} shape mismatch: got {tuple(t.shape)}, expected {exp_shape}")
        if not t.isfinite().all():
            raise ValueError(f"Nonfinite values in fine-tuned MTP tensor {key}")
        out_tensors[key] = t

    output_mtp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_mtp_path.with_name(output_mtp_path.name + ".tmp")
    save_file(out_tensors, tmp_path, metadata={"format": "pt"})
    os.replace(tmp_path, output_mtp_path)

    elapsed = time.perf_counter() - t0
    del (
        optimizer,
        draft,
        out_tensors,
        stock_state,
        best_state_cpu,
        features_by_seq,
        val_chunks,
        embed_weight,
        embed_norm_weight,
        lm_head_weight,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    return {
        "extractor": extractor_used,
        "prompt_template": prompt_template,
        "target_layer_ids": list(spec.target_layer_ids),
        "num_sequences": len(selected_examples),
        "sample_selection": sample_selection_stats,
        "vllm_speculator_parity": vllm_parity_report if vllm_parity_report else None,
        "num_draft_blocks": len(block_items),
        "steps": steps,
        "warmup_head_steps": eff_warmup_head_steps,
        "lr": lr,
        "batch_blocks": eff_batch_blocks,
        "grad_accum": eff_grad_accum,
        "master_dtype": "float32",
        "best_step": best_step,
        "val_history": val_history,
        "stock_expected_accept_len": stock_expected_accept_len,
        "finetuned_expected_accept_len": ft_expected_accept_len,
        "stock_sanity_top1_acc": stock_top1_acc,
        "finetuned_sanity_top1_acc": ft_top1_acc,
        "final_loss": final_loss,
        "num_tensors_saved": len(expected_shapes),
        "output_mtp_path": str(output_mtp_path),
        "elapsed_seconds": elapsed,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct1-vllm-dir", type=Path, required=True)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--output-mtp-path", type=Path, required=True)
    p.add_argument("--base-hf-dir", type=Path, default=None)
    p.add_argument("--v5-peft-dir", type=Path, default=None)
    p.add_argument("--ct1-adapter-dir", type=Path, default=None)
    p.add_argument("--max-samples", type=int, default=2500)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-blocks", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--block-stride", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument(
        "--warmup-head-steps",
        type=int,
        default=-1,
        help="Phase-1 head/norm warmup steps (-1 = auto: min(400, max(100, steps//4)) when steps>=200 else 0).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    report = finetune_dspark_mtp(
        ct1_vllm_dir=args.ct1_vllm_dir,
        train_jsonl=args.train_jsonl,
        output_mtp_path=args.output_mtp_path,
        base_hf_dir=args.base_hf_dir,
        v5_peft_dir=args.v5_peft_dir,
        ct1_adapter_dir=args.ct1_adapter_dir,
        max_samples=args.max_samples,
        max_seq_len=args.max_seq_len,
        steps=args.steps,
        lr=args.lr,
        batch_blocks=args.batch_blocks,
        grad_accum=args.grad_accum,
        block_stride=args.block_stride,
        eval_every=args.eval_every,
        warmup_head_steps=args.warmup_head_steps,
        seed=args.seed,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
