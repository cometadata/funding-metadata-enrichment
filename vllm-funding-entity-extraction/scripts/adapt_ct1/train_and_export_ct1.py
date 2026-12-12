#!/usr/bin/env python3
"""Train BF16 v5 attention + lm_head CT1 LoRA and export zero-expert-loss 25-shard vLLM checkpoint."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence


def _ensure_package_on_sys_path() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src"
    if (src_dir / "funding_entity_extractor" / "codecs.py").is_file():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


_ensure_package_on_sys_path()

from funding_entity_extractor.codecs import (
    WIRE_CODEC_MANIFEST_FILENAME,
    detect_model_wire_codec,
)
from funding_entity_extractor.profiles import AssistantPrefillMode
from funding_entity_extractor.tokenization import (
    INKLING_SPECIAL_TOKEN_START,
    INKLING_STATIC_PREFIX_135,
    INKLING_STATIC_PREFIX_137,
    INKLING_SUFFIX_DIRECT_TEXT,
    InklingControlTokens,
    InklingPromptEncoder,
)

try:
    from .leakage_guard import iter_jsonl
except ImportError:  # pragma: no cover - direct script execution
    from leakage_guard import iter_jsonl  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

# Exact vLLM <-> HF Inkling2LoopForConditionalGeneration attention mapping (export_peft.py:43-50).
ATTENTION_TARGETS: tuple[tuple[str, str], ...] = (
    ("wq_du", "q_proj.linear"),
    ("wk_dv", "k_proj.linear"),
    ("wv_dv", "v_proj.linear"),
    ("gate_attn", "o_proj.gate_proj"),
    ("wo_ud", "o_proj.linear"),
    ("wr_du", "relative_position_bias.linear"),
)
VLLM_TO_HF_ATTN: dict[str, str] = dict(ATTENTION_TARGETS)
HF_TO_VLLM_ATTN: dict[str, str] = {hf: vllm for vllm, hf in ATTENTION_TARGETS}

CT1_LORA_TARGET_MODULES: tuple[str, ...] = (
    "lm_head",
    "self_attn.q_proj.linear",
    "self_attn.k_proj.linear",
    "self_attn.v_proj.linear",
    "self_attn.o_proj.gate_proj",
    "self_attn.o_proj.linear",
    "self_attn.relative_position_bias.linear",
)
CT1_EXPERT_LORA_TARGET_PARAMETERS: tuple[str, ...] = (
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
)

INKLING_PAD_TOKEN_ID = 199999  # <|endoftext|> from generation_config.json
INKLING_END_MESSAGE_ID = int(InklingControlTokens.END_MESSAGE)  # 200010
INKLING_END_SAMPLING_ID = int(InklingControlTokens.END_SAMPLING)  # 200006

# Exact block-aligned 64-token CT1 prompt prefix (shared with w4_unit3b_engine).
INKLING_CT1_STATIC_PREFIX_62: tuple[int, ...] = (
    INKLING_STATIC_PREFIX_135[:31] + INKLING_STATIC_PREFIX_135[104:]
)
INKLING_CT1_STATIC_PREFIX_64: tuple[int, ...] = INKLING_CT1_STATIC_PREFIX_62 + (25, 68014)
assert len(INKLING_CT1_STATIC_PREFIX_62) == 62
assert len(INKLING_CT1_STATIC_PREFIX_64) == 64

VALID_PROMPT_TEMPLATES: tuple[str, ...] = ("stock_137", "ct1_b64")
VALID_TARGET_NUM_PASSES: tuple[int, ...] = (1, 2, 3)
VALID_TARGET_TOPK: tuple[int, ...] = (2, 4, 8)
MTP_TARGET_LAYER_IDS_BY_PASSES: dict[int, tuple[int, ...]] = {
    1: (5, 11, 17, 24),
    2: (5, 17, 29, 36),
    3: (5, 23, 41, 48),
}
DIRECT_VLLM_OVERRIDES_FILENAME = "direct_vllm_overrides.safetensors"
CT1_EXPORT_META_FILENAME = "ct1_export_meta.json"
_BOUNDARY_LEADING_CHARS = frozenset(("\n", "\r", "/"))
_DIRECT_GATE_KEY_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.gate\.(weight|bias)$")
_DIRECT_LAYER_NORM_KEY_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.(attn_norm|mlp_norm)\.weight$")
_DIRECT_FINAL_NORM_KEY = "model.llm.norm.weight"

_AUXILIARY_CHECKPOINT_FILES: tuple[str, ...] = (
    "config.json",
    "hf_quant_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tiktoken/tokenizer.model",
    "tokenization_h200k_native.py",
    "mtp.safetensors",
)

_PEFT_ATTN_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?language_model\.layers\.(\d+)\.self_attn\.([a-z_]+\.[a-z_]+)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
_PEFT_LM_HEAD_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?lm_head\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
_PEFT_EXPERT_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?language_model\.layers\.(\d+)\.mlp\.experts(\.base_layer)?\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
_VLLM_EXPERT_WEIGHT_KEY_RE = re.compile(
    r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13_weight|w2_weight)$"
)


def _has_ordinary_bpe(encoder: Any) -> bool:
    if callable(getattr(encoder, "encode_ordinary_batch", None)):
        return True
    if callable(getattr(encoder, "encode_ordinary", None)):
        return True
    bpe = getattr(encoder, "_bpe", None)
    return bpe is not None and callable(getattr(bpe, "encode_ordinary_batch", None))


def encode_ordinary_batch_via_encoder(encoder: Any, texts: Sequence[str]) -> list[list[int]]:
    """Encode ordinary text strings using InklingPromptEncoder's underlying BPE backend."""
    if not texts:
        return []
    batch_fn = getattr(encoder, "encode_ordinary_batch", None)
    if callable(batch_fn):
        return [list(ids) for ids in batch_fn(list(texts))]
    single_fn = getattr(encoder, "encode_ordinary", None)
    if callable(single_fn):
        return [list(single_fn(text)) for text in texts]
    bpe = getattr(encoder, "_bpe", None)
    if bpe is not None and callable(getattr(bpe, "encode_ordinary_batch", None)):
        return [list(ids) for ids in bpe.encode_ordinary_batch(list(texts))]
    raise TypeError(
        f"Encoder {type(encoder).__name__} does not expose ordinary BPE encoding "
        "(expected encode_ordinary_batch, encode_ordinary, or _bpe.encode_ordinary_batch)"
    )


def read_model_prompt_template(model_dir: Path, *, default: str = "stock_137") -> str:
    """Read prompt_template from a model directory's wire_codec.json if present."""
    if default not in VALID_PROMPT_TEMPLATES:
        raise ValueError(f"Unsupported default prompt_template {default!r}")
    manifest_path = model_dir / WIRE_CODEC_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return default
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {WIRE_CODEC_MANIFEST_FILENAME} in {model_dir}")
    template = data.get("prompt_template")
    if template is None:
        return default
    if template not in VALID_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported prompt_template {template!r} in {manifest_path}; "
            f"expected one of {VALID_PROMPT_TEMPLATES}"
        )
    return str(template)


def encode_prompts_for_template(
    encoder: Any,
    statements: Sequence[str],
    prompt_template: str = "ct1_b64",
) -> list[list[int]]:
    """Encode statements with exact stock_137 or block-aligned 64-token ct1_b64 prefix parity."""
    if prompt_template not in VALID_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported prompt_template {prompt_template!r}; expected one of {VALID_PROMPT_TEMPLATES}"
        )
    if not statements:
        return []

    enc_template = getattr(encoder, "_prompt_template", None) or getattr(encoder, "prompt_template", None)
    if prompt_template == "stock_137":
        if enc_template != "ct1_b64":
            return [[int(t) for t in ids] for ids in encoder.encode_prompt_ids_batch(statements)]
        raw_prompts = encoder.encode_prompt_ids_batch(statements)
        out_stock: list[list[int]] = []
        for stmt, raw_ids in zip(statements, raw_prompts, strict=True):
            ids_t = tuple(int(t) for t in raw_ids)
            is_boundary = bool(stmt) and stmt[0] in _BOUNDARY_LEADING_CHARS
            if is_boundary and ids_t[:62] == INKLING_CT1_STATIC_PREFIX_62:
                out_stock.append(list(INKLING_STATIC_PREFIX_135) + list(ids_t[62:]))
            elif ids_t[:64] == INKLING_CT1_STATIC_PREFIX_64:
                out_stock.append(list(INKLING_STATIC_PREFIX_137) + list(ids_t[64:]))
            elif ids_t[:62] == INKLING_CT1_STATIC_PREFIX_62:
                out_stock.append(list(INKLING_STATIC_PREFIX_135) + list(ids_t[62:]))
            else:
                raise ValueError("Cannot splice ct1_b64 prompt back to stock_137: unrecognized prefix")
        return out_stock

    # prompt_template == "ct1_b64"
    if enc_template == "ct1_b64":
        return [[int(t) for t in ids] for ids in encoder.encode_prompt_ids_batch(statements)]

    # Fast exact ordinary-BPE encoding matching InklingPromptEncoder boundary rules.
    if _has_ordinary_bpe(encoder):
        suffix_attr = getattr(encoder, "suffix_token_ids", None)
        if suffix_attr is None:
            suffix_attr = getattr(encoder, "_suffix", INKLING_SUFFIX_DIRECT_TEXT)
        suffix = [int(t) for t in suffix_attr]

        batch_inputs: list[str] = []
        uses_boundary: list[bool] = []
        for stmt in statements:
            if stmt and stmt[0] in _BOUNDARY_LEADING_CHARS:
                uses_boundary.append(True)
                batch_inputs.append(":\n\n" + stmt)
            else:
                uses_boundary.append(False)
                batch_inputs.append(stmt)

        encoded_bodies = encode_ordinary_batch_via_encoder(encoder, batch_inputs)
        if len(encoded_bodies) != len(statements):
            raise ValueError(
                f"Ordinary BPE backend returned {len(encoded_bodies)} sequences for {len(statements)} inputs"
            )
        out_ct1: list[list[int]] = []
        for is_boundary, body_ids in zip(uses_boundary, encoded_bodies, strict=True):
            prefix = INKLING_CT1_STATIC_PREFIX_62 if is_boundary else INKLING_CT1_STATIC_PREFIX_64
            out_ct1.append(list(prefix) + [int(t) for t in body_ids] + suffix)
        return out_ct1

    # Fallback prefix-splice for lightweight TokenPromptEncoder mocks without private _bpe.
    raw_prompts = encoder.encode_prompt_ids_batch(statements)
    spliced: list[list[int]] = []
    for stmt, raw_ids in zip(statements, raw_prompts, strict=True):
        ids_t = tuple(int(t) for t in raw_ids)
        is_boundary = bool(stmt) and stmt[0] in _BOUNDARY_LEADING_CHARS
        if is_boundary and ids_t[:135] == INKLING_STATIC_PREFIX_135:
            spliced.append(list(INKLING_CT1_STATIC_PREFIX_62) + list(ids_t[135:]))
        elif ids_t[:137] == INKLING_STATIC_PREFIX_137:
            spliced.append(list(INKLING_CT1_STATIC_PREFIX_64) + list(ids_t[137:]))
        elif ids_t[:135] == INKLING_STATIC_PREFIX_135:
            spliced.append(list(INKLING_CT1_STATIC_PREFIX_62) + list(ids_t[135:]))
        else:
            raise ValueError(
                "Encoder prompt does not start with INKLING_STATIC_PREFIX_137 or INKLING_STATIC_PREFIX_135"
            )
    return spliced


def validate_training_steps(
    steps: int,
    resume_adapter_dir: Path | None,
    *,
    merge_only: bool = False,
) -> None:
    """Validate --steps: allow 0 only with --resume-adapter-dir or --merge-only."""
    if merge_only:
        return
    if int(steps) < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if int(steps) == 0 and resume_adapter_dir is None:
        raise ValueError("steps == 0 requires --resume-adapter-dir (or --merge-only)")


def _is_multi_funder_award_record(rec: Mapping[str, Any]) -> bool:
    cat = str(rec.get("category") or rec.get("source_bucket") or "").strip().lower()
    if cat == "assignment":
        return True
    target = str(rec.get("ct1_target", ""))
    if '"],["' not in target:
        return False
    if ";[[" in target:
        return True
    try:
        parsed = json.loads(target)
    except Exception:
        return False
    if not isinstance(parsed, list) or len(parsed) < 2:
        return False
    return any(isinstance(entry, list) and len(entry) >= 2 and entry[1] != [] for entry in parsed)


def _is_non_en_record(rec: Mapping[str, Any]) -> bool:
    cat = str(rec.get("category") or rec.get("source_bucket") or "").strip().lower()
    if cat == "topup_non_en":
        return True
    lang = str(rec.get("language") or rec.get("statement_language") or "").strip().lower()
    return lang not in ("", "en", "english", "unknown")


def upsample_ct1_training_records(
    records: Sequence[Mapping[str, Any]],
    *,
    upsample_multi_funder: int = 1,
    upsample_non_en: int = 1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically upsample multi-funder award and non-English CT1 training records using max factor."""
    mf_factor = int(upsample_multi_funder)
    ne_factor = int(upsample_non_en)
    if mf_factor < 1:
        raise ValueError(f"upsample_multi_funder must be >= 1, got {upsample_multi_funder}")
    if ne_factor < 1:
        raise ValueError(f"upsample_non_en must be >= 1, got {upsample_non_en}")

    expanded: list[dict[str, Any]] = []
    mf_count = 0
    ne_count = 0
    both_count = 0
    for rec in records:
        is_mf = _is_multi_funder_award_record(rec)
        is_ne = _is_non_en_record(rec)
        if is_mf:
            mf_count += 1
        if is_ne:
            ne_count += 1
        if is_mf and is_ne:
            both_count += 1
        factor = max(mf_factor if is_mf else 1, ne_factor if is_ne else 1)
        row_copy = dict(rec)
        for _ in range(factor):
            expanded.append(dict(row_copy))

    if mf_factor > 1 or ne_factor > 1:
        random.Random(seed).shuffle(expanded)

    stats = {
        "input_records": len(records),
        "output_records": len(expanded),
        "added_records": len(expanded) - len(records),
        "multi_funder_award_records": mf_count,
        "non_en_records": ne_count,
        "both_multi_funder_and_non_en_records": both_count,
        "upsample_multi_funder": mf_factor,
        "upsample_non_en": ne_factor,
    }
    return expanded, stats


def enforce_resumed_lora_trainable(model: Any, *, is_trainable: bool) -> dict[str, int]:
    """Ensure all .lora_ parameters (including 3D MoE ParamWrapper LoRAs) have expected requires_grad."""
    total_lora = 0
    expert_lora = 0
    flipped_on = 0
    for name, param in model.named_parameters():
        if ".lora_" not in name:
            continue
        if ".visual." in name:
            raise RuntimeError(f"Unexpected LoRA parameter in visual tower: {name}")
        total_lora += 1
        if ".mlp.experts" in name:
            expert_lora += 1
        if is_trainable:
            if not param.requires_grad:
                param.requires_grad_(True)
                flipped_on += 1
        else:
            param.requires_grad_(False)
    if is_trainable and total_lora == 0:
        raise RuntimeError("Resumed PEFT adapter has 0 .lora_ parameters")
    return {
        "total_lora_tensors": total_lora,
        "expert_lora_tensors": expert_lora,
        "flipped_requires_grad_on": flipped_on,
    }


def encode_ct1_training_examples(
    records: Sequence[Mapping[str, Any]],
    encoder: Any,
    *,
    max_seq_len: int = 2048,
    end_token_id: int = INKLING_END_MESSAGE_ID,
    prompt_template: str = "stock_137",
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Tokenize (statement, ct1_target) pairs with exact prompt template parity and -100 prompt masking."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if prompt_template not in VALID_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported prompt_template {prompt_template!r}; expected one of {VALID_PROMPT_TEMPLATES}"
        )
    if not records:
        return [], {"total_in": 0, "kept": 0, "dropped_too_long": 0, "dropped_empty": 0}

    statements: list[str] = []
    targets: list[str] = []
    dropped_empty = 0
    for rec in records:
        stmt = rec.get("statement")
        target = rec.get("ct1_target")
        if not isinstance(stmt, str) or not stmt or not isinstance(target, str) or not target:
            dropped_empty += 1
            continue
        statements.append(stmt)
        targets.append(target)

    if not statements:
        return [], {
            "total_in": len(records),
            "kept": 0,
            "dropped_too_long": 0,
            "dropped_empty": dropped_empty,
        }

    prompt_batches = encode_prompts_for_template(encoder, statements, prompt_template=prompt_template)
    target_batches = encode_ordinary_batch_via_encoder(encoder, targets)

    encoded: list[dict[str, list[int]]] = []
    dropped_too_long = 0
    max_observed_len = 0
    total_completion_tokens = 0

    for prompt_ids, ct1_ids in zip(prompt_batches, target_batches, strict=True):
        if any(tok < 0 or tok >= INKLING_SPECIAL_TOKEN_START for tok in ct1_ids):
            raise ValueError(
                f"Ordinary CT1 target encoding leaked control token ID >= {INKLING_SPECIAL_TOKEN_START}"
            )
        prompt_list = [int(t) for t in prompt_ids]
        completion_ids = [int(t) for t in ct1_ids] + [int(end_token_id)]
        input_ids = prompt_list + completion_ids
        if len(input_ids) > max_seq_len:
            dropped_too_long += 1
            continue
        labels = [-100] * len(prompt_list) + completion_ids
        encoded.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "prompt_len": [len(prompt_list)],
            }
        )
        max_observed_len = max(max_observed_len, len(input_ids))
        total_completion_tokens += len(completion_ids)

    stats = {
        "total_in": len(records),
        "kept": len(encoded),
        "dropped_too_long": dropped_too_long,
        "dropped_empty": dropped_empty,
        "max_seq_len_observed": max_observed_len,
        "total_completion_tokens": total_completion_tokens,
    }
    return encoded, stats


def collate_ct1_batch(
    examples: Sequence[Mapping[str, Sequence[int]]],
    *,
    pad_token_id: int = INKLING_PAD_TOKEN_ID,
) -> dict[str, list[list[int]]]:
    """Right-pad a micro-batch safely for causal depthwise short convolutions (sconv)."""
    if not examples:
        raise ValueError("Cannot collate empty batch")
    max_len = max(len(ex["input_ids"]) for ex in examples)
    batch_input_ids: list[list[int]] = []
    batch_attention_mask: list[list[int]] = []
    batch_labels: list[list[int]] = []

    for ex in examples:
        ids = list(ex["input_ids"])
        lbls = list(ex["labels"])
        if len(ids) != len(lbls):
            raise ValueError(f"input_ids len {len(ids)} != labels len {len(lbls)}")
        pad_n = max_len - len(ids)
        batch_input_ids.append(ids + [pad_token_id] * pad_n)
        batch_attention_mask.append([1] * len(ids) + [0] * pad_n)
        batch_labels.append(lbls + [-100] * pad_n)

    return {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
        "labels": batch_labels,
    }


def parse_peft_lora_key_to_vllm(peft_key: str) -> tuple[str, str]:
    """Map one PEFT CT1 LoRA safetensors key to (vllm_weight_key, 'A'|'B')."""
    attn_match = _PEFT_ATTN_KEY_RE.match(peft_key)
    if attn_match is not None:
        layer_idx = int(attn_match.group(1))
        hf_proj = attn_match.group(2)
        side = attn_match.group(3)
        vllm_proj = HF_TO_VLLM_ATTN.get(hf_proj)
        if vllm_proj is None:
            raise ValueError(f"Unsupported HF attention projection {hf_proj!r} in key {peft_key!r}")
        return f"model.llm.layers.{layer_idx}.attn.{vllm_proj}.weight", side

    head_match = _PEFT_LM_HEAD_KEY_RE.match(peft_key)
    if head_match is not None:
        return "model.llm.unembed.weight", head_match.group(1)

    raise ValueError(f"Unrecognized CT1 PEFT adapter key: {peft_key!r}")


def build_lora_vllm_delta_map(adapter_keys: Iterable[str]) -> dict[str, tuple[str, str]]:
    """Group dense PEFT adapter keys into {vllm_weight_key: (lora_A_key, lora_B_key)}."""
    paired: dict[str, dict[str, str]] = {}
    for key in adapter_keys:
        if ".lora_" not in key:
            continue
        if _PEFT_EXPERT_KEY_RE.match(key) is not None:
            continue
        vllm_key, side = parse_peft_lora_key_to_vllm(key)
        entry = paired.setdefault(vllm_key, {})
        if side in entry:
            raise ValueError(f"Duplicate lora_{side} key for {vllm_key}: {key!r} and {entry[side]!r}")
        entry[side] = key

    delta_map: dict[str, tuple[str, str]] = {}
    for vllm_key, sides in sorted(paired.items()):
        if "A" not in sides or "B" not in sides:
            raise ValueError(f"Incomplete LoRA A/B pair for {vllm_key}: found {sorted(sides)}")
        delta_map[vllm_key] = (sides["A"], sides["B"])
    if not delta_map:
        raise ValueError("PEFT adapter contains no LoRA weights")
    return delta_map


def build_expert_lora_delta_map(adapter_keys: Iterable[str]) -> dict[str, tuple[str, str]]:
    """Group PEFT ParamWrapper 3D MoE expert LoRA keys into {vllm_expert_key: (lora_A_key, lora_B_key)}."""
    paired: dict[str, dict[str, str]] = {}
    for key in adapter_keys:
        if ".lora_" not in key:
            continue
        match = _PEFT_EXPERT_KEY_RE.match(key)
        if match is None:
            continue
        layer_idx = int(match.group(1))
        is_inner_wrapper = match.group(2) is not None
        side = match.group(3)
        # Inner ParamWrapper wraps gate_up_proj (w13_weight); outer wraps down_proj (w2_weight).
        target_name = "w13_weight" if is_inner_wrapper else "w2_weight"
        vllm_key = f"model.llm.layers.{layer_idx}.mlp.experts.{target_name}"
        entry = paired.setdefault(vllm_key, {})
        if side in entry:
            raise ValueError(f"Duplicate expert lora_{side} key for {vllm_key}: {key!r} and {entry[side]!r}")
        entry[side] = key

    delta_map: dict[str, tuple[str, str]] = {}
    for vllm_key, sides in sorted(paired.items()):
        if "A" not in sides or "B" not in sides:
            raise ValueError(f"Incomplete expert LoRA A/B pair for {vllm_key}: found {sorted(sides)}")
        delta_map[vllm_key] = (sides["A"], sides["B"])
    return delta_map


def resolve_expert_lora_delta_map(
    raw_expert_map: Mapping[str, tuple[str, str]],
    adapter_shapes: Mapping[str, Sequence[int]],
    vllm_expert_shapes: Mapping[str, Sequence[int]],
    *,
    lora_rank: int,
) -> dict[str, tuple[str, str]]:
    """Disambiguate w13_weight vs w2_weight using both ParamWrapper nesting and exact tensor shapes."""
    if not raw_expert_map:
        return {}
    if lora_rank <= 0:
        raise ValueError(f"Invalid LoRA rank {lora_rank}")

    def _pair_matches_vllm_shape(
        a_shape: Sequence[int],
        b_shape: Sequence[int],
        vllm_shape: Sequence[int],
    ) -> bool:
        if len(a_shape) != 2 or len(b_shape) != 2 or len(vllm_shape) != 3:
            return False
        experts, rows, cols = int(vllm_shape[0]), int(vllm_shape[1]), int(vllm_shape[2])
        expected_er = experts * int(lora_rank)
        return (
            int(a_shape[0]) == expected_er
            and int(a_shape[1]) == cols
            and int(b_shape[0]) == rows
            and int(b_shape[1]) == expected_er
        )

    resolved: dict[str, tuple[str, str]] = {}
    for hint_key, (a_key, b_key) in sorted(raw_expert_map.items()):
        m = _VLLM_EXPERT_WEIGHT_KEY_RE.match(hint_key)
        if m is None:
            raise ValueError(f"Invalid expert LoRA hint key: {hint_key!r}")
        layer_idx = int(m.group(1))
        hint_kind = m.group(2)
        alt_kind = "w2_weight" if hint_kind == "w13_weight" else "w13_weight"
        alt_key = f"model.llm.layers.{layer_idx}.mlp.experts.{alt_kind}"

        a_shape = tuple(int(d) for d in adapter_shapes[a_key])
        b_shape = tuple(int(d) for d in adapter_shapes[b_key])

        hint_vllm_shape = vllm_expert_shapes.get(hint_key)
        alt_vllm_shape = vllm_expert_shapes.get(alt_key)

        if hint_vllm_shape is not None and _pair_matches_vllm_shape(a_shape, b_shape, hint_vllm_shape):
            chosen_key = hint_key
        elif alt_vllm_shape is not None and _pair_matches_vllm_shape(a_shape, b_shape, alt_vllm_shape):
            chosen_key = alt_key
            logger.info(
                "Disambiguated expert LoRA pair (%s, %s) by shape A=%s B=%s -> %s (nesting hint was %s)",
                a_key,
                b_key,
                a_shape,
                b_shape,
                chosen_key,
                hint_key,
            )
        else:
            raise ValueError(
                f"Expert LoRA shapes A={a_shape}, B={b_shape} (rank={lora_rank}) do not match "
                f"{hint_key}={hint_vllm_shape} or {alt_key}={alt_vllm_shape}"
            )

        if chosen_key in resolved:
            raise ValueError(f"Duplicate expert LoRA mapping resolved to {chosen_key}")
        resolved[chosen_key] = (a_key, b_key)
    return resolved


def decode_mxfp8(weight: Any, scales: Any) -> Any:
    """Decode 1x32 UE8M0 MXFP8 expert weights to FP32 (matches export_vllm.py:40-42)."""
    import torch

    scale = torch.exp2(scales.float() - 127.0)
    return (weight.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)


def encode_mxfp8(weight: Any) -> tuple[Any, Any]:
    """Encode FP32 tensor to 1x32 UE8M0 MXFP8 (float8_e4m3fn, uint8) (matches export_vllm.py:45-53)."""
    import torch

    weight_f = weight.float()
    if weight_f.shape[-1] % 32 != 0:
        raise ValueError(f"MXFP8 last dimension must be divisible by 32, got shape {tuple(weight_f.shape)}")
    blocks = weight_f.reshape(*weight_f.shape[:-1], -1, 32)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(peak.clamp(min=1e-38) / 448.0)).clamp(-126.0, 127.0)
    scaled = blocks / torch.exp2(exponent)
    weights = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape_as(weight_f)
    scales = (exponent + 127.0).to(torch.uint8).squeeze(-1)
    return weights, scales


def merge_mxfp8_expert_lora(
    weight: Any,
    scales: Any,
    lora_a: Any,
    lora_b: Any,
    multiplier: float,
    *,
    kind: str,
    rank: int | None = None,
    device: Any = None,
    expert_chunk_size: int = 4,
) -> tuple[Any, Any]:
    """Merge PEFT ParamWrapper 3D MoE expert LoRA into 1x32 UE8M0 MXFP8 (weight, scale) tensors."""
    import torch

    norm_kind = "w13_weight" if kind in ("w13", "w13_weight", "gate_up_proj") else (
        "w2_weight" if kind in ("w2", "w2_weight", "down_proj") else None
    )
    if norm_kind is None:
        raise ValueError(f"Unsupported expert merge kind {kind!r}; expected 'w13_weight' or 'w2_weight'")
    if weight.ndim != 3 or scales.ndim != 3:
        raise ValueError(f"Expected 3D MXFP8 expert weight & scale, got W={tuple(weight.shape)}, S={tuple(scales.shape)}")
    if weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.uint8:
        raise ValueError(f"Expected float8_e4m3fn weight and uint8 scale, got {weight.dtype} and {scales.dtype}")
    experts, rows, cols = (int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2]))
    if cols % 32 != 0 or tuple(scales.shape) != (experts, rows, cols // 32):
        raise ValueError(
            f"Incompatible MXFP8 weight/scale shapes: W={tuple(weight.shape)}, S={tuple(scales.shape)}"
        )
    if norm_kind == "w13_weight" and rows % 2 != 0:
        raise ValueError(f"w13_weight rows must be even (2 * I), got {rows}")

    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(f"Expected 2D ParamWrapper LoRA factors, got A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}")
    if lora_a.shape[0] % experts != 0 or lora_b.shape[1] % experts != 0:
        raise ValueError(
            f"ParamWrapper LoRA dims must be multiples of experts={experts}: A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )
    inferred_rank = int(lora_a.shape[0]) // experts
    if inferred_rank <= 0 or (int(lora_b.shape[1]) // experts) != inferred_rank:
        raise ValueError(f"Mismatched expert LoRA rank: A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}")
    if rank is not None and int(rank) != inferred_rank:
        raise ValueError(f"Expert LoRA rank {inferred_rank} != config rank {rank}")
    if int(lora_a.shape[1]) != cols or int(lora_b.shape[0]) != rows:
        raise ValueError(
            f"Incompatible expert LoRA shapes for {norm_kind}: W={tuple(weight.shape)}, "
            f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    chunk_step = max(1, int(expert_chunk_size))

    # Match export_peft.py:390-405 ParamWrapper layout: A -> (E, r, in), B -> (E, out, r).
    a_3d = lora_a.detach().to(device="cpu", dtype=torch.float32).view(experts, inferred_rank, cols)
    b_3d = (
        lora_b.detach()
        .to(device="cpu", dtype=torch.float32)
        .view(rows, inferred_rank, experts)
        .permute(2, 0, 1)
        .contiguous()
    )
    half = rows // 2
    w1_b = b_3d[:, :half, :] if norm_kind == "w13_weight" else None
    w3_b = b_3d[:, half:, :] if norm_kind == "w13_weight" else None

    out_weights = torch.empty((experts, rows, cols), dtype=torch.float8_e4m3fn, device="cpu")
    out_scales = torch.empty((experts, rows, cols // 32), dtype=torch.uint8, device="cpu")

    for start in range(0, experts, chunk_step):
        end = min(start + chunk_step, experts)
        value = decode_mxfp8(
            weight[start:end].to(device=target_device),
            scales[start:end].to(device=target_device),
        )
        a_chunk = a_3d[start:end].to(device=target_device)
        if norm_kind == "w2_weight":
            delta = b_3d[start:end].to(device=target_device) @ a_chunk
        else:
            assert w1_b is not None and w3_b is not None
            w1_d = w1_b[start:end].to(device=target_device) @ a_chunk
            w3_d = w3_b[start:end].to(device=target_device) @ a_chunk
            # On disk vLLM w13_weight interleaves gate (w1) and up (w3) rows (export_vllm.py:64).
            delta = torch.stack([w1_d, w3_d], dim=2).flatten(1, 2)

        if tuple(delta.shape) != tuple(value.shape):
            raise ValueError(f"Expert delta shape {tuple(delta.shape)} != decoded weight shape {tuple(value.shape)}")
        value.add_(delta, alpha=multiplier)
        if not value.isfinite().all():
            raise ValueError(f"Nonfinite merged expert weights in {norm_kind}")
        enc_w, enc_s = encode_mxfp8(value)
        out_weights[start:end].copy_(enc_w.to(device="cpu"))
        out_scales[start:end].copy_(enc_s.to(device="cpu"))

    return out_weights, out_scales


# ---------------------------------------------------------------------------
# Pure-Python IEEE-754 BF16 + safetensors binary utilities (CPU fallback & tests)
# ---------------------------------------------------------------------------

def _bf16_u16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _f32_to_bf16_u16(val: float) -> int:
    if not math.isfinite(val):
        raise ValueError(f"Nonfinite merged dense weight value: {val}")
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def read_safetensors_raw(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, bytes], dict[str, Any]]:
    """Read a .safetensors file into (tensor_meta, raw_bytes_by_key, file_metadata)."""
    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"Truncated safetensors file: {path}")
    header_len = struct.unpack("<Q", blob[:8])[0]
    data_start = 8 + header_len
    if data_start > len(blob):
        raise ValueError(f"Corrupt safetensors header length {header_len} in {path}")
    header = json.loads(blob[8:data_start].decode("utf-8"))
    file_metadata = dict(header.pop("__metadata__", {}))
    raw_by_key: dict[str, bytes] = {}
    meta_by_key: dict[str, dict[str, Any]] = {}
    for key, info in header.items():
        s, e = info["data_offsets"]
        meta_by_key[key] = {"dtype": info["dtype"], "shape": list(info["shape"])}
        raw_by_key[key] = blob[data_start + s : data_start + e]
    return meta_by_key, raw_by_key, file_metadata


def write_safetensors_raw(
    path: Path,
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write a HuggingFace-spec .safetensors file atomically; return total tensor byte count."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    ordered_keys = sorted(tensors.keys())
    for key in ordered_keys:
        dtype_str, shape, raw_bytes = tensors[key]
        start = offset
        offset += len(raw_bytes)
        header[key] = {
            "dtype": dtype_str,
            "shape": [int(d) for d in shape],
            "data_offsets": [start, offset],
        }
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw_header)) % 8
    raw_header += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(struct.pack("<Q", len(raw_header)))
            fh.write(raw_header)
            for key in ordered_keys:
                fh.write(tensors[key][2])
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return offset


def _decode_2d_matrix_f32(dtype_str: str, shape: Sequence[int], raw_bytes: bytes) -> list[list[float]]:
    if len(shape) != 2:
        raise ValueError(f"Expected 2D matrix, got shape {list(shape)}")
    rows, cols = int(shape[0]), int(shape[1])
    total = rows * cols
    if dtype_str == "F32":
        vals = struct.unpack(f"<{total}f", raw_bytes)
    elif dtype_str == "BF16":
        u16s = struct.unpack(f"<{total}H", raw_bytes)
        vals = tuple(_bf16_u16_to_f32(v) for v in u16s)
    else:
        raise ValueError(f"Unsupported matrix dtype {dtype_str!r} for LoRA merge")
    return [list(vals[r * cols : (r + 1) * cols]) for r in range(rows)]


def _merge_dense_pure_python(
    weight_meta: Mapping[str, Any],
    weight_bytes: bytes,
    a_meta: Mapping[str, Any],
    a_bytes: bytes,
    b_meta: Mapping[str, Any],
    b_bytes: bytes,
    multiplier: float,
    *,
    allow_partial_rows: bool,
) -> bytes:
    if weight_meta["dtype"] != "BF16":
        raise ValueError(f"Expected BF16 base dense weight, got {weight_meta['dtype']!r}")
    w_shape = list(weight_meta["shape"])
    a_shape = list(a_meta["shape"])
    b_shape = list(b_meta["shape"])
    if len(w_shape) != 2 or len(a_shape) != 2 or len(b_shape) != 2:
        raise ValueError(f"Expected 2D tensors: W={w_shape}, A={a_shape}, B={b_shape}")
    w_rows, w_cols = int(w_shape[0]), int(w_shape[1])
    rank, a_cols = int(a_shape[0]), int(a_shape[1])
    b_rows, b_rank = int(b_shape[0]), int(b_shape[1])

    if rank != b_rank or a_cols != w_cols:
        raise ValueError(f"Incompatible LoRA shapes: W={w_shape}, A={a_shape}, B={b_shape}")
    if allow_partial_rows:
        if b_rows > w_rows:
            raise ValueError(f"LoRA B rows {b_rows} exceed base weight rows {w_rows}")
    elif b_rows != w_rows:
        raise ValueError(f"LoRA B rows {b_rows} != base weight rows {w_rows}")

    a_mat = _decode_2d_matrix_f32(a_meta["dtype"], a_shape, a_bytes)
    b_mat = _decode_2d_matrix_f32(b_meta["dtype"], b_shape, b_bytes)

    active_byte_len = b_rows * w_cols * 2
    active_u16 = struct.unpack(f"<{b_rows * w_cols}H", weight_bytes[:active_byte_len])
    tail_bytes = weight_bytes[active_byte_len:]

    merged_u16: list[int] = []
    for r in range(b_rows):
        b_row = b_mat[r]
        base_offset = r * w_cols
        for c in range(w_cols):
            dot = 0.0
            for k in range(rank):
                dot += b_row[k] * a_mat[k][c]
            base_val = _bf16_u16_to_f32(active_u16[base_offset + c])
            merged_u16.append(_f32_to_bf16_u16(base_val + multiplier * dot))

    return struct.pack(f"<{len(merged_u16)}H", *merged_u16) + tail_bytes


def _merge_dense_torch(
    weight: Any,
    lora_a: Any,
    lora_b: Any,
    multiplier: float,
    *,
    allow_partial_rows: bool,
    device: Any,
) -> Any:
    import torch

    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError(f"Expected 2D BF16 base weight, got {weight.shape} {weight.dtype}")
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(f"Expected 2D LoRA factors, got A={lora_a.shape}, B={lora_b.shape}")
    if lora_a.shape[0] != lora_b.shape[1] or lora_a.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Incompatible LoRA shapes: W={tuple(weight.shape)}, "
            f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
        )
    out_rows = int(lora_b.shape[0])
    if allow_partial_rows:
        if out_rows > weight.shape[0]:
            raise ValueError(f"LoRA B rows {out_rows} exceed base weight rows {weight.shape[0]}")
    elif out_rows != weight.shape[0]:
        raise ValueError(f"LoRA B rows {out_rows} != base weight rows {weight.shape[0]}")

    result = weight.clone()
    a_dev = lora_a.to(device=device, dtype=torch.float32)
    b_dev = lora_b.to(device=device, dtype=torch.float32)

    for start in range(0, out_rows, 4096):
        end = min(start + 4096, out_rows)
        base_chunk = weight[start:end].to(device=device, dtype=torch.float32)
        merged = torch.addmm(base_chunk, b_dev[start:end], a_dev, alpha=multiplier)
        if not merged.isfinite().all():
            raise ValueError("Nonfinite merged dense weight")
        result[start:end].copy_(merged.to(dtype=torch.bfloat16, device="cpu"))
    return result


def _discover_vllm_shards(v5_vllm_dir: Path) -> tuple[list[str], dict[str, list[str]], bool]:
    """Return (ordered_shard_files, keys_by_shard, had_index_file)."""
    index_path = v5_vllm_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map in {index_path}")
        by_shard: dict[str, list[str]] = {}
        for weight_key, shard_name in weight_map.items():
            by_shard.setdefault(str(shard_name), []).append(str(weight_key))
        return sorted(by_shard.keys()), by_shard, True

    single = v5_vllm_dir / "model.safetensors"
    if single.is_file():
        return ["model.safetensors"], {"model.safetensors": []}, False

    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {v5_vllm_dir}"
    )


def _validate_override_bytes_finite(key: str, dtype_str: str, raw_bytes: bytes) -> None:
    if dtype_str == "F32":
        n = len(raw_bytes) // 4
        if n * 4 != len(raw_bytes):
            raise ValueError(f"Corrupt F32 byte length for direct override {key}")
        for val in struct.unpack(f"<{n}f", raw_bytes):
            if not math.isfinite(val):
                raise ValueError(f"Nonfinite F32 value in direct override {key}")
    elif dtype_str == "BF16":
        n = len(raw_bytes) // 2
        if n * 2 != len(raw_bytes):
            raise ValueError(f"Corrupt BF16 byte length for direct override {key}")
        for u16 in struct.unpack(f"<{n}H", raw_bytes):
            if not math.isfinite(_bf16_u16_to_f32(u16)):
                raise ValueError(f"Nonfinite BF16 value in direct override {key}")


def _write_wire_codec_manifest(
    output_vllm_dir: Path,
    *,
    wire_codec: str = "ct1",
    prompt_template: str = "ct1_b64",
    target_num_passes: int = 1,
    target_topk: int = 4,
    version: int = 1,
) -> Path:
    manifest_path = output_vllm_dir / WIRE_CODEC_MANIFEST_FILENAME
    payload = {
        "wire_codec": wire_codec,
        "prompt_template": prompt_template,
        "target_num_passes": int(target_num_passes),
        "target_topk": int(target_topk),
        "version": int(version),
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    detected = detect_model_wire_codec(output_vllm_dir)
    if detected != wire_codec:
        raise RuntimeError(
            f"wire_codec.json verification failed: wrote {wire_codec!r}, detected {detected!r}"
        )
    return manifest_path


def _resolve_export_targets(
    *,
    v5_vllm_dir: Path,
    adapter_dir: Path,
    target_num_passes: int | None,
    target_topk: int | None,
    prompt_template: str | None,
) -> tuple[int, int, str]:
    meta_path = adapter_dir / CT1_EXPORT_META_FILENAME
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(raw_meta, dict):
            meta = raw_meta

    cfg_path = v5_vllm_dir / "config.json"
    cfg_text: dict[str, Any] = {}
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg_data, dict) and isinstance(cfg_data.get("text_config"), dict):
            cfg_text = cfg_data["text_config"]

    resolved_passes = target_num_passes
    if resolved_passes is None and meta.get("target_num_passes") is not None:
        resolved_passes = int(meta["target_num_passes"])
    if resolved_passes is None:
        loop_cfg = cfg_text.get("loop_config")
        if isinstance(loop_cfg, dict) and loop_cfg.get("num_passes") is not None:
            resolved_passes = int(loop_cfg["num_passes"])
        else:
            resolved_passes = 3

    resolved_topk = target_topk
    if resolved_topk is None and meta.get("target_topk") is not None:
        resolved_topk = int(meta["target_topk"])
    if resolved_topk is None:
        if cfg_text.get("num_experts_per_tok") is not None:
            resolved_topk = int(cfg_text["num_experts_per_tok"])
        else:
            resolved_topk = 8

    resolved_template = prompt_template
    if resolved_template is None and isinstance(meta.get("prompt_template"), str):
        resolved_template = str(meta["prompt_template"])
    if resolved_template is None:
        resolved_template = "stock_137"

    if resolved_passes not in VALID_TARGET_NUM_PASSES:
        raise ValueError(
            f"Unsupported target_num_passes={resolved_passes}; expected one of {VALID_TARGET_NUM_PASSES}"
        )
    if resolved_topk not in VALID_TARGET_TOPK:
        raise ValueError(
            f"Unsupported target_topk={resolved_topk}; expected one of {VALID_TARGET_TOPK}"
        )
    if resolved_template not in VALID_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported prompt_template={resolved_template!r}; expected one of {VALID_PROMPT_TEMPLATES}"
        )
    return int(resolved_passes), int(resolved_topk), str(resolved_template)


def _update_exported_config_json(
    output_vllm_dir: Path,
    *,
    target_num_passes: int,
    target_topk: int,
) -> dict[str, Any] | None:
    cfg_path = output_vllm_dir / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        return None

    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        text_cfg["num_experts_per_tok"] = int(target_topk)
        loop_cfg = text_cfg.get("loop_config")
        if isinstance(loop_cfg, dict):
            loop_cfg["num_passes"] = int(target_num_passes)
            if int(target_num_passes) < 3:
                loop_cfg["is_varloop"] = True

    mtp_cfg = cfg.get("mtp_config")
    if isinstance(mtp_cfg, dict):
        mtp_cfg["target_layer_ids"] = list(MTP_TARGET_LAYER_IDS_BY_PASSES[int(target_num_passes)])

    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def _copy_auxiliary_files(v5_vllm_dir: Path, output_vllm_dir: Path) -> list[str]:
    copied: list[str] = []
    for rel in _AUXILIARY_CHECKPOINT_FILES:
        src = v5_vllm_dir / rel
        if src.is_file():
            dst = output_vllm_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(rel)
    return copied


def _pack_2d_matrix_f32(matrix: Sequence[Sequence[float]], key: str) -> bytes:
    flat: list[float] = []
    for row in matrix:
        for val in row:
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Nonfinite blended LoRA value in {key}")
            flat.append(fval)
    return struct.pack(f"<{len(flat)}f", *flat)


def _blend_override_bytes_pure_python(
    key: str,
    meta_a: Mapping[str, Any],
    raw_a: bytes,
    meta_b: Mapping[str, Any],
    raw_b: bytes,
    weight_a: float,
    weight_b: float,
) -> bytes:
    if list(meta_a["shape"]) != list(meta_b["shape"]):
        raise ValueError(
            f"Direct override shape mismatch for {key}: {meta_a['shape']} vs {meta_b['shape']}"
        )
    dtype_str = str(meta_b["dtype"])
    if str(meta_a["dtype"]) != dtype_str:
        raise ValueError(
            f"Direct override dtype mismatch for {key}: {meta_a['dtype']!r} vs {dtype_str!r}"
        )
    if len(raw_a) != len(raw_b):
        raise ValueError(
            f"Direct override byte length mismatch for {key}: {len(raw_a)} vs {len(raw_b)}"
        )
    if dtype_str == "F32":
        n = len(raw_b) // 4
        if n * 4 != len(raw_b):
            raise ValueError(f"Corrupt F32 byte length for direct override {key}")
        vals_a = struct.unpack(f"<{n}f", raw_a)
        vals_b = struct.unpack(f"<{n}f", raw_b)
        blended = [weight_a * a + weight_b * b for a, b in zip(vals_a, vals_b, strict=True)]
        if any(not math.isfinite(v) for v in blended):
            raise ValueError(f"Nonfinite blended F32 value in direct override {key}")
        return struct.pack(f"<{n}f", *blended)
    if dtype_str == "BF16":
        n = len(raw_b) // 2
        if n * 2 != len(raw_b):
            raise ValueError(f"Corrupt BF16 byte length for direct override {key}")
        u16_a = struct.unpack(f"<{n}H", raw_a)
        u16_b = struct.unpack(f"<{n}H", raw_b)
        blended_u16 = [
            _f32_to_bf16_u16(weight_a * _bf16_u16_to_f32(a) + weight_b * _bf16_u16_to_f32(b))
            for a, b in zip(u16_a, u16_b, strict=True)
        ]
        return struct.pack(f"<{n}H", *blended_u16)
    raise ValueError(f"Unsupported direct override dtype {dtype_str!r} for {key}")


def blend_ct1_lora_adapters(
    *,
    adapter_a_dir: Path,
    adapter_b_dir: Path,
    output_adapter_dir: Path,
    weight_b: float = 0.55,
    force_pure_python: bool = False,
) -> dict[str, Any]:
    """Combine two CT1 LoRA adapters via exact rank concatenation into a single FP32 soup adapter."""
    if isinstance(weight_b, bool) or not isinstance(weight_b, (int, float)):
        raise ValueError(f"weight_b must be a finite number in [0.0, 1.0], got {weight_b!r}")
    wb = float(weight_b)
    if not math.isfinite(wb) or not (0.0 <= wb <= 1.0):
        raise ValueError(f"weight_b must lie in [0.0, 1.0], got {weight_b!r}")
    wa = 1.0 - wb

    adapter_a_dir = Path(adapter_a_dir)
    adapter_b_dir = Path(adapter_b_dir)
    output_adapter_dir = Path(output_adapter_dir)

    weights_a_path = adapter_a_dir / "adapter_model.safetensors"
    weights_b_path = adapter_b_dir / "adapter_model.safetensors"
    cfg_a_path = adapter_a_dir / "adapter_config.json"
    cfg_b_path = adapter_b_dir / "adapter_config.json"
    for req_path in (weights_a_path, weights_b_path, cfg_a_path, cfg_b_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"Missing required adapter file: {req_path}")

    cfg_a = json.loads(cfg_a_path.read_text(encoding="utf-8"))
    cfg_b = json.loads(cfg_b_path.read_text(encoding="utf-8"))
    r_a = int(cfg_a["r"])
    alpha_a = float(cfg_a["lora_alpha"])
    r_b = int(cfg_b["r"])
    alpha_b = float(cfg_b["lora_alpha"])
    if r_a <= 0 or r_b <= 0:
        raise ValueError(f"Invalid LoRA ranks: r_a={r_a}, r_b={r_b}")

    mult_a = alpha_a / float(r_a)
    mult_b = alpha_b / float(r_b)
    r_out = r_a + r_b
    mult_out = 2.0
    alpha_out = mult_out * float(r_out)
    scale_a = wa * mult_a / mult_out
    scale_b = wb * mult_b / mult_out

    output_adapter_dir.mkdir(parents=True, exist_ok=True)
    out_weights_path = output_adapter_dir / "adapter_model.safetensors"
    ov_a_path = adapter_a_dir / DIRECT_VLLM_OVERRIDES_FILENAME
    ov_b_path = adapter_b_dir / DIRECT_VLLM_OVERRIDES_FILENAME
    ov_out_path = output_adapter_dir / DIRECT_VLLM_OVERRIDES_FILENAME

    use_torch = (
        not force_pure_python
        and ("torch" in sys.modules or importlib.util.find_spec("torch") is not None)
        and ("safetensors" in sys.modules or importlib.util.find_spec("safetensors") is not None)
    )

    blended_overrides = 0
    copied_overrides = 0

    if use_torch:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        with (
            safe_open(weights_a_path, framework="pt", device="cpu") as sf_a,
            safe_open(weights_b_path, framework="pt", device="cpu") as sf_b,
        ):
            lora_keys_a = {k for k in sf_a.keys() if ".lora_" in k}
            lora_keys_b = {k for k in sf_b.keys() if ".lora_" in k}
            if lora_keys_a != lora_keys_b:
                raise ValueError(
                    "Adapter LoRA key sets must be identical: "
                    f"only_in_a={sorted(lora_keys_a - lora_keys_b)[:5]}, "
                    f"only_in_b={sorted(lora_keys_b - lora_keys_a)[:5]}"
                )

            dense_map = build_lora_vllm_delta_map(lora_keys_a)
            expert_map = build_expert_lora_delta_map(lora_keys_a)
            out_tensors: dict[str, Any] = {}

            for vllm_key, (a_key, b_key) in dense_map.items():
                a_a = sf_a.get_tensor(a_key)
                a_b = sf_b.get_tensor(a_key)
                b_a = sf_a.get_tensor(b_key)
                b_b = sf_b.get_tensor(b_key)
                if a_a.ndim != 2 or a_b.ndim != 2 or b_a.ndim != 2 or b_b.ndim != 2:
                    raise ValueError(f"Expected 2D dense LoRA tensors for {vllm_key}")
                if (
                    int(a_a.shape[0]) != r_a
                    or int(a_b.shape[0]) != r_b
                    or int(b_a.shape[1]) != r_a
                    or int(b_b.shape[1]) != r_b
                    or int(a_a.shape[1]) != int(a_b.shape[1])
                    or int(b_a.shape[0]) != int(b_b.shape[0])
                ):
                    raise ValueError(
                        f"Incompatible dense LoRA shapes for {vllm_key}: "
                        f"A_a={tuple(a_a.shape)}, A_b={tuple(a_b.shape)}, "
                        f"B_a={tuple(b_a.shape)}, B_b={tuple(b_b.shape)}"
                    )
                # Save concatenated LoRA factors in FP32 to avoid BF16 rounding before shard merge.
                a_out = torch.cat(
                    [
                        a_a.to(torch.float32) * scale_a,
                        a_b.to(torch.float32) * scale_b,
                    ],
                    dim=0,
                ).contiguous()
                b_out = torch.cat(
                    [
                        b_a.to(torch.float32),
                        b_b.to(torch.float32),
                    ],
                    dim=1,
                ).contiguous()
                if hasattr(a_out, "isfinite") and not bool(a_out.isfinite().all()):
                    raise ValueError(f"Nonfinite blended LoRA A tensor for {vllm_key}")
                if hasattr(b_out, "isfinite") and not bool(b_out.isfinite().all()):
                    raise ValueError(f"Nonfinite blended LoRA B tensor for {vllm_key}")
                out_tensors[a_key] = a_out
                out_tensors[b_key] = b_out

            for vllm_key, (a_key, b_key) in expert_map.items():
                a_a = sf_a.get_tensor(a_key)
                a_b = sf_b.get_tensor(a_key)
                b_a = sf_a.get_tensor(b_key)
                b_b = sf_b.get_tensor(b_key)
                if a_a.ndim != 2 or a_b.ndim != 2 or b_a.ndim != 2 or b_b.ndim != 2:
                    raise ValueError(f"Expected 2D ParamWrapper expert LoRA tensors for {vllm_key}")
                if int(a_a.shape[0]) % r_a != 0:
                    raise ValueError(
                        f"Expert LoRA A rows {int(a_a.shape[0])} not divisible by r_a={r_a} for {vllm_key}"
                    )
                experts = int(a_a.shape[0]) // r_a
                cols = int(a_a.shape[1])
                rows = int(b_a.shape[0])
                if (
                    experts <= 0
                    or int(a_a.shape[0]) != experts * r_a
                    or int(a_b.shape[0]) != experts * r_b
                    or int(b_a.shape[1]) != r_a * experts
                    or int(b_b.shape[1]) != r_b * experts
                    or int(a_b.shape[1]) != cols
                    or int(b_b.shape[0]) != rows
                ):
                    raise ValueError(
                        f"Incompatible expert LoRA shapes for {vllm_key}: "
                        f"A_a={tuple(a_a.shape)}, A_b={tuple(a_b.shape)}, "
                        f"B_a={tuple(b_a.shape)}, B_b={tuple(b_b.shape)}, "
                        f"r_a={r_a}, r_b={r_b}"
                    )
                a_a_3d = a_a.to(torch.float32).view(experts, r_a, cols) * scale_a
                a_b_3d = a_b.to(torch.float32).view(experts, r_b, cols) * scale_b
                a_out = torch.cat([a_a_3d, a_b_3d], dim=1).reshape(experts * r_out, cols).contiguous()

                b_a_3d = b_a.to(torch.float32).view(rows, r_a, experts)
                b_b_3d = b_b.to(torch.float32).view(rows, r_b, experts)
                b_out = torch.cat([b_a_3d, b_b_3d], dim=1).reshape(rows, r_out * experts).contiguous()

                if hasattr(a_out, "isfinite") and not bool(a_out.isfinite().all()):
                    raise ValueError(f"Nonfinite blended expert LoRA A tensor for {vllm_key}")
                if hasattr(b_out, "isfinite") and not bool(b_out.isfinite().all()):
                    raise ValueError(f"Nonfinite blended expert LoRA B tensor for {vllm_key}")
                out_tensors[a_key] = a_out
                out_tensors[b_key] = b_out

        tmp_weights = out_weights_path.with_name(out_weights_path.name + ".tmp")
        save_file(out_tensors, tmp_weights, metadata={"format": "pt"})
        os.replace(tmp_weights, out_weights_path)

        if ov_a_path.is_file() or ov_b_path.is_file():
            ov_a_tensors: dict[str, Any] = {}
            ov_b_tensors: dict[str, Any] = {}
            if ov_a_path.is_file():
                with safe_open(ov_a_path, framework="pt", device="cpu") as ovf_a:
                    for k in ovf_a.keys():
                        ov_a_tensors[k] = ovf_a.get_tensor(k)
            if ov_b_path.is_file():
                with safe_open(ov_b_path, framework="pt", device="cpu") as ovf_b:
                    for k in ovf_b.keys():
                        ov_b_tensors[k] = ovf_b.get_tensor(k)

            out_ov: dict[str, Any] = {}
            for k in sorted(set(ov_a_tensors.keys()) | set(ov_b_tensors.keys())):
                if k in ov_a_tensors and k in ov_b_tensors:
                    t_a = ov_a_tensors[k]
                    t_b = ov_b_tensors[k]
                    if tuple(t_a.shape) != tuple(t_b.shape):
                        raise ValueError(
                            f"Direct override shape mismatch for {k}: {tuple(t_a.shape)} vs {tuple(t_b.shape)}"
                        )
                    if t_a.dtype != t_b.dtype:
                        raise ValueError(
                            f"Direct override dtype mismatch for {k}: {t_a.dtype} vs {t_b.dtype}"
                        )
                    blended = (t_a.float() * wa + t_b.float() * wb).to(t_b.dtype).contiguous()
                    if hasattr(blended, "isfinite") and not bool(blended.isfinite().all()):
                        raise ValueError(f"Nonfinite blended direct override tensor for {k}")
                    out_ov[k] = blended
                    blended_overrides += 1
                elif k in ov_b_tensors:
                    out_ov[k] = ov_b_tensors[k].contiguous()
                    copied_overrides += 1
                else:
                    out_ov[k] = ov_a_tensors[k].contiguous()
                    copied_overrides += 1

            tmp_ov = ov_out_path.with_name(ov_out_path.name + ".tmp")
            save_file(out_ov, tmp_ov, metadata={"format": "pt"})
            os.replace(tmp_ov, ov_out_path)
        else:
            ov_out_path.unlink(missing_ok=True)
    else:
        meta_a, raw_a, _ = read_safetensors_raw(weights_a_path)
        meta_b, raw_b, _ = read_safetensors_raw(weights_b_path)
        lora_keys_a = {k for k in meta_a if ".lora_" in k}
        lora_keys_b = {k for k in meta_b if ".lora_" in k}
        if lora_keys_a != lora_keys_b:
            raise ValueError(
                "Adapter LoRA key sets must be identical: "
                f"only_in_a={sorted(lora_keys_a - lora_keys_b)[:5]}, "
                f"only_in_b={sorted(lora_keys_b - lora_keys_a)[:5]}"
            )

        dense_map = build_lora_vllm_delta_map(lora_keys_a)
        expert_map = build_expert_lora_delta_map(lora_keys_a)
        out_entries: dict[str, tuple[str, Sequence[int], bytes]] = {}

        for vllm_key, (a_key, b_key) in dense_map.items():
            a_a_shape = list(meta_a[a_key]["shape"])
            a_b_shape = list(meta_b[a_key]["shape"])
            b_a_shape = list(meta_a[b_key]["shape"])
            b_b_shape = list(meta_b[b_key]["shape"])
            if (
                len(a_a_shape) != 2
                or len(a_b_shape) != 2
                or len(b_a_shape) != 2
                or len(b_b_shape) != 2
                or int(a_a_shape[0]) != r_a
                or int(a_b_shape[0]) != r_b
                or int(b_a_shape[1]) != r_a
                or int(b_b_shape[1]) != r_b
                or int(a_a_shape[1]) != int(a_b_shape[1])
                or int(b_a_shape[0]) != int(b_b_shape[0])
            ):
                raise ValueError(
                    f"Incompatible dense LoRA shapes for {vllm_key}: "
                    f"A_a={a_a_shape}, A_b={a_b_shape}, B_a={b_a_shape}, B_b={b_b_shape}"
                )
            cols = int(a_a_shape[1])
            rows = int(b_a_shape[0])
            a_a_mat = _decode_2d_matrix_f32(meta_a[a_key]["dtype"], a_a_shape, raw_a[a_key])
            a_b_mat = _decode_2d_matrix_f32(meta_b[a_key]["dtype"], a_b_shape, raw_b[a_key])
            b_a_mat = _decode_2d_matrix_f32(meta_a[b_key]["dtype"], b_a_shape, raw_a[b_key])
            b_b_mat = _decode_2d_matrix_f32(meta_b[b_key]["dtype"], b_b_shape, raw_b[b_key])

            a_out_mat = [
                [v * scale_a for v in row] for row in a_a_mat
            ] + [
                [v * scale_b for v in row] for row in a_b_mat
            ]
            b_out_mat = [b_a_mat[r] + b_b_mat[r] for r in range(rows)]
            out_entries[a_key] = ("F32", [r_out, cols], _pack_2d_matrix_f32(a_out_mat, a_key))
            out_entries[b_key] = ("F32", [rows, r_out], _pack_2d_matrix_f32(b_out_mat, b_key))

        for vllm_key, (a_key, b_key) in expert_map.items():
            a_a_shape = list(meta_a[a_key]["shape"])
            a_b_shape = list(meta_b[a_key]["shape"])
            b_a_shape = list(meta_a[b_key]["shape"])
            b_b_shape = list(meta_b[b_key]["shape"])
            if (
                len(a_a_shape) != 2
                or len(a_b_shape) != 2
                or len(b_a_shape) != 2
                or len(b_b_shape) != 2
            ):
                raise ValueError(f"Expected 2D ParamWrapper expert LoRA tensors for {vllm_key}")
            if int(a_a_shape[0]) % r_a != 0:
                raise ValueError(
                    f"Expert LoRA A rows {int(a_a_shape[0])} not divisible by r_a={r_a} for {vllm_key}"
                )
            experts = int(a_a_shape[0]) // r_a
            cols = int(a_a_shape[1])
            rows = int(b_a_shape[0])
            if (
                experts <= 0
                or int(a_a_shape[0]) != experts * r_a
                or int(a_b_shape[0]) != experts * r_b
                or int(b_a_shape[1]) != r_a * experts
                or int(b_b_shape[1]) != r_b * experts
                or int(a_b_shape[1]) != cols
                or int(b_b_shape[0]) != rows
            ):
                raise ValueError(
                    f"Incompatible expert LoRA shapes for {vllm_key}: "
                    f"A_a={a_a_shape}, A_b={a_b_shape}, B_a={b_a_shape}, B_b={b_b_shape}"
                )
            a_a_mat = _decode_2d_matrix_f32(meta_a[a_key]["dtype"], a_a_shape, raw_a[a_key])
            a_b_mat = _decode_2d_matrix_f32(meta_b[a_key]["dtype"], a_b_shape, raw_b[a_key])
            b_a_mat = _decode_2d_matrix_f32(meta_a[b_key]["dtype"], b_a_shape, raw_a[b_key])
            b_b_mat = _decode_2d_matrix_f32(meta_b[b_key]["dtype"], b_b_shape, raw_b[b_key])

            # Interleave rank blocks per expert to match view(experts, r, cols) layout.
            a_out_mat: list[list[float]] = []
            for e in range(experts):
                for k in range(r_a):
                    a_out_mat.append([v * scale_a for v in a_a_mat[e * r_a + k]])
                for k in range(r_b):
                    a_out_mat.append([v * scale_b for v in a_b_mat[e * r_b + k]])
            # Row-major view(rows, r, experts) concatenates along rank by appending per row.
            b_out_mat = [b_a_mat[r] + b_b_mat[r] for r in range(rows)]
            out_entries[a_key] = ("F32", [experts * r_out, cols], _pack_2d_matrix_f32(a_out_mat, a_key))
            out_entries[b_key] = ("F32", [rows, r_out * experts], _pack_2d_matrix_f32(b_out_mat, b_key))

        write_safetensors_raw(out_weights_path, out_entries, metadata={"format": "pt"})

        if ov_a_path.is_file() or ov_b_path.is_file():
            ov_meta_a: dict[str, dict[str, Any]] = {}
            ov_raw_a: dict[str, bytes] = {}
            ov_meta_b: dict[str, dict[str, Any]] = {}
            ov_raw_b: dict[str, bytes] = {}
            if ov_a_path.is_file():
                ov_meta_a, ov_raw_a, _ = read_safetensors_raw(ov_a_path)
            if ov_b_path.is_file():
                ov_meta_b, ov_raw_b, _ = read_safetensors_raw(ov_b_path)

            out_ov_entries: dict[str, tuple[str, Sequence[int], bytes]] = {}
            for k in sorted(set(ov_meta_a.keys()) | set(ov_meta_b.keys())):
                if k in ov_meta_a and k in ov_meta_b:
                    blended_bytes = _blend_override_bytes_pure_python(
                        k,
                        ov_meta_a[k],
                        ov_raw_a[k],
                        ov_meta_b[k],
                        ov_raw_b[k],
                        wa,
                        wb,
                    )
                    out_ov_entries[k] = (ov_meta_b[k]["dtype"], ov_meta_b[k]["shape"], blended_bytes)
                    blended_overrides += 1
                elif k in ov_meta_b:
                    out_ov_entries[k] = (ov_meta_b[k]["dtype"], ov_meta_b[k]["shape"], ov_raw_b[k])
                    copied_overrides += 1
                else:
                    out_ov_entries[k] = (ov_meta_a[k]["dtype"], ov_meta_a[k]["shape"], ov_raw_a[k])
                    copied_overrides += 1
            write_safetensors_raw(ov_out_path, out_ov_entries, metadata={"format": "pt"})
        else:
            ov_out_path.unlink(missing_ok=True)

    cfg_out = dict(cfg_b)
    cfg_out["r"] = int(r_out)
    cfg_out["lora_alpha"] = int(alpha_out) if float(alpha_out).is_integer() else float(alpha_out)
    (output_adapter_dir / "adapter_config.json").write_text(
        json.dumps(cfg_out, indent=2) + "\n",
        encoding="utf-8",
    )

    meta_b_path = adapter_b_dir / CT1_EXPORT_META_FILENAME
    if meta_b_path.is_file():
        shutil.copyfile(meta_b_path, output_adapter_dir / CT1_EXPORT_META_FILENAME)

    return {
        "backend": "torch" if use_torch else "pure_python",
        "adapter_a_dir": str(adapter_a_dir),
        "adapter_b_dir": str(adapter_b_dir),
        "output_adapter_dir": str(output_adapter_dir),
        "weight_a": wa,
        "weight_b": wb,
        "r_a": r_a,
        "r_b": r_b,
        "r_out": r_out,
        "alpha_a": alpha_a,
        "alpha_b": alpha_b,
        "alpha_out": cfg_out["lora_alpha"],
        "mult_out": mult_out,
        "dense_lora_targets": len(dense_map),
        "expert_lora_targets": len(expert_map),
        "blended_direct_overrides": blended_overrides,
        "copied_direct_overrides": copied_overrides,
    }


def merge_ct1_lora_into_vllm_checkpoint(
    *,
    v5_vllm_dir: Path,
    adapter_dir: Path,
    output_vllm_dir: Path,
    target_num_passes: int | None = None,
    target_topk: int | None = None,
    prompt_template: str | None = None,
    force_pure_python: bool = False,
) -> dict[str, Any]:
    """Merge CT1 attention + lm_head LoRA deltas and optional router/norm overrides onto v5 vLLM shards."""
    adapter_weights_path = adapter_dir / "adapter_model.safetensors"
    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter_dir}")
    if not adapter_config_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")

    resolved_passes, resolved_topk, resolved_template = _resolve_export_targets(
        v5_vllm_dir=v5_vllm_dir,
        adapter_dir=adapter_dir,
        target_num_passes=target_num_passes,
        target_topk=target_topk,
        prompt_template=prompt_template,
    )

    adapter_cfg = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    lora_alpha = float(adapter_cfg["lora_alpha"])
    lora_rank = float(adapter_cfg["r"])
    if lora_rank <= 0:
        raise ValueError(f"Invalid LoRA rank {lora_rank}")
    multiplier = lora_alpha / lora_rank

    overrides_path = adapter_dir / DIRECT_VLLM_OVERRIDES_FILENAME
    has_overrides_file = overrides_path.is_file()

    shard_files, keys_by_shard, had_index = _discover_vllm_shards(v5_vllm_dir)
    output_vllm_dir.mkdir(parents=True, exist_ok=True)

    use_torch = (
        not force_pure_python
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("safetensors") is not None
    )

    applied_keys: set[str] = set()
    applied_expert_keys: set[str] = set()
    applied_direct_keys: set[str] = set()
    direct_override_keys: set[str] = set()
    expert_delta_map: dict[str, tuple[str, str]] = {}
    untouched_tensor_count = 0
    untouched_expert_tensor_count = 0
    out_weight_map: dict[str, str] = {}
    total_bytes = 0
    lm_head_padded_rows_preserved = 0

    if use_torch:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        overrides_tensors: dict[str, torch.Tensor] = {}
        if has_overrides_file:
            with safe_open(overrides_path, framework="pt", device="cpu") as ovf:
                for k in ovf.keys():
                    if ".mlp.experts." in k:
                        raise ValueError(f"Refusing direct override on frozen MXFP8 expert tensor: {k}")
                    overrides_tensors[k] = ovf.get_tensor(k)
            direct_override_keys = set(overrides_tensors.keys())

        with safe_open(adapter_weights_path, framework="pt", device="cpu") as adapter:
            adapter_keys = list(adapter.keys())
            delta_map = build_lora_vllm_delta_map(adapter_keys)
            raw_expert_map = build_expert_lora_delta_map(adapter_keys)

            if raw_expert_map:
                adapter_shapes = {
                    k: tuple(int(d) for d in adapter.get_slice(k).get_shape())
                    for pair in raw_expert_map.values()
                    for k in pair
                }
                vllm_expert_shapes: dict[str, tuple[int, ...]] = {}
                for shard_name in shard_files:
                    if had_index and not any(
                        _VLLM_EXPERT_WEIGHT_KEY_RE.match(k) for k in keys_by_shard.get(shard_name, ())
                    ):
                        continue
                    with safe_open(v5_vllm_dir / shard_name, framework="pt", device="cpu") as base_hdr:
                        for k in base_hdr.keys():
                            if _VLLM_EXPERT_WEIGHT_KEY_RE.match(k):
                                vllm_expert_shapes[k] = tuple(int(d) for d in base_hdr.get_slice(k).get_shape())
                expert_delta_map = resolve_expert_lora_delta_map(
                    raw_expert_map,
                    adapter_shapes,
                    vllm_expert_shapes,
                    lora_rank=int(lora_rank),
                )

            overlap = (set(delta_map.keys()) | set(expert_delta_map.keys())) & direct_override_keys
            if overlap:
                raise ValueError(f"Direct overrides collide with LoRA target keys: {sorted(overlap)[:5]}")
            expert_scale_keys = {f"{k}_scale" for k in expert_delta_map}

            for shard_name in shard_files:
                src_shard = v5_vllm_dir / shard_name
                dst_shard = output_vllm_dir / shard_name
                with safe_open(src_shard, framework="pt", device="cpu") as base:
                    shard_keys = list(base.keys())
                    shard_key_set = set(shard_keys)
                    has_target = any(
                        (k in delta_map or k in direct_override_keys or k in expert_delta_map)
                        for k in shard_keys
                    )
                    if not has_target:
                        shutil.copyfile(src_shard, dst_shard)
                        for k in shard_keys:
                            out_weight_map[k] = shard_name
                            t = base.get_tensor(k)
                            total_bytes += t.nbytes
                            untouched_tensor_count += 1
                            if ".mlp.experts." in k:
                                untouched_expert_tensor_count += 1
                        continue

                    out_tensors: dict[str, torch.Tensor] = {}
                    for k in shard_keys:
                        if k in expert_scale_keys:
                            base_k = k[: -len("_scale")]
                            if base_k not in shard_key_set:
                                raise ValueError(
                                    f"Orphaned MXFP8 scale tensor {k} without {base_k} in shard {shard_name}"
                                )
                            continue
                        if k in expert_delta_map:
                            scale_key = f"{k}_scale"
                            if scale_key not in shard_key_set:
                                raise ValueError(f"Missing MXFP8 scale tensor {scale_key} in shard {shard_name}")
                            a_key, b_key = expert_delta_map[k]
                            kind = "w13_weight" if k.endswith(".w13_weight") else "w2_weight"
                            merged_w, merged_s = merge_mxfp8_expert_lora(
                                base.get_tensor(k),
                                base.get_tensor(scale_key),
                                adapter.get_tensor(a_key),
                                adapter.get_tensor(b_key),
                                multiplier,
                                kind=kind,
                                rank=int(lora_rank),
                                device=device,
                            )
                            out_tensors[k] = merged_w
                            out_tensors[scale_key] = merged_s
                            out_weight_map[k] = shard_name
                            out_weight_map[scale_key] = shard_name
                            total_bytes += merged_w.nbytes + merged_s.nbytes
                            applied_expert_keys.add(k)
                            continue

                        tensor = base.get_tensor(k)
                        if k in delta_map:
                            a_key, b_key = delta_map[k]
                            lora_a = adapter.get_tensor(a_key)
                            lora_b = adapter.get_tensor(b_key)
                            is_unembed = k == "model.llm.unembed.weight"
                            merged = _merge_dense_torch(
                                tensor,
                                lora_a,
                                lora_b,
                                multiplier,
                                allow_partial_rows=is_unembed,
                                device=device,
                            )
                            if is_unembed:
                                lm_head_padded_rows_preserved = int(tensor.shape[0] - lora_b.shape[0])
                            out_tensors[k] = merged
                            applied_keys.add(k)
                        elif k in overrides_tensors:
                            ov = overrides_tensors[k]
                            if tuple(ov.shape) != tuple(tensor.shape):
                                raise ValueError(
                                    f"Direct override shape mismatch for {k}: got {tuple(ov.shape)}, "
                                    f"expected {tuple(tensor.shape)}"
                                )
                            if ov.dtype != tensor.dtype:
                                raise ValueError(
                                    f"Direct override dtype mismatch for {k}: got {ov.dtype}, "
                                    f"expected {tensor.dtype}"
                                )
                            if not ov.isfinite().all():
                                raise ValueError(f"Nonfinite values in direct override {k}")
                            out_tensors[k] = ov.contiguous()
                            applied_direct_keys.add(k)
                        else:
                            out_tensors[k] = tensor
                            untouched_tensor_count += 1
                            if ".mlp.experts." in k:
                                untouched_expert_tensor_count += 1
                        out_weight_map[k] = shard_name
                        total_bytes += out_tensors[k].nbytes

                    tmp_shard = dst_shard.with_name(dst_shard.name + ".tmp")
                    save_file(out_tensors, tmp_shard, metadata={"format": "pt"})
                    os.replace(tmp_shard, dst_shard)
                    del out_tensors
    else:
        adapter_meta, adapter_raw, _ = read_safetensors_raw(adapter_weights_path)
        delta_map = build_lora_vllm_delta_map(adapter_meta.keys())
        raw_expert_map = build_expert_lora_delta_map(adapter_meta.keys())
        if raw_expert_map:
            raise RuntimeError("Merging 3D MoE expert MXFP8 LoRA weights requires PyTorch and safetensors")

        override_meta: dict[str, dict[str, Any]] = {}
        override_raw: dict[str, bytes] = {}
        if has_overrides_file:
            override_meta, override_raw, _ = read_safetensors_raw(overrides_path)
            for k in override_meta:
                if ".mlp.experts." in k:
                    raise ValueError(f"Refusing direct override on frozen MXFP8 expert tensor: {k}")
            direct_override_keys = set(override_meta.keys())
            overlap = set(delta_map.keys()) & direct_override_keys
            if overlap:
                raise ValueError(f"Direct overrides collide with LoRA target keys: {sorted(overlap)[:5]}")

        for shard_name in shard_files:
            src_shard = v5_vllm_dir / shard_name
            dst_shard = output_vllm_dir / shard_name
            shard_meta, shard_raw, file_meta = read_safetensors_raw(src_shard)
            has_target = any((k in delta_map or k in direct_override_keys) for k in shard_meta)
            if not has_target:
                shutil.copyfile(src_shard, dst_shard)
                for k, raw_bytes in shard_raw.items():
                    out_weight_map[k] = shard_name
                    total_bytes += len(raw_bytes)
                    untouched_tensor_count += 1
                    if ".mlp.experts." in k:
                        untouched_expert_tensor_count += 1
                continue

            out_entries: dict[str, tuple[str, Sequence[int], bytes]] = {}
            for k, meta in shard_meta.items():
                raw_bytes = shard_raw[k]
                if k in delta_map:
                    a_key, b_key = delta_map[k]
                    is_unembed = k == "model.llm.unembed.weight"
                    merged_bytes = _merge_dense_pure_python(
                        meta,
                        raw_bytes,
                        adapter_meta[a_key],
                        adapter_raw[a_key],
                        adapter_meta[b_key],
                        adapter_raw[b_key],
                        multiplier,
                        allow_partial_rows=is_unembed,
                    )
                    if is_unembed:
                        lm_head_padded_rows_preserved = int(
                            meta["shape"][0] - adapter_meta[b_key]["shape"][0]
                        )
                    out_entries[k] = (meta["dtype"], meta["shape"], merged_bytes)
                    applied_keys.add(k)
                elif k in override_meta:
                    ov_meta = override_meta[k]
                    ov_bytes = override_raw[k]
                    if list(ov_meta["shape"]) != list(meta["shape"]):
                        raise ValueError(
                            f"Direct override shape mismatch for {k}: got {ov_meta['shape']}, "
                            f"expected {meta['shape']}"
                        )
                    if ov_meta["dtype"] != meta["dtype"]:
                        raise ValueError(
                            f"Direct override dtype mismatch for {k}: got {ov_meta['dtype']!r}, "
                            f"expected {meta['dtype']!r}"
                        )
                    if len(ov_bytes) != len(raw_bytes):
                        raise ValueError(
                            f"Direct override byte length mismatch for {k}: got {len(ov_bytes)}, "
                            f"expected {len(raw_bytes)}"
                        )
                    _validate_override_bytes_finite(k, ov_meta["dtype"], ov_bytes)
                    out_entries[k] = (meta["dtype"], meta["shape"], ov_bytes)
                    applied_direct_keys.add(k)
                else:
                    out_entries[k] = (meta["dtype"], meta["shape"], raw_bytes)
                    untouched_tensor_count += 1
                    if ".mlp.experts." in k:
                        untouched_expert_tensor_count += 1
                out_weight_map[k] = shard_name

            out_meta = dict(file_meta)
            out_meta.setdefault("format", "pt")
            total_bytes += write_safetensors_raw(dst_shard, out_entries, metadata=out_meta)

    missing_targets = set(delta_map.keys()) - applied_keys
    if missing_targets:
        raise ValueError(
            f"CT1 LoRA merge did not find {len(missing_targets)} target weight(s) in {v5_vllm_dir}: "
            f"{sorted(missing_targets)[:5]}"
        )
    missing_expert_targets = set(expert_delta_map.keys()) - applied_expert_keys
    if missing_expert_targets:
        raise ValueError(
            f"CT1 expert LoRA merge did not find {len(missing_expert_targets)} target weight(s) in {v5_vllm_dir}: "
            f"{sorted(missing_expert_targets)[:5]}"
        )
    missing_overrides = direct_override_keys - applied_direct_keys
    if missing_overrides:
        raise ValueError(
            f"Direct override merge did not find {len(missing_overrides)} target weight(s) in {v5_vllm_dir}: "
            f"{sorted(missing_overrides)[:5]}"
        )

    if had_index:
        out_index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": dict(sorted(out_weight_map.items())),
        }
        (output_vllm_dir / "model.safetensors.index.json").write_text(
            json.dumps(out_index, indent=2) + "\n",
            encoding="utf-8",
        )

    copied_files = _copy_auxiliary_files(v5_vllm_dir, output_vllm_dir)
    _update_exported_config_json(
        output_vllm_dir,
        target_num_passes=resolved_passes,
        target_topk=resolved_topk,
    )
    _write_wire_codec_manifest(
        output_vllm_dir,
        wire_codec="ct1",
        prompt_template=resolved_template,
        target_num_passes=resolved_passes,
        target_topk=resolved_topk,
        version=1,
    )

    return {
        "backend": "torch" if use_torch else "pure_python",
        "num_shards": len(shard_files),
        "merged_lora_targets": len(applied_keys) + len(applied_expert_keys),
        "merged_dense_lora_targets": len(applied_keys),
        "merged_expert_lora_targets": len(applied_expert_keys),
        "applied_direct_overrides": len(applied_direct_keys),
        "untouched_tensors": untouched_tensor_count,
        "untouched_expert_tensors": untouched_expert_tensor_count,
        "lm_head_padded_rows_preserved": lm_head_padded_rows_preserved,
        "total_tensor_bytes": total_bytes,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_multiplier": multiplier,
        "target_num_passes": resolved_passes,
        "target_topk": resolved_topk,
        "prompt_template": resolved_template,
        "mtp_target_layer_ids": list(MTP_TARGET_LAYER_IDS_BY_PASSES[resolved_passes]),
        "copied_auxiliary_files": copied_files,
        "wire_codec": detect_model_wire_codec(output_vllm_dir),
    }


def ensure_peft_installed(pinned_version: str = "0.22.0") -> None:
    """Install peft with --no-deps if missing, never touching torch, vllm, or transformers."""
    if importlib.util.find_spec("peft") is not None:
        return
    logger.info("peft not found; installing peft==%s with --no-deps", pinned_version)
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"peft=={pinned_version}"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        logger.warning("Pinned peft==%s install failed (%s); retrying unpinned --no-deps", pinned_version, proc.stderr.strip())
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft"],
            check=True,
        )


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _make_length_bucketed_batches(
    examples: Sequence[dict[str, list[int]]],
    *,
    micro_batch_size: int,
    rng: random.Random,
    mega_bucket_mult: int = 32,
) -> list[list[dict[str, list[int]]]]:
    indices = list(range(len(examples)))
    rng.shuffle(indices)
    mega_size = max(micro_batch_size, micro_batch_size * mega_bucket_mult)
    batches: list[list[dict[str, list[int]]]] = []
    for start in range(0, len(indices), mega_size):
        chunk = indices[start : start + mega_size]
        chunk.sort(key=lambda idx: len(examples[idx]["input_ids"]))
        for b_start in range(0, len(chunk), micro_batch_size):
            batches.append([examples[i] for i in chunk[b_start : b_start + micro_batch_size]])
    rng.shuffle(batches)
    return batches


def _evaluate_ct1_validation(
    model: Any,
    val_examples: Sequence[dict[str, list[int]]],
    *,
    micro_batch_size: int,
    device: Any,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    if not val_examples:
        return {"val_loss": 0.0, "val_token_acc": 0.0, "val_seq_exact": 0.0, "val_tokens": 0}

    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    total_correct_tokens = 0
    total_seqs = 0
    exact_seqs = 0

    ordered = sorted(val_examples, key=lambda ex: len(ex["input_ids"]))
    with torch.no_grad():
        for start in range(0, len(ordered), micro_batch_size):
            batch_ex = ordered[start : start + micro_batch_size]
            batch = collate_ct1_batch(batch_ex)
            input_ids = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
            attention_mask = torch.tensor(batch["attention_mask"], dtype=torch.long, device=device)
            labels = torch.tensor(batch["labels"], dtype=torch.long, device=device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            shift_logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            mask = shift_labels != -100
            n_toks = int(mask.sum().item())
            if n_toks == 0:
                continue

            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_loss_sum += float(loss_sum.item())
            total_tokens += n_toks

            preds = shift_logits.argmax(dim=-1)
            correct = (preds == shift_labels) & mask
            total_correct_tokens += int(correct.sum().item())

            for row_idx in range(shift_labels.shape[0]):
                row_mask = mask[row_idx]
                if bool(row_mask.any().item()):
                    total_seqs += 1
                    if bool(torch.equal(preds[row_idx][row_mask], shift_labels[row_idx][row_mask])):
                        exact_seqs += 1

    model.train()
    return {
        "val_loss": (total_loss_sum / total_tokens) if total_tokens else 0.0,
        "val_token_acc": (total_correct_tokens / total_tokens) if total_tokens else 0.0,
        "val_seq_exact": (exact_seqs / total_seqs) if total_seqs else 0.0,
        "val_tokens": total_tokens,
    }


def resolve_gradient_checkpointing_mode(
    mode: str,
    *,
    target_num_passes: int,
    max_seq_len: int,
    micro_batch_size: int,
    gpu_memory_bytes: int | None,
) -> bool:
    """Resolve gradient checkpointing mode ('auto' disables on >=120 GiB GPU for 1-pass runs)."""
    norm = str(mode).strip().lower()
    if norm == "true":
        return True
    if norm == "false":
        return False
    if norm != "auto":
        raise ValueError(f"Unsupported gradient_checkpointing mode {mode!r}; expected 'auto', 'true', or 'false'")
    min_h200_bytes = 120 * (1024**3)
    if (
        int(target_num_passes) == 1
        and int(max_seq_len) <= 1280
        and int(micro_batch_size) <= 8
        and gpu_memory_bytes is not None
        and int(gpu_memory_bytes) >= min_h200_bytes
    ):
        return False
    return True


def configure_hf_config_for_ct1_distill(
    hf_config: Any,
    *,
    target_num_passes: int,
    target_topk: int,
) -> None:
    """Mutate HF Inkling2LoopConfig.text_config in-place for target_num_passes and target_topk."""
    if int(target_num_passes) not in VALID_TARGET_NUM_PASSES:
        raise ValueError(
            f"Unsupported target_num_passes={target_num_passes}; expected one of {VALID_TARGET_NUM_PASSES}"
        )
    if int(target_topk) not in VALID_TARGET_TOPK:
        raise ValueError(f"Unsupported target_topk={target_topk}; expected one of {VALID_TARGET_TOPK}")

    text_cfg = getattr(hf_config, "text_config", hf_config)
    text_cfg.num_experts_per_tok = int(target_topk)
    if hasattr(text_cfg, "top_k") and getattr(text_cfg, "top_k", None) is not None:
        text_cfg.top_k = int(target_topk)

    raw_loop = getattr(text_cfg, "loop_config", None)
    if isinstance(raw_loop, Mapping):
        loop_cfg = dict(raw_loop)
        loop_cfg["num_passes"] = int(target_num_passes)
        if int(target_num_passes) < 3:
            loop_cfg["is_varloop"] = True
        text_cfg.loop_config = loop_cfg
    elif raw_loop is not None:
        if hasattr(raw_loop, "num_passes"):
            raw_loop.num_passes = int(target_num_passes)
        if int(target_num_passes) < 3 and hasattr(raw_loop, "is_varloop"):
            raw_loop.is_varloop = True

    if hasattr(text_cfg, "loop_num_passes") and getattr(text_cfg, "loop_num_passes", None) is not None:
        text_cfg.loop_num_passes = int(target_num_passes)


def _eval_conv1d_parity(
    fast_fn: Any,
    orig_fn: Any,
    sig: inspect.Signature,
    *,
    device: Any,
    dtype: Any,
    scale: float,
    use_bias: bool,
    activation: str | None,
    seed: int,
) -> float:
    import torch

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    has_bias_param = "bias" in params or has_var_kw
    has_act_param = "activation" in params or has_var_kw

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x_base = (torch.randn((2, 16, 24), generator=gen, dtype=torch.float32) * scale).to(
        device=device, dtype=dtype
    )
    w_base = (torch.randn((16, 4), generator=gen, dtype=torch.float32) * scale).to(
        device=device, dtype=dtype
    )
    b_base = (
        (torch.randn((16,), generator=gen, dtype=torch.float32) * scale).to(device=device, dtype=dtype)
        if (use_bias and has_bias_param)
        else None
    )
    grad_out = (torch.randn((2, 16, 24), generator=gen, dtype=torch.float32) * scale).to(
        device=device, dtype=dtype
    )

    def _call_pair(fn: Any, x_t: Any, w_t: Any, b_t: Any) -> Any:
        kw: dict[str, Any] = {}
        if has_bias_param:
            kw["bias"] = b_t
        if has_act_param:
            kw["activation"] = activation
        return fn(x_t, w_t, **kw)

    x_o = x_base.detach().clone().requires_grad_(True)
    w_o = w_base.detach().clone().requires_grad_(True)
    b_o = b_base.detach().clone().requires_grad_(True) if b_base is not None else None
    y_o = _call_pair(orig_fn, x_o, w_o, b_o)
    if isinstance(y_o, tuple):
        y_o = y_o[0]
    y_o.backward(grad_out)

    x_f = x_base.detach().clone().requires_grad_(True)
    w_f = w_base.detach().clone().requires_grad_(True)
    b_f = b_base.detach().clone().requires_grad_(True) if b_base is not None else None
    y_f = _call_pair(fast_fn, x_f, w_f, b_f)
    if isinstance(y_f, tuple):
        y_f = y_f[0]
    y_f.backward(grad_out)

    errs = [
        float((y_f.detach().float() - y_o.detach().float()).abs().max().item()),
        float((x_f.grad.detach().float() - x_o.grad.detach().float()).abs().max().item()),
        float((w_f.grad.detach().float() - w_o.grad.detach().float()).abs().max().item()),
    ]
    if b_o is not None and b_f is not None and b_o.grad is not None and b_f.grad is not None:
        errs.append(float((b_f.grad.detach().float() - b_o.grad.detach().float()).abs().max().item()))
    return max(errs)


def install_fast_causal_conv1d_patch(
    target_modules: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Replace slow reference Python causal_conv1d_fn with verified vectorized F.conv1d depthwise conv."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if target_modules is None:
        modules_to_scan = [
            mod
            for name, mod in list(sys.modules.items())
            if name.startswith("transformers.models.inkling2") and mod is not None
        ]
    else:
        modules_to_scan = list(target_modules)

    patched_modules: list[str] = []
    skipped_modules: list[str] = []
    failed_modules: list[str] = []
    parity_results: dict[str, dict[str, Any]] = {}

    for mod in modules_to_scan:
        mod_name = getattr(mod, "__name__", repr(mod))
        orig_fn = getattr(mod, "causal_conv1d_fn", None)
        if not callable(orig_fn):
            continue
        if getattr(orig_fn, "_ct1_fast_patched", False):
            skipped_modules.append(f"{mod_name}:already_patched")
            continue
        if getattr(orig_fn, "__module__", "").startswith("causal_conv1d"):
            skipped_modules.append(f"{mod_name}:native_cuda_extension")
            continue

        sig = inspect.signature(orig_fn)
        param_names = list(sig.parameters.keys())
        x_name = "x" if "x" in sig.parameters else (param_names[0] if len(param_names) >= 1 else "x")
        w_name = "weight" if "weight" in sig.parameters else (param_names[1] if len(param_names) >= 2 else "weight")
        core_names = {x_name, w_name, "bias", "activation"}

        def _build_fast(orig_callable: Any, signature: inspect.Signature, *, compute_in_fp32: bool) -> Any:
            def _fast_causal_conv1d_fn(*args: Any, **kwargs: Any) -> Any:
                try:
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                except TypeError:
                    return orig_callable(*args, **kwargs)

                flat_args: dict[str, Any] = {}
                for k, v in bound.arguments.items():
                    p = signature.parameters.get(k)
                    if p is not None and p.kind == inspect.Parameter.VAR_KEYWORD and isinstance(v, Mapping):
                        flat_args.update(v)
                    else:
                        flat_args[k] = v

                for extra_k, extra_v in flat_args.items():
                    if extra_k in core_names:
                        continue
                    if extra_v is not None and extra_v is not False:
                        return orig_callable(*args, **kwargs)

                x_val = flat_args.get(x_name)
                w_val = flat_args.get(w_name)
                bias_val = flat_args.get("bias")
                act_val = flat_args.get("activation")

                if (
                    not isinstance(x_val, torch.Tensor)
                    or not isinstance(w_val, torch.Tensor)
                    or x_val.ndim != 3
                    or w_val.ndim not in (2, 3)
                    or act_val not in (None, "silu", "swish")
                ):
                    return orig_callable(*args, **kwargs)

                _, d_dim, seq_len = x_val.shape
                w_3d = w_val.unsqueeze(1) if w_val.ndim == 2 else w_val
                if w_3d.shape[0] != d_dim or w_3d.shape[1] != 1:
                    return orig_callable(*args, **kwargs)

                k_size = int(w_3d.shape[-1])
                in_dtype = x_val.dtype
                if compute_in_fp32 and in_dtype != torch.float32:
                    x_c = x_val.float()
                    w_c = w_3d.float()
                    b_c = bias_val.float() if isinstance(bias_val, torch.Tensor) else None
                    out = F.conv1d(x_c, w_c, bias=b_c, padding=k_size - 1, groups=d_dim)[..., :seq_len]
                    if act_val in ("silu", "swish"):
                        out = F.silu(out)
                    return out.to(in_dtype)

                w_c = w_3d.to(dtype=in_dtype)
                b_c = bias_val.to(dtype=in_dtype) if isinstance(bias_val, torch.Tensor) else None
                out = F.conv1d(x_val, w_c, bias=b_c, padding=k_size - 1, groups=d_dim)[..., :seq_len]
                if act_val in ("silu", "swish"):
                    out = F.silu(out)
                return out

            _fast_causal_conv1d_fn._ct1_fast_patched = True  # type: ignore[attr-defined]
            _fast_causal_conv1d_fn._orig_causal_conv1d_fn = orig_callable  # type: ignore[attr-defined]
            return _fast_causal_conv1d_fn

        def _test_candidate(cand_fn: Any) -> tuple[bool, float, float]:
            fp32_cases = [
                (False, None, 101),
                (True, "silu", 102),
            ]
            fp32_errs: list[float] = []
            for use_b, act, s in fp32_cases:
                fp32_errs.append(
                    _eval_conv1d_parity(
                        cand_fn,
                        orig_fn,
                        sig,
                        device=device,
                        dtype=torch.float32,
                        scale=1.0,
                        use_bias=use_b,
                        activation=act,
                        seed=s,
                    )
                )
            # Also verify "swish" when orig_fn supports it.
            try:
                fp32_errs.append(
                    _eval_conv1d_parity(
                        cand_fn,
                        orig_fn,
                        sig,
                        device=device,
                        dtype=torch.float32,
                        scale=1.0,
                        use_bias=True,
                        activation="swish",
                        seed=103,
                    )
                )
            except (ValueError, NotImplementedError):
                pass

            bf16_errs: list[float] = []
            for use_b, act, s in ((False, None, 201), (True, "silu", 202)):
                bf16_errs.append(
                    _eval_conv1d_parity(
                        cand_fn,
                        orig_fn,
                        sig,
                        device=device,
                        dtype=torch.bfloat16,
                        scale=0.05,
                        use_bias=use_b,
                        activation=act,
                        seed=s,
                    )
                )

            max_fp32 = max(fp32_errs)
            max_bf16 = max(bf16_errs)
            return (max_fp32 < 1e-5 and max_bf16 < 1e-4), max_fp32, max_bf16

        chosen_fn = None
        chosen_mode = None
        best_fp32 = float("inf")
        best_bf16 = float("inf")

        for mode_name, use_fp32_acc in (("native_dtype", False), ("fp32_accum", True)):
            cand = _build_fast(orig_fn, sig, compute_in_fp32=use_fp32_acc)
            try:
                ok, fp32_err, bf16_err = _test_candidate(cand)
            except Exception as exc:
                logger.warning(
                    "Fast causal_conv1d_fn parity probe (%s) raised on %s: %s",
                    mode_name,
                    mod_name,
                    exc,
                )
                continue
            if ok:
                chosen_fn = cand
                chosen_mode = mode_name
                best_fp32 = fp32_err
                best_bf16 = bf16_err
                break
            if bf16_err < best_bf16:
                best_fp32 = fp32_err
                best_bf16 = bf16_err

        if chosen_fn is not None:
            setattr(mod, "causal_conv1d_fn", chosen_fn)
            patched_modules.append(mod_name)
            parity_results[mod_name] = {
                "installed": True,
                "mode": chosen_mode,
                "fp32_max_abs_err": best_fp32,
                "bf16_max_abs_err": best_bf16,
            }
            logger.info(
                "Installed fast F.conv1d causal_conv1d_fn patch on %s (mode=%s, fp32_err=%.2e, bf16_err=%.2e)",
                mod_name,
                chosen_mode,
                best_fp32,
                best_bf16,
            )
        else:
            failed_modules.append(mod_name)
            parity_results[mod_name] = {
                "installed": False,
                "mode": None,
                "fp32_max_abs_err": best_fp32,
                "bf16_max_abs_err": best_bf16,
            }
            logger.warning(
                "Refusing causal_conv1d_fn patch on %s: parity check failed (fp32_err=%.2e, bf16_err=%.2e)",
                mod_name,
                best_fp32,
                best_bf16,
            )

    return {
        "patched_modules": patched_modules,
        "skipped_modules": skipped_modules,
        "failed_modules": failed_modules,
        "parity_results": parity_results,
    }


def match_direct_vllm_key(vllm_key: str) -> tuple[str, int | None, str] | None:
    """Classify allowed non-expert direct-tunable router/norm vLLM checkpoint keys."""
    if ".mlp.experts." in vllm_key or ".visual." in vllm_key:
        return None
    gate_m = _DIRECT_GATE_KEY_RE.match(vllm_key)
    if gate_m is not None:
        return f"gate_{gate_m.group(2)}", int(gate_m.group(1)), gate_m.group(2)
    norm_m = _DIRECT_LAYER_NORM_KEY_RE.match(vllm_key)
    if norm_m is not None:
        return norm_m.group(2), int(norm_m.group(1)), "weight"
    if vllm_key == _DIRECT_FINAL_NORM_KEY:
        return "final_norm", None, "weight"
    return None


def _candidate_hf_suffixes_for_direct_vllm_key(
    kind: str,
    layer_idx: int | None,
) -> tuple[str, ...]:
    if kind == "gate_weight" and layer_idx is not None:
        return (
            f"layers.{layer_idx}.mlp.gate.weight",
            f"layers.{layer_idx}.mlp.router.weight",
            f"layers.{layer_idx}.mlp.router.gate.weight",
        )
    if kind == "gate_bias" and layer_idx is not None:
        return (
            f"layers.{layer_idx}.mlp.gate.bias",
            f"layers.{layer_idx}.mlp.gate.e_score_correction_bias",
            f"layers.{layer_idx}.mlp.router.bias",
            f"layers.{layer_idx}.mlp.router.e_score_correction_bias",
            f"layers.{layer_idx}.mlp.router.gate.bias",
            f"layers.{layer_idx}.mlp.router.gate.e_score_correction_bias",
            f"layers.{layer_idx}.mlp.e_score_correction_bias",
        )
    if kind == "attn_norm" and layer_idx is not None:
        return (
            f"layers.{layer_idx}.attn_norm.weight",
            f"layers.{layer_idx}.input_layernorm.weight",
            f"layers.{layer_idx}.pre_attention_layernorm.weight",
        )
    if kind == "mlp_norm" and layer_idx is not None:
        return (
            f"layers.{layer_idx}.mlp_norm.weight",
            f"layers.{layer_idx}.post_attention_layernorm.weight",
            f"layers.{layer_idx}.pre_mlp_layernorm.weight",
        )
    if kind == "final_norm":
        return (
            "language_model.norm.weight",
            "language_model.final_norm.weight",
            "model.norm.weight",
            "norm.weight",
        )
    return ()


def _collect_direct_vllm_candidates(
    v5_vllm_dir: Path,
) -> tuple[dict[str, list[tuple[str, str, int | None]]], int]:
    from safetensors import safe_open

    shard_files, keys_by_shard, had_index = _discover_vllm_shards(v5_vllm_dir)
    candidate_by_shard: dict[str, list[tuple[str, str, int | None]]] = {}
    total_candidates = 0
    if had_index:
        for shard_name, keys in keys_by_shard.items():
            for k in sorted(keys):
                matched = match_direct_vllm_key(k)
                if matched is not None:
                    kind, layer_idx, _ = matched
                    candidate_by_shard.setdefault(shard_name, []).append((k, kind, layer_idx))
                    total_candidates += 1
    else:
        for shard_name in shard_files:
            with safe_open(v5_vllm_dir / shard_name, framework="pt", device="cpu") as sf:
                for k in sorted(sf.keys()):
                    matched = match_direct_vllm_key(k)
                    if matched is not None:
                        kind, layer_idx, _ = matched
                        candidate_by_shard.setdefault(shard_name, []).append((k, kind, layer_idx))
                        total_candidates += 1
    return candidate_by_shard, total_candidates


def _find_hf_tensor_by_name_and_shape(
    named_targets: Sequence[tuple[str, Any, bool]],
    *,
    kind: str,
    layer_idx: int | None,
    vllm_shape: tuple[int, ...],
) -> tuple[str, Any, bool] | None:
    suffixes = _candidate_hf_suffixes_for_direct_vllm_key(kind, layer_idx)
    for suffix in suffixes:
        for name, tensor, is_buf in named_targets:
            if ".visual." in name or ".mlp.experts" in name or ".lora_" in name:
                continue
            if kind == "final_norm" and (".layers." in name or name.startswith("layers.")):
                continue
            if (name == suffix or name.endswith("." + suffix)) and tuple(tensor.shape) == vllm_shape:
                return name, tensor, is_buf

    matches: list[tuple[str, Any, bool]] = []
    for name, tensor, is_buf in named_targets:
        if ".visual." in name or ".mlp.experts" in name or ".lora_" in name:
            continue
        if tuple(tensor.shape) != vllm_shape:
            continue
        if layer_idx is not None:
            layer_marker = f".layers.{layer_idx}."
            if layer_marker not in name and not name.startswith(f"layers.{layer_idx}."):
                continue
            if kind == "gate_bias" and not (
                "e_score_correction_bias" in name or ("bias" in name and ("gate" in name or "router" in name))
            ):
                continue
            if kind == "gate_weight" and not ("weight" in name and ("gate" in name or "router" in name)):
                continue
            if kind == "attn_norm" and not any(
                tok in name for tok in ("attn_norm", "input_layernorm", "pre_attention_layernorm")
            ):
                continue
            if kind == "mlp_norm" and not any(
                tok in name for tok in ("mlp_norm", "post_attention_layernorm", "pre_mlp_layernorm")
            ):
                continue
        else:
            if ".layers." in name or name.startswith("layers.") or "embed" in name or "norm" not in name:
                continue
        matches.append((name, tensor, is_buf))

    if len(matches) == 1:
        return matches[0]
    return None


def sync_vllm_router_and_norm_state(
    model: Any,
    v5_vllm_dir: Path,
) -> dict[str, Any]:
    """Copy exact router biases/weights and RMSNorm weights from vLLM shards into HF params & buffers."""
    import torch
    from safetensors import safe_open

    candidate_by_shard, total_candidates = _collect_direct_vllm_candidates(v5_vllm_dir)
    named_targets: list[tuple[str, Any, bool]] = [
        (name, param, False) for name, param in dict(model.named_parameters()).items()
    ] + [
        (name, buf, True) for name, buf in dict(model.named_buffers()).items()
    ]

    used_target_ids: set[int] = set()
    synced_vllm_keys: list[str] = []
    synced_params_count = 0
    synced_buffers_count = 0
    differed_vllm_keys: list[str] = []
    unmatched_keys: list[str] = []
    max_abs_diff_before_sync = 0.0

    for shard_name in sorted(candidate_by_shard):
        with safe_open(v5_vllm_dir / shard_name, framework="pt", device="cpu") as sf:
            for vllm_key, kind, layer_idx in candidate_by_shard[shard_name]:
                vllm_tensor = sf.get_tensor(vllm_key)
                found = _find_hf_tensor_by_name_and_shape(
                    named_targets,
                    kind=kind,
                    layer_idx=layer_idx,
                    vllm_shape=tuple(int(d) for d in vllm_tensor.shape),
                )
                if found is None:
                    unmatched_keys.append(vllm_key)
                    continue
                _, target, is_buf = found
                if id(target) in used_target_ids:
                    unmatched_keys.append(vllm_key)
                    continue
                used_target_ids.add(id(target))

                src_cast = vllm_tensor.to(device=target.device, dtype=target.dtype)
                if not bool(torch.equal(target.detach(), src_cast)):
                    differed_vllm_keys.append(vllm_key)
                    diff_val = (
                        float((target.detach().float() - src_cast.float()).abs().max().item())
                        if target.numel()
                        else 0.0
                    )
                    max_abs_diff_before_sync = max(max_abs_diff_before_sync, diff_val)

                with torch.no_grad():
                    target.copy_(src_cast)

                synced_vllm_keys.append(vllm_key)
                if is_buf:
                    synced_buffers_count += 1
                else:
                    synced_params_count += 1

    return {
        "candidate_count": total_candidates,
        "synced_count": len(synced_vllm_keys),
        "synced_params_count": synced_params_count,
        "synced_buffers_count": synced_buffers_count,
        "differed_before_sync_count": len(differed_vllm_keys),
        "differed_vllm_keys": differed_vllm_keys[:10],
        "max_abs_diff_before_sync": max_abs_diff_before_sync,
        "unmatched_count": len(unmatched_keys),
        "unmatched_keys": unmatched_keys[:10],
        "synced_vllm_keys": synced_vllm_keys,
    }


def _find_bitwise_matching_hf_param(
    named_params: Sequence[tuple[str, Any]],
    *,
    kind: str,
    layer_idx: int | None,
    vllm_tensor: Any,
) -> tuple[str, Any] | None:
    import torch

    vllm_cpu = vllm_tensor.detach().cpu()
    vllm_shape = tuple(vllm_cpu.shape)
    vllm_dtype = vllm_cpu.dtype

    def _is_bitwise_equal(param: Any) -> bool:
        if tuple(param.shape) != vllm_shape:
            return False
        param_cpu = param.detach().cpu()
        if param_cpu.dtype == vllm_dtype:
            return bool(torch.equal(param_cpu, vllm_cpu))
        # Compare in the narrower dtype when HF loads an FP32 vLLM tensor as BF16.
        cmp_dtype = param_cpu.dtype if param_cpu.element_size() <= vllm_cpu.element_size() else vllm_dtype
        return bool(torch.equal(param_cpu.to(cmp_dtype), vllm_cpu.to(cmp_dtype)))

    # 1. Exact prioritized HF suffix match first.
    suffixes = _candidate_hf_suffixes_for_direct_vllm_key(kind, layer_idx)
    for suffix in suffixes:
        for name, param in named_params:
            if ".visual." in name or ".mlp.experts" in name or ".lora_" in name:
                continue
            if kind == "final_norm" and (".layers." in name or name.startswith("layers.")):
                continue
            if name == suffix or name.endswith("." + suffix):
                if _is_bitwise_equal(param):
                    return name, param

    # 2. Unique semantic fallback within the exact layer (or final language_model norm).
    matches: list[tuple[str, Any]] = []
    for name, param in named_params:
        if ".visual." in name or ".mlp.experts" in name or ".lora_" in name:
            continue
        if tuple(param.shape) != vllm_shape:
            continue
        if layer_idx is not None:
            layer_marker = f".layers.{layer_idx}."
            if layer_marker not in name and not name.startswith(f"layers.{layer_idx}."):
                continue
            if kind.startswith("gate_") and (
                "gate" not in name and "router" not in name and "e_score_correction_bias" not in name
            ):
                continue
            if kind == "attn_norm" and "norm" not in name:
                continue
            if kind == "mlp_norm" and "norm" not in name:
                continue
        else:
            if ".layers." in name or name.startswith("layers.") or "embed" in name or "norm" not in name:
                continue
        if _is_bitwise_equal(param):
            matches.append((name, param))

    if len(matches) == 1:
        return matches[0]
    return None


def discover_and_unfreeze_direct_vllm_params(
    model: Any,
    v5_vllm_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bitwise-verify and unfreeze MoE routers (mlp.gate) & RMSNorms against v5 vLLM shards."""
    from safetensors import safe_open

    candidate_by_shard, total_candidates = _collect_direct_vllm_candidates(v5_vllm_dir)
    named_params = list(model.named_parameters())
    named_buffers = list(model.named_buffers())

    matched_entries: list[dict[str, Any]] = []
    matched_frozen_buffers: list[str] = []
    used_param_ids: set[int] = set()
    unmatched_keys: list[str] = []

    for shard_name in sorted(candidate_by_shard):
        with safe_open(v5_vllm_dir / shard_name, framework="pt", device="cpu") as sf:
            for vllm_key, kind, layer_idx in candidate_by_shard[shard_name]:
                vllm_tensor = sf.get_tensor(vllm_key)
                found = _find_bitwise_matching_hf_param(
                    named_params,
                    kind=kind,
                    layer_idx=layer_idx,
                    vllm_tensor=vllm_tensor,
                )
                if found is None:
                    # Keep synced non-parameter buffers (e.g. e_score_correction_bias) fixed to vLLM state.
                    buf_found = _find_bitwise_matching_hf_param(
                        named_buffers,
                        kind=kind,
                        layer_idx=layer_idx,
                        vllm_tensor=vllm_tensor,
                    )
                    if buf_found is not None:
                        matched_frozen_buffers.append(vllm_key)
                    else:
                        unmatched_keys.append(vllm_key)
                    continue
                hf_name, param = found
                if id(param) in used_param_ids:
                    unmatched_keys.append(vllm_key)
                    continue
                used_param_ids.add(id(param))
                param.requires_grad = True
                matched_entries.append(
                    {
                        "vllm_key": vllm_key,
                        "hf_name": hf_name,
                        "param": param,
                        "vllm_dtype": vllm_tensor.dtype,
                        "kind": kind,
                    }
                )

    summary = {
        "candidate_count": total_candidates,
        "matched_and_unfrozen_count": len(matched_entries),
        "matched_frozen_buffers_count": len(matched_frozen_buffers),
        "matched_frozen_buffer_vllm_keys": matched_frozen_buffers,
        "unmatched_count": len(unmatched_keys),
        "unmatched_keys": unmatched_keys[:10],
        "matched_vllm_keys": [e["vllm_key"] for e in matched_entries],
    }
    return matched_entries, summary


def apply_direct_vllm_overrides_to_hf_model(
    model: Any,
    v5_vllm_dir: Path,
    overrides_path: Path,
) -> int:
    """Apply saved direct_vllm_overrides.safetensors onto a merged HF model after bitwise base check."""
    import torch
    from safetensors import safe_open

    if not overrides_path.is_file():
        return 0
    matched_entries, _ = discover_and_unfreeze_direct_vllm_params(model, v5_vllm_dir)
    by_vllm_key = {e["vllm_key"]: e["param"] for e in matched_entries}
    applied = 0
    with safe_open(overrides_path, framework="pt", device="cpu") as ovf:
        for vllm_key in ovf.keys():
            param = by_vllm_key.get(vllm_key)
            if param is None:
                continue
            ov_tensor = ovf.get_tensor(vllm_key)
            if tuple(ov_tensor.shape) != tuple(param.shape):
                continue
            with torch.no_grad():
                param.copy_(ov_tensor.to(device=param.device, dtype=param.dtype))
            applied += 1
    for e in matched_entries:
        e["param"].requires_grad = False
    return applied


def build_homogeneous_dtype_adamw_param_groups(
    param_specs: Sequence[tuple[Any, float, float]],
) -> list[dict[str, Any]]:
    """Group parameters by (param.dtype, lr, weight_decay) so AdamW(fused=True) never mixes dtypes."""
    grouped: dict[tuple[Any, float, float], list[Any]] = {}
    for param, lr_val, wd_val in param_specs:
        key = (param.dtype, float(lr_val), float(wd_val))
        grouped.setdefault(key, []).append(param)

    param_groups: list[dict[str, Any]] = []
    for (dtype, lr_val, wd_val), params in grouped.items():
        if not params:
            continue
        dtypes_seen = {p.dtype for p in params}
        if len(dtypes_seen) != 1:
            raise AssertionError(f"Mixed dtypes in AdamW param group: {dtypes_seen}")
        param_groups.append(
            {
                "params": params,
                "lr": lr_val,
                "base_lr": lr_val,
                "weight_decay": wd_val,
            }
        )
    return param_groups


def create_adamw_optimizer(
    param_groups: Sequence[Mapping[str, Any]],
    *,
    betas: tuple[float, float] = (0.9, 0.95),
    prefer_fused: bool = True,
) -> tuple[Any, bool]:
    """Build AdamW verifying homogeneous dtype per param group, with clean fallback if fused=True fails."""
    import torch

    normalized_groups: list[dict[str, Any]] = []
    for idx, group in enumerate(param_groups):
        params = list(group["params"])
        if not params:
            continue
        dtypes = {p.dtype for p in params}
        if len(dtypes) != 1:
            raise ValueError(f"Param group {idx} mixes dtypes {dtypes}; AdamW(fused=True) requires homogeneous groups")
        normalized_groups.append(dict(group, params=params))

    if prefer_fused:
        try:
            opt = torch.optim.AdamW(normalized_groups, betas=betas, fused=True)
            return opt, True
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.warning("AdamW(fused=True) unavailable (%s); falling back to fused=False", exc)
    opt = torch.optim.AdamW(normalized_groups, betas=betas, fused=False)
    return opt, False


def _locate_hf_language_model(model: Any) -> Any:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    return inner if inner is not None else model


def _sync_hf_loop_and_topk_attributes(
    model: Any,
    *,
    target_num_passes: int,
    target_topk: int,
) -> tuple[int, int]:
    """Synchronize cached num_passes / top_k attributes across HF submodules if present."""
    synced_passes = 0
    synced_topk = 0
    for mod in model.modules():
        if hasattr(mod, "num_passes") and isinstance(getattr(mod, "num_passes"), int):
            if mod.num_passes != int(target_num_passes):
                mod.num_passes = int(target_num_passes)
                synced_passes += 1
        if hasattr(mod, "loop_num_passes") and isinstance(getattr(mod, "loop_num_passes"), int):
            if mod.loop_num_passes != int(target_num_passes):
                mod.loop_num_passes = int(target_num_passes)
                synced_passes += 1
        loop_cfg = getattr(mod, "loop_config", None)
        if isinstance(loop_cfg, dict) and "num_passes" in loop_cfg:
            if loop_cfg["num_passes"] != int(target_num_passes):
                loop_cfg["num_passes"] = int(target_num_passes)
                if int(target_num_passes) < 3 and "is_varloop" in loop_cfg:
                    loop_cfg["is_varloop"] = True
                synced_passes += 1

        if hasattr(mod, "num_experts_per_tok") and isinstance(getattr(mod, "num_experts_per_tok"), int):
            if mod.num_experts_per_tok != int(target_topk):
                mod.num_experts_per_tok = int(target_topk)
                synced_topk += 1
        if hasattr(mod, "top_k") and isinstance(getattr(mod, "top_k"), int):
            mod_cls = type(mod).__name__.lower()
            if any(tok in mod_cls for tok in ("moe", "router", "gate", "expert", "sparse")):
                if mod.top_k != int(target_topk):
                    mod.top_k = int(target_topk)
                    synced_topk += 1
    return synced_passes, synced_topk


def _verify_layer6_loop_passes(
    model: Any,
    *,
    target_num_passes: int,
    target_topk: int,
    device: Any,
) -> dict[str, Any]:
    import torch

    lm = _locate_hf_language_model(model)
    layers = getattr(lm, "layers", None)
    if layers is None or len(layers) <= 6:
        raise RuntimeError(
            f"Cannot verify target_num_passes={target_num_passes}: language_model.layers[6] not found"
        )

    def _count_calls() -> int:
        calls = 0

        def _hook(_mod: Any, _inp: Any, _out: Any) -> None:
            nonlocal calls
            calls += 1

        handle = layers[6].register_forward_hook(_hook)
        try:
            dummy_ids = torch.ones((1, 8), dtype=torch.long, device=device)
            with torch.no_grad():
                model(input_ids=dummy_ids, use_cache=False)
        finally:
            handle.remove()
        return calls

    synced_passes, synced_topk = _sync_hf_loop_and_topk_attributes(
        model, target_num_passes=target_num_passes, target_topk=target_topk
    )
    layer6_calls = _count_calls()
    if layer6_calls != int(target_num_passes):
        sp2, st2 = _sync_hf_loop_and_topk_attributes(
            model, target_num_passes=target_num_passes, target_topk=target_topk
        )
        synced_passes += sp2
        synced_topk += st2
        layer6_calls = _count_calls()
    if layer6_calls != int(target_num_passes):
        raise RuntimeError(
            f"Loop pass verification failed: language_model.layers[6] executed {layer6_calls} time(s), "
            f"expected target_num_passes={target_num_passes}"
        )
    logger.info(
        "Verified language_model.layers[6] forward calls == %d (synced_passes=%d, synced_topk=%d)",
        layer6_calls,
        synced_passes,
        synced_topk,
    )
    return {
        "layer6_calls": layer6_calls,
        "target_num_passes": int(target_num_passes),
        "target_topk": int(target_topk),
        "synced_pass_attrs": synced_passes,
        "synced_topk_attrs": synced_topk,
    }


def _is_cuda_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError"


def train_ct1_lora(
    *,
    base_hf_dir: Path,
    v5_peft_dir: Path,
    v5_vllm_dir: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    adapter_output_dir: Path,
    target_num_passes: int = 1,
    target_topk: int = 4,
    prompt_template: str = "ct1_b64",
    lora_rank: int = 64,
    lora_alpha: int = 64,
    lr: float = 1.5e-4,
    steps: int = 550,
    micro_batch_size: int = 4,
    grad_accum: int = 4,
    max_seq_len: int = 2048,
    eval_every: int = 150,
    unfreeze_routers_and_norms: bool = True,
    train_expert_lora: bool = True,
    gradient_checkpointing: str = "auto",
    resume_adapter_dir: Path | None = None,
    upsample_multi_funder: int = 1,
    upsample_non_en: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune BF16 merged v5 model for CT1 + target_num_passes + target_topk + optional resume & router/norm unfreezing."""
    if int(target_num_passes) not in VALID_TARGET_NUM_PASSES:
        raise ValueError(
            f"Unsupported target_num_passes={target_num_passes}; expected one of {VALID_TARGET_NUM_PASSES}"
        )
    if int(target_topk) not in VALID_TARGET_TOPK:
        raise ValueError(f"Unsupported target_topk={target_topk}; expected one of {VALID_TARGET_TOPK}")
    if prompt_template not in VALID_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported prompt_template={prompt_template!r}; expected one of {VALID_PROMPT_TEMPLATES}"
        )
    validate_training_steps(steps, resume_adapter_dir)
    if resume_adapter_dir is not None:
        resume_cfg_path = resume_adapter_dir / "adapter_config.json"
        if not resume_cfg_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume adapter: missing adapter_config.json in {resume_adapter_dir}"
            )

    ensure_peft_installed()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForImageTextToText

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    # 1. Exact InklingPromptEncoder tokenization with zero chat-template drift and ct1_b64 / stock_137 parity.
    encoder = InklingPromptEncoder.from_model(
        v5_vllm_dir,
        prefill_mode=AssistantPrefillMode.DIRECT_TEXT,
    )
    raw_train_rows = list(iter_jsonl(train_jsonl)) if train_jsonl.is_file() else []
    train_rows, upsample_stats = upsample_ct1_training_records(
        raw_train_rows,
        upsample_multi_funder=upsample_multi_funder,
        upsample_non_en=upsample_non_en,
        seed=seed,
    )
    if upsample_stats["added_records"] > 0:
        logger.info(
            "Upsampled CT1 train rows: %d -> %d (multi_funder=%d x%d, non_en=%d x%d, both=%d)",
            upsample_stats["input_records"],
            upsample_stats["output_records"],
            upsample_stats["multi_funder_award_records"],
            upsample_stats["upsample_multi_funder"],
            upsample_stats["non_en_records"],
            upsample_stats["upsample_non_en"],
            upsample_stats["both_multi_funder_and_non_en_records"],
        )
    val_rows = list(iter_jsonl(val_jsonl)) if val_jsonl.is_file() else []

    train_examples, train_tok_stats = encode_ct1_training_examples(
        train_rows,
        encoder,
        max_seq_len=max_seq_len,
        prompt_template=prompt_template,
    )
    val_examples, val_tok_stats = encode_ct1_training_examples(
        val_rows,
        encoder,
        max_seq_len=max_seq_len,
        prompt_template=prompt_template,
    )
    if steps > 0 and not train_examples:
        raise ValueError(f"No valid training examples <= {max_seq_len} tokens in {train_jsonl}")

    logger.info(
        "Tokenized CT1 datasets (prompt_template=%s): train=%d (dropped_long=%d), val=%d",
        prompt_template,
        len(train_examples),
        train_tok_stats["dropped_too_long"],
        len(val_examples),
    )

    # 2. Load exact BF16 v5 model with target_num_passes, target_topk, grouped_mm probe, and fast conv1d patch.
    # Explicitly resolve transformers' native Inkling2LoopConfig so a prior vllm import can never hijack AutoConfig.
    hf_config = None
    try:
        from transformers import Inkling2LoopConfig

        hf_config = Inkling2LoopConfig.from_pretrained(str(base_hf_dir))
    except Exception:
        hf_config = AutoConfig.from_pretrained(str(base_hf_dir))

    configure_hf_config_for_ct1_distill(
        hf_config,
        target_num_passes=target_num_passes,
        target_topk=target_topk,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_map = {"": "cuda"} if device.type == "cuda" else None
    gpu_memory_bytes = (
        int(torch.cuda.get_device_properties(device).total_memory)
        if device.type == "cuda"
        else None
    )

    def _load_merged_v5(experts_impl: str) -> tuple[Any, Any]:
        loaded_base = AutoModelForImageTextToText.from_pretrained(
            str(base_hf_dir),
            config=hf_config,
            dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation="eager",
            experts_implementation=experts_impl,
        )
        merged = PeftModel.from_pretrained(
            loaded_base,
            str(v5_peft_dir),
            strict_adapter_check="error",
            device_map=device_map,
        ).merge_and_unload()
        return loaded_base, merged

    experts_implementation_used = "grouped_mm"
    try:
        base, v5_model = _load_merged_v5("grouped_mm")
        logger.info("Loaded Inkling2Loop model with native experts_implementation='grouped_mm'")
    except (ValueError, NotImplementedError, RuntimeError, TypeError) as exc:
        logger.warning(
            "experts_implementation='grouped_mm' rejected (%s); falling back to experts_implementation='eager'",
            exc,
        )
        experts_implementation_used = "eager"
        base, v5_model = _load_merged_v5("eager")

    # Install vectorized F.conv1d patch (only if verified FP32 < 1e-5 & BF16 < 1e-4 parity!).
    conv_patch_report = install_fast_causal_conv1d_patch()

    if hasattr(v5_model.config, "use_cache"):
        v5_model.config.use_cache = False
    text_cfg = getattr(v5_model.config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    # Verify dummy forward + layer6 call count; fallback to eager experts if grouped_mm errors at forward time.
    try:
        loop_verify_report = _verify_layer6_loop_passes(
            v5_model,
            target_num_passes=target_num_passes,
            target_topk=target_topk,
            device=device,
        )
    except (ValueError, NotImplementedError, RuntimeError) as exc:
        if experts_implementation_used == "grouped_mm":
            logger.warning(
                "grouped_mm failed during forward verification (%s); reloading with experts_implementation='eager'",
                exc,
            )
            del v5_model, base
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            experts_implementation_used = "eager"
            base, v5_model = _load_merged_v5("eager")
            if hasattr(v5_model.config, "use_cache"):
                v5_model.config.use_cache = False
            text_cfg = getattr(v5_model.config, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = False
            loop_verify_report = _verify_layer6_loop_passes(
                v5_model,
                target_num_passes=target_num_passes,
                target_topk=target_topk,
                device=device,
            )
        else:
            raise

    # Freeze vision tower; drop model.visual ONLY if a 1-batch text dummy forward succeeds without it.
    visual_deleted = False
    inner_model = getattr(v5_model, "model", None)
    visual = getattr(inner_model, "visual", None)
    if visual is not None:
        for param in visual.parameters():
            param.requires_grad = False
        try:
            inner_model.visual = None
            dummy_ids = torch.ones((1, 8), dtype=torch.long, device=device)
            with torch.no_grad():
                v5_model(input_ids=dummy_ids, use_cache=False)
            del visual
            visual_deleted = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Deleted unused model.visual tower after verifying text-only dummy forward")
        except Exception as exc:
            inner_model.visual = visual
            logger.info("Kept frozen model.visual tower (text forward requires attribute: %s)", exc)

    gc_enabled = (
        False
        if steps == 0
        else resolve_gradient_checkpointing_mode(
            gradient_checkpointing,
            target_num_passes=target_num_passes,
            max_seq_len=max_seq_len,
            micro_batch_size=micro_batch_size,
            gpu_memory_bytes=gpu_memory_bytes,
        )
    )
    if steps > 0 and train_expert_lora and gradient_checkpointing != "false":
        gc_enabled = True
    gc_oom_fallback_triggered = False

    def _enable_grad_checkpointing(target_mod: Any) -> None:
        if hasattr(target_mod, "gradient_checkpointing_enable"):
            target_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(target_mod, "enable_input_require_grads"):
            target_mod.enable_input_require_grads()

    if gc_enabled:
        _enable_grad_checkpointing(v5_model)
    logger.info(
        "Gradient checkpointing mode=%s -> enabled=%s (passes=%d, max_seq_len=%d, micro_batch_size=%d)",
        gradient_checkpointing,
        gc_enabled,
        target_num_passes,
        max_seq_len,
        micro_batch_size,
    )

    # Sync router biases (e.g. e_score_correction_bias buffers), router weights, and RMSNorms
    # from v5_vllm_dir before attaching/resuming LoRA so HF routing matches deployment vLLM shards bitwise.
    router_norm_sync_report = sync_vllm_router_and_norm_state(v5_model, v5_vllm_dir)
    logger.info(
        "Synced vLLM router/norm state before LoRA: %d/%d synced (params=%d, buffers=%d, differed=%d, max_diff=%.3e)",
        router_norm_sync_report["synced_count"],
        router_norm_sync_report["candidate_count"],
        router_norm_sync_report["synced_params_count"],
        router_norm_sync_report["synced_buffers_count"],
        router_norm_sync_report["differed_before_sync_count"],
        router_norm_sync_report["max_abs_diff_before_sync"],
    )

    # 3. Attach fresh CT1 LoRA OR resume existing adapter checkpoint via PeftModel.from_pretrained.
    def _attach_ct1_lora(base_mod: Any, *, include_experts: bool) -> Any:
        cfg_kwargs: dict[str, Any] = {
            "r": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": list(CT1_LORA_TARGET_MODULES),
            "exclude_modules": ".*visual.*",
        }
        if include_experts:
            cfg_kwargs["target_parameters"] = list(CT1_EXPERT_LORA_TARGET_PARAMETERS)
        return get_peft_model(base_mod, LoraConfig(**cfg_kwargs))

    expert_lora_active = False
    expert_lora_fallback_reason: str | None = None
    resumed_lora_report: dict[str, int] | None = None
    effective_lora_rank = int(lora_rank)
    effective_lora_alpha = int(lora_alpha)

    if resume_adapter_dir is not None:
        resume_cfg = json.loads((resume_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        if isinstance(resume_cfg, dict):
            if resume_cfg.get("r") is not None:
                effective_lora_rank = int(resume_cfg["r"])
            if resume_cfg.get("lora_alpha") is not None:
                effective_lora_alpha = int(resume_cfg["lora_alpha"])
        model = PeftModel.from_pretrained(
            v5_model,
            str(resume_adapter_dir),
            is_trainable=(steps > 0),
            strict_adapter_check="error",
            device_map=device_map,
        )
        resumed_lora_report = enforce_resumed_lora_trainable(model, is_trainable=(steps > 0))
        expert_lora_active = resumed_lora_report["expert_lora_tensors"] > 0
        logger.info(
            "Resumed CT1 LoRA adapter from %s (steps=%d, r=%d, alpha=%d, lora_tensors=%d, "
            "expert_lora_tensors=%d, flipped_requires_grad_on=%d)",
            resume_adapter_dir,
            steps,
            effective_lora_rank,
            effective_lora_alpha,
            resumed_lora_report["total_lora_tensors"],
            resumed_lora_report["expert_lora_tensors"],
            resumed_lora_report["flipped_requires_grad_on"],
        )
        if steps > 0 and expert_lora_active:
            model.train()
            dummy_ids = torch.ones((1, 8), dtype=torch.long, device=device)
            dummy_out = model(input_ids=dummy_ids, use_cache=False)
            dummy_loss = dummy_out.logits[:, -1, :4].float().mean()
            dummy_loss.backward()
            has_expert_grad = any(
                p.grad is not None
                for name, p in model.named_parameters()
                if ".mlp.experts" in name and ".lora_" in name
            )
            model.zero_grad(set_to_none=True)
            del dummy_out, dummy_loss, dummy_ids
            if not has_expert_grad:
                raise RuntimeError(
                    "Resumed 3D MoE expert ParamWrapper LoRA produced no gradients on forward+backward sanity check"
                )
            logger.info("Verified resumed 3D MoE expert ParamWrapper LoRA forward+backward gradients")
    elif train_expert_lora:
        model = None
        try:
            model = _attach_ct1_lora(v5_model, include_experts=True)
            model.train()
            dummy_ids = torch.ones((1, 8), dtype=torch.long, device=device)
            dummy_out = model(input_ids=dummy_ids, use_cache=False)
            dummy_loss = dummy_out.logits[:, -1, :4].float().mean()
            dummy_loss.backward()
            model.zero_grad(set_to_none=True)
            del dummy_out, dummy_loss, dummy_ids
            expert_lora_active = True
            logger.info(
                "Verified 3D MoE expert ParamWrapper LoRA forward+backward check (%s)",
                list(CT1_EXPERT_LORA_TARGET_PARAMETERS),
            )
        except Exception as exc:
            expert_lora_fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "3D MoE expert ParamWrapper LoRA failed forward+backward check (%s); "
                "falling back to target_modules-only LoRA",
                expert_lora_fallback_reason,
            )
            if model is not None:
                model.zero_grad(set_to_none=True)
                if hasattr(model, "unload"):
                    v5_model = model.unload()
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = _attach_ct1_lora(v5_model, include_experts=False)
    else:
        model = _attach_ct1_lora(v5_model, include_experts=False)

    trainable_lora_named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    for name, _ in trainable_lora_named:
        if ".visual." in name:
            raise RuntimeError(f"Unexpected trainable LoRA parameter in visual tower: {name}")
        if ".mlp.experts" in name and not (expert_lora_active and ".lora_" in name):
            raise RuntimeError(f"Unexpected trainable parameter in frozen MoE experts: {name}")

    # 4. Bitwise-verified discovery of MoE routers & RMSNorms + optional resumed override loading.
    #    IMPORTANT: discover_and_unfreeze_direct_vllm_params MUST run BEFORE copying resumed overrides
    #    so bitwise base verification against v5_vllm_dir matches all router/norm tensors accurately!
    prev_ov_path = (
        (resume_adapter_dir / DIRECT_VLLM_OVERRIDES_FILENAME)
        if resume_adapter_dir is not None
        else None
    )
    has_prev_ov = bool(prev_ov_path is not None and prev_ov_path.is_file())
    resumed_direct_overrides_applied = 0
    direct_entries: list[dict[str, Any]] = []
    direct_unfreeze_summary: dict[str, Any] = {
        "enabled": bool(unfreeze_routers_and_norms),
        "candidate_count": 0,
        "matched_and_unfrozen_count": 0,
        "matched_frozen_buffers_count": 0,
        "unmatched_count": 0,
        "matched_vllm_keys": [],
    }
    if unfreeze_routers_and_norms or has_prev_ov:
        direct_entries, raw_direct_summary = discover_and_unfreeze_direct_vllm_params(model, v5_vllm_dir)
        direct_unfreeze_summary = {"enabled": bool(unfreeze_routers_and_norms and steps > 0), **raw_direct_summary}
        logger.info(
            "Bitwise-verified direct router/norm discovery: %d/%d matched (%d synced frozen buffers)",
            raw_direct_summary["matched_and_unfrozen_count"],
            raw_direct_summary["candidate_count"],
            raw_direct_summary["matched_frozen_buffers_count"],
        )
        if has_prev_ov:
            assert prev_ov_path is not None
            by_vllm_key = {e["vllm_key"]: e["param"] for e in direct_entries}
            applied_keys_ov: set[str] = set()
            with safe_open(prev_ov_path, framework="pt", device="cpu") as ovf:
                ov_keys = list(ovf.keys())
                for vllm_key in ov_keys:
                    param = by_vllm_key.get(vllm_key)
                    if param is None:
                        continue
                    ov_tensor = ovf.get_tensor(vllm_key)
                    if tuple(ov_tensor.shape) != tuple(param.shape):
                        raise ValueError(
                            f"Resumed direct override shape mismatch for {vllm_key}: "
                            f"got {tuple(ov_tensor.shape)}, expected {tuple(param.shape)}"
                        )
                    with torch.no_grad():
                        param.copy_(ov_tensor.to(device=param.device, dtype=param.dtype))
                    applied_keys_ov.add(vllm_key)
                missing_ov = set(ov_keys) - applied_keys_ov
                if missing_ov:
                    raise ValueError(
                        f"Resumed {DIRECT_VLLM_OVERRIDES_FILENAME} had {len(missing_ov)} unmatched key(s): "
                        f"{sorted(missing_ov)[:5]}"
                    )
            resumed_direct_overrides_applied = len(applied_keys_ov)
            logger.info(
                "Applied %d resumed router/norm overrides from %s",
                resumed_direct_overrides_applied,
                prev_ov_path,
            )
        if steps == 0 or not unfreeze_routers_and_norms:
            for entry in direct_entries:
                entry["param"].requires_grad = False
            if not has_prev_ov and not unfreeze_routers_and_norms:
                direct_entries = []

    trainable_direct_named = [(e["hf_name"], e["param"]) for e in direct_entries if e["param"].requires_grad]
    trainable_named = list(trainable_lora_named) + list(trainable_direct_named)
    for name, _ in trainable_direct_named:
        if ".mlp.experts" in name or ".visual." in name:
            raise RuntimeError(f"Unexpected direct trainable parameter in forbidden module: {name}")
    for name, _ in trainable_named:
        if ".visual." in name:
            raise RuntimeError(f"Unexpected trainable parameter in visual tower: {name}")
        if ".mlp.experts" in name and not (expert_lora_active and ".lora_" in name):
            raise RuntimeError(f"Unexpected trainable parameter in forbidden module: {name}")

    trainable_params = [p for _, p in trainable_named]
    n_expert_lora_elems = sum(p.numel() for name, p in trainable_lora_named if ".mlp.experts" in name)
    n_lora_elems = sum(p.numel() for _, p in trainable_lora_named)
    n_direct_elems = sum(p.numel() for _, p in trainable_direct_named)
    n_trainable_elems = n_lora_elems + n_direct_elems
    logger.info(
        "Trainable params: total=%d (LoRA=%d [expert_lora=%d] across %d tensors, direct router/norm=%d across %d tensors)",
        n_trainable_elems,
        n_lora_elems,
        n_expert_lora_elems,
        len(trainable_lora_named),
        n_direct_elems,
        len(trainable_direct_named),
    )

    # 5. Build homogeneous-dtype AdamW param groups and run step loop (skipped cleanly when steps == 0).
    direct_lr = lr * 0.25
    optimizer = None
    param_groups: list[dict[str, Any]] = []
    used_fused_adamw = False
    best_val_loss = float("inf")
    best_val_metrics: dict[str, float] = {}
    best_trainable_state: dict[str, torch.Tensor] | None = None
    best_step = 0
    train_loss_history: list[dict[str, float]] = []
    val_history: list[dict[str, float]] = []

    if steps == 0:
        logger.info("steps == 0 with resume_adapter_dir=%s: skipping optimizer & training loop", resume_adapter_dir)
        if val_examples:
            val_metrics = _evaluate_ct1_validation(
                model, val_examples, micro_batch_size=micro_batch_size, device=device
            )
            best_val_loss = val_metrics["val_loss"]
            best_val_metrics = dict(val_metrics)
            val_history.append({"step": 0.0, **val_metrics})
            logger.info(
                "CT1 resumed val @ step 0 | val_loss=%.4f | tok_acc=%.4f | seq_exact=%.4f",
                val_metrics["val_loss"],
                val_metrics["val_token_acc"],
                val_metrics["val_seq_exact"],
            )
    else:
        param_specs: list[tuple[Any, float, float]] = [
            (p, lr, 0.01) for _, p in trainable_lora_named
        ]
        for entry in direct_entries:
            p = entry["param"]
            if not p.requires_grad:
                continue
            wd = 0.01 if p.ndim >= 2 else 0.0
            param_specs.append((p, direct_lr, wd))

        param_groups = build_homogeneous_dtype_adamw_param_groups(param_specs)
        optimizer, used_fused_adamw = create_adamw_optimizer(
            param_groups,
            betas=(0.9, 0.95),
            prefer_fused=(device.type == "cuda"),
        )

        warmup_steps = max(1, int(0.05 * steps))

        def _snapshot_trainable_cpu() -> dict[str, torch.Tensor]:
            return {
                name: param.detach().to(device="cpu", dtype=torch.float32).clone()
                for name, param in trainable_named
            }

        # Build infinite stream of length-bucketed micro-batches.
        def _batch_stream():
            epoch = 0
            while True:
                epoch_rng = random.Random(seed + epoch * 10007)
                for b in _make_length_bucketed_batches(
                    train_examples, micro_batch_size=micro_batch_size, rng=epoch_rng
                ):
                    yield b
                epoch += 1

        batch_iter = _batch_stream()
        model.train()

        for step in range(1, steps + 1):
            cur_lr = _cosine_lr(step - 1, steps, lr, warmup_steps)
            lr_scale = (cur_lr / lr) if lr > 0.0 else 1.0
            for group in optimizer.param_groups:
                group["lr"] = float(group.get("base_lr", lr)) * lr_scale

            micro_batches = [next(batch_iter) for _ in range(grad_accum)]
            collated_micros = [collate_ct1_batch(mb) for mb in micro_batches]
            step_valid_tokens = sum(
                sum(1 for tok in row[1:] if tok != -100)
                for cm in collated_micros
                for row in cm["labels"]
            )
            step_valid_tokens = max(1, step_valid_tokens)

            while True:
                optimizer.zero_grad(set_to_none=True)
                step_loss_accum = 0.0
                try:
                    for cm in collated_micros:
                        input_ids = torch.tensor(cm["input_ids"], dtype=torch.long, device=device)
                        attention_mask = torch.tensor(cm["attention_mask"], dtype=torch.long, device=device)
                        labels = torch.tensor(cm["labels"], dtype=torch.long, device=device)

                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        )
                        shift_logits = outputs.logits[:, :-1, :].contiguous()
                        shift_labels = labels[:, 1:].contiguous()

                        loss_sum = F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)).float(),
                            shift_labels.view(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        scaled_loss = loss_sum / float(step_valid_tokens)
                        scaled_loss.backward()
                        step_loss_accum += float(scaled_loss.item())
                    break
                except RuntimeError as exc:
                    if (
                        _is_cuda_oom_error(exc)
                        and not gc_enabled
                        and str(gradient_checkpointing).strip().lower() == "auto"
                    ):
                        logger.warning(
                            "CUDA OOM at step %d with gradient_checkpointing=False; enabling gradient checkpointing and retrying step",
                            step,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        _enable_grad_checkpointing(v5_model)
                        _enable_grad_checkpointing(model)
                        gc_enabled = True
                        gc_oom_fallback_triggered = True
                        continue
                    raise

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            if step == 1 or step % 25 == 0 or step == steps:
                train_loss_history.append({"step": float(step), "loss": step_loss_accum, "lr": cur_lr})
                logger.info(
                    "CT1 step %d/%d | train_loss=%.4f | lr=%.2e | tokens=%d",
                    step,
                    steps,
                    step_loss_accum,
                    cur_lr,
                    step_valid_tokens,
                )

            if val_examples and (step % eval_every == 0 or step == steps):
                val_metrics = _evaluate_ct1_validation(
                    model, val_examples, micro_batch_size=micro_batch_size, device=device
                )
                val_entry = {"step": float(step), **val_metrics}
                val_history.append(val_entry)
                logger.info(
                    "CT1 val @ step %d | val_loss=%.4f | tok_acc=%.4f | seq_exact=%.4f",
                    step,
                    val_metrics["val_loss"],
                    val_metrics["val_token_acc"],
                    val_metrics["val_seq_exact"],
                )
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    best_val_metrics = dict(val_metrics)
                    best_trainable_state = _snapshot_trainable_cpu()
                    best_step = step

    # Restore best lowest-val-loss LoRA + direct router/norm state before saving.
    if best_trainable_state is not None:
        with torch.no_grad():
            for name, param in trainable_named:
                param.copy_(best_trainable_state[name].to(device=param.device, dtype=param.dtype))
        logger.info("Restored best CT1 checkpoint from step %d (val_loss=%.4f)", best_step, best_val_loss)
    else:
        best_step = steps

    adapter_output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_output_dir), save_embedding_layers=False)

    # Save direct router/norm overrides keyed by exact vLLM key and exact original dtype.
    overrides_out_path = adapter_output_dir / DIRECT_VLLM_OVERRIDES_FILENAME
    if direct_entries:
        override_tensors: dict[str, torch.Tensor] = {}
        for entry in direct_entries:
            vllm_key = entry["vllm_key"]
            orig_dtype = entry["vllm_dtype"]
            t_cpu = entry["param"].detach().to(device="cpu", dtype=orig_dtype).contiguous()
            if not t_cpu.isfinite().all():
                raise ValueError(f"Nonfinite direct-unfrozen parameter {vllm_key}")
            override_tensors[vllm_key] = t_cpu
        tmp_ov = overrides_out_path.with_name(overrides_out_path.name + ".tmp")
        save_file(override_tensors, tmp_ov, metadata={"format": "pt"})
        os.replace(tmp_ov, overrides_out_path)
        del override_tensors
    else:
        overrides_out_path.unlink(missing_ok=True)

    export_meta = {
        "target_num_passes": int(target_num_passes),
        "target_topk": int(target_topk),
        "prompt_template": prompt_template,
        "expert_lora_active": expert_lora_active,
        "direct_override_keys": [e["vllm_key"] for e in direct_entries],
        "resumed_from_adapter_dir": str(resume_adapter_dir) if resume_adapter_dir is not None else None,
    }
    (adapter_output_dir / CT1_EXPORT_META_FILENAME).write_text(
        json.dumps(export_meta, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0
    del (
        optimizer,
        model,
        v5_model,
        base,
        best_trainable_state,
        trainable_named,
        trainable_lora_named,
        trainable_direct_named,
        trainable_params,
        direct_entries,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()

    return {
        "train_tokenization": train_tok_stats,
        "val_tokenization": val_tok_stats,
        "upsampling": upsample_stats,
        "resumed_from_adapter_dir": str(resume_adapter_dir) if resume_adapter_dir is not None else None,
        "resumed_lora": resumed_lora_report,
        "resumed_direct_overrides_applied": resumed_direct_overrides_applied,
        "target_num_passes": int(target_num_passes),
        "target_topk": int(target_topk),
        "prompt_template": prompt_template,
        "lora_rank": effective_lora_rank,
        "lora_alpha": effective_lora_alpha,
        "lr": lr,
        "direct_lr": direct_lr,
        "steps": steps,
        "micro_batch_size": micro_batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": micro_batch_size * grad_accum,
        "trainable_params": n_trainable_elems,
        "trainable_lora_params": n_lora_elems,
        "trainable_expert_lora_params": n_expert_lora_elems,
        "trainable_direct_params": n_direct_elems,
        "router_norm_sync": router_norm_sync_report,
        "train_expert_lora_requested": bool(train_expert_lora),
        "expert_lora_active": expert_lora_active,
        "expert_lora_fallback_reason": expert_lora_fallback_reason,
        "direct_unfreeze": direct_unfreeze_summary,
        "experts_implementation": experts_implementation_used,
        "causal_conv1d_patch": conv_patch_report,
        "loop_verification": loop_verify_report,
        "visual_deleted": visual_deleted,
        "gradient_checkpointing_enabled": gc_enabled,
        "gradient_checkpointing_oom_fallback": gc_oom_fallback_triggered,
        "adamw_fused": used_fused_adamw,
        "adamw_num_param_groups": len(param_groups),
        "best_step": best_step,
        "best_val_metrics": best_val_metrics,
        "train_loss_history": train_loss_history,
        "val_history": val_history,
        "train_seconds": elapsed,
        "adapter_dir": str(adapter_output_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-hf-dir", type=Path, default=Path("/models/inkling_base"))
    p.add_argument("--v5-peft-dir", type=Path, default=Path("/models/inkling_v5_peft"))
    p.add_argument("--v5-vllm-dir", type=Path, default=Path("/models/inkling"))
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--val-jsonl", type=Path, required=True)
    p.add_argument("--adapter-output-dir", type=Path, required=True)
    p.add_argument("--output-vllm-dir", type=Path, required=True)
    p.add_argument("--target-num-passes", type=int, choices=VALID_TARGET_NUM_PASSES, default=1)
    p.add_argument("--target-topk", type=int, choices=VALID_TARGET_TOPK, default=4)
    p.add_argument("--prompt-template", type=str, choices=VALID_PROMPT_TEMPLATES, default="ct1_b64")
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--steps", type=int, default=550)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument(
        "--unfreeze-routers-and-norms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bitwise-verify and directly fine-tune MoE routers (mlp.gate) and RMSNorms.",
    )
    p.add_argument(
        "--train-expert-lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attach PEFT ParamWrapper LoRA on 3D MoE experts and merge into 1x32 UE8M0 MXFP8 shards.",
    )
    p.add_argument(
        "--gradient-checkpointing",
        type=str,
        choices=("auto", "true", "false"),
        default="auto",
        help="Gradient checkpointing policy ('auto' disables for 1-pass runs on >=120 GiB GPU with OOM fallback).",
    )
    p.add_argument(
        "--resume-adapter-dir",
        type=Path,
        default=None,
        help="Existing CT1 LoRA adapter directory to resume training from (or merge via --steps 0).",
    )
    p.add_argument(
        "--upsample-multi-funder",
        type=int,
        default=1,
        help="Repeat factor (>=1) for multi-funder award training rows.",
    )
    p.add_argument(
        "--upsample-non-en",
        type=int,
        default=1,
        help="Repeat factor (>=1) for non-English training rows.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument(
        "--merge-only",
        action="store_true",
        default=False,
        help="Skip training and only merge an existing --adapter-output-dir onto --v5-vllm-dir.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    validate_training_steps(args.steps, args.resume_adapter_dir, merge_only=args.merge_only)
    report: dict[str, Any] = {}
    if not args.merge_only:
        report["training"] = train_ct1_lora(
            base_hf_dir=args.base_hf_dir,
            v5_peft_dir=args.v5_peft_dir,
            v5_vllm_dir=args.v5_vllm_dir,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            adapter_output_dir=args.adapter_output_dir,
            target_num_passes=args.target_num_passes,
            target_topk=args.target_topk,
            prompt_template=args.prompt_template,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lr=args.lr,
            steps=args.steps,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            eval_every=args.eval_every,
            unfreeze_routers_and_norms=args.unfreeze_routers_and_norms,
            train_expert_lora=args.train_expert_lora,
            gradient_checkpointing=args.gradient_checkpointing,
            resume_adapter_dir=args.resume_adapter_dir,
            upsample_multi_funder=args.upsample_multi_funder,
            upsample_non_en=args.upsample_non_en,
            seed=args.seed,
        )
    report["merge"] = merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=args.v5_vllm_dir,
        adapter_dir=args.adapter_output_dir,
        output_vllm_dir=args.output_vllm_dir,
        target_num_passes=args.target_num_passes,
        target_topk=args.target_topk,
        prompt_template=args.prompt_template,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
