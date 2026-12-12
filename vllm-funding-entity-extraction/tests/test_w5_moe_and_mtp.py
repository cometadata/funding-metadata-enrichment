from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from adapt_ct1.finetune_dspark_mtp import (
    DSparkDraftSpec,
    _build_dspark_torch_module,
    build_parser as build_mtp_parser,
)
from adapt_ct1.run_ct1_pipeline_h200 import (
    benchmark_prod_1000,
    build_parser as build_pipeline_parser,
)
from adapt_ct1.train_and_export_ct1 import (
    ATTENTION_TARGETS,
    build_expert_lora_delta_map,
    build_lora_vllm_delta_map,
    build_parser as build_train_parser,
    decode_mxfp8,
    discover_and_unfreeze_direct_vllm_params,
    encode_mxfp8,
    merge_ct1_lora_into_vllm_checkpoint,
    merge_mxfp8_expert_lora,
    resolve_expert_lora_delta_map,
    sync_vllm_router_and_norm_state,
)
from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_extractor.models import RawGeneration
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import AssistantPrefillMode
from funding_entity_extractor.tokenization import INKLING_STATIC_PREFIX_137, INKLING_SUFFIX_DIRECT_TEXT


def test_mxfp8_roundtrip_and_expert_lora_merge_w2_and_interleaved_w13() -> None:
    torch = pytest.importorskip("torch")

    # 1. Exact UE8M0 1x32 MXFP8 encode/decode round-trip (including all-zero block safety).
    gen = torch.Generator().manual_seed(1234)
    w_src = torch.randn((3, 6, 64), generator=gen, dtype=torch.float32) * 0.5
    w_src[0, 0, :32] = 0.0  # Verify zero-block produces finite weights & scales.
    q_w, q_s = encode_mxfp8(w_src)
    assert q_w.dtype == torch.float8_e4m3fn
    assert q_s.dtype == torch.uint8
    assert tuple(q_w.shape) == (3, 6, 64)
    assert tuple(q_s.shape) == (3, 6, 2)
    decoded = decode_mxfp8(q_w, q_s)
    assert decoded.isfinite().all()
    assert float((decoded[0, 0, :32]).abs().max().item()) == 0.0
    # FP8 E4M3 has 3 mantissa bits (~1/16 relative quantization step).
    rel_err = float((decoded - w_src).abs().max().item())
    assert rel_err < 0.08

    # 2. w2_weight merge: (E=2, H=4, I=32), rank=2, multiplier=2.0.
    E, H, I, r = 2, 4, 32, 2
    multiplier = 2.0
    base_w2 = torch.randn((E, H, I), generator=gen, dtype=torch.float32) * 0.25
    base_w2_q, base_w2_s = encode_mxfp8(base_w2)
    base_w2_dec = decode_mxfp8(base_w2_q, base_w2_s)

    a_3d = torch.randn((E, r, I), generator=gen, dtype=torch.float32) * 0.2
    b_3d = torch.randn((E, H, r), generator=gen, dtype=torch.float32) * 0.2
    lora_a_w2 = a_3d.reshape(E * r, I).contiguous()
    lora_b_w2 = b_3d.permute(1, 2, 0).contiguous().reshape(H, r * E)

    merged_w2_q, merged_w2_s = merge_mxfp8_expert_lora(
        base_w2_q,
        base_w2_s,
        lora_a_w2,
        lora_b_w2,
        multiplier,
        kind="w2_weight",
        rank=r,
        device="cpu",
        expert_chunk_size=1,
    )
    expected_w2 = base_w2_dec + multiplier * (b_3d @ a_3d)
    expected_w2_q, expected_w2_s = encode_mxfp8(expected_w2)
    assert torch.equal(merged_w2_q.view(torch.uint8), expected_w2_q.view(torch.uint8))
    assert torch.equal(merged_w2_s, expected_w2_s)

    # 3. w13_weight interleaved [w1, w3] merge: (E=2, 2*I=6, H=32), rank=2.
    # Give w1 positive deltas (+1.0) and w3 negative deltas (-2.0) so row-interleaving is unmistakable!
    E13, I13, H13, r13 = 2, 3, 32, 2
    base_w13 = torch.zeros((E13, 2 * I13, H13), dtype=torch.float32)
    base_w13_q, base_w13_s = encode_mxfp8(base_w13)

    a13_3d = torch.zeros((E13, r13, H13), dtype=torch.float32)
    a13_3d[:, 0, :] = 1.0  # rank slot 0 active across all input dims
    a13_3d[1, 1, :] = 0.5  # distinct expert-1 signature on rank slot 1

    # HF gate_up_proj packs w1 in [:, :I13, :] and w3 in [:, I13:, :].
    w1_b = torch.zeros((E13, I13, r13), dtype=torch.float32)
    w3_b = torch.zeros((E13, I13, r13), dtype=torch.float32)
    for row_i in range(I13):
        w1_b[0, row_i, 0] = 1.0 + 0.5 * row_i
        w3_b[0, row_i, 0] = -(2.0 + 0.5 * row_i)
        w1_b[1, row_i, 0] = 3.0 + row_i
        w1_b[1, row_i, 1] = 2.0
        w3_b[1, row_i, 0] = -(4.0 + row_i)
        w3_b[1, row_i, 1] = -2.0

    b13_3d = torch.cat([w1_b, w3_b], dim=1)  # (E13, 2*I13, r13)
    lora_a_w13 = a13_3d.reshape(E13 * r13, H13).contiguous()
    lora_b_w13 = b13_3d.permute(1, 2, 0).contiguous().reshape(2 * I13, r13 * E13)

    merged_w13_q, merged_w13_s = merge_mxfp8_expert_lora(
        base_w13_q,
        base_w13_s,
        lora_a_w13,
        lora_b_w13,
        multiplier=1.0,
        kind="w13_weight",
        rank=r13,
        device="cpu",
    )
    decoded_w13 = decode_mxfp8(merged_w13_q, merged_w13_s)

    # Row 0 must equal w1[0] (+1.0 for expert 0), row 1 must equal w3[0] (-2.0 for expert 0), etc.
    expected_w1_d = w1_b @ a13_3d
    expected_w3_d = w3_b @ a13_3d
    for e in range(E13):
        for j in range(I13):
            assert torch.allclose(decoded_w13[e, 2 * j], expected_w1_d[e, j], atol=1e-2)
            assert torch.allclose(decoded_w13[e, 2 * j + 1], expected_w3_d[e, j], atol=1e-2)
    assert float(decoded_w13[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-2)
    assert float(decoded_w13[0, 1, 0].item()) == pytest.approx(-2.0, abs=1e-2)
    assert float(decoded_w13[1, 0, 0].item()) == pytest.approx(4.0, abs=1e-2)
    assert float(decoded_w13[1, 1, 0].item()) == pytest.approx(-5.0, abs=1e-2)


def test_expert_lora_key_mapping_and_shape_disambiguation() -> None:
    # Verify build_lora_vllm_delta_map ignores expert ParamWrapper keys without raising,
    # while build_expert_lora_delta_map pairs them cleanly.
    adapter_keys = [
        "base_model.model.lm_head.lora_A.weight",
        "base_model.model.lm_head.lora_B.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.default.weight",
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.default.weight",
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.default.weight",
    ]
    dense_map = build_lora_vllm_delta_map(adapter_keys)
    assert set(dense_map.keys()) == {"model.llm.unembed.weight", "model.llm.layers.0.attn.wq_du.weight"}

    raw_expert_map = build_expert_lora_delta_map(adapter_keys)
    assert set(raw_expert_map.keys()) == {
        "model.llm.layers.0.mlp.experts.w13_weight",
        "model.llm.layers.0.mlp.experts.w2_weight",
    }

    # Verify shape-based disambiguation even if ParamWrapper nesting order was reversed.
    E, H, I, r = 2, 64, 32, 2
    swapped_shapes = {
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.default.weight": (E * r, I),
        "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.default.weight": (H, r * E),
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.default.weight": (E * r, H),
        "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.default.weight": (2 * I, r * E),
    }
    vllm_shapes = {
        "model.llm.layers.0.mlp.experts.w2_weight": (E, H, I),
        "model.llm.layers.0.mlp.experts.w13_weight": (E, 2 * I, H),
    }
    resolved = resolve_expert_lora_delta_map(raw_expert_map, swapped_shapes, vllm_shapes, lora_rank=r)
    assert resolved["model.llm.layers.0.mlp.experts.w2_weight"][0].endswith("base_layer.lora_A.default.weight")
    assert resolved["model.llm.layers.0.mlp.experts.w13_weight"][0].endswith("experts.lora_A.default.weight")


def test_expert_lora_end_to_end_shard_merge(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from safetensors.torch import save_file

    E, H, I, r = 2, 64, 32, 2
    # End-to-end synthetic shard merge with both dense attention/lm_head and 3D MXFP8 experts.
    v5_dir = tmp_path / "v5_vllm"
    adapter_dir = tmp_path / "adapter"
    out_dir = tmp_path / "out_vllm"
    v5_dir.mkdir()
    adapter_dir.mkdir()

    w13_q, w13_s = encode_mxfp8(torch.zeros((E, 2 * I, H), dtype=torch.float32))
    w2_q, w2_s = encode_mxfp8(torch.zeros((E, H, I), dtype=torch.float32))
    shard_tensors: dict[str, torch.Tensor] = {
        "model.llm.layers.0.mlp.experts.w13_weight": w13_q,
        "model.llm.layers.0.mlp.experts.w13_weight_scale": w13_s,
        "model.llm.layers.0.mlp.experts.w2_weight": w2_q,
        "model.llm.layers.0.mlp.experts.w2_weight_scale": w2_s,
        "model.llm.unembed.weight": torch.zeros((16, H), dtype=torch.bfloat16),
    }
    adapter_tensors: dict[str, torch.Tensor] = {
        "base_model.model.lm_head.lora_A.weight": torch.full((r, H), 0.1, dtype=torch.float32),
        "base_model.model.lm_head.lora_B.weight": torch.full((12, r), 0.2, dtype=torch.float32),
    }
    for vllm_proj, hf_proj in ATTENTION_TARGETS:
        shard_tensors[f"model.llm.layers.0.attn.{vllm_proj}.weight"] = torch.zeros((8, H), dtype=torch.bfloat16)
        adapter_tensors[
            f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_A.weight"
        ] = torch.full((r, H), 0.05, dtype=torch.float32)
        adapter_tensors[
            f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_B.weight"
        ] = torch.full((8, r), 0.1, dtype=torch.float32)

    # w13 gate rows (+1.5), up rows (-0.5); w2 rows (+0.75).
    a13 = torch.ones((E, r, H), dtype=torch.float32)
    b13_w1 = torch.full((E, I, r), 0.75, dtype=torch.float32)  # r=2 -> sum = 1.5
    b13_w3 = torch.full((E, I, r), -0.25, dtype=torch.float32)  # r=2 -> sum = -0.5
    b13 = torch.cat([b13_w1, b13_w3], dim=1)
    adapter_tensors["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"] = (
        a13.reshape(E * r, H)
    )
    adapter_tensors["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight"] = (
        b13.permute(1, 2, 0).contiguous().reshape(2 * I, r * E)
    )

    a2 = torch.ones((E, r, I), dtype=torch.float32)
    b2 = torch.full((E, H, r), 0.375, dtype=torch.float32)  # r=2 -> sum = 0.75
    adapter_tensors["base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight"] = a2.reshape(E * r, I)
    adapter_tensors["base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight"] = (
        b2.permute(1, 2, 0).contiguous().reshape(H, r * E)
    )

    save_file(shard_tensors, v5_dir / "model.safetensors", metadata={"format": "pt"})
    (v5_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_experts_per_tok": 8,
                    "loop_config": {"num_passes": 3, "is_varloop": False},
                },
                "mtp_config": {"target_layer_ids": [5, 23, 41, 48]},
            }
        ),
        encoding="utf-8",
    )
    save_file(adapter_tensors, adapter_dir / "adapter_model.safetensors", metadata={"format": "pt"})
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": r}), encoding="utf-8")

    report = merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=v5_dir,
        adapter_dir=adapter_dir,
        output_vllm_dir=out_dir,
        target_num_passes=1,
        target_topk=4,
        prompt_template="ct1_b64",
    )
    assert report["merged_dense_lora_targets"] == 7
    assert report["merged_expert_lora_targets"] == 2
    assert report["untouched_expert_tensors"] == 0

    with safe_open(out_dir / "model.safetensors", framework="pt", device="cpu") as out_sf:
        dec_w13 = decode_mxfp8(
            out_sf.get_tensor("model.llm.layers.0.mlp.experts.w13_weight"),
            out_sf.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_scale"),
        )
        dec_w2 = decode_mxfp8(
            out_sf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight"),
            out_sf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_scale"),
        )
    assert torch.allclose(dec_w13[:, 0::2, :], torch.full((E, I, H), 1.5), atol=1e-2)
    assert torch.allclose(dec_w13[:, 1::2, :], torch.full((E, I, H), -0.5), atol=1e-2)
    assert torch.allclose(dec_w2, torch.full((E, H, I), 0.75), atol=1e-2)


def test_sync_vllm_router_and_norm_state_syncs_buffer_and_params(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from safetensors.torch import save_file

    n_experts = 16
    hidden = 8

    class _MockGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros((n_experts, hidden), dtype=torch.bfloat16))
            self.register_buffer("e_score_correction_bias", torch.zeros((n_experts,), dtype=torch.float32))

    class _MockLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate = _MockGate()
            self.input_layernorm = nn.Module()
            self.input_layernorm.weight = nn.Parameter(torch.ones((hidden,), dtype=torch.bfloat16))
            self.post_attention_layernorm = nn.Module()
            self.post_attention_layernorm.weight = nn.Parameter(torch.ones((hidden,), dtype=torch.bfloat16))

    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_MockLayer()])
            self.model.language_model.norm = nn.Module()
            self.model.language_model.norm.weight = nn.Parameter(torch.ones((hidden,), dtype=torch.bfloat16))

    vllm_dir = tmp_path / "vllm_shards"
    vllm_dir.mkdir()
    gen = torch.Generator().manual_seed(99)
    vllm_gate_w = torch.randn((n_experts, hidden), generator=gen, dtype=torch.bfloat16)
    vllm_gate_b = torch.randn((n_experts,), generator=gen, dtype=torch.float32) * 0.5
    vllm_attn_n = (1.0 + 0.1 * torch.arange(hidden, dtype=torch.float32)).to(torch.bfloat16)
    vllm_mlp_n = (2.0 - 0.05 * torch.arange(hidden, dtype=torch.float32)).to(torch.bfloat16)
    vllm_final_n = (0.5 + 0.2 * torch.arange(hidden, dtype=torch.float32)).to(torch.bfloat16)

    save_file(
        {
            "model.llm.layers.0.mlp.gate.weight": vllm_gate_w,
            "model.llm.layers.0.mlp.gate.bias": vllm_gate_b,
            "model.llm.layers.0.attn_norm.weight": vllm_attn_n,
            "model.llm.layers.0.mlp_norm.weight": vllm_mlp_n,
            "model.llm.norm.weight": vllm_final_n,
        },
        vllm_dir / "model.safetensors",
        metadata={"format": "pt"},
    )

    model = _MockModel()
    for p in model.parameters():
        p.requires_grad = False

    sync_report = sync_vllm_router_and_norm_state(model, vllm_dir)
    assert sync_report["candidate_count"] == 5
    assert sync_report["synced_count"] == 5
    assert sync_report["synced_params_count"] == 4
    assert sync_report["synced_buffers_count"] == 1
    assert sync_report["differed_before_sync_count"] == 5
    assert sync_report["unmatched_count"] == 0

    layer0 = model.model.language_model.layers[0]
    assert torch.equal(layer0.mlp.gate.e_score_correction_bias, vllm_gate_b)
    assert torch.equal(layer0.mlp.gate.weight.detach(), vllm_gate_w)
    assert torch.equal(layer0.input_layernorm.weight.detach(), vllm_attn_n)
    assert torch.equal(layer0.post_attention_layernorm.weight.detach(), vllm_mlp_n)
    assert torch.equal(model.model.language_model.norm.weight.detach(), vllm_final_n)

    # After syncing, discover_and_unfreeze_direct_vllm_params unfreezes the 4 nn.Parameters
    # and recognizes the 1 e_score_correction_bias buffer as matched and fixed.
    matched_entries, unfreeze_summary = discover_and_unfreeze_direct_vllm_params(model, vllm_dir)
    assert len(matched_entries) == 4
    assert unfreeze_summary["matched_and_unfrozen_count"] == 4
    assert unfreeze_summary["matched_frozen_buffers_count"] == 1
    assert unfreeze_summary["unmatched_count"] == 0
    assert layer0.mlp.gate.weight.requires_grad is True
    assert layer0.mlp.gate.e_score_correction_bias.requires_grad is False


def test_trainable_dspark_draft_fp32_master_weights_overfit_no_bf16_underflow() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(7)
    spec = DSparkDraftSpec(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        local_layer_ids=(0,),
        sliding_window_size=16,
        block_size=8,
        markov_rank=16,
        target_layer_ids=(1, 2),
        vocab_size=64,
        padded_vocab_size=64,
        final_logit_softcapping=30.0,
    )
    draft = _build_dspark_torch_module(spec).to(device="cpu", dtype=torch.float32)
    for p in draft.parameters():
        assert p.dtype == torch.float32

    lm_head_weight = torch.randn((spec.vocab_size, spec.hidden_size), dtype=torch.bfloat16) * 0.5
    n_spec = spec.block_size - 1

    # 4 distinct synthetic blocks with BF16 context features and BF16 anchor embeddings.
    blocks: list[dict[str, Any]] = []
    for b_idx in range(4):
        c_len = 6 + b_idx
        ctx_feats = torch.randn((c_len, len(spec.target_layer_ids), spec.hidden_size), dtype=torch.bfloat16)
        anchor_emb = torch.randn((spec.hidden_size,), dtype=torch.bfloat16)
        target_ids = torch.tensor([(b_idx * 11 + s * 3 + 5) % spec.vocab_size for s in range(n_spec)], dtype=torch.long)
        prev_ids = torch.cat([torch.tensor([b_idx + 1], dtype=torch.long), target_ids[:-1]])
        blocks.append(
            {
                "context_features": ctx_feats,
                "anchor_embed_normed": anchor_emb,
                "prev_ids": prev_ids,
                "target_ids": target_ids,
            }
        )

    # Verify forward_hidden_only + compute_softcapped_logits matches forward_block_logits identically.
    with torch.no_grad():
        h0 = draft.forward_hidden_only(
            context_features=blocks[0]["context_features"],
            anchor_embed_normed=blocks[0]["anchor_embed_normed"],
            prev_ids=blocks[0]["prev_ids"],
        )
        l_batched = draft.compute_softcapped_logits(h0, lm_head_weight)
        l_single = draft.forward_block_logits(
            context_features=blocks[0]["context_features"],
            anchor_embed_normed=blocks[0]["anchor_embed_normed"],
            prev_ids=blocks[0]["prev_ids"],
            lm_head_weight=lm_head_weight,
        )
        assert torch.allclose(l_batched, l_single, atol=1e-6)

    optimizer = torch.optim.AdamW(draft.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    final_loss = float("inf")
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        h_list = [
            draft.forward_hidden_only(
                context_features=blk["context_features"],
                anchor_embed_normed=blk["anchor_embed_normed"],
                prev_ids=blk["prev_ids"],
            )
            for blk in blocks
        ]
        all_h = torch.cat(h_list, dim=0)
        all_t = torch.cat([blk["target_ids"] for blk in blocks], dim=0)
        logits = draft.compute_softcapped_logits(all_h, lm_head_weight)
        loss = F.cross_entropy(logits, all_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft.parameters(), max_norm=1.0)
        optimizer.step()
        final_loss = float(loss.item())

    with torch.no_grad():
        all_h = torch.cat(
            [
                draft.forward_hidden_only(
                    context_features=blk["context_features"],
                    anchor_embed_normed=blk["anchor_embed_normed"],
                    prev_ids=blk["prev_ids"],
                )
                for blk in blocks
            ],
            dim=0,
        )
        all_t = torch.cat([blk["target_ids"] for blk in blocks], dim=0)
        preds = draft.compute_softcapped_logits(all_h, lm_head_weight).argmax(dim=-1)
        top1_acc = float((preds == all_t).float().mean().item())

    assert final_loss < 0.5, f"Expected FP32 overfit loss < 0.5, got {final_loss:.4f}"
    assert top1_acc == 1.0, f"Expected 100% top-1 overfit acc, got {top1_acc:.4f}"


def test_w5_cli_flags_and_no_dspark_benchmark_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p_args = build_pipeline_parser().parse_args([])
    assert p_args.topup_harvest_dir == Path("/datasets/topup_harvest")
    assert p_args.upstream_grpo_dir == Path("/datasets/upstream_grpo")
    assert p_args.train_expert_lora is True
    assert p_args.mtp_batch_blocks == 32
    assert p_args.mtp_steps == 800
    assert p_args.mtp_samples == 2500
    assert p_args.mtp_lr == pytest.approx(3e-4)
    assert p_args.no_dspark is False

    p_args_off = build_pipeline_parser().parse_args(
        ["--no-train-expert-lora", "--mtp-batch-blocks", "16", "--no-dspark"]
    )
    assert p_args_off.train_expert_lora is False
    assert p_args_off.mtp_batch_blocks == 16
    assert p_args_off.no_dspark is True

    t_args = build_train_parser().parse_args(
        [
            "--train-jsonl",
            "t.jsonl",
            "--val-jsonl",
            "v.jsonl",
            "--adapter-output-dir",
            "a",
            "--output-vllm-dir",
            "o",
        ]
    )
    assert t_args.train_expert_lora is True
    t_args_off = build_train_parser().parse_args(
        [
            "--train-jsonl",
            "t.jsonl",
            "--val-jsonl",
            "v.jsonl",
            "--adapter-output-dir",
            "a",
            "--output-vllm-dir",
            "o",
            "--no-train-expert-lora",
        ]
    )
    assert t_args_off.train_expert_lora is False

    m_args = build_mtp_parser().parse_args(
        ["--ct1-vllm-dir", "m", "--train-jsonl", "t.jsonl", "--output-mtp-path", "out.safetensors"]
    )
    assert m_args.batch_blocks == 32
    assert m_args.steps == 800
    assert m_args.lr == pytest.approx(3e-4)
    assert m_args.max_samples == 2500

    # Verify benchmark_prod_1000(..., dspark_mtp=False) passes speculative=None to open_backend.
    bench_pq = tmp_path / "shard-00000.parquet"
    schema = pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("doc_id", pa.string()),
            pa.field("predicted_statements", pa.list_(pa.string())),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"arxiv_id": "2401.00001v1", "doc_id": "d1", "predicted_statements": ["Funded by NSF 1."]},
                {"arxiv_id": "2401.00002v1", "doc_id": "d2", "predicted_statements": ["Warmup NSF 2."]},
            ],
            schema=schema,
        ),
        bench_pq,
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "wire_codec.json").write_text(json.dumps({"wire_codec": "ct1", "prompt_template": "stock_137"}))

    captured_specs: list[Any] = []

    class _MockEncoder:
        @property
        def prefill_mode(self) -> AssistantPrefillMode:
            return AssistantPrefillMode.DIRECT_TEXT

        @property
        def stop_token_ids(self) -> tuple[int, ...]:
            return (200010, 200006)

        def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
            return [
                INKLING_STATIC_PREFIX_137 + tuple(100 + b for b in s.encode("utf-8")) + INKLING_SUFFIX_DIRECT_TEXT
                for s in statements
            ]

        def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
            return [len(t) for t in texts]

        def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
            return ["" for _ in token_batches]

    class _MockBackend:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                gens = [
                    RawGeneration(
                        unique_idx=r.unique_idx,
                        raw_text='[["NSF","1"]]',
                        error=None,
                        stop_reason="stop",
                        latency_ms=0.5,
                        prompt_tokens=r.prompt_token_count,
                        completion_tokens=4,
                    )
                    for r in batch.requests
                ]
                yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 100.0, 0.1)

    def _fake_open_backend(spec: Any, *, profile: Any, token_encoder: Any = None) -> Any:
        captured_specs.append(spec)
        return _MockBackend()

    import adapt_ct1.run_ct1_pipeline_h200 as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "open_backend", _fake_open_backend)
    res_no_dspark = benchmark_prod_1000(
        model_dir=model_dir,
        benchmark_parquet=bench_pq,
        max_rows=1,
        warmup_statements=1,
        dspark_mtp=False,
        token_encoder_override=_MockEncoder(),
    )
    assert res_no_dspark["dspark_mtp"] is False
    assert len(captured_specs) == 1
    assert captured_specs[0].engine.speculative is None
