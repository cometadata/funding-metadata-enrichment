from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import types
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
    _slice_aligned_prefill_features,
    _verify_inprocess_vllm_speculator_parity,
    build_dspark_phase_optimizer,
    build_parser as build_mtp_parser,
    compute_dspark_distill_loss_and_backward,
    compute_expected_accept_len,
    configure_dspark_phase,
    expected_mtp_tensor_shapes,
    is_dspark_backbone_param,
    make_length_clustered_block_batches,
    resolve_warmup_head_steps,
    select_rich_mtp_examples,
)
from adapt_ct1.run_ct1_pipeline_h200 import (
    benchmark_prod_1000,
    build_parser as build_pipeline_parser,
    run_pipeline,
)
from adapt_ct1.train_and_export_ct1 import (
    build_parser as build_train_parser,
    enforce_resumed_lora_trainable,
    upsample_ct1_training_records,
    validate_training_steps,
)
from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_extractor.models import RawGeneration
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import AssistantPrefillMode
from funding_entity_extractor.tokenization import INKLING_STATIC_PREFIX_137, INKLING_SUFFIX_DIRECT_TEXT


def _make_small_dspark_spec(
    *,
    sliding_window_size: int = 8,
    local_layer_ids: tuple[int, ...] = (0, 2),
) -> DSparkDraftSpec:
    return DSparkDraftSpec(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        local_layer_ids=local_layer_ids,
        sliding_window_size=sliding_window_size,
        block_size=8,
        markov_rank=16,
        target_layer_ids=(1, 2, 3, 4),
        vocab_size=64,
        padded_vocab_size=64,
        final_logit_softcapping=30.0,
    )


def test_forward_hidden_batched_matches_single_item_with_local_and_global_layers() -> None:
    torch = pytest.importorskip("torch")

    torch.manual_seed(2026)
    spec = _make_small_dspark_spec(sliding_window_size=8, local_layer_ids=(0, 2))
    draft = _build_dspark_torch_module(spec).to(device="cpu", dtype=torch.float32)
    draft.eval()

    # Randomize fuse_weight and mask_embed so non-trivial mixing and mask embeddings are exercised.
    with torch.no_grad():
        draft.fuse_weight.normal_(0.0, 0.5)
        draft.mask_embed.normal_(0.0, 0.25)

    context_lens_list = [5, 12, 19, 7]
    bsz = len(context_lens_list)
    c_max = max(context_lens_list)
    n_taps = len(spec.target_layer_ids)
    n_spec = spec.block_size - 1

    # Put deliberately large garbage in padded positions [c_len:c_max] to prove attn_mask strictly excludes them!
    ctx_padded = torch.full((bsz, c_max, n_taps, spec.hidden_size), 99.0, dtype=torch.float32)
    ctx_singles: list[torch.Tensor] = []
    anchor_embeds = torch.randn((bsz, spec.hidden_size), dtype=torch.float32)
    prev_ids = torch.randint(0, spec.vocab_size, (bsz, n_spec), dtype=torch.long)

    for b, c_len in enumerate(context_lens_list):
        feats_b = torch.randn((c_len, n_taps, spec.hidden_size), dtype=torch.float32)
        ctx_singles.append(feats_b)
        ctx_padded[b, :c_len].copy_(feats_b)

    with torch.no_grad():
        batched_h = draft.forward_hidden_batched(
            context_features_padded=ctx_padded,
            context_lens=torch.tensor(context_lens_list, dtype=torch.long),
            anchor_embeds_normed=anchor_embeds,
            prev_ids=prev_ids,
        )
        assert tuple(batched_h.shape) == (bsz, n_spec, spec.hidden_size)

        for b in range(bsz):
            single_h = draft.forward_hidden_only(
                context_features=ctx_singles[b],
                anchor_embed_normed=anchor_embeds[b],
                prev_ids=prev_ids[b],
            )
            assert torch.allclose(batched_h[b], single_h, atol=1e-4, rtol=1e-4), (
                f"Mismatch on item {b} (c_len={context_lens_list[b]}): "
                f"max_diff={(batched_h[b] - single_h).abs().max().item():.3e}"
            )

    # Also verify exact gradients flow through forward_hidden_batched with zero NaNs even with padded tail.
    draft.train()
    ctx_zero_pad = torch.zeros((bsz, c_max, n_taps, spec.hidden_size), dtype=torch.float32)
    for b, feats_b in enumerate(ctx_singles):
        ctx_zero_pad[b, : feats_b.shape[0]].copy_(feats_b)
    out = draft.forward_hidden_batched(
        context_features_padded=ctx_zero_pad,
        context_lens=torch.tensor(context_lens_list, dtype=torch.long),
        anchor_embeds_normed=anchor_embeds,
        prev_ids=prev_ids,
    )
    out.pow(2).mean().backward()
    for name, p in draft.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert p.grad.isfinite().all(), f"Nonfinite grad on {name}"


def test_rollout_greedy_batched_and_expected_accept_len_math() -> None:
    torch = pytest.importorskip("torch")

    torch.manual_seed(17)
    spec = _make_small_dspark_spec(sliding_window_size=8, local_layer_ids=(0, 2))
    draft = _build_dspark_torch_module(spec).to(device="cpu", dtype=torch.float32)
    draft.eval()
    with torch.no_grad():
        draft.fuse_weight.normal_(0.0, 0.3)
        draft.mask_embed.normal_(0.0, 0.2)

    lm_head_weight = torch.randn((spec.vocab_size, spec.hidden_size), dtype=torch.float32) * 0.4
    context_lens_list = [4, 11, 9]
    bsz = len(context_lens_list)
    c_max = max(context_lens_list)
    n_taps = len(spec.target_layer_ids)
    n_spec = spec.block_size - 1

    ctx_padded = torch.zeros((bsz, c_max, n_taps, spec.hidden_size), dtype=torch.float32)
    ctx_singles: list[torch.Tensor] = []
    for b, c_len in enumerate(context_lens_list):
        f = torch.randn((c_len, n_taps, spec.hidden_size), dtype=torch.float32)
        ctx_singles.append(f)
        ctx_padded[b, :c_len].copy_(f)
    anchor_ids = torch.tensor([3, 19, 42], dtype=torch.long)
    anchor_embeds = torch.randn((bsz, spec.hidden_size), dtype=torch.float32)

    ar_preds = draft.rollout_greedy_batched(
        context_features_padded=ctx_padded,
        context_lens=torch.tensor(context_lens_list, dtype=torch.long),
        anchor_ids=anchor_ids,
        anchor_embeds_normed=anchor_embeds,
        lm_head_weight=lm_head_weight,
    )
    assert tuple(ar_preds.shape) == (bsz, n_spec)

    # Independently verify autoregressive recurrence step-by-step against forward_block_logits.
    with torch.no_grad():
        for b in range(bsz):
            prev_seq = [int(anchor_ids[b].item())]
            expected_preds: list[int] = []
            for s in range(n_spec):
                padded_prev = prev_seq + [0] * (n_spec - len(prev_seq))
                logits_all = draft.forward_block_logits(
                    context_features=ctx_singles[b],
                    anchor_embed_normed=anchor_embeds[b],
                    prev_ids=torch.tensor(padded_prev, dtype=torch.long),
                    lm_head_weight=lm_head_weight,
                )
                pred_s = int(logits_all[s].argmax(dim=-1).item())
                expected_preds.append(pred_s)
                if s + 1 < n_spec:
                    prev_seq.append(pred_s)
            assert ar_preds[b].tolist() == expected_preds

    # Verify compute_expected_accept_len formula:
    # Block 0: matches slots 0, 1, 2, misses 3, matches 4..6 -> 3 accepted draft tokens.
    # Block 1: only 2 valid slots, matches both -> 2 accepted draft tokens.
    # Block 2: misses slot 0 -> 0 accepted draft tokens.
    # Block 3: all invalid slots -> excluded from denominator!
    preds = torch.tensor(
        [
            [10, 11, 12, 99, 14, 15, 16],
            [20, 21, 99, 99, 99, 99, 99],
            [99, 31, 32, 33, 34, 35, 36],
            [40, 41, 42, 43, 44, 45, 46],
        ],
        dtype=torch.long,
    )
    targets = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, 16],
            [20, 21, -100, -100, -100, -100, -100],
            [30, 31, 32, 33, 34, 35, 36],
            [-100, -100, -100, -100, -100, -100, -100],
        ],
        dtype=torch.long,
    )
    valid = targets != -100
    exp_len, acc_sum, n_valid_blocks = compute_expected_accept_len(preds, targets, valid)
    assert n_valid_blocks == 3
    assert acc_sum == pytest.approx(5.0)
    assert exp_len == pytest.approx(1.0 + 5.0 / 3.0)


def test_chunked_distill_kl_ce_loss_matches_unchunked_exact_gradients() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch.manual_seed(99)
    spec = _make_small_dspark_spec()
    draft = _build_dspark_torch_module(spec).to(device="cpu", dtype=torch.float32)
    lm_head = torch.randn((spec.vocab_size, spec.hidden_size), dtype=torch.float32) * 0.3

    n_rows = 11
    h_base = torch.randn((n_rows, spec.hidden_size), dtype=torch.float32)
    t_out = torch.randn((n_rows, spec.hidden_size), dtype=torch.float32)
    weights = torch.tensor([0.85 ** (i % 7) for i in range(n_rows)], dtype=torch.float32)

    # Unchunked reference.
    h_ref = h_base.clone().requires_grad_(True)
    with torch.no_grad():
        t_logits = draft.compute_softcapped_logits(t_out, lm_head)
        t_argmax = t_logits.argmax(dim=-1)
        t_probs = F.softmax(t_logits / 2.0, dim=-1)
    d_logits = draft.compute_softcapped_logits(h_ref, lm_head)
    ref_row = 0.7 * 4.0 * F.kl_div(F.log_softmax(d_logits / 2.0, dim=-1), t_probs, reduction="none").sum(dim=-1)
    ref_row = ref_row + 0.3 * F.cross_entropy(d_logits, t_argmax, reduction="none")
    ref_loss = (ref_row * weights).sum() / (weights.sum() * 2.0)
    ref_loss.backward()

    # Chunked (chunk_rows=4 -> 3 chunks: 4, 4, 3).
    h_chunked = h_base.clone().requires_grad_(True)
    chunked_val = compute_dspark_distill_loss_and_backward(
        draft=draft,
        draft_h_valid=h_chunked,
        target_out_h_valid=t_out,
        weights_valid=weights,
        lm_head_weight=lm_head,
        grad_accum=2,
        temperature=2.0,
        kl_weight=0.7,
        ce_weight=0.3,
        chunk_rows=4,
    )
    assert chunked_val == pytest.approx(float(ref_loss.item()), rel=1e-5, abs=1e-6)
    assert h_chunked.grad is not None and h_ref.grad is not None
    assert torch.allclose(h_chunked.grad, h_ref.grad, atol=1e-5, rtol=1e-5)


def test_two_phase_freeze_unfreeze_and_differential_lr_builder() -> None:
    torch = pytest.importorskip("torch")

    # Verify warmup_head_steps auto resolution.
    assert resolve_warmup_head_steps(800, -1) == 200
    assert resolve_warmup_head_steps(2000, -1) == 400
    assert resolve_warmup_head_steps(240, -1) == 100
    assert resolve_warmup_head_steps(150, -1) == 0
    assert resolve_warmup_head_steps(800, 0) == 0
    assert resolve_warmup_head_steps(800, 120) == 120
    assert resolve_warmup_head_steps(80, 120) == 80

    spec = _make_small_dspark_spec()
    draft = _build_dspark_torch_module(spec).to(device="cpu", dtype=torch.float32)
    all_names = [name for name, _ in draft.named_parameters()]
    assert len(all_names) == 54
    assert set(all_names) == set(expected_mtp_tensor_shapes(spec).keys())

    opt1, groups1, disp_lr1 = build_dspark_phase_optimizer(
        draft, phase=1, lr=3e-4, device=torch.device("cpu")
    )
    assert disp_lr1 == pytest.approx(1.0e-3)  # max(3e-4 * 3.0, 1e-3)
    assert len(groups1) == 1
    assert groups1[0]["base_lr"] == pytest.approx(1.0e-3)
    assert len(groups1[0]["params"]) == 17

    frozen_names = [n for n, p in draft.named_parameters() if not p.requires_grad]
    trainable_names = [n for n, p in draft.named_parameters() if p.requires_grad]
    assert len(frozen_names) == 37
    assert len(trainable_names) == 17
    assert all(is_dspark_backbone_param(n) for n in frozen_names)
    assert not any(is_dspark_backbone_param(n) for n in trainable_names)
    assert "markov_head.markov_w1.weight" in frozen_names
    assert "layers.0.self_attn.q_proj.weight" in frozen_names
    assert "layers.2.mlp.down_proj.weight" in frozen_names
    for must_train in (
        "fuse_weight",
        "mask_embed",
        "norm.weight",
        "layers.0.dflare_norm.weight",
        "layers.1.input_layernorm.weight",
        "layers.2.post_attention_layernorm.weight",
        "markov_head.dflare_norm.weight",
        "markov_head.rnn_proj.weight",
        "markov_head.rnn_proj.bias",
        "markov_head.hidden_out.weight",
        "markov_head.hidden_out.bias",
    ):
        assert must_train in trainable_names
    assert len(opt1.param_groups) == 1

    opt2, groups2, disp_lr2 = build_dspark_phase_optimizer(
        draft, phase=2, lr=3e-4, device=torch.device("cpu"), backbone_scale=0.2, head_scale=1.0
    )
    assert disp_lr2 == pytest.approx(3e-4)
    assert all(p.requires_grad for _, p in draft.named_parameters())
    assert len(groups2) == 2
    assert len(opt2.param_groups) == 2
    lrs_to_counts = {round(g["base_lr"], 10): len(g["params"]) for g in groups2}
    assert lrs_to_counts == {round(3e-4 * 0.2, 10): 37, round(3e-4, 10): 17}

    head_p, bb_p = configure_dspark_phase(draft, phase=1)
    assert len(head_p) == 17 and len(bb_p) == 37
    assert all(p.requires_grad for p in head_p)
    assert not any(p.requires_grad for p in bb_p)


def test_rich_mtp_selection_length_clustering_alignment_and_speculator_parity() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    # 1. Rich multi-token completion selection (85% rich >= 6 completion tokens, 15% short < 6).
    encoded_all = [
        {"input_ids": [1] * 20 + [10 + i] * 8, "labels": [-100] * 20 + [10 + i] * 8, "prompt_len": [20]}
        for i in range(100)
    ] + [
        {"input_ids": [1] * 20 + [5, 200010], "labels": [-100] * 20 + [5, 200010], "prompt_len": [20]}
        for _ in range(100)
    ]
    sel1, st1 = select_rich_mtp_examples(encoded_all, max_samples=40, rng=random.Random(7))
    sel2, st2 = select_rich_mtp_examples(encoded_all, max_samples=40, rng=random.Random(7))
    assert sel1 == sel2
    assert st1 == st2
    assert st1["selected_total"] == 40
    assert st1["selected_rich"] == 34  # 85% of 40
    assert st1["selected_short"] == 6  # 15% of 40

    # 2. Length-clustered block batching preserves all items and clusters similar context_lens.
    blocks = [(i, {"context_len": 10 + (i * 17) % 100}) for i in range(64)]
    batches = make_length_clustered_block_batches(blocks, batch_blocks=8, rng=random.Random(11), cluster_window_mult=8)
    flat = [item for chunk in batches for item in chunk]
    assert len(flat) == 64
    assert {idx for idx, _ in flat} == set(range(64))
    mean_spread = sum(
        max(b["context_len"] for _, b in ch) - min(b["context_len"] for _, b in ch) for ch in batches
    ) / len(batches)
    assert mean_spread < 25.0

    # 3. _slice_aligned_prefill_features handles normal order, reordered requests, and mismatch fallback.
    seqs = [[10, 11, 12], [20, 21], [30, 31, 32, 33]]
    feat_normal = torch.arange(9, dtype=torch.float32).view(9, 1, 1)
    ids_normal = torch.tensor([10, 11, 12, 20, 21, 30, 31, 32, 33], dtype=torch.long)
    out_normal = _slice_aligned_prefill_features([(feat_normal, ids_normal)], seqs)
    assert out_normal is not None
    assert [int(t[0, 0, 0].item()) for t in out_normal] == [0, 3, 5]

    # Reordered: seq2, seq0, seq1.
    ids_reord = torch.tensor([30, 31, 32, 33, 10, 11, 12, 20, 21], dtype=torch.long)
    out_reord = _slice_aligned_prefill_features([(feat_normal, ids_reord)], seqs)
    assert out_reord is not None
    assert [int(t[0, 0, 0].item()) for t in out_reord] == [4, 7, 0]
    assert [t.shape[0] for t in out_reord] == [3, 2, 4]

    # Mismatched ids -> returns None so caller falls back safely to single-sequence flush!
    ids_bad = torch.tensor([99, 99, 99, 20, 21, 30, 31, 32, 33], dtype=torch.long)
    assert _slice_aligned_prefill_features([(feat_normal, ids_bad)], seqs) is None

    # 4. _verify_inprocess_vllm_speculator_parity against a live mock Inkling2DSparkSpeculator.
    torch.manual_seed(55)
    spec = _make_small_dspark_spec()
    draft = _build_dspark_torch_module(spec).to(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        draft.fuse_weight.normal_(0.0, 0.3)
        draft.mask_embed.normal_(0.0, 0.2)
    stock_state = {k: v.detach().clone() for k, v in draft.state_dict().items()}
    embed_w = torch.randn((spec.padded_vocab_size, spec.hidden_size), dtype=torch.bfloat16)
    embed_norm_w = torch.ones((1, spec.hidden_size), dtype=torch.bfloat16)
    lm_head_w = torch.randn((spec.padded_vocab_size, spec.hidden_size), dtype=torch.bfloat16) * 0.3

    # Use a faithful mock exposing exact vLLM Inkling2DSparkSpeculator method signatures.
    class _FaithfulMockMarkov(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dflare_norm = types.SimpleNamespace(weight=draft.markov_head.dflare_norm.weight.detach().to(torch.bfloat16))
            self._src = draft.markov_head

        def context(self, hidden: torch.Tensor, f_rnn: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
            return [(hidden[s : s + 1], f_rnn) for s in range(hidden.shape[0])]

        def step(
            self, state: torch.Tensor, prev_tok: torch.Tensor, ctx_s: tuple[torch.Tensor, torch.Tensor]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sh_s, f_rnn = ctx_s
            new_state, delta_h = self._src.step(state.float(), prev_tok, sh_s.float(), f_rnn.float())
            bias = F.linear(delta_h.to(lm_head_w.dtype), lm_head_w)
            return new_state.to(torch.bfloat16), bias

    class _FaithfulMockDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.layers = [
                types.SimpleNamespace(dflare_norm=types.SimpleNamespace(weight=layer.dflare_norm.weight.detach().to(torch.bfloat16)))
                for layer in draft.layers
            ]
            self.markov_head = _FaithfulMockMarkov()

        def mix(self, features: torch.Tensor, row: int, norm: Any) -> torch.Tensor:
            t = features.view(features.shape[0], len(spec.target_layer_ids), spec.hidden_size)
            return draft.mix_features(t, row, norm.weight.float()).to(torch.bfloat16)

    class _FaithfulMockDSparkModel:
        def __init__(self) -> None:
            self.model = _FaithfulMockDecoder()

        def compute_f_rnn(self, features: torch.Tensor) -> torch.Tensor:
            return self.model.mix(features, -1, self.model.markov_head.dflare_norm)

        def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return F.linear(hidden.to(lm_head_w.dtype), lm_head_w)

        def markov_logits(self, base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            raw = (base_logits.float() + bias.float())
            out = spec.final_logit_softcapping * torch.tanh(raw / spec.final_logit_softcapping)
            return out[:, : spec.vocab_size].to(torch.bfloat16)

    mock_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            speculator=types.SimpleNamespace(model=_FaithfulMockDSparkModel())
        )
    )
    sample_feats = torch.randn((16, len(spec.target_layer_ids), spec.hidden_size), dtype=torch.bfloat16)
    sample_ex = {"input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], "prompt_len": [6]}
    parity = _verify_inprocess_vllm_speculator_parity(
        mock_worker,
        _build_dspark_torch_module(spec),
        stock_state,
        sample_feats,
        sample_ex,
        embed_w,
        embed_norm_w,
        lm_head_w,
        spec,
    )
    assert parity["verified"] is True
    assert parity["mix_max_diff"] < 0.05
    assert parity["f_rnn_max_diff"] < 0.05
    assert parity["logits_max_diff"] < 0.1
    assert parity["top1_match"] == pytest.approx(1.0)


def test_upsample_ct1_training_records_counts_max_rule_and_determinism() -> None:
    records = [
        # 0: plain English single-funder -> factor 1
        {"id": "en_plain", "category": "bare", "language": "en", "ct1_target": '[["NSF","DMS-1"]]'},
        # 1: multi-funder via category="assignment", English -> factor 3
        {"id": "assign_en", "category": "assignment", "language": "en", "ct1_target": '[["NIH","R01"],["NSF","DMS"]]'},
        # 2: multi-funder via CT1 string '"],["' + ';[[' -> factor 3
        {"id": "ct1_semi_mf", "category": "bare", "language": "english", "ct1_target": '[["A","1"],["B";[["2"]]]]'},
        # 3: multi-funder via real CT1 JSON with awards -> factor 3
        {"id": "ct1_json_mf", "source_bucket": "sft_rl_train", "statement_language": "en", "ct1_target": '[["NIH","R01"],["NSF","DMS"]]'},
        # 4: multi-funder WITHOUT awards -> factor 1
        {"id": "mf_no_awards", "category": "bare", "language": "en", "ct1_target": '[["NIH"],["NSF"]]'},
        # 5: non-English via category="topup_non_en" -> factor 2
        {"id": "topup_ne", "category": "topup_non_en", "language": "unknown", "ct1_target": '[["NSFC","621"]]'},
        # 6: non-English via language="zh" -> factor 2
        {"id": "zh_ne", "category": "bare", "language": "zh", "ct1_target": '[["NSFC","622"]]'},
        # 7: non-English via statement_language="ar" -> factor 2
        {"id": "ar_ne", "source_bucket": "multilingual", "statement_language": "ar", "ct1_target": "[]"},
        # 8: BOTH multi-funder AND non-English -> max(3, 2) = 3 (NOT 6!)
        {"id": "both_mf_ne", "category": "assignment", "language": "de", "ct1_target": '[["DFG","1"],["ERC","2"]]'},
    ]

    # Default factor=1 preserves exact input order and length.
    out_id, stats_id = upsample_ct1_training_records(records, upsample_multi_funder=1, upsample_non_en=1, seed=42)
    assert [r["id"] for r in out_id] == [r["id"] for r in records]
    assert stats_id["output_records"] == len(records)
    assert stats_id["added_records"] == 0

    out1, stats1 = upsample_ct1_training_records(records, upsample_multi_funder=3, upsample_non_en=2, seed=123)
    out2, stats2 = upsample_ct1_training_records(records, upsample_multi_funder=3, upsample_non_en=2, seed=123)
    assert out1 == out2
    assert stats1 == stats2

    counts: dict[str, int] = {}
    for row in out1:
        counts[row["id"]] = counts.get(row["id"], 0) + 1

    assert counts == {
        "en_plain": 1,
        "assign_en": 3,
        "ct1_semi_mf": 3,
        "ct1_json_mf": 3,
        "mf_no_awards": 1,
        "topup_ne": 2,
        "zh_ne": 2,
        "ar_ne": 2,
        "both_mf_ne": 3,  # max(3, 2) = 3, not product 6!
    }
    assert stats1["input_records"] == 9
    assert stats1["output_records"] == 20
    assert stats1["added_records"] == 11
    assert stats1["multi_funder_award_records"] == 4
    assert stats1["non_en_records"] == 4
    assert stats1["both_multi_funder_and_non_en_records"] == 1

    with pytest.raises(ValueError, match="upsample_multi_funder"):
        upsample_ct1_training_records(records, upsample_multi_funder=0)
    with pytest.raises(ValueError, match="upsample_non_en"):
        upsample_ct1_training_records(records, upsample_non_en=0)


def test_resume_adapter_cli_args_steps_zero_guard_and_window_planner_prompt_template(
    tmp_path: Path,
) -> None:
    # 1. train_and_export_ct1 CLI parser + --steps 0 guard.
    base_train_argv = [
        "--train-jsonl",
        "t.jsonl",
        "--val-jsonl",
        "v.jsonl",
        "--adapter-output-dir",
        "a",
        "--output-vllm-dir",
        "o",
    ]
    t_default = build_train_parser().parse_args(base_train_argv)
    assert t_default.resume_adapter_dir is None
    assert t_default.upsample_multi_funder == 1
    assert t_default.upsample_non_en == 1

    t_resumed = build_train_parser().parse_args(
        base_train_argv
        + [
            "--resume-adapter-dir",
            "/tmp/w5_adapter",
            "--steps",
            "0",
            "--upsample-multi-funder",
            "3",
            "--upsample-non-en",
            "2",
        ]
    )
    assert t_resumed.resume_adapter_dir == Path("/tmp/w5_adapter")
    assert t_resumed.steps == 0
    assert t_resumed.upsample_multi_funder == 3
    assert t_resumed.upsample_non_en == 2

    # 2. finetune_dspark_mtp CLI parser --warmup-head-steps.
    m_default = build_mtp_parser().parse_args(
        ["--ct1-vllm-dir", "m", "--train-jsonl", "t.jsonl", "--output-mtp-path", "out.safetensors"]
    )
    assert m_default.warmup_head_steps == -1
    m_custom = build_mtp_parser().parse_args(
        [
            "--ct1-vllm-dir",
            "m",
            "--train-jsonl",
            "t.jsonl",
            "--output-mtp-path",
            "out.safetensors",
            "--warmup-head-steps",
            "250",
        ]
    )
    assert m_custom.warmup_head_steps == 250

    # 3. run_ct1_pipeline_h200 CLI parser + --steps 0 guard.
    p_default = build_pipeline_parser().parse_args([])
    assert p_default.resume_adapter_dir is None
    assert p_default.upsample_multi_funder == 1
    assert p_default.upsample_non_en == 1
    assert p_default.mtp_warmup_head_steps == -1

    p_custom = build_pipeline_parser().parse_args(
        [
            "--resume-adapter-dir",
            str(tmp_path / "prev_adapter"),
            "--steps",
            "0",
            "--upsample-multi-funder",
            "3",
            "--upsample-non-en",
            "2",
            "--mtp-warmup-head-steps",
            "300",
        ]
    )
    assert p_custom.resume_adapter_dir == tmp_path / "prev_adapter"
    assert p_custom.steps == 0
    assert p_custom.upsample_multi_funder == 3
    assert p_custom.upsample_non_en == 2
    assert p_custom.mtp_warmup_head_steps == 300

    # validate_training_steps rejects steps=0 without resume_adapter_dir (unless merge_only=True).
    with pytest.raises(ValueError, match="resume-adapter-dir"):
        validate_training_steps(0, None)
    with pytest.raises(ValueError, match="non-negative"):
        validate_training_steps(-1, Path("/tmp/a"))
    validate_training_steps(0, Path("/tmp/a"))
    validate_training_steps(0, None, merge_only=True)

    # run_pipeline rejects --steps 0 without --resume-adapter-dir immediately.
    bad_args = build_pipeline_parser().parse_args(["--steps", "0", "--work-dir", str(tmp_path / "w")])
    with pytest.raises(ValueError, match="resume-adapter-dir"):
        run_pipeline(bad_args)

    # run_pipeline rejects --resume-adapter-dir missing adapter_config.json immediately.
    missing_cfg_dir = tmp_path / "empty_adapter"
    missing_cfg_dir.mkdir()
    missing_args = build_pipeline_parser().parse_args(
        ["--steps", "0", "--resume-adapter-dir", str(missing_cfg_dir), "--work-dir", str(tmp_path / "w2")]
    )
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        run_pipeline(missing_args)

    # 4. benchmark_prod_1000 passes prompt_template="ct1_b64" to WindowPlanner -> clamps max_tokens <= 1536!
    model_dir = tmp_path / "ct1_b64_model"
    model_dir.mkdir()
    (model_dir / "wire_codec.json").write_text(
        json.dumps({"wire_codec": "ct1", "prompt_template": "ct1_b64", "version": 1}),
        encoding="utf-8",
    )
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

    observed_max_tokens: list[int] = []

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

    class _InspectBackend:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                for req in batch.requests:
                    observed_max_tokens.append(req.max_tokens)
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

    benchmark_prod_1000(
        model_dir=model_dir,
        benchmark_parquet=bench_pq,
        max_rows=1,
        warmup_statements=1,
        backend_override=_InspectBackend(),
        token_encoder_override=_MockEncoder(),
    )
    assert observed_max_tokens
    assert all(mt <= 1536 for mt in observed_max_tokens)


def test_enforce_resumed_lora_trainable_re_enables_param_wrapper_expert_loras() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class _MockResumedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([nn.Module()])
            self.model.language_model.layers[0].mlp = nn.Module()
            self.model.language_model.layers[0].mlp.experts = nn.Module()
            self.model.language_model.layers[0].mlp.experts.lora_A = nn.Parameter(torch.zeros(2, 4), requires_grad=False)
            self.model.language_model.layers[0].mlp.experts.lora_B = nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            self.lm_head = nn.Module()
            self.lm_head.lora_A = nn.Parameter(torch.zeros(2, 4), requires_grad=True)
            self.lm_head.lora_B = nn.Parameter(torch.zeros(4, 2), requires_grad=True)

    resumed_m = _MockResumedModel()
    info_on = enforce_resumed_lora_trainable(resumed_m, is_trainable=True)
    assert info_on == {"total_lora_tensors": 4, "expert_lora_tensors": 2, "flipped_requires_grad_on": 2}
    assert resumed_m.model.language_model.layers[0].mlp.experts.lora_A.requires_grad is True
    assert resumed_m.model.language_model.layers[0].mlp.experts.lora_B.requires_grad is True
    assert resumed_m.base_weight.requires_grad is False

    info_off = enforce_resumed_lora_trainable(resumed_m, is_trainable=False)
    assert info_off["total_lora_tensors"] == 4
    assert all(not p.requires_grad for p in resumed_m.parameters())
