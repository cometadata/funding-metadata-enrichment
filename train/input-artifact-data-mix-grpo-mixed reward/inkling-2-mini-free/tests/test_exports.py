"""Unit tests for 1x32 UE8M0 MXFP8 vLLM quantization and lossless Tinker-to-PEFT conversion."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import export_peft
import export_vllm


def _write_synthetic_tinker_adapter(
    directory: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 4,
    rank: int = 8,
    hidden: int = 16,
    ffn: int = 12,
    valid_vocab: int = 20,
    padded_vocab: int = 24,
    corrupt_padded_tail: bool = False,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    attn_outs = {
        "wq_du": (hidden, 24),
        "wk_dv": (hidden, 8),
        "wv_dv": (hidden, 8),
        "gate_attn": (hidden, 24),
        "wo_ud": (24, hidden),
        "wr_du": (hidden, 6),
    }
    for layer in range(num_layers):
        for proj, (in_dim, out_dim) in attn_outs.items():
            tensors[f"language_model.layers.{layer}.attn.{proj}.lora_A.weight"] = torch.randn(
                rank, in_dim, generator=gen, dtype=torch.float32
            )
            tensors[f"language_model.layers.{layer}.attn.{proj}.lora_B.weight"] = torch.randn(
                out_dim, rank, generator=gen, dtype=torch.float32
            )
        shared_w13_a = torch.randn(1, rank, hidden, generator=gen, dtype=torch.float32)
        tensors[f"language_model.layers.{layer}.mlp.experts.w1.lora_A.weight"] = shared_w13_a.clone()
        tensors[f"language_model.layers.{layer}.mlp.experts.w3.lora_A.weight"] = shared_w13_a.clone()
        tensors[f"language_model.layers.{layer}.mlp.experts.w1.lora_B.weight"] = torch.randn(
            num_experts, ffn, rank, generator=gen, dtype=torch.float32
        )
        tensors[f"language_model.layers.{layer}.mlp.experts.w3.lora_B.weight"] = torch.randn(
            num_experts, ffn, rank, generator=gen, dtype=torch.float32
        )
        tensors[f"language_model.layers.{layer}.mlp.experts.w2.lora_A.weight"] = torch.randn(
            num_experts, rank, ffn, generator=gen, dtype=torch.float32
        )
        tensors[f"language_model.layers.{layer}.mlp.experts.w2.lora_B.weight"] = torch.randn(
            1, hidden, rank, generator=gen, dtype=torch.float32
        )

    tensors["language_model.lm_head.lora_A.weight"] = torch.randn(
        rank, hidden, generator=gen, dtype=torch.float32
    )
    head_b = torch.zeros(padded_vocab, rank, dtype=torch.float32)
    head_b[:valid_vocab] = torch.randn(valid_vocab, rank, generator=gen, dtype=torch.float32)
    if corrupt_padded_tail:
        head_b[valid_vocab, 0] = 1.0
    tensors["language_model.lm_head.lora_B.weight"] = head_b

    save_file(tensors, directory / "adapter_model.safetensors")
    (directory / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": 4, "peft_type": "LORA"}) + "\n",
        encoding="utf-8",
    )


class TestVllmMxfp8Export(unittest.TestCase):
    def test_1x32_beats_32x32_tile_scaling_and_handles_zeros(self):
        torch.manual_seed(0)
        weight = torch.randn(2, 64, 128, dtype=torch.float32) * 0.01
        weight[:, 0, :32] = 500.0
        weight[:, 32, :32] = 0.0

        q_1x32, s_1x32 = export_vllm.encode_mxfp8(weight)
        self.assertEqual(q_1x32.shape, weight.shape)
        self.assertEqual(s_1x32.shape, (2, 64, 4))
        self.assertEqual(q_1x32.dtype, export_vllm.E4M3)
        self.assertEqual(s_1x32.dtype, torch.uint8)
        self.assertNotEqual(int(s_1x32[0, 0, 0]), int(s_1x32[0, 1, 0]))
        rec_1x32 = export_vllm.decode_mxfp8(q_1x32, s_1x32)
        self.assertTrue(rec_1x32.isfinite().all())
        self.assertTrue((rec_1x32[:, 32, :32] == 0).all())

        tiles = weight.reshape(weight.shape[0], weight.shape[1] // 32, 32, -1, 32)
        peak = tiles.abs().amax(dim=(2, 4), keepdim=True)
        exp = torch.ceil(torch.log2(peak.clamp(min=1e-38) / 448)).clamp(-126, 127)
        q_32x32 = (tiles / torch.exp2(exp)).clamp(-448, 448).to(export_vllm.E4M3).reshape_as(weight)
        s_32x32 = (exp + 127).to(torch.uint8).expand(-1, -1, 32, -1, -1).reshape(*weight.shape[:-1], -1)
        rec_32x32 = export_vllm.decode_mxfp8(q_32x32, s_32x32)

        err_1x32 = (weight[:, 1:32, :32] - rec_1x32[:, 1:32, :32]).abs().mean().item()
        err_32x32 = (weight[:, 1:32, :32] - rec_32x32[:, 1:32, :32]).abs().mean().item()
        self.assertLess(err_1x32, err_32x32 * 0.25)


class TestPeftExport(unittest.TestCase):
    def test_convert_and_verify_bitwise_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tinker"
            dst = Path(tmp) / "peft"
            _write_synthetic_tinker_adapter(src, num_layers=2, num_experts=4, rank=8, valid_vocab=20, padded_vocab=24)

            converted = export_peft.convert_tinker_to_peft(src, dst, valid_vocab_size=20)
            # 2 layers * 18 source tensors + 2 head tensors = 38; 2 layers * 16 PEFT tensors + 2 head = 34
            self.assertEqual(converted["source_tensors"], 38)
            self.assertEqual(converted["peft_tensors"], 34)

            bitwise = export_peft.verify_peft_tensors_bitwise(src, dst)
            self.assertEqual(bitwise["source_tensors_verified_bitwise"], 38)
            self.assertEqual(bitwise["peft_tensors_verified_bitwise"], 34)
            self.assertEqual(bitwise["padded_head_rows_zero_bits"], 4)

            cfg = json.loads((dst / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["target_parameters"], ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
            self.assertIn("lm_head", cfg["target_modules"])
            self.assertIn("self_attn.relative_position_bias.linear", cfg["target_modules"])

    def test_rejects_nonzero_padded_lm_head_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "tinker_bad"
            dst = Path(tmp) / "peft_bad"
            _write_synthetic_tinker_adapter(src, valid_vocab=20, padded_vocab=24, corrupt_padded_tail=True)
            with self.assertRaises(ValueError):
                export_peft.convert_tinker_to_peft(src, dst, valid_vocab_size=20)


if __name__ == "__main__":
    unittest.main()
