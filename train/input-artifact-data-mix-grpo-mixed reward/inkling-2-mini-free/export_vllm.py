"""Merge an Inkling 2 Mini Tinker LoRA export into a standalone 25-shard 1x32 UE8M0 MXFP8 vLLM checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
BASE = "thinkingmachines/Inkling-2-Mini"
BASE_REV = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
MODEL = Path("/tmp/inkling-funding")
E4M3 = torch.float8_e4m3fn
ATTENTION = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode_nvfp4(packed: torch.Tensor, scales: torch.Tensor, outer: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    values = levels[(codes & 7).long()] * (1 - 2 * (codes >> 3).float())
    return (
        values.unflatten(-1, (-1, 16))
        * scales.float().unsqueeze(-1)
        * outer.reshape(-1, 1, 1, 1)
    ).flatten(-2)


def decode_mxfp8(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    scale = torch.exp2(scales.float() - 127)
    return (weight.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)


def encode_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute an independent UE8M0 power-of-two scale per 1 x 32 row block (`weight_block_size: [1, 32]`)."""
    blocks = weight.reshape(*weight.shape[:-1], -1, 32)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(peak.clamp(min=1e-38) / 448)).clamp(-126, 127)
    scaled = blocks / torch.exp2(exponent)
    weights = scaled.clamp(-448, 448).to(E4M3).reshape_as(weight)
    scales = (exponent + 127).to(torch.uint8).squeeze(-1)
    return weights, scales


def expert_delta(factors: list[tuple[torch.Tensor, torch.Tensor]], start: int, end: int) -> torch.Tensor:
    def batch(tensor: torch.Tensor) -> torch.Tensor:
        return tensor if len(tensor) == 1 else tensor[start:end]

    updates = [batch(b) @ batch(a) for a, b in factors]
    if len(updates) == 1:
        return updates[0]
    # On disk w13 alternates a gate row from w1 and an up row from w3.
    return torch.stack(updates, dim=2).flatten(1, 2)


def merge_experts(
    base,
    key: str,
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    multiplier: float,
) -> dict[str, torch.Tensor]:
    original = base.get_tensor(key)
    scales = base.get_tensor(key + "_scale")
    nvfp4 = original.dtype == torch.uint8
    if nvfp4:
        outer = base.get_tensor(key + "_amax") / base.get_tensor(key + "_outer_scale_denominator")
    else:
        assert original.dtype == E4M3 and scales.dtype == torch.uint8
    experts, rows, width = original.shape
    width *= 2 if nvfp4 else 1
    weights = torch.empty((experts, rows, width), dtype=E4M3)
    block_scales = torch.empty((experts, rows, width // 32), dtype=torch.uint8)
    for start in range(0, experts, 4):
        end = min(start + 4, experts)
        value, scale = original[start:end].cuda(), scales[start:end].cuda()
        if nvfp4:
            value = decode_nvfp4(value, scale, outer[start:end].cuda())
        else:
            value = decode_mxfp8(value, scale)
        delta = expert_delta(factors, start, end)
        assert delta.shape == value.shape
        value.add_(delta, alpha=multiplier)
        if not value.isfinite().all():
            raise ValueError(f"Nonfinite merged expert in {key}")
        weight, scale = encode_mxfp8(value)
        weights[start:end].copy_(weight)
        block_scales[start:end].copy_(scale)
    return {key: weights, key + "_scale": block_scales}


def merge_dense(
    weight: torch.Tensor,
    factors: tuple[torch.Tensor, torch.Tensor],
    multiplier: float,
) -> torch.Tensor:
    a, b = factors
    if weight.shape != (b.shape[0], a.shape[1]) or weight.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected dense projection {weight.shape}, {a.shape}, {b.shape}")
    result = torch.empty_like(weight)
    for start in range(0, len(b), 4096):
        end = min(start + 4096, len(b))
        merged = torch.addmm(weight[start:end].cuda().float(), b[start:end], a, alpha=multiplier)
        if not merged.isfinite().all():
            raise ValueError("Nonfinite merged dense weight")
        result[start:end].copy_(merged.to(weight.dtype))
    return result


def convert(
    base_path: Path,
    adapter_path: Path,
    output: Path,
    *,
    expected_adapter_sha: str | None = None,
    expected_config_sha: str | None = None,
    bundle_native_tokenizer: bool = True,
    register_native_auto_map: bool = False,
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    adapter_file = adapter_path / "adapter_model.safetensors"
    config_file = adapter_path / "adapter_config.json"
    if expected_adapter_sha and digest(adapter_file) != expected_adapter_sha:
        raise ValueError("Adapter safetensors SHA-256 differs from expected digest")
    if expected_config_sha and digest(config_file) != expected_config_sha:
        raise ValueError("Adapter config SHA-256 differs from expected digest")

    lora = json.loads(config_file.read_bytes())
    multiplier = lora["lora_alpha"] / lora["r"]
    qconfig = json.loads((base_path / "hf_quant_config.json").read_bytes())
    groups = qconfig["model"]["parameter_groups"]
    nv = next(g for g in groups if g["compute_dtype"] == "nvfp4")
    mx = next(g for g in groups if g["compute_dtype"] == "mxfp8")
    old_nv = set(nv["tensors"])
    mx["tensors"] = sorted([*nv["tensors"], *mx["tensors"]])
    groups.remove(nv)

    index = json.loads((base_path / "model.safetensors.index.json").read_bytes())
    (source_shard,) = set(index["weight_map"].values())
    mapping: dict[str, str] = {}
    total_bytes = 0

    def save(shard: int, tensors: dict[str, torch.Tensor]) -> None:
        nonlocal total_bytes
        filename = f"model-{shard:05d}-of-00025.safetensors"
        assert not mapping.keys() & tensors.keys()
        save_file(tensors, output / filename, metadata={"format": "pt"})
        mapping.update(dict.fromkeys(tensors, filename))
        total_bytes += sum(t.nbytes for t in tensors.values())

    with (
        safe_open(adapter_file, framework="pt") as adapter,
        safe_open(base_path / source_shard, framework="pt") as base,
    ):
        consumed: set[str] = set()

        def pair(module: str) -> tuple[torch.Tensor, torch.Tensor]:
            keys = [f"language_model.{module}.lora_{side}.weight" for side in "AB"]
            assert not consumed.intersection(keys)
            consumed.update(keys)
            return tuple(adapter.get_tensor(k).cuda().float() for k in keys)  # type: ignore[return-value]

        omitted = {key + suffix for key in old_nv for suffix in ("_amax", "_outer_scale_denominator")}
        for layer in range(24):
            prefix = f"model.llm.layers.{layer}."
            tensors = {
                key: base.get_tensor(key)
                for key in base.keys()
                if key.startswith(prefix) and key not in omitted
            }
            for proj in ATTENTION:
                key = prefix + f"attn.{proj}.weight"
                tensors[key] = merge_dense(tensors[key], pair(f"layers.{layer}.attn.{proj}"), multiplier)
            for fused, projects in (("w13", ("w1", "w3")), ("w2", ("w2",))):
                key = prefix + f"mlp.experts.{fused}_weight"
                factors = [pair(f"layers.{layer}.mlp.experts.{p}") for p in projects]
                tensors.update(merge_experts(base, key, factors, multiplier))
            save(layer + 1, tensors)
            del tensors
            print(f"Merged layer {layer + 1}/24", flush=True)

        tensors = {key: base.get_tensor(key) for key in base.keys() if not key.startswith("model.llm.layers.")}
        tensors["model.llm.unembed.weight"] = merge_dense(
            tensors["model.llm.unembed.weight"], pair("lm_head"), multiplier
        )
        save(25, tensors)
        if consumed != set(adapter.keys()) or len(consumed) != 434:
            raise ValueError("Incomplete adapter merge")
        if set(mapping) != set(base.keys()) - omitted:
            raise ValueError("Incomplete base checkpoint")

    out_index = {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(mapping.items()))}
    (output / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2) + "\n", encoding="utf-8")
    (output / "hf_quant_config.json").write_text(json.dumps(qconfig, indent=2) + "\n", encoding="utf-8")
    config = json.loads((base_path / "config.json").read_bytes())
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "scale_fmt": "ue8m0",
        "modules_to_not_convert": ["model.llm.unembed", "model.visual", "model.llm.layers.*.attn.*"],
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name in (
        "generation_config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "mtp.safetensors",
        "tiktoken/tokenizer.model",
    ):
        (output / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(base_path / name, output / name)

    native_tok = HERE / "tokenization_h200k_native.py"
    if bundle_native_tokenizer and native_tok.is_file():
        shutil.copyfile(native_tok, output / "tokenization_h200k_native.py")
        if register_native_auto_map:
            tok_cfg_path = output / "tokenizer_config.json"
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            tok_cfg["tokenizer_class"] = "NativeH200kTokenizer"
            tok_cfg["auto_map"] = {
                "AutoTokenizer": ["tokenization_h200k_native.NativeH200kTokenizer", None]
            }
            tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Local Tinker LoRA adapter directory.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional local Inkling 2 Mini base directory.")
    parser.add_argument("--output", type=Path, default=MODEL, help="Output vLLM checkpoint directory.")
    parser.add_argument("--expected-adapter-sha", default=None)
    parser.add_argument("--expected-config-sha", default=None)
    parser.add_argument(
        "--use-native-tokenizer",
        action="store_true",
        help="Register NativeH200kTokenizer in tokenizer_config.json auto_map.",
    )
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    base = args.base_dir or Path(
        snapshot_download(
            BASE,
            revision=BASE_REV,
            ignore_patterns=[".eval_results/*", ".gitattributes", "README.md"],
        )
    )
    convert(
        base,
        args.adapter_dir,
        args.output,
        expected_adapter_sha=args.expected_adapter_sha,
        expected_config_sha=args.expected_config_sha,
        bundle_native_tokenizer=True,
        register_native_auto_map=args.use_native_tokenizer,
    )


if __name__ == "__main__":
    main()
