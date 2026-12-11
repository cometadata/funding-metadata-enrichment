"""Convert a 434-tensor Inkling 2 Mini Tinker LoRA export bit-for-bit into standard Hugging Face PEFT layout.

Produces the 386-tensor FP32 `adapter_model.safetensors` and `adapter_config.json` compatible with
stock `transformers==5.24.1` and `peft==0.22.0` (`AutoModelForImageTextToText` + `PeftModel.from_pretrained`
with `strict_adapter_check="error"`), as published in
`cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-peft`.

Layout mapping:
- 24 transformer layers x 6 attention projections (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `wr_du`, `gate_attn`)
  -> `base_model.model.model.language_model.layers.<i>.self_attn.<target>.lora_{A,B}.weight` (288 tensors)
- 24 transformer layers x 2 PEFT `ParamWrapper` MoE stacks (`target_parameters=["mlp.experts.gate_up_proj",
  "mlp.experts.down_proj"]`):
  - inner `mlp.experts.base_layer.lora_{A,B}.weight` (`gate_up_proj`, combining shared `w1`/`w3` `lora_A`
    expanded across `num_experts` and concatenated `[w1, w3]` `lora_B` permuted `(1, 2, 0)`) (48 tensors)
  - outer `mlp.experts.lora_{A,B}.weight` (`down_proj`, reshaping `w2` `lora_A` and expanding shared `w2`
    `lora_B` across `num_experts` permuted `(1, 2, 0)`) (48 tensors)
- `language_model.lm_head.lora_{A,B}.weight` -> `base_model.model.lm_head.lora_{A,B}.weight`, trimming
  zero-padded vocabulary rows beyond `valid_vocab_size` (`200058`) after verifying they are bitwise zero (2 tensors)
Total: 434 Tinker source tensors -> 386 standard PEFT FP32 tensors with zero numerical loss.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import struct
import warnings
from pathlib import Path

import torch
from safetensors import safe_open

BASE_REPO = "thinkingmachines/Inkling-2-Mini"
BASE_REV = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
WEIGHTS_FILENAME = "adapter_model.safetensors"
CONFIG_FILENAME = "adapter_config.json"
DEFAULT_UNPADDED_VOCAB_SIZE = 200058
DEFAULT_NUM_LAYERS = 24

# Ordered to match PEFT module traversal order on Inkling2LoopForConditionalGeneration.
ATTENTION_TARGETS: tuple[tuple[str, str], ...] = (
    ("wq_du", "q_proj.linear"),
    ("wk_dv", "k_proj.linear"),
    ("wv_dv", "v_proj.linear"),
    ("gate_attn", "o_proj.gate_proj"),
    ("wo_ud", "o_proj.linear"),
    ("wr_du", "relative_position_bias.linear"),
)
ATTENTION_MAP = dict(ATTENTION_TARGETS)
REVERSE_ATTENTION = {dst: src for src, dst in ATTENTION_TARGETS}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peft_config_dict(
    *,
    r: int = 64,
    lora_alpha: int = 32,
    base_repo: str = BASE_REPO,
    base_rev: str = BASE_REV,
) -> dict:
    target_modules = sorted({"lm_head"} | {f"self_attn.{dst}" for dst in ATTENTION_MAP.values()})
    return {
        "alora_invocation_tokens": None,
        "alpha_pattern": {},
        "arrow_config": None,
        "astra_config": None,
        "auto_mapping": None,
        "base_model_name_or_path": base_repo,
        "bias": "none",
        "corda_config": None,
        "ensure_weight_tying": False,
        "eva_config": None,
        "exclude_modules": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "kasa_config": None,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": lora_alpha,
        "lora_bias": False,
        "lora_dropout": 0.0,
        "lora_ga_config": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "monteclora_config": None,
        "peft_type": "LORA",
        "peft_version": "0.22.0",
        "qalora_group_size": 16,
        "r": r,
        "rank_pattern": {},
        "revision": base_rev,
        "target_modules": target_modules,
        "target_parameters": [
            "mlp.experts.gate_up_proj",
            "mlp.experts.down_proj",
        ],
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_bdlora": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
        "velora_config": None,
    }


def _discover_source_geometry(original) -> tuple[int, int, int]:
    """Infer `(num_layers, num_experts, rank)` directly from the Tinker safetensors keys and shapes."""
    layer_ids = {
        int(k.split(".")[2])
        for k in original.keys()
        if k.startswith("language_model.layers.")
    }
    num_layers = len(layer_ids)
    if layer_ids != set(range(num_layers)) or num_layers < 1:
        raise ValueError(f"Unexpected layer indices in Tinker adapter: {sorted(layer_ids)}")
    w1_b = original.get_slice("language_model.layers.0.mlp.experts.w1.lora_B.weight")
    w1_b_shape = tuple(w1_b.get_shape())
    if len(w1_b_shape) != 3:
        raise ValueError(f"Expected 3D expert lora_B tensor, got {w1_b_shape}")
    num_experts, _, rank = w1_b_shape
    return num_layers, num_experts, rank


def _build_target_specs(
    original,
    *,
    num_layers: int,
    num_experts: int,
    rank: int,
    valid_vocab_size: int,
) -> list[tuple[str, str, int | None, str, tuple[int, int]]]:
    """Return ordered `(peft_key, kind, layer, side, shape)` specs for all 386 PEFT tensors."""
    specs: list[tuple[str, str, int | None, str, tuple[int, int]]] = []
    for layer in range(num_layers):
        layer_prefix = f"base_model.model.model.language_model.layers.{layer}"
        for src_attn, dst_attn in ATTENTION_TARGETS:
            for side in ("A", "B"):
                t_shape = tuple(
                    original.get_slice(f"language_model.layers.{layer}.attn.{src_attn}.lora_{side}.weight").get_shape()
                )
                specs.append((
                    f"{layer_prefix}.self_attn.{dst_attn}.lora_{side}.weight",
                    f"attn:{src_attn}",
                    layer,
                    side,
                    (int(t_shape[0]), int(t_shape[1])),
                ))

        w2_a_shape = tuple(
            original.get_slice(f"language_model.layers.{layer}.mlp.experts.w2.lora_A.weight").get_shape()
        )
        w2_b_shape = tuple(
            original.get_slice(f"language_model.layers.{layer}.mlp.experts.w2.lora_B.weight").get_shape()
        )
        in_down = int(w2_a_shape[-1])
        out_down = int(w2_b_shape[1])
        specs.append((
            f"{layer_prefix}.mlp.experts.lora_A.weight",
            "experts:down_proj",
            layer,
            "A",
            (num_experts * rank, in_down),
        ))
        specs.append((
            f"{layer_prefix}.mlp.experts.lora_B.weight",
            "experts:down_proj",
            layer,
            "B",
            (out_down, rank * num_experts),
        ))

        w1_a_shape = tuple(
            original.get_slice(f"language_model.layers.{layer}.mlp.experts.w1.lora_A.weight").get_shape()
        )
        w1_b_shape = tuple(
            original.get_slice(f"language_model.layers.{layer}.mlp.experts.w1.lora_B.weight").get_shape()
        )
        w3_b_shape = tuple(
            original.get_slice(f"language_model.layers.{layer}.mlp.experts.w3.lora_B.weight").get_shape()
        )
        in_gate_up = int(w1_a_shape[-1])
        out_gate_up = int(w1_b_shape[1]) + int(w3_b_shape[1])
        specs.append((
            f"{layer_prefix}.mlp.experts.base_layer.lora_A.weight",
            "experts:gate_up_proj",
            layer,
            "A",
            (num_experts * rank, in_gate_up),
        ))
        specs.append((
            f"{layer_prefix}.mlp.experts.base_layer.lora_B.weight",
            "experts:gate_up_proj",
            layer,
            "B",
            (out_gate_up, rank * num_experts),
        ))

    head_a_shape = tuple(original.get_slice("language_model.lm_head.lora_A.weight").get_shape())
    head_b_shape = tuple(original.get_slice("language_model.lm_head.lora_B.weight").get_shape())
    if valid_vocab_size > int(head_b_shape[0]):
        raise ValueError(
            f"valid_vocab_size={valid_vocab_size} exceeds lm_head.lora_B rows={head_b_shape[0]}"
        )
    specs.append((
        "base_model.model.lm_head.lora_A.weight",
        "lm_head",
        None,
        "A",
        (int(head_a_shape[0]), int(head_a_shape[1])),
    ))
    specs.append((
        "base_model.model.lm_head.lora_B.weight",
        "lm_head",
        None,
        "B",
        (valid_vocab_size, int(head_b_shape[1])),
    ))
    return specs


def convert_tinker_to_peft(
    source_dir: Path,
    output_dir: Path,
    *,
    valid_vocab_size: int = DEFAULT_UNPADDED_VOCAB_SIZE,
    base_repo: str = BASE_REPO,
    base_rev: str = BASE_REV,
    expected_adapter_sha: str | None = None,
    expected_config_sha: str | None = None,
) -> dict:
    """Stream a Tinker LoRA directory into standard PEFT `adapter_model.safetensors` + `adapter_config.json`."""
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    src_weights = source_dir / WEIGHTS_FILENAME
    src_config = source_dir / CONFIG_FILENAME
    if expected_adapter_sha and digest(src_weights) != expected_adapter_sha:
        raise ValueError(f"Source {WEIGHTS_FILENAME} SHA-256 mismatch")
    if expected_config_sha and digest(src_config) != expected_config_sha:
        raise ValueError(f"Source {CONFIG_FILENAME} SHA-256 mismatch")

    tinker_cfg = json.loads(src_config.read_bytes())
    lora_alpha = int(tinker_cfg["lora_alpha"])
    cfg_rank = int(tinker_cfg["r"])

    consumed: set[str] = set()
    with safe_open(src_weights, framework="pt") as original:
        num_layers, num_experts, rank = _discover_source_geometry(original)
        if rank != cfg_rank:
            raise ValueError(f"Config rank {cfg_rank} != tensor rank {rank}")

        specs = _build_target_specs(
            original,
            num_layers=num_layers,
            num_experts=num_experts,
            rank=rank,
            valid_vocab_size=valid_vocab_size,
        )

        def get(prefix: str, side: str) -> torch.Tensor:
            key = f"language_model.{prefix}.lora_{side}.weight"
            consumed.add(key)
            return original.get_tensor(key).to(torch.float32)

        def materialize(kind: str, layer: int | None, side: str, shape: tuple[int, int]) -> torch.Tensor:
            if kind == "lm_head":
                value = get("lm_head", side)
                if side == "B":
                    tail = value[shape[0] :]
                    if torch.count_nonzero(tail.view(torch.int32)).item() != 0:
                        raise ValueError("Non-zero values found in padded lm_head.lora_B rows")
                    value = value[: shape[0]]
                return value
            assert layer is not None
            if kind.startswith("attn:"):
                src_attn = kind.split(":", 1)[1]
                return get(f"layers.{layer}.attn.{src_attn}", side)
            prefix = f"layers.{layer}.mlp.experts."
            if kind == "experts:gate_up_proj":
                w1 = get(prefix + "w1", side)
                w3 = get(prefix + "w3", side)
                if side == "A":
                    if not torch.equal(w1.view(torch.int32), w3.view(torch.int32)):
                        raise ValueError(f"Layer {layer} w1 and w3 do not share identical lora_A")
                    return w1.expand(num_experts, -1, -1).reshape(shape)
                values = torch.cat([w1, w3], dim=1)
                return values.permute(1, 2, 0).contiguous().reshape(shape)
            if kind == "experts:down_proj":
                values = get(prefix + "w2", side)
                if side == "A":
                    return values.expand(num_experts, -1, -1).reshape(shape)
                values = values.expand(num_experts, -1, -1)
                return values.permute(1, 2, 0).contiguous().reshape(shape)
            raise ValueError(f"Unknown target kind: {kind}")

        header: dict = {"__metadata__": {"format": "pt"}}
        offset = 0
        for peft_key, _, _, _, shape in specs:
            start = offset
            offset += shape[0] * shape[1] * 4
            header[peft_key] = {"dtype": "F32", "shape": list(shape), "data_offsets": [start, offset]}
        raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
        raw_header += b" " * (-len(raw_header) % 8)

        output_dir.mkdir(parents=True, exist_ok=True)
        staging = output_dir / (WEIGHTS_FILENAME + ".tmp")
        with staging.open("wb") as stream:
            stream.write(struct.pack("<Q", len(raw_header)))
            stream.write(raw_header)
            for idx, (peft_key, kind, layer, side, shape) in enumerate(specs, 1):
                tensor = materialize(kind, layer, side, shape)
                if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
                    raise ValueError(f"Invalid materialized tensor for {peft_key}: {tensor.shape} {tensor.dtype}")
                contig = tensor.contiguous().cpu()
                stream.write(ctypes.string_at(contig.data_ptr(), contig.nbytes))
                if idx % 96 == 0:
                    print(f"Wrote {idx}/{len(specs)} PEFT tensors", flush=True)

        expected_src_count = 16 * num_layers + 2 + 2 * num_layers
        if consumed != set(original.keys()) or len(consumed) != expected_src_count:
            raise ValueError(f"Incomplete source consumption: {len(consumed)} vs {len(original.keys())}")
        if staging.stat().st_size != 8 + len(raw_header) + offset:
            raise ValueError("Unexpected output safetensors byte length")
        staging.replace(output_dir / WEIGHTS_FILENAME)

    cfg_dict = peft_config_dict(r=rank, lora_alpha=lora_alpha, base_repo=base_repo, base_rev=base_rev)
    (output_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    return {
        "source_tensors": len(consumed),
        "peft_tensors": len(specs),
        "num_layers": num_layers,
        "num_experts": num_experts,
        "rank": rank,
        "lora_alpha": lora_alpha,
        "valid_vocab_size": valid_vocab_size,
        "adapter_bytes": (output_dir / WEIGHTS_FILENAME).stat().st_size,
        "adapter_sha256": digest(output_dir / WEIGHTS_FILENAME),
        "config_sha256": digest(output_dir / CONFIG_FILENAME),
    }


def verify_peft_tensors_bitwise(source_dir: Path, peft_dir: Path) -> dict:
    """Bitwise FP32 verification of every converted PEFT tensor against the Tinker source export."""
    checked_src: set[str] = set()
    checked_dst: set[str] = set()

    def assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
        a32 = a.to(torch.float32).expand_as(b)
        b32 = b.to(torch.float32)
        if not torch.equal(a32.contiguous().view(torch.int32), b32.contiguous().view(torch.int32)):
            raise ValueError(f"FP32 bitwise mismatch on {label}")

    with (
        safe_open(source_dir / WEIGHTS_FILENAME, framework="pt") as src,
        safe_open(peft_dir / WEIGHTS_FILENAME, framework="pt") as dst,
    ):
        num_layers, num_experts, rank = _discover_source_geometry(src)

        def get_src(path: str, side: str) -> torch.Tensor:
            key = f"language_model.{path}.lora_{side}.weight"
            checked_src.add(key)
            return src.get_tensor(key).to(torch.float32)

        def get_dst(path: str, side: str) -> torch.Tensor:
            key = f"{path}.lora_{side}.weight"
            checked_dst.add(key)
            return dst.get_tensor(key)

        for layer in range(num_layers):
            src_prefix = f"layers.{layer}."
            dst_prefix = f"base_model.model.model.language_model.layers.{layer}."
            for src_attn, dst_attn in ATTENTION_TARGETS:
                for side in ("A", "B"):
                    assert_bitwise_equal(
                        get_src(f"{src_prefix}attn.{src_attn}", side),
                        get_dst(f"{dst_prefix}self_attn.{dst_attn}", side),
                        f"layer {layer} {dst_attn} {side}",
                    )

            # Outer ParamWrapper: down_proj (w2)
            down_a = get_dst(f"{dst_prefix}mlp.experts", "A").view(num_experts, rank, -1)
            down_b = get_dst(f"{dst_prefix}mlp.experts", "B").view(-1, rank, num_experts).permute(2, 0, 1)
            assert_bitwise_equal(get_src(f"{src_prefix}mlp.experts.w2", "A"), down_a, f"layer {layer} w2 A")
            assert_bitwise_equal(get_src(f"{src_prefix}mlp.experts.w2", "B"), down_b, f"layer {layer} w2 B")

            # Inner ParamWrapper: gate_up_proj ([w1, w3])
            gu_a = get_dst(f"{dst_prefix}mlp.experts.base_layer", "A").view(num_experts, rank, -1)
            gu_b = get_dst(f"{dst_prefix}mlp.experts.base_layer", "B").view(-1, rank, num_experts).permute(2, 0, 1)
            half = gu_b.shape[1] // 2
            for j, proj in enumerate(("w1", "w3")):
                assert_bitwise_equal(get_src(f"{src_prefix}mlp.experts.{proj}", "A"), gu_a, f"layer {layer} {proj} A")
                assert_bitwise_equal(
                    get_src(f"{src_prefix}mlp.experts.{proj}", "B"),
                    gu_b[:, j * half : (j + 1) * half],
                    f"layer {layer} {proj} B",
                )

        assert_bitwise_equal(
            get_src("lm_head", "A"),
            get_dst("base_model.model.lm_head", "A"),
            "lm_head A",
        )
        dst_hb = get_dst("base_model.model.lm_head", "B")
        src_hb = get_src("lm_head", "B")
        assert_bitwise_equal(src_hb[: len(dst_hb)], dst_hb, "lm_head B")
        if torch.count_nonzero(src_hb[len(dst_hb) :].view(torch.int32)).item() != 0:
            raise ValueError("Padded tail of source lm_head.lora_B is non-zero")

        if checked_src != set(src.keys()):
            raise ValueError(f"Unchecked source tensors: {set(src.keys()) - checked_src}")
        if checked_dst != set(dst.keys()):
            raise ValueError(f"Unchecked PEFT tensors: {set(dst.keys()) - checked_dst}")

    return {
        "source_tensors_verified_bitwise": len(checked_src),
        "peft_tensors_verified_bitwise": len(checked_dst),
        "valid_vocab_size": int(len(dst_hb)),
        "padded_head_rows_zero_bits": int(len(src_hb) - len(dst_hb)),
    }


def verify_peft_strict_load(
    source_dir: Path,
    peft_dir: Path,
    *,
    base_config_path: str | Path | None = None,
) -> dict:
    """Load `peft_dir` into stock `PeftModel.from_pretrained(..., strict_adapter_check='error')` on CPU."""
    import peft
    import transformers
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText

    if base_config_path is None:
        base_config_path = Path(hf_hub_download(BASE_REPO, "config.json", revision=BASE_REV)).parent

    cfg = AutoConfig.from_pretrained(base_config_path)
    cfg._name_or_path = BASE_REPO
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)

    cpu_scalar = torch.zeros((), dtype=torch.float32)
    num_layers = cfg.text_config.num_hidden_layers
    wanted = {"lm_head.weight"}
    for idx in range(num_layers):
        prefix = f"model.language_model.layers.{idx}."
        wanted.update(prefix + "self_attn." + dst + ".weight" for dst in ATTENTION_MAP.values())
        wanted.update(prefix + "mlp.experts." + param for param in ("gate_up_proj", "down_proj"))
    for param_path in wanted:
        param = model.get_parameter(param_path)
        mod_path, attr_name = param_path.rsplit(".", 1)
        setattr(
            model.get_submodule(mod_path),
            attr_name,
            torch.nn.Parameter(cpu_scalar.expand(param.shape), requires_grad=False),
        )

    with warnings.catch_warnings(record=True) as caught:
        wrapped = PeftModel.from_pretrained(
            model,
            str(peft_dir),
            strict_adapter_check="error",
            torch_device="cpu",
            low_cpu_mem_usage=True,
        )

    factors = {k: v.detach() for k, v in wrapped.named_parameters() if ".lora_" in k}
    bitwise = verify_peft_tensors_bitwise(source_dir, peft_dir)
    if len(factors) != bitwise["peft_tensors_verified_bitwise"]:
        raise ValueError(f"Loaded factor count mismatch: {len(factors)}")
    return {
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "architecture": type(wrapped.get_base_model()).__name__,
        "strict_adapter_check": "error",
        "warnings": [str(w.message) for w in caught],
        **bitwise,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Input Tinker LoRA adapter directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output PEFT adapter directory.")
    parser.add_argument("--valid-vocab-size", type=int, default=DEFAULT_UNPADDED_VOCAB_SIZE)
    parser.add_argument("--expected-adapter-sha", default=None)
    parser.add_argument("--expected-config-sha", default=None)
    parser.add_argument("--base-config", type=Path, default=None, help="Optional local Inkling base config dir.")
    parser.add_argument(
        "--strict-peft-load",
        action="store_true",
        help="Also run PeftModel.from_pretrained(..., strict_adapter_check='error') when peft 0.22 / transformers 5.24 are installed.",
    )
    args = parser.parse_args()

    converted = convert_tinker_to_peft(
        args.adapter_dir,
        args.output,
        valid_vocab_size=args.valid_vocab_size,
        expected_adapter_sha=args.expected_adapter_sha,
        expected_config_sha=args.expected_config_sha,
    )
    bitwise = verify_peft_tensors_bitwise(args.adapter_dir, args.output)
    report = {**converted, **bitwise}
    if args.strict_peft_load:
        report["strict_load"] = verify_peft_strict_load(
            args.adapter_dir, args.output, base_config_path=args.base_config
        )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
