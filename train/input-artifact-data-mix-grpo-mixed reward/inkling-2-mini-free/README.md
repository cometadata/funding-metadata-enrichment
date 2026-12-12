# Multilingual funding extraction with Inkling 2 Mini

This directory contains the production 24-language supervised fine-tuning, mixed-reward GRPO, evaluation, and checkpoint export setup for Inkling 2 Mini on Tinker's free tier, `thinkingmachines/Inkling-2-Mini:peft:65536:free`.

## Published checkpoints

- Standalone `1 x 32` UE8M0 MXFP8 vLLM checkpoint: [cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant](https://huggingface.co/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant)
- Native 434-tensor rank-64 Tinker LoRA adapter: [tinker-adapter-v5 branch](https://huggingface.co/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant/tree/tinker-adapter-v5)
- Standard 386-tensor Hugging Face PEFT adapter: [cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-peft](https://huggingface.co/cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-peft)
- Pinned base multilingual dataset: [cometadata/funding-entity-extraction-dataset-mix-multi-format-multilingual](https://huggingface.co/datasets/cometadata/funding-entity-extraction-dataset-mix-multi-format-multilingual/tree/801a3651ff01129f98bde857129795ec263cde9f)

## Module overview

- `prepare.py`: Builds paper-disjoint SFT, GRPO, and held-out benchmark JSONL splits with transitive union-find deduplication, canonical JSON key ordering, and script-aware degradation via `make_variants.py`. Runs directly from Hugging Face Hub, and layers in the 20-language OpenAlex top-up plus `topup_multilingual` benchmarks when `--topup-dir` or `FUNDING_TOPUP_DIR` is supplied.
- `train.py`: Enforces `thinkingmachines/Inkling-2-Mini:peft:65536:free` across all trainers and samplers under an exclusive `tinker.lock`, runs token-budget and reward-replay `preflight`, trains 1-epoch compact-JSON SFT at `lr=5.4e-4` with per-stratum held-out NLL selection, runs 1-epoch precision-first F0.5 GRPO with `w_funder=0.50`, `w_id_hier=0.45`, `flat_id_weight=0.05`, `beta=0.5`, `kl=0.03`, and `temp=0.8`, verifies `$0.00` token charges, exports the winning adapter, and samples all held-out benchmarks.
- `evaluate.py`: Computes historical hierarchical metrics across `permissive`, `balanced`, and `strict` modes, Unicode and CJK hierarchical metrics in `unicode_balanced` mode, 470-paper focal `award_ownership` exact owner-set and link F1, and 5,000-sample paper-cluster paired bootstrap 95% confidence intervals.
- `export_adapter.py`: Streams and age-decrypts the winning 434-tensor rank-64 Tinker LoRA adapter into local safetensors with SHA-256 verification.
- `export_peft.py`: Converts the 434-tensor Tinker LoRA export bit-for-bit in FP32 into the 386-tensor layout expected by stock `transformers==5.24.1` and `peft==0.22.0`, targeting attention and `lm_head` modules alongside `mlp.experts.gate_up_proj` and `mlp.experts.down_proj` parameters, with bitwise CPU verification.
- `export_vllm.py` and `tokenization_h200k_native.py`: Merges all 217 LoRA updates into `thinkingmachines/Inkling-2-Mini` with `1 x 32` per-row UE8M0 MXFP8 expert scaling matching `weight_block_size: [1, 32]`.
- `release_hub.py`: Stages native Tinker adapters onto Hugging Face branches, builds PEFT releases, submits `rtx-pro-6000` vLLM merge and `vllm serve` smoke-test jobs, and verifies published Hub commits.

## Training and evaluation

Install dependencies and run the stages sequentially from the repository root:

```sh
recipe='train/input-artifact-data-mix-grpo-mixed reward/inkling-2-mini-free'
uv pip install -r "$recipe/requirements.txt"

# Build splits from pinned Hugging Face Hub data, plus optional 20-language OpenAlex top-up directory
python -u "$recipe/prepare.py" --topup-dir /path/to/openalex_topup_work

# Verify zero cross-split overlap, <65,536 token budget, and GRPO reward replay
python -u "$recipe/train.py" preflight

# Run SFT, GRPO, local Tinker adapter export, and held-out benchmark evaluation
export TINKER_API_KEY=...
python -u "$recipe/train.py" sft
python -u "$recipe/train.py" grpo
python -u "$recipe/train.py" export
python -u "$recipe/train.py" evaluate

# Compute full multi-mode evaluation and 5,000-sample paired bootstrap intervals
python -u "$recipe/evaluate.py" \
  --eval-dir "$recipe/.cache/multilingual/801a3651ff01129f98bde857129795ec263cde9f/run/eval" \
  --output "$recipe/.cache/multilingual/801a3651ff01129f98bde857129795ec263cde9f/report/evaluation.json"
```

## Exporting for Tinker, PEFT, and vLLM

### 1. Native Tinker LoRA export

```sh
python -u "$recipe/export_adapter.py" \
  --run-dir "$recipe/.cache/multilingual/801a3651ff01129f98bde857129795ec263cde9f/run"
```

### 2. Standard Hugging Face PEFT and Transformers export

Converts all 434 Tinker tensors bit-for-bit into the 386-tensor FP32 layout for `transformers==5.24.1` and `peft==0.22.0` and verifies bitwise equality:

```sh
python -u "$recipe/export_peft.py" \
  --adapter-dir "$recipe/.cache/multilingual/801a3651ff01129f98bde857129795ec263cde9f/run/adapter" \
  --output /tmp/inkling-funding-peft
```

### 3. Standalone `1 x 32` MXFP8 vLLM checkpoint export

Requires a CUDA GPU to dequantize the base MoE experts, apply the 217 LoRA updates, and re-encode `1 x 32` UE8M0 MXFP8 blocks:

```sh
python -u "$recipe/export_vllm.py" \
  --adapter-dir "$recipe/.cache/multilingual/801a3651ff01129f98bde857129795ec263cde9f/run/adapter" \
  --output /tmp/inkling-funding-vllm
```

## Running unit tests

```sh
pytest "$recipe/tests" "train/input-artifact-data-mix-grpo-mixed reward/qwen3.5-9b-non-thinking/tests"
```
