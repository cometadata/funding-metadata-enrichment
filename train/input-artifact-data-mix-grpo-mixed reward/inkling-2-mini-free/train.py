"""Train, evaluate, and export the multilingual Inkling 2 Mini funding extractor on Tinker's free tier.

Free-tier safety invariants:
1. Enforces `base_model == "thinkingmachines/Inkling-2-Mini:peft:65536:free"` across every
   Tinker LoRA trainer, KL reference, sampling client, and state loader.
2. Serializes all Tinker stages under an exclusive file lock (`tinker.lock`).
3. Verifies in `preflight` that every rendered prompt plus `MAX_OUTPUT = 12288` fits strictly
   below the 65,536-token limit and replays positive, duplicated-FP, and negative gold answers
   through the GRPO reward environment.
4. Verifies `$0.00` cumulative token charges in SFT and GRPO `metrics.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import inspect
import json
import os
import re
import sys
from functools import cache
from itertools import batched, combinations
from pathlib import Path

import numpy as np

import evaluate as eval_lib
import prepare

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen3.5-9b-non-thinking"))
sys.path.insert(1, str(HERE.parent / "utils"))

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
LORA_RANK = 64
RENDERER = "funding/inkling2-effort-zero"
MAX_LENGTH = 65536
MAX_OUTPUT = 12288
DEFAULT_RUN = prepare.DEFAULT_ROOT / "run"

_HOOKS_INSTALLED = False


def assert_free_model(base_model: str) -> None:
    assert base_model == FREE_MODEL, f"Forbidden non-free Tinker model requested: {base_model!r}"


def ensure_credentials_quietly() -> None:
    """Load TINKER_API_KEY and HF_TOKEN from standard local files if unset, never printing values."""
    if not os.environ.get("TINKER_API_KEY"):
        zshenv = Path.home() / ".zshenv"
        if zshenv.is_file():
            for line in zshenv.read_text(encoding="utf-8", errors="ignore").splitlines():
                match = re.match(r"^\s*(?:export\s+)?TINKER_API_KEY=(.+?)\s*$", line)
                if match:
                    val = match.group(1).strip().strip("'").strip('"')
                    if val:
                        os.environ["TINKER_API_KEY"] = val
                        break
    if not os.environ.get("HF_TOKEN"):
        hf_tok = Path.home() / ".cache/huggingface/token"
        if hf_tok.is_file():
            val = hf_tok.read_text(encoding="utf-8", errors="ignore").strip()
            if val:
                os.environ["HF_TOKEN"] = val


def install_free_tier_hooks(tinker_module=None) -> None:
    """Guard all Tinker trainer, sampler, and state constructors against non-free model IDs."""
    global _HOOKS_INSTALLED
    if tinker_module is None:
        import tinker as tinker_module  # type: ignore[no-redef]
    assert_free_model(FREE_MODEL)
    if _HOOKS_INSTALLED and getattr(tinker_module.ServiceClient, "_free_tier_guarded", False):
        return

    orig_lora = tinker_module.ServiceClient.create_lora_training_client
    orig_lora_async = tinker_module.ServiceClient.create_lora_training_client_async
    orig_samp = tinker_module.ServiceClient.create_sampling_client
    orig_samp_async = tinker_module.ServiceClient.create_sampling_client_async
    orig_state = tinker_module.ServiceClient.create_training_client_from_state
    orig_state_async = tinker_module.ServiceClient.create_training_client_from_state_async
    orig_state_opt = tinker_module.ServiceClient.create_training_client_from_state_with_optimizer
    orig_state_opt_async = tinker_module.ServiceClient.create_training_client_from_state_with_optimizer_async

    sig_lora = inspect.signature(orig_lora)
    sig_lora_async = inspect.signature(orig_lora_async)
    sig_samp = inspect.signature(orig_samp)
    sig_samp_async = inspect.signature(orig_samp_async)
    sig_state = inspect.signature(orig_state)
    sig_state_async = inspect.signature(orig_state_async)
    sig_state_opt = inspect.signature(orig_state_opt)
    sig_state_opt_async = inspect.signature(orig_state_opt_async)

    def _verify_state_path(tinker_path: str) -> None:
        info = tinker_module.RestClient().get_weights_info_by_tinker_path(tinker_path).result()
        base_model = info.base_model
        assert base_model == FREE_MODEL, f"State {tinker_path} belongs to non-free base_model={base_model!r}"

    def _extract_state_arg(sig: inspect.Signature, self, args, kwargs) -> str:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        for key in ("path", "tinker_path", "state_path", "model_path"):
            if val := bound.arguments.get(key):
                return val
        raise AssertionError("State loader missing checkpoint path")

    def guarded_lora(self, *args, **kwargs):
        bound = sig_lora.bind(self, *args, **kwargs)
        bound.apply_defaults()
        assert_free_model(bound.arguments.get("base_model"))
        return orig_lora(self, *args, **kwargs)

    async def guarded_lora_async(self, *args, **kwargs):
        bound = sig_lora_async.bind(self, *args, **kwargs)
        bound.apply_defaults()
        assert_free_model(bound.arguments.get("base_model"))
        return await orig_lora_async(self, *args, **kwargs)

    def guarded_samp(self, *args, **kwargs):
        bound = sig_samp.bind(self, *args, **kwargs)
        bound.apply_defaults()
        base_model = bound.arguments.get("base_model")
        model_path = bound.arguments.get("model_path")
        if base_model is None and not model_path:
            raise AssertionError("Sampling client missing base_model and model_path")
        if base_model is not None:
            assert_free_model(base_model)
        if model_path:
            _verify_state_path(model_path)
        return orig_samp(self, *args, **kwargs)

    async def guarded_samp_async(self, *args, **kwargs):
        bound = sig_samp_async.bind(self, *args, **kwargs)
        bound.apply_defaults()
        base_model = bound.arguments.get("base_model")
        model_path = bound.arguments.get("model_path")
        if base_model is None and not model_path:
            raise AssertionError("Sampling client missing base_model and model_path")
        if base_model is not None:
            assert_free_model(base_model)
        if model_path:
            await asyncio.to_thread(_verify_state_path, model_path)
        return await orig_samp_async(self, *args, **kwargs)

    def guarded_state(self, *args, **kwargs):
        _verify_state_path(_extract_state_arg(sig_state, self, args, kwargs))
        return orig_state(self, *args, **kwargs)

    async def guarded_state_async(self, *args, **kwargs):
        await asyncio.to_thread(_verify_state_path, _extract_state_arg(sig_state_async, self, args, kwargs))
        return await orig_state_async(self, *args, **kwargs)

    def guarded_state_opt(self, *args, **kwargs):
        _verify_state_path(_extract_state_arg(sig_state_opt, self, args, kwargs))
        return orig_state_opt(self, *args, **kwargs)

    async def guarded_state_opt_async(self, *args, **kwargs):
        await asyncio.to_thread(_verify_state_path, _extract_state_arg(sig_state_opt_async, self, args, kwargs))
        return await orig_state_opt_async(self, *args, **kwargs)

    tinker_module.ServiceClient.create_lora_training_client = guarded_lora
    tinker_module.ServiceClient.create_lora_training_client_async = guarded_lora_async
    tinker_module.ServiceClient.create_sampling_client = guarded_samp
    tinker_module.ServiceClient.create_sampling_client_async = guarded_samp_async
    tinker_module.ServiceClient.create_training_client_from_state = guarded_state
    tinker_module.ServiceClient.create_training_client_from_state_async = guarded_state_async
    tinker_module.ServiceClient.create_training_client_from_state_with_optimizer = guarded_state_opt
    tinker_module.ServiceClient.create_training_client_from_state_with_optimizer_async = guarded_state_opt_async
    tinker_module.ServiceClient._free_tier_guarded = True
    _HOOKS_INSTALLED = True


@cache
def inkling_tokenizer():
    from tinker_cookbook import tokenizer_utils
    from tml_renderers.tokenizers import H200kBaseChatTokenizer

    return tokenizer_utils.TmlRenderersTokenizerAdapter(FREE_MODEL, H200kBaseChatTokenizer())


def register_model() -> None:
    from tinker_cookbook import renderers, tokenizer_utils
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

    class DirectAnswerRenderer(TmlV0Renderer):
        def build_generation_prompt(self, messages, role="assistant", prefill=None):
            return super().build_generation_prompt(messages, role, prefill, effort=0.0)

        def build_supervised_example(self, messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE):
            return super().build_supervised_example(messages, train_on_what, effort=0.0)

    tokenizer_utils.register_tokenizer(FREE_MODEL, inkling_tokenizer)
    renderers.register_renderer(RENDERER, lambda tokenizer, _: DirectAnswerRenderer(tokenizer))


def final_checkpoint(stage: str, run_dir: Path) -> dict | None:
    path = run_dir / stage / "checkpoints.jsonl"
    if path.is_file():
        return next((r for r in reversed(prepare.records(path)) if r["name"] == "final"), None)
    return None


def best_sft_checkpoint(run_dir: Path) -> dict | None:
    """Select the saved non-rolling SFT checkpoint with the lowest held-out validation NLL."""
    directory = run_dir / "sft"
    metrics_path = directory / "metrics.jsonl"
    ckpt_path = directory / "checkpoints.jsonl"
    if not ckpt_path.is_file():
        return None
    ckpts = [
        r
        for r in prepare.records(ckpt_path)
        if not r.get("rolling") and r.get("state_path") and r.get("sampler_path")
    ]
    if not ckpts:
        return None
    if not metrics_path.is_file():
        return final_checkpoint("sft", run_dir)
    nll_by_step = {r["step"]: r["test/nll"] for r in prepare.records(metrics_path) if "test/nll" in r}
    scored = []
    for ckpt in ckpts:
        step = int(ckpt["name"]) if str(ckpt["name"]).isdigit() else None
        if step is not None and step in nll_by_step:
            scored.append((nll_by_step[step], ckpt))
    if not scored:
        return final_checkpoint("sft", run_dir)
    best_nll, best = min(scored, key=lambda pair: pair[0])
    print(f"Selected SFT checkpoint {best['name']} with held-out val NLL {best_nll:.5f}", flush=True)
    return best


def best_grpo_checkpoint(run_dir: Path) -> dict:
    """Select the saved non-rolling GRPO checkpoint with the highest validation reward."""
    metric = "test/env/all/reward/total"
    directory = run_dir / "grpo"
    scores = {r["step"]: r[metric] for r in prepare.records(directory / "metrics.jsonl") if metric in r}
    candidates = [
        r
        for r in prepare.records(directory / "checkpoints.jsonl")
        if not r.get("rolling")
        and r.get("state_path")
        and r.get("sampler_path")
        and r["batch"] in scores
    ]
    if not candidates:
        raise RuntimeError(f"No saved GRPO checkpoint with a matching {metric} measurement")
    best = max(candidates, key=lambda r: scores[r["batch"]])
    print(f"Selected {best['name']} with validation reward {scores[best['batch']]:.6f}", flush=True)
    return best


def verify_zero_cost(run_dir: Path, stage: str) -> float:
    metrics_path = run_dir / stage / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics file for {stage}: {metrics_path}")
    rows = prepare.records(metrics_path)
    costs = [float(r.get("cost/cumulative_usd", 0.0)) for r in rows] + [
        float(r.get("cost/step_usd", 0.0)) for r in rows
    ]
    max_cost = max(costs) if costs else 0.0
    if max_cost != 0.0:
        raise RuntimeError(f"Non-zero Tinker token cost detected in {stage}: ${max_cost}")
    return max_cost


def build_multi_stratum_evaluator(eval_path: str, max_length: int = MAX_LENGTH, concurrency: int = 32):
    import sft_funding_qwen as sft
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.supervised.nll_evaluator import _compute_nll_metrics

    class MultiStratumNLLEvaluator(SamplingClientEvaluator):
        STRATA = (
            ("stratum_legacy_preprint", "legacy_preprint"),
            ("stratum_openalex_en", "openalex_published_en"),
            ("stratum_openalex_non_en", "openalex_non_english"),
        )

        def __init__(self):
            self.tokenizer = inkling_tokenizer()
            renderer = renderers.get_renderer(RENDERER, self.tokenizer)
            self.concurrency = concurrency
            self.strata_datums: dict[str, list] = {}
            self.all_datums: list = []
            for row in prepare.records(Path(eval_path)):
                msgs = sft._example_to_messages(row, compact_json=True, canonical_keys=True)
                datum = conversation_to_datum(msgs, renderer, max_length, TrainOnWhat.LAST_ASSISTANT_MESSAGE)
                self.all_datums.append(datum)
                src = row.get("source")
                for metric_prefix, target_src in self.STRATA:
                    if src == target_src:
                        self.strata_datums.setdefault(metric_prefix, []).append(datum)

        async def _score_datum(self, sem: asyncio.Semaphore, sampling_client, datum):
            async with sem:
                target_tokens = datum.loss_fn_inputs["target_tokens"].data
                full_seq = datum.model_input.append_int(int(target_tokens[-1]))
                logprobs = await sampling_client.compute_logprobs(full_seq)
                return tinker.TensorData.from_numpy(np.array(logprobs[1:], dtype=np.float32))

        async def score_strata(self, sampling_client, include_overall: bool = False) -> dict[str, float]:
            sem = asyncio.Semaphore(self.concurrency)
            out: dict[str, float] = {}
            if include_overall:
                lp_all = await asyncio.gather(
                    *(self._score_datum(sem, sampling_client, d) for d in self.all_datums)
                )
                out.update(_compute_nll_metrics(lp_all, self.all_datums, "test", self.tokenizer))
                by_id = {id(d): lp for d, lp in zip(self.all_datums, lp_all, strict=True)}
                for prefix, _ in self.STRATA:
                    d_list = self.strata_datums.get(prefix, [])
                    if d_list:
                        out.update(_compute_nll_metrics([by_id[id(d)] for d in d_list], d_list, prefix, self.tokenizer))
                return out

            unique_datums = []
            seen_ids: set[int] = set()
            for prefix, _ in self.STRATA:
                for datum in self.strata_datums.get(prefix, []):
                    if id(datum) not in seen_ids:
                        seen_ids.add(id(datum))
                        unique_datums.append(datum)
            lp_unique = await asyncio.gather(
                *(self._score_datum(sem, sampling_client, d) for d in unique_datums)
            )
            by_id = {id(d): lp for d, lp in zip(unique_datums, lp_unique, strict=True)}
            for prefix, _ in self.STRATA:
                d_list = self.strata_datums.get(prefix, [])
                if d_list:
                    out.update(_compute_nll_metrics([by_id[id(d)] for d in d_list], d_list, prefix, self.tokenizer))
            return out

        async def __call__(self, sampling_client) -> dict[str, float]:
            return await self.score_strata(sampling_client, include_overall=False)

    return MultiStratumNLLEvaluator()


def build_sft_config(run_dir: Path, splits_dir: Path):
    import chz
    import sft_funding_qwen as sft

    assert_free_model(FREE_MODEL)
    eval_file = str(splits_dir / "sft_eval.jsonl")

    @chz.chz
    class MultiStratumNLLBuilder:
        eval_path: str
        max_length: int = MAX_LENGTH
        concurrency: int = 32

        def __call__(self):
            return build_multi_stratum_evaluator(
                self.eval_path, max_length=self.max_length, concurrency=self.concurrency
            )

    cfg = sft.build_train_config(
        sft.CLIConfig(
            model_name=FREE_MODEL,
            renderer_name=RENDERER,
            lora_rank=LORA_RANK,
            learning_rate=5.4e-4,
            num_epochs=1,
            eval_every=25,
            save_every=25,
            synthetic_upsample=1,
            compact_json=True,
            canonical_keys=True,
            max_length=MAX_LENGTH,
            log_path=str(run_dir / "sft"),
            train_path=str(splits_dir / "sft_train.jsonl"),
            synthetic_path=str(splits_dir / "sft_synthetic.jsonl"),
            eval_path=eval_file,
        )
    )
    assert_free_model(cfg.model_name)
    assert cfg.lora_rank == LORA_RANK
    return chz.replace(
        cfg,
        evaluator_builders=[MultiStratumNLLBuilder(eval_path=eval_file, max_length=MAX_LENGTH)],
    )


def build_rl_config(run_dir: Path, splits_dir: Path, state_path: str | None = None, sampler_path: str | None = None):
    import chz
    import rl_funding

    assert_free_model(FREE_MODEL)
    cfg = rl_funding.build_train_config(
        rl_funding.CLIConfig(
            model_name=FREE_MODEL,
            kl_reference_model=FREE_MODEL,
            renderer_name=RENDERER,
            lora_rank=LORA_RANK,
            log_path=str(run_dir / "grpo"),
            load_checkpoint_path=state_path,
            kl_reference_checkpoint=sampler_path,
            train_path=str(splits_dir / "rl_train.jsonl"),
            train_synthetic_path="",
            eval_path=str(splits_dir / "rl_eval_train.jsonl"),
            eval_synthetic_path="",
            num_epochs=1,
            learning_rate=2.5e-5,
            temperature=0.8,
            kl_penalty_coef=0.03,
            max_tokens=MAX_OUTPUT,
            eval_every=20,
            save_every=20,
            w_funder=0.50,
            w_id_hier=0.45,
            w_scheme=0.0,
            w_title=0.0,
            flat_id_weight=0.05,
            reward_beta=0.5,
            owner_set_weight=0.0,
            mask_optional_sources=(),
            eval_w_funder=0.50,
            eval_w_id_hier=0.50,
            eval_w_scheme=0.0,
            eval_w_title=0.0,
            eval_flat_id_weight=0.0,
            eval_soft_id_matching=False,
            eval_reward_beta=0.5,
            eval_owner_set_weight=0.0,
        )
    )
    assert_free_model(cfg.model_name)
    assert cfg.lora_rank == LORA_RANK
    if cfg.kl_reference_config is not None:
        assert_free_model(cfg.kl_reference_config.base_model)
    return chz.replace(
        cfg,
        remove_constant_reward_groups=True,
        num_groups_to_log=1,
        rollout_json_export=False,
    )


def verify_split_manifest(run_dir: Path, splits_dir: Path) -> dict:
    manifest = json.loads((splits_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, expected_digest in manifest["sha256"].items():
        got = hashlib.sha256((splits_dir / name).read_bytes()).hexdigest()
        if got != expected_digest:
            raise ValueError(f"Prepared split changed after manifest write: {name}")
    snapshot = run_dir / "data.json"
    if snapshot.is_file() and json.loads(snapshot.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Existing run directory uses different split manifest: {snapshot}")
    if not snapshot.is_file():
        snapshot.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


async def score_and_select_sft_checkpoint(run_dir: Path, splits_dir: Path) -> dict:
    import tinker

    verify_zero_cost(run_dir, "sft")
    sft_dir = run_dir / "sft"
    ckpts = [
        r
        for r in prepare.records(sft_dir / "checkpoints.jsonl")
        if not r.get("rolling") and r.get("state_path") and r.get("sampler_path")
    ]
    if not ckpts:
        raise RuntimeError("No saved non-rolling SFT checkpoints found")

    eval_by_step: dict[int, dict[str, float]] = {}
    for row in prepare.records(sft_dir / "metrics.jsonl"):
        if "test/nll" in row:
            eval_by_step[int(row["step"])] = {
                k: float(row[k])
                for k in (
                    "test/nll",
                    "test/bpb",
                    "stratum_legacy_preprint/nll",
                    "stratum_openalex_en/nll",
                    "stratum_openalex_non_en/nll",
                )
                if k in row
            }

    summary_path = run_dir / "sft_checkpoint_evals.json"
    cached_final = None
    if summary_path.is_file():
        cached_final = json.loads(summary_path.read_text(encoding="utf-8")).get("final_eval_metrics")

    final_ckpt = next((c for c in reversed(ckpts) if c["name"] == "final"), None)
    if final_ckpt and cached_final is None:
        assert_free_model(FREE_MODEL)
        evaluator = build_multi_stratum_evaluator(str(splits_dir / "sft_eval.jsonl"), max_length=MAX_LENGTH)
        with tinker.ServiceClient() as service:
            sampler = await service.create_sampling_client_async(
                base_model=FREE_MODEL, model_path=final_ckpt["sampler_path"]
            )
            cached_final = await evaluator.score_strata(sampler, include_overall=True)

    candidates_scored = []
    for ckpt in ckpts:
        name = str(ckpt["name"])
        if name.isdigit() and int(name) in eval_by_step:
            candidates_scored.append({"checkpoint": ckpt, "metrics": eval_by_step[int(name)]})
        elif name == "final" and cached_final is not None:
            candidates_scored.append({"checkpoint": ckpt, "metrics": cached_final})

    if not candidates_scored:
        raise RuntimeError("No SFT checkpoints had held-out NLL metrics")

    best_entry = min(candidates_scored, key=lambda item: item["metrics"]["test/nll"])
    best_ckpt = dict(best_entry["checkpoint"], eval_metrics=best_entry["metrics"])

    report = {
        "selected": best_ckpt,
        "step0_baseline": eval_by_step.get(0),
        "all_evaluated_checkpoints": candidates_scored,
        "final_eval_metrics": cached_final,
        "cumulative_cost_usd": 0.0,
    }
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (run_dir / "selected_sft.json").write_text(json.dumps(best_ckpt, indent=2) + "\n", encoding="utf-8")
    print(f"Selected SFT checkpoint {best_ckpt['name']} (NLL={best_entry['metrics']['test/nll']:.5f})", flush=True)
    return best_ckpt


async def preflight(run_dir: Path, splits_dir: Path) -> dict:
    import inference_funding
    import sft_funding_qwen as sft
    from tinker_cookbook import renderers

    assert_free_model(FREE_MODEL)
    renderer = renderers.get_renderer(RENDERER, inkling_tokenizer())
    stages: dict[str, set] = {}
    max_tokens: dict[str, dict[str, int]] = {}

    for empty_name in ("rl_synthetic.jsonl", "rl_eval_synthetic.jsonl"):
        if prepare.records(splits_dir / empty_name):
            raise ValueError(f"Expected 0 synthetic rows in {empty_name}")

    banned_sources = {"single_pass_ownership", "single_pass_bank"}
    for stage, names in {
        "sft": ("sft_train", "sft_synthetic"),
        "sft_eval": ("sft_eval",),
        "rl": ("rl_train",),
        "rl_eval": ("rl_eval_train",),
    }.items():
        rows = [r for name in names for r in prepare.records(splits_dir / f"{name}.jsonl")]
        bad = {r["source"] for r in rows if r.get("source") in banned_sources}
        if bad:
            raise ValueError(f"Unexpected sources in {stage}: {bad}")
        stages[stage] = {k for r in rows for k in prepare.identities(r)}
        longest_seq = longest_out = longest_prompt = 0
        for row in rows:
            messages = sft._example_to_messages(row, compact_json=True, canonical_keys=True)
            sequence, _ = renderer.build_supervised_example(messages)
            prompt = renderer.build_generation_prompt(messages[:-1])
            target_tokens = sequence.length - prompt.length
            longest_out = max(longest_out, target_tokens)
            longest_seq = max(longest_seq, sequence.length)
            longest_prompt = max(longest_prompt, prompt.length)
            if target_tokens > MAX_OUTPUT or prompt.length + MAX_OUTPUT >= MAX_LENGTH:
                raise ValueError(
                    f"Example exceeds free-tier budget ({prompt.length} + {MAX_OUTPUT} >= {MAX_LENGTH}): "
                    f"{row['row_key']}"
                )
        max_tokens[stage] = {
            "sequence": longest_seq,
            "prompt": longest_prompt,
            "prompt_plus_max_output": longest_prompt + MAX_OUTPUT,
            "completion": longest_out,
        }

    def check_test_suites(suite_names: tuple[str, ...]) -> tuple[set, int]:
        ids: set = set()
        longest = 0
        for suite in suite_names:
            path = splits_dir / prepare.test_name(suite)
            if not path.is_file():
                continue
            for row in prepare.records(path):
                ids.update(prepare.identities(row))
                messages = [
                    {"role": "system", "content": inference_funding.SYSTEM_PROMPT},
                    {"role": "user", "content": inference_funding.USER_TEMPLATE.format(funding_statement=row["funding_statement"])},
                ]
                plen = renderer.build_generation_prompt(messages).length
                longest = max(longest, plen)
                if plen + MAX_OUTPUT >= MAX_LENGTH:
                    raise ValueError(f"Test prompt exceeds budget: {row['row_key']}")
        return ids, longest

    frozen_ids, longest_frozen = check_test_suites(prepare.FROZEN_TESTS)
    ownership_rows = prepare.records(splits_dir / "award_ownership_test.jsonl")
    for row in ownership_rows:
        frozen_ids.update(prepare.identities(row))
        messages = [
            {"role": "system", "content": inference_funding.SYSTEM_PROMPT},
            {"role": "user", "content": inference_funding.USER_TEMPLATE.format(funding_statement=row["funding_statement"])},
        ]
        plen = renderer.build_generation_prompt(messages).length
        longest_frozen = max(longest_frozen, plen)
        if plen + MAX_OUTPUT >= MAX_LENGTH:
            raise ValueError(f"Ownership test prompt exceeds budget: {row['id']}")
    stages["frozen_test"] = frozen_ids
    max_tokens["frozen_test"] = {
        "prompt": longest_frozen,
        "prompt_plus_max_output": longest_frozen + MAX_OUTPUT,
    }

    topup_ids, longest_topup = check_test_suites(prepare.TOPUP_TESTS)
    if topup_ids:
        stages["topup_test"] = topup_ids
        max_tokens["topup_test"] = {
            "prompt": longest_topup,
            "prompt_plus_max_output": longest_topup + MAX_OUTPUT,
        }

    for side_a, side_b in combinations(stages, 2):
        overlap = stages[side_a] & stages[side_b]
        if overlap:
            raise ValueError(f"Identity/text overlap between {side_a} and {side_b}: {next(iter(overlap))}")

    sft_cfg = build_sft_config(run_dir, splits_dir)
    train_ds, valid_ds = sft_cfg.dataset_builder()
    for ds in (train_ds, valid_ds):
        last = ds.get_batch(len(ds) - 1)
        assert (len(ds) - 1) * ds.batch_size + len(last) == len(ds.hf_dataset)
        assert all(sum(d.loss_fn_inputs["weights"].data) > 0 for d in last)

    stratum_eval = sft_cfg.evaluator_builders[0]()
    stratum_counts = {k: len(v) for k, v in stratum_eval.strata_datums.items()}
    assert all(c > 0 for c in stratum_counts.values()), f"Empty SFT eval stratum: {stratum_counts}"

    rl_cfg = build_rl_config(run_dir, splits_dir)
    rl_ds, valid_rl_ds = await rl_cfg.dataset_builder()

    pos_idx = next(
        i
        for i, row in enumerate(rl_ds.data)
        if row["funders"] and any(a.get("award_ids") for f in row["funders"] for a in f.get("awards") or [])
    )
    batch_idx, offset = divmod(pos_idx, rl_ds.batch_size)
    pos_env = (await rl_ds.get_batch(batch_idx)[offset].make_envs())[0]
    prompt, stops = await pos_env.initial_observation()
    pos_msgs = sft._example_to_messages(rl_ds.data[pos_idx], compact_json=True, canonical_keys=True)
    completion, _ = renderer.build_supervised_example(pos_msgs)
    tokens = completion.to_ints()
    assert tokens[: prompt.length] == prompt.to_ints() and stops
    pos_step = await pos_env.step(tokens[prompt.length :])
    assert pos_step.reward > 0.99, f"Expected >0.99 on positive gold replay, got {pos_step.reward}"

    gold_copy = json.loads(json.dumps(rl_ds.data[pos_idx]["funders"]))
    first_id = next(aid for f in gold_copy for a in f.get("awards") or [] for aid in a.get("award_ids") or [])
    gold_copy.append({
        "funder_name": "Spurious Extra Organization",
        "awards": [{"award_ids": [first_id], "funding_scheme": [], "award_title": []}],
    })
    dup_tokens = renderer.tokenizer.encode(
        json.dumps(gold_copy, ensure_ascii=False, separators=(",", ":")),
        add_special_tokens=False,
    )
    dup_step = await pos_env.step(dup_tokens)
    assert dup_step.reward < pos_step.reward - 0.08

    neg_idx = next((i for i, row in enumerate(rl_ds.data) if not row["funders"]), None)
    neg_replay_info = {}
    if neg_idx is not None:
        neg_batch, neg_offset = divmod(neg_idx, rl_ds.batch_size)
        neg_env = (await rl_ds.get_batch(neg_batch)[neg_offset].make_envs())[0]
        neg_prompt, _ = await neg_env.initial_observation()
        neg_msgs = sft._example_to_messages(rl_ds.data[neg_idx], compact_json=True, canonical_keys=True)
        neg_comp, _ = renderer.build_supervised_example(neg_msgs)
        neg_tokens = neg_comp.to_ints()
        neg_valid = await neg_env.step(neg_tokens[neg_prompt.length :])
        assert neg_valid.reward == 1.0 and neg_valid.metrics["format_valid"] == 1.0
        garbage_tokens = renderer.tokenizer.encode("not valid json {{{", add_special_tokens=False)
        neg_invalid = await neg_env.step(garbage_tokens)
        assert neg_invalid.reward == 0.0 and neg_invalid.metrics["format_valid"] == 0.0
        neg_replay_info = {
            "negative_replay_row": rl_ds.data[neg_idx]["row_key"],
            "negative_valid_reward": float(neg_valid.reward),
            "negative_invalid_reward": float(neg_invalid.reward),
        }

    result = {
        "base_model": FREE_MODEL,
        "max_supervised_tokens": max_tokens,
        "sft_batches_per_epoch": len(train_ds),
        "sft_validation_batches": len(valid_ds),
        "sft_eval_stratum_rows": stratum_counts,
        "grpo_batches_per_epoch": len(rl_ds),
        "grpo_total_steps": len(rl_ds) * rl_cfg.num_epochs,
        "grpo_validation_batches": len(valid_rl_ds),
        "ownership_test_rows": len(ownership_rows),
        "positive_replay_row": rl_ds.data[pos_idx]["row_key"],
        "positive_replay_reward": round(float(pos_step.reward), 6),
        "duplicated_fp_reward": round(float(dup_step.reward), 6),
        **neg_replay_info,
    }
    (run_dir / "preflight.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


async def sample_benchmarks(
    sampler_path: str,
    output_root: Path,
    splits_dir: Path,
    *,
    suites: tuple[str, ...] | None = None,
    include_ownership: bool = True,
) -> None:
    import inference_funding
    import tinker
    from tinker_cookbook import renderers

    assert_free_model(FREE_MODEL)
    renderer = renderers.get_renderer(RENDERER, inkling_tokenizer())
    service = tinker.ServiceClient()
    sampler = await service.create_sampling_client_async(base_model=FREE_MODEL, model_path=sampler_path)
    params = tinker.SamplingParams(
        max_tokens=MAX_OUTPUT,
        temperature=0,
        top_p=1,
        top_k=50,
        seed=42,
        stop=renderer.get_stop_sequences(),
    )

    active_suites = suites if suites is not None else tuple(
        s for s in prepare.ALL_TESTS if (splits_dir / prepare.test_name(s)).is_file()
    )
    for suite in active_suites:
        directory = output_root / suite
        directory.mkdir(parents=True, exist_ok=True)
        gold = prepare.records(splits_dir / prepare.test_name(suite))
        path = directory / "predictions.jsonl"
        previous = prepare.records(path) if path.is_file() else []
        if len(previous) > len(gold) or any(
            p["checkpoint"] != sampler_path
            or p["row_key"] != g["row_key"]
            or p["funding_statement"] != g["funding_statement"]
            for p, g in zip(previous, gold)
        ):
            raise ValueError(f"Incompatible existing predictions: {path}")
        with path.open("a", buffering=1, encoding="utf-8") as stream:
            for batch in batched(gold[len(previous) :], 16):
                results = await asyncio.gather(
                    *(inference_funding.run_one(sampler, renderer, row, params) for row in batch)
                )
                for row, result in zip(batch, results, strict=True):
                    result.update(checkpoint=sampler_path, row_key=row["row_key"])
                    print(json.dumps(result, ensure_ascii=False), file=stream)
        preds = prepare.records(path)
        eval_lib.save_suite_metrics(directory, gold, preds, sampler_path, prepare.REVISION)
        print(f"Scored {suite}: {len(gold)} rows", flush=True)

    ownership_path = splits_dir / "award_ownership_test.jsonl"
    if include_ownership and ownership_path.is_file():
        directory = output_root / "award_ownership"
        directory.mkdir(parents=True, exist_ok=True)
        gold = prepare.records(ownership_path)
        path = directory / "predictions.jsonl"
        previous = prepare.records(path) if path.is_file() else []
        if len(previous) > len(gold) or any(
            p["checkpoint"] != sampler_path
            or p["id"] != g["id"]
            or p["funding_statement"] != g["funding_statement"]
            for p, g in zip(previous, gold)
        ):
            raise ValueError(f"Incompatible existing ownership predictions: {path}")
        with path.open("a", buffering=1, encoding="utf-8") as stream:
            for batch in batched(gold[len(previous) :], 16):
                results = await asyncio.gather(
                    *(inference_funding.run_one(sampler, renderer, row, params) for row in batch)
                )
                for row, result in zip(batch, results, strict=True):
                    result.update(
                        checkpoint=sampler_path,
                        id=row["id"],
                        cohort=row["cohort"],
                        stratum=row["stratum"],
                    )
                    print(json.dumps(result, ensure_ascii=False), file=stream)
        preds = prepare.records(path)
        ownership_metrics = eval_lib.score_ownership(gold, preds)
        (directory / "metrics.json").write_text(
            json.dumps(
                {"checkpoint": sampler_path, "dataset_revision": prepare.REVISION, "metrics": ownership_metrics},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Scored award_ownership: {len(gold)} rows", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "preflight", "sft", "grpo", "export", "evaluate", "all"),
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--splits-dir", type=Path, default=prepare.DEFAULT_SPLITS)
    parser.add_argument(
        "--topup-dir",
        type=Path,
        default=Path(os.environ["FUNDING_TOPUP_DIR"]) if os.environ.get("FUNDING_TOPUP_DIR") else None,
        help="Optional 20-language OpenAlex top-up directory for `prepare`.",
    )
    parser.add_argument(
        "--ownership-dir",
        type=Path,
        default=Path(os.environ["FUNDING_OWNERSHIP_DIR"]) if os.environ.get("FUNDING_OWNERSHIP_DIR") else None,
    )
    parser.add_argument(
        "--sampler-path",
        default=None,
        help="Optional Tinker sampler URI for `evaluate` (defaults to winning GRPO checkpoint).",
    )
    parser.add_argument("--eval-output-dir", type=Path, default=None)
    args = parser.parse_args()

    ensure_credentials_quietly()
    install_free_tier_hooks()
    args.run_dir.mkdir(parents=True, exist_ok=True)

    with (args.run_dir / "tinker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage in ("prepare", "all"):
            prepare.prepare(
                output_dir=args.splits_dir,
                topup_dir=args.topup_dir,
                ownership_dir=args.ownership_dir,
            )
        verify_split_manifest(args.run_dir, args.splits_dir)
        register_model()

        if args.stage in ("preflight", "all"):
            asyncio.run(preflight(args.run_dir, args.splits_dir))

        if args.stage in ("sft", "all"):
            import sft_funding_qwen as sft

            if not final_checkpoint("sft", args.run_dir):
                asyncio.run(sft.train.main(build_sft_config(args.run_dir, args.splits_dir)))
            asyncio.run(score_and_select_sft_checkpoint(args.run_dir, args.splits_dir))

        if args.stage in ("grpo", "all"):
            import rl_funding

            sel_sft_path = args.run_dir / "selected_sft.json"
            if not sel_sft_path.is_file():
                if not final_checkpoint("sft", args.run_dir):
                    raise ValueError("SFT checkpoint missing; run `sft` first")
                asyncio.run(score_and_select_sft_checkpoint(args.run_dir, args.splits_dir))
            sft_sel = json.loads(sel_sft_path.read_text(encoding="utf-8"))
            if not final_checkpoint("grpo", args.run_dir):
                asyncio.run(
                    rl_funding.train.main(
                        build_rl_config(
                            args.run_dir,
                            args.splits_dir,
                            state_path=sft_sel["state_path"],
                            sampler_path=sft_sel["sampler_path"],
                        )
                    )
                )
            verify_zero_cost(args.run_dir, "grpo")
            checkpoint = best_grpo_checkpoint(args.run_dir)
            (args.run_dir / "selected.json").write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")

        if args.stage in ("export", "all"):
            if not final_checkpoint("grpo", args.run_dir):
                raise ValueError("GRPO checkpoint missing; run `grpo` first")
            sel_path = args.run_dir / "selected.json"
            if not sel_path.is_file():
                checkpoint = best_grpo_checkpoint(args.run_dir)
                sel_path.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
            import export_adapter

            export_adapter.export_selected_adapter(args.run_dir)

        if args.stage in ("evaluate", "all"):
            sampler_uri = args.sampler_path
            if not sampler_uri:
                if not final_checkpoint("grpo", args.run_dir):
                    raise ValueError("GRPO checkpoint missing; run `grpo` first or pass --sampler-path")
                sel_path = args.run_dir / "selected.json"
                checkpoint = (
                    json.loads(sel_path.read_text(encoding="utf-8"))
                    if sel_path.is_file()
                    else best_grpo_checkpoint(args.run_dir)
                )
                sel_path.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
                sampler_uri = checkpoint["sampler_path"]
            eval_out = args.eval_output_dir or (args.run_dir / "eval")
            asyncio.run(sample_benchmarks(sampler_uri, eval_out, args.splits_dir))


if __name__ == "__main__":
    main()
