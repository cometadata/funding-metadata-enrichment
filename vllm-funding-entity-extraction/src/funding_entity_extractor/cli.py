"""CLI entry points `inkling-extract` and `funding-extract` bound to Inkling 2 Mini."""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import sys

from .eval_runner import EvalConfig, run_eval_suite
from .profiles import (
    DEFAULT_PROFILE,
    AssistantPrefillMode,
    DSparkMtpSpec,
    LoopGuardSpec,
    ModelProfile,
    VllmEngineSpec,
    get_profile,
    list_profiles,
)
from .run_driver import RunConfig, run_extraction
from .serve import ServeConfig, run_serve

logger = logging.getLogger(__name__)

_BACKEND_CHOICES = ("offline", "offline-async", "completions", "chat")
_CUDAGRAPH_CHOICES = ("AUTO", "NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
_KV_CACHE_CHOICES = ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2")
_TOKENIZER_CHOICES = ("tiktoken", "native")
_PREFILL_CHOICES = (AssistantPrefillMode.DIRECT_TEXT.value, AssistantPrefillMode.NONE.value)


class _StripDoubleDashAction(argparse.Action):
    """argparse REMAINDER preserves a leading '--' separator; strip it."""

    def __call__(self, parser, namespace, values, option_string=None):
        if values and values[0] == "--":
            values = values[1:]
        setattr(namespace, self.dest, values)


def _validate_profile_arg(value: str) -> str:
    try:
        get_profile(value)
    except KeyError as exc:
        raise argparse.ArgumentTypeError(exc.args[0]) from None
    return value


def _add_shared_engine_flags(
    parser: argparse.ArgumentParser,
    prof: ModelProfile,
    *,
    include_loop_guard: bool,
) -> None:
    eng = prof.engine
    parser.add_argument("--max-num-seqs", type=int, default=eng.max_num_seqs)
    parser.add_argument("--max-num-batched-tokens", type=int, default=eng.max_num_batched_tokens)
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=eng.enable_prefix_caching,
        help="Enable or disable vLLM automatic prefix caching.",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        default=eng.enforce_eager,
        help="Disable CUDA graph capture and run eagerly.",
    )
    parser.add_argument(
        "--cudagraph-mode",
        choices=_CUDAGRAPH_CHOICES,
        default=eng.cudagraph_mode,
        help="CUDA graph mode (AUTO preserves vLLM native compilation config).",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        choices=_KV_CACHE_CHOICES,
        default=eng.kv_cache_dtype,
        help="KV cache dtype.",
    )
    parser.add_argument(
        "--dspark-mtp",
        action=argparse.BooleanOptionalAction,
        default=eng.speculative is not None,
        help="Enable or disable Inkling2 DSpark multi-token prediction (num_speculative_tokens=7).",
    )
    parser.add_argument(
        "--sm90-patches",
        action=argparse.BooleanOptionalAction,
        default=bool(eng.sm90_patches is not None and eng.sm90_patches.enabled),
        help="Enable or disable Hopper SM90 W8A8 FP8 and kernel runtime patches.",
    )
    parser.add_argument(
        "--gpu-replicas",
        type=int,
        default=eng.gpu_replicas,
        help="Number of co-resident offline vLLM engine replicas on the GPU.",
    )
    if include_loop_guard:
        parser.add_argument(
            "--loop-guard",
            action="store_true",
            default=eng.loop_guard.enabled,
            help="Enable cyclic repetition abort guard logits processor.",
        )


def build_parser(
    *,
    default_profile: str = DEFAULT_PROFILE,
    prog: str = "funding-extract",
) -> argparse.ArgumentParser:
    """Build argument parser with serve, run, and eval subcommands bound to default_profile."""
    prof = get_profile(default_profile)
    eng = prof.engine
    profiles = list_profiles()
    profile_metavar = f"{{{','.join(profiles)}}}"
    profile_help = f"Model profile (valid: {', '.join(profiles)})."
    default_max_chars = prof.budget.max_input_chars if prof.budget.max_input_chars is not None else 0

    p = argparse.ArgumentParser(
        prog=prog,
        description="High-throughput Inkling 2 Mini vLLM extraction utility for funding statements.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="Run vLLM OpenAI-compatible server for the selected profile.")
    s.add_argument(
        "--profile",
        type=_validate_profile_arg,
        default=prof.name,
        metavar=profile_metavar,
        help=profile_help,
    )
    s.add_argument("--base-model", "--model", dest="base_model", default=prof.model_repo)
    s.add_argument("--served-name", default=prof.served_name)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--dtype", default=eng.dtype)
    s.add_argument("--gpu-memory-utilization", type=float, default=eng.gpu_memory_utilization)
    s.add_argument("--max-model-len", type=int, default=prof.budget.max_model_len)
    s.add_argument("--tensor-parallel-size", type=int, default=eng.tensor_parallel_size)
    s.add_argument(
        "--language-model-only",
        action=argparse.BooleanOptionalAction,
        default=eng.language_model_only,
    )
    s.add_argument("--reasoning-parser", default=prof.reasoning_parser)
    s.add_argument("--api-server-count", type=int, default=eng.api_server_count)
    _add_shared_engine_flags(s, prof, include_loop_guard=False)
    s.add_argument(
        "passthrough",
        nargs=argparse.REMAINDER,
        action=_StripDoubleDashAction,
        help="Extra args passed to `vllm serve` after `--`.",
    )

    r = sub.add_parser("run", help="Run streaming extraction over a Parquet file.")
    r.add_argument(
        "--profile",
        type=_validate_profile_arg,
        default=prof.name,
        metavar=profile_metavar,
        help=profile_help,
    )
    r.add_argument("--backend", choices=_BACKEND_CHOICES, default=prof.default_backend)
    r.add_argument("--model", dest="model", default=None)
    r.add_argument("--input", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--text-field", default="predicted_statements")
    r.add_argument(
        "--row-id-fields",
        default="arxiv_id,row_idx",
        help="Comma-separated columns forming the resume key (must be present in input).",
    )
    r.add_argument("--vllm-url", default="http://localhost:8000")
    r.add_argument("--served-name", default=prof.served_name)
    r.add_argument("--concurrency", type=int, default=256)
    r.add_argument("--write-batch-size", type=int, default=256)
    r.add_argument("--request-timeout", type=float, default=300.0)
    r.add_argument("--max-retries", type=int, default=3)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--max-model-len", type=int, default=prof.budget.max_model_len)
    r.add_argument("--max-tokens", type=int, default=prof.budget.max_output_tokens)
    r.add_argument(
        "--max-input-chars",
        type=int,
        default=default_max_chars,
        help="Skip statements longer than this with InputTooLong error. 0 disables.",
    )
    r.add_argument("--no-resume", action="store_true")
    r.add_argument("--log-every", type=int, default=50)
    r.add_argument("--http-micro-batch-size", type=int, default=24)
    r.add_argument("--tokenizer-mode", choices=_TOKENIZER_CHOICES, default=prof.tokenizer_mode)
    r.add_argument(
        "--assistant-prefill",
        choices=_PREFILL_CHOICES,
        default=prof.assistant_prefill.value,
    )
    r.add_argument("--metrics-json", default=None, help="Optional path to write RunTelemetry JSON.")
    _add_shared_engine_flags(r, prof, include_loop_guard=True)

    e = sub.add_parser("eval", help="Run the 9-split benchmark evaluation and optional gate check.")
    e.add_argument(
        "--profile",
        type=_validate_profile_arg,
        default=prof.name,
        metavar=profile_metavar,
        help=profile_help,
    )
    e.add_argument("--backend", choices=_BACKEND_CHOICES, default=prof.default_backend)
    e.add_argument("--model", dest="model", default=None)
    e.add_argument("--splits-dir", type=Path, required=True)
    e.add_argument("--eval-dir", type=Path, required=True)
    e.add_argument("--evaluate-script", type=Path, default=None)
    e.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Optional baseline eval directory for paired bootstrap comparisons.",
    )
    e.add_argument("--report-json", type=Path, default=None)
    e.add_argument("--vllm-url", default="http://localhost:8000")
    e.add_argument("--served-name", default=prof.served_name)
    e.add_argument("--concurrency", type=int, default=256)
    e.add_argument("--request-timeout", type=float, default=300.0)
    e.add_argument("--max-retries", type=int, default=3)
    e.add_argument("--temperature", type=float, default=0.0)
    e.add_argument("--max-model-len", type=int, default=prof.budget.max_model_len)
    e.add_argument("--max-tokens", type=int, default=prof.budget.max_output_tokens)
    e.add_argument(
        "--max-input-chars",
        type=int,
        default=default_max_chars,
        help="Skip statements longer than this with InputTooLong error. 0 disables.",
    )
    e.add_argument("--http-micro-batch-size", type=int, default=24)
    e.add_argument("--tokenizer-mode", choices=_TOKENIZER_CHOICES, default=prof.tokenizer_mode)
    e.add_argument(
        "--assistant-prefill",
        choices=_PREFILL_CHOICES,
        default=prof.assistant_prefill.value,
    )
    _add_shared_engine_flags(e, prof, include_loop_guard=True)

    return p


def _build_engine_spec(args: argparse.Namespace, prof: ModelProfile) -> VllmEngineSpec:
    base = prof.engine
    speculative = (
        base.speculative
        if (args.dspark_mtp and base.speculative is not None)
        else (DSparkMtpSpec(num_speculative_tokens=7) if args.dspark_mtp else None)
    )
    loop_guard_enabled = bool(getattr(args, "loop_guard", base.loop_guard.enabled))
    loop_guard = LoopGuardSpec(
        enabled=loop_guard_enabled,
        min_period_tokens=base.loop_guard.min_period_tokens,
        min_consecutive_repeats=base.loop_guard.min_consecutive_repeats,
    )
    sm90_enabled = getattr(
        args,
        "sm90_patches",
        bool(base.sm90_patches is not None and base.sm90_patches.enabled),
    )
    if not sm90_enabled:
        sm90_patches = None
    elif base.sm90_patches is not None:
        sm90_patches = base.sm90_patches
    else:
        from .sm90.spec import Sm90PatchSpec

        sm90_patches = Sm90PatchSpec.sm90_verified_default()
    eng = VllmEngineSpec(
        dtype=getattr(args, "dtype", base.dtype),
        gpu_memory_utilization=getattr(args, "gpu_memory_utilization", base.gpu_memory_utilization),
        tensor_parallel_size=getattr(args, "tensor_parallel_size", base.tensor_parallel_size),
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        language_model_only=getattr(args, "language_model_only", base.language_model_only),
        enforce_eager=args.enforce_eager,
        cudagraph_mode=args.cudagraph_mode,
        cudagraph_capture_sizes=base.cudagraph_capture_sizes,
        cudagraph_v2=base.cudagraph_v2,
        sm90_patches=sm90_patches,
        kv_cache_dtype=args.kv_cache_dtype,
        kv_cache_dtype_skip_layers=base.kv_cache_dtype_skip_layers,
        enable_prefix_caching=args.enable_prefix_caching,
        speculative=speculative,
        loop_guard=loop_guard,
        api_server_count=getattr(args, "api_server_count", base.api_server_count),
        gpu_replicas=getattr(args, "gpu_replicas", base.gpu_replicas),
        seed=base.seed,
        extra_args=base.extra_args,
    )
    # Validate profile-level constraints such as Inkling2 KV cache dtype restriction.
    replace(prof, engine=eng)
    return eng


def _serve_cfg_from_args(args: argparse.Namespace) -> ServeConfig:
    prof = get_profile(args.profile)
    eng = _build_engine_spec(args, prof)
    passthrough = list(args.passthrough or [])
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    return ServeConfig(
        base_model=args.base_model,
        served_name=args.served_name,
        host=args.host,
        port=args.port,
        dtype=eng.dtype,
        gpu_memory_utilization=eng.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=eng.tensor_parallel_size,
        passthrough=passthrough,
        language_model_only=eng.language_model_only,
        enable_prefix_caching=eng.enable_prefix_caching,
        reasoning_parser=args.reasoning_parser or None,
        enforce_eager=eng.enforce_eager,
        max_num_seqs=eng.max_num_seqs,
        max_num_batched_tokens=eng.max_num_batched_tokens,
        kv_cache_dtype=eng.kv_cache_dtype,
        compilation_config=eng.compilation_config_dict(),
        speculative_config=eng.speculative.to_vllm_dict() if eng.speculative is not None else None,
        api_server_count=eng.api_server_count,
        engine=eng,
    )


def _run_cfg_from_args(args: argparse.Namespace) -> RunConfig:
    prof = get_profile(args.profile)
    eng = _build_engine_spec(args, prof)
    return RunConfig(
        input=args.input,
        output=args.output,
        text_field=args.text_field,
        row_id_fields=[s.strip() for s in args.row_id_fields.split(",") if s.strip()],
        vllm_url=args.vllm_url,
        served_name=args.served_name,
        concurrency=args.concurrency,
        write_batch_size=args.write_batch_size,
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        no_resume=args.no_resume,
        log_every=args.log_every,
        max_input_chars=args.max_input_chars if args.max_input_chars > 0 else None,
        profile=prof.name,
        backend=args.backend,
        model_path_or_repo=args.model,
        max_model_len=args.max_model_len,
        tokenizer_mode=args.tokenizer_mode,
        assistant_prefill=AssistantPrefillMode(args.assistant_prefill),
        http_micro_batch_size=args.http_micro_batch_size,
        engine=eng,
        metrics_json_path=args.metrics_json,
    )


def _parse_baselines(raw_baselines: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    baselines: dict[str, Path] = {}
    for spec in raw_baselines:
        if "=" not in spec:
            parser.error(f"Expected NAME=DIR for --baseline, got {spec!r}")
        name, raw_path = spec.split("=", 1)
        clean_name = name.strip()
        clean_path = raw_path.strip()
        if not clean_name or not clean_path:
            parser.error(f"Expected non-empty NAME=DIR for --baseline, got {spec!r}")
        baselines[clean_name] = Path(clean_path)
    return baselines


def _eval_cfg_from_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> EvalConfig:
    prof = get_profile(args.profile)
    eng = _build_engine_spec(args, prof)
    baselines = _parse_baselines(list(args.baseline or []), parser)
    return EvalConfig.for_profile(
        prof.name,
        splits_dir=args.splits_dir,
        eval_dir=args.eval_dir,
        backend=args.backend,
        model_path_or_repo=args.model,
        vllm_url=args.vllm_url,
        served_name=args.served_name,
        concurrency=args.concurrency,
        http_micro_batch_size=args.http_micro_batch_size,
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        max_input_chars=args.max_input_chars if args.max_input_chars > 0 else None,
        tokenizer_mode=args.tokenizer_mode,
        assistant_prefill=AssistantPrefillMode(args.assistant_prefill),
        engine=eng,
        evaluate_script=args.evaluate_script,
        baselines=baselines,
        report_json_path=args.report_json,
    )


def _dispatch(
    argv: list[str] | None,
    *,
    default_profile: str,
    prog: str,
) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    parser = build_parser(default_profile=default_profile, prog=prog)
    args = parser.parse_args(raw_argv)

    selected_profile = getattr(args, "profile", default_profile)
    if selected_profile != default_profile:
        parser = build_parser(default_profile=selected_profile, prog=prog)
        args = parser.parse_args(raw_argv)

    if args.command == "serve":
        return run_serve(_serve_cfg_from_args(args))
    if args.command == "run":
        return run_extraction(_run_cfg_from_args(args))
    if args.command == "eval":
        report = run_eval_suite(_eval_cfg_from_args(args, parser))
        return report.exit_code

    parser.error(f"unknown command: {args.command!r}")
    return 2


def main(argv: list[str] | None = None) -> int:
    """Entry point for `funding-extract` bound to Inkling 2 Mini defaults."""
    return _dispatch(argv, default_profile=DEFAULT_PROFILE, prog="funding-extract")


def inkling_main(argv: list[str] | None = None) -> int:
    """Entry point for `inkling-extract` bound to Inkling 2 Mini defaults."""
    return _dispatch(argv, default_profile=DEFAULT_PROFILE, prog="inkling-extract")


if __name__ == "__main__":
    sys.exit(main())
