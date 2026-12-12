"""Compose `vllm serve` argv for Inkling 2 Mini.

`run_serve(cfg)` execvp's vllm so signals propagate cleanly and the server PID
becomes the utility PID with no wrapper subprocess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os

from .profiles import DEFAULT_PROFILE, VllmEngineSpec, get_profile
from .sm90.bootstrap import build_bootstrap_env

logger = logging.getLogger(__name__)


@dataclass
class ServeConfig:
    """Configuration for building `vllm serve` argv."""

    base_model: str
    served_name: str
    host: str
    port: int
    dtype: str
    gpu_memory_utilization: float
    max_model_len: int
    tensor_parallel_size: int
    passthrough: list[str] = field(default_factory=list)
    language_model_only: bool = False
    enable_prefix_caching: bool = True
    reasoning_parser: str | None = None
    enforce_eager: bool = False
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    kv_cache_dtype: str = "auto"
    compilation_config: dict[str, object] | None = None
    speculative_config: dict[str, object] | None = None
    api_server_count: int = 1
    engine: VllmEngineSpec | None = None

    @classmethod
    def for_profile(
        cls,
        profile_name: str = DEFAULT_PROFILE,
        *,
        model_path_or_repo: str | None = None,
        served_name: str | None = None,
        host: str = "0.0.0.0",
        port: int = 8000,
        max_model_len: int | None = None,
        engine: VllmEngineSpec | None = None,
        passthrough: list[str] | None = None,
    ) -> ServeConfig:
        """Build a ServeConfig pre-populated from a registered ModelProfile."""
        prof = get_profile(profile_name)
        eng = engine if engine is not None else prof.engine
        combined_passthrough = list(passthrough or ()) + list(eng.extra_args)
        return cls(
            base_model=model_path_or_repo or prof.model_repo,
            served_name=served_name or prof.served_name,
            host=host,
            port=port,
            dtype=eng.dtype,
            gpu_memory_utilization=eng.gpu_memory_utilization,
            max_model_len=max_model_len if max_model_len is not None else prof.budget.max_model_len,
            tensor_parallel_size=eng.tensor_parallel_size,
            passthrough=combined_passthrough,
            language_model_only=eng.language_model_only,
            enable_prefix_caching=eng.enable_prefix_caching,
            reasoning_parser=prof.reasoning_parser,
            enforce_eager=eng.enforce_eager,
            max_num_seqs=eng.max_num_seqs,
            max_num_batched_tokens=eng.max_num_batched_tokens,
            kv_cache_dtype=eng.kv_cache_dtype,
            compilation_config=eng.compilation_config_dict(),
            speculative_config=eng.speculative.to_vllm_dict() if eng.speculative is not None else None,
            api_server_count=eng.api_server_count,
            engine=eng,
        )


def build_serve_argv(cfg: ServeConfig) -> list[str]:
    """Return the deterministic argv list to exec for `vllm serve`."""
    argv: list[str] = [
        "vllm",
        "serve",
        cfg.base_model,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--dtype",
        cfg.dtype,
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
        "--max-model-len",
        str(cfg.max_model_len),
        "--tensor-parallel-size",
        str(cfg.tensor_parallel_size),
        "--served-model-name",
        cfg.served_name,
    ]

    if cfg.enable_prefix_caching:
        argv.append("--enable-prefix-caching")
    else:
        argv.append("--no-enable-prefix-caching")

    if cfg.language_model_only:
        argv.append("--language-model-only")

    if cfg.reasoning_parser:
        argv.extend(["--reasoning-parser", cfg.reasoning_parser])

    if cfg.enforce_eager:
        argv.append("--enforce-eager")

    if cfg.max_num_seqs is not None:
        argv.extend(["--max-num-seqs", str(cfg.max_num_seqs)])

    if cfg.max_num_batched_tokens is not None:
        argv.extend(["--max-num-batched-tokens", str(cfg.max_num_batched_tokens)])

    if cfg.kv_cache_dtype != "auto":
        argv.extend(["--kv-cache-dtype", cfg.kv_cache_dtype])

    comp_cfg = (
        cfg.compilation_config
        if cfg.compilation_config is not None
        else (cfg.engine.compilation_config_dict() if cfg.engine is not None else None)
    )
    if comp_cfg is not None and not cfg.enforce_eager:
        argv.extend(["--compilation-config", json.dumps(comp_cfg, separators=(",", ":"))])

    spec_cfg = (
        cfg.speculative_config
        if cfg.speculative_config is not None
        else (
            cfg.engine.speculative.to_vllm_dict()
            if (cfg.engine is not None and cfg.engine.speculative is not None)
            else None
        )
    )
    if spec_cfg is not None:
        argv.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])

    if cfg.api_server_count > 1:
        argv.extend(["--api-server-count", str(cfg.api_server_count)])

    argv.extend(cfg.passthrough)
    return argv


def run_serve(cfg: ServeConfig) -> int:
    """Exec `vllm serve` with the composed argv and SM90 bootstrap env."""
    argv = build_serve_argv(cfg)
    sm90_spec = cfg.engine.sm90_patches if cfg.engine is not None else None
    env = build_bootstrap_env(sm90_spec, os.environ)
    logger.info("execvpe: %s", " ".join(argv))
    os.execvpe("vllm", argv, env)
    return 1  # execvpe does not return on success
