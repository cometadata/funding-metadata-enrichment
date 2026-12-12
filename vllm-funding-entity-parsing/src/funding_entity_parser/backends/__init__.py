"""Execution backend protocol, metrics snapshot, and lazy backend factory."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable, Iterator, Protocol, runtime_checkable

from ..codecs import detect_model_prompt_template
from ..models import RawGeneration
from ..planner import WindowBatch
from ..profiles import BackendKind, ModelProfile, VllmEngineSpec
from ..tokenization import TokenPromptEncoder


@dataclass(frozen=True, slots=True)
class CompletedWindow:
    """Backend execution result paired with its WindowBatch.window_seq."""

    window_seq: int
    generations: tuple[RawGeneration, ...]


@dataclass(frozen=True, slots=True)
class EngineMetricsSnapshot:
    """Measured backend telemetry for run reports and ablation logs."""

    backend_kind: BackendKind
    engine_version: str
    gpu_name: str
    peak_gpu_memory_mb: float
    model_load_seconds: float
    selected_moe_kernel: str | None = None
    spec_decode_mean_acceptance_length: float | None = None
    prefix_cache_hit_rate: float | None = None
    selected_sm90_patch_digest: str | None = None


@runtime_checkable
class InferenceBackend(Protocol):
    """Uniform synchronous lifecycle and window-stream contract for GPU and HTTP backends."""

    def open(self) -> None: ...

    def close(self) -> None: ...

    def generate_windows(
        self,
        windows: Iterable[WindowBatch],
    ) -> Iterator[CompletedWindow]:
        """Execute batches and yield CompletedWindow strictly in sequential window_seq order."""
        ...

    def metrics_snapshot(self) -> EngineMetricsSnapshot: ...


@dataclass(frozen=True, slots=True)
class BackendConnectionSpec:
    """Connection and scheduling parameters for selecting and constructing a backend."""

    kind: BackendKind
    model_path_or_repo: str | None = None
    vllm_url: str = "http://localhost:8000"
    served_name: str | None = None
    concurrency: int = 256
    http_micro_batch_size: int = 24
    long_context_concurrency: int = 32
    request_timeout: float = 300.0
    max_retries: int = 3
    max_in_flight_windows: int = 3
    engine: VllmEngineSpec | None = None
    max_model_len: int | None = None
    retry_initial_delay: float = 0.5
    retry_max_delay: float = 30.0
    retry_jitter: float = 0.5

    def __post_init__(self) -> None:
        if self.concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if self.http_micro_batch_size <= 0:
            raise ValueError("http_micro_batch_size must be positive")
        if self.long_context_concurrency <= 0:
            raise ValueError("long_context_concurrency must be positive")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if self.max_retries <= 0:
            raise ValueError("max_retries must be positive")
        if self.max_in_flight_windows <= 0:
            raise ValueError("max_in_flight_windows must be positive")
        if self.max_model_len is not None and self.max_model_len <= 0:
            raise ValueError("max_model_len must be positive or None")


def open_backend(
    spec: BackendConnectionSpec,
    *,
    profile: ModelProfile,
    token_encoder: TokenPromptEncoder | None = None,
) -> InferenceBackend:
    """Lazy-import and instantiate the requested backend without importing vllm or torch."""
    engine = spec.engine if spec.engine is not None else profile.engine
    served_name = spec.served_name or profile.served_name

    if spec.kind in ("offline", "offline-async"):
        raw_replicas = os.environ.get("INKLING_GPU_REPLICAS", "").strip()
        env_replicas = int(raw_replicas) if raw_replicas else 0
        if env_replicas < 0:
            raise ValueError(f"INKLING_GPU_REPLICAS must be >= 0, got {env_replicas}")
        n_replicas = env_replicas or engine.gpu_replicas
        if n_replicas >= 2:
            from .vllm_offline import MultiReplicaOfflineVllmBackend

            return MultiReplicaOfflineVllmBackend(
                backend_kind=spec.kind,
                n_replicas=n_replicas,
                profile=profile,
                engine=engine,
                model_path_or_repo=spec.model_path_or_repo,
                max_model_len=spec.max_model_len,
                max_in_flight_windows=spec.max_in_flight_windows,
                token_encoder=token_encoder,
            )

    if spec.kind == "offline":
        from .vllm_offline import OfflineVllmBackend

        return OfflineVllmBackend(
            profile=profile,
            engine=engine,
            model_path_or_repo=spec.model_path_or_repo,
            max_model_len=spec.max_model_len,
            token_encoder=token_encoder,
        )

    if spec.kind == "offline-async":
        from .vllm_offline import OfflineVllmAsyncBackend

        return OfflineVllmAsyncBackend(
            profile=profile,
            engine=engine,
            model_path_or_repo=spec.model_path_or_repo,
            max_model_len=spec.max_model_len,
            max_in_flight_windows=spec.max_in_flight_windows,
            token_encoder=token_encoder,
        )

    if spec.kind == "completions":
        from .http_online import OnlineCompletionsBackend

        return OnlineCompletionsBackend(
            vllm_url=spec.vllm_url,
            served_name=served_name,
            profile=profile,
            token_encoder=token_encoder,
            concurrency=spec.concurrency,
            micro_batch_size=spec.http_micro_batch_size,
            long_context_concurrency=spec.long_context_concurrency,
            request_timeout=spec.request_timeout,
            max_retries=spec.max_retries,
            max_in_flight_windows=spec.max_in_flight_windows,
            retry_initial_delay=spec.retry_initial_delay,
            retry_max_delay=spec.retry_max_delay,
            retry_jitter=spec.retry_jitter,
        )

    if spec.kind == "chat":
        from .http_online import OnlineChatBackend

        return OnlineChatBackend(
            vllm_url=spec.vllm_url,
            served_name=served_name,
            profile=profile,
            concurrency=spec.concurrency,
            request_timeout=spec.request_timeout,
            max_retries=spec.max_retries,
            max_in_flight_windows=spec.max_in_flight_windows,
            retry_initial_delay=spec.retry_initial_delay,
            retry_max_delay=spec.retry_max_delay,
            retry_jitter=spec.retry_jitter,
            prompt_template=detect_model_prompt_template(spec.model_path_or_repo, "stock_137"),
        )

    raise ValueError(f"Unsupported backend kind: {spec.kind!r}")


__all__ = [
    "BackendConnectionSpec",
    "CompletedWindow",
    "EngineMetricsSnapshot",
    "InferenceBackend",
    "open_backend",
]
