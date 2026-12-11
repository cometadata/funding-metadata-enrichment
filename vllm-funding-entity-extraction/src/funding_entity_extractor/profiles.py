"""Model profiles, token budgets, and vLLM engine specs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

CudagraphMode = Literal[
    "AUTO",
    "NONE",
    "PIECEWISE",
    "FULL",
    "FULL_DECODE_ONLY",
    "FULL_AND_PIECEWISE",
]
KvCacheDtype = Literal["auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"]
TokenizerMode = Literal["tiktoken", "native"]
BackendKind = Literal["offline", "offline-async", "completions", "chat"]
CodecKind = Literal["inkling-tokens"]

_VALID_CUDAGRAPH_MODES = frozenset(
    ("AUTO", "NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
)
_VALID_KV_CACHE_DTYPES = frozenset(("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"))
_VALID_TOKENIZER_MODES = frozenset(("tiktoken", "native"))
_VALID_BACKEND_KINDS = frozenset(("offline", "offline-async", "completions", "chat"))
_VALID_CODEC_KINDS = frozenset(("inkling-tokens",))

DEFAULT_PROFILE = "inkling-2-mini"
LEGACY_LLAMA_BRANCH = "llama-3.1-8b-funding-entity-extraction"

INKLING_MODEL_REPO = (
    "cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant"
)
INKLING_EXPECTED_VLLM_ARCH = "Inkling2LoopForConditionalGeneration"

_INKLING_STOP_IDS_DIRECT: tuple[int, ...] = (200010, 200006)
_INKLING_STOP_IDS_NONE: tuple[int, ...] = (200006,)


class AssistantPrefillMode(str, Enum):
    """Single switch controlling Inkling prompt suffix tokens and stop token IDs."""

    DIRECT_TEXT = "direct_text"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class TokenBudget:
    """Hard token and character limits enforced before GPU dispatch."""

    max_model_len: int
    max_output_tokens: int
    min_output_reserve: int
    max_input_chars: int | None = None

    def __post_init__(self) -> None:
        if self.min_output_reserve <= 0:
            raise ValueError("min_output_reserve must be positive")
        if self.max_output_tokens < self.min_output_reserve:
            raise ValueError("max_output_tokens must be >= min_output_reserve")
        if self.max_model_len <= self.max_output_tokens:
            raise ValueError("max_model_len must exceed max_output_tokens")
        if self.max_input_chars is not None and self.max_input_chars <= 0:
            raise ValueError("max_input_chars must be positive or None")

    @property
    def max_prompt_tokens(self) -> int:
        return self.max_model_len - self.min_output_reserve


@dataclass(frozen=True, slots=True)
class DSparkMtpSpec:
    """DSpark multi-token prediction drafter config for Inkling mtp.safetensors."""

    num_speculative_tokens: Literal[7] = 7
    draft_sample_method: Literal["probabilistic", "greedy"] | None = "greedy"

    def __post_init__(self) -> None:
        if self.num_speculative_tokens != 7:
            raise ValueError("num_speculative_tokens must be 7 for Inkling2 DSpark MTP")
        if self.draft_sample_method is not None and self.draft_sample_method not in (
            "probabilistic",
            "greedy",
        ):
            raise ValueError("draft_sample_method must be 'probabilistic', 'greedy', or None")

    def to_vllm_dict(self) -> dict[str, object]:
        cfg: dict[str, object] = {
            "method": "dspark",
            "num_speculative_tokens": self.num_speculative_tokens,
        }
        if self.draft_sample_method is not None:
            cfg["draft_sample_method"] = self.draft_sample_method
        return cfg


@dataclass(frozen=True, slots=True)
class LoopGuardSpec:
    """Repetition abort guard for runaway greedy decode loops."""

    enabled: bool = False
    min_period_tokens: int = 32
    min_consecutive_repeats: int = 6

    def __post_init__(self) -> None:
        if self.min_period_tokens < 8 or self.min_consecutive_repeats < 3:
            raise ValueError("loop guard thresholds are too aggressive for JSON output")


@dataclass(frozen=True, slots=True)
class VllmEngineSpec:
    """GPU serving and kernel flags shared by offline vLLM and vllm serve."""

    dtype: str = "auto"
    gpu_memory_utilization: float = 0.92
    tensor_parallel_size: int = 1
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    language_model_only: bool = True
    enforce_eager: bool = False
    cudagraph_mode: CudagraphMode = "AUTO"
    cudagraph_capture_sizes: tuple[int, ...] | None = None
    kv_cache_dtype: KvCacheDtype = "auto"
    kv_cache_dtype_skip_layers: tuple[int, ...] = ()
    enable_prefix_caching: bool = False
    speculative: DSparkMtpSpec | None = None
    loop_guard: LoopGuardSpec = field(default_factory=LoopGuardSpec)
    api_server_count: int = 1
    seed: int = 0
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (0.1 <= self.gpu_memory_utilization <= 0.99):
            raise ValueError("gpu_memory_utilization must lie in [0.1, 0.99]")
        if self.max_num_seqs <= 0 or self.max_num_batched_tokens <= 0:
            raise ValueError("batch limits must be positive")
        if self.tensor_parallel_size <= 0 or self.api_server_count <= 0:
            raise ValueError("parallelism counts must be positive")
        if self.cudagraph_mode not in _VALID_CUDAGRAPH_MODES:
            raise ValueError(f"unsupported cudagraph_mode {self.cudagraph_mode!r}")
        if self.kv_cache_dtype not in _VALID_KV_CACHE_DTYPES:
            raise ValueError(f"unsupported kv_cache_dtype {self.kv_cache_dtype!r}")
        if self.cudagraph_capture_sizes is not None:
            if not self.cudagraph_capture_sizes or any(
                s <= 0 for s in self.cudagraph_capture_sizes
            ):
                raise ValueError("cudagraph_capture_sizes must contain positive integers")
        if any(layer < 0 for layer in self.kv_cache_dtype_skip_layers):
            raise ValueError("kv_cache_dtype_skip_layers indices must be non-negative")

    def resolved_capture_sizes(self) -> tuple[int, ...]:
        """Compute power-of-two CUDA graph capture sizes covering max_num_seqs * (K + 1)."""
        if self.enforce_eager or self.cudagraph_mode == "NONE":
            return ()
        if self.cudagraph_capture_sizes is not None:
            return tuple(sorted(set(self.cudagraph_capture_sizes)))
        k = self.speculative.num_speculative_tokens if self.speculative is not None else 0
        target = self.max_num_seqs * (k + 1)
        sizes: list[int] = []
        size = 1
        while size < target:
            sizes.append(size)
            size *= 2
        sizes.append(size)
        return tuple(sizes)

    def compilation_config_dict(self) -> dict[str, object] | None:
        """Build vLLM V1 compilation_config dict, or None when using native defaults or eager."""
        if self.enforce_eager:
            return None
        if self.cudagraph_mode == "AUTO":
            if self.cudagraph_capture_sizes is None:
                return None
            return {"cudagraph_capture_sizes": list(self.resolved_capture_sizes())}
        if self.cudagraph_mode == "NONE":
            return {"cudagraph_mode": "NONE"}
        return {
            "cudagraph_mode": self.cudagraph_mode,
            "cudagraph_capture_sizes": list(self.resolved_capture_sizes()),
        }


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Single source of truth for model serving, prompt encoding, and budget defaults."""

    name: str
    model_repo: str
    served_name: str
    codec_kind: CodecKind
    default_backend: BackendKind
    budget: TokenBudget
    engine: VllmEngineSpec
    chat_template_kwargs: tuple[tuple[str, object], ...] = ()
    reasoning_parser: str | None = None
    assistant_prefill: AssistantPrefillMode = AssistantPrefillMode.NONE
    tokenizer_mode: TokenizerMode = "tiktoken"
    expected_vllm_architecture: str | None = None

    def __post_init__(self) -> None:
        if self.codec_kind not in _VALID_CODEC_KINDS:
            raise ValueError(f"unsupported codec_kind {self.codec_kind!r}")
        if self.default_backend not in _VALID_BACKEND_KINDS:
            raise ValueError(f"unsupported default_backend {self.default_backend!r}")
        if self.tokenizer_mode not in _VALID_TOKENIZER_MODES:
            raise ValueError(f"unsupported tokenizer_mode {self.tokenizer_mode!r}")
        if self.uses_inkling_envelope and self.engine.kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Inkling2 KV cache dtype must be 'auto' or 'bfloat16'")

    @property
    def uses_inkling_envelope(self) -> bool:
        return self.codec_kind == "inkling-tokens"

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        """Derive stop token IDs directly from assistant_prefill so they never drift."""
        if self.codec_kind == "inkling-tokens":
            if self.assistant_prefill is AssistantPrefillMode.DIRECT_TEXT:
                return _INKLING_STOP_IDS_DIRECT
            return _INKLING_STOP_IDS_NONE
        return ()

    def chat_template_kwargs_dict(self) -> dict[str, object]:
        return dict(self.chat_template_kwargs)


_PROFILES: dict[str, ModelProfile] = {
    DEFAULT_PROFILE: ModelProfile(
        name=DEFAULT_PROFILE,
        model_repo=INKLING_MODEL_REPO,
        served_name=DEFAULT_PROFILE,
        codec_kind="inkling-tokens",
        default_backend="offline",
        budget=TokenBudget(
            max_model_len=24576,
            max_output_tokens=4096,
            min_output_reserve=4096,
            max_input_chars=None,
        ),
        engine=VllmEngineSpec(
            dtype="auto",
            gpu_memory_utilization=0.92,
            tensor_parallel_size=1,
            max_num_seqs=192,
            max_num_batched_tokens=16384,
            language_model_only=True,
            enforce_eager=False,
            cudagraph_mode="AUTO",
            cudagraph_capture_sizes=None,
            kv_cache_dtype="auto",
            enable_prefix_caching=True,
            speculative=DSparkMtpSpec(num_speculative_tokens=7),
        ),
        chat_template_kwargs=(("reasoning_effort", "none"),),
        reasoning_parser="inkling",
        assistant_prefill=AssistantPrefillMode.DIRECT_TEXT,
        tokenizer_mode="tiktoken",
        expected_vllm_architecture=INKLING_EXPECTED_VLLM_ARCH,
    ),
}


def get_profile(name: str = DEFAULT_PROFILE) -> ModelProfile:
    """Return a registered ModelProfile by name, raising KeyError on unknown names."""
    try:
        return _PROFILES[name]
    except KeyError:
        valid = ", ".join(sorted(_PROFILES))
        if name.strip().lower().startswith("llama"):
            raise KeyError(
                f"Model profile {name!r} is deprecated on this branch. "
                f"Pre-Inkling Llama inference moved to git branch {LEGACY_LLAMA_BRANCH!r}. "
                f"Valid profiles on this branch: {valid}"
            ) from None
        raise KeyError(f"Unknown model profile {name!r}. Valid profiles: {valid}") from None


def list_profiles() -> tuple[str, ...]:
    """Return sorted registered profile names."""
    return tuple(sorted(_PROFILES))
