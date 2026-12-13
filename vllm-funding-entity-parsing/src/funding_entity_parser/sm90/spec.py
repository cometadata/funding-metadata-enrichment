"""Pure-stdlib SM90 Hopper patch specification and canonical digest helpers."""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from typing import Any, Literal, Mapping

ENV_SM90_PATCH_SPEC = "INKLING_SM90_PATCH_SPEC"
ENV_SM90_PATCHED_PID = "_INKLING_SM90_PATCHED_PID"
ENV_SM90_ACTIVE_DIGEST = "INKLING_SM90_ACTIVE_DIGEST"
ENV_FORCE_SM90_FOR_TESTS = "_INKLING_FORCE_SM90_FOR_TESTS"
SM90_ACTIVE_LOG_PREFIX = "INKLING_SM90_PATCHES_ACTIVE="

Sm90MoeMode = Literal[
    "stock_w8a16",
    "humming_w8a8_per_channel",
    "triton_w8a8_block128",
]

_VALID_MOE_MODES: frozenset[str] = frozenset(
    ("stock_w8a16", "humming_w8a8_per_channel", "triton_w8a8_block128")
)
_MOE_VISIT_COUNT = 48


@dataclass(frozen=True, slots=True)
class Sm90PatchSpec:
    """Declarative SM90 patch flags propagated to spawned vLLM worker processes."""

    enabled: bool = True
    fix_decode_attention_plan: bool = False
    unlock_sm90_fp8_kv: bool = False
    onthefly_rel_bias: bool = False
    fast_logit_softcap: bool = False
    fuse_dspark_markov_argmax: bool = False
    moe_mode: Sm90MoeMode = "stock_w8a16"
    moe_use_stream_k: bool = False
    moe_visit_topk: tuple[int, ...] | None = None
    moe_mass_prune_threshold: float | None = None
    dense_fp8_w8a8: bool = False
    dspark_fp8_w8a8: bool = False
    lm_head_fp8_w8a8: bool = False
    prefill_throttle_low_ratio: float | None = None
    prefill_throttle_high_ratio: float = 0.90

    def __post_init__(self) -> None:
        if self.moe_mode not in _VALID_MOE_MODES:
            raise ValueError(
                f"Unsupported moe_mode {self.moe_mode!r}; expected one of {sorted(_VALID_MOE_MODES)}"
            )
        if self.moe_visit_topk is not None:
            if not isinstance(self.moe_visit_topk, tuple):
                raise ValueError("moe_visit_topk must be a tuple of 48 ints or None")
            if len(self.moe_visit_topk) != _MOE_VISIT_COUNT:
                raise ValueError(
                    f"moe_visit_topk must have length {_MOE_VISIT_COUNT}, got {len(self.moe_visit_topk)}"
                )
            for idx, val in enumerate(self.moe_visit_topk):
                if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 8):
                    raise ValueError(
                        f"moe_visit_topk[{idx}] must be an int in 1..8, got {val!r}"
                    )
        if self.moe_mass_prune_threshold is not None:
            val = self.moe_mass_prune_threshold
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not (0.0 < float(val) <= 1.0)
            ):
                raise ValueError(
                    f"moe_mass_prune_threshold must satisfy 0.0 < val <= 1.0, got {val!r}"
                )
        high_r = self.prefill_throttle_high_ratio
        if (
            isinstance(high_r, bool)
            or not isinstance(high_r, (int, float))
            or not math.isfinite(high_r)
            or not (0.0 < float(high_r) <= 1.0)
        ):
            raise ValueError(
                f"prefill_throttle_high_ratio must satisfy 0.0 < val <= 1.0, got {high_r!r}"
            )
        if self.prefill_throttle_low_ratio is not None:
            low_r = self.prefill_throttle_low_ratio
            if (
                isinstance(low_r, bool)
                or not isinstance(low_r, (int, float))
                or not math.isfinite(low_r)
                or not (0.0 < float(low_r) <= 1.0)
            ):
                raise ValueError(
                    f"prefill_throttle_low_ratio must satisfy 0.0 < val <= 1.0, got {low_r!r}"
                )
            if float(low_r) > float(high_r):
                raise ValueError(
                    "prefill_throttle_low_ratio must be <= prefill_throttle_high_ratio, "
                    f"got {low_r!r} > {high_r!r}"
                )

    @property
    def has_unit2_flags(self) -> bool:
        return bool(
            self.fix_decode_attention_plan
            or self.unlock_sm90_fp8_kv
            or self.onthefly_rel_bias
            or self.fast_logit_softcap
            or self.fuse_dspark_markov_argmax
        )

    @property
    def has_unit3_flags(self) -> bool:
        return bool(
            self.moe_mode != "stock_w8a16"
            or self.moe_use_stream_k
            or self.moe_visit_topk is not None
            or self.moe_mass_prune_threshold is not None
            or self.dense_fp8_w8a8
            or self.dspark_fp8_w8a8
            or self.lm_head_fp8_w8a8
        )

    @property
    def has_scheduler_flags(self) -> bool:
        return self.prefill_throttle_low_ratio is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fix_decode_attention_plan": self.fix_decode_attention_plan,
            "unlock_sm90_fp8_kv": self.unlock_sm90_fp8_kv,
            "onthefly_rel_bias": self.onthefly_rel_bias,
            "fast_logit_softcap": self.fast_logit_softcap,
            "fuse_dspark_markov_argmax": self.fuse_dspark_markov_argmax,
            "moe_mode": self.moe_mode,
            "moe_use_stream_k": self.moe_use_stream_k,
            "moe_visit_topk": (
                list(self.moe_visit_topk) if self.moe_visit_topk is not None else None
            ),
            "moe_mass_prune_threshold": self.moe_mass_prune_threshold,
            "dense_fp8_w8a8": self.dense_fp8_w8a8,
            "dspark_fp8_w8a8": self.dspark_fp8_w8a8,
            "lm_head_fp8_w8a8": self.lm_head_fp8_w8a8,
            "prefill_throttle_low_ratio": self.prefill_throttle_low_ratio,
            "prefill_throttle_high_ratio": self.prefill_throttle_high_ratio,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Sm90PatchSpec:
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for Sm90PatchSpec, got {type(data).__name__}")
        allowed = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown Sm90PatchSpec fields: {sorted(unknown)}")

        kwargs: dict[str, Any] = dict(data)
        raw_topk = kwargs.get("moe_visit_topk")
        if raw_topk is not None:
            if isinstance(raw_topk, (str, bytes)) or not isinstance(raw_topk, (list, tuple)):
                raise ValueError(
                    f"moe_visit_topk must be a list/tuple of 48 ints or None, got {type(raw_topk).__name__}"
                )
            kwargs["moe_visit_topk"] = tuple(raw_topk)
        return cls(**kwargs)

    def to_json(self) -> str:
        """Return canonical compact JSON for environment propagation and hashing."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    @classmethod
    def from_json(cls, raw: str) -> Sm90PatchSpec:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for Sm90PatchSpec, got {type(parsed).__name__}")
        return cls.from_dict(parsed)

    def digest(self) -> str:
        """Return the first 16 hex chars of SHA-256 over canonical to_json()."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()[:16]

    @classmethod
    def unit1_default(cls) -> Sm90PatchSpec:
        """Return Unit 1 default spec verifying bootstrap delivery with Unit 2/3 kernels off."""
        return cls(enabled=True)

    @classmethod
    def unit2_default(cls) -> Sm90PatchSpec:
        """Return Unit 2 default spec enabling SM90 attention, FP8 KV, and logits patches."""
        return cls(
            enabled=True,
            fix_decode_attention_plan=True,
            unlock_sm90_fp8_kv=True,
            onthefly_rel_bias=True,
            fast_logit_softcap=True,
            fuse_dspark_markov_argmax=True,
        )

    @classmethod
    def unit3_default(cls) -> Sm90PatchSpec:
        """Return Unit 3 default spec enabling SM90 W8A8 FP8 MoE and dense linear patches."""
        return cls(
            enabled=True,
            fix_decode_attention_plan=True,
            unlock_sm90_fp8_kv=True,
            onthefly_rel_bias=True,
            fast_logit_softcap=True,
            fuse_dspark_markov_argmax=True,
            moe_mode="humming_w8a8_per_channel",
            moe_use_stream_k=False,
            moe_visit_topk=None,
            moe_mass_prune_threshold=None,
            dense_fp8_w8a8=True,
            dspark_fp8_w8a8=True,
            lm_head_fp8_w8a8=True,
        )

    @classmethod
    def sm90_verified_default(cls) -> Sm90PatchSpec:
        """Return empirically verified SM90 production spec preserving BF16 KV and stock contiguous rel-bias."""
        return cls(
            enabled=True,
            fix_decode_attention_plan=True,
            unlock_sm90_fp8_kv=False,
            onthefly_rel_bias=False,
            fast_logit_softcap=True,
            fuse_dspark_markov_argmax=True,
            moe_mode="humming_w8a8_per_channel",
            moe_use_stream_k=False,
            moe_visit_topk=None,
            moe_mass_prune_threshold=None,
            dense_fp8_w8a8=True,
            dspark_fp8_w8a8=True,
            lm_head_fp8_w8a8=True,
            prefill_throttle_low_ratio=0.50,
            prefill_throttle_high_ratio=0.90,
        )


__all__ = [
    "ENV_FORCE_SM90_FOR_TESTS",
    "ENV_SM90_ACTIVE_DIGEST",
    "ENV_SM90_PATCHED_PID",
    "ENV_SM90_PATCH_SPEC",
    "SM90_ACTIVE_LOG_PREFIX",
    "Sm90MoeMode",
    "Sm90PatchSpec",
]
