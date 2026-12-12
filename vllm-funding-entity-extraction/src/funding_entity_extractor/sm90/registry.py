"""Lazy sys.meta_path post-import patch registry for SM90 Inkling2 runtime hooks."""

from __future__ import annotations

from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
import logging
import os
import sys
from typing import Any, Callable, Sequence

from .spec import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90PatchSpec,
)

logger = logging.getLogger(__name__)

TARGET_MODULES: frozenset[str] = frozenset(
    (
        "vllm.v1.engine.core",
        "vllm.models.inkling2",
        "vllm.models.inkling2.speculator_config",
        "vllm.models.inkling2.nvidia.ops.attention",
        "vllm.models.inkling2.nvidia.attention",
        "vllm.models.inkling2.nvidia.moe",
        "vllm.models.inkling2.nvidia.loop",
        "vllm.models.inkling2.nvidia.model",
        "vllm.models.inkling2.nvidia.dspark",
    )
)

_INSTALLED_PID: int | None = None
_INSTALLED_SPEC: Sm90PatchSpec | None = None
_ACTIVE_DIGEST: str | None = None
_APPLIED_KEYS: set[tuple[int, str, str]] = set()
_LOGGED_ACTIVE: tuple[int, str] | None = None


def _is_sm90_runtime() -> bool:
    """Return True on Hopper SM90 CUDA devices or when test override env var is set."""
    if os.environ.get(ENV_FORCE_SM90_FOR_TESTS) == "1":
        return True
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (9, 0))
    except Exception:
        return False


_ENGINE_CORE_MODULE = "vllm.v1.engine.core"
_SPECULATOR_CONFIG_MODULE = "vllm.models.inkling2.speculator_config"
_OPS_ATTENTION_MODULE = "vllm.models.inkling2.nvidia.ops.attention"
_ATTENTION_MODULE = "vllm.models.inkling2.nvidia.attention"
_MOE_MODULE = "vllm.models.inkling2.nvidia.moe"
_LOOP_MODULE = "vllm.models.inkling2.nvidia.loop"
_MODEL_MODULE = "vllm.models.inkling2.nvidia.model"
_DSPARK_MODULE = "vllm.models.inkling2.nvidia.dspark"


def _apply_unit2_attention_patches(
    spec: Sm90PatchSpec,
    *,
    trigger_module: str = "vllm.models.inkling2",
) -> None:
    if not spec.has_unit2_flags:
        return
    if trigger_module == _ENGINE_CORE_MODULE:
        return

    if trigger_module == _SPECULATOR_CONFIG_MODULE:
        if spec.unlock_sm90_fp8_kv and _SPECULATOR_CONFIG_MODULE in sys.modules:
            from . import attention_sm90

            attention_sm90.apply_unlock_sm90_fp8_kv_speculator_config()
        return

    need_attention_mod = (
        spec.fix_decode_attention_plan
        or spec.unlock_sm90_fp8_kv
        or spec.onthefly_rel_bias
    )
    if need_attention_mod:
        from . import attention_sm90

        if spec.unlock_sm90_fp8_kv:
            if _SPECULATOR_CONFIG_MODULE in sys.modules:
                attention_sm90.apply_unlock_sm90_fp8_kv_speculator_config()
            if _ATTENTION_MODULE in sys.modules:
                attention_sm90.apply_unlock_sm90_fp8_kv_attention()

        if spec.fix_decode_attention_plan and any(
            mod in sys.modules
            for mod in (_OPS_ATTENTION_MODULE, _ATTENTION_MODULE, _DSPARK_MODULE)
        ):
            attention_sm90.apply_fix_decode_attention_plan()

        if spec.onthefly_rel_bias and _ATTENTION_MODULE in sys.modules:
            attention_sm90.apply_onthefly_rel_bias()

    if spec.fast_logit_softcap or spec.fuse_dspark_markov_argmax:
        need_logits = spec.fast_logit_softcap and _MODEL_MODULE in sys.modules
        need_dspark = spec.fuse_dspark_markov_argmax and _DSPARK_MODULE in sys.modules
        if need_logits or need_dspark:
            from . import logits_dspark

            if need_logits:
                logits_dspark.apply_fast_logit_softcap()
            if need_dspark:
                logits_dspark.apply_fuse_dspark_markov_argmax()


def _apply_unit3_fp8_patches(
    spec: Sm90PatchSpec,
    *,
    trigger_module: str = "vllm.models.inkling2",
) -> None:
    if not spec.has_unit3_flags:
        return

    if trigger_module in (_SPECULATOR_CONFIG_MODULE, _ENGINE_CORE_MODULE):
        return

    want_moe = (
        spec.moe_mode != "stock_w8a16"
        or spec.moe_use_stream_k
        or spec.moe_visit_topk is not None
        or spec.moe_mass_prune_threshold is not None
    )
    if want_moe and _MOE_MODULE in sys.modules:
        from . import moe_fp8_sm90

        moe_fp8_sm90.apply_moe_fp8_sm90(spec)

    need_dense = spec.dense_fp8_w8a8 and _ATTENTION_MODULE in sys.modules
    need_dspark = spec.dspark_fp8_w8a8 and _DSPARK_MODULE in sys.modules
    need_lm_model = spec.lm_head_fp8_w8a8 and _MODEL_MODULE in sys.modules
    need_lm_dspark = spec.lm_head_fp8_w8a8 and _DSPARK_MODULE in sys.modules
    if need_dense or need_dspark or need_lm_model or need_lm_dspark:
        from . import linear_fp8_sm90

        if need_dense:
            linear_fp8_sm90.apply_dense_fp8_w8a8()
        if need_dspark:
            linear_fp8_sm90.apply_dspark_fp8_w8a8()
        if need_lm_model:
            linear_fp8_sm90.apply_lm_head_fp8_w8a8_model()
        if need_lm_dspark:
            linear_fp8_sm90.apply_lm_head_fp8_w8a8_dspark()


def _apply_scheduler_patches(
    spec: Sm90PatchSpec,
    *,
    trigger_module: str = "vllm.models.inkling2",
) -> None:
    if not spec.has_scheduler_flags:
        return
    if _ENGINE_CORE_MODULE in sys.modules:
        from . import scheduler_sm90

        scheduler_sm90.apply_prefill_throttle_hysteresis(spec)


def _apply_patches(spec: Sm90PatchSpec, *, trigger_module: str = "vllm.models.inkling2") -> bool:
    """Apply active SM90 patches idempotently once target Inkling2 modules are loaded."""
    global _ACTIVE_DIGEST, _LOGGED_ACTIVE

    if not spec.enabled:
        return False
    if not _is_sm90_runtime():
        logger.debug("Skipping SM90 patches on non-SM90 runtime (trigger=%s)", trigger_module)
        return False
    vllm_mod = sys.modules.get("vllm")
    vllm_ver = getattr(vllm_mod, "__version__", None) if vllm_mod is not None else None
    if isinstance(vllm_ver, str) and vllm_ver and not vllm_ver.startswith("0.34.1"):
        logger.warning(
            "Skipping SM90 Inkling2 patches on incompatible vllm.__version__=%r (expected 0.34.1*)",
            vllm_ver,
        )
        return False

    pid = os.getpid()
    digest = spec.digest()
    key = (pid, digest, trigger_module)
    if key in _APPLIED_KEYS:
        return True

    _apply_scheduler_patches(spec, trigger_module=trigger_module)
    _apply_unit2_attention_patches(spec, trigger_module=trigger_module)
    _apply_unit3_fp8_patches(spec, trigger_module=trigger_module)

    _APPLIED_KEYS.add(key)
    _ACTIVE_DIGEST = digest
    os.environ[ENV_SM90_ACTIVE_DIGEST] = digest

    vllm_log = logging.getLogger("vllm")
    if not vllm_log.hasHandlers():
        try:
            from vllm.logger import init_logger

            init_logger("vllm")
        except Exception:
            pass
    if _LOGGED_ACTIVE != (pid, digest) and vllm_log.hasHandlers():
        _LOGGED_ACTIVE = (pid, digest)
        vllm_log.info(
            "%s%s pid=%d trigger=%s spec=%s",
            SM90_ACTIVE_LOG_PREFIX,
            digest,
            pid,
            trigger_module,
            spec.to_json(),
        )
    return True


class _PostImportLoaderWrapper(Loader):
    """Wraps a real module loader to invoke a post-exec callback without breaking loader APIs."""

    def __init__(
        self,
        wrapped: Any,
        fullname: str,
        callback: Callable[[str], None],
    ) -> None:
        self._wrapped = wrapped
        self._fullname = fullname
        self._callback = callback

    def create_module(self, spec: ModuleSpec) -> Any:
        create = getattr(self._wrapped, "create_module", None)
        if callable(create):
            return create(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        self._callback(self._fullname)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _Sm90PostImportFinder(MetaPathFinder):
    """sys.meta_path finder that triggers SM90 patch application after Inkling2 module load."""

    def __init__(self, spec: Sm90PatchSpec) -> None:
        self.patch_spec = spec
        self._in_progress: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: Any = None,
    ) -> ModuleSpec | None:
        if fullname not in TARGET_MODULES or fullname in self._in_progress:
            return None

        self._in_progress.add(fullname)
        try:
            real_spec: ModuleSpec | None = None
            for finder in list(sys.meta_path):
                if finder is self or isinstance(finder, _Sm90PostImportFinder):
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if not callable(find_spec_fn):
                    continue
                real_spec = find_spec_fn(fullname, path, target)
                if real_spec is not None:
                    break
        finally:
            self._in_progress.discard(fullname)

        if real_spec is None or real_spec.loader is None:
            return real_spec

        patch_spec = self.patch_spec
        real_spec.loader = _PostImportLoaderWrapper(
            real_spec.loader,
            fullname,
            lambda mod_name: _apply_patches(patch_spec, trigger_module=mod_name),
        )
        return real_spec


def install_spec(spec: Sm90PatchSpec) -> None:
    """Install or update the SM90 post-import hook for this process without importing vllm/torch."""
    global _INSTALLED_PID, _INSTALLED_SPEC

    # Remove any prior finder from this module so spec updates replace rather than stack.
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _Sm90PostImportFinder)]
    _INSTALLED_PID = os.getpid()
    _INSTALLED_SPEC = spec

    if not spec.enabled:
        return

    sys.meta_path.insert(0, _Sm90PostImportFinder(spec))

    for mod_name in sorted(TARGET_MODULES):
        if mod_name in sys.modules:
            _apply_patches(spec, trigger_module=mod_name)


def install_from_env() -> Sm90PatchSpec | None:
    """Parse INKLING_SM90_PATCH_SPEC from os.environ and install the post-import hook."""
    raw = os.environ.get(ENV_SM90_PATCH_SPEC, "").strip()
    if not raw:
        return None
    spec = Sm90PatchSpec.from_json(raw)
    if not spec.enabled:
        return None
    install_spec(spec)
    return spec


def get_active_digest() -> str | None:
    """Return the active SM90 patch digest for the current PID, or None."""
    if _INSTALLED_PID == os.getpid():
        return _ACTIVE_DIGEST
    return None


def reset_registry_for_tests() -> None:
    """Clear in-process registry hooks and state for deterministic unit tests."""
    global _INSTALLED_PID, _INSTALLED_SPEC, _ACTIVE_DIGEST, _LOGGED_ACTIVE
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _Sm90PostImportFinder)]
    _INSTALLED_PID = None
    _INSTALLED_SPEC = None
    _ACTIVE_DIGEST = None
    _APPLIED_KEYS.clear()
    _LOGGED_ACTIVE = None
    os.environ.pop(ENV_SM90_ACTIVE_DIGEST, None)


__all__ = [
    "TARGET_MODULES",
    "get_active_digest",
    "install_from_env",
    "install_spec",
    "reset_registry_for_tests",
]
