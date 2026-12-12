"""Native vLLM V1 EngineCore prefill-throttle hysteresis patch for SM90 decode batching."""

from __future__ import annotations

import functools
import importlib
import sys
from typing import Any

from .spec import Sm90PatchSpec

_ENGINE_CORE_MODULE = "vllm.v1.engine.core"


def apply_prefill_throttle_hysteresis(spec: Sm90PatchSpec) -> bool:
    """Patch `vllm.v1.engine.core.EngineCore._should_throttle_prefills` with hysteresis gating.

    Prevents trickle prefill admission from breaking monolithic FULL CUDA graph decode steps
    into repeated PIECEWISE mixed steps by batching refills between `low_ratio` and `high_ratio`.
    """
    if spec.prefill_throttle_low_ratio is None:
        return False

    core_mod = sys.modules.get(_ENGINE_CORE_MODULE)
    if core_mod is None:
        core_mod = importlib.import_module(_ENGINE_CORE_MODULE)

    engine_core_cls = getattr(core_mod, "EngineCore", None)
    if engine_core_cls is None or not hasattr(engine_core_cls, "_should_throttle_prefills"):
        return False

    if getattr(engine_core_cls, "_sm90_patched_prefill_throttle", False):
        setattr(engine_core_cls, "_sm90_sched_spec", spec)
        return False

    orig_fn = engine_core_cls._should_throttle_prefills

    @functools.wraps(orig_fn)
    def _patched_should_throttle_prefills(self: Any) -> bool:
        active_spec: Sm90PatchSpec = getattr(
            engine_core_cls, "_sm90_sched_spec", spec
        )
        low_ratio = active_spec.prefill_throttle_low_ratio
        if low_ratio is None:
            return bool(orig_fn(self))

        sched = getattr(self, "scheduler", None)
        if sched is None:
            return bool(orig_fn(self))

        running = getattr(sched, "running", None)
        if not running:
            self._sm90_refill_open = True
            return False

        has_waiting = (
            bool(getattr(sched, "waiting", None))
            or bool(getattr(sched, "kv_holding_waiting", None))
            or bool(getattr(sched, "async_kv_waiting", None))
        )
        if not has_waiting:
            self._sm90_refill_open = False
            return bool(orig_fn(self))

        max_reqs = int(
            getattr(sched, "max_num_active_reqs", None)
            or getattr(sched, "max_num_running_reqs", None)
            or 512
        )
        low_wm = max(1, int(max_reqs * float(low_ratio)))
        high_wm = max(
            low_wm,
            int(max_reqs * float(active_spec.prefill_throttle_high_ratio)),
        )
        n_run = len(running)
        refill_open = bool(getattr(self, "_sm90_refill_open", True))
        if n_run < low_wm:
            refill_open = True
        elif n_run >= high_wm:
            refill_open = False
        self._sm90_refill_open = refill_open
        return (not refill_open) or bool(orig_fn(self))

    setattr(engine_core_cls, "_sm90_orig_should_throttle_prefills", orig_fn)
    setattr(engine_core_cls, "_sm90_sched_spec", spec)
    setattr(
        engine_core_cls,
        "_should_throttle_prefills",
        _patched_should_throttle_prefills,
    )
    setattr(engine_core_cls, "_sm90_patched_prefill_throttle", True)
    return True


__all__ = ["apply_prefill_throttle_hysteresis"]
