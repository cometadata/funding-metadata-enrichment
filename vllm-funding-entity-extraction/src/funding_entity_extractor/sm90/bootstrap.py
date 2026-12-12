"""Pure-stdlib environment and context helpers for SM90 subprocess bootstrap."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from .spec import (
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    Sm90PatchSpec,
)


def bootstrap_pythonpath_entries() -> tuple[str, str]:
    """Return (_vllm_bootstrap_dir, package_src_dir) for PYTHONPATH injection."""
    package_dir = Path(__file__).resolve().parents[1]
    bootstrap_dir = package_dir / "_vllm_bootstrap"
    src_dir = package_dir.parent
    return str(bootstrap_dir), str(src_dir)


def _prepend_pythonpath(existing: str | None, entries: tuple[str, str]) -> str:
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in (*entries, *(existing.split(os.pathsep) if existing else ())):
        if not raw:
            continue
        norm = os.path.normpath(raw)
        if norm in seen:
            continue
        seen.add(norm)
        ordered.append(raw)
    return os.pathsep.join(ordered)


def build_bootstrap_env(
    spec: Sm90PatchSpec | None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment with idempotent PYTHONPATH and SM90 patch spec."""
    env = dict(os.environ if base_env is None else base_env)
    if spec is not None and spec.enabled:
        entries = bootstrap_pythonpath_entries()
        env["PYTHONPATH"] = _prepend_pythonpath(env.get("PYTHONPATH"), entries)
        env[ENV_SM90_PATCH_SPEC] = spec.to_json()
        # Clear PID guard so spawned EngineCore / vllm serve children apply fresh.
        env.pop(ENV_SM90_PATCHED_PID, None)
    else:
        env.pop(ENV_SM90_PATCH_SPEC, None)
        env.pop(ENV_SM90_PATCHED_PID, None)
    return env


class Sm90BootstrapContext:
    """Context manager propagating SM90 bootstrap env and installing in-process hooks."""

    _MANAGED_KEYS: tuple[str, ...] = (
        "PYTHONPATH",
        ENV_SM90_PATCH_SPEC,
        ENV_SM90_PATCHED_PID,
        ENV_SM90_ACTIVE_DIGEST,
    )

    def __init__(self, spec: Sm90PatchSpec | None) -> None:
        self._spec = spec
        self._saved: dict[str, str | None] = {}

    def _restore_env(self) -> None:
        for key, prev in self._saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        self._saved = {}

    def __enter__(self) -> Sm90BootstrapContext:
        self._saved = {key: os.environ.get(key) for key in self._MANAGED_KEYS}
        try:
            updated = build_bootstrap_env(self._spec, os.environ)
            for key in self._MANAGED_KEYS:
                if key in updated:
                    os.environ[key] = updated[key]
                else:
                    os.environ.pop(key, None)

            if self._spec is not None and self._spec.enabled:
                from . import registry

                registry.install_spec(self._spec)
        except BaseException:
            self._restore_env()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._restore_env()


__all__ = [
    "Sm90BootstrapContext",
    "bootstrap_pythonpath_entries",
    "build_bootstrap_env",
]
