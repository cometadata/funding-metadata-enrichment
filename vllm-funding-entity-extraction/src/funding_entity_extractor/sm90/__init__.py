"""SM90 Hopper patch specification, bootstrap environment, and lazy import registry."""

from .bootstrap import Sm90BootstrapContext, bootstrap_pythonpath_entries, build_bootstrap_env
from .spec import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90MoeMode,
    Sm90PatchSpec,
)

__all__ = [
    "ENV_FORCE_SM90_FOR_TESTS",
    "ENV_SM90_ACTIVE_DIGEST",
    "ENV_SM90_PATCHED_PID",
    "ENV_SM90_PATCH_SPEC",
    "SM90_ACTIVE_LOG_PREFIX",
    "Sm90BootstrapContext",
    "Sm90MoeMode",
    "Sm90PatchSpec",
    "bootstrap_pythonpath_entries",
    "build_bootstrap_env",
]
