"""Auto-loaded sitecustomize hook delivering SM90 patch registry into spawned vLLM workers."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys

_THIS_DIR = os.path.realpath(os.path.dirname(__file__))


def _chain_downstream_sitecustomize() -> None:
    filtered_path = [
        entry
        for entry in sys.path
        if os.path.realpath(entry or os.getcwd()) != _THIS_DIR
    ]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", filtered_path)
    if spec is None or spec.loader is None:
        return
    origin = getattr(spec, "origin", None)
    if origin and os.path.realpath(os.path.dirname(origin)) == _THIS_DIR:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def _install_sm90_patches_if_configured() -> None:
    raw_spec = os.environ.get("INKLING_SM90_PATCH_SPEC", "").strip()
    if not raw_spec:
        return
    pid_str = str(os.getpid())
    if os.environ.get("_INKLING_SM90_PATCHED_PID") == pid_str:
        return

    os.environ["_INKLING_SM90_PATCHED_PID"] = pid_str

    if importlib.util.find_spec("funding_entity_extractor") is None:
        pkg_parent = os.path.dirname(os.path.dirname(_THIS_DIR))
        if os.path.isdir(os.path.join(pkg_parent, "funding_entity_extractor")):
            sys.path.insert(0, pkg_parent)

    from funding_entity_extractor.sm90 import registry

    registry.install_from_env()


_chain_downstream_sitecustomize()
_install_sm90_patches_if_configured()
