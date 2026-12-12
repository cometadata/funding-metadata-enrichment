from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from funding_entity_extractor.sm90 import (
    ENV_FORCE_SM90_FOR_TESTS,
    ENV_SM90_ACTIVE_DIGEST,
    ENV_SM90_PATCHED_PID,
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90BootstrapContext,
    Sm90PatchSpec,
    bootstrap_pythonpath_entries,
    build_bootstrap_env,
    registry,
)


def _create_fake_vllm_tree(root: Path) -> Path:
    vllm_dir = root / "vllm"
    models_dir = vllm_dir / "models"
    inkling_dir = models_dir / "inkling2"
    nvidia_dir = inkling_dir / "nvidia"
    nvidia_dir.mkdir(parents=True)
    (vllm_dir / "__init__.py").write_text("__version__ = '0.34.1rc1.dev353'\n", encoding="utf-8")
    (models_dir / "__init__.py").write_text("", encoding="utf-8")
    (inkling_dir / "__init__.py").write_text("MARKER = 'inkling2'\n", encoding="utf-8")
    (nvidia_dir / "__init__.py").write_text("", encoding="utf-8")
    (nvidia_dir / "model.py").write_text("MODEL_MARKER = 'nvidia_model'\n", encoding="utf-8")
    return root


def test_sm90_patch_spec_roundtrip_digest_and_validation():
    spec = Sm90PatchSpec.unit1_default()
    assert spec.enabled is True
    assert spec.has_unit2_flags is False
    assert spec.has_unit3_flags is False
    assert len(spec.digest()) == 16
    assert Sm90PatchSpec.from_json(spec.to_json()) == spec
    assert Sm90PatchSpec.from_dict(spec.to_dict()) == spec
    assert spec.digest() == Sm90PatchSpec.from_json(spec.to_json()).digest()

    custom = Sm90PatchSpec(
        enabled=True,
        fix_decode_attention_plan=True,
        unlock_sm90_fp8_kv=True,
        moe_mode="humming_w8a8_per_channel",
        moe_visit_topk=tuple([8] * 24 + [6] * 24),
        moe_mass_prune_threshold=0.95,
        dense_fp8_w8a8=True,
    )
    assert custom.has_unit2_flags is True
    assert custom.has_unit3_flags is True
    assert Sm90PatchSpec.from_json(custom.to_json()) == custom
    assert custom.digest() != spec.digest()

    with pytest.raises(ValueError, match="Unsupported moe_mode"):
        Sm90PatchSpec(moe_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length 48"):
        Sm90PatchSpec(moe_visit_topk=(8,) * 47)
    with pytest.raises(ValueError, match="int in 1..8"):
        Sm90PatchSpec(moe_visit_topk=(0,) + (8,) * 47)
    with pytest.raises(ValueError, match="int in 1..8"):
        Sm90PatchSpec(moe_visit_topk=(9,) + (8,) * 47)
    with pytest.raises(ValueError, match="int in 1..8"):
        Sm90PatchSpec(moe_visit_topk=(True,) + (8,) * 47)
    with pytest.raises(ValueError, match="0.0 < val <= 1.0"):
        Sm90PatchSpec(moe_mass_prune_threshold=0.0)
    with pytest.raises(ValueError, match="0.0 < val <= 1.0"):
        Sm90PatchSpec(moe_mass_prune_threshold=1.1)
    with pytest.raises(ValueError, match="0.0 < val <= 1.0"):
        Sm90PatchSpec(moe_mass_prune_threshold=float("nan"))
    with pytest.raises(ValueError, match="Unknown Sm90PatchSpec fields"):
        Sm90PatchSpec.from_dict({"enabled": True, "bogus": 1})


def test_bootstrap_layout_env_idempotency_and_context_restore(monkeypatch):
    bootstrap_dir, src_dir = bootstrap_pythonpath_entries()
    assert (Path(bootstrap_dir) / "sitecustomize.py").is_file()
    assert not (Path(bootstrap_dir) / "__init__.py").exists()
    assert (Path(src_dir) / "funding_entity_extractor" / "__init__.py").is_file()

    spec = Sm90PatchSpec.unit1_default()
    base = {
        "PYTHONPATH": f"/custom/a{os.pathsep}{src_dir}",
        ENV_SM90_PATCHED_PID: "99999",
    }
    env1 = build_bootstrap_env(spec, base)
    parts1 = env1["PYTHONPATH"].split(os.pathsep)
    assert parts1[:3] == [bootstrap_dir, src_dir, "/custom/a"]
    assert env1[ENV_SM90_PATCH_SPEC] == spec.to_json()
    assert ENV_SM90_PATCHED_PID not in env1

    # Repeating build_bootstrap_env must stay idempotent with no duplicate PYTHONPATH entries.
    env2 = build_bootstrap_env(spec, env1)
    assert env2["PYTHONPATH"] == env1["PYTHONPATH"]

    # Disabled or None spec clears INKLING_SM90_PATCH_SPEC.
    env_disabled = build_bootstrap_env(Sm90PatchSpec(enabled=False), env1)
    assert ENV_SM90_PATCH_SPEC not in env_disabled
    assert ENV_SM90_PATCHED_PID not in env_disabled
    env_none = build_bootstrap_env(None, env1)
    assert ENV_SM90_PATCH_SPEC not in env_none

    # Context manager restores os.environ cleanly even on exception.
    monkeypatch.setenv("PYTHONPATH", "/orig/path")
    monkeypatch.delenv(ENV_SM90_PATCH_SPEC, raising=False)
    monkeypatch.delenv(ENV_SM90_PATCHED_PID, raising=False)
    try:
        with Sm90BootstrapContext(spec):
            assert os.environ[ENV_SM90_PATCH_SPEC] == spec.to_json()
            assert os.environ["PYTHONPATH"].startswith(bootstrap_dir)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    finally:
        registry.reset_registry_for_tests()

    assert os.environ["PYTHONPATH"] == "/orig/path"
    assert ENV_SM90_PATCH_SPEC not in os.environ
    assert ENV_SM90_PATCHED_PID not in os.environ


def test_subprocess_sitecustomize_auto_activates_on_inkling2_import_and_chains(tmp_path: Path):
    fake_vllm_root = _create_fake_vllm_tree(tmp_path / "fake_vllm")
    downstream_site = tmp_path / "downstream_site"
    downstream_site.mkdir()
    (downstream_site / "sitecustomize.py").write_text(
        "import os\nos.environ['_DOWNSTREAM_SITECUSTOMIZE_RAN'] = 'yes'\n",
        encoding="utf-8",
    )

    spec = Sm90PatchSpec.unit1_default()
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    base_env["PYTHONPATH"] = f"{fake_vllm_root}{os.pathsep}{downstream_site}"
    base_env[ENV_FORCE_SM90_FOR_TESTS] = "1"

    probe_code = (
        "import json, logging, os, sys\n"
        "records = []\n"
        "class H(logging.Handler):\n"
        "    def emit(self, rec): records.append(rec.getMessage())\n"
        "logging.getLogger('vllm').setLevel(logging.INFO)\n"
        "logging.getLogger('vllm').addHandler(H())\n"
        "before_torch = 'torch' in sys.modules\n"
        "before_vllm = 'vllm' in sys.modules\n"
        "before_digest = os.environ.get('INKLING_SM90_ACTIVE_DIGEST')\n"
        "import vllm.models.inkling2\n"
        "import vllm.models.inkling2.nvidia.model\n"
        "print(json.dumps({\n"
        "    'before_torch': before_torch,\n"
        "    'before_vllm': before_vllm,\n"
        "    'before_digest': before_digest,\n"
        "    'after_digest': os.environ.get('INKLING_SM90_ACTIVE_DIGEST'),\n"
        "    'downstream': os.environ.get('_DOWNSTREAM_SITECUSTOMIZE_RAN'),\n"
        "    'logs': records,\n"
        "}))\n"
    )

    boot_env = build_bootstrap_env(spec, base_env)
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=boot_env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["before_torch"] is False
    assert data["before_vllm"] is False
    assert data["before_digest"] is None
    assert data["after_digest"] == spec.digest()
    assert data["downstream"] == "yes"
    matching_logs = [msg for msg in data["logs"] if f"{SM90_ACTIVE_LOG_PREFIX}{spec.digest()}" in msg]
    assert len(matching_logs) == 1

    # Un-bootstrapped subprocess must remain untouched.
    unboot_proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    unboot_data = json.loads(unboot_proc.stdout.strip())
    assert unboot_data["after_digest"] is None
    assert unboot_data["downstream"] == "yes"
    assert unboot_data["logs"] == []


def test_subprocess_unit3_flags_activate_cleanly(tmp_path: Path):
    fake_vllm_root = _create_fake_vllm_tree(tmp_path / "fake_vllm")
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    base_env["PYTHONPATH"] = str(fake_vllm_root)
    base_env[ENV_FORCE_SM90_FOR_TESTS] = "1"

    spec = Sm90PatchSpec.unit3_default()
    u3_env = build_bootstrap_env(spec, base_env)
    proc_u3 = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, sys, vllm.models.inkling2\n"
                "assert 'torch' not in sys.modules\n"
                "assert 'triton' not in sys.modules\n"
                "print(os.environ.get('INKLING_SM90_ACTIVE_DIGEST', ''))\n"
            ),
        ],
        env=u3_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_u3.stdout.strip() == spec.digest()
    assert "NotImplementedError" not in proc_u3.stderr


def test_clean_import_funding_entity_extractor_imports_zero_torch_or_vllm():
    _, src_dir = bootstrap_pythonpath_entries()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", ENV_SM90_PATCH_SPEC, ENV_SM90_PATCHED_PID, ENV_SM90_ACTIVE_DIGEST)
    }
    env["PYTHONPATH"] = src_dir
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, funding_entity_extractor\n"
                "assert 'torch' not in sys.modules, 'torch leaked'\n"
                "assert 'vllm' not in sys.modules, 'vllm leaked'\n"
                "print('OK')\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"
