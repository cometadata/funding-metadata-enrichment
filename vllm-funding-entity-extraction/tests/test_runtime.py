from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import types
from typing import Any

import pytest

from funding_entity_extractor import runtime
from funding_entity_extractor.runtime import (
    GpuMemoryMonitor,
    HubUploadSpec,
    ManagedVllmServer,
    commit_artifacts_to_hub,
    probe_cuda,
)
from funding_entity_extractor.serve import ServeConfig


def _make_fake_torch(*, available_on_call: int, device_count: int = 1, name: str = "NVIDIA H200") -> Any:
    calls = {"n": 0}

    def is_available() -> bool:
        calls["n"] += 1
        return calls["n"] >= available_on_call

    cuda_ns = types.SimpleNamespace(
        is_available=is_available,
        device_count=lambda: device_count,
        get_device_name=lambda idx: name,
        max_memory_allocated=lambda idx: 1234 * 1024 * 1024,
    )
    return types.SimpleNamespace(cuda=cuda_ns)


def test_probe_cuda_polls_until_ready(monkeypatch):
    fake_torch = _make_fake_torch(available_on_call=3, device_count=2, name="NVIDIA H200")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    name, count = probe_cuda(allow_cpu=False, timeout_seconds=5.0, poll_interval=0.01)
    assert name == "NVIDIA H200"
    assert count == 2


def test_probe_cuda_raises_when_unavailable_and_not_allow_cpu(monkeypatch):
    fake_torch = _make_fake_torch(available_on_call=999, device_count=0)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(RuntimeError, match="CUDA did not become available"):
        probe_cuda(allow_cpu=False, timeout_seconds=0.05, poll_interval=0.01)


def test_probe_cuda_returns_cpu_when_allow_cpu_true(monkeypatch):
    fake_torch = _make_fake_torch(available_on_call=999, device_count=0)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    name, count = probe_cuda(allow_cpu=True, timeout_seconds=0.03, poll_interval=0.01)
    assert (name, count) == ("cpu", 0)


def test_gpu_memory_monitor_tracks_peak_across_background_samples():
    samples = iter(
        [
            ("NVIDIA H200", 12000.0),
            ("NVIDIA H200", 48500.5),
            ("NVIDIA H200", 31000.0),
        ]
    )
    last = {"val": ("NVIDIA H200", 31000.0)}

    def _sampler() -> tuple[str, float]:
        try:
            last["val"] = next(samples)
        except StopIteration:
            pass
        return last["val"]

    with GpuMemoryMonitor(poll_interval=0.01, sampler=_sampler) as mon:
        time.sleep(0.06)

    assert mon.gpu_name == "NVIDIA H200"
    assert mon.peak_memory_mb == pytest.approx(48500.5)


def test_sample_gpu_memory_falls_back_to_nvidia_smi_then_torch(monkeypatch):
    monkeypatch.setattr(runtime, "_sample_gpu_via_nvml", lambda: None)
    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="NVIDIA H200, 10240\nNVIDIA H200, 20480\n",
        stderr="",
    )
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **kw: fake_proc)
    name, peak = runtime.sample_gpu_memory_mb()
    assert name == "NVIDIA H200"
    assert peak == pytest.approx(20480.0)

    monkeypatch.setattr(runtime, "_sample_gpu_via_nvidia_smi", lambda: None)
    fake_torch = _make_fake_torch(available_on_call=1, device_count=1, name="RTX PRO 6000")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    name2, peak2 = runtime.sample_gpu_memory_mb()
    assert name2 == "RTX PRO 6000"
    assert peak2 == pytest.approx(1234.0)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_managed_vllm_server_fails_fast_on_immediate_exit(monkeypatch, tmp_path: Path):
    port = _free_port()
    cfg = ServeConfig.for_profile("inkling-2-mini", port=port)
    log_path = tmp_path / "logs" / "vllm.log"

    crash_cmd = [
        sys.executable,
        "-c",
        "import sys; print('CUDA OOM during init', flush=True); sys.exit(17)",
    ]
    monkeypatch.setattr(runtime, "build_serve_argv", lambda _cfg: crash_cmd)

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="exited prematurely with code 17") as exc_info:
        with ManagedVllmServer(
            cfg,
            log_path=log_path,
            ready_timeout_seconds=60.0,
            poll_interval=0.05,
        ):
            pass
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert "CUDA OOM during init" in str(exc_info.value)


def test_managed_vllm_server_becomes_ready_and_terminates_cleanly(monkeypatch, tmp_path: Path):
    port = _free_port()
    cfg = ServeConfig.for_profile("inkling-2-mini", host="127.0.0.1", port=port)
    log_path = tmp_path / "server.log"

    server_script = (
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "import signal, sys\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200 if self.path == '/health' else 404)\n"
        "        self.end_headers()\n"
        "    def log_message(self, *args): pass\n"
        "srv = HTTPServer(('127.0.0.1', int(sys.argv[1])), H)\n"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
        "srv.serve_forever()\n"
    )
    monkeypatch.setattr(
        runtime,
        "build_serve_argv",
        lambda _cfg: [sys.executable, "-c", server_script, str(port)],
    )

    with ManagedVllmServer(
        cfg,
        log_path=log_path,
        ready_timeout_seconds=10.0,
        poll_interval=0.05,
        grace_seconds=5.0,
    ) as srv:
        assert srv.base_url == f"http://127.0.0.1:{port}"
        assert srv.proc is not None
        pid = srv.proc.pid
        assert srv.proc.poll() is None

    assert srv.proc is None
    # Verify child process exited cleanly after context exit.
    with pytest.raises(ProcessLookupError):
        import os

        os.kill(pid, 0)


class _FakeHttpError(Exception):
    def __init__(self, status_code: int, message: str = "http error") -> None:
        super().__init__(message)
        self.response = types.SimpleNamespace(status_code=status_code)


class _FakeHfApi:
    def __init__(self, fail_statuses: list[int] | None = None) -> None:
        self.create_repo_calls: list[dict[str, Any]] = []
        self.create_commit_calls: list[dict[str, Any]] = []
        self._fail_statuses = list(fail_statuses or [])

    def create_repo(self, **kwargs: Any) -> None:
        self.create_repo_calls.append(kwargs)

    def create_commit(self, **kwargs: Any) -> Any:
        self.create_commit_calls.append(kwargs)
        if self._fail_statuses:
            code = self._fail_statuses.pop(0)
            raise _FakeHttpError(code, f"status {code}")
        return types.SimpleNamespace(commit_url="https://huggingface.co/datasets/user/repo/commit/abc123")


def test_commit_artifacts_refuses_public_cometadata_without_flag(tmp_path: Path):
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")
    spec = HubUploadSpec(repo_id="cometadata/funding-extraction-outputs", path_in_repo_prefix="runs/1")
    fake_api = _FakeHfApi()

    with pytest.raises(PermissionError, match="cometadata/"):
        commit_artifacts_to_hub({"metrics.json": artifact}, spec, commit_message="test", api=fake_api)
    assert fake_api.create_repo_calls == []
    assert fake_api.create_commit_calls == []


def test_commit_artifacts_atomic_single_commit_and_retries_429_412(tmp_path: Path):
    f1 = tmp_path / "part.parquet"
    f2 = tmp_path / "metrics.json"
    f1.write_bytes(b"PAR1")
    f2.write_text('{"ok": true}', encoding="utf-8")

    spec = HubUploadSpec(
        repo_id="private-user/inkling-staging",
        path_in_repo_prefix="runs/h200/",
        private=True,
        max_attempts=4,
        initial_backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    fake_api = _FakeHfApi(fail_statuses=[429, 412])

    url = commit_artifacts_to_hub(
        {"shard.parquet": f1, "metrics.json": f2},
        spec,
        commit_message="Upload benchmark artifacts",
        api=fake_api,
    )

    assert url == "https://huggingface.co/datasets/user/repo/commit/abc123"
    assert len(fake_api.create_repo_calls) == 1
    assert fake_api.create_repo_calls[0]["private"] is True
    assert fake_api.create_repo_calls[0]["exist_ok"] is True
    assert len(fake_api.create_commit_calls) == 3
    ops = fake_api.create_commit_calls[-1]["operations"]
    assert len(ops) == 2

    def _op_path(op: Any) -> str:
        return op["path_in_repo"] if isinstance(op, dict) else op.path_in_repo

    assert sorted(_op_path(op) for op in ops) == [
        "runs/h200/metrics.json",
        "runs/h200/shard.parquet",
    ]


def test_commit_artifacts_allows_cometadata_when_explicitly_opted_in(tmp_path: Path):
    f1 = tmp_path / "metrics.json"
    f1.write_text("{}", encoding="utf-8")
    spec = HubUploadSpec(
        repo_id="cometadata/internal-staging",
        allow_public_cometadata=True,
        initial_backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    fake_api = _FakeHfApi()
    url = commit_artifacts_to_hub({"metrics.json": f1}, spec, commit_message="opt-in", api=fake_api)
    assert "abc123" in url
    assert len(fake_api.create_commit_calls) == 1
