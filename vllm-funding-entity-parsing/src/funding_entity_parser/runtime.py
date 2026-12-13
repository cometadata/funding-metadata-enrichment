"""GPU runtime probes, background VRAM monitoring, managed vLLM servers, and Hub commits."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Literal, Mapping

import httpx

from .serve import ServeConfig, build_serve_argv
from .sm90.bootstrap import build_bootstrap_env

logger = logging.getLogger(__name__)

_RETRYABLE_HUB_STATUSES = frozenset((412, 429, 500, 502, 503, 504))
_LOG_TAIL_BYTES = 8192


def probe_cuda(
    *,
    allow_cpu: bool = False,
    timeout_seconds: float = 120.0,
    poll_interval: float = 2.0,
) -> tuple[str, int]:
    """Poll torch.cuda readiness up to timeout_seconds for container GPU initialization.

    Returns (gpu_name, device_count) once CUDA is available, or ("cpu", 0) when
    allow_cpu is True and no GPU initializes before the deadline. Raises RuntimeError
    if CUDA stays unavailable and allow_cpu is False.
    """
    if timeout_seconds < 0:
        raise ValueError("timeout_seconds must be non-negative")
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")

    try:
        import torch
    except ImportError as exc:
        if allow_cpu:
            return "cpu", 0
        raise RuntimeError(
            "PyTorch is not installed and allow_cpu is False; cannot verify CUDA availability"
        ) from exc

    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            if torch.cuda.is_available():
                count = int(torch.cuda.device_count())
                if count > 0:
                    try:
                        name = str(torch.cuda.get_device_name(0))
                    except Exception:
                        name = "CUDA GPU"
                    return name, count
        except Exception as exc:
            logger.debug("Transient torch.cuda probe error: %s", exc)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval, remaining))

    if allow_cpu:
        return "cpu", 0
    raise RuntimeError(
        f"CUDA did not become available within {timeout_seconds:.1f}s; "
        "refusing silent CPU fallback (pass allow_cpu=True to override)"
    )


def _sample_gpu_via_nvml() -> tuple[str, float] | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return None

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        count = int(pynvml.nvmlDeviceGetCount())
        if count <= 0:
            return None
        gpu_name = "unknown"
        peak_mb = 0.0
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            if idx == 0:
                raw_name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = (
                    raw_name.decode("utf-8", errors="replace")
                    if isinstance(raw_name, bytes)
                    else str(raw_name)
                )
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_mb = float(mem.used) / (1024.0 * 1024.0)
            if used_mb > peak_mb:
                peak_mb = used_mb
        return gpu_name, peak_mb
    except Exception:
        return None
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _sample_gpu_via_nvidia_smi() -> tuple[str, float] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
    except Exception:
        return None

    gpu_name = "unknown"
    peak_mb = 0.0
    found = False
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 2:
            continue
        try:
            used_mb = float(parts[1])
        except ValueError:
            continue
        if not found:
            gpu_name = parts[0]
            found = True
        if used_mb > peak_mb:
            peak_mb = used_mb

    if not found:
        return None
    return gpu_name, peak_mb


def _sample_gpu_via_torch() -> tuple[str, float] | None:
    try:
        import torch
    except ImportError:
        return None

    try:
        if not torch.cuda.is_available():
            return None
        count = int(torch.cuda.device_count())
        if count <= 0:
            return None
        name = str(torch.cuda.get_device_name(0))
        peak_mb = max(
            float(torch.cuda.max_memory_allocated(idx)) / (1024.0 * 1024.0)
            for idx in range(count)
        )
        return name, peak_mb
    except Exception:
        return None


def sample_gpu_memory_mb() -> tuple[str, float]:
    """Return (gpu_name, current_max_used_vram_mb) across all visible GPUs."""
    for probe in (_sample_gpu_via_nvml, _sample_gpu_via_nvidia_smi, _sample_gpu_via_torch):
        result = probe()
        if result is not None:
            return result
    return "unknown", 0.0


class GpuMemoryMonitor:
    """Daemon-thread GPU VRAM sampler capturing peak used MB across processes."""

    def __init__(
        self,
        *,
        poll_interval: float = 0.5,
        sampler: Callable[[], tuple[str, float]] | None = None,
    ) -> None:
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self._poll_interval = poll_interval
        self._sampler = sampler or sample_gpu_memory_mb
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_name: str = "unknown"
        self._peak_memory_mb: float = 0.0

    @property
    def gpu_name(self) -> str:
        with self._lock:
            return self._gpu_name

    @property
    def peak_memory_mb(self) -> float:
        with self._lock:
            return self._peak_memory_mb

    def sample_once(self) -> tuple[str, float]:
        """Take one immediate sample and update peak VRAM and GPU name."""
        try:
            name, used_mb = self._sampler()
        except Exception:
            return self.gpu_name, self.peak_memory_mb
        with self._lock:
            if name and name != "unknown":
                self._gpu_name = name
            if used_mb > self._peak_memory_mb:
                self._peak_memory_mb = float(used_mb)
            return self._gpu_name, self._peak_memory_mb

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._poll_interval):
            self.sample_once()

    def start(self) -> GpuMemoryMonitor:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self.sample_once()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="gpu-memory-monitor",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=max(2.0, self._poll_interval * 4.0))
            self._thread = None
        self.sample_once()

    def __enter__(self) -> GpuMemoryMonitor:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def _read_log_tail(log_path: Path, max_bytes: int = _LOG_TAIL_BYTES) -> str:
    if not log_path.is_file():
        return "<log file missing>"
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            data = fh.read()
        return data.decode("utf-8", errors="replace").strip()
    except OSError as exc:
        return f"<unable to read log file: {exc}>"


class ManagedVllmServer:
    """Context manager for spawning, health-checking, and terminating a vllm serve process."""

    def __init__(
        self,
        cfg: ServeConfig,
        *,
        log_path: Path,
        ready_timeout_seconds: float = 900.0,
        poll_interval: float = 1.0,
        grace_seconds: float = 30.0,
        auto_wait: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if ready_timeout_seconds <= 0:
            raise ValueError("ready_timeout_seconds must be positive")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        if grace_seconds < 0:
            raise ValueError("grace_seconds must be non-negative")
        self._cfg = cfg
        self._log_path = Path(log_path)
        self._ready_timeout_seconds = ready_timeout_seconds
        self._poll_interval = poll_interval
        self._grace_seconds = grace_seconds
        self._auto_wait = auto_wait
        self._env = dict(env) if env is not None else None
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        return self._proc

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self._cfg.host in ("0.0.0.0", "::", "") else self._cfg.host
        return f"http://{host}:{self._cfg.port}"

    def spawn(self) -> subprocess.Popen[bytes]:
        """Launch vllm serve in its own process session and immediately close the parent log FD."""
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = build_serve_argv(self._cfg)
        base_env = os.environ.copy()
        if self._env is not None:
            base_env.update(self._env)
        sm90_spec = self._cfg.engine.sm90_patches if self._cfg.engine is not None else None
        child_env = build_bootstrap_env(sm90_spec, base_env)

        log_fh = self._log_path.open("wb")
        try:
            self._proc = subprocess.Popen(
                argv,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=child_env,
            )
        finally:
            log_fh.close()
        return self._proc

    def wait_until_ready(self, timeout_seconds: float | None = None) -> None:
        """Poll /health while checking proc.poll() on every tick to fail fast on crashes."""
        proc = self._proc
        if proc is None:
            raise RuntimeError("Server process has not been spawned yet")

        timeout = self._ready_timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + timeout
        health_url = f"{self.base_url}/health"

        with httpx.Client() as client:
            while True:
                rc = proc.poll()
                if rc is not None:
                    tail = _read_log_tail(self._log_path)
                    raise RuntimeError(
                        f"vllm serve exited prematurely with code {rc}. Log tail:\n{tail}"
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    tail = _read_log_tail(self._log_path)
                    raise TimeoutError(
                        f"vllm serve did not become ready at {health_url} within {timeout:.1f}s. "
                        f"Log tail:\n{tail}"
                    )

                req_timeout = min(5.0, max(0.1, remaining))
                try:
                    resp = client.get(health_url, timeout=req_timeout)
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass

                rc = proc.poll()
                if rc is not None:
                    tail = _read_log_tail(self._log_path)
                    raise RuntimeError(
                        f"vllm serve exited prematurely with code {rc}. Log tail:\n{tail}"
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    tail = _read_log_tail(self._log_path)
                    raise TimeoutError(
                        f"vllm serve did not become ready at {health_url} within {timeout:.1f}s. "
                        f"Log tail:\n{tail}"
                    )
                time.sleep(min(self._poll_interval, remaining))

    def close(self) -> None:
        """Terminate the process group with SIGTERM, escalating to SIGKILL on timeout."""
        proc = self._proc
        if proc is None:
            return
        self._proc = None

        if proc.poll() is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
            return

        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.terminate()
            except OSError:
                return

        try:
            proc.wait(timeout=self._grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.kill()
            except OSError:
                return

        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            logger.warning("Timed out waiting for killed vllm serve pid=%d", proc.pid)

    def __enter__(self) -> ManagedVllmServer:
        self.spawn()
        if self._auto_wait:
            try:
                self.wait_until_ready()
            except BaseException:
                self.close()
                raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class HubUploadSpec:
    """Explicit opt-in Hub staging target that protects public cometadata repos."""

    repo_id: str
    path_in_repo_prefix: str = ""
    repo_type: Literal["dataset", "model", "space"] = "dataset"
    private: bool = True
    allow_public_cometadata: bool = False
    max_attempts: int = 6
    initial_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not self.repo_id or "/" not in self.repo_id:
            raise ValueError(f"repo_id must be in 'namespace/name' form, got {self.repo_id!r}")
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if self.initial_backoff_seconds < 0 or self.max_backoff_seconds < 0:
            raise ValueError("backoff durations must be non-negative")


def is_protected_cometadata_repo(repo_id: str) -> bool:
    """Return True when repo_id targets the cometadata Hub namespace (case-insensitive)."""
    return repo_id.strip().split("/", 1)[0].strip().casefold() == "cometadata"


def _extract_http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def _join_repo_path(prefix: str, rel_path: str) -> str:
    clean_prefix = prefix.strip("/")
    clean_rel = rel_path.lstrip("/")
    if not clean_rel:
        raise ValueError("Artifact relative path in repo cannot be empty")
    if clean_prefix:
        return f"{clean_prefix}/{clean_rel}"
    return clean_rel


def commit_artifacts_to_hub(
    local_files: dict[str, Path],
    spec: HubUploadSpec,
    *,
    commit_message: str,
    api: Any | None = None,
) -> str:
    """Upload all local_files in one atomic HfApi.create_commit with 429/412/5xx backoff.

    Refuses any repo_id under the 'cometadata/' namespace unless
    spec.allow_public_cometadata is explicitly True.
    """
    if is_protected_cometadata_repo(spec.repo_id) and not spec.allow_public_cometadata:
        raise PermissionError(
            f"Refusing to push artifacts to protected cometadata/ repo {spec.repo_id!r} "
            "without allow_public_cometadata=True"
        )
    if not local_files:
        raise ValueError("local_files must contain at least one artifact to upload")

    resolved_items: list[tuple[str, Path]] = []
    for rel_path, local_path in sorted(local_files.items()):
        path_obj = Path(local_path)
        if not path_obj.is_file():
            raise FileNotFoundError(f"Artifact file not found: {path_obj}")
        resolved_items.append((_join_repo_path(spec.path_in_repo_prefix, rel_path), path_obj))

    commit_op_cls: Any
    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        if api is None:
            raise ImportError(
                "huggingface_hub is required to commit artifacts to the Hugging Face Hub"
            ) from exc
        CommitOperationAdd = None  # type: ignore[assignment]
        HfApi = None  # type: ignore[assignment]

    if api is None:
        api = HfApi()

    if CommitOperationAdd is not None:
        operations: list[Any] = [
            CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
            for repo_path, local_path in resolved_items
        ]
    else:
        operations = [
            {"path_in_repo": repo_path, "path_or_fileobj": str(local_path)}
            for repo_path, local_path in resolved_items
        ]

    repo_created = False
    last_exc: BaseException | None = None
    for attempt in range(1, spec.max_attempts + 1):
        try:
            if not repo_created:
                api.create_repo(
                    repo_id=spec.repo_id,
                    repo_type=spec.repo_type,
                    private=spec.private,
                    exist_ok=True,
                )
                repo_created = True
            commit_info = api.create_commit(
                repo_id=spec.repo_id,
                repo_type=spec.repo_type,
                operations=operations,
                commit_message=commit_message,
            )
            url = getattr(commit_info, "commit_url", None)
            if isinstance(url, str) and url:
                return url
            oid = getattr(commit_info, "oid", None)
            if isinstance(oid, str) and oid:
                return oid
            return str(commit_info)
        except Exception as exc:
            last_exc = exc
            status = _extract_http_status(exc)
            retryable = (status in _RETRYABLE_HUB_STATUSES) or (
                status is None and isinstance(exc, (OSError, httpx.TransportError))
            )
            if not retryable or attempt >= spec.max_attempts:
                raise
            delay = min(
                spec.max_backoff_seconds,
                spec.initial_backoff_seconds * (2 ** (attempt - 1)),
            )
            if delay > 0:
                delay += random.uniform(0.0, min(1.0, delay * 0.25))
                time.sleep(delay)

    assert last_exc is not None
    raise last_exc
