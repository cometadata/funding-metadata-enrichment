from __future__ import annotations

from dataclasses import replace
import json
import logging
from pathlib import Path
import socket
import sys
import types
from typing import Any

import pytest

from funding_entity_extractor import runtime
from funding_entity_extractor.backends.vllm_offline import (
    OfflineVllmAsyncBackend,
    OfflineVllmBackend,
)
from funding_entity_extractor.profiles import (
    CudagraphV2Spec,
    DSparkMtpSpec,
    VllmEngineSpec,
    get_profile,
)
from funding_entity_extractor.runtime import ManagedVllmServer
from funding_entity_extractor.serve import ServeConfig
from funding_entity_extractor.sm90 import (
    ENV_SM90_PATCH_SPEC,
    SM90_ACTIVE_LOG_PREFIX,
    Sm90PatchSpec,
)


def test_cudagraph_v2_spec_validation():
    with pytest.raises(ValueError, match="AUTO"):
        CudagraphV2Spec(cudagraph_mode="AUTO")
    with pytest.raises(ValueError, match="max_prefill_tokens"):
        CudagraphV2Spec(max_prefill_tokens=0)
    with pytest.raises(ValueError, match="max_decode_requests"):
        CudagraphV2Spec(max_decode_requests=0)


def test_cudagraph_v2_emits_only_v2_keys_and_valid_buckets():
    spec = CudagraphV2Spec(
        cudagraph_mode="FULL_AND_PIECEWISE",
        use_breakable_cudagraph=True,
        max_prefill_tokens=8192,
    )
    cfg = spec.to_compilation_config_dict(
        max_num_seqs=512,
        max_num_batched_tokens=16384,
        num_speculative_tokens=7,
    )

    assert set(cfg.keys()) == {
        "cudagraph_mode",
        "use_breakable_cudagraph",
        "max_decode_cudagraph_capture_requests",
        "decode_cudagraph_capture_request_sizes",
        "max_decode_cudagraph_capture_tokens",
        "max_prefill_cudagraph_capture_tokens",
        "prefill_cudagraph_capture_token_sizes",
    }
    assert "cudagraph_capture_sizes" not in cfg
    assert "max_cudagraph_capture_size" not in cfg

    assert cfg["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert cfg["use_breakable_cudagraph"] is True
    assert cfg["max_decode_cudagraph_capture_requests"] == 512
    assert cfg["max_decode_cudagraph_capture_tokens"] == 4096
    assert cfg["max_prefill_cudagraph_capture_tokens"] == 8192

    req_sizes = cfg["decode_cudagraph_capture_request_sizes"]
    assert isinstance(req_sizes, list)
    assert req_sizes == sorted(set(req_sizes))
    assert req_sizes[0] == 1 and req_sizes[-1] == 512
    assert all(s <= 512 for s in req_sizes)
    assert 64 in req_sizes and 256 in req_sizes and 288 in req_sizes

    prefill_sizes = cfg["prefill_cudagraph_capture_token_sizes"]
    assert isinstance(prefill_sizes, list)
    assert prefill_sizes == sorted(set(prefill_sizes))
    assert prefill_sizes[0] == 1 and prefill_sizes[-1] == 8192

    # Non-multiple max_decode_requests must still include max_reqs itself.
    odd_spec = CudagraphV2Spec(max_decode_requests=100, max_prefill_tokens=1000)
    odd_cfg = odd_spec.to_compilation_config_dict(
        max_num_seqs=512,
        max_num_batched_tokens=16384,
        num_speculative_tokens=0,
    )
    assert odd_cfg["max_decode_cudagraph_capture_requests"] == 100
    assert odd_cfg["decode_cudagraph_capture_request_sizes"][-1] == 100  # type: ignore[index]
    assert odd_cfg["max_decode_cudagraph_capture_tokens"] == 100
    assert odd_cfg["max_prefill_cudagraph_capture_tokens"] == 1000
    assert odd_cfg["prefill_cudagraph_capture_token_sizes"][-1] == 1000  # type: ignore[index]

    none_spec = CudagraphV2Spec(cudagraph_mode="NONE")
    assert none_spec.to_compilation_config_dict(
        max_num_seqs=64, max_num_batched_tokens=2048, num_speculative_tokens=7
    ) == {"cudagraph_mode": "NONE"}


def test_vllm_engine_spec_v2_delegation_vs_legacy_overrides():
    v2 = CudagraphV2Spec(cudagraph_mode="FULL_AND_PIECEWISE", use_breakable_cudagraph=True)
    eng = VllmEngineSpec(
        max_num_seqs=512,
        max_num_batched_tokens=16384,
        cudagraph_mode="AUTO",
        cudagraph_v2=v2,
        speculative=DSparkMtpSpec(num_speculative_tokens=7),
    )
    out = eng.compilation_config_dict()
    assert out is not None
    assert "decode_cudagraph_capture_request_sizes" in out
    assert "cudagraph_capture_sizes" not in out

    # Explicit matching mode also uses V2.
    eng_match = replace(eng, cudagraph_mode="FULL_AND_PIECEWISE")
    assert eng_match.compilation_config_dict() == out

    # Explicit eager or NONE overrides V2.
    assert replace(eng, enforce_eager=True).compilation_config_dict() is None
    assert replace(eng, cudagraph_mode="NONE").compilation_config_dict() == {"cudagraph_mode": "NONE"}

    # Explicit legacy capture sizes or non-matching mode falls back to V1 behavior.
    eng_v1 = replace(eng, cudagraph_mode="PIECEWISE")
    v1_out = eng_v1.compilation_config_dict()
    assert v1_out is not None
    assert v1_out["cudagraph_mode"] == "PIECEWISE"
    assert "cudagraph_capture_sizes" in v1_out


def test_dspark_kv_cache_dtype_and_sm90_fp8_kv_profile_gate():
    default_dspark = DSparkMtpSpec()
    assert "kv_cache_dtype" not in default_dspark.to_vllm_dict()

    bf16_dspark = DSparkMtpSpec(kv_cache_dtype="bfloat16")
    assert bf16_dspark.to_vllm_dict()["kv_cache_dtype"] == "bfloat16"

    with pytest.raises(ValueError, match="DSpark kv_cache_dtype"):
        DSparkMtpSpec(kv_cache_dtype="fp8")  # type: ignore[arg-type]

    inkling = get_profile("inkling-2-mini")
    # Without unlock_sm90_fp8_kv, fp8_e4m3 is blocked.
    with pytest.raises(ValueError, match="Inkling2 KV cache dtype must be 'auto' or 'bfloat16'"):
        replace(
            inkling,
            engine=replace(
                inkling.engine,
                kv_cache_dtype="fp8_e4m3",
                sm90_patches=Sm90PatchSpec.unit1_default(),
            ),
        )

    # With enabled + unlock_sm90_fp8_kv, fp8 and fp8_e4m3 are permitted; fp8_e5m2 remains blocked.
    unlocked = Sm90PatchSpec(enabled=True, unlock_sm90_fp8_kv=True)
    for ok_dtype in ("fp8", "fp8_e4m3"):
        prof_ok = replace(
            inkling,
            engine=replace(inkling.engine, kv_cache_dtype=ok_dtype, sm90_patches=unlocked),
        )
        assert prof_ok.engine.kv_cache_dtype == ok_dtype

    with pytest.raises(ValueError, match="Inkling2 KV cache dtype must be 'auto' or 'bfloat16'"):
        replace(
            inkling,
            engine=replace(inkling.engine, kv_cache_dtype="fp8_e5m2", sm90_patches=unlocked),
        )

    disabled = Sm90PatchSpec(enabled=False, unlock_sm90_fp8_kv=True)
    with pytest.raises(ValueError, match="Inkling2 KV cache dtype must be 'auto' or 'bfloat16'"):
        replace(
            inkling,
            engine=replace(inkling.engine, kv_cache_dtype="fp8_e4m3", sm90_patches=disabled),
        )


def test_offline_backends_capture_sm90_digest_and_moe_kernel_from_vllm_logs(monkeypatch):
    spec = Sm90PatchSpec.unit2_default()
    expected_digest = spec.digest()

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            vllm_log = logging.getLogger("vllm")
            vllm_log.info("Using TritonFusedMoE kernel")
            vllm_log.info("%s%s spec=%s", SM90_ACTIVE_LOG_PREFIX, expected_digest, spec.to_json())

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAsyncLLM:
        @classmethod
        def from_engine_args(cls, args: _FakeAsyncEngineArgs) -> _FakeAsyncLLM:
            vllm_log = logging.getLogger("vllm")
            vllm_log.info("Selected MarlinMoE kernel")
            vllm_log.info("%s%s spec=%s", SM90_ACTIVE_LOG_PREFIX, expected_digest, spec.to_json())
            return cls()

        def shutdown(self) -> None:
            return None

    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__version__ = "0.34.1rc1.dev353"  # type: ignore[attr-defined]
    vllm_mod.LLM = _FakeLLM  # type: ignore[attr-defined]
    arg_utils = types.ModuleType("vllm.engine.arg_utils")
    arg_utils.AsyncEngineArgs = _FakeAsyncEngineArgs  # type: ignore[attr-defined]
    async_llm_mod = types.ModuleType("vllm.v1.engine.async_llm")
    async_llm_mod.AsyncLLM = _FakeAsyncLLM  # type: ignore[attr-defined]
    registry_mod = types.ModuleType("vllm.model_executor.models.registry")
    registry_mod.ModelRegistry = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_supported_archs=lambda: ["Inkling2LoopForConditionalGeneration"]
    )
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", async_llm_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.registry", registry_mod)

    profile = get_profile("inkling-2-mini")
    vllm_logger = logging.getLogger("vllm")
    prev_level = vllm_logger.level
    vllm_logger.setLevel(logging.INFO)
    try:
        with OfflineVllmBackend(profile=profile) as sync_b:
            snap = sync_b.metrics_snapshot()
        assert snap.selected_moe_kernel is not None and "Triton" in snap.selected_moe_kernel
        assert snap.selected_sm90_patch_digest == expected_digest

        with OfflineVllmAsyncBackend(profile=profile) as async_b:
            asnap = async_b.metrics_snapshot()
        assert asnap.selected_moe_kernel is not None and "Marlin" in asnap.selected_moe_kernel
        assert asnap.selected_sm90_patch_digest == expected_digest
    finally:
        vllm_logger.setLevel(prev_level)


def test_managed_vllm_server_spawn_propagates_sm90_bootstrap_env(monkeypatch, tmp_path: Path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    cfg = ServeConfig.for_profile("inkling-2-mini", host="127.0.0.1", port=port)
    env_dump = tmp_path / "child_env.json"
    script = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({\n"
        "    'spec': os.environ.get('INKLING_SM90_PATCH_SPEC'),\n"
        "    'pythonpath': os.environ.get('PYTHONPATH', ''),\n"
        "}), encoding='utf-8')\n"
    )
    monkeypatch.setattr(
        runtime,
        "build_serve_argv",
        lambda _cfg: [sys.executable, "-c", script, str(env_dump)],
    )
    srv = ManagedVllmServer(cfg, log_path=tmp_path / "srv.log", auto_wait=False)
    proc = srv.spawn()
    proc.wait(timeout=10.0)
    srv.close()

    dumped = json.loads(env_dump.read_text(encoding="utf-8"))
    assert dumped["spec"] == Sm90PatchSpec.sm90_verified_default().to_json()
    assert "_vllm_bootstrap" in dumped["pythonpath"]
    assert ENV_SM90_PATCH_SPEC == "INKLING_SM90_PATCH_SPEC"


def test_cudagraph_v2_1024_reqs_and_49152_batched_tokens_schedule():
    spec = CudagraphV2Spec()
    cfg_512 = spec.to_compilation_config_dict(
        max_num_seqs=512,
        max_num_batched_tokens=8192,
        num_speculative_tokens=7,
    )
    req_sizes_512 = cfg_512["decode_cudagraph_capture_request_sizes"]
    assert isinstance(req_sizes_512, list)
    assert len(req_sizes_512) == 31
    assert req_sizes_512[-1] == 512

    cfg_1024 = spec.to_compilation_config_dict(
        max_num_seqs=1024,
        max_num_batched_tokens=49152,
        num_speculative_tokens=7,
    )
    assert cfg_1024["max_decode_cudagraph_capture_requests"] == 1024
    assert cfg_1024["max_decode_cudagraph_capture_tokens"] == 8192
    assert cfg_1024["max_prefill_cudagraph_capture_tokens"] == 8192

    req_sizes_1024 = cfg_1024["decode_cudagraph_capture_request_sizes"]
    assert isinstance(req_sizes_1024, list)
    assert len(req_sizes_1024) == 39
    assert req_sizes_1024[:31] == req_sizes_512
    assert req_sizes_1024[30:] == [512, 576, 640, 704, 768, 832, 896, 960, 1024]

    prefill_sizes = cfg_1024["prefill_cudagraph_capture_token_sizes"]
    assert isinstance(prefill_sizes, list)
    assert prefill_sizes[-1] == 8192

    # DEFAULT_PROFILE promotes H200-verified (1024, 16384, prefill=16384); sm90_verified_default digest unchanged.
    default_prof = get_profile("inkling-2-mini")
    assert default_prof.engine.max_num_seqs == 1024
    assert default_prof.engine.max_num_batched_tokens == 16384
    assert default_prof.engine.cudagraph_v2 is not None
    assert default_prof.engine.cudagraph_v2.max_prefill_tokens == 16384
    assert Sm90PatchSpec.sm90_verified_default().digest() == "df111da926e60c42"


def test_warmup_sm90_jit_kernels_sets_ignore_eos_and_24_tokens(monkeypatch):
    from funding_entity_extractor.backends import vllm_offline
    from funding_entity_extractor.sm90 import ENV_FORCE_SM90_FOR_TESTS

    monkeypatch.delenv(ENV_FORCE_SM90_FOR_TESTS, raising=False)
    monkeypatch.setattr(vllm_offline.sm90_registry, "_is_sm90_runtime", lambda: True)

    captured: dict[str, Any] = {"reset_calls": 0}

    class _FakeTokensPrompt:
        def __init__(self, *, prompt_token_ids: list[int]) -> None:
            self.prompt_token_ids = prompt_token_ids

    class _FakeSamplingParams:
        def __init__(
            self,
            *,
            temperature: float = 0.0,
            max_tokens: int = 16,
            skip_special_tokens: bool = False,
            detokenize: bool = True,
            ignore_eos: bool = False,
        ) -> None:
            self.temperature = temperature
            self.max_tokens = max_tokens
            self.skip_special_tokens = skip_special_tokens
            self.detokenize = detokenize
            self.ignore_eos = ignore_eos

    class _FakeWarmLLM:
        def generate(self, prompts: list[Any], sp: Any, *, use_tqdm: bool = True) -> list[Any]:
            captured["num_prompts"] = len(prompts)
            captured["sp"] = sp
            captured["use_tqdm"] = use_tqdm
            return []

        def reset_prefix_cache(self) -> None:
            captured["reset_calls"] += 1

    monkeypatch.setattr(
        vllm_offline,
        "_import_vllm_prompt_types",
        lambda: (_FakeTokensPrompt, _FakeSamplingParams),
    )

    eng = VllmEngineSpec(max_num_seqs=1024, max_num_batched_tokens=49152)
    vllm_offline._warmup_sm90_jit_kernels(_FakeWarmLLM(), eng)

    assert captured["num_prompts"] == 1024
    assert captured["use_tqdm"] is False
    assert isinstance(captured["sp"], list)
    assert len(captured["sp"]) == 1024
    assert {sp.max_tokens for sp in captured["sp"]} == {16, 24}
    assert all(sp.detokenize is False and sp.ignore_eos is True for sp in captured["sp"])
    assert captured["reset_calls"] == 1
