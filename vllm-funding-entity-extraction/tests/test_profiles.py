from dataclasses import replace

import pytest

from funding_entity_extractor.profiles import (
    DEFAULT_PROFILE,
    INKLING_EXPECTED_VLLM_ARCH,
    INKLING_MODEL_REPO,
    LEGACY_LLAMA_BRANCH,
    AssistantPrefillMode,
    CudagraphV2Spec,
    DSparkMtpSpec,
    LoopGuardSpec,
    ModelProfile,
    TokenBudget,
    VllmEngineSpec,
    get_profile,
    list_profiles,
)
from funding_entity_extractor.sm90.spec import Sm90PatchSpec


def test_list_and_get_registered_profiles():
    names = list_profiles()
    assert names == ("inkling-2-mini",)
    assert DEFAULT_PROFILE == "inkling-2-mini"
    assert LEGACY_LLAMA_BRANCH == "llama-3.1-8b-funding-entity-extraction"

    inkling = get_profile()
    assert inkling == get_profile("inkling-2-mini")
    assert inkling.model_repo == INKLING_MODEL_REPO
    assert inkling.served_name == "inkling-2-mini"
    assert not hasattr(inkling, "lora_repo")
    assert not hasattr(inkling, "max_lora_rank")
    assert not hasattr(inkling, "max_loras")
    assert inkling.codec_kind == "inkling-tokens"
    assert inkling.default_backend == "offline"
    assert inkling.budget == TokenBudget(
        max_model_len=24576,
        max_output_tokens=4096,
        min_output_reserve=4096,
        max_input_chars=None,
    )
    assert inkling.budget.max_prompt_tokens == 20480
    assert inkling.engine.language_model_only is True
    assert inkling.engine.enable_prefix_caching is True
    assert inkling.engine.max_num_seqs == 1024
    assert inkling.engine.max_num_batched_tokens == 16384
    assert inkling.engine.kv_cache_dtype == "auto"
    assert inkling.engine.speculative == DSparkMtpSpec(
        num_speculative_tokens=7,
    )
    assert inkling.engine.cudagraph_mode == "AUTO"
    assert inkling.engine.cudagraph_v2 == CudagraphV2Spec(
        cudagraph_mode="FULL_AND_PIECEWISE",
        use_breakable_cudagraph=True,
        max_prefill_tokens=16384,
    )
    assert inkling.engine.sm90_patches == Sm90PatchSpec.sm90_verified_default()
    comp_cfg = inkling.engine.compilation_config_dict()
    assert comp_cfg is not None
    assert comp_cfg["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert comp_cfg["use_breakable_cudagraph"] is True
    assert comp_cfg["max_decode_cudagraph_capture_requests"] == 1024
    assert comp_cfg["max_decode_cudagraph_capture_tokens"] == 8192
    assert comp_cfg["max_prefill_cudagraph_capture_tokens"] == 16384
    assert "cudagraph_capture_sizes" not in comp_cfg
    assert "max_cudagraph_capture_size" not in comp_cfg
    assert inkling.wire_codec == "json"
    assert inkling.chat_template_kwargs_dict() == {"reasoning_effort": "none"}
    assert inkling.reasoning_parser == "inkling"
    assert inkling.assistant_prefill is AssistantPrefillMode.DIRECT_TEXT
    assert inkling.stop_token_ids == (200010, 200006)
    assert inkling.uses_inkling_envelope is True
    assert inkling.expected_vllm_architecture == INKLING_EXPECTED_VLLM_ARCH


def test_get_profile_llama_raises_deprecation_key_error():
    for name in ("llama-3.1-8b-lora", "LLAMA-3.1-8b-lora", "llama"):
        with pytest.raises(KeyError) as exc_info:
            get_profile(name)
        msg = exc_info.value.args[0]
        assert LEGACY_LLAMA_BRANCH in msg
        assert "inkling-2-mini" in msg


def test_get_profile_unknown_raises_key_error():
    with pytest.raises(KeyError, match="inkling-2-mini"):
        get_profile("nonexistent-model")


def test_assistant_prefill_mode_drives_inkling_stop_ids():
    inkling = get_profile("inkling-2-mini")
    assert inkling.stop_token_ids == (200010, 200006)

    bare = replace(inkling, assistant_prefill=AssistantPrefillMode.NONE)
    assert bare.stop_token_ids == (200006,)


def test_token_budget_invariants():
    b = TokenBudget(max_model_len=8192, max_output_tokens=4096, min_output_reserve=512)
    assert b.max_prompt_tokens == 7680

    with pytest.raises(ValueError, match="min_output_reserve"):
        TokenBudget(max_model_len=8192, max_output_tokens=4096, min_output_reserve=0)

    with pytest.raises(ValueError, match="max_output_tokens"):
        TokenBudget(max_model_len=8192, max_output_tokens=256, min_output_reserve=512)

    with pytest.raises(ValueError, match="max_model_len"):
        TokenBudget(max_model_len=4096, max_output_tokens=4096, min_output_reserve=512)

    with pytest.raises(ValueError, match="max_input_chars"):
        TokenBudget(
            max_model_len=8192,
            max_output_tokens=4096,
            min_output_reserve=512,
            max_input_chars=0,
        )


def test_dspark_mtp_spec_validation_and_dict():
    spec_default = DSparkMtpSpec()
    assert spec_default.num_speculative_tokens == 7
    assert spec_default.draft_sample_method == "greedy"
    assert spec_default.to_vllm_dict() == {
        "method": "dspark",
        "num_speculative_tokens": 7,
        "draft_sample_method": "greedy",
    }

    spec_none = DSparkMtpSpec(num_speculative_tokens=7, draft_sample_method=None)
    assert spec_none.to_vllm_dict() == {
        "method": "dspark",
        "num_speculative_tokens": 7,
    }

    with pytest.raises(ValueError, match="num_speculative_tokens"):
        DSparkMtpSpec(num_speculative_tokens=3)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="draft_sample_method"):
        DSparkMtpSpec(draft_sample_method="argmax")  # type: ignore[arg-type]


def test_loop_guard_spec_validation():
    guard = LoopGuardSpec(enabled=True, min_period_tokens=24, min_consecutive_repeats=5)
    assert guard.enabled is True

    with pytest.raises(ValueError, match="loop guard"):
        LoopGuardSpec(enabled=True, min_period_tokens=3, min_consecutive_repeats=6)

    with pytest.raises(ValueError, match="loop guard"):
        LoopGuardSpec(enabled=True, min_period_tokens=32, min_consecutive_repeats=2)


def test_vllm_engine_spec_resolved_capture_sizes_and_compilation_config():
    spec_auto = VllmEngineSpec(max_num_seqs=256)
    assert spec_auto.cudagraph_mode == "AUTO"
    assert spec_auto.compilation_config_dict() is None
    assert spec_auto.resolved_capture_sizes() == (1, 2, 4, 8, 16, 32, 64, 128, 256)

    spec_auto_explicit = VllmEngineSpec(cudagraph_mode="AUTO", cudagraph_capture_sizes=(64, 1, 16, 16))
    assert spec_auto_explicit.resolved_capture_sizes() == (1, 16, 64)
    assert spec_auto_explicit.compilation_config_dict() == {
        "cudagraph_capture_sizes": [1, 16, 64],
    }

    spec_piecewise = VllmEngineSpec(max_num_seqs=256, cudagraph_mode="PIECEWISE")
    assert spec_piecewise.resolved_capture_sizes() == (1, 2, 4, 8, 16, 32, 64, 128, 256)
    assert spec_piecewise.compilation_config_dict() == {
        "cudagraph_mode": "PIECEWISE",
        "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
    }

    spec_mtp7 = VllmEngineSpec(
        max_num_seqs=256,
        cudagraph_mode="FULL_AND_PIECEWISE",
        speculative=DSparkMtpSpec(num_speculative_tokens=7),
    )
    sizes_mtp7 = spec_mtp7.resolved_capture_sizes()
    assert sizes_mtp7[-1] == 2048
    assert sizes_mtp7[-1] >= 256 * 8
    assert spec_mtp7.compilation_config_dict() == {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": list(sizes_mtp7),
    }

    spec_eager = VllmEngineSpec(enforce_eager=True)
    assert spec_eager.resolved_capture_sizes() == ()
    assert spec_eager.compilation_config_dict() is None

    spec_none = VllmEngineSpec(cudagraph_mode="NONE")
    assert spec_none.resolved_capture_sizes() == ()
    assert spec_none.compilation_config_dict() == {"cudagraph_mode": "NONE"}


def test_inkling_kv_cache_dtype_guard():
    inkling = get_profile("inkling-2-mini")
    for ok_dtype in ("auto", "bfloat16"):
        ok_prof = replace(inkling, engine=replace(inkling.engine, kv_cache_dtype=ok_dtype))
        assert ok_prof.engine.kv_cache_dtype == ok_dtype
    for bad_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        with pytest.raises(ValueError, match="Inkling2 KV cache dtype must be 'auto' or 'bfloat16'"):
            replace(inkling, engine=replace(inkling.engine, kv_cache_dtype=bad_dtype))

    unlocked = replace(
        inkling,
        engine=replace(inkling.engine, sm90_patches=Sm90PatchSpec.unit3_default()),
    )
    for ok_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
        ok_prof = replace(unlocked, engine=replace(unlocked.engine, kv_cache_dtype=ok_dtype))
        assert ok_prof.engine.kv_cache_dtype == ok_dtype
    with pytest.raises(ValueError, match="Inkling2 KV cache dtype must be 'auto' or 'bfloat16'"):
        replace(unlocked, engine=replace(unlocked.engine, kv_cache_dtype="fp8_e5m2"))


def test_vllm_engine_spec_and_profile_reject_invalid_values():
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        VllmEngineSpec(gpu_memory_utilization=1.5)

    with pytest.raises(ValueError, match="batch limits"):
        VllmEngineSpec(max_num_seqs=0)

    with pytest.raises(ValueError, match="cudagraph_capture_sizes"):
        VllmEngineSpec(cudagraph_capture_sizes=())

    with pytest.raises(ValueError, match="kv_cache_dtype_skip_layers"):
        VllmEngineSpec(kv_cache_dtype_skip_layers=(-1,))

    inkling = get_profile("inkling-2-mini")
    with pytest.raises(ValueError, match="unsupported codec_kind"):
        ModelProfile(
            name="bad",
            model_repo="m",
            served_name="s",
            codec_kind="chat-messages",  # type: ignore[arg-type]
            default_backend="chat",
            budget=inkling.budget,
            engine=inkling.engine,
        )
