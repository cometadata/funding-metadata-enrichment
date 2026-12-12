from funding_entity_extractor.serve import build_serve_argv, ServeConfig


def test_build_serve_argv_minimum_defaults():
    cfg = ServeConfig(
        base_model="/models/inkling",
        served_name="inkling-2-mini",
        host="0.0.0.0",
        port=8000,
        dtype="auto",
        gpu_memory_utilization=0.92,
        max_model_len=24576,
        tensor_parallel_size=1,
    )
    argv = build_serve_argv(cfg)

    assert argv[0] == "vllm"
    assert argv[1] == "serve"
    assert argv[2] == "/models/inkling"
    assert "--served-model-name" in argv
    assert argv[argv.index("--served-model-name") + 1] == "inkling-2-mini"
    assert "--enable-prefix-caching" in argv
    assert "--enable-lora" not in argv
    assert "--lora-modules" not in argv
    assert "--max-lora-rank" not in argv
    assert "--max-loras" not in argv
    assert "--port" in argv and argv[argv.index("--port") + 1] == "8000"
    assert "--gpu-memory-utilization" in argv
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.92"


def test_build_serve_argv_appends_passthrough_args():
    cfg = ServeConfig(
        base_model="/models/inkling",
        served_name="inkling-2-mini",
        host="0.0.0.0",
        port=8000,
        dtype="auto",
        gpu_memory_utilization=0.92,
        max_model_len=24576,
        tensor_parallel_size=1,
        passthrough=["--trust-remote-code", "--enforce-eager"],
    )
    argv = build_serve_argv(cfg)
    assert argv[-2:] == ["--trust-remote-code", "--enforce-eager"]


def test_serve_config_for_inkling_profile_defaults_and_uses_v2_cudagraph():
    import json
    from funding_entity_extractor.profiles import INKLING_MODEL_REPO

    cfg = ServeConfig.for_profile(port=9000)
    assert cfg.base_model == INKLING_MODEL_REPO
    assert not hasattr(cfg, "lora_repo")
    assert cfg.served_name == "inkling-2-mini"
    assert cfg.max_model_len == 24576
    assert cfg.compilation_config is not None
    assert cfg.compilation_config["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert cfg.compilation_config["use_breakable_cudagraph"] is True
    assert cfg.compilation_config["max_decode_cudagraph_capture_requests"] == 1024
    assert cfg.compilation_config["max_prefill_cudagraph_capture_tokens"] == 16384
    assert "cudagraph_capture_sizes" not in cfg.compilation_config

    argv = build_serve_argv(cfg)
    assert "--enable-lora" not in argv
    assert "--lora-modules" not in argv
    assert "--max-lora-rank" not in argv
    assert "--max-loras" not in argv
    assert "--served-model-name" in argv
    assert argv[argv.index("--served-model-name") + 1] == "inkling-2-mini"
    assert "--enable-prefix-caching" in argv
    assert "--no-enable-prefix-caching" not in argv
    assert "--language-model-only" in argv
    assert "--reasoning-parser" in argv
    assert argv[argv.index("--reasoning-parser") + 1] == "inkling"
    assert "--max-num-seqs" in argv and argv[argv.index("--max-num-seqs") + 1] == "1024"
    assert "--max-num-batched-tokens" in argv
    assert argv[argv.index("--max-num-batched-tokens") + 1] == "16384"
    assert "--compilation-config" in argv
    emitted_comp = json.loads(argv[argv.index("--compilation-config") + 1])
    assert emitted_comp == cfg.compilation_config
    assert "--kv-cache-dtype" not in argv
    assert "--speculative-config" in argv
    assert (
        argv[argv.index("--speculative-config") + 1]
        == '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
    )
    assert "--api-server-count" not in argv


def test_serve_config_emits_explicit_engine_flags_and_json_configs():
    import json
    from funding_entity_extractor.profiles import DSparkMtpSpec, VllmEngineSpec

    eng = VllmEngineSpec(
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        cudagraph_mode="FULL_AND_PIECEWISE",
        kv_cache_dtype="bfloat16",
        speculative=DSparkMtpSpec(num_speculative_tokens=7, draft_sample_method="greedy"),
        api_server_count=4,
    )
    cfg = ServeConfig.for_profile(
        "inkling-2-mini",
        engine=eng,
        passthrough=["--trust-remote-code"],
    )
    argv = build_serve_argv(cfg)

    assert "--no-enable-prefix-caching" in argv
    assert "--enable-prefix-caching" not in argv
    assert "--kv-cache-dtype" in argv and argv[argv.index("--kv-cache-dtype") + 1] == "bfloat16"
    assert "--api-server-count" in argv and argv[argv.index("--api-server-count") + 1] == "4"

    comp = json.loads(argv[argv.index("--compilation-config") + 1])
    assert comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert comp["cudagraph_capture_sizes"][-1] == 1024

    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec == {
        "method": "dspark",
        "num_speculative_tokens": 7,
        "draft_sample_method": "greedy",
    }
    assert argv[-1] == "--trust-remote-code"
