def test_public_api_imports():
    import sys

    from funding_entity_extractor import (
        DEFAULT_PROFILE,
        LEGACY_LLAMA_BRANCH,
        AssistantPrefillMode,
        Award,
        CudagraphV2Spec,
        DSparkMtpSpec,
        EvalConfig,
        EvalGateReport,
        EvalGateThresholds,
        EvalRow,
        EvalSuiteSpec,
        Funder,
        LoopGuardSpec,
        ModelProfile,
        RunConfig,
        RunTelemetry,
        SYSTEM_PROMPT,
        Sm90PatchSpec,
        StatementExtraction,
        TokenBudget,
        USER_TEMPLATE,
        V5_EVAL_SUITES,
        VllmEngineSpec,
        build_messages,
        execute_parquet_pipeline,
        extract_one,
        extract_statements,
        get_profile,
        list_profiles,
        run_eval_suite,
        run_extraction,
        verify_eval_gates,
    )
    assert callable(extract_statements)
    assert callable(extract_one)
    assert callable(build_messages)
    assert callable(get_profile)
    assert callable(list_profiles)
    assert callable(execute_parquet_pipeline)
    assert callable(run_extraction)
    assert callable(run_eval_suite)
    assert callable(verify_eval_gates)
    assert isinstance(SYSTEM_PROMPT, str)
    assert isinstance(USER_TEMPLATE, str)
    assert DEFAULT_PROFILE == "inkling-2-mini"
    assert LEGACY_LLAMA_BRANCH == "llama-3.1-8b-funding-entity-extraction"
    assert len(V5_EVAL_SUITES) == 9
    assert CudagraphV2Spec().use_breakable_cudagraph is True
    assert Sm90PatchSpec.unit1_default().enabled is True
    assert "vllm" not in sys.modules
    assert "torch" not in sys.modules
