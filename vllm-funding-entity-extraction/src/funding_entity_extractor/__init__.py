"""funding-entity-extractor: structured funder/award extraction from funding statements."""

from .eval_runner import (
    V5_EVAL_SUITES,
    EvalConfig,
    EvalGateReport,
    EvalGateThresholds,
    EvalRow,
    EvalSuiteSpec,
    run_eval_suite,
    verify_eval_gates,
)
from .extract import extract_one, extract_statements
from .models import Award, Funder, StatementExtraction
from .profiles import (
    DEFAULT_PROFILE,
    LEGACY_LLAMA_BRANCH,
    AssistantPrefillMode,
    DSparkMtpSpec,
    LoopGuardSpec,
    ModelProfile,
    TokenBudget,
    VllmEngineSpec,
    get_profile,
    list_profiles,
)
from .prompt import SYSTEM_PROMPT, USER_TEMPLATE, build_messages
from .run_driver import RunConfig, RunTelemetry, execute_parquet_pipeline, run_extraction

__all__ = [
    "Award",
    "Funder",
    "StatementExtraction",
    "extract_one",
    "extract_statements",
    "SYSTEM_PROMPT",
    "USER_TEMPLATE",
    "build_messages",
    "DEFAULT_PROFILE",
    "LEGACY_LLAMA_BRANCH",
    "AssistantPrefillMode",
    "DSparkMtpSpec",
    "LoopGuardSpec",
    "ModelProfile",
    "TokenBudget",
    "VllmEngineSpec",
    "get_profile",
    "list_profiles",
    "RunConfig",
    "RunTelemetry",
    "execute_parquet_pipeline",
    "run_extraction",
    "EvalConfig",
    "EvalGateReport",
    "EvalGateThresholds",
    "EvalRow",
    "EvalSuiteSpec",
    "V5_EVAL_SUITES",
    "run_eval_suite",
    "verify_eval_gates",
]
