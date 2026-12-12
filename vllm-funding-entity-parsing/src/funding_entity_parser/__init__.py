"""vllm-funding-entity-parsing: structured funder/award extraction from funding statements."""

from .codecs import (
    VALID_PROMPT_TEMPLATES,
    PromptTemplateKind,
    WireCodecManifest,
    detect_model_prompt_template,
    read_model_wire_manifest,
)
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
    CudagraphV2Spec,
    DSparkMtpSpec,
    LoopGuardSpec,
    ModelProfile,
    TokenBudget,
    VllmEngineSpec,
    get_profile,
    list_profiles,
)
from .prompt import CT1_SYSTEM_PROMPT, SYSTEM_PROMPT, USER_TEMPLATE, build_messages
from .run_driver import RunConfig, RunTelemetry, execute_parquet_pipeline, run_extraction
from .sm90.spec import Sm90PatchSpec

__all__ = [
    "Award",
    "Funder",
    "StatementExtraction",
    "extract_one",
    "extract_statements",
    "CT1_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "USER_TEMPLATE",
    "build_messages",
    "PromptTemplateKind",
    "VALID_PROMPT_TEMPLATES",
    "WireCodecManifest",
    "detect_model_prompt_template",
    "read_model_wire_manifest",
    "DEFAULT_PROFILE",
    "LEGACY_LLAMA_BRANCH",
    "AssistantPrefillMode",
    "CudagraphV2Spec",
    "DSparkMtpSpec",
    "LoopGuardSpec",
    "ModelProfile",
    "Sm90PatchSpec",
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
