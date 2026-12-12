"""Unified 9-split benchmark evaluation runner aligned with unmodified evaluate.py."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Literal, Mapping, Sequence

from .backends import (
    BackendConnectionSpec,
    EngineMetricsSnapshot,
    InferenceBackend,
    open_backend,
)
from .codecs import read_model_wire_manifest
from .models import extract_eval_funders
from .planner import WindowLimits, WindowPlanner, finalize_window_outputs
from .profiles import (
    DEFAULT_PROFILE,
    AssistantPrefillMode,
    BackendKind,
    TokenBudget,
    TokenizerMode,
    VllmEngineSpec,
    get_profile,
)
from .tokenization import InklingPromptEncoder, TokenPromptEncoder

logger = logging.getLogger(__name__)

SuiteKind = Literal["extraction", "ownership"]
SuiteGroup = Literal["frozen5", "topup3", "ownership"]


class _UnsetType:
    pass


_UNSET = _UnsetType()


@dataclass(frozen=True, slots=True)
class EvalSuiteSpec:
    """Maps one held-out split JSONL file to its evaluate.py prediction path and group."""

    suite_name: str
    gold_filename: str
    kind: SuiteKind
    group: SuiteGroup


V5_EVAL_SUITES: tuple[EvalSuiteSpec, ...] = (
    EvalSuiteSpec("degraded/test", "degraded_test.jsonl", "extraction", "frozen5"),
    EvalSuiteSpec("with_context/test", "with_context_test.jsonl", "extraction", "frozen5"),
    EvalSuiteSpec("bare/test", "bare_test.jsonl", "extraction", "frozen5"),
    EvalSuiteSpec("bare/arxiv_test", "bare_arxiv_test.jsonl", "extraction", "frozen5"),
    EvalSuiteSpec("degraded_openalex/test", "degraded_openalex_test.jsonl", "extraction", "frozen5"),
    EvalSuiteSpec("topup_multilingual/bare_test", "topup_multilingual_bare_test.jsonl", "extraction", "topup3"),
    EvalSuiteSpec(
        "topup_multilingual/with_context_test",
        "topup_multilingual_with_context_test.jsonl",
        "extraction",
        "topup3",
    ),
    EvalSuiteSpec(
        "topup_multilingual/degraded_test",
        "topup_multilingual_degraded_test.jsonl",
        "extraction",
        "topup3",
    ),
    EvalSuiteSpec("award_ownership", "award_ownership_test.jsonl", "ownership", "ownership"),
)

_FROZEN5_NAMES = frozenset(s.suite_name for s in V5_EVAL_SUITES if s.group == "frozen5")
_TOPUP3_NAMES = frozenset(s.suite_name for s in V5_EVAL_SUITES if s.group == "topup3")


@dataclass(frozen=True, slots=True)
class EvalRow:
    """Gold evaluation row keeping raw_statement (nullable) separate from prompt_statement."""

    suite: EvalSuiteSpec
    row_index: int
    gold_record: dict[str, Any]
    raw_statement: str | None
    prompt_statement: str

    @classmethod
    def from_gold(
        cls,
        *,
        suite: EvalSuiteSpec,
        row_index: int,
        gold_record: dict[str, Any],
    ) -> EvalRow:
        raw_stmt = gold_record.get("funding_statement")
        if raw_stmt is not None and not isinstance(raw_stmt, str):
            raw_stmt = str(raw_stmt)
        prompt_stmt = raw_stmt if raw_stmt is not None else "None"
        return cls(
            suite=suite,
            row_index=row_index,
            gold_record=gold_record,
            raw_statement=raw_stmt,
            prompt_statement=prompt_stmt,
        )


@dataclass(frozen=True, slots=True)
class EvalGateThresholds:
    """Zero-degradation quality gates calibrated to the UE8M0 MXFP8 checkpoint baseline."""

    frozen5_macro_funder_f1_min: float = 0.9088
    frozen5_macro_award_f1_min: float = 0.8848
    topup3_macro_funder_f1_min: float = 0.9145
    topup3_macro_award_f1_min: float = 0.8705
    schema_valid_array_rate_min: float = 0.9990
    max_bootstrap_ci_drop: float = 0.0015


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Configuration for executing all requested eval splits and optional evaluate.py."""

    splits_dir: Path
    eval_dir: Path
    profile: str = DEFAULT_PROFILE
    backend: BackendKind = "offline"
    model_path_or_repo: str | None = None
    vllm_url: str = "http://localhost:8000"
    served_name: str | None = None
    concurrency: int = 256
    http_micro_batch_size: int = 24
    long_context_concurrency: int = 32
    request_timeout: float = 300.0
    max_retries: int = 3
    temperature: float = 0.0
    max_model_len: int | None = None
    max_tokens: int | None = None
    min_output_reserve: int | None = None
    max_input_chars: int | None = None
    tokenizer_mode: TokenizerMode | None = None
    assistant_prefill: AssistantPrefillMode | None = None
    enable_dedup: bool = True
    enable_ljf_sort: bool = True
    engine: VllmEngineSpec | None = None
    evaluate_script: Path | None = None
    baselines: dict[str, Path] = field(default_factory=dict)
    report_json_path: Path | None = None
    gates: EvalGateThresholds = field(default_factory=EvalGateThresholds)
    suites: tuple[EvalSuiteSpec, ...] = V5_EVAL_SUITES

    @classmethod
    def for_profile(
        cls,
        profile_name: str = DEFAULT_PROFILE,
        *,
        splits_dir: Path,
        eval_dir: Path,
        backend: BackendKind | None = None,
        model_path_or_repo: str | None = None,
        vllm_url: str = "http://localhost:8000",
        served_name: str | None = None,
        concurrency: int = 256,
        http_micro_batch_size: int = 24,
        long_context_concurrency: int = 32,
        request_timeout: float = 300.0,
        max_retries: int = 3,
        temperature: float = 0.0,
        max_model_len: int | None = None,
        max_tokens: int | None = None,
        min_output_reserve: int | None = None,
        max_input_chars: int | None | _UnsetType = _UNSET,
        tokenizer_mode: TokenizerMode | None = None,
        assistant_prefill: AssistantPrefillMode | None = None,
        enable_dedup: bool = True,
        enable_ljf_sort: bool = True,
        engine: VllmEngineSpec | None = None,
        evaluate_script: Path | None = None,
        baselines: Mapping[str, Path] | None = None,
        report_json_path: Path | None = None,
        gates: EvalGateThresholds | None = None,
        suites: tuple[EvalSuiteSpec, ...] = V5_EVAL_SUITES,
    ) -> EvalConfig:
        """Build an EvalConfig pre-populated from a registered ModelProfile."""
        prof = get_profile(profile_name)
        resolved_max_input_chars = (
            prof.budget.max_input_chars
            if isinstance(max_input_chars, _UnsetType)
            else max_input_chars
        )
        return cls(
            splits_dir=Path(splits_dir),
            eval_dir=Path(eval_dir),
            profile=prof.name,
            backend=backend if backend is not None else prof.default_backend,
            model_path_or_repo=model_path_or_repo,
            vllm_url=vllm_url,
            served_name=served_name if served_name is not None else prof.served_name,
            concurrency=concurrency,
            http_micro_batch_size=http_micro_batch_size,
            long_context_concurrency=long_context_concurrency,
            request_timeout=request_timeout,
            max_retries=max_retries,
            temperature=temperature,
            max_model_len=max_model_len if max_model_len is not None else prof.budget.max_model_len,
            max_tokens=max_tokens if max_tokens is not None else prof.budget.max_output_tokens,
            min_output_reserve=(
                min_output_reserve
                if min_output_reserve is not None
                else prof.budget.min_output_reserve
            ),
            max_input_chars=resolved_max_input_chars,
            tokenizer_mode=tokenizer_mode if tokenizer_mode is not None else prof.tokenizer_mode,
            assistant_prefill=(
                assistant_prefill if assistant_prefill is not None else prof.assistant_prefill
            ),
            enable_dedup=enable_dedup,
            enable_ljf_sort=enable_ljf_sort,
            engine=engine if engine is not None else prof.engine,
            evaluate_script=Path(evaluate_script) if evaluate_script is not None else None,
            baselines={k: Path(v) for k, v in (baselines or {}).items()},
            report_json_path=Path(report_json_path) if report_json_path is not None else None,
            gates=gates if gates is not None else EvalGateThresholds(),
            suites=suites,
        )


@dataclass(frozen=True, slots=True)
class EvalGateReport:
    """Combined throughput, quality metrics, and pass/fail gate verdict."""

    passed: bool
    failures: tuple[str, ...]
    total_rows: int
    unique_prompts: int
    dedup_skipped_prompts: int
    schema_valid_array_rate: float
    frozen5_macro_funder_f1: float | None
    frozen5_macro_award_f1: float | None
    topup3_macro_funder_f1: float | None
    topup3_macro_award_f1: float | None
    ownership_exact_rate: float | None
    ownership_link_f1: float | None
    wall_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    completion_tokens_per_sec: float
    engine_metrics: EngineMetricsSnapshot
    evaluate_report_path: Path | None
    inference_wall_seconds: float = 0.0

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "failures": list(self.failures),
            "total_rows": self.total_rows,
            "unique_prompts": self.unique_prompts,
            "dedup_skipped_prompts": self.dedup_skipped_prompts,
            "schema_valid_array_rate": self.schema_valid_array_rate,
            "frozen5_macro_funder_f1": self.frozen5_macro_funder_f1,
            "frozen5_macro_award_f1": self.frozen5_macro_award_f1,
            "topup3_macro_funder_f1": self.topup3_macro_funder_f1,
            "topup3_macro_award_f1": self.topup3_macro_award_f1,
            "ownership_exact_rate": self.ownership_exact_rate,
            "ownership_link_f1": self.ownership_link_f1,
            "wall_seconds": self.wall_seconds,
            "inference_wall_seconds": self.inference_wall_seconds,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "completion_tokens_per_sec": self.completion_tokens_per_sec,
            "engine_metrics": asdict(self.engine_metrics),
            "evaluate_report_path": (
                str(self.evaluate_report_path) if self.evaluate_report_path is not None else None
            ),
        }


def _is_strict_json_array_schema(text: str) -> bool:
    """Mirror evaluate.py json_array_schema + strict RFC 8259 JSON parsing."""
    def _reject_constant(val: str) -> Any:
        raise ValueError(f"Non-JSON constant: {val}")

    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        return False
    if not isinstance(value, list):
        return False
    for funder in value:
        if not isinstance(funder, dict) or "funder_name" not in funder:
            return False
        if funder["funder_name"] is not None and not isinstance(funder["funder_name"], str):
            return False
        awards = funder.get("awards")
        if not isinstance(awards, list):
            return False
        for award in awards:
            if not isinstance(award, dict):
                return False
            for field_name in ("award_ids", "funding_scheme", "award_title"):
                vals = award.get(field_name)
                if not isinstance(vals, list) or not all(isinstance(v, str) for v in vals):
                    return False
    return True


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _extract_evaluate_metrics(
    evaluate_report: Mapping[str, Any],
) -> dict[str, float | None]:
    suites_data = evaluate_report.get("suites")
    suites_map: Mapping[str, Any] = suites_data if isinstance(suites_data, Mapping) else {}

    frozen5_funder: list[float] = []
    frozen5_award: list[float] = []
    topup3_funder: list[float] = []
    topup3_award: list[float] = []
    total_examples = 0
    total_schema_valid = 0

    for suite_name, entry in suites_map.items():
        if not isinstance(entry, Mapping):
            continue
        oq = entry.get("output_quality")
        if isinstance(oq, Mapping):
            total_examples += int(oq.get("examples", 0) or 0)
            total_schema_valid += int(oq.get("schema_valid_arrays", 0) or 0)

        modes = entry.get("modes")
        if not isinstance(modes, Mapping):
            continue
        if suite_name in _FROZEN5_NAMES:
            balanced = modes.get("balanced")
            if isinstance(balanced, Mapping):
                f_val = balanced.get("funder", {}).get("f1") if isinstance(balanced.get("funder"), Mapping) else None
                a_val = balanced.get("award_id", {}).get("f1") if isinstance(balanced.get("award_id"), Mapping) else None
                if _is_finite_number(f_val):
                    frozen5_funder.append(float(f_val))
                if _is_finite_number(a_val):
                    frozen5_award.append(float(a_val))
        elif suite_name in _TOPUP3_NAMES:
            uni = modes.get("unicode_balanced")
            if isinstance(uni, Mapping):
                f_val = uni.get("funder", {}).get("f1") if isinstance(uni.get("funder"), Mapping) else None
                a_val = uni.get("award_id", {}).get("f1") if isinstance(uni.get("award_id"), Mapping) else None
                if _is_finite_number(f_val):
                    topup3_funder.append(float(f_val))
                if _is_finite_number(a_val):
                    topup3_award.append(float(a_val))

    own_exact: float | None = None
    own_link_f1: float | None = None
    ownership = evaluate_report.get("award_ownership")
    if isinstance(ownership, Mapping):
        oq = ownership.get("output_quality")
        if isinstance(oq, Mapping):
            total_examples += int(oq.get("examples", 0) or 0)
            total_schema_valid += int(oq.get("schema_valid_arrays", 0) or 0)
        metrics = ownership.get("metrics")
        if isinstance(metrics, Mapping):
            all_m = metrics.get("all")
            if isinstance(all_m, Mapping):
                if _is_finite_number(all_m.get("exact_owner_set_rate")):
                    own_exact = float(all_m["exact_owner_set_rate"])
                if _is_finite_number(all_m.get("f1")):
                    own_link_f1 = float(all_m["f1"])

    schema_rate = (total_schema_valid / total_examples) if total_examples > 0 else None
    return {
        "frozen5_macro_funder_f1": (
            sum(frozen5_funder) / len(frozen5_funder) if frozen5_funder else None
        ),
        "frozen5_macro_award_f1": (
            sum(frozen5_award) / len(frozen5_award) if frozen5_award else None
        ),
        "topup3_macro_funder_f1": (
            sum(topup3_funder) / len(topup3_funder) if topup3_funder else None
        ),
        "topup3_macro_award_f1": (
            sum(topup3_award) / len(topup3_award) if topup3_award else None
        ),
        "ownership_exact_rate": own_exact,
        "ownership_link_f1": own_link_f1,
        "schema_valid_array_rate": schema_rate,
    }


def verify_eval_gates(
    evaluate_report: Mapping[str, Any],
    thresholds: EvalGateThresholds = EvalGateThresholds(),
    *,
    expected_suites: Sequence[str] = (),
    expected_baselines: Sequence[str] = (),
) -> tuple[bool, tuple[str, ...]]:
    """Verify frozen5, topup3, schema-validity, and paired bootstrap gates on evaluate.py output."""
    metrics = _extract_evaluate_metrics(evaluate_report)
    failures: list[str] = []

    suites_data = evaluate_report.get("suites")
    suites_map: Mapping[str, Any] = suites_data if isinstance(suites_data, Mapping) else {}
    ownership = evaluate_report.get("award_ownership")
    ownership_map: Mapping[str, Any] | None = (
        ownership if isinstance(ownership, Mapping) and len(ownership) > 0 else None
    )

    if not suites_map and ownership_map is None:
        failures.append("evaluate_report contains neither suites nor award_ownership results")

    for suite_name in expected_suites:
        if suite_name == "award_ownership":
            if ownership_map is None:
                failures.append("Missing expected suite 'award_ownership' in evaluate_report")
                continue
            own_metrics = ownership_map.get("metrics")
            own_all = own_metrics.get("all") if isinstance(own_metrics, Mapping) else None
            if not (
                isinstance(own_all, Mapping)
                and _is_finite_number(own_all.get("exact_owner_set_rate"))
                and _is_finite_number(own_all.get("f1"))
            ):
                failures.append(
                    "Missing or non-finite award_ownership metrics in evaluate_report"
                )
            continue

        entry = suites_map.get(suite_name)
        if not isinstance(entry, Mapping):
            failures.append(f"Missing expected suite {suite_name!r} in evaluate_report")
            continue
        mode = "unicode_balanced" if suite_name in _TOPUP3_NAMES else "balanced"
        modes = entry.get("modes")
        mode_data = modes.get(mode) if isinstance(modes, Mapping) else None
        f_val = (
            mode_data.get("funder", {}).get("f1")
            if isinstance(mode_data, Mapping) and isinstance(mode_data.get("funder"), Mapping)
            else None
        )
        a_val = (
            mode_data.get("award_id", {}).get("f1")
            if isinstance(mode_data, Mapping) and isinstance(mode_data.get("award_id"), Mapping)
            else None
        )
        if not (_is_finite_number(f_val) and _is_finite_number(a_val)):
            failures.append(
                f"Missing or non-finite {mode} F1 metrics for expected suite {suite_name!r}"
            )

    f5_funder = metrics["frozen5_macro_funder_f1"]
    if f5_funder is not None and f5_funder < thresholds.frozen5_macro_funder_f1_min:
        failures.append(
            f"frozen5 macro balanced funder F1 {f5_funder:.4f} < "
            f"{thresholds.frozen5_macro_funder_f1_min:.4f}"
        )

    f5_award = metrics["frozen5_macro_award_f1"]
    if f5_award is not None and f5_award < thresholds.frozen5_macro_award_f1_min:
        failures.append(
            f"frozen5 macro balanced award_id F1 {f5_award:.4f} < "
            f"{thresholds.frozen5_macro_award_f1_min:.4f}"
        )

    t3_funder = metrics["topup3_macro_funder_f1"]
    if t3_funder is not None and t3_funder < thresholds.topup3_macro_funder_f1_min:
        failures.append(
            f"topup3 macro unicode_balanced funder F1 {t3_funder:.4f} < "
            f"{thresholds.topup3_macro_funder_f1_min:.4f}"
        )

    t3_award = metrics["topup3_macro_award_f1"]
    if t3_award is not None and t3_award < thresholds.topup3_macro_award_f1_min:
        failures.append(
            f"topup3 macro unicode_balanced award_id F1 {t3_award:.4f} < "
            f"{thresholds.topup3_macro_award_f1_min:.4f}"
        )

    schema_rate = metrics["schema_valid_array_rate"]
    if (suites_map or ownership_map is not None) and schema_rate is None:
        failures.append("Missing schema_valid_array_rate in evaluate_report")
    elif schema_rate is not None and schema_rate < thresholds.schema_valid_array_rate_min:
        failures.append(
            f"schema_valid_array_rate {schema_rate:.4f} < "
            f"{thresholds.schema_valid_array_rate_min:.4f}"
        )

    ci_floor = -thresholds.max_bootstrap_ci_drop

    for suite_name, entry in sorted(suites_map.items()):
        if not isinstance(entry, Mapping):
            continue
        paired = entry.get("paired_comparisons")
        if not isinstance(paired, Mapping):
            continue
        mode = "unicode_balanced" if suite_name in _TOPUP3_NAMES else "balanced"
        for base_name, cmp_data in sorted(paired.items()):
            if not isinstance(cmp_data, Mapping):
                continue
            ci_by_mode = cmp_data.get("f1_delta_ci95")
            if not isinstance(ci_by_mode, Mapping):
                continue
            mode_ci = ci_by_mode.get(mode)
            if not isinstance(mode_ci, Mapping):
                continue
            for field_name in ("funder", "award_id"):
                bounds = mode_ci.get(field_name)
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    continue
                if not (_is_finite_number(bounds[0]) and _is_finite_number(bounds[1])):
                    failures.append(
                        f"{suite_name} vs {base_name} {mode}.{field_name} CI95 is non-finite: {bounds!r}"
                    )
                elif float(bounds[1]) < ci_floor:
                    failures.append(
                        f"{suite_name} vs {base_name} {mode}.{field_name} "
                        f"CI95 [{float(bounds[0]):.4f}, {float(bounds[1]):.4f}] < {ci_floor:.4f}"
                    )

    if ownership_map is not None:
        paired = ownership_map.get("paired_comparisons")
        if isinstance(paired, Mapping):
            for base_name, cmp_data in sorted(paired.items()):
                if not isinstance(cmp_data, Mapping):
                    continue
                delta_ci = cmp_data.get("delta_ci95")
                if not isinstance(delta_ci, Mapping):
                    continue
                all_ci = delta_ci.get("all")
                if not isinstance(all_ci, Mapping):
                    continue
                for metric_key in ("exact_owner_set_rate_ci95", "link_f1_ci95"):
                    bounds = all_ci.get(metric_key)
                    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                        continue
                    if not (_is_finite_number(bounds[0]) and _is_finite_number(bounds[1])):
                        failures.append(
                            f"award_ownership vs {base_name} {metric_key} is non-finite: {bounds!r}"
                        )
                    elif float(bounds[1]) < ci_floor:
                        failures.append(
                            f"award_ownership vs {base_name} {metric_key} "
                            f"[{float(bounds[0]):.4f}, {float(bounds[1]):.4f}] < {ci_floor:.4f}"
                        )

    if expected_baselines:
        target_extraction_suites = (
            [s for s in expected_suites if s != "award_ownership"]
            if expected_suites
            else sorted(suites_map.keys())
        )
        check_ownership = (
            ("award_ownership" in expected_suites)
            if expected_suites
            else (ownership_map is not None)
        )
        for base_name in expected_baselines:
            if not target_extraction_suites and not check_ownership:
                failures.append(
                    f"Missing paired_comparisons for expected baseline {base_name!r}"
                )
                continue
            for suite_name in target_extraction_suites:
                entry = suites_map.get(suite_name)
                if not isinstance(entry, Mapping):
                    continue
                mode = "unicode_balanced" if suite_name in _TOPUP3_NAMES else "balanced"
                paired = entry.get("paired_comparisons")
                cmp_data = paired.get(base_name) if isinstance(paired, Mapping) else None
                ci_by_mode = (
                    cmp_data.get("f1_delta_ci95") if isinstance(cmp_data, Mapping) else None
                )
                mode_ci = ci_by_mode.get(mode) if isinstance(ci_by_mode, Mapping) else None
                if not isinstance(mode_ci, Mapping):
                    failures.append(
                        f"Missing paired_comparisons for baseline {base_name!r} "
                        f"on suite {suite_name!r} ({mode})"
                    )
                    continue
                for field_name in ("funder", "award_id"):
                    bounds = mode_ci.get(field_name)
                    if not (
                        isinstance(bounds, (list, tuple))
                        and len(bounds) == 2
                        and _is_finite_number(bounds[0])
                        and _is_finite_number(bounds[1])
                    ):
                        failures.append(
                            f"Missing paired_comparisons CI95 for {suite_name} vs "
                            f"{base_name} {mode}.{field_name}"
                        )

            if check_ownership and ownership_map is not None:
                paired = ownership_map.get("paired_comparisons")
                cmp_data = paired.get(base_name) if isinstance(paired, Mapping) else None
                delta_ci = (
                    cmp_data.get("delta_ci95") if isinstance(cmp_data, Mapping) else None
                )
                all_ci = delta_ci.get("all") if isinstance(delta_ci, Mapping) else None
                if not isinstance(all_ci, Mapping):
                    failures.append(
                        f"Missing paired_comparisons for baseline {base_name!r} on award_ownership"
                    )
                else:
                    for metric_key in ("exact_owner_set_rate_ci95", "link_f1_ci95"):
                        bounds = all_ci.get(metric_key)
                        if not (
                            isinstance(bounds, (list, tuple))
                            and len(bounds) == 2
                            and _is_finite_number(bounds[0])
                            and _is_finite_number(bounds[1])
                        ):
                            failures.append(
                                f"Missing paired_comparisons CI95 for award_ownership vs "
                                f"{base_name} {metric_key}"
                            )

    return (len(failures) == 0), tuple(failures)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_eval_rows(
    splits_dir: Path,
    suites: tuple[EvalSuiteSpec, ...],
) -> tuple[list[EvalRow], dict[str, list[int]]]:
    if not splits_dir.is_dir():
        raise FileNotFoundError(f"Evaluation splits directory not found: {splits_dir}")

    all_rows: list[EvalRow] = []
    indices_by_suite: dict[str, list[int]] = {}
    for suite in suites:
        gold_path = splits_dir / suite.gold_filename
        if not gold_path.is_file():
            raise FileNotFoundError(f"Missing gold split for {suite.suite_name}: {gold_path}")
        gold_records = _read_jsonl(gold_path)
        suite_indices: list[int] = []
        for local_idx, rec in enumerate(gold_records):
            suite_indices.append(len(all_rows))
            all_rows.append(EvalRow.from_gold(suite=suite, row_index=local_idx, gold_record=rec))
        indices_by_suite[suite.suite_name] = suite_indices

    return all_rows, indices_by_suite


def _build_eval_budget(cfg: EvalConfig, profile_budget: TokenBudget) -> TokenBudget:
    max_output = cfg.max_tokens if cfg.max_tokens is not None else profile_budget.max_output_tokens
    max_model_len = (
        cfg.max_model_len if cfg.max_model_len is not None else profile_budget.max_model_len
    )
    if max_model_len <= max_output:
        raise ValueError(
            f"max_model_len ({max_model_len}) must be greater than max_tokens ({max_output})"
        )
    if cfg.min_output_reserve is not None:
        min_reserve = min(cfg.min_output_reserve, max_output)
    else:
        min_reserve = min(profile_budget.min_output_reserve, max_output)
    return TokenBudget(
        max_model_len=max_model_len,
        max_output_tokens=max_output,
        min_output_reserve=min_reserve,
        max_input_chars=cfg.max_input_chars,
    )


def run_eval_suite(
    cfg: EvalConfig,
    *,
    token_encoder: TokenPromptEncoder | None = None,
    backend_override: InferenceBackend | None = None,
) -> EvalGateReport:
    """Execute requested eval suites with cross-suite dedup, atomic JSONL output, and gates."""
    t_start = time.perf_counter()

    if cfg.evaluate_script is not None and not cfg.evaluate_script.is_file():
        raise FileNotFoundError(f"evaluate.py script not found: {cfg.evaluate_script}")

    for base_name, base_dir in sorted(cfg.baselines.items()):
        if not base_dir.is_dir():
            raise FileNotFoundError(
                f"Baseline directory for {base_name!r} not found: {base_dir}"
            )
        for suite in cfg.suites:
            base_pred = base_dir / suite.suite_name / "predictions.jsonl"
            if not base_pred.is_file():
                raise FileNotFoundError(
                    f"Missing baseline predictions for {base_name!r} suite "
                    f"{suite.suite_name!r}: {base_pred}"
                )

    all_rows, indices_by_suite = _load_eval_rows(cfg.splits_dir, cfg.suites)
    total_rows = len(all_rows)

    profile = get_profile(cfg.profile)
    engine_spec = cfg.engine if cfg.engine is not None else profile.engine
    budget = _build_eval_budget(cfg, profile.budget)
    wire_manifest = read_model_wire_manifest(
        cfg.model_path_or_repo,
        default_wire_codec=profile.wire_codec,
    )
    effective_wire_codec = wire_manifest.wire_codec
    effective_prompt_template = wire_manifest.prompt_template

    resolved_encoder = token_encoder
    needs_token_encoder = cfg.backend in ("offline", "offline-async", "completions")
    if resolved_encoder is None and needs_token_encoder and profile.codec_kind == "inkling-tokens":
        prefill_mode = (
            cfg.assistant_prefill
            if cfg.assistant_prefill is not None
            else profile.assistant_prefill
        )
        tok_mode = cfg.tokenizer_mode if cfg.tokenizer_mode is not None else profile.tokenizer_mode
        resolved_encoder = InklingPromptEncoder.from_model(
            cfg.model_path_or_repo or profile.model_repo,
            prefill_mode=prefill_mode,
            tokenizer_mode=tok_mode,
            prompt_template=effective_prompt_template,
        )
    if needs_token_encoder and resolved_encoder is None:
        raise ValueError(
            f"Backend {cfg.backend!r} requires a TokenPromptEncoder, which is unsupported "
            f"for profile {profile.name!r} (codec_kind={profile.codec_kind!r}); "
            "use backend='chat' or pass an explicit token_encoder"
        )

    planner = WindowPlanner(
        budget=budget,
        limits=WindowLimits(
            max_rows=max(1, total_rows),
            max_unique_statements=max(1, total_rows),
            max_prompt_tokens=max(1, total_rows * budget.max_model_len),
            enable_ljf_sort=cfg.enable_ljf_sort,
        ),
        temperature=cfg.temperature,
        token_encoder=resolved_encoder if needs_token_encoder else None,
        chat_template_kwargs=profile.chat_template_kwargs_dict(),
        stop_token_ids=profile.stop_token_ids,
        enable_dedup=cfg.enable_dedup,
        cache=None,
        prompt_template=effective_prompt_template,
    )

    planned = planner.plan_flat_statements(
        [row.prompt_statement for row in all_rows],
        window_seq=0,
    )
    unique_prompts = len(planned.batch.requests)
    dedup_skipped = planned.within_window_dedup_hits

    if backend_override is not None:
        backend: InferenceBackend = backend_override
    else:
        conn_spec = BackendConnectionSpec(
            kind=cfg.backend,
            model_path_or_repo=cfg.model_path_or_repo,
            vllm_url=cfg.vllm_url,
            served_name=cfg.served_name or profile.served_name,
            concurrency=cfg.concurrency,
            http_micro_batch_size=cfg.http_micro_batch_size,
            long_context_concurrency=cfg.long_context_concurrency,
            request_timeout=cfg.request_timeout,
            max_retries=cfg.max_retries,
            engine=engine_spec,
            max_model_len=budget.max_model_len,
        )
        backend = open_backend(conn_spec, profile=profile, token_encoder=resolved_encoder)

    backend.open()
    t_infer_start = time.perf_counter()
    try:
        completed_list = list(backend.generate_windows([planned.batch]))
        if len(completed_list) != 1:
            raise RuntimeError(
                f"Expected 1 CompletedWindow for eval batch, got {len(completed_list)}"
            )
        completed = completed_list[0]
        _, flat_parsed = finalize_window_outputs(
            planned,
            completed.generations,
            strip_inkling_envelope=profile.uses_inkling_envelope,
            cache=None,
            wire_codec=effective_wire_codec,
        )
        inference_wall_seconds = time.perf_counter() - t_infer_start
        engine_metrics = backend.metrics_snapshot()
    finally:
        backend.close()
    if len(flat_parsed) != total_rows:
        raise RuntimeError(
            f"Scattered {len(flat_parsed)} eval predictions for {total_rows} gold rows"
        )

    cfg.eval_dir.mkdir(parents=True, exist_ok=True)
    strict_valid_count = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for suite in cfg.suites:
        suite_records: list[dict[str, Any]] = []
        for global_idx in indices_by_suite[suite.suite_name]:
            row = all_rows[global_idx]
            parsed = flat_parsed[global_idx]
            predicted_text = parsed.raw_text
            predicted_funders, json_ok = extract_eval_funders(predicted_text)
            if _is_strict_json_array_schema(predicted_text):
                strict_valid_count += 1
            total_prompt_tokens += parsed.prompt_tokens
            total_completion_tokens += parsed.completion_tokens

            parse_ok = (parsed.stop_reason == "stop") and (parsed.error is None) and json_ok
            if suite.kind == "extraction":
                rec: dict[str, Any] = {
                    "row_key": row.gold_record["row_key"],
                    "funding_statement": row.raw_statement,
                    "predicted_text": predicted_text,
                    "predicted_funders": predicted_funders,
                    "stop_reason": parsed.stop_reason,
                    "n_output_tokens": parsed.completion_tokens,
                    "json_ok": json_ok,
                    "parse_ok": parse_ok,
                }
            else:
                rec = {
                    "id": row.gold_record["id"],
                    "cohort": row.gold_record.get("cohort"),
                    "stratum": row.gold_record.get("stratum"),
                    "funding_statement": row.raw_statement,
                    "predicted_text": predicted_text,
                    "predicted_funders": predicted_funders,
                    "stop_reason": parsed.stop_reason,
                    "n_output_tokens": parsed.completion_tokens,
                    "json_ok": json_ok,
                    "parse_ok": parse_ok,
                }
            suite_records.append(rec)

        pred_path = cfg.eval_dir / suite.suite_name / "predictions.jsonl"
        _write_jsonl_atomic(pred_path, suite_records)

    wall_seconds = time.perf_counter() - t_start
    safe_wall = wall_seconds if wall_seconds > 0 else 1e-9
    local_schema_rate = (strict_valid_count / total_rows) if total_rows > 0 else 1.0

    evaluate_report_path: Path | None = None
    frozen5_funder: float | None = None
    frozen5_award: float | None = None
    topup3_funder: float | None = None
    topup3_award: float | None = None
    ownership_exact: float | None = None
    ownership_link: float | None = None
    schema_rate = local_schema_rate

    if cfg.evaluate_script is not None:
        evaluate_report_path = (
            cfg.report_json_path
            if cfg.report_json_path is not None
            else (cfg.eval_dir / "evaluate_report.json")
        )
        evaluate_report_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(cfg.evaluate_script),
            "--eval-dir",
            str(cfg.eval_dir),
            "--splits-dir",
            str(cfg.splits_dir),
        ]
        for base_name, base_dir in sorted(cfg.baselines.items()):
            cmd.extend(["--baseline", f"{base_name}={base_dir}"])
        cmd.extend(["--output", str(evaluate_report_path)])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"evaluate.py failed with exit code {proc.returncode}.\n"
                f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
            )

        eval_report_data = json.loads(evaluate_report_path.read_text(encoding="utf-8"))
        passed, failures = verify_eval_gates(
            eval_report_data,
            cfg.gates,
            expected_suites=tuple(suite.suite_name for suite in cfg.suites),
            expected_baselines=tuple(sorted(cfg.baselines.keys())),
        )
        extracted = _extract_evaluate_metrics(eval_report_data)
        frozen5_funder = extracted["frozen5_macro_funder_f1"]
        frozen5_award = extracted["frozen5_macro_award_f1"]
        topup3_funder = extracted["topup3_macro_funder_f1"]
        topup3_award = extracted["topup3_macro_award_f1"]
        ownership_exact = extracted["ownership_exact_rate"]
        ownership_link = extracted["ownership_link_f1"]
        if extracted["schema_valid_array_rate"] is not None:
            schema_rate = float(extracted["schema_valid_array_rate"])
    else:
        local_failures: list[str] = []
        if total_rows > 0 and local_schema_rate < cfg.gates.schema_valid_array_rate_min:
            local_failures.append(
                f"schema_valid_array_rate {local_schema_rate:.4f} < "
                f"{cfg.gates.schema_valid_array_rate_min:.4f}"
            )
        passed = len(local_failures) == 0
        failures = tuple(local_failures)

    report = EvalGateReport(
        passed=passed,
        failures=failures,
        total_rows=total_rows,
        unique_prompts=unique_prompts,
        dedup_skipped_prompts=dedup_skipped,
        schema_valid_array_rate=schema_rate,
        frozen5_macro_funder_f1=frozen5_funder,
        frozen5_macro_award_f1=frozen5_award,
        topup3_macro_funder_f1=topup3_funder,
        topup3_macro_award_f1=topup3_award,
        ownership_exact_rate=ownership_exact,
        ownership_link_f1=ownership_link,
        wall_seconds=wall_seconds,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        completion_tokens_per_sec=total_completion_tokens / safe_wall,
        engine_metrics=engine_metrics,
        evaluate_report_path=evaluate_report_path,
        inference_wall_seconds=inference_wall_seconds,
    )

    if cfg.evaluate_script is None and cfg.report_json_path is not None:
        cfg.report_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cfg.report_json_path.with_name(cfg.report_json_path.name + ".tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, cfg.report_json_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return report
