from __future__ import annotations

import hashlib
import json
from pathlib import Path
import textwrap
from typing import Iterable, Iterator, Sequence

import pytest

from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_extractor.eval_runner import (
    V5_EVAL_SUITES,
    EvalConfig,
    EvalGateThresholds,
    EvalRow,
    run_eval_suite,
    verify_eval_gates,
)
from funding_entity_extractor.models import RawGeneration
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import AssistantPrefillMode


class _FakeEvalEncoder:
    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return AssistantPrefillMode.DIRECT_TEXT

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return (200010, 200006)

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        return [tuple(range(1, max(3, len(s) % 30 + 3))) for s in statements]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        return [max(1, len(t) // 4) for t in texts]


class _FakeEvalBackend:
    def __init__(self, *, corrupt_statement: str | None = None) -> None:
        self.dispatched_statements: list[str] = []
        self._corrupt_statement = corrupt_statement
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
        for batch in windows:
            gens: list[RawGeneration] = []
            for req in batch.requests:
                self.dispatched_statements.append(req.statement)
                if self._corrupt_statement and req.statement == self._corrupt_statement:
                    text = "not valid json"
                elif req.statement == "None":
                    text = "[]"
                else:
                    text = (
                        '<|message_model|><|content_text|>'
                        '[{"funder_name":"NSF","awards":[{"award_ids":["DMS-1"],"funding_scheme":[],"award_title":[]}]}]'
                        "<|end_message|>"
                    )
                gens.append(
                    RawGeneration(
                        unique_idx=req.unique_idx,
                        raw_text=text,
                        error=None,
                        stop_reason="stop",
                        latency_ms=1.0,
                        prompt_tokens=req.prompt_token_count,
                        completion_tokens=12,
                    )
                )
            yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        return EngineMetricsSnapshot(
            backend_kind="offline",
            engine_version="mock-vllm",
            gpu_name="Mock H200",
            peak_gpu_memory_mb=32000.0,
            model_load_seconds=1.5,
        )


def _write_synthetic_9_splits(splits_dir: Path) -> str:
    splits_dir.mkdir(parents=True, exist_ok=True)
    shared_stmt = "This work was supported by NSF grant DMS-1."
    own_text = "Supported by NSF DMS-1 and DOE."
    own_sha = hashlib.sha256(own_text.encode("utf-8")).hexdigest()

    for suite in V5_EVAL_SUITES:
        path = splits_dir / suite.gold_filename
        if suite.kind == "extraction":
            rows = [
                {
                    "row_key": f"{suite.suite_name}/1",
                    "funding_statement": shared_stmt,
                    "funders": [
                        {
                            "funder_name": "NSF",
                            "awards": [{"award_ids": ["DMS-1"], "funding_scheme": [], "award_title": []}],
                        }
                    ],
                    "statement_language": "en",
                    "source": "legacy_preprint",
                },
                {
                    "row_key": f"{suite.suite_name}/2",
                    "funding_statement": f"Unique statement for {suite.suite_name}",
                    "funders": [],
                    "statement_language": "en",
                    "source": "legacy_preprint",
                },
            ]
        else:
            rows = [
                {
                    "id": "own-1",
                    "cohort": "shared",
                    "stratum": "multi",
                    "funding_statement": own_text,
                    "funding_statement_sha256": own_sha,
                    "focal_award_id": "DMS-1",
                    "owners": ["NSF"],
                },
                {
                    "id": "own-null-1",
                    "cohort": "single_owner",
                    "stratum": "source_only",
                    "funding_statement": None,
                    "funding_statement_sha256": None,
                    "focal_award_id": "DMS-1",
                    "owners": ["NSF"],
                },
                {
                    "id": "own-null-2",
                    "cohort": "single_owner",
                    "stratum": "source_only",
                    "funding_statement": None,
                    "funding_statement_sha256": None,
                    "focal_award_id": "DMS-1",
                    "owners": ["NSF"],
                },
            ]
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return own_sha


def _make_stub_evaluate_script(path: Path, *, f5_funder: float, f5_award: float, ci_hi: float) -> Path:
    script = textwrap.dedent(
        f"""
        import argparse, json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--eval-dir", type=Path, required=True)
        parser.add_argument("--splits-dir", type=Path, required=True)
        parser.add_argument("--baseline", action="append", default=[])
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()

        suites = {{}}
        for name in (
            "degraded/test",
            "with_context/test",
            "bare/test",
            "bare/arxiv_test",
            "degraded_openalex/test",
        ):
            preds = [json.loads(line) for line in (args.eval_dir / name / "predictions.jsonl").read_text().splitlines() if line.strip()]
            suites[name] = {{
                "output_quality": {{"examples": len(preds), "schema_valid_arrays": len(preds)}},
                "modes": {{
                    "balanced": {{
                        "funder": {{"f1": {f5_funder}}},
                        "award_id": {{"f1": {f5_award}}},
                    }}
                }},
            }}
        for name in (
            "topup_multilingual/bare_test",
            "topup_multilingual/with_context_test",
            "topup_multilingual/degraded_test",
        ):
            preds = [json.loads(line) for line in (args.eval_dir / name / "predictions.jsonl").read_text().splitlines() if line.strip()]
            suites[name] = {{
                "output_quality": {{"examples": len(preds), "schema_valid_arrays": len(preds)}},
                "modes": {{
                    "unicode_balanced": {{
                        "funder": {{"f1": 0.9250}},
                        "award_id": {{"f1": 0.8850}},
                    }}
                }},
            }}

        own_preds = [json.loads(line) for line in (args.eval_dir / "award_ownership" / "predictions.jsonl").read_text().splitlines() if line.strip()]
        ownership = {{
            "output_quality": {{"examples": len(own_preds), "schema_valid_arrays": len(own_preds)}},
            "metrics": {{"all": {{"exact_owner_set_rate": 0.91, "f1": 0.94}}}},
        }}
        if args.baseline:
            base_name = args.baseline[0].split("=", 1)[0]
            for name in (
                "degraded/test",
                "with_context/test",
                "bare/test",
                "bare/arxiv_test",
                "degraded_openalex/test",
            ):
                suites[name]["paired_comparisons"] = {{
                    base_name: {{
                        "f1_delta_ci95": {{
                            "balanced": {{
                                "funder": [-0.01, {ci_hi}],
                                "award_id": [-0.01, {ci_hi}],
                            }}
                        }}
                    }}
                }}
            for name in (
                "topup_multilingual/bare_test",
                "topup_multilingual/with_context_test",
                "topup_multilingual/degraded_test",
            ):
                suites[name]["paired_comparisons"] = {{
                    base_name: {{
                        "f1_delta_ci95": {{
                            "unicode_balanced": {{
                                "funder": [-0.01, {ci_hi}],
                                "award_id": [-0.01, {ci_hi}],
                            }}
                        }}
                    }}
                }}
            ownership["paired_comparisons"] = {{
                base_name: {{
                    "delta_ci95": {{
                        "all": {{
                            "exact_owner_set_rate_ci95": [-0.01, {ci_hi}],
                            "link_f1_ci95": [-0.01, {ci_hi}],
                        }}
                    }}
                }}
            }}

        report = {{"suites": suites, "award_ownership": ownership}}
        args.output.write_text(json.dumps(report), encoding="utf-8")
        """
    )
    path.write_text(script, encoding="utf-8")
    return path


def test_eval_row_preserves_none_separately_from_prompt():
    suite = V5_EVAL_SUITES[-1]
    row = EvalRow.from_gold(
        suite=suite,
        row_index=0,
        gold_record={"id": "x", "funding_statement": None},
    )
    assert row.raw_statement is None
    assert row.prompt_statement == "None"


def _populate_baseline_dir(baseline_dir: Path) -> None:
    for suite in V5_EVAL_SUITES:
        pred_file = baseline_dir / suite.suite_name / "predictions.jsonl"
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        pred_file.write_text("{}\n", encoding="utf-8")


def test_run_eval_suite_9_splits_dedup_null_sha_preservation_and_gates(tmp_path: Path):
    splits_dir = tmp_path / "splits"
    eval_dir = tmp_path / "eval_out"
    baseline_dir = tmp_path / "baseline"
    _populate_baseline_dir(baseline_dir)
    own_sha = _write_synthetic_9_splits(splits_dir)
    eval_script = _make_stub_evaluate_script(
        tmp_path / "stub_evaluate.py",
        f5_funder=0.9150,
        f5_award=0.8900,
        ci_hi=0.015,
    )

    cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=eval_dir,
        backend="offline",
        evaluate_script=eval_script,
        baselines={"tinker_v5": baseline_dir},
        report_json_path=eval_dir / "report.json",
    )
    backend = _FakeEvalBackend()
    report = run_eval_suite(cfg, token_encoder=_FakeEvalEncoder(), backend_override=backend)

    # 8 extraction suites * 2 rows = 16 rows + 3 ownership rows = 19 total rows.
    # Unique prompts: 1 shared + 8 suite-unique + 1 ownership text + 1 "None" = 11 unique prompts.
    assert report.total_rows == 19
    assert report.unique_prompts == 11
    assert report.dedup_skipped_prompts == 8
    assert backend.opened and backend.closed
    assert backend.dispatched_statements.count("None") == 1

    # Verify all 9 predictions.jsonl files exist and match evaluate.py invariants.
    for suite in V5_EVAL_SUITES:
        pred_file = eval_dir / suite.suite_name / "predictions.jsonl"
        assert pred_file.is_file()
        recs = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines()]
        if suite.kind == "extraction":
            assert len(recs) == 2
            assert recs[0]["row_key"] == f"{suite.suite_name}/1"
            assert isinstance(recs[0]["predicted_funders"], list)
            assert recs[0]["json_ok"] is True
            assert recs[0]["parse_ok"] is True
            assert "<|" not in recs[0]["predicted_text"]
        else:
            assert len(recs) == 3
            assert recs[0]["id"] == "own-1"
            assert recs[0]["cohort"] == "shared"
            assert recs[0]["stratum"] == "multi"
            assert hashlib.sha256(recs[0]["funding_statement"].encode("utf-8")).hexdigest() == own_sha
            # Critical: null source_only rows MUST preserve funding_statement: null!
            assert recs[1]["id"] == "own-null-1"
            assert recs[1]["funding_statement"] is None
            assert recs[1]["predicted_funders"] == []
            assert recs[2]["id"] == "own-null-2"
            assert recs[2]["funding_statement"] is None
            assert recs[2]["predicted_funders"] == []

    assert report.passed is True
    assert report.exit_code == 0
    assert report.failures == ()
    assert report.frozen5_macro_funder_f1 == pytest.approx(0.9150)
    assert report.frozen5_macro_award_f1 == pytest.approx(0.8900)
    assert report.topup3_macro_funder_f1 == pytest.approx(0.9250)
    assert report.topup3_macro_award_f1 == pytest.approx(0.8850)
    assert report.ownership_exact_rate == pytest.approx(0.91)
    assert report.ownership_link_f1 == pytest.approx(0.94)
    assert report.schema_valid_array_rate == pytest.approx(1.0)
    assert report.evaluate_report_path == eval_dir / "report.json"


def test_run_eval_suite_returns_exit_code_4_on_gate_failure(tmp_path: Path):
    splits_dir = tmp_path / "splits"
    eval_dir = tmp_path / "eval_fail"
    baseline_dir = tmp_path / "baseline"
    _populate_baseline_dir(baseline_dir)
    _write_synthetic_9_splits(splits_dir)
    eval_script = _make_stub_evaluate_script(
        tmp_path / "stub_eval_fail.py",
        f5_funder=0.8800,
        f5_award=0.8700,
        ci_hi=-0.005,
    )

    cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=eval_dir,
        evaluate_script=eval_script,
        baselines={"tinker_v5": baseline_dir},
    )
    report = run_eval_suite(cfg, token_encoder=_FakeEvalEncoder(), backend_override=_FakeEvalBackend())
    assert report.passed is False
    assert report.exit_code == 4
    assert any("frozen5 macro balanced funder F1" in msg for msg in report.failures)
    assert any("frozen5 macro balanced award_id F1" in msg for msg in report.failures)
    assert any("award_ownership vs tinker_v5" in msg for msg in report.failures)


def test_verify_eval_gates_pass_and_fail_conditions():
    passing_report = {
        "suites": {
            "bare/test": {
                "output_quality": {"examples": 1000, "schema_valid_arrays": 1000},
                "modes": {"balanced": {"funder": {"f1": 0.915}, "award_id": {"f1": 0.890}}},
                "paired_comparisons": {
                    "tinker_v5": {
                        "f1_delta_ci95": {
                            "balanced": {"funder": [-0.004, 0.005], "award_id": [-0.002, 0.006]}
                        }
                    }
                },
            },
            "topup_multilingual/bare_test": {
                "output_quality": {"examples": 1000, "schema_valid_arrays": 999},
                "modes": {"unicode_balanced": {"funder": {"f1": 0.920}, "award_id": {"f1": 0.880}}},
            },
        },
        "award_ownership": {
            "output_quality": {"examples": 470, "schema_valid_arrays": 470},
            "metrics": {"all": {"exact_owner_set_rate": 0.90, "f1": 0.93}},
            "paired_comparisons": {
                "tinker_v5": {
                    "delta_ci95": {
                        "all": {
                            "exact_owner_set_rate_ci95": [-0.01, 0.01],
                            "link_f1_ci95": [-0.005, 0.008],
                        }
                    }
                }
            },
        },
    }
    ok, failures = verify_eval_gates(passing_report, EvalGateThresholds())
    assert ok is True
    assert failures == ()

    failing_report = {
        "suites": {
            "bare/test": {
                "output_quality": {"examples": 100, "schema_valid_arrays": 95},
                "modes": {"balanced": {"funder": {"f1": 0.900}, "award_id": {"f1": 0.880}}},
                "paired_comparisons": {
                    "tinker_v5": {
                        "f1_delta_ci95": {
                            "balanced": {"funder": [-0.02, -0.005], "award_id": [-0.01, 0.01]}
                        }
                    }
                },
            },
            "topup_multilingual/bare_test": {
                "output_quality": {"examples": 100, "schema_valid_arrays": 100},
                "modes": {"unicode_balanced": {"funder": {"f1": 0.910}, "award_id": {"f1": 0.870}}},
            },
        },
        "award_ownership": {
            "output_quality": {"examples": 100, "schema_valid_arrays": 100},
            "metrics": {"all": {"exact_owner_set_rate": 0.85, "f1": 0.89}},
            "paired_comparisons": {
                "tinker_v5": {
                    "delta_ci95": {
                        "all": {
                            "exact_owner_set_rate_ci95": [-0.03, -0.01],
                            "link_f1_ci95": [-0.02, -0.002],
                        }
                    }
                }
            },
        },
    }
    ok2, failures2 = verify_eval_gates(failing_report, EvalGateThresholds())
    assert ok2 is False
    assert len(failures2) == 8
