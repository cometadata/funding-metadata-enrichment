from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tarfile
import textwrap
import types
from typing import Any, Iterable, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from funding_entity_parser.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_parser.eval_runner import V5_EVAL_SUITES
from funding_entity_parser.models import RawGeneration
from funding_entity_parser.planner import WindowBatch
from funding_entity_parser.profiles import INKLING_MODEL_REPO, AssistantPrefillMode
from funding_entity_parser.schema import output_schema_with_extraction

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HF_JOBS_DIR = _REPO_ROOT / "hf_jobs" / "jobs" / "funding_entity_parser"


def _load_script_module(script_name: str, module_name: str) -> Any:
    path = _HF_JOBS_DIR / script_name
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


funding_entity_parse_hf_job = _load_script_module("funding_entity_parse_hf_job.py", "funding_entity_parse_hf_job_mod")


class _FakeEncoder:
    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return AssistantPrefillMode.DIRECT_TEXT

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return (200010, 200006)

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        return [tuple(range(1, max(4, len(s) % 25 + 4))) for s in statements]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        return [max(1, len(t) // 4) for t in texts]


class _FakeBackend:
    def __init__(self, *, inject_error_on: str | None = None) -> None:
        self.open_count = 0
        self.close_count = 0
        self.dispatched_statements: list[str] = []
        self._inject_error_on = inject_error_on

    def open(self) -> None:
        self.open_count += 1

    def close(self) -> None:
        self.close_count += 1

    def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
        for batch in windows:
            gens: list[RawGeneration] = []
            for req in batch.requests:
                self.dispatched_statements.append(req.statement)
                if self._inject_error_on and self._inject_error_on in req.statement:
                    text = "not valid json"
                elif req.statement == "None":
                    text = "[]"
                else:
                    text = (
                        "<|message_model|><|content_text|>"
                        '[{"funder_name":"NSF","awards":[{"award_ids":["DMS-1"],'
                        '"funding_scheme":[],"award_title":[]}]}]'
                        "<|end_message|>"
                    )
                gens.append(
                    RawGeneration(
                        unique_idx=req.unique_idx,
                        raw_text=text,
                        error=None,
                        stop_reason="stop",
                        latency_ms=1.25,
                        prompt_tokens=req.prompt_token_count,
                        completion_tokens=14,
                    )
                )
            yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        return EngineMetricsSnapshot(
            backend_kind="offline",
            engine_version="mock-vllm",
            gpu_name="Mock H200",
            peak_gpu_memory_mb=12000.0,
            model_load_seconds=0.5,
        )


class _FakeGpuMonitor:
    def __init__(self, *, gpu_name: str = "NVIDIA H200", peak_mb: float = 51200.0) -> None:
        self.gpu_name = gpu_name
        self.peak_memory_mb = peak_mb

    def __enter__(self) -> _FakeGpuMonitor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _FakeHfApi:
    def __init__(self) -> None:
        self.create_repo_calls: list[dict[str, Any]] = []
        self.create_commit_calls: list[dict[str, Any]] = []

    def create_repo(self, **kwargs: Any) -> None:
        self.create_repo_calls.append(kwargs)

    def create_commit(self, **kwargs: Any) -> Any:
        self.create_commit_calls.append(kwargs)
        return types.SimpleNamespace(
            commit_url="https://huggingface.co/datasets/org/repo/commit/deadbeef"
        )


def _nullable_input_table() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("row_idx", pa.int64()),
            pa.field("nullable_note", pa.string()),
            pa.field("nullable_count", pa.int64()),
            pa.field("nullable_tags", pa.list_(pa.string())),
            pa.field("extracted_source", pa.string()),
            pa.field("predicted_statements", pa.list_(pa.string())),
        ]
    )
    rows = [
        {
            "arxiv_id": "2401.00001",
            "row_idx": 0,
            "nullable_note": None,
            "nullable_count": None,
            "nullable_tags": None,
            "extracted_source": None,
            "predicted_statements": ["Supported by NSF grant DMS-1."],
        },
        {
            "arxiv_id": "2401.00002",
            "row_idx": 0,
            "nullable_note": "empty row to filter",
            "nullable_count": 7,
            "nullable_tags": ["cs.CL"],
            "extracted_source": "tex",
            "predicted_statements": [],
        },
        {
            "arxiv_id": "2401.00003",
            "row_idx": 0,
            "nullable_note": "note-3",
            "nullable_count": 42,
            "nullable_tags": ["math.PR", "stat.ML"],
            "extracted_source": "pdf",
            "predicted_statements": ["Funded by NIH R01-123.", "Supported by DOE DE-SC001."],
        },
        {
            "arxiv_id": "2401.00004",
            "row_idx": 1,
            "nullable_note": "note-4",
            "nullable_count": 99,
            "nullable_tags": ["physics"],
            "extracted_source": "tex",
            "predicted_statements": ["Funded by ERC 99999."],
        },
        {
            "arxiv_id": "2401.00005",
            "row_idx": 0,
            "nullable_note": None,
            "nullable_count": 5,
            "nullable_tags": [],
            "extracted_source": "tex",
            "predicted_statements": ["Supported by NSFC 123456."],
        },
        {
            "arxiv_id": "2401.00006",
            "row_idx": 2,
            "nullable_note": "note-6",
            "nullable_count": None,
            "nullable_tags": ["cs.AI"],
            "extracted_source": "tex",
            "predicted_statements": ["Supported by DFG 777."],
        },
    ]
    return pa.Table.from_pylist(rows, schema=schema)


def _extract_benchmark_json(stdout: str) -> dict[str, Any]:
    start = funding_entity_parse_hf_job.BENCHMARK_JSON_START
    end = funding_entity_parse_hf_job.BENCHMARK_JSON_END
    assert start in stdout and end in stdout
    body = stdout.split(start, 1)[1].split(end, 1)[0].strip()
    assert "\n" not in body, "Benchmark summary JSON must be single-line"
    return json.loads(body)


def test_inkling_default_model_prefers_mounted_volume(tmp_path: Path):
    mounted = tmp_path / "inkling"
    assert funding_entity_parse_hf_job.default_model_path(mounted) == INKLING_MODEL_REPO
    mounted.mkdir()
    (mounted / "config.json").write_text("{}", encoding="utf-8")
    assert funding_entity_parse_hf_job.default_model_path(mounted) == str(mounted)


def test_inkling_cli_parsing_shard_and_eval_defaults():
    shard_args = funding_entity_parse_hf_job.parse_args(
        ["shard", "--input-path", "/datasets/arxiv_stmts/data/shard-00000.parquet"]
    )
    assert shard_args.command == "shard"
    assert shard_args.backend == "offline"
    assert shard_args.dspark_mtp is True
    assert shard_args.max_num_seqs == 1024
    assert shard_args.max_num_batched_tokens == 16384
    assert shard_args.enable_prefix_caching is True
    assert shard_args.text_field == "predicted_statements"
    assert shard_args.row_id_fields == "arxiv_id,row_idx"
    assert shard_args.push_to_hub is None
    assert shard_args.no_push is False
    assert shard_args.allow_public_cometadata is False
    assert shard_args.verify_crash_resume is False
    assert shard_args.spawn_server is False
    assert shard_args.port == 8000

    override_args = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--dataset",
            "org/ds",
            "--input-file",
            "data/shard-0.parquet",
            "--backend",
            "completions",
            "--spawn-server",
            "--port",
            "9001",
            "--no-dspark-mtp",
            "--no-enable-prefix-caching",
            "--max-num-seqs",
            "512",
            "--max-num-batched-tokens",
            "32768",
            "--verify-crash-resume",
        ]
    )
    assert override_args.backend == "completions"
    assert override_args.spawn_server is True
    assert override_args.port == 9001
    assert override_args.dspark_mtp is False
    assert override_args.enable_prefix_caching is False
    assert override_args.max_num_seqs == 512
    assert override_args.max_num_batched_tokens == 32768
    assert override_args.verify_crash_resume is True

    eval_args = funding_entity_parse_hf_job.parse_args(
        [
            "eval",
            "--eval-bundle",
            "/code/eval_bundle.tar.gz",
            "--baseline",
            "tinker_v5=/tmp/base1",
            "--baseline",
            "v4=/tmp/base2",
            "--no-dspark-mtp",
            "--backend",
            "chat",
            "--spawn-server",
            "--report-json",
            "/tmp/out.json",
        ]
    )
    assert eval_args.command == "eval"
    assert eval_args.eval_bundle == Path("/code/eval_bundle.tar.gz")
    assert eval_args.baseline == ["tinker_v5=/tmp/base1", "v4=/tmp/base2"]
    assert eval_args.dspark_mtp is False
    assert eval_args.backend == "chat"
    assert eval_args.spawn_server is True
    assert eval_args.report_json == Path("/tmp/out.json")


def test_hub_upload_safe_defaults_and_cometadata_refusal(tmp_path: Path):
    assert not (_HF_JOBS_DIR / "benchmark_hf_job.py").exists()

    # Safe None default produces no Hub upload spec.
    shard_default = funding_entity_parse_hf_job.parse_args(["shard", "--input-path", str(tmp_path / "in.parquet")])
    assert funding_entity_parse_hf_job._build_hub_upload_spec(shard_default, "r1") is None

    # --no-push suppresses upload even when --push-to-hub targets cometadata/*.
    shard_no_push = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(tmp_path / "in.parquet"),
            "--push-to-hub",
            "cometadata/arxiv-funding-entity-extractions",
            "--no-push",
        ]
    )
    assert funding_entity_parse_hf_job._build_hub_upload_spec(shard_no_push, "r1") is None

    # cometadata/* is refused without --allow-public-cometadata.
    shard_blocked = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(tmp_path / "in.parquet"),
            "--push-to-hub",
            "cometadata/arxiv-funding-entity-extractions",
        ]
    )
    with pytest.raises(PermissionError, match="cometadata/"):
        funding_entity_parse_hf_job.run_shard(shard_blocked)

    # Explicit opt-in passes guard and creates HubUploadSpec with allow_public_cometadata=True.
    shard_allowed = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(tmp_path / "in.parquet"),
            "--push-to-hub",
            "cometadata/internal-staging",
            "--allow-public-cometadata",
        ]
    )
    spec = funding_entity_parse_hf_job._build_hub_upload_spec(shard_allowed, "r1")
    assert spec is not None
    assert spec.allow_public_cometadata is True


def test_arrow_schema_preserved_on_nullable_first_row_and_empty_tables(tmp_path: Path):
    src_table = _nullable_input_table()
    src_path = tmp_path / "source.parquet"
    pq.write_table(src_table, src_path)

    # funding_entity_parse_hf_job staging preserves exact pa.Schema even when row 0 has None values.
    staged_path = tmp_path / "staged.parquet"
    staged_table, nonempty = funding_entity_parse_hf_job.stage_input_parquet(
        src_path,
        staged_path,
        text_field="predicted_statements",
        row_id_fields=["arxiv_id", "row_idx"],
    )
    assert nonempty == 5
    assert staged_table.num_rows == 5
    assert staged_table.schema.equals(src_table.schema)
    assert pq.read_table(staged_path).schema.equals(src_table.schema)

    # Empty staged slice still preserves exact input pa.Schema.
    empty_staged = tmp_path / "staged_empty.parquet"
    empty_tbl, _ = funding_entity_parse_hf_job.stage_input_parquet(
        src_path,
        empty_staged,
        text_field="predicted_statements",
        row_id_fields=["arxiv_id", "row_idx"],
        max_samples=0,
    )
    assert empty_tbl.num_rows == 0
    assert pq.read_table(empty_staged).schema.equals(src_table.schema)


def test_inkling_shard_verify_crash_resume_end_to_end(monkeypatch, tmp_path: Path, capsys):
    src_table = _nullable_input_table()
    src_path = tmp_path / "input.parquet"
    pq.write_table(src_table, src_path)

    monkeypatch.setattr(funding_entity_parse_hf_job, "probe_cuda", lambda **kw: ("NVIDIA H200", 1))
    monkeypatch.setattr(
        funding_entity_parse_hf_job,
        "GpuMemoryMonitor",
        lambda **kw: _FakeGpuMonitor(gpu_name="NVIDIA H200", peak_mb=51200.0),
    )

    backend = _FakeBackend()
    fake_api = _FakeHfApi()
    out_root = tmp_path / "runs"

    args = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(src_path),
            "--output-dir",
            str(out_root),
            "--run-name",
            "crash-test",
            "--verify-crash-resume",
            "--push-to-hub",
            "private-user/inkling-staging",
        ]
    )
    rc = funding_entity_parse_hf_job.run_shard(
        args,
        token_encoder=_FakeEncoder(),
        backend_override=backend,
        hub_api=fake_api,
    )
    assert rc == 0

    run_dir = out_root / "crash-test"
    pred_table = pq.read_table(run_dir / "predictions.parquet")
    assert pred_table.num_rows == 5
    assert pred_table.schema.equals(output_schema_with_extraction(src_table.schema))

    keys = list(
        zip(
            pred_table.column("arxiv_id").to_pylist(),
            pred_table.column("row_idx").to_pylist(),
        )
    )
    assert len(keys) == len(set(keys)) == 5

    # First pass processed 2 rows (3 statements), resume skipped 2 and processed remaining 3 (3 statements).
    assert backend.open_count == 2
    assert backend.close_count == 2
    assert len(backend.dispatched_statements) == 6

    summary = _extract_benchmark_json(capsys.readouterr().out)
    assert summary["command"] == "shard"
    assert summary["peak_gpu_memory_mb"] == pytest.approx(51200.0)
    assert summary["gpu_name"] == "NVIDIA H200"
    assert summary["hub_commit_url"].endswith("/deadbeef")
    cr = summary["crash_resume_verification"]
    assert cr["verified"] is True
    assert cr["first_half_rows"] == 2
    assert cr["resumed_rows_skipped"] == 2
    assert cr["resumed_rows_written"] == 3
    assert cr["final_total_rows"] == 5
    assert cr["duplicate_keys"] == 0
    assert cr["total_errors"] == 0

    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "run_config.json").is_file()
    assert len(fake_api.create_commit_calls) == 1


def test_inkling_shard_verify_crash_resume_fails_on_extraction_error(monkeypatch, tmp_path: Path):
    src_path = tmp_path / "input.parquet"
    pq.write_table(_nullable_input_table(), src_path)

    monkeypatch.setattr(funding_entity_parse_hf_job, "probe_cuda", lambda **kw: ("NVIDIA H200", 1))
    monkeypatch.setattr(funding_entity_parse_hf_job, "GpuMemoryMonitor", lambda **kw: _FakeGpuMonitor())

    bad_backend = _FakeBackend(inject_error_on="DFG 777")
    args = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(src_path),
            "--output-dir",
            str(tmp_path / "runs"),
            "--run-name",
            "crash-fail",
            "--verify-crash-resume",
        ]
    )
    with pytest.raises(RuntimeError, match="Crash-resume verification failed"):
        funding_entity_parse_hf_job.run_shard(
            args,
            token_encoder=_FakeEncoder(),
            backend_override=bad_backend,
        )


def _create_eval_bundle(tmp_path: Path, *, f5_funder: float, ci_hi: float) -> Path:
    bundle_src = tmp_path / "bundle_src"
    splits_dir = bundle_src / "splits"
    splits_dir.mkdir(parents=True)
    baseline_dir = bundle_src / "tinker_v5_eval"
    baseline_dir.mkdir(parents=True)

    for suite in V5_EVAL_SUITES:
        gold_path = splits_dir / suite.gold_filename
        if suite.kind == "extraction":
            rows = [
                {
                    "row_key": f"{suite.suite_name}/1",
                    "funding_statement": "Supported by NSF grant DMS-1.",
                    "funders": [],
                    "statement_language": "en",
                    "source": "legacy_preprint",
                }
            ]
        else:
            rows = [
                {
                    "id": "own-1",
                    "cohort": "shared",
                    "stratum": "multi",
                    "funding_statement": "Supported by NSF grant DMS-1.",
                    "focal_award_id": "DMS-1",
                    "owners": ["NSF"],
                },
                {
                    "id": "own-null",
                    "cohort": "single_owner",
                    "stratum": "source_only",
                    "funding_statement": None,
                    "focal_award_id": "DMS-1",
                    "owners": ["NSF"],
                },
            ]
        gold_path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )
        base_pred_path = baseline_dir / suite.suite_name / "predictions.jsonl"
        base_pred_path.parent.mkdir(parents=True, exist_ok=True)
        base_pred_path.write_text("{}\n", encoding="utf-8")

    eval_script = bundle_src / "inkling-2-mini-free" / "evaluate.py"
    eval_script.parent.mkdir(parents=True)
    eval_script.write_text(
        textwrap.dedent(
            f"""
            import argparse, json
            from pathlib import Path

            p = argparse.ArgumentParser()
            p.add_argument("--eval-dir", type=Path, required=True)
            p.add_argument("--splits-dir", type=Path, required=True)
            p.add_argument("--baseline", action="append", default=[])
            p.add_argument("--output", type=Path, required=True)
            args = p.parse_args()

            suites = {{}}
            for name in (
                "degraded/test",
                "with_context/test",
                "bare/test",
                "bare/arxiv_test",
                "degraded_openalex/test",
            ):
                suites[name] = {{
                    "output_quality": {{"examples": 1, "schema_valid_arrays": 1}},
                    "modes": {{"balanced": {{"funder": {{"f1": {f5_funder}}}, "award_id": {{"f1": 0.890}}}}}},
                    "paired_comparisons": {{
                        "tinker_v5": {{
                            "f1_delta_ci95": {{
                                "balanced": {{"funder": [-0.005, {ci_hi}], "award_id": [-0.004, {ci_hi}]}}
                            }}
                        }}
                    }},
                }}
            for name in (
                "topup_multilingual/bare_test",
                "topup_multilingual/with_context_test",
                "topup_multilingual/degraded_test",
            ):
                suites[name] = {{
                    "output_quality": {{"examples": 1, "schema_valid_arrays": 1}},
                    "modes": {{"unicode_balanced": {{"funder": {{"f1": 0.925}}, "award_id": {{"f1": 0.885}}}}}},
                    "paired_comparisons": {{
                        "tinker_v5": {{
                            "f1_delta_ci95": {{
                                "unicode_balanced": {{"funder": [-0.005, {ci_hi}], "award_id": [-0.004, {ci_hi}]}}
                            }}
                        }}
                    }},
                }}
            ownership = {{
                "output_quality": {{"examples": 2, "schema_valid_arrays": 2}},
                "metrics": {{"all": {{"exact_owner_set_rate": 0.91, "f1": 0.94}}}},
                "paired_comparisons": {{
                    "tinker_v5": {{
                        "delta_ci95": {{
                            "all": {{
                                "exact_owner_set_rate_ci95": [-0.01, {ci_hi}],
                                "link_f1_ci95": [-0.01, {ci_hi}],
                            }}
                        }}
                    }}
                }},
            }}
            args.output.write_text(json.dumps({{"suites": suites, "award_ownership": ownership}}), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )

    archive_path = tmp_path / "eval_bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for child in bundle_src.iterdir():
            tar.add(child, arcname=child.name)
    return archive_path


def test_inkling_eval_bundle_pass_and_gate_failure_json_output(monkeypatch, tmp_path: Path, capsys):
    monkeypatch.setattr(funding_entity_parse_hf_job, "probe_cuda", lambda **kw: ("NVIDIA H200", 1))
    monkeypatch.setattr(
        funding_entity_parse_hf_job,
        "GpuMemoryMonitor",
        lambda **kw: _FakeGpuMonitor(gpu_name="NVIDIA H200", peak_mb=61440.0),
    )

    pass_bundle = _create_eval_bundle(tmp_path / "pass_case", f5_funder=0.915, ci_hi=0.01)
    pass_args = funding_entity_parse_hf_job.parse_args(
        [
            "eval",
            "--eval-bundle",
            str(pass_bundle),
            "--bundle-extract-dir",
            str(tmp_path / "unpacked_pass"),
            "--eval-dir",
            str(tmp_path / "eval_out_pass"),
            "--report-json",
            str(tmp_path / "eval_out_pass" / "report.json"),
        ]
    )
    rc_pass = funding_entity_parse_hf_job.run_eval(
        pass_args,
        token_encoder=_FakeEncoder(),
        backend_override=_FakeBackend(),
    )
    assert rc_pass == 0
    payload = _extract_benchmark_json(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["exit_code"] == 0
    assert payload["peak_gpu_memory_mb"] == pytest.approx(61440.0)
    assert payload["statements_per_sec"] > 0
    assert payload["unique_prompts_per_sec"] > 0
    assert payload["completion_tokens_per_sec"] > 0
    assert payload["wall_seconds"] > 0
    assert "bare/test" in payload["bootstrap_cis"]["suites"]
    assert "tinker_v5" in payload["bootstrap_cis"]["award_ownership"]

    fail_bundle = _create_eval_bundle(tmp_path / "fail_case", f5_funder=0.870, ci_hi=-0.01)
    fail_args = funding_entity_parse_hf_job.parse_args(
        [
            "eval",
            "--eval-bundle",
            str(fail_bundle),
            "--bundle-extract-dir",
            str(tmp_path / "unpacked_fail"),
            "--eval-dir",
            str(tmp_path / "eval_out_fail"),
        ]
    )
    rc_fail = funding_entity_parse_hf_job.run_eval(
        fail_args,
        token_encoder=_FakeEncoder(),
        backend_override=_FakeBackend(),
    )
    assert rc_fail == 4
    fail_payload = _extract_benchmark_json(capsys.readouterr().out)
    assert fail_payload["passed"] is False
    assert fail_payload["exit_code"] == 4
    assert len(fail_payload["failures"]) >= 1


def test_inkling_shard_spawn_server_no_dspark_mtp_and_atomic_hub_upload(
    monkeypatch, tmp_path: Path, capsys
):
    src_path = tmp_path / "input.parquet"
    pq.write_table(_nullable_input_table(), src_path)

    captured: dict[str, Any] = {}

    class _FakeManagedServer:
        def __init__(self, cfg: Any, *, log_path: Path, ready_timeout_seconds: float) -> None:
            captured["serve_cfg"] = cfg
            captured["log_path"] = log_path
            self.base_url = f"http://127.0.0.1:{cfg.port}"

        def __enter__(self) -> _FakeManagedServer:
            captured["entered"] = True
            captured["log_path"].write_text("ready\n", encoding="utf-8")
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            captured["exited"] = True

    monkeypatch.setattr(funding_entity_parse_hf_job, "probe_cuda", lambda **kw: ("NVIDIA H200", 1))
    monkeypatch.setattr(funding_entity_parse_hf_job, "GpuMemoryMonitor", lambda **kw: _FakeGpuMonitor())
    monkeypatch.setattr(funding_entity_parse_hf_job, "ManagedVllmServer", _FakeManagedServer)

    fake_api = _FakeHfApi()
    args = funding_entity_parse_hf_job.parse_args(
        [
            "shard",
            "--input-path",
            str(src_path),
            "--backend",
            "completions",
            "--spawn-server",
            "--port",
            "9123",
            "--no-dspark-mtp",
            "--max-num-seqs",
            "512",
            "--output-dir",
            str(tmp_path / "out"),
            "--run-name",
            "online-comp",
            "--push-to-hub",
            "private-user/inkling-staging",
        ]
    )
    rc = funding_entity_parse_hf_job.run_shard(
        args,
        token_encoder=_FakeEncoder(),
        backend_override=_FakeBackend(),
        hub_api=fake_api,
    )
    assert rc == 0
    assert captured["entered"] is True
    assert captured["exited"] is True
    assert captured["serve_cfg"].port == 9123
    assert captured["serve_cfg"].max_num_seqs == 512
    assert captured["serve_cfg"].speculative_config is None
    assert not hasattr(captured["serve_cfg"], "lora_repo")

    assert len(fake_api.create_repo_calls) == 1
    assert fake_api.create_repo_calls[0]["private"] is True
    assert len(fake_api.create_commit_calls) == 1
    ops = fake_api.create_commit_calls[0]["operations"]
    uploaded_paths = sorted(op["path_in_repo"] if isinstance(op, dict) else op.path_in_repo for op in ops)
    assert uploaded_paths == [
        "runs/online-comp/metrics.json",
        "runs/online-comp/predictions.parquet",
        "runs/online-comp/run_config.json",
        "runs/online-comp/serve.log",
    ]

    summary = _extract_benchmark_json(capsys.readouterr().out)
    assert summary["backend"] == "completions"
    assert summary["rows_written"] == 5
    assert summary["inference_wall_seconds"] > 0


def test_inkling_combine_crash_resume_telemetry_sums_inference_wall():
    from funding_entity_parser.run_driver import RunTelemetry

    em = EngineMetricsSnapshot("offline", "v1", "H200", 50000.0, 20.0, selected_sm90_patch_digest="abc123")
    t1 = RunTelemetry(
        rows_seen=5,
        rows_skipped_resume=0,
        rows_written=5,
        total_statements=10,
        unique_statements=8,
        cache_hits=0,
        within_window_dedup_hits=2,
        rejected_too_long=0,
        parse_ok=10,
        nonempty_funders=9,
        error_counts={},
        total_prompt_tokens=1000,
        total_completion_tokens=500,
        wall_seconds=30.0,
        rows_per_sec=5 / 30.0,
        statements_per_sec=10 / 30.0,
        prompt_tokens_per_sec=1000 / 30.0,
        completion_tokens_per_sec=500 / 30.0,
        engine_metrics=em,
        inference_wall_seconds=4.5,
    )
    t2 = RunTelemetry(
        rows_seen=10,
        rows_skipped_resume=5,
        rows_written=5,
        total_statements=12,
        unique_statements=10,
        cache_hits=1,
        within_window_dedup_hits=1,
        rejected_too_long=0,
        parse_ok=12,
        nonempty_funders=11,
        error_counts={},
        total_prompt_tokens=1200,
        total_completion_tokens=600,
        wall_seconds=28.0,
        rows_per_sec=5 / 28.0,
        statements_per_sec=12 / 28.0,
        prompt_tokens_per_sec=1200 / 28.0,
        completion_tokens_per_sec=600 / 28.0,
        engine_metrics=em,
        inference_wall_seconds=5.5,
    )
    combined = funding_entity_parse_hf_job._combine_crash_resume_telemetry(t1, t2)
    assert combined.inference_wall_seconds == pytest.approx(10.0)
    assert combined.engine_metrics.selected_sm90_patch_digest == "abc123"
    assert funding_entity_parse_hf_job._build_engine_spec(
        funding_entity_parse_hf_job.parse_args(["shard", "--input-path", "/tmp/x.parquet"]),
        funding_entity_parse_hf_job.get_profile("inkling-2-mini"),
    ).cudagraph_v2 is not None
    assert funding_entity_parse_hf_job._build_engine_spec(
        funding_entity_parse_hf_job.parse_args(["shard", "--input-path", "/tmp/x.parquet"]),
        funding_entity_parse_hf_job.get_profile("inkling-2-mini"),
    ).gpu_replicas == 1

    shard_dp2 = funding_entity_parse_hf_job.parse_args(
        ["shard", "--input-path", "/tmp/x.parquet", "--gpu-replicas", "2"]
    )
    assert shard_dp2.gpu_replicas == 2
    assert (
        funding_entity_parse_hf_job._build_engine_spec(
            shard_dp2, funding_entity_parse_hf_job.get_profile("inkling-2-mini")
        ).gpu_replicas
        == 2
    )

    eval_dp2 = funding_entity_parse_hf_job.parse_args(
        ["eval", "--splits-dir", "/tmp/splits", "--gpu-replicas", "2"]
    )
    assert eval_dp2.gpu_replicas == 2
    assert (
        funding_entity_parse_hf_job._build_engine_spec(
            eval_dp2, funding_entity_parse_hf_job.get_profile("inkling-2-mini")
        ).gpu_replicas
        == 2
    )
    assert funding_entity_parse_hf_job._build_engine_spec(
        funding_entity_parse_hf_job.parse_args(["shard", "--input-path", "/tmp/x.parquet"]),
        funding_entity_parse_hf_job.get_profile("inkling-2-mini"),
    ).sm90_patches == funding_entity_parse_hf_job.Sm90PatchSpec.sm90_verified_default()


def test_hf_job_subprocess_self_import_and_sys_path_bootstrap():
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(_HF_JOBS_DIR)!r}); "
                "import funding_entity_parse_hf_job as m; "
                "from funding_entity_parser.profiles import CudagraphV2Spec, DSparkMtpSpec, LoopGuardSpec, VllmEngineSpec, get_profile; "
                "from funding_entity_parser.sm90.spec import Sm90PatchSpec; "
                "from funding_entity_parser.run_driver import RunConfig, execute_parquet_pipeline; "
                "assert get_profile('inkling-2-mini').name == 'inkling-2-mini'; "
                "assert callable(m.main)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0



