import httpx
import pyarrow.parquet as pq
import pytest
import respx

from funding_entity_extractor.run_driver import RunConfig, run_extraction
from tests.fixtures.make_sample_parquet import sample_input_table


@pytest.fixture
def input_parquet(tmp_path):
    path = tmp_path / "in.parquet"
    pq.write_table(sample_input_table(), path)
    return path


def _ok_payload(funder_name: str = "NSF"):
    return {
        "choices": [
            {
                "message": {
                    "content": f'[{{"funder_name": "{funder_name}", "awards": []}}]',
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_run_config_defaults_to_inkling_offline():
    cfg = RunConfig(input="in.parquet", output="out.parquet")
    assert cfg.profile == "inkling-2-mini"
    assert cfg.served_name == "inkling-2-mini"
    assert cfg.backend == "offline"
    assert cfg.request_timeout == 300.0

    prof_cfg = RunConfig.for_profile(input="in.parquet", output="out.parquet")
    assert prof_cfg.profile == "inkling-2-mini"
    assert prof_cfg.served_name == "inkling-2-mini"
    assert prof_cfg.backend == "offline"
    assert prof_cfg.request_timeout == 300.0


def test_run_extraction_filters_empty_rows_and_writes_extractions(input_parquet, tmp_path):
    out = tmp_path / "out.parquet"
    cfg = RunConfig(
        input=str(input_parquet),
        output=str(out),
        text_field="predicted_statements",
        row_id_fields=["arxiv_id", "row_idx"],
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        backend="chat",
        concurrency=4,
        write_batch_size=2,
        request_timeout=10.0,
        max_retries=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=64,
        no_resume=False,
        log_every=1,
    )

    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/chat/completions").mock(return_value=httpx.Response(200, json=_ok_payload()))
        rc = run_extraction(cfg)

    assert rc == 0
    table = pq.read_table(out)
    # 5 input rows; 2 are empty -> 3 in output
    assert table.num_rows == 3

    arxiv_ids = table.column("arxiv_id").to_pylist()
    assert set(arxiv_ids) == {"paper-A", "paper-C", "paper-E"}

    # paper-C has 2 statements -> all extraction columns are length-2 lists
    paper_c_idx = arxiv_ids.index("paper-C")
    extracted = table.column("extracted_funders").to_pylist()[paper_c_idx]
    raws = table.column("extraction_raw").to_pylist()[paper_c_idx]
    errors = table.column("extraction_error").to_pylist()[paper_c_idx]
    latencies = table.column("extraction_latency_ms").to_pylist()[paper_c_idx]
    prompt_tokens = table.column("extraction_prompt_tokens").to_pylist()[paper_c_idx]
    completion_tokens = table.column("extraction_completion_tokens").to_pylist()[paper_c_idx]
    assert len(extracted) == 2
    assert len(raws) == 2
    assert len(errors) == 2
    assert len(latencies) == 2
    assert len(prompt_tokens) == 2
    assert len(completion_tokens) == 2
    assert errors == [None, None]
    assert all(e[0]["funder_name"] == "NSF" for e in extracted)
    # _ok_payload sets usage.prompt_tokens=10, completion_tokens=5
    assert prompt_tokens == [10, 10]
    assert completion_tokens == [5, 5]


def test_run_extraction_resumes_skipping_already_done_rows(input_parquet, tmp_path):
    out = tmp_path / "out.parquet"
    cfg = RunConfig(
        input=str(input_parquet),
        output=str(out),
        text_field="predicted_statements",
        row_id_fields=["arxiv_id", "row_idx"],
        vllm_url="http://vllm.test",
        served_name="inkling-2-mini",
        backend="chat",
        concurrency=4,
        write_batch_size=2,
        request_timeout=10.0,
        max_retries=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=64,
        no_resume=False,
        log_every=1,
    )

    with respx.mock(base_url="http://vllm.test") as mock:
        route = mock.post("/v1/chat/completions").mock(return_value=httpx.Response(200, json=_ok_payload()))
        rc1 = run_extraction(cfg)
        first_call_count = route.call_count
    assert rc1 == 0
    assert first_call_count == 4  # paper-A:1 + paper-C:2 + paper-E:1

    with respx.mock(base_url="http://vllm.test", assert_all_called=False) as mock:
        route = mock.post("/v1/chat/completions").mock(return_value=httpx.Response(200, json=_ok_payload()))
        rc2 = run_extraction(cfg)
    assert rc2 == 0
    assert route.call_count == 0, "resume should have skipped all rows"


def test_run_extraction_error_codes_and_zero_unseen_skips_backend_open(input_parquet, tmp_path):
    import json
    from funding_entity_extractor.run_driver import execute_parquet_pipeline

    missing_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(tmp_path / "missing.parquet"),
        output=str(tmp_path / "out.parquet"),
    )
    assert run_extraction(missing_cfg) == 2

    out = tmp_path / "out.parquet"
    metrics_path = tmp_path / "metrics.json"
    cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(input_parquet),
        output=str(out),
        backend="chat",
        vllm_url="http://vllm.test",
        concurrency=4,
        max_retries=1,
        max_tokens=64,
        metrics_json_path=str(metrics_path),
    )
    with respx.mock(base_url="http://vllm.test") as mock:
        mock.post("/v1/chat/completions").mock(return_value=httpx.Response(200, json=_ok_payload()))
        tel1 = execute_parquet_pipeline(cfg)

    assert tel1.rows_seen == 3
    assert tel1.rows_written == 3
    assert tel1.parse_ok == 4
    assert metrics_path.is_file()
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["rows_written"] == 3

    # --no-resume refuses to overwrite existing output with exit code 2.
    no_resume_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(input_parquet),
        output=str(out),
        backend="chat",
        no_resume=True,
    )
    assert run_extraction(no_resume_cfg) == 2

    # When 0 unseen rows remain, backend.open() must NEVER be called.
    class _PoisonBackend:
        def open(self):
            raise AssertionError("backend.open() must not run when 0 unseen rows remain")

        def close(self):
            raise AssertionError("backend.close() must not run when 0 unseen rows remain")

        def generate_windows(self, windows):
            raise AssertionError("generate_windows() must not run when 0 unseen rows remain")

        def metrics_snapshot(self):
            raise AssertionError("metrics_snapshot() must not run")

    tel2 = execute_parquet_pipeline(cfg, backend_override=_PoisonBackend())
    assert tel2.rows_seen == 3
    assert tel2.rows_skipped_resume == 3
    assert tel2.rows_written == 0


def test_execute_parquet_pipeline_scalar_string_column(tmp_path):
    import pyarrow as pa
    from funding_entity_extractor.run_driver import execute_parquet_pipeline

    in_path = tmp_path / "scalar.parquet"
    out_path = tmp_path / "scalar_out.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["p1", "p2", "p3"],
                "row_idx": [0, 1, 2],
                "funding_statement": ["Funded by NSF DMS-1.", "", "Supported by NIH."],
            }
        ),
        in_path,
    )

    cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(out_path),
        text_field="funding_statement",
        backend="chat",
        vllm_url="http://vllm.test",
        concurrency=2,
        max_retries=1,
        max_tokens=64,
    )
    with respx.mock(base_url="http://vllm.test") as mock:
        route = mock.post("/v1/chat/completions").mock(return_value=httpx.Response(200, json=_ok_payload()))
        tel = execute_parquet_pipeline(cfg)

    assert tel.rows_written == 2
    assert route.call_count == 2
    out_tbl = pq.read_table(out_path)
    assert out_tbl.num_rows == 2
    assert out_tbl.column("arxiv_id").to_pylist() == ["p1", "p3"]
    assert all(len(row) == 1 for row in out_tbl.column("extracted_funders").to_pylist())
