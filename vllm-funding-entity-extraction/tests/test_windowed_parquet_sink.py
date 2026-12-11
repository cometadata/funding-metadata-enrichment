import os
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from funding_entity_extractor.models import RawGeneration
from funding_entity_extractor.parquet_io import (
    WindowedParquetSink,
    already_processed_keys,
    discover_resume_state,
    iter_input_rows,
    parts_dir_for,
)
from funding_entity_extractor.planner import WindowLimits, WindowPlanner, finalize_window_outputs
from funding_entity_extractor.profiles import TokenBudget
from funding_entity_extractor.schema import (
    SchemaValidationError,
    TextFieldMode,
    inspect_input_schema,
    output_schema_with_extraction,
)
from funding_entity_extractor.tokenization import InklingPromptEncoder


class _CharBpe:
    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [[10 + (ord(ch) % 100) for ch in text] for text in texts]


def _list_input_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("row_idx", pa.int64()),
            pa.field("predicted_statements", pa.list_(pa.string())),
        ]
    )


def _make_out_row(arxiv_id: str, row_idx: int, funder: str = "NSF") -> dict:
    return {
        "arxiv_id": arxiv_id,
        "row_idx": row_idx,
        "predicted_statements": [f"Funded by {funder}."],
        "extracted_funders": [
            [{"funder_name": funder, "awards": [{"award_ids": ["G-1"], "funding_scheme": [], "award_title": []}]}]
        ],
        "extraction_raw": [f'[{{"funder_name": "{funder}", "awards": [{{"award_ids": ["G-1"], "funding_scheme": [], "award_title": []}}]}}]'],
        "extraction_error": [None],
        "extraction_latency_ms": [12.5],
        "extraction_prompt_tokens": [150],
        "extraction_completion_tokens": [20],
    }


def test_schema_validation_rejects_duplicates_and_detects_scalar_vs_list(tmp_path):
    dup_schema = output_schema_with_extraction(_list_input_schema())
    with pytest.raises(SchemaValidationError, match="already contains extraction column"):
        output_schema_with_extraction(dup_schema)
    with pytest.raises(ValueError):
        output_schema_with_extraction(dup_schema)

    list_path = tmp_path / "list_in.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["a1"],
                "row_idx": [0],
                "predicted_statements": [["NSF DMS-1"]],
            },
            schema=_list_input_schema(),
        ),
        list_path,
    )
    info = inspect_input_schema(
        list_path,
        text_field="predicted_statements",
        row_id_fields=["arxiv_id", "row_idx"],
    )
    assert info.text_field_mode is TextFieldMode.LIST_OF_STRINGS
    assert info.row_id_fields == ("arxiv_id", "row_idx")
    assert len(info.output_schema) == len(info.input_schema) + 6

    scalar_path = tmp_path / "scalar_in.parquet"
    pq.write_table(
        pa.table(
            {
                "doc_id": ["d1", "d2"],
                "funding_statement": pa.array(["Funded by NIH 12345.", ""], type=pa.string()),
            }
        ),
        scalar_path,
    )
    scalar_info = inspect_input_schema(
        scalar_path,
        text_field="funding_statement",
        row_id_fields=["doc_id"],
    )
    assert scalar_info.text_field_mode is TextFieldMode.SCALAR_STRING

    bad_path = tmp_path / "bad_type.parquet"
    pq.write_table(pa.table({"doc_id": ["d1"], "funding_statement": [123]}), bad_path)
    with pytest.raises(SchemaValidationError, match="Unsupported Arrow type"):
        inspect_input_schema(bad_path, text_field="funding_statement", row_id_fields=["doc_id"])

    with pytest.raises(SchemaValidationError, match="missing row_id_fields"):
        inspect_input_schema(scalar_path, text_field="funding_statement", row_id_fields=["nope"])

    with pytest.raises(SchemaValidationError, match="at least one column"):
        inspect_input_schema(scalar_path, text_field="funding_statement", row_id_fields=[])


def test_single_part_finalize_uses_o1_rename_and_zero_part_resume_is_noop(tmp_path):
    out_path = tmp_path / "single.parquet"
    out_schema = output_schema_with_extraction(_list_input_schema())
    sink = WindowedParquetSink(out_path, schema=out_schema)

    part0 = sink.commit_window(0, [_make_out_row("A", 0), _make_out_row("B", 1)])
    assert part0 is not None and part0.exists()
    part_inode = os.stat(part0).st_ino

    final = sink.finalize()
    assert final == out_path
    assert os.stat(out_path).st_ino == part_inode
    assert not sink.parts_dir.exists()

    mtime_ns = os.stat(out_path).st_mtime_ns
    sink2 = WindowedParquetSink(out_path, schema=out_schema)
    assert sink2.finalize() == out_path
    assert os.stat(out_path).st_ino == part_inode
    assert os.stat(out_path).st_mtime_ns == mtime_ns


def test_sigkill_orphan_tmp_recovery_and_multi_window_resume(tmp_path):
    out_path = tmp_path / "shard.extracted.parquet"
    out_schema = output_schema_with_extraction(_list_input_schema())
    sink1 = WindowedParquetSink(out_path, schema=out_schema, row_group_size=1)

    sink1.commit_window(0, [_make_out_row("P0", 0), _make_out_row("P1", 1)])
    sink1.commit_window(1, [_make_out_row("P2", 2)])

    orphan_part_tmp = sink1.parts_dir / "part-000002.parquet.tmp"
    orphan_part_tmp.write_bytes(b"PAR1truncated_garbage")
    orphan_compact_tmp = out_path.with_name(out_path.name + ".compact.tmp")
    orphan_compact_tmp.write_bytes(b"corrupt_compact")

    assert already_processed_keys(out_path, key_fields=["arxiv_id", "row_idx"]) == {
        ("P0", 0),
        ("P1", 1),
        ("P2", 2),
    }

    resume = discover_resume_state(out_path, key_fields=["arxiv_id", "row_idx"])
    assert not orphan_part_tmp.exists()
    assert not orphan_compact_tmp.exists()
    assert resume.output_exists is False
    assert resume.next_part_seq == 2
    assert len(resume.existing_parts) == 2
    assert resume.completed_keys == frozenset({("P0", 0), ("P1", 1), ("P2", 2)})

    sink2 = WindowedParquetSink(
        out_path,
        schema=out_schema,
        start_part_seq=resume.next_part_seq,
        row_group_size=1,
    )
    sink2.commit_window(resume.next_part_seq, [_make_out_row("P3", 3), _make_out_row("P4", 4)])
    sink2.finalize()

    assert not parts_dir_for(out_path).exists()
    pf = pq.ParquetFile(out_path)
    assert pf.num_row_groups == 5
    table = pq.read_table(out_path)
    assert table.column("arxiv_id").to_pylist() == ["P0", "P1", "P2", "P3", "P4"]

    resume2 = discover_resume_state(out_path, key_fields=["arxiv_id", "row_idx"])
    assert resume2.output_exists is True
    assert resume2.next_part_seq == 3
    assert len(resume2.completed_keys) == 5

    sink3 = WindowedParquetSink(out_path, schema=out_schema, start_part_seq=resume2.next_part_seq)
    sink3.commit_window(resume2.next_part_seq, [_make_out_row("P5", 5)])
    sink3.finalize()

    table_final = pq.read_table(out_path)
    assert table_final.column("arxiv_id").to_pylist() == ["P0", "P1", "P2", "P3", "P4", "P5"]
    assert pq.ParquetFile(out_path).num_row_groups == 6


def test_discover_resume_state_raises_clearly_on_corrupt_output(tmp_path):
    bad_out = tmp_path / "corrupt.parquet"
    bad_out.write_bytes(b"not a valid parquet footer")
    with pytest.raises(pa.ArrowInvalid, match="Corrupt or truncated Parquet file"):
        discover_resume_state(bad_out, key_fields=["arxiv_id", "row_idx"])


def test_end_to_end_scalar_string_and_numeric_award_ids_coercion(tmp_path):
    in_path = tmp_path / "scalar_input.parquet"
    out_path = tmp_path / "scalar_output.parquet"

    in_table = pa.table(
        {
            "doc_id": ["doc-0", "doc-1", "doc-2"],
            "funding_statement": pa.array(
                ["Grant 12345 from NSF.", "", "Grant 67890 from NIH."],
                type=pa.string(),
            ),
        }
    )
    pq.write_table(in_table, in_path)

    info = inspect_input_schema(
        in_path,
        text_field="funding_statement",
        row_id_fields=["doc_id"],
    )
    assert info.text_field_mode is TextFieldMode.SCALAR_STRING

    encoder = InklingPromptEncoder(_CharBpe(), verify_prefix=False)
    planner = WindowPlanner(
        budget=TokenBudget(max_model_len=2048, max_output_tokens=256, min_output_reserve=64),
        limits=WindowLimits(max_rows=1),
        token_encoder=encoder,
    )
    sink = WindowedParquetSink(out_path, schema=info.output_schema)

    rows_iter = iter_input_rows(in_path, text_field="funding_statement")
    for planned in planner.plan_rows(
        rows_iter,
        text_field="funding_statement",
        mode=info.text_field_mode,
    ):
        assert len(planned.batch.requests) == 1
        req = planned.batch.requests[0]
        raw_json = (
            '[{"funder_name": 1001, "awards": '
            '[{"award_ids": [12345, 67.5, null], "funding_scheme": [2026], "award_title": [null, "Title"]}]}]'
        )
        gens = [
            RawGeneration(
                unique_idx=req.unique_idx,
                raw_text=raw_json,
                error=None,
                stop_reason="stop",
                latency_ms=8.0,
                prompt_tokens=req.prompt_token_count,
                completion_tokens=24,
            )
        ]
        out_rows, _ = finalize_window_outputs(
            planned,
            gens,
            strip_inkling_envelope=True,
        )
        sink.commit_window(planned.window_seq, out_rows)

    sink.finalize()

    result = pq.read_table(out_path)
    assert result.column("doc_id").to_pylist() == ["doc-0", "doc-2"]
    assert result.column("funding_statement").to_pylist() == [
        "Grant 12345 from NSF.",
        "Grant 67890 from NIH.",
    ]
    extracted = result.column("extracted_funders").to_pylist()
    assert len(extracted) == 2
    assert extracted[0] == [
        [
            {
                "funder_name": "1001",
                "awards": [
                    {
                        "award_ids": ["12345", "67.5"],
                        "funding_scheme": ["2026"],
                        "award_title": ["Title"],
                    }
                ],
            }
        ]
    ]
    assert result.column("extraction_error").to_pylist() == [[None], [None]]


def test_finalize_zero_rows_creates_valid_empty_parquet(tmp_path):
    out_path = tmp_path / "empty.parquet"
    out_schema = output_schema_with_extraction(_list_input_schema())
    sink = WindowedParquetSink(out_path, schema=out_schema)
    assert sink.commit_window(0, []) is None
    sink.finalize()

    table = pq.read_table(out_path)
    assert table.num_rows == 0
    assert table.schema == out_schema
