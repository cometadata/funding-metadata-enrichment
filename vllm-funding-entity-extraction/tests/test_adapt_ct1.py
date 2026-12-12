from __future__ import annotations

import gzip
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tarfile
import types
from typing import Any, Iterable, Iterator, Sequence

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from adapt_ct1.finetune_dspark_mtp import (
    DSparkDraftSpec,
    _read_target_passes_and_topk_from_config,
    build_draft_blocks_for_sequence,
    expected_mtp_tensor_shapes,
    select_faster_mtp,
    visible_context_range,
)
from adapt_ct1.generate_teacher_ct1 import (
    _degrade_with_v5_variants,
    _load_make_variants_degrader,
    _load_multilingual_mix_candidates,
    _load_reconstructed_assignment_candidates,
    _load_topup_harvest_candidates,
    build_teacher_ct1_records,
    canonicalize_gold_funders_to_ct1,
    curate_disjoint_pool,
    encode_and_verify_ct1_bijection,
    extract_statement_from_record,
    run_v5_teacher_labeling,
    unwrap_user_template,
)
from adapt_ct1.leakage_guard import (
    LeakageGuard,
    extract_paper_keys,
    iter_jsonl,
    normalize_statement,
    statement_sha256,
)
from adapt_ct1 import run_ct1_pipeline_h200
from adapt_ct1.run_ct1_pipeline_h200 import (
    SMOKE_EVAL_SUITE_NAMES,
    benchmark_prod_1000,
    build_parser as build_pipeline_parser,
    run_pipeline,
    select_smoke_eval_suites,
    unpack_eval_bundle_safely,
)
from adapt_ct1.train_and_export_ct1 import (
    ATTENTION_TARGETS,
    CT1_EXPORT_META_FILENAME,
    DIRECT_VLLM_OVERRIDES_FILENAME,
    INKLING_CT1_STATIC_PREFIX_62,
    INKLING_CT1_STATIC_PREFIX_64,
    INKLING_END_MESSAGE_ID,
    INKLING_PAD_TOKEN_ID,
    _bf16_u16_to_f32,
    _f32_to_bf16_u16,
    blend_ct1_lora_adapters,
    build_homogeneous_dtype_adamw_param_groups,
    build_lora_vllm_delta_map,
    collate_ct1_batch,
    configure_hf_config_for_ct1_distill,
    create_adamw_optimizer,
    decode_mxfp8,
    encode_ct1_training_examples,
    encode_mxfp8,
    encode_prompts_for_template,
    install_fast_causal_conv1d_patch,
    match_direct_vllm_key,
    merge_ct1_lora_into_vllm_checkpoint,
    parse_peft_lora_key_to_vllm,
    read_model_prompt_template,
    read_safetensors_raw,
    resolve_gradient_checkpointing_mode,
    write_safetensors_raw,
)
from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_extractor.codecs import CompactTupleV1Codec, detect_model_wire_codec
from funding_entity_extractor.models import ParsedStatement, RawGeneration
from funding_entity_extractor.planner import WindowBatch
from funding_entity_extractor.profiles import AssistantPrefillMode
from funding_entity_extractor.tokenization import (
    INKLING_STATIC_PREFIX_135,
    INKLING_STATIC_PREFIX_137,
    INKLING_SUFFIX_DIRECT_TEXT,
    InklingPromptEncoder,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pack_bf16_matrix(matrix: Sequence[Sequence[float]]) -> bytes:
    flat = [_f32_to_bf16_u16(val) for row in matrix for val in row]
    return struct.pack(f"<{len(flat)}H", *flat)


def _unpack_bf16_matrix(raw: bytes, rows: int, cols: int) -> list[list[float]]:
    u16s = struct.unpack(f"<{rows * cols}H", raw)
    vals = [_bf16_u16_to_f32(v) for v in u16s]
    return [vals[r * cols : (r + 1) * cols] for r in range(rows)]


def _pack_f32_matrix(matrix: Sequence[Sequence[float]]) -> bytes:
    flat = [float(val) for row in matrix for val in row]
    return struct.pack(f"<{len(flat)}f", *flat)


def _make_eval_bundle_tar(tmp_path: Path, splits_payloads: dict[str, list[dict[str, Any]]]) -> Path:
    bundle_path = tmp_path / "eval_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        for rel_name, records in splits_payloads.items():
            lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
            raw_bytes = lines.encode("utf-8")
            if rel_name.endswith(".gz"):
                raw_bytes = gzip.compress(raw_bytes)
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(raw_bytes)
            tf.addfile(info, io.BytesIO(raw_bytes))
    return bundle_path


def _write_arxiv_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    schema = pa.schema(
        [
            pa.field("arxiv_id", pa.string()),
            pa.field("doc_id", pa.string()),
            pa.field("predicted_statements", pa.list_(pa.string())),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)


class _DeterministicOrdinaryBpe:
    """Tiny byte-level ordinary BPE backend (< 199998) for exact CPU prompt/label tests."""

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [[100 + b for b in text.encode("utf-8")] for text in texts]

    def decode_ordinary_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        out: list[str] = []
        for batch in token_batches:
            raw = bytes(tok - 100 for tok in batch if 100 <= tok < 356)
            out.append(raw.decode("utf-8", errors="replace"))
        return out


class _FakePromptEncoder:
    def __init__(self) -> None:
        self._bpe = _DeterministicOrdinaryBpe()

    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return AssistantPrefillMode.DIRECT_TEXT

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return (200010, 200006)

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        bodies = self._bpe.encode_ordinary_batch(statements)
        return [
            INKLING_STATIC_PREFIX_137 + tuple(body) + INKLING_SUFFIX_DIRECT_TEXT
            for body in bodies
        ]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(ids) for ids in self._bpe.encode_ordinary_batch(texts)]

    def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        return self._bpe.decode_ordinary_batch(token_batches)


# ---------------------------------------------------------------------------
# 1. LeakageGuard tests
# ---------------------------------------------------------------------------

def test_leakage_guard_nfkc_casefold_whitespace_and_paper_keys(tmp_path: Path) -> None:
    # Include Unicode \u2028 / \u2029 inside JSON string values and both .jsonl and .jsonl.gz splits.
    eval_splits = {
        "splits/bare_test.jsonl": [
            {
                "id": "W2741809807",
                "doi": "https://doi.org/10.1038/S41586-020-1234-5",
                "funding_statement": "Supported by \uff2e\uff33\uff26\u2028Grant\tDMS-12345.",
                "original": "Original bare statement text.",
            }
        ],
        "splits/award_ownership_test.jsonl.gz": [
            {
                "id": "own_001",
                "pmcid": "PMC7654321",
                "source_doi": "10.1126/science.abc1234",
                "funding_statement": "Line one\u2029Line two supported by NIH R01-GM001.",
            }
        ],
    }
    bundle_tar = _make_eval_bundle_tar(tmp_path, eval_splits)

    bench_pq = tmp_path / "shard-00000.parquet"
    _write_arxiv_parquet(
        bench_pq,
        [
            {
                "arxiv_id": "2401.12345v2",
                "doc_id": "doc-bench-001",
                "predicted_statements": [
                    "This research received DOE contract DE-AC02-05CH11231.",
                    "Also supported by CERN fellowship.",
                ],
            },
            {
                "arxiv_id": "hep-th/9901001v3",
                "doc_id": "doc-bench-002",
                "predicted_statements": ["Supported by Swiss National Foundation."],
            },
        ],
    )

    guard = LeakageGuard.from_eval_and_benchmark(bundle_tar, bench_pq)
    assert guard.eval_rows_scanned == 2
    assert guard.benchmark_rows_scanned == 2
    assert guard.benchmark_statements_scanned == 3

    # 1. Unicode NFKC + whitespace + casefold collision (fullwidth NSF, \u2028, tab -> ASCII spaces).
    allowed, reason = guard.is_allowed("  supported   by nsf   grant   dms-12345.  ")
    assert not allowed and reason == "stmt_sha256_overlap"

    # 2. \u2029 inside gzipped JSONL split remained intact and blocks colliding text.
    allowed, reason = guard.is_allowed("line one line two supported by nih r01-gm001.")
    assert not allowed and reason == "stmt_sha256_overlap"

    # 3. Original field of eval split also blocked.
    allowed, reason = guard.is_allowed("original bare statement text.")
    assert not allowed and reason == "stmt_sha256_overlap"

    # 4. Benchmark Parquet statement collision blocked.
    allowed, reason = guard.is_allowed("THIS RESEARCH RECEIVED DOE CONTRACT de-ac02-05ch11231.")
    assert not allowed and reason == "stmt_sha256_overlap"

    # 5. ArXiv version suffix canonicalization: 2401.12345v2 vs arXiv:2401.12345v1 & URL form.
    for variant in ("arXiv:2401.12345v1", "2401.12345", "https://arxiv.org/abs/2401.12345v4"):
        allowed, reason = guard.is_allowed("Completely new statement text.", {"arxiv_id": variant})
        assert not allowed and reason == "paper_key_overlap"

    # Old-style ArXiv ID version canonicalization.
    allowed, reason = guard.is_allowed(
        "Completely new statement text.",
        {"paper_id": "arXiv:hep-th/9901001v1"},
    )
    assert not allowed and reason == "paper_key_overlap"

    # 6. DOI & source_doi canonicalization across case and https://doi.org/ prefix.
    allowed, reason = guard.is_allowed(
        "Completely new statement text.",
        {"doi": "10.1038/s41586-020-1234-5"},
    )
    assert not allowed and reason == "paper_key_overlap"
    allowed, reason = guard.is_allowed(
        "Completely new statement text.",
        {"doi": "https://doi.org/10.1126/SCIENCE.ABC1234"},
    )
    assert not allowed and reason == "paper_key_overlap"

    # 7. OpenAlex work_id / openalex_id URL vs bare lowercase.
    allowed, reason = guard.is_allowed(
        "Completely new statement text.",
        {"openalex_id": "https://openalex.org/w2741809807"},
    )
    assert not allowed and reason == "paper_key_overlap"
    allowed, reason = guard.is_allowed(
        "Completely new statement text.",
        {"work_id": "W2741809807"},
    )
    assert not allowed and reason == "paper_key_overlap"

    # 8. PMCID canonicalization.
    allowed, reason = guard.is_allowed(
        "Completely new statement text.",
        {"pmcid": "pmc7654321"},
    )
    assert not allowed and reason == "paper_key_overlap"

    # 9. Empty statement rejected.
    allowed, reason = guard.is_allowed("   \t\n  ")
    assert not allowed and reason == "empty_statement"

    # 10. Clean disjoint record passes!
    clean_records = [
        {
            "statement": "This work was funded by DFG grant 987654.",
            "arxiv_id": "2502.99999v1",
            "doi": "10.5555/completely-disjoint",
            "openalex_id": "W9999999999",
        }
    ]
    audit = guard.assert_dataset_clean(clean_records)
    assert audit["checked_records"] == 1
    assert audit["stmt_sha256_overlaps"] == 0
    assert audit["paper_key_overlaps"] == 0

    # 11. Single collision inside assert_dataset_clean raises RuntimeError immediately.
    dirty_records = clean_records + [
        {"statement": "Another new sentence.", "arxiv_id": "arXiv:2401.12345v1"}
    ]
    with pytest.raises(RuntimeError, match="paper_key_overlap"):
        guard.assert_dataset_clean(dirty_records)


def test_iter_jsonl_preserves_unicode_line_separators(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "u2028_test.jsonl"
    rec = {"id": "p1", "funding_statement": "Alpha\u2028Beta\u2029Gamma"}
    jsonl_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = list(iter_jsonl(jsonl_path))
    assert len(rows) == 1
    assert rows[0]["funding_statement"] == "Alpha\u2028Beta\u2029Gamma"
    assert normalize_statement(rows[0]["funding_statement"]) == "alpha beta gamma"
    assert statement_sha256(rows[0]["funding_statement"]) == statement_sha256("ALPHA BETA GAMMA")


def test_extract_paper_keys_cross_field_normalization() -> None:
    k1 = extract_paper_keys({"arxiv_id": "2401.12345v2", "doi": "HTTPS://DOI.ORG/10.1000/XYZ"})
    k2 = extract_paper_keys({"id": "arXiv:2401.12345v1", "source_doi": "10.1000/xyz"})
    assert "arxiv:2401.12345" in k1 and "arxiv:2401.12345" in k2
    assert "doi:10.1000/xyz" in k1 and "doi:10.1000/xyz" in k2


# ---------------------------------------------------------------------------
# 2. generate_teacher_ct1 tests
# ---------------------------------------------------------------------------

def test_extract_statement_and_idempotent_user_template_unwrapping() -> None:
    raw_stmt = "Funded by Wellcome Trust (204801/Z/16/Z)."
    wrapped_once = f"Extract funding information from the following statement:\n\n{raw_stmt}"
    wrapped_twice = f"Extract funding information from the following statement:\n\n{wrapped_once}"

    assert unwrap_user_template(wrapped_once) == raw_stmt
    assert unwrap_user_template(wrapped_twice) == raw_stmt
    assert extract_statement_from_record({"statement": raw_stmt}) == raw_stmt
    assert extract_statement_from_record({"funding_statement": wrapped_once}) == raw_stmt
    assert (
        extract_statement_from_record(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": wrapped_twice},
                ]
            }
        )
        == raw_stmt
    )
    assert (
        extract_statement_from_record(
            {"funding_statement": "short", "full_text": "before\n\nshort\n\nafter"},
            prefer_full_text=True,
        )
        == "before\n\nshort\n\nafter"
    )
    # Leading newline inside statement body after USER_TEMPLATE separator is preserved.
    assert (
        unwrap_user_template("Extract funding information from the following statement:\n\n\nIndented")
        == "\nIndented"
    )


def test_curate_disjoint_pool_forbids_shard_zero_and_enforces_zero_leakage(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_splits"
    eval_dir.mkdir()
    (eval_dir / "bare_test.jsonl").write_text(
        json.dumps({"id": "eval_1", "funding_statement": "Forbidden eval sentence."}) + "\n",
        encoding="utf-8",
    )

    arxiv_dir = tmp_path / "arxiv_data"
    arxiv_dir.mkdir()
    _write_arxiv_parquet(
        arxiv_dir / "shard-00000.parquet",
        [{"arxiv_id": "2401.00001v1", "doc_id": "b0", "predicted_statements": ["Benchmark sentence."]}],
    )
    _write_arxiv_parquet(
        arxiv_dir / "shard-00002.parquet",
        [
            {
                "arxiv_id": "2401.00001v3",  # Collides with shard-00000 via version-stripped ArXiv ID!
                "doc_id": "d2_bad",
                "predicted_statements": ["Should be rejected by paper key overlap."],
            },
            {
                "arxiv_id": "2402.77777v1",
                "doc_id": "d2_good",
                "predicted_statements": ["Clean disjoint ArXiv funding statement."],
            },
        ],
    )

    mix_dir = tmp_path / "mix"
    (mix_dir / "data" / "multilingual").mkdir(parents=True)
    (mix_dir / "data" / "assignment_training").mkdir(parents=True)
    (mix_dir / "data" / "multilingual" / "train.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "m1", "statement_language": "zh", "funding_statement": "国家自然科学基金资助项目 123456。"}),
                json.dumps({"id": "m2", "statement_language": "de", "funding_statement": "Gefördert durch die DFG."}),
                json.dumps({"id": "m3", "statement_language": "en", "funding_statement": "Forbidden eval sentence."}),
                json.dumps({"id": "m4", "statement_language": "en", "funders": [], "funding_statement": "No external funding received."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (mix_dir / "data" / "assignment_training" / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "a1",
                "statement_language": "en",
                "messages": [
                    {
                        "role": "user",
                        "content": "Extract funding information from the following statement:\n\nGrant R01-1 from NIH and DMS-2 from NSF.",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    guard = LeakageGuard.from_eval_and_benchmark(eval_dir, arxiv_dir / "shard-00000.parquet")

    # Attempting to pass shard-00000.parquet as a training shard must raise ValueError.
    with pytest.raises(ValueError, match="shard-00000.parquet"):
        curate_disjoint_pool(
            guard=guard,
            multilingual_mix_dir=mix_dir,
            arxiv_parquet_dir=arxiv_dir,
            arxiv_shards=("shard-00000.parquet",),
        )

    pool, report = curate_disjoint_pool(
        guard=guard,
        multilingual_mix_dir=mix_dir,
        arxiv_parquet_dir=arxiv_dir,
        max_samples=20,
        arxiv_target=5,
        arxiv_shards=("shard-00002.parquet",),
    )
    stmts = {r["statement"] for r in pool}
    assert "Forbidden eval sentence." not in stmts
    assert "Should be rejected by paper key overlap." not in stmts
    assert "国家自然科学基金资助项目 123456。" in stmts
    assert "Gefördert durch die DFG." in stmts
    assert "Clean disjoint ArXiv funding statement." in stmts
    assert "Grant R01-1 from NIH and DMS-2 from NSF." in stmts
    assert report["leakage_audit"]["stmt_sha256_overlaps"] == 0
    assert report["leakage_audit"]["paper_key_overlaps"] == 0
    assert report["rejection_counts"]["stmt_sha256_overlap"] == 1
    assert report["rejection_counts"]["paper_key_overlap"] == 1


def test_ct1_bijection_and_teacher_output_filtering(tmp_path: Path) -> None:
    complex_funders = [
        {
            "funder_name": "国家自然科学基金委员会",
            "awards": [
                {"award_ids": ["62176001", "62206002"], "funding_scheme": ["面上项目"], "award_title": []},
                {"award_ids": [], "funding_scheme": [], "award_title": ["Multilingual NLP"]},
            ],
        },
        {
            "funder_name": None,
            "awards": [{"award_ids": ["DE-SC001"], "funding_scheme": [], "award_title": []}],
        },
    ]
    ct1_str, err = encode_and_verify_ct1_bijection(complex_funders)
    assert err is None and ct1_str is not None
    assert orjson.loads(CompactTupleV1Codec.decode_to_canonical_json(ct1_str)) == complex_funders

    empty_ct1, empty_err = encode_and_verify_ct1_bijection([])
    assert empty_err is None and empty_ct1 == "[]"

    pool = [
        {"statement": "S1", "source_bucket": "multilingual", "statement_language": "zh"},
        {"statement": "S2", "source_bucket": "arxiv_prod", "statement_language": "en"},
        {"statement": "S3", "source_bucket": "degraded", "statement_language": "en"},
        {"statement": "S4", "source_bucket": "openalex_gold", "statement_language": "fr"},
    ]
    parsed = [
        ParsedStatement(
            funders_dicts=complex_funders,
            raw_text=orjson.dumps(complex_funders).decode("utf-8"),
            error=None,
            stop_reason="stop",
            latency_ms=1.0,
            prompt_tokens=150,
            completion_tokens=80,
            strict_json_ok=True,
        ),
        ParsedStatement(
            funders_dicts=None,
            raw_text="{bad json",
            error="ParseError: invalid JSON",
            stop_reason="stop",
            latency_ms=1.0,
            prompt_tokens=140,
            completion_tokens=20,
            strict_json_ok=False,
        ),
        ParsedStatement(
            funders_dicts=[],
            raw_text="[]",
            error=None,
            stop_reason="length",  # Non-stop must be dropped!
            latency_ms=1.0,
            prompt_tokens=140,
            completion_tokens=4096,
            strict_json_ok=True,
        ),
        ParsedStatement(
            funders_dicts=[],
            raw_text="[]",
            error=None,
            stop_reason="stop",
            latency_ms=1.0,
            prompt_tokens=145,
            completion_tokens=2,
            strict_json_ok=True,
        ),
    ]
    kept, stats = build_teacher_ct1_records(pool, parsed)
    assert len(kept) == 2
    assert stats["dropped_teacher_error"] == 1
    assert stats["dropped_non_stop"] == 1
    assert stats["dropped_bijection_mismatch"] == 0
    assert stats["empty_targets"] == 1
    assert stats["nonempty_targets"] == 1
    assert kept[0]["ct1_target"] == ct1_str
    assert kept[1]["ct1_target"] == "[]"


def test_run_v5_teacher_labeling_end_to_end_mocked(tmp_path: Path) -> None:
    class _MockTeacherBackend:
        def __init__(self) -> None:
            self.closed = False

        def open(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                gens: list[RawGeneration] = []
                for req in batch.requests:
                    if "bad" in req.statement:
                        raw = "not json"
                    else:
                        raw = (
                            "<|message_model|><|content_text|>"
                            '[{"funder_name":"NSF","awards":[{"award_ids":["DMS-1"],'
                            '"funding_scheme":[],"award_title":[]}]}]'
                            "<|end_message|>"
                        )
                    gens.append(
                        RawGeneration(
                            unique_idx=req.unique_idx,
                            raw_text=raw,
                            error=None,
                            stop_reason="stop",
                            latency_ms=1.0,
                            prompt_tokens=req.prompt_token_count,
                            completion_tokens=30,
                        )
                    )
                yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 100.0, 0.1)

    pool = [
        {"statement": f"Supported by NSF grant DMS-{i}.", "source_bucket": "multilingual", "statement_language": "en"}
        for i in range(10)
    ] + [{"statement": "bad malformed statement", "source_bucket": "degraded", "statement_language": "en"}]

    backend = _MockTeacherBackend()
    stats = run_v5_teacher_labeling(
        pool_records=pool,
        v5_vllm_dir=tmp_path,
        work_dir=tmp_path / "work",
        backend_override=backend,
        token_encoder_override=_FakePromptEncoder(),
        val_fraction=0.2,
    )
    assert backend.closed
    assert stats["kept"] == 10
    assert stats["dropped_teacher_error"] == 1
    assert stats["train_count"] + stats["val_count"] == 10
    assert stats["bpe_token_compression_ratio"] > 2.0
    train_rows = list(iter_jsonl(Path(stats["train_path"])))
    val_rows = list(iter_jsonl(Path(stats["val_path"])))
    assert len(train_rows) == stats["train_count"]
    assert len(val_rows) == stats["val_count"]
    assert all(row["ct1_target"] == '[["NSF","DMS-1"]]' for row in train_rows + val_rows)


# ---------------------------------------------------------------------------
# 3. train_and_export_ct1 tokenization, masking, and synthetic 2-layer merge tests
# ---------------------------------------------------------------------------

def test_ct1_tokenization_label_masking_and_right_padding() -> None:
    encoder = _FakePromptEncoder()
    records = [
        {"statement": "Grant DMS-1.", "ct1_target": '[["NSF","DMS-1"]]'},
        {"statement": "No funding.", "ct1_target": "[]"},
        {"statement": "X" * 3000, "ct1_target": "[]"},  # Exceeds max_seq_len=2048
    ]
    encoded, stats = encode_ct1_training_examples(records, encoder, max_seq_len=2048)
    assert stats["kept"] == 2
    assert stats["dropped_too_long"] == 1

    ex0 = encoded[0]
    prompt_len = ex0["prompt_len"][0]
    # Exact prefix + suffix parity with InklingPromptEncoder!
    assert tuple(ex0["input_ids"][: len(INKLING_STATIC_PREFIX_137)]) == INKLING_STATIC_PREFIX_137
    assert tuple(ex0["input_ids"][prompt_len - 3 : prompt_len]) == INKLING_SUFFIX_DIRECT_TEXT
    # Target completion ends with END_MESSAGE = 200010.
    assert ex0["input_ids"][-1] == INKLING_END_MESSAGE_ID
    assert ex0["labels"][:prompt_len] == [-100] * prompt_len
    assert ex0["labels"][prompt_len:] == ex0["input_ids"][prompt_len:]
    assert ex0["labels"][-1] == INKLING_END_MESSAGE_ID

    # Right-padding safety for causal sconv.
    batch = collate_ct1_batch(encoded)
    max_len = max(len(ex["input_ids"]) for ex in encoded)
    assert len(batch["input_ids"][0]) == max_len
    assert len(batch["input_ids"][1]) == max_len
    pad_n = max_len - len(encoded[1]["input_ids"])
    assert pad_n > 0
    assert batch["input_ids"][1][-pad_n:] == [INKLING_PAD_TOKEN_ID] * pad_n
    assert batch["attention_mask"][1][-pad_n:] == [0] * pad_n
    assert batch["attention_mask"][1][:-pad_n] == [1] * len(encoded[1]["input_ids"])
    assert batch["labels"][1][-pad_n:] == [-100] * pad_n


def test_peft_key_mapping_validation() -> None:
    for vllm_proj, hf_proj in ATTENTION_TARGETS:
        peft_a = f"base_model.model.model.language_model.layers.7.self_attn.{hf_proj}.lora_A.weight"
        peft_b = f"base_model.model.model.language_model.layers.7.self_attn.{hf_proj}.lora_B.default.weight"
        assert parse_peft_lora_key_to_vllm(peft_a) == (f"model.llm.layers.7.attn.{vllm_proj}.weight", "A")
        assert parse_peft_lora_key_to_vllm(peft_b) == (f"model.llm.layers.7.attn.{vllm_proj}.weight", "B")

    assert parse_peft_lora_key_to_vllm("base_model.model.lm_head.lora_A.weight") == (
        "model.llm.unembed.weight",
        "A",
    )
    assert parse_peft_lora_key_to_vllm("base_model.model.lm_head.lora_B.weight") == (
        "model.llm.unembed.weight",
        "B",
    )
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_peft_lora_key_to_vllm("base_model.model.model.visual.layers.0.lora_A.weight")

    with pytest.raises(ValueError, match="Incomplete LoRA A/B pair"):
        build_lora_vllm_delta_map(["base_model.model.lm_head.lora_A.weight"])


def test_synthetic_two_layer_shard_merge_exact_bf16_and_bit_identical_experts(tmp_path: Path) -> None:
    """End-to-end synthetic 2-layer vLLM shard merge verifying BF16 deltas, padded lm_head, untouched MXFP8 experts, and wire_codec.json."""
    v5_dir = tmp_path / "v5_vllm"
    adapter_dir = tmp_path / "ct1_adapter"
    out_dir = tmp_path / "v5_ct1_vllm"
    v5_dir.mkdir()
    adapter_dir.mkdir()

    d_in = 8
    d_out = 6
    rank = 4
    lora_alpha = 8  # multiplier = 8 / 4 = 2.0
    multiplier = lora_alpha / rank
    valid_vocab = 14
    padded_vocab = 20

    # Distinctive arbitrary MXFP8 (F8_E4M3) & UE8M0 scale (U8) byte payloads that must stay BIT-FOR-BIT identical.
    expert_payloads: dict[str, bytes] = {}
    base_attn_mats: dict[str, list[list[float]]] = {}
    adapter_entries: dict[str, tuple[str, Sequence[int], bytes]] = {}
    adapter_mats: dict[str, tuple[list[list[float]], list[list[float]]]] = {}
    weight_map: dict[str, str] = {}
    total_src_bytes = 0

    for layer in range(2):
        shard_name = f"model-{layer + 1:05d}-of-00003.safetensors"
        shard_tensors: dict[str, tuple[str, Sequence[int], bytes]] = {}
        for p_idx, (vllm_proj, hf_proj) in enumerate(ATTENTION_TARGETS):
            vllm_key = f"model.llm.layers.{layer}.attn.{vllm_proj}.weight"
            w_mat = [
                [((layer + 1) * 0.25 + (p_idx + 1) * 0.1 + r * 0.05 - c * 0.03) for c in range(d_in)]
                for r in range(d_out)
            ]
            # Quantize base to BF16 first so expected calculation uses exact BF16 base values.
            w_bytes = _pack_bf16_matrix(w_mat)
            base_attn_mats[vllm_key] = _unpack_bf16_matrix(w_bytes, d_out, d_in)
            shard_tensors[vllm_key] = ("BF16", [d_out, d_in], w_bytes)
            weight_map[vllm_key] = shard_name

            a_mat = [[((k + 1) * 0.05 - c * 0.01 + layer * 0.02) for c in range(d_in)] for k in range(rank)]
            b_mat = [[((r + 1) * 0.04 + k * 0.03 + p_idx * 0.01) for k in range(rank)] for r in range(d_out)]
            a_key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{hf_proj}.lora_A.weight"
            b_key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{hf_proj}.lora_B.weight"
            adapter_entries[a_key] = ("F32", [rank, d_in], _pack_f32_matrix(a_mat))
            adapter_entries[b_key] = ("F32", [d_out, rank], _pack_f32_matrix(b_mat))
            adapter_mats[vllm_key] = (a_mat, b_mat)

        # Add MXFP8 expert weights & UE8M0 scales.
        w13_key = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
        w13_scale_key = f"model.llm.layers.{layer}.mlp.experts.w13_weight_scale"
        w2_key = f"model.llm.layers.{layer}.mlp.experts.w2_weight"
        w2_scale_key = f"model.llm.layers.{layer}.mlp.experts.w2_weight_scale"

        w13_raw = bytes((layer * 37 + i * 13) % 256 for i in range(2 * 4 * 32))
        w13_sc_raw = bytes((120 + layer + i) % 256 for i in range(2 * 4 * 1))
        w2_raw = bytes((layer * 53 + i * 7) % 256 for i in range(2 * 4 * 32))
        w2_sc_raw = bytes((130 + layer + i) % 256 for i in range(2 * 4 * 1))

        shard_tensors[w13_key] = ("F8_E4M3", [2, 4, 32], w13_raw)
        shard_tensors[w13_scale_key] = ("U8", [2, 4, 1], w13_sc_raw)
        shard_tensors[w2_key] = ("F8_E4M3", [2, 4, 32], w2_raw)
        shard_tensors[w2_scale_key] = ("U8", [2, 4, 1], w2_sc_raw)
        expert_payloads.update(
            {
                w13_key: w13_raw,
                w13_scale_key: w13_sc_raw,
                w2_key: w2_raw,
                w2_scale_key: w2_sc_raw,
            }
        )
        for k in (w13_key, w13_scale_key, w2_key, w2_scale_key):
            weight_map[k] = shard_name

        total_src_bytes += write_safetensors_raw(
            v5_dir / shard_name, shard_tensors, metadata={"format": "pt"}
        )

    # Shard 3: unembed (padded_vocab=20, valid_vocab=14) + untouched embed & norm.
    shard3 = "model-00003-of-00003.safetensors"
    unembed_mat = [
        [(0.5 + r * 0.02 - c * 0.01) if r < valid_vocab else (9.5 + (r - valid_vocab) + c * 0.125) for c in range(d_in)]
        for r in range(padded_vocab)
    ]
    unembed_bytes = _pack_bf16_matrix(unembed_mat)
    base_unembed_bf16 = _unpack_bf16_matrix(unembed_bytes, padded_vocab, d_in)
    tail_bytes_expected = unembed_bytes[valid_vocab * d_in * 2 :]

    head_a = [[(0.03 * (k + 1) + 0.01 * c) for c in range(d_in)] for k in range(rank)]
    head_b = [[(0.05 * (r + 1) - 0.02 * k) for k in range(rank)] for r in range(valid_vocab)]
    adapter_entries["base_model.model.lm_head.lora_A.weight"] = ("F32", [rank, d_in], _pack_f32_matrix(head_a))
    adapter_entries["base_model.model.lm_head.lora_B.weight"] = ("F32", [valid_vocab, rank], _pack_f32_matrix(head_b))

    embed_raw = _pack_bf16_matrix([[float(r + c) * 0.1 for c in range(d_in)] for r in range(padded_vocab)])
    norm_raw = _pack_bf16_matrix([[1.0 + 0.05 * c for c in range(d_in)]])
    shard3_tensors: dict[str, tuple[str, Sequence[int], bytes]] = {
        "model.llm.unembed.weight": ("BF16", [padded_vocab, d_in], unembed_bytes),
        "model.llm.embed.weight": ("BF16", [padded_vocab, d_in], embed_raw),
        "model.llm.norm.weight": ("BF16", [d_in], norm_raw),
    }
    for k in shard3_tensors:
        weight_map[k] = shard3
    total_src_bytes += write_safetensors_raw(v5_dir / shard3, shard3_tensors, metadata={"format": "pt"})

    (v5_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_src_bytes}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (v5_dir / "config.json").write_text(json.dumps({"architectures": ["Inkling2LoopForConditionalGeneration"]}), encoding="utf-8")
    mtp_sentinel = b"synthetic-mtp-bytes-12345"
    (v5_dir / "mtp.safetensors").write_bytes(mtp_sentinel)

    write_safetensors_raw(adapter_dir / "adapter_model.safetensors", adapter_entries, metadata={"format": "pt"})
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": lora_alpha}),
        encoding="utf-8",
    )

    # Run zero-expert-loss shard merge!
    report = merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=v5_dir,
        adapter_dir=adapter_dir,
        output_vllm_dir=out_dir,
    )
    assert report["merged_lora_targets"] == 2 * 6 + 1
    assert report["untouched_expert_tensors"] == 8
    assert report["lm_head_padded_rows_preserved"] == padded_vocab - valid_vocab
    assert report["wire_codec"] == "ct1"
    assert detect_model_wire_codec(out_dir) == "ct1"
    assert (out_dir / "mtp.safetensors").read_bytes() == mtp_sentinel

    # Verify all 12 attention weights + bit-identical MXFP8 expert tensors.
    for layer in range(2):
        shard_name = f"model-{layer + 1:05d}-of-00003.safetensors"
        meta, raw, _ = read_safetensors_raw(out_dir / shard_name)
        for vllm_proj, _ in ATTENTION_TARGETS:
            key = f"model.llm.layers.{layer}.attn.{vllm_proj}.weight"
            got = _unpack_bf16_matrix(raw[key], d_out, d_in)
            w_base = base_attn_mats[key]
            a_mat, b_mat = adapter_mats[key]
            for r in range(d_out):
                for c in range(d_in):
                    dot = sum(b_mat[r][k] * a_mat[k][c] for k in range(rank))
                    expected = _bf16_u16_to_f32(_f32_to_bf16_u16(w_base[r][c] + multiplier * dot))
                    assert got[r][c] == expected, f"Mismatch at {key}[{r},{c}]"
        for suffix in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            ekey = f"model.llm.layers.{layer}.mlp.experts.{suffix}"
            assert raw[ekey] == expert_payloads[ekey], f"Expert tensor {ekey} was modified!"

    # Verify unembed active rows merged accurately and padded tail rows preserved BIT-FOR-BIT!
    _, raw3, _ = read_safetensors_raw(out_dir / shard3)
    assert raw3["model.llm.embed.weight"] == embed_raw
    assert raw3["model.llm.norm.weight"] == norm_raw
    merged_unembed_bytes = raw3["model.llm.unembed.weight"]
    assert merged_unembed_bytes[valid_vocab * d_in * 2 :] == tail_bytes_expected

    got_unembed = _unpack_bf16_matrix(merged_unembed_bytes, padded_vocab, d_in)
    for r in range(valid_vocab):
        for c in range(d_in):
            dot = sum(head_b[r][k] * head_a[k][c] for k in range(rank))
            expected = _bf16_u16_to_f32(_f32_to_bf16_u16(base_unembed_bf16[r][c] + multiplier * dot))
            assert got_unembed[r][c] == expected, f"Mismatch at unembed[{r},{c}]"

    # Verify model.safetensors.index.json matches every tensor & byte count.
    out_index = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert out_index["weight_map"] == weight_map
    assert out_index["metadata"]["total_size"] == total_src_bytes


# ---------------------------------------------------------------------------
# 4. DSpark MTP spec, block builder, A/B gate, and orchestrator tests
# ---------------------------------------------------------------------------

def test_dspark_mtp_spec_54_tensors_and_block_visibility(tmp_path: Path) -> None:
    cfg = {
        "text_config": {
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "final_logit_softcapping": 30.0,
        },
        "mtp_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 3,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 9216,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 1024,
            "block_size": 8,
            "markov_rank": 256,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    spec = DSparkDraftSpec.from_model_config(cfg_path)
    shapes = expected_mtp_tensor_shapes(spec)
    assert len(shapes) == 54
    assert shapes["fuse_weight"] == (4, 4)
    assert shapes["markov_head.rnn_proj.weight"] == (768, 5120)
    assert shapes["markov_head.markov_w1.weight"] == (201024, 256)
    assert shapes["layers.0.self_attn.q_proj.weight"] == (3072, 2304)
    assert shapes["layers.2.self_attn.k_proj_ctx.weight"] == (1024, 2304)

    # Sliding-window visibility matches attention_sm90.py DRAFT=True semantics.
    assert visible_context_range(context_len=1500, is_local=False, sliding_window_size=1024) == (0, 1500)
    assert visible_context_range(context_len=1500, is_local=True, sliding_window_size=1024) == (476, 1500)
    assert visible_context_range(context_len=200, is_local=True, sliding_window_size=1024) == (0, 200)

    # Draft blocks have anchor + 7 targets masked with -100 past end of completion.
    blocks = build_draft_blocks_for_sequence(
        prompt_len=140,
        completion_ids=[10, 11, 12, 13, 200010],
        block_size=8,
        stride=4,
    )
    assert len(blocks) == 1
    assert blocks[0]["context_len"] == 140
    assert blocks[0]["anchor_id"] == 10
    assert blocks[0]["target_ids"] == [11, 12, 13, 200010, -100, -100, -100]
    assert blocks[0]["prev_ids"] == [10, 11, 12, 13, 200010, 200010, 200010]


def test_mtp_ab_gate_and_pipeline_orchestrator_helpers(tmp_path: Path) -> None:
    stock = {"raw_stmts_per_sec": 1200.0, "completion_tokens_per_sec": 45000.0, "schema_valid_rate": 1.0}
    faster = {"raw_stmts_per_sec": 1350.0, "completion_tokens_per_sec": 51000.0, "schema_valid_rate": 1.0}
    slower = {"raw_stmts_per_sec": 1150.0, "completion_tokens_per_sec": 44000.0, "schema_valid_rate": 1.0}
    broken_schema = {"raw_stmts_per_sec": 1500.0, "completion_tokens_per_sec": 55000.0, "schema_valid_rate": 0.98}

    assert select_faster_mtp(stock, faster)["selected"] == "finetuned"
    assert select_faster_mtp(stock, slower)["selected"] == "stock"
    assert select_faster_mtp(stock, broken_schema)["selected"] == "stock"

    # Smoke eval suites match exact 3 representative splits (300 + 641 + 470 = 1,411 rows).
    suites = select_smoke_eval_suites()
    assert tuple(s.suite_name for s in suites) == SMOKE_EVAL_SUITE_NAMES

    # CLI flags parse with expected Unit 4B H200 defaults and toggles.
    args = build_pipeline_parser().parse_args(["--no-train-mtp", "--steps", "400"])
    assert args.train_mtp is False
    assert args.steps == 400
    assert args.lora_rank == 64
    assert args.lora_alpha == 64
    assert args.target_num_passes == 1
    assert args.target_topk == 4
    assert args.prompt_template == "ct1_b64"
    assert args.max_train_samples == 16000
    assert args.arxiv_target == 3000
    assert args.unfreeze_routers_and_norms is True
    assert args.gradient_checkpointing == "auto"
    assert args.teacher_only is False
    assert args.reuse_teacher_cache is None
    assert args.teacher_cache_out is None
    assert args.v5_vllm_dir == Path("/models/inkling")

    args2 = build_pipeline_parser().parse_args(
        [
            "--target-num-passes",
            "2",
            "--target-topk",
            "2",
            "--prompt-template",
            "stock_137",
            "--no-unfreeze-routers-and-norms",
            "--gradient-checkpointing",
            "false",
            "--teacher-only",
            "--reuse-teacher-cache",
            "/tmp/prev_cache",
            "--teacher-cache-out",
            "/tmp/out_cache",
            "--subcmd",
            "bench-prod-1000",
        ]
    )
    assert args2.target_num_passes == 2
    assert args2.target_topk == 2
    assert args2.prompt_template == "stock_137"
    assert args2.unfreeze_routers_and_norms is False
    assert args2.gradient_checkpointing == "false"
    assert args2.teacher_only is True
    assert args2.reuse_teacher_cache == Path("/tmp/prev_cache")
    assert args2.teacher_cache_out == Path("/tmp/out_cache")
    assert args2.subcmd == "bench-prod-1000"

    # Safe tar unpack rejects path traversal.
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        payload = b"pwn"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="Unsafe tar member path"):
        unpack_eval_bundle_safely(evil_tar, tmp_path / "extract")


def test_leakage_guard_ignores_train_splits_in_bundle_and_numeric_row_ids(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    (splits_dir / "bare_arxiv_test.jsonl").write_text(
        json.dumps({"id": 0, "doi": "10.1000/eval-paper", "funding_statement": "Supported by Eval Grant 1."}) + "\n",
        encoding="utf-8",
    )
    (splits_dir / "sft_eval.jsonl").write_text(
        json.dumps({"id": 1, "openalex_id": "W999999", "funding_statement": "Supported by Validation Grant 2."}) + "\n",
        encoding="utf-8",
    )
    # Pure training split inside splits/ must NOT poison forbidden sets!
    (splits_dir / "sft_train.jsonl").write_text(
        json.dumps({"id": 0, "doi": "10.1000/train-paper", "funding_statement": "Supported by Train Grant 3."}) + "\n",
        encoding="utf-8",
    )
    (splits_dir / "rl_train.jsonl").write_text(
        json.dumps({"id": 1, "doi": "10.1000/rl-train-paper", "funding_statement": "Supported by RL Train Grant 4."}) + "\n",
        encoding="utf-8",
    )

    guard = LeakageGuard.from_eval_and_benchmark(splits_dir)
    # Eval & validation splits ARE forbidden:
    assert guard.is_allowed("Supported by Eval Grant 1.", {"id": 99}) == (False, "stmt_sha256_overlap")
    assert guard.is_allowed("Different text", {"doi": "10.1000/eval-paper"}) == (False, "paper_key_overlap")
    assert guard.is_allowed("Supported by Validation Grant 2.", {}) == (False, "stmt_sha256_overlap")
    # Pure training splits AND sequential numeric id=0/1 ARE allowed:
    assert guard.is_allowed("Supported by Train Grant 3.", {"id": 0, "doi": "10.1000/train-paper"}) == (True, None)
    assert guard.is_allowed("Supported by RL Train Grant 4.", {"id": 1, "doi": "10.1000/rl-train-paper"}) == (True, None)


# ---------------------------------------------------------------------------
# 5. Unit 4B tests: ct1_b64 parity, causal_conv1d patch, homogeneous AdamW,
#    direct router/norm overrides + config/wire_codec export, 24-lang eval_bundle
#    ingestion, incremental teacher cache, and disjoint-warmup prod_1000 benchmark
# ---------------------------------------------------------------------------

def test_ct1_b64_prefix_length_boundary_chars_and_template_parity() -> None:
    assert len(INKLING_CT1_STATIC_PREFIX_62) == 62
    assert len(INKLING_CT1_STATIC_PREFIX_64) == 64
    assert INKLING_CT1_STATIC_PREFIX_62 == (
        INKLING_STATIC_PREFIX_135[:31] + INKLING_STATIC_PREFIX_135[104:]
    )
    assert INKLING_CT1_STATIC_PREFIX_64 == INKLING_CT1_STATIC_PREFIX_62 + (25, 68014)

    stmts = [
        "Supported by NSF grant DMS-123.",
        "\nFunded by NIH R01.",
        "\rFunded by DOE.",
        "/Funded by DFG.",
    ]

    # 1. Encoder exposing ordinary BPE (_bpe): verifies boundary rule directly.
    bpe_encoder = _FakePromptEncoder()
    ct1_via_bpe = encode_prompts_for_template(bpe_encoder, stmts, prompt_template="ct1_b64")
    assert tuple(ct1_via_bpe[0][:64]) == INKLING_CT1_STATIC_PREFIX_64
    assert tuple(ct1_via_bpe[0][-3:]) == INKLING_SUFFIX_DIRECT_TEXT
    assert ct1_via_bpe[0][64:-3] == bpe_encoder._bpe.encode_ordinary_batch([stmts[0]])[0]

    for idx in (1, 2, 3):
        assert tuple(ct1_via_bpe[idx][:62]) == INKLING_CT1_STATIC_PREFIX_62
        assert tuple(ct1_via_bpe[idx][-3:]) == INKLING_SUFFIX_DIRECT_TEXT
        assert ct1_via_bpe[idx][62:-3] == bpe_encoder._bpe.encode_ordinary_batch([":\n\n" + stmts[idx]])[0]

    # 2. Lightweight TokenPromptEncoder mock WITHOUT _bpe (prefix-splice fallback path).
    class _SpliceOnlyMockEncoder:
        def __init__(self) -> None:
            self._inner = _DeterministicOrdinaryBpe()

        def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
            out: list[tuple[int, ...]] = []
            for s in statements:
                if s and s[0] in ("\n", "\r", "/"):
                    body = self._inner.encode_ordinary_batch([":\n\n" + s])[0]
                    out.append(INKLING_STATIC_PREFIX_135 + tuple(body) + INKLING_SUFFIX_DIRECT_TEXT)
                else:
                    body = self._inner.encode_ordinary_batch([s])[0]
                    out.append(INKLING_STATIC_PREFIX_137 + tuple(body) + INKLING_SUFFIX_DIRECT_TEXT)
            return out

    splice_encoder = _SpliceOnlyMockEncoder()
    ct1_via_splice = encode_prompts_for_template(splice_encoder, stmts, prompt_template="ct1_b64")
    assert ct1_via_splice == ct1_via_bpe

    stock_via_splice = encode_prompts_for_template(splice_encoder, stmts, prompt_template="stock_137")
    assert tuple(stock_via_splice[0][:137]) == INKLING_STATIC_PREFIX_137
    assert tuple(stock_via_splice[1][:135]) == INKLING_STATIC_PREFIX_135

    # 3. Native ct1_b64 encoder passes straight through without re-splicing.
    class _NativeCt1B64Encoder:
        _prompt_template = "ct1_b64"

        def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
            return [tuple(ids) for ids in ct1_via_bpe]

    native_enc = _NativeCt1B64Encoder()
    assert encode_prompts_for_template(native_enc, stmts, prompt_template="ct1_b64") == ct1_via_bpe
    assert encode_prompts_for_template(native_enc, stmts, prompt_template="stock_137") == stock_via_splice

    # 4. encode_ct1_training_examples(..., prompt_template="ct1_b64") masks exact 64-token prompt.
    encoded, stats = encode_ct1_training_examples(
        [{"statement": stmts[0], "ct1_target": '[["NSF","DMS-123"]]'}],
        bpe_encoder,
        max_seq_len=512,
        prompt_template="ct1_b64",
    )
    assert stats["kept"] == 1
    ex = encoded[0]
    plen = ex["prompt_len"][0]
    assert tuple(ex["input_ids"][:64]) == INKLING_CT1_STATIC_PREFIX_64
    assert ex["labels"][:plen] == [-100] * plen
    assert ex["labels"][plen:] == ex["input_ids"][plen:]
    assert ex["labels"][-1] == INKLING_END_MESSAGE_ID


def test_install_fast_causal_conv1d_patch_forward_backward_parity() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    call_counter = {"orig": 0}

    def slow_reference_causal_conv1d_fn(
        x: Any,
        weight: Any,
        bias: Any = None,
        seq_idx: Any = None,
        initial_states: Any = None,
        return_final_states: bool = False,
        final_states_out: Any = None,
        activation: str | None = None,
    ) -> Any:
        call_counter["orig"] += 1
        in_dtype = x.dtype
        x_f = x.float()
        w_f = weight.float()
        b_f = bias.float() if bias is not None else None
        bsz, dim, seqlen = x_f.shape
        width = w_f.shape[-1]
        x_pad = F.pad(x_f, (width - 1, 0))
        outs = []
        for t in range(seqlen):
            acc = (x_pad[:, :, t : t + width] * w_f.unsqueeze(0)).sum(dim=-1)
            if b_f is not None:
                acc = acc + b_f.unsqueeze(0)
            outs.append(acc)
        y = torch.stack(outs, dim=-1)
        if activation in ("silu", "swish"):
            y = F.silu(y)
        return y.to(in_dtype)

    fake_mod = types.SimpleNamespace(
        __name__="transformers.models.inkling2.modeling_inkling2_test",
        causal_conv1d_fn=slow_reference_causal_conv1d_fn,
    )

    report = install_fast_causal_conv1d_patch(target_modules=[fake_mod])
    assert fake_mod.__name__ in report["patched_modules"]
    parity = report["parity_results"][fake_mod.__name__]
    assert parity["installed"] is True
    assert parity["fp32_max_abs_err"] < 1e-5
    assert parity["bf16_max_abs_err"] < 1e-4

    # Verify forward + backward gradients < 1e-5 on random FP32 tensors with bias & SiLU,
    # and confirm orig slow fallback is NOT invoked on the fast path.
    calls_before = call_counter["orig"]
    gen = torch.Generator().manual_seed(777)
    x0 = torch.randn((2, 16, 24), generator=gen, dtype=torch.float32)
    w0 = torch.randn((16, 4), generator=gen, dtype=torch.float32)
    b0 = torch.randn((16,), generator=gen, dtype=torch.float32)
    g0 = torch.randn((2, 16, 24), generator=gen, dtype=torch.float32)

    xf = x0.clone().requires_grad_(True)
    wf = w0.clone().requires_grad_(True)
    bf = b0.clone().requires_grad_(True)
    yf = fake_mod.causal_conv1d_fn(xf, wf, bias=bf, activation="silu")
    yf.backward(g0)
    assert call_counter["orig"] == calls_before

    xr = x0.clone().requires_grad_(True)
    wr = w0.clone().requires_grad_(True)
    br = b0.clone().requires_grad_(True)
    yr = slow_reference_causal_conv1d_fn(xr, wr, bias=br, activation="silu")
    yr.backward(g0)

    assert (yf - yr).abs().max().item() < 1e-5
    assert (xf.grad - xr.grad).abs().max().item() < 1e-5
    assert (wf.grad - wr.grad).abs().max().item() < 1e-5
    assert (bf.grad - br.grad).abs().max().item() < 1e-5

    # Unsupported non-None seq_idx delegates safely back to orig_fn.
    calls_before_fallback = call_counter["orig"]
    _ = fake_mod.causal_conv1d_fn(x0, w0, bias=b0, seq_idx=torch.zeros((2, 24), dtype=torch.int32))
    assert call_counter["orig"] == calls_before_fallback + 1


def test_homogeneous_dtype_adamw_param_groups_never_mix_bf16_and_fp32() -> None:
    class _MockParam:
        def __init__(self, name: str, dtype: str) -> None:
            self.name = name
            self.dtype = dtype

    p_lora_a = _MockParam("lora_a", "torch.float32")
    p_lora_b = _MockParam("lora_b", "torch.float32")
    p_gate_w = _MockParam("gate.weight", "torch.bfloat16")
    p_gate_b = _MockParam("gate.bias", "torch.float32")
    p_norm_w = _MockParam("attn_norm.weight", "torch.bfloat16")

    groups = build_homogeneous_dtype_adamw_param_groups(
        [
            (p_lora_a, 1.5e-4, 0.01),
            (p_lora_b, 1.5e-4, 0.01),
            (p_gate_w, 3.75e-5, 0.01),
            (p_gate_b, 3.75e-5, 0.0),
            (p_norm_w, 3.75e-5, 0.0),
            # Same LR & weight_decay but different dtypes must STILL be separated!
            (_MockParam("extra_bf16", "torch.bfloat16"), 1.5e-4, 0.01),
        ]
    )
    assert len(groups) == 5
    total_params = sum(len(g["params"]) for g in groups)
    assert total_params == 6
    for g in groups:
        dtypes = {p.dtype for p in g["params"]}
        assert len(dtypes) == 1, f"Mixed dtypes in AdamW param group: {dtypes}"
        assert g["base_lr"] == g["lr"]

    # Also test real torch.optim.AdamW when torch is installed.
    if importlib.util.find_spec("torch") is not None:
        import torch

        bf16_w = torch.nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))
        fp32_b = torch.nn.Parameter(torch.randn(4, dtype=torch.float32))
        fp32_lora = torch.nn.Parameter(torch.randn(4, 8, dtype=torch.float32))
        t_groups = build_homogeneous_dtype_adamw_param_groups(
            [(fp32_lora, 1e-4, 0.01), (bf16_w, 1e-4, 0.01), (fp32_b, 2.5e-5, 0.0)]
        )
        assert len(t_groups) == 3
        opt, _ = create_adamw_optimizer(t_groups, prefer_fused=False)
        loss = (bf16_w.float().sum() + fp32_b.sum() + fp32_lora.sum())
        loss.backward()
        opt.step()

        with pytest.raises(ValueError, match="mixes dtypes"):
            create_adamw_optimizer([{"params": [bf16_w, fp32_b], "lr": 1e-4}], prefer_fused=False)


def test_shard_merge_with_direct_vllm_overrides_passes_topk_and_ct1_b64(tmp_path: Path) -> None:
    v5_dir = tmp_path / "v5_vllm"
    adapter_dir = tmp_path / "ct1_adapter"
    out_dir = tmp_path / "v5_ct1_1pass_k4"
    v5_dir.mkdir()
    adapter_dir.mkdir()

    d_in = 8
    d_out = 6
    n_experts = 4
    rank = 4
    lora_alpha = 4
    valid_vocab = 14
    padded_vocab = 20

    expert_payloads: dict[str, bytes] = {}
    adapter_entries: dict[str, tuple[str, Sequence[int], bytes]] = {}
    weight_map: dict[str, str] = {}
    total_src_bytes = 0

    for layer in range(2):
        shard_name = f"model-{layer + 1:05d}-of-00003.safetensors"
        shard_tensors: dict[str, tuple[str, Sequence[int], bytes]] = {}
        for p_idx, (vllm_proj, hf_proj) in enumerate(ATTENTION_TARGETS):
            vllm_key = f"model.llm.layers.{layer}.attn.{vllm_proj}.weight"
            w_bytes = _pack_bf16_matrix([[0.1 * (r + 1) for c in range(d_in)] for r in range(d_out)])
            shard_tensors[vllm_key] = ("BF16", [d_out, d_in], w_bytes)
            weight_map[vllm_key] = shard_name

            a_key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{hf_proj}.lora_A.weight"
            b_key = f"base_model.model.model.language_model.layers.{layer}.self_attn.{hf_proj}.lora_B.weight"
            adapter_entries[a_key] = ("F32", [rank, d_in], _pack_f32_matrix([[0.01] * d_in for _ in range(rank)]))
            adapter_entries[b_key] = ("F32", [d_out, rank], _pack_f32_matrix([[0.02] * rank for _ in range(d_out)]))

        # Direct-tunable router + norm tensors.
        gate_w_key = f"model.llm.layers.{layer}.mlp.gate.weight"
        gate_b_key = f"model.llm.layers.{layer}.mlp.gate.bias"
        attn_n_key = f"model.llm.layers.{layer}.attn_norm.weight"
        mlp_n_key = f"model.llm.layers.{layer}.mlp_norm.weight"
        shard_tensors[gate_w_key] = ("BF16", [n_experts, d_in], _pack_bf16_matrix([[0.25] * d_in for _ in range(n_experts)]))
        shard_tensors[gate_b_key] = ("F32", [n_experts], struct.pack(f"<{n_experts}f", *[0.1 * i for i in range(n_experts)]))
        shard_tensors[attn_n_key] = ("BF16", [d_in], _pack_bf16_matrix([[1.0] * d_in]))
        shard_tensors[mlp_n_key] = ("BF16", [d_in], _pack_bf16_matrix([[1.0] * d_in]))

        # Frozen MXFP8 experts + UE8M0 scales.
        w13_key = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
        w13_sc_key = f"model.llm.layers.{layer}.mlp.experts.w13_weight_scale"
        w13_raw = bytes((layer * 41 + i * 11) % 256 for i in range(2 * 4 * 32))
        w13_sc_raw = bytes((115 + layer + i) % 256 for i in range(2 * 4 * 1))
        shard_tensors[w13_key] = ("F8_E4M3", [2, 4, 32], w13_raw)
        shard_tensors[w13_sc_key] = ("U8", [2, 4, 1], w13_sc_raw)
        expert_payloads[w13_key] = w13_raw
        expert_payloads[w13_sc_key] = w13_sc_raw

        for k in (gate_w_key, gate_b_key, attn_n_key, mlp_n_key, w13_key, w13_sc_key):
            weight_map[k] = shard_name
        total_src_bytes += write_safetensors_raw(v5_dir / shard_name, shard_tensors, metadata={"format": "pt"})

    shard3 = "model-00003-of-00003.safetensors"
    shard3_tensors: dict[str, tuple[str, Sequence[int], bytes]] = {
        "model.llm.unembed.weight": ("BF16", [padded_vocab, d_in], _pack_bf16_matrix([[0.5] * d_in for _ in range(padded_vocab)])),
        "model.llm.embed.weight": ("BF16", [padded_vocab, d_in], _pack_bf16_matrix([[0.25] * d_in for _ in range(padded_vocab)])),
        "model.llm.norm.weight": ("BF16", [d_in], _pack_bf16_matrix([[1.0] * d_in])),
    }
    for k in shard3_tensors:
        weight_map[k] = shard3
    total_src_bytes += write_safetensors_raw(v5_dir / shard3, shard3_tensors, metadata={"format": "pt"})

    adapter_entries["base_model.model.lm_head.lora_A.weight"] = ("F32", [rank, d_in], _pack_f32_matrix([[0.01] * d_in for _ in range(rank)]))
    adapter_entries["base_model.model.lm_head.lora_B.weight"] = ("F32", [valid_vocab, rank], _pack_f32_matrix([[0.02] * rank for _ in range(valid_vocab)]))

    # Write direct_vllm_overrides.safetensors (BF16 gate.weight, F32 gate.bias, BF16 attn_norm.weight, BF16 norm.weight).
    ov_gate_w = _pack_bf16_matrix([[0.75 + 0.125 * r] * d_in for r in range(n_experts)])
    ov_gate_b = struct.pack(f"<{n_experts}f", 0.5, -0.25, 1.25, -0.75)
    ov_attn_n = _pack_bf16_matrix([[1.5 + 0.0625 * c for c in range(d_in)]])
    ov_final_n = _pack_bf16_matrix([[2.0 - 0.0625 * c for c in range(d_in)]])
    write_safetensors_raw(
        adapter_dir / DIRECT_VLLM_OVERRIDES_FILENAME,
        {
            "model.llm.layers.0.mlp.gate.weight": ("BF16", [n_experts, d_in], ov_gate_w),
            "model.llm.layers.0.mlp.gate.bias": ("F32", [n_experts], ov_gate_b),
            "model.llm.layers.0.attn_norm.weight": ("BF16", [d_in], ov_attn_n),
            "model.llm.norm.weight": ("BF16", [d_in], ov_final_n),
        },
        metadata={"format": "pt"},
    )
    write_safetensors_raw(adapter_dir / "adapter_model.safetensors", adapter_entries, metadata={"format": "pt"})
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": lora_alpha}), encoding="utf-8"
    )
    (adapter_dir / CT1_EXPORT_META_FILENAME).write_text(
        json.dumps({"target_num_passes": 1, "target_topk": 4, "prompt_template": "ct1_b64"}),
        encoding="utf-8",
    )

    (v5_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_src_bytes}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (v5_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "text_config": {
                    "num_hidden_layers": 24,
                    "num_experts_per_tok": 8,
                    "loop_config": {
                        "core_start": 6,
                        "core_end": 18,
                        "num_passes": 3,
                        "gate_rank": 64,
                        "is_varloop": False,
                    },
                },
                "mtp_config": {
                    "hidden_size": 2304,
                    "target_layer_ids": [5, 23, 41, 48],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Check direct key classifier invariants too.
    assert match_direct_vllm_key("model.llm.layers.0.mlp.gate.weight") == ("gate_weight", 0, "weight")
    assert match_direct_vllm_key("model.llm.layers.0.mlp.gate.bias") == ("gate_bias", 0, "bias")
    assert match_direct_vllm_key("model.llm.layers.0.attn_norm.weight") == ("attn_norm", 0, "weight")
    assert match_direct_vllm_key("model.llm.layers.0.mlp_norm.weight") == ("mlp_norm", 0, "weight")
    assert match_direct_vllm_key("model.llm.norm.weight") == ("final_norm", None, "weight")
    assert match_direct_vllm_key("model.llm.layers.0.mlp.experts.w13_weight") is None

    # Merge (reads target_num_passes=1, target_topk=4, prompt_template="ct1_b64" via ct1_export_meta.json + explicit args).
    report = merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=v5_dir,
        adapter_dir=adapter_dir,
        output_vllm_dir=out_dir,
        target_num_passes=1,
        target_topk=4,
        prompt_template="ct1_b64",
    )
    assert report["applied_direct_overrides"] == 4
    assert report["untouched_expert_tensors"] == 4
    assert report["target_num_passes"] == 1
    assert report["target_topk"] == 4
    assert report["prompt_template"] == "ct1_b64"
    assert report["mtp_target_layer_ids"] == [5, 11, 17, 24]

    # Verify config.json updates satisfy vLLM Inkling2DSparkConfig.from_target invariants!
    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["text_config"]["num_experts_per_tok"] == 4
    assert out_cfg["text_config"]["loop_config"]["num_passes"] == 1
    assert out_cfg["text_config"]["loop_config"]["is_varloop"] is True
    assert out_cfg["mtp_config"]["target_layer_ids"] == [5, 11, 17, 24]
    assert _read_target_passes_and_topk_from_config(out_dir) == (1, 4)

    # Verify wire_codec.json manifest.
    manifest = json.loads((out_dir / "wire_codec.json").read_text(encoding="utf-8"))
    assert manifest == {
        "wire_codec": "ct1",
        "prompt_template": "ct1_b64",
        "target_num_passes": 1,
        "target_topk": 4,
        "version": 1,
    }
    assert detect_model_wire_codec(out_dir) == "ct1"
    assert read_model_prompt_template(out_dir) == "ct1_b64"

    # Verify overridden tensors match exact override bytes & MXFP8 experts stay bit-identical!
    _, raw1, _ = read_safetensors_raw(out_dir / "model-00001-of-00003.safetensors")
    assert raw1["model.llm.layers.0.mlp.gate.weight"] == ov_gate_w
    assert raw1["model.llm.layers.0.mlp.gate.bias"] == ov_gate_b
    assert raw1["model.llm.layers.0.attn_norm.weight"] == ov_attn_n
    assert raw1["model.llm.layers.0.mlp.experts.w13_weight"] == expert_payloads["model.llm.layers.0.mlp.experts.w13_weight"]
    assert raw1["model.llm.layers.0.mlp.experts.w13_weight_scale"] == expert_payloads["model.llm.layers.0.mlp.experts.w13_weight_scale"]

    _, raw2, _ = read_safetensors_raw(out_dir / "model-00002-of-00003.safetensors")
    assert raw2["model.llm.layers.1.mlp.experts.w13_weight"] == expert_payloads["model.llm.layers.1.mlp.experts.w13_weight"]

    _, raw3, _ = read_safetensors_raw(out_dir / "model-00003-of-00003.safetensors")
    assert raw3["model.llm.norm.weight"] == ov_final_n

    # Verify 2-pass MTP target_layer_ids = [5, 17, 29, 36].
    out_dir_2p = tmp_path / "v5_ct1_2pass_k2"
    merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=v5_dir,
        adapter_dir=adapter_dir,
        output_vllm_dir=out_dir_2p,
        target_num_passes=2,
        target_topk=2,
        prompt_template="ct1_b64",
    )
    out_cfg_2p = json.loads((out_dir_2p / "config.json").read_text(encoding="utf-8"))
    assert out_cfg_2p["text_config"]["loop_config"]["num_passes"] == 2
    assert out_cfg_2p["text_config"]["loop_config"]["is_varloop"] is True
    assert out_cfg_2p["text_config"]["num_experts_per_tok"] == 2
    assert out_cfg_2p["mtp_config"]["target_layer_ids"] == [5, 17, 29, 36]

    # Verify dtype mismatch in direct override is strictly rejected.
    bad_adapter = tmp_path / "bad_adapter"
    bad_adapter.mkdir()
    write_safetensors_raw(bad_adapter / "adapter_model.safetensors", adapter_entries, metadata={"format": "pt"})
    (bad_adapter / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": lora_alpha}), encoding="utf-8")
    write_safetensors_raw(
        bad_adapter / DIRECT_VLLM_OVERRIDES_FILENAME,
        {"model.llm.layers.0.mlp.gate.bias": ("BF16", [n_experts], _pack_bf16_matrix([[0.1] * n_experts]))},
        metadata={"format": "pt"},
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        merge_ct1_lora_into_vllm_checkpoint(
            v5_vllm_dir=v5_dir,
            adapter_dir=bad_adapter,
            output_vllm_dir=tmp_path / "bad_out",
        )


def test_eval_bundle_train_splits_24_lang_curation_and_incremental_teacher_cache(tmp_path: Path) -> None:
    # 24 distinct languages including the 5 topup languages (ar, el, fa, hi, th) missing from multilingual_mix.
    langs_24 = [
        "en", "zh", "de", "fr", "es", "ja", "ko", "ru", "pt", "it", "nl", "pl",
        "tr", "sv", "cs", "uk", "vi", "id", "fi", "ar", "el", "fa", "hi", "th",
    ]
    assert len(langs_24) == 24

    sft_train_rows: list[dict[str, Any]] = []
    rl_train_rows: list[dict[str, Any]] = []

    # Add clean rows for all 24 languages (putting the 5 topup languages ONLY in eval_bundle train splits!).
    for idx, lang in enumerate(langs_24):
        rec = {
            "id": f"train_{lang}_{idx}",
            "doi": f"10.5000/train-{lang}-{idx}",
            "statement_language": lang,
            "source": "openalex_non_english" if lang != "en" else "openalex_published_en",
            "representation": "topup_multilingual/bare" if lang in ("ar", "el", "fa", "hi", "th") else "bare/train",
            "funding_statement": f"Supported in {lang} by Grant-{lang.upper()}-{idx:03d}.",
            "funders": [{"funder_name": f"Agency-{lang.upper()}", "awards": [{"award_ids": [f"G-{idx}"], "funding_scheme": [], "award_title": []}]}],
        }
        if idx % 2 == 0:
            sft_train_rows.append(rec)
        else:
            rl_train_rows.append(rec)

    # Empty-negative rows (both funders=[] and messages assistant "[]").
    sft_train_rows.append(
        {
            "id": "neg_sft_1",
            "statement_language": "en",
            "source": "verified_negative_en",
            "funding_statement": "The authors declare no competing financial interests or external funding.",
            "funders": [],
        }
    )
    rl_train_rows.append(
        {
            "id": "neg_rl_1",
            "statement_language": "ar",
            "source": "verified_negative_non_en",
            "messages": [
                {"role": "user", "content": "Extract funding information from the following statement:\n\nلم يتلق هذا البحث أي تمويل خارجي."},
                {"role": "assistant", "content": "[]"},
            ],
        }
    )
    # Long full-paper with_context row (>= 900 chars).
    sft_train_rows.append(
        {
            "id": "ctx_sft_1",
            "statement_language": "en",
            "representation": "with_context/train",
            "funding_statement": ("Background context paragraph. " * 35) + "Funded by ERC grant 998877.",
            "funders": [{"funder_name": "ERC", "awards": [{"award_ids": ["998877"], "funding_scheme": [], "award_title": []}]}],
        }
    )
    # Multi-funder assignment row.
    sft_train_rows.append(
        {
            "id": "assign_sft_1",
            "statement_language": "en",
            "source": "single_pass_ownership",
            "funding_statement": "Alice was funded by NIH R01-AA1 and Bob by NSF DMS-BB2.",
            "funders": [
                {"funder_name": "NIH", "awards": [{"award_ids": ["R01-AA1"], "funding_scheme": [], "award_title": []}]},
                {"funder_name": "NSF", "awards": [{"award_ids": ["DMS-BB2"], "funding_scheme": [], "award_title": []}]},
            ],
        }
    )
    # Degraded OCR row.
    rl_train_rows.append(
        {
            "id": "deg_rl_1",
            "statement_language": "de",
            "representation": "degraded/train",
            "funding_statement": "Gef0rdert durch DFG Pr0jekt 554433.",
            "funders": [{"funder_name": "DFG", "awards": [{"award_ids": ["554433"], "funding_scheme": [], "award_title": []}]}],
        }
    )
    # Deliberate leakage traps inside train splits colliding with held-out test/eval splits!
    sft_train_rows.append(
        {
            "id": "trap_text_1",
            "statement_language": "en",
            "funding_statement": "Held-out bare test statement must be blocked!",
            "funders": [],
        }
    )
    sft_train_rows.append(
        {
            "id": "trap_doi_1",
            "doi": "https://doi.org/10.9999/EVAL-FORBIDDEN",
            "statement_language": "en",
            "funding_statement": "Unique text but colliding eval DOI must be blocked!",
            "funders": [],
        }
    )
    rl_train_rows.append(
        {
            "id": "trap_rl_eval_1",
            "statement_language": "fr",
            "funding_statement": "Held-out rl_eval_train statement must be blocked!",
            "funders": [],
        }
    )

    bundle_tar = _make_eval_bundle_tar(
        tmp_path,
        {
            "splits/bare_test.jsonl": [
                {"id": "eval_bare_1", "funding_statement": "Held-out bare test statement must be blocked!"}
            ],
            "splits/sft_eval.jsonl": [
                {"id": "eval_sft_1", "doi": "10.9999/eval-forbidden", "funding_statement": "SFT eval held-out sentence."}
            ],
            "splits/rl_eval_train.jsonl": [
                {"id": "eval_rl_1", "funding_statement": "Held-out rl_eval_train statement must be blocked!"}
            ],
            "splits/sft_train.jsonl": sft_train_rows,
            "splits/rl_train.jsonl.gz": rl_train_rows,
        },
    )

    arxiv_dir = tmp_path / "arxiv_data"
    arxiv_dir.mkdir()
    _write_arxiv_parquet(
        arxiv_dir / "shard-00000.parquet",
        [{"arxiv_id": "2401.00001v1", "doc_id": "b0", "predicted_statements": ["Benchmark shard-0 sentence."]}],
    )
    _write_arxiv_parquet(
        arxiv_dir / "shard-00002.parquet",
        [{"arxiv_id": "2405.88888v1", "doc_id": "d2_1", "predicted_statements": ["Disjoint ArXiv shard-2 grant."]}],
    )

    # Empty multilingual_mix dir (verifying all 24 languages + empty + context came cleanly from eval_bundle!).
    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()

    guard = LeakageGuard.from_eval_and_benchmark(bundle_tar, arxiv_dir / "shard-00000.parquet")
    pool, report = curate_disjoint_pool(
        guard=guard,
        multilingual_mix_dir=mix_dir,
        arxiv_parquet_dir=arxiv_dir,
        eval_bundle=bundle_tar,
        max_samples=100,
        arxiv_target=5,
        arxiv_shards=("shard-00002.parquet",),
    )

    assert report["distinct_languages"] == 24
    for topup_lang in ("ar", "el", "fa", "hi", "th"):
        assert topup_lang in report["by_language"]
    assert report["empty_hint_count"] >= 2
    assert "with_context" in report["by_source_bucket"]
    assert "assignment" in report["by_source_bucket"]
    assert "degraded" in report["by_source_bucket"]
    assert "arxiv_prod" in report["by_source_bucket"]
    assert report["leakage_audit"]["stmt_sha256_overlaps"] == 0
    assert report["leakage_audit"]["paper_key_overlaps"] == 0
    stmts = {r["statement"] for r in pool}
    assert "Held-out bare test statement must be blocked!" not in stmts
    assert "Unique text but colliding eval DOI must be blocked!" not in stmts
    assert "Held-out rl_eval_train statement must be blocked!" not in stmts

    # --- Incremental --reuse-teacher-cache delta-only teacher labeling ---
    cache_dir = tmp_path / "prev_teacher_cache"
    cache_dir.mkdir()
    pre_cached_items = pool[:10]
    uncached_expected = {r["statement"] for r in pool[10:]}

    cached_rows = [
        {
            "statement": r["statement"],
            "ct1_target": '[["CachedFunder","C-1"]]',
            "teacher_json": '[{"funder_name":"CachedFunder","awards":[{"award_ids":["C-1"],"funding_scheme":[],"award_title":[]}]}]',
            "source_bucket": r["source_bucket"],
            "statement_language": r["statement_language"],
            "teacher_prompt_tokens": 100,
            "teacher_completion_tokens": 20,
            "n_funders": 1,
        }
        for r in pre_cached_items
    ]
    # Add 1 leaked row and 1 malformed CT1 row to cache to prove filtering works!
    cached_rows.append(
        {
            "statement": "Held-out bare test statement must be blocked!",
            "ct1_target": "[]",
            "teacher_json": "[]",
            "n_funders": 0,
        }
    )
    cached_rows.append(
        {
            "statement": "Corrupted CT1 cached statement.",
            "ct1_target": '{"not":"a_ct1_array"}',
            "teacher_json": "[]",
            "n_funders": 0,
        }
    )
    (cache_dir / "ct1_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cached_rows) + "\n",
        encoding="utf-8",
    )

    seen_by_teacher: list[str] = []

    class _DeltaCountingBackend:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                gens: list[RawGeneration] = []
                for req in batch.requests:
                    seen_by_teacher.append(req.statement)
                    raw = (
                        "<|message_model|><|content_text|>"
                        '[{"funder_name":"DeltaFunder","awards":[{"award_ids":["D-1"],'
                        '"funding_scheme":[],"award_title":[]}]}]'
                        "<|end_message|>"
                    )
                    gens.append(
                        RawGeneration(
                            unique_idx=req.unique_idx,
                            raw_text=raw,
                            error=None,
                            stop_reason="stop",
                            latency_ms=1.0,
                            prompt_tokens=req.prompt_token_count,
                            completion_tokens=25,
                        )
                    )
                yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 100.0, 0.1)

    work1 = tmp_path / "work_delta"
    stats1 = run_v5_teacher_labeling(
        pool_records=pool,
        v5_vllm_dir=tmp_path,
        work_dir=work1,
        guard=guard,
        reuse_teacher_cache_dir=cache_dir,
        backend_override=_DeltaCountingBackend(),
        token_encoder_override=_FakePromptEncoder(),
    )
    assert stats1["teacher_engine_opened"] is True
    assert stats1["cache_hits"] == 10
    assert stats1["cache_misses_labeled"] == len(pool) - 10
    assert stats1["cache_rejected_leakage"] == 1
    assert stats1["cache_rejected_bijection"] == 1
    assert set(seen_by_teacher) == uncached_expected
    assert stats1["kept"] == len(pool)

    # When 0 uncached statements remain, teacher backend MUST NOT be opened at all!
    class _MustNotOpenBackend:
        def open(self) -> None:
            raise AssertionError("vLLM teacher engine must NOT open when 0 uncached statements remain!")

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            raise AssertionError("generate_windows must not be called")

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 0.0, 0.0)

    work2 = tmp_path / "work_all_cached"
    stats2 = run_v5_teacher_labeling(
        pool_records=pool,
        v5_vllm_dir=tmp_path,
        work_dir=work2,
        guard=guard,
        reuse_teacher_cache_dir=work1,
        backend_override=_MustNotOpenBackend(),
        token_encoder_override=_FakePromptEncoder(),
    )
    assert stats2["teacher_engine_opened"] is False
    assert stats2["cache_hits"] == len(pool)
    assert stats2["cache_misses_labeled"] == 0
    assert stats2["kept"] == len(pool)


def test_benchmark_prod_1000_disjoint_warmup_ct1_b64_and_config_helpers(tmp_path: Path) -> None:
    # 1. Verify gradient checkpointing auto policy & HF config helper.
    h200_bytes = 140 * (1024**3)
    a100_bytes = 80 * (1024**3)
    assert resolve_gradient_checkpointing_mode("auto", target_num_passes=1, max_seq_len=1280, micro_batch_size=8, gpu_memory_bytes=h200_bytes) is False
    assert resolve_gradient_checkpointing_mode("auto", target_num_passes=2, max_seq_len=1280, micro_batch_size=8, gpu_memory_bytes=h200_bytes) is True
    assert resolve_gradient_checkpointing_mode("auto", target_num_passes=1, max_seq_len=2048, micro_batch_size=8, gpu_memory_bytes=h200_bytes) is True
    assert resolve_gradient_checkpointing_mode("auto", target_num_passes=1, max_seq_len=1280, micro_batch_size=8, gpu_memory_bytes=a100_bytes) is True
    assert resolve_gradient_checkpointing_mode("true", target_num_passes=1, max_seq_len=512, micro_batch_size=2, gpu_memory_bytes=h200_bytes) is True
    assert resolve_gradient_checkpointing_mode("false", target_num_passes=3, max_seq_len=2048, micro_batch_size=8, gpu_memory_bytes=a100_bytes) is False

    fake_text_cfg = types.SimpleNamespace(
        num_experts_per_tok=8,
        loop_config={"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False},
    )
    fake_hf_cfg = types.SimpleNamespace(text_config=fake_text_cfg)
    configure_hf_config_for_ct1_distill(fake_hf_cfg, target_num_passes=1, target_topk=4)
    assert fake_text_cfg.num_experts_per_tok == 4
    assert fake_text_cfg.loop_config["num_passes"] == 1
    assert fake_text_cfg.loop_config["is_varloop"] is True

    # 2. Verify benchmark_prod_1000 uses disjoint warmup + ct1_b64 template + reports cold raw & dedup metrics.
    model_dir = tmp_path / "ct1_model"
    model_dir.mkdir()
    (model_dir / "wire_codec.json").write_text(
        json.dumps({"wire_codec": "ct1", "prompt_template": "ct1_b64", "target_num_passes": 1, "target_topk": 4, "version": 1}),
        encoding="utf-8",
    )
    bench_pq = tmp_path / "shard-00000.parquet"
    # 10 timed rows (with 2 duplicates -> 8 unique) + 6 strictly disjoint warmup rows.
    rows = [
        {"arxiv_id": f"2401.{i:05d}v1", "doc_id": f"t{i}", "predicted_statements": [f"Timed grant {i % 8}."]}
        for i in range(10)
    ] + [
        {"arxiv_id": f"2401.{100 + i:05d}v1", "doc_id": f"w{i}", "predicted_statements": [f"Warmup grant {i}."]}
        for i in range(6)
    ]
    _write_arxiv_parquet(bench_pq, rows)

    seen_batches: list[list[tuple[str, tuple[int, ...]]]] = []

    class _MockBenchBackend:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                seen_batches.append([(r.statement, tuple(r.prompt.token_ids)) for r in batch.requests])
                gens = [
                    RawGeneration(
                        unique_idx=r.unique_idx,
                        raw_text='[["NSF","G-1"]]',
                        error=None,
                        stop_reason="stop",
                        latency_ms=0.5,
                        prompt_tokens=r.prompt_token_count,
                        completion_tokens=8,
                    )
                    for r in batch.requests
                ]
                yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 1000.0, 0.1)

    metrics = benchmark_prod_1000(
        model_dir=model_dir,
        benchmark_parquet=bench_pq,
        max_rows=10,
        warmup_statements=6,
        backend_override=_MockBenchBackend(),
        token_encoder_override=_FakePromptEncoder(),
    )
    assert metrics["wire_codec"] == "ct1"
    assert metrics["prompt_template"] == "ct1_b64"
    assert metrics["warmup_disjoint"] is True
    assert metrics["warmup_statements"] == 6
    assert metrics["raw_statements"] == 10
    assert metrics["unique_statements"] == 8
    assert metrics["cold_raw_stmts_per_sec"] > 0.0
    assert metrics["cold_dedup_stmts_per_sec"] > 0.0
    assert metrics["warm_dedup_stmts_per_sec"] > 0.0
    assert metrics["schema_valid_rate"] == 1.0

    # Verify 3 passes ran (warmup, cold timed, warm dedup) and warmup had zero overlap with timed!
    assert len(seen_batches) == 3
    warmup_stmts = {s for s, _ in seen_batches[0]}
    timed_stmts = {s for s, _ in seen_batches[1]}
    assert warmup_stmts.isdisjoint(timed_stmts)
    # Every prompt submitted used exact 64-token ct1_b64 static prefix!
    for _, p_ids in seen_batches[1]:
        assert p_ids[:64] == INKLING_CT1_STATIC_PREFIX_64


def test_build_lora_vllm_delta_map_ignores_saved_base_embedding_weights() -> None:
    keys = [
        "base_model.model.lm_head.base_layer.weight",
        "base_model.model.model.language_model.embed_tokens.weight",
        "base_model.model.lm_head.lora_A.weight",
        "base_model.model.lm_head.lora_B.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.default.weight",
    ]
    delta_map = build_lora_vllm_delta_map(keys)
    assert delta_map == {
        "model.llm.layers.0.attn.wq_du.weight": (
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.default.weight",
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.default.weight",
        ),
        "model.llm.unembed.weight": (
            "base_model.model.lm_head.lora_A.weight",
            "base_model.model.lm_head.lora_B.weight",
        ),
    }


def test_extract_statement_prefers_messages_and_guards_bare_funding_statement() -> None:
    rec = {
        "funding_statement": "Supported by NSF 1234567.",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": (
                    "Extract funding information from the following statement:\n\n"
                    "Section 7. Acknowledgments. Supported by NSF 1234567. Conflict of interest none."
                ),
            },
        ],
    }
    assert (
        extract_statement_from_record(rec, prefer_full_text=True)
        == "Section 7. Acknowledgments. Supported by NSF 1234567. Conflict of interest none."
    )
    assert (
        extract_statement_from_record(rec, prefer_messages=True)
        == "Section 7. Acknowledgments. Supported by NSF 1234567. Conflict of interest none."
    )
    assert extract_statement_from_record(rec) == "Supported by NSF 1234567."

    guard = LeakageGuard()
    guard.add_forbidden_statement("Supported by NSF 1234567.")
    allowed, reason = guard.is_allowed(
        "Section 7. Acknowledgments. Supported by NSF 1234567. Conflict of interest none.",
        rec,
    )
    assert not allowed
    assert reason == "stmt_sha256_overlap"


def _unpack_f32_matrix(raw: bytes, rows: int, cols: int) -> list[list[float]]:
    vals = struct.unpack(f"<{rows * cols}f", raw)
    return [list(vals[r * cols : (r + 1) * cols]) for r in range(rows)]


def _matmul_2d(b_mat: Sequence[Sequence[float]], a_mat: Sequence[Sequence[float]], scale: float = 1.0) -> list[list[float]]:
    rows = len(b_mat)
    rank = len(a_mat)
    cols = len(a_mat[0])
    return [
        [scale * sum(b_mat[r][k] * a_mat[k][c] for k in range(rank)) for c in range(cols)]
        for r in range(rows)
    ]


def _pack_expert_paramwrapper(
    a_3d: Sequence[Sequence[Sequence[float]]],
    b_3d: Sequence[Sequence[Sequence[float]]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Pack (E, r, cols) and (E, rows, r) into ParamWrapper (E*r, cols) and (rows, r*E) matrices."""
    experts = len(a_3d)
    rank = len(a_3d[0])
    rows = len(b_3d[0])
    a_flat = [list(a_3d[e][k]) for e in range(experts) for k in range(rank)]
    b_flat = [
        [b_3d[e][r][k] for k in range(rank) for e in range(experts)]
        for r in range(rows)
    ]
    return a_flat, b_flat


def _unpack_expert_paramwrapper(
    a_2d: Sequence[Sequence[float]],
    b_2d: Sequence[Sequence[float]],
    *,
    experts: int,
    rank: int,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Mirror merge_mxfp8_expert_lora lines 718-725: A -> (E, r, cols), B -> (E, rows, r)."""
    rows = len(b_2d)
    a_3d = [[list(a_2d[e * rank + k]) for k in range(rank)] for e in range(experts)]
    b_3d = [
        [[b_2d[r][k * experts + e] for k in range(rank)] for r in range(rows)]
        for e in range(experts)
    ]
    return a_3d, b_3d


def test_blend_ct1_lora_adapters_exact_soup_dense_experts_overrides_and_torch_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact rank-concatenated LoRA soup across dense, ParamWrapper w2/w13 experts, overrides, and torch path."""
    adapter_a = tmp_path / "adapter_a"
    adapter_b = tmp_path / "adapter_b"
    soup_py = tmp_path / "soup_py"
    soup_torch = tmp_path / "soup_torch"
    adapter_a.mkdir()
    adapter_b.mkdir()

    r_a, alpha_a = 4, 4.0   # mult_a = 1.0
    r_b, alpha_b = 6, 12.0  # mult_b = 2.0
    mult_a = alpha_a / r_a
    mult_b = alpha_b / r_b
    weight_b = 0.55
    weight_a = 1.0 - weight_b

    d_in, d_out = 8, 6
    valid_vocab, padded_vocab = 12, 16
    n_experts_gate = 4
    E, I_exp, H_exp = 2, 3, 32

    entries_a: dict[str, tuple[str, Sequence[int], bytes]] = {}
    entries_b: dict[str, tuple[str, Sequence[int], bytes]] = {}
    dense_mats_a: dict[str, tuple[list[list[float]], list[list[float]]]] = {}
    dense_mats_b: dict[str, tuple[list[list[float]], list[list[float]]]] = {}

    for p_idx, (vllm_proj, hf_proj) in enumerate(ATTENTION_TARGETS):
        a_key = f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_A.weight"
        b_key = f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_B.weight"
        a_mat_a = [[0.04 * (k + 1) - 0.01 * c + 0.02 * p_idx for c in range(d_in)] for k in range(r_a)]
        b_mat_a = [[0.03 * (r + 1) + 0.02 * k - 0.01 * p_idx for k in range(r_a)] for r in range(d_out)]
        a_mat_b = [[-0.03 * (k + 1) + 0.015 * c + 0.01 * p_idx for c in range(d_in)] for k in range(r_b)]
        b_mat_b = [[0.025 * (r + 1) - 0.015 * k + 0.02 * p_idx for k in range(r_b)] for r in range(d_out)]
        entries_a[a_key] = ("F32", [r_a, d_in], _pack_f32_matrix(a_mat_a))
        entries_a[b_key] = ("F32", [d_out, r_a], _pack_f32_matrix(b_mat_a))
        entries_b[a_key] = ("F32", [r_b, d_in], _pack_f32_matrix(a_mat_b))
        entries_b[b_key] = ("F32", [d_out, r_b], _pack_f32_matrix(b_mat_b))
        vllm_k = f"model.llm.layers.0.attn.{vllm_proj}.weight"
        dense_mats_a[vllm_k] = (a_mat_a, b_mat_a)
        dense_mats_b[vllm_k] = (a_mat_b, b_mat_b)

    head_a_a = [[0.02 * (k + 1) + 0.005 * c for c in range(d_in)] for k in range(r_a)]
    head_b_a = [[0.04 * (r + 1) - 0.01 * k for k in range(r_a)] for r in range(valid_vocab)]
    head_a_b = [[-0.015 * (k + 1) + 0.01 * c for c in range(d_in)] for k in range(r_b)]
    head_b_b = [[0.03 * (r + 1) + 0.008 * k for k in range(r_b)] for r in range(valid_vocab)]
    entries_a["base_model.model.lm_head.lora_A.weight"] = ("F32", [r_a, d_in], _pack_f32_matrix(head_a_a))
    entries_a["base_model.model.lm_head.lora_B.weight"] = ("F32", [valid_vocab, r_a], _pack_f32_matrix(head_b_a))
    entries_b["base_model.model.lm_head.lora_A.weight"] = ("F32", [r_b, d_in], _pack_f32_matrix(head_a_b))
    entries_b["base_model.model.lm_head.lora_B.weight"] = ("F32", [valid_vocab, r_b], _pack_f32_matrix(head_b_b))
    dense_mats_a["model.llm.unembed.weight"] = (head_a_a, head_b_a)
    dense_mats_b["model.llm.unembed.weight"] = (head_a_b, head_b_b)

    # ParamWrapper 3D expert LoRA for w13 (gate_up_proj: rows=2*I_exp, cols=H_exp) and w2 (down_proj: rows=d_out, cols=H_exp).
    w13_a_key = "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"
    w13_b_key = "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight"
    w2_a_key = "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight"
    w2_b_key = "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight"

    a13_a_3d = [
        [[0.03 * (e + 1) + 0.01 * (k + 1) - 0.002 * c for c in range(H_exp)] for k in range(r_a)]
        for e in range(E)
    ]
    b13_a_3d = [
        [
            [(0.05 + 0.02 * row) * (e + 1) + 0.01 * k if row < I_exp else -(0.04 + 0.015 * (row - I_exp)) * (e + 1) - 0.01 * k for k in range(r_a)]
            for row in range(2 * I_exp)
        ]
        for e in range(E)
    ]
    a13_b_3d = [
        [[-0.02 * (e + 1) + 0.015 * (k + 1) + 0.001 * c for c in range(H_exp)] for k in range(r_b)]
        for e in range(E)
    ]
    b13_b_3d = [
        [
            [(0.03 + 0.01 * row) * (e + 1) - 0.005 * k if row < I_exp else -(0.06 + 0.01 * (row - I_exp)) * (e + 1) + 0.005 * k for k in range(r_b)]
            for row in range(2 * I_exp)
        ]
        for e in range(E)
    ]
    a13_a_2d, b13_a_2d = _pack_expert_paramwrapper(a13_a_3d, b13_a_3d)
    a13_b_2d, b13_b_2d = _pack_expert_paramwrapper(a13_b_3d, b13_b_3d)
    entries_a[w13_a_key] = ("F32", [E * r_a, H_exp], _pack_f32_matrix(a13_a_2d))
    entries_a[w13_b_key] = ("F32", [2 * I_exp, r_a * E], _pack_f32_matrix(b13_a_2d))
    entries_b[w13_a_key] = ("F32", [E * r_b, H_exp], _pack_f32_matrix(a13_b_2d))
    entries_b[w13_b_key] = ("F32", [2 * I_exp, r_b * E], _pack_f32_matrix(b13_b_2d))

    a2_a_3d = [
        [[0.02 * (e + 1) - 0.008 * k + 0.003 * c for c in range(H_exp)] for k in range(r_a)]
        for e in range(E)
    ]
    b2_a_3d = [
        [[0.04 * (row + 1) + 0.01 * k * (e + 1) for k in range(r_a)] for row in range(d_out)]
        for e in range(E)
    ]
    a2_b_3d = [
        [[0.015 * (e + 1) + 0.007 * k - 0.002 * c for c in range(H_exp)] for k in range(r_b)]
        for e in range(E)
    ]
    b2_b_3d = [
        [[-0.02 * (row + 1) + 0.012 * k * (e + 1) for k in range(r_b)] for row in range(d_out)]
        for e in range(E)
    ]
    a2_a_2d, b2_a_2d = _pack_expert_paramwrapper(a2_a_3d, b2_a_3d)
    a2_b_2d, b2_b_2d = _pack_expert_paramwrapper(a2_b_3d, b2_b_3d)
    entries_a[w2_a_key] = ("F32", [E * r_a, H_exp], _pack_f32_matrix(a2_a_2d))
    entries_a[w2_b_key] = ("F32", [d_out, r_a * E], _pack_f32_matrix(b2_a_2d))
    entries_b[w2_a_key] = ("F32", [E * r_b, H_exp], _pack_f32_matrix(a2_b_2d))
    entries_b[w2_b_key] = ("F32", [d_out, r_b * E], _pack_f32_matrix(b2_b_2d))

    write_safetensors_raw(adapter_a / "adapter_model.safetensors", entries_a, metadata={"format": "pt"})
    write_safetensors_raw(adapter_b / "adapter_model.safetensors", entries_b, metadata={"format": "pt"})
    (adapter_a / "adapter_config.json").write_text(json.dumps({"r": r_a, "lora_alpha": alpha_a}), encoding="utf-8")
    (adapter_b / "adapter_config.json").write_text(json.dumps({"r": r_b, "lora_alpha": alpha_b}), encoding="utf-8")
    export_meta_b = {"target_num_passes": 1, "target_topk": 4, "prompt_template": "ct1_b64"}
    (adapter_b / CT1_EXPORT_META_FILENAME).write_text(json.dumps(export_meta_b), encoding="utf-8")

    # Direct router + norm overrides in both adapters.
    ov_gw_a_mat = [[0.5 + 0.1 * r + 0.02 * c for c in range(d_in)] for r in range(n_experts_gate)]
    ov_gw_b_mat = [[1.0 - 0.05 * r + 0.03 * c for c in range(d_in)] for r in range(n_experts_gate)]
    ov_gb_a = [0.2, -0.4, 0.8, -0.1]
    ov_gb_b = [-0.6, 0.5, -0.2, 0.9]
    ov_norm_a = [1.0 + 0.05 * c for c in range(d_in)]
    ov_norm_b = [1.5 - 0.02 * c for c in range(d_in)]

    ov_gw_a_bytes = _pack_bf16_matrix(ov_gw_a_mat)
    ov_gw_b_bytes = _pack_bf16_matrix(ov_gw_b_mat)
    ov_norm_a_bytes = _pack_bf16_matrix([ov_norm_a])
    ov_norm_b_bytes = _pack_bf16_matrix([ov_norm_b])
    write_safetensors_raw(
        adapter_a / DIRECT_VLLM_OVERRIDES_FILENAME,
        {
            "model.llm.layers.0.mlp.gate.weight": ("BF16", [n_experts_gate, d_in], ov_gw_a_bytes),
            "model.llm.layers.0.mlp.gate.bias": ("F32", [n_experts_gate], struct.pack(f"<{n_experts_gate}f", *ov_gb_a)),
            "model.llm.norm.weight": ("BF16", [d_in], ov_norm_a_bytes),
        },
        metadata={"format": "pt"},
    )
    write_safetensors_raw(
        adapter_b / DIRECT_VLLM_OVERRIDES_FILENAME,
        {
            "model.llm.layers.0.mlp.gate.weight": ("BF16", [n_experts_gate, d_in], ov_gw_b_bytes),
            "model.llm.layers.0.mlp.gate.bias": ("F32", [n_experts_gate], struct.pack(f"<{n_experts_gate}f", *ov_gb_b)),
            "model.llm.norm.weight": ("BF16", [d_in], ov_norm_b_bytes),
        },
        metadata={"format": "pt"},
    )

    # 1. Pure-Python soup blend.
    report = blend_ct1_lora_adapters(
        adapter_a_dir=adapter_a,
        adapter_b_dir=adapter_b,
        output_adapter_dir=soup_py,
        weight_b=weight_b,
        force_pure_python=True,
    )
    r_out = r_a + r_b
    assert report["r_out"] == r_out
    assert report["alpha_out"] == 20
    assert report["dense_lora_targets"] == 7
    assert report["expert_lora_targets"] == 2
    assert report["blended_direct_overrides"] == 3
    assert json.loads((soup_py / "adapter_config.json").read_text(encoding="utf-8")) == {
        "r": r_out,
        "lora_alpha": 20,
    }
    assert json.loads((soup_py / CT1_EXPORT_META_FILENAME).read_text(encoding="utf-8")) == export_meta_b

    soup_meta, soup_raw, _ = read_safetensors_raw(soup_py / "adapter_model.safetensors")
    mult_out = float(report["mult_out"])

    # Verify exact FP32 dense LoRA deltas: mult_out * (B_out @ A_out) == (1 - w)*Delta_a + w*Delta_b < 1e-5.
    dense_map = build_lora_vllm_delta_map(soup_meta.keys())
    for vllm_key, (a_key, b_key) in dense_map.items():
        assert soup_meta[a_key]["dtype"] == "F32"
        assert soup_meta[b_key]["dtype"] == "F32"
        a_out = _unpack_f32_matrix(soup_raw[a_key], soup_meta[a_key]["shape"][0], soup_meta[a_key]["shape"][1])
        b_out = _unpack_f32_matrix(soup_raw[b_key], soup_meta[b_key]["shape"][0], soup_meta[b_key]["shape"][1])
        got_delta = _matmul_2d(b_out, a_out, scale=mult_out)

        a_a, b_a = dense_mats_a[vllm_key]
        a_b, b_b = dense_mats_b[vllm_key]
        delta_a = _matmul_2d(b_a, a_a, scale=mult_a)
        delta_b = _matmul_2d(b_b, a_b, scale=mult_b)
        for r in range(len(got_delta)):
            for c in range(len(got_delta[0])):
                exp = weight_a * delta_a[r][c] + weight_b * delta_b[r][c]
                assert abs(got_delta[r][c] - exp) < 1e-5

    # Verify exact ParamWrapper 3D expert LoRA deltas on BOTH w2_weight and interleaved w13_weight!
    assert soup_meta[w2_a_key]["shape"] == [E * r_out, H_exp]
    assert soup_meta[w2_b_key]["shape"] == [d_out, r_out * E]
    a2_out_3d, b2_out_3d = _unpack_expert_paramwrapper(
        _unpack_f32_matrix(soup_raw[w2_a_key], E * r_out, H_exp),
        _unpack_f32_matrix(soup_raw[w2_b_key], d_out, r_out * E),
        experts=E,
        rank=r_out,
    )
    for e in range(E):
        got_e = _matmul_2d(b2_out_3d[e], a2_out_3d[e], scale=mult_out)
        exp_a = _matmul_2d(b2_a_3d[e], a2_a_3d[e], scale=mult_a)
        exp_b = _matmul_2d(b2_b_3d[e], a2_b_3d[e], scale=mult_b)
        for r in range(d_out):
            for c in range(H_exp):
                assert abs(got_e[r][c] - (weight_a * exp_a[r][c] + weight_b * exp_b[r][c])) < 1e-5

    assert soup_meta[w13_a_key]["shape"] == [E * r_out, H_exp]
    assert soup_meta[w13_b_key]["shape"] == [2 * I_exp, r_out * E]
    a13_out_3d, b13_out_3d = _unpack_expert_paramwrapper(
        _unpack_f32_matrix(soup_raw[w13_a_key], E * r_out, H_exp),
        _unpack_f32_matrix(soup_raw[w13_b_key], 2 * I_exp, r_out * E),
        experts=E,
        rank=r_out,
    )
    for e in range(E):
        got_w1 = _matmul_2d(b13_out_3d[e][:I_exp], a13_out_3d[e], scale=mult_out)
        got_w3 = _matmul_2d(b13_out_3d[e][I_exp:], a13_out_3d[e], scale=mult_out)
        exp_w1_a = _matmul_2d(b13_a_3d[e][:I_exp], a13_a_3d[e], scale=mult_a)
        exp_w1_b = _matmul_2d(b13_b_3d[e][:I_exp], a13_b_3d[e], scale=mult_b)
        exp_w3_a = _matmul_2d(b13_a_3d[e][I_exp:], a13_a_3d[e], scale=mult_a)
        exp_w3_b = _matmul_2d(b13_b_3d[e][I_exp:], a13_b_3d[e], scale=mult_b)
        for j in range(I_exp):
            for c in range(H_exp):
                assert abs(got_w1[j][c] - (weight_a * exp_w1_a[j][c] + weight_b * exp_w1_b[j][c])) < 1e-5
                assert abs(got_w3[j][c] - (weight_a * exp_w3_a[j][c] + weight_b * exp_w3_b[j][c])) < 1e-5

    # Verify blended direct_vllm_overrides.safetensors.
    ov_meta, ov_raw, _ = read_safetensors_raw(soup_py / DIRECT_VLLM_OVERRIDES_FILENAME)
    got_gb = struct.unpack(f"<{n_experts_gate}f", ov_raw["model.llm.layers.0.mlp.gate.bias"])
    for idx in range(n_experts_gate):
        assert got_gb[idx] == pytest.approx(weight_a * ov_gb_a[idx] + weight_b * ov_gb_b[idx], abs=1e-6)
    gw_a_bf16 = _unpack_bf16_matrix(ov_gw_a_bytes, n_experts_gate, d_in)
    gw_b_bf16 = _unpack_bf16_matrix(ov_gw_b_bytes, n_experts_gate, d_in)
    got_gw = _unpack_bf16_matrix(ov_raw["model.llm.layers.0.mlp.gate.weight"], n_experts_gate, d_in)
    for r in range(n_experts_gate):
        for c in range(d_in):
            exp_bf16 = _bf16_u16_to_f32(_f32_to_bf16_u16(weight_a * gw_a_bf16[r][c] + weight_b * gw_b_bf16[r][c]))
            assert got_gw[r][c] == exp_bf16

    # 2. Verify torch branch of blend_ct1_lora_adapters produces identical safetensors bytes!
    class _MiniTensor:
        def __init__(self, data: list[float], shape: tuple[int, ...], dtype: str) -> None:
            self._data = list(data)
            self.shape = tuple(int(d) for d in shape)
            self.dtype = dtype

        @property
        def ndim(self) -> int:
            return len(self.shape)

        def to(self, dtype: str) -> _MiniTensor:
            if dtype == "F32":
                return _MiniTensor([float(v) for v in self._data], self.shape, "F32")
            if dtype == "BF16":
                return _MiniTensor([_bf16_u16_to_f32(_f32_to_bf16_u16(v)) for v in self._data], self.shape, "BF16")
            raise ValueError(dtype)

        def float(self) -> _MiniTensor:
            return self.to("F32")

        def view(self, *dims: int) -> _MiniTensor:
            return _MiniTensor(self._data, tuple(int(d) for d in dims), self.dtype)

        def reshape(self, *dims: int) -> _MiniTensor:
            return self.view(*dims)

        def contiguous(self) -> _MiniTensor:
            return self

        def isfinite(self) -> _MiniTensor:
            return _MiniTensor([1.0 if math.isfinite(v) else 0.0 for v in self._data], self.shape, "BOOL")

        def all(self) -> bool:
            return all(v != 0.0 for v in self._data)

        def __mul__(self, scalar: float) -> _MiniTensor:
            return _MiniTensor([v * float(scalar) for v in self._data], self.shape, self.dtype)

        def __add__(self, other: _MiniTensor) -> _MiniTensor:
            assert self.shape == other.shape
            return _MiniTensor([a + b for a, b in zip(self._data, other._data, strict=True)], self.shape, self.dtype)

    import math

    def _mini_cat(tensors: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
        rank_t = tensors[0].ndim
        if dim < 0:
            dim += rank_t
        outer = 1
        for s in tensors[0].shape[:dim]:
            outer *= s
        inner = 1
        for s in tensors[0].shape[dim + 1 :]:
            inner *= s
        out_data: list[float] = []
        for o in range(outer):
            for t in tensors:
                chunk = t.shape[dim] * inner
                start = o * chunk
                out_data.extend(t._data[start : start + chunk])
        new_shape = list(tensors[0].shape)
        new_shape[dim] = sum(t.shape[dim] for t in tensors)
        return _MiniTensor(out_data, tuple(new_shape), tensors[0].dtype)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "F32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "BF16"  # type: ignore[attr-defined]
    fake_torch.cat = _mini_cat  # type: ignore[attr-defined]

    class _MiniSafeOpen:
        def __init__(self, path: Path, framework: str = "pt", device: str = "cpu") -> None:
            self._meta, self._raw, _ = read_safetensors_raw(Path(path))

        def __enter__(self) -> _MiniSafeOpen:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def keys(self) -> list[str]:
            return list(self._meta.keys())

        def get_tensor(self, key: str) -> _MiniTensor:
            info = self._meta[key]
            raw = self._raw[key]
            dtype = info["dtype"]
            if dtype == "F32":
                vals = list(struct.unpack(f"<{len(raw) // 4}f", raw))
            elif dtype == "BF16":
                vals = [_bf16_u16_to_f32(u) for u in struct.unpack(f"<{len(raw) // 2}H", raw)]
            else:
                raise ValueError(dtype)
            return _MiniTensor(vals, tuple(info["shape"]), dtype)

    def _mini_save_file(tensors: dict[str, _MiniTensor], path: Path, metadata: dict[str, str] | None = None) -> None:
        packed: dict[str, tuple[str, Sequence[int], bytes]] = {}
        for k, t in tensors.items():
            if t.dtype == "F32":
                raw = struct.pack(f"<{len(t._data)}f", *t._data)
            elif t.dtype == "BF16":
                raw = struct.pack(f"<{len(t._data)}H", *[_f32_to_bf16_u16(v) for v in t._data])
            else:
                raise ValueError(t.dtype)
            packed[k] = (t.dtype, list(t.shape), raw)
        write_safetensors_raw(Path(path), packed, metadata=metadata)

    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = _MiniSafeOpen  # type: ignore[attr-defined]
    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.save_file = _mini_save_file  # type: ignore[attr-defined]

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", fake_torch)
        mp.setitem(sys.modules, "safetensors", fake_st)
        mp.setitem(sys.modules, "safetensors.torch", fake_st_torch)
        report_t = blend_ct1_lora_adapters(
            adapter_a_dir=adapter_a,
            adapter_b_dir=adapter_b,
            output_adapter_dir=soup_torch,
            weight_b=weight_b,
            force_pure_python=False,
        )
    assert report_t["backend"] == "torch"
    assert (soup_torch / "adapter_model.safetensors").read_bytes() == (soup_py / "adapter_model.safetensors").read_bytes()
    assert (soup_torch / DIRECT_VLLM_OVERRIDES_FILENAME).read_bytes() == (soup_py / DIRECT_VLLM_OVERRIDES_FILENAME).read_bytes()

    # 3. End-to-end pure-CPU merge of blended dense + direct overrides onto v5 shard matches exact BF16 target.
    dense_a_dir = tmp_path / "dense_a"
    dense_b_dir = tmp_path / "dense_b"
    dense_soup = tmp_path / "dense_soup"
    v5_dir = tmp_path / "v5_base"
    out_vllm = tmp_path / "out_soup_vllm"
    for d in (dense_a_dir, dense_b_dir, v5_dir):
        d.mkdir()
    dense_only_a = {k: v for k, v in entries_a.items() if ".mlp.experts" not in k}
    dense_only_b = {k: v for k, v in entries_b.items() if ".mlp.experts" not in k}
    write_safetensors_raw(dense_a_dir / "adapter_model.safetensors", dense_only_a, metadata={"format": "pt"})
    write_safetensors_raw(dense_b_dir / "adapter_model.safetensors", dense_only_b, metadata={"format": "pt"})
    (dense_a_dir / "adapter_config.json").write_text(json.dumps({"r": r_a, "lora_alpha": alpha_a}), encoding="utf-8")
    (dense_b_dir / "adapter_config.json").write_text(json.dumps({"r": r_b, "lora_alpha": alpha_b}), encoding="utf-8")
    (dense_b_dir / CT1_EXPORT_META_FILENAME).write_text(json.dumps(export_meta_b), encoding="utf-8")
    (dense_a_dir / DIRECT_VLLM_OVERRIDES_FILENAME).write_bytes((adapter_a / DIRECT_VLLM_OVERRIDES_FILENAME).read_bytes())
    (dense_b_dir / DIRECT_VLLM_OVERRIDES_FILENAME).write_bytes((adapter_b / DIRECT_VLLM_OVERRIDES_FILENAME).read_bytes())

    blend_ct1_lora_adapters(
        adapter_a_dir=dense_a_dir,
        adapter_b_dir=dense_b_dir,
        output_adapter_dir=dense_soup,
        weight_b=weight_b,
        force_pure_python=True,
    )

    shard_tensors: dict[str, tuple[str, Sequence[int], bytes]] = {}
    base_dense_bf16: dict[str, list[list[float]]] = {}
    for p_idx, (vllm_proj, _) in enumerate(ATTENTION_TARGETS):
        vk = f"model.llm.layers.0.attn.{vllm_proj}.weight"
        w_bytes = _pack_bf16_matrix([[0.2 + 0.05 * r - 0.02 * c + 0.01 * p_idx for c in range(d_in)] for r in range(d_out)])
        base_dense_bf16[vk] = _unpack_bf16_matrix(w_bytes, d_out, d_in)
        shard_tensors[vk] = ("BF16", [d_out, d_in], w_bytes)
    unembed_bytes = _pack_bf16_matrix([[0.5 + 0.01 * r - 0.005 * c for c in range(d_in)] for r in range(padded_vocab)])
    base_dense_bf16["model.llm.unembed.weight"] = _unpack_bf16_matrix(unembed_bytes, padded_vocab, d_in)
    shard_tensors["model.llm.unembed.weight"] = ("BF16", [padded_vocab, d_in], unembed_bytes)
    shard_tensors["model.llm.layers.0.mlp.gate.weight"] = ("BF16", [n_experts_gate, d_in], _pack_bf16_matrix([[0.0] * d_in for _ in range(n_experts_gate)]))
    shard_tensors["model.llm.layers.0.mlp.gate.bias"] = ("F32", [n_experts_gate], struct.pack(f"<{n_experts_gate}f", 0.0, 0.0, 0.0, 0.0))
    shard_tensors["model.llm.norm.weight"] = ("BF16", [d_in], _pack_bf16_matrix([[1.0] * d_in]))
    write_safetensors_raw(v5_dir / "model.safetensors", shard_tensors, metadata={"format": "pt"})

    merge_report = merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=v5_dir,
        adapter_dir=dense_soup,
        output_vllm_dir=out_vllm,
        force_pure_python=True,
    )
    assert merge_report["merged_dense_lora_targets"] == 7
    assert merge_report["applied_direct_overrides"] == 3
    assert merge_report["lm_head_padded_rows_preserved"] == padded_vocab - valid_vocab

    _, merged_raw, _ = read_safetensors_raw(out_vllm / "model.safetensors")
    for vk in base_dense_bf16:
        rows_k = valid_vocab if vk == "model.llm.unembed.weight" else d_out
        got_mat = _unpack_bf16_matrix(merged_raw[vk], padded_vocab if vk == "model.llm.unembed.weight" else d_out, d_in)
        a_a, b_a = dense_mats_a[vk]
        a_b, b_b = dense_mats_b[vk]
        delta_a = _matmul_2d(b_a, a_a, scale=mult_a)
        delta_b = _matmul_2d(b_b, a_b, scale=mult_b)
        for r in range(rows_k):
            for c in range(d_in):
                exp_val = _bf16_u16_to_f32(
                    _f32_to_bf16_u16(base_dense_bf16[vk][r][c] + weight_a * delta_a[r][c] + weight_b * delta_b[r][c])
                )
                assert got_mat[r][c] == exp_val
    assert merged_raw["model.llm.layers.0.mlp.gate.weight"] == ov_raw["model.llm.layers.0.mlp.gate.weight"]
    assert merged_raw["model.llm.layers.0.mlp.gate.bias"] == ov_raw["model.llm.layers.0.mlp.gate.bias"]
    assert merged_raw["model.llm.norm.weight"] == ov_raw["model.llm.norm.weight"]

    # 4. Validation errors on invalid weight_b and mismatched LoRA keys.
    with pytest.raises(ValueError, match="weight_b"):
        blend_ct1_lora_adapters(adapter_a_dir=adapter_a, adapter_b_dir=adapter_b, output_adapter_dir=tmp_path / "bad_w", weight_b=1.2)
    with pytest.raises(ValueError, match="weight_b"):
        blend_ct1_lora_adapters(adapter_a_dir=adapter_a, adapter_b_dir=adapter_b, output_adapter_dir=tmp_path / "bad_w2", weight_b=-0.1)
    with pytest.raises(ValueError, match="key sets"):
        blend_ct1_lora_adapters(adapter_a_dir=adapter_a, adapter_b_dir=dense_b_dir, output_adapter_dir=tmp_path / "bad_k", weight_b=0.5)


def test_blend_ct1_lora_adapters_end_to_end_real_torch_mxfp8_merge(tmp_path: Path) -> None:
    """Real-PyTorch MXFP8 test verifying exact dense, w2_weight, interleaved w13_weight, and override soup."""
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(2026)
    E, I, H = 2, 32, 64
    r_a, alpha_a = 4, 4.0
    r_b, alpha_b = 6, 12.0
    mult_a = alpha_a / r_a
    mult_b = alpha_b / r_b
    w_b = 0.55
    w_a = 1.0 - w_b

    v5_dir = tmp_path / "v5_vllm"
    ad_a = tmp_path / "adapter_a"
    ad_b = tmp_path / "adapter_b"
    soup_dir = tmp_path / "adapter_soup"
    out_dir = tmp_path / "out_vllm"
    for d in (v5_dir, ad_a, ad_b):
        d.mkdir()

    base_w13_f = torch.randn((E, 2 * I, H), generator=gen, dtype=torch.float32) * 0.25
    base_w13_q, base_w13_s = encode_mxfp8(base_w13_f)
    base_w13_dec = decode_mxfp8(base_w13_q, base_w13_s)

    base_w2_f = torch.randn((E, H, I), generator=gen, dtype=torch.float32) * 0.25
    base_w2_q, base_w2_s = encode_mxfp8(base_w2_f)
    base_w2_dec = decode_mxfp8(base_w2_q, base_w2_s)

    base_unembed = torch.randn((16, H), generator=gen, dtype=torch.bfloat16) * 0.2
    base_gate_w = torch.randn((E, H), generator=gen, dtype=torch.bfloat16) * 0.2
    base_gate_b = torch.randn((E,), generator=gen, dtype=torch.float32) * 0.1

    shard_tensors: dict[str, torch.Tensor] = {
        "model.llm.layers.0.mlp.experts.w13_weight": base_w13_q,
        "model.llm.layers.0.mlp.experts.w13_weight_scale": base_w13_s,
        "model.llm.layers.0.mlp.experts.w2_weight": base_w2_q,
        "model.llm.layers.0.mlp.experts.w2_weight_scale": base_w2_s,
        "model.llm.unembed.weight": base_unembed,
        "model.llm.layers.0.mlp.gate.weight": base_gate_w,
        "model.llm.layers.0.mlp.gate.bias": base_gate_b,
    }
    t_a: dict[str, torch.Tensor] = {}
    t_b: dict[str, torch.Tensor] = {}

    for vllm_proj, hf_proj in ATTENTION_TARGETS:
        shard_tensors[f"model.llm.layers.0.attn.{vllm_proj}.weight"] = (
            torch.randn((8, H), generator=gen, dtype=torch.bfloat16) * 0.2
        )
        t_a[f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_A.weight"] = (
            torch.randn((r_a, H), generator=gen, dtype=torch.float32) * 0.1
        )
        t_a[f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_B.weight"] = (
            torch.randn((8, r_a), generator=gen, dtype=torch.float32) * 0.1
        )
        t_b[f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_A.weight"] = (
            torch.randn((r_b, H), generator=gen, dtype=torch.float32) * 0.1
        )
        t_b[f"base_model.model.model.language_model.layers.0.self_attn.{hf_proj}.lora_B.weight"] = (
            torch.randn((8, r_b), generator=gen, dtype=torch.float32) * 0.1
        )

    t_a["base_model.model.lm_head.lora_A.weight"] = torch.randn((r_a, H), generator=gen, dtype=torch.float32) * 0.1
    t_a["base_model.model.lm_head.lora_B.weight"] = torch.randn((12, r_a), generator=gen, dtype=torch.float32) * 0.1
    t_b["base_model.model.lm_head.lora_A.weight"] = torch.randn((r_b, H), generator=gen, dtype=torch.float32) * 0.1
    t_b["base_model.model.lm_head.lora_B.weight"] = torch.randn((12, r_b), generator=gen, dtype=torch.float32) * 0.1

    a13_a = torch.randn((E, r_a, H), generator=gen, dtype=torch.float32) * 0.1
    b13_a = torch.randn((E, 2 * I, r_a), generator=gen, dtype=torch.float32) * 0.1
    a13_b = torch.randn((E, r_b, H), generator=gen, dtype=torch.float32) * 0.1
    b13_b = torch.randn((E, 2 * I, r_b), generator=gen, dtype=torch.float32) * 0.1
    t_a["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"] = a13_a.reshape(E * r_a, H)
    t_a["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight"] = b13_a.permute(1, 2, 0).contiguous().reshape(2 * I, r_a * E)
    t_b["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight"] = a13_b.reshape(E * r_b, H)
    t_b["base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight"] = b13_b.permute(1, 2, 0).contiguous().reshape(2 * I, r_b * E)

    a2_a = torch.randn((E, r_a, I), generator=gen, dtype=torch.float32) * 0.1
    b2_a = torch.randn((E, H, r_a), generator=gen, dtype=torch.float32) * 0.1
    a2_b = torch.randn((E, r_b, I), generator=gen, dtype=torch.float32) * 0.1
    b2_b = torch.randn((E, H, r_b), generator=gen, dtype=torch.float32) * 0.1
    t_a["base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight"] = a2_a.reshape(E * r_a, I)
    t_a["base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight"] = b2_a.permute(1, 2, 0).contiguous().reshape(H, r_a * E)
    t_b["base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight"] = a2_b.reshape(E * r_b, I)
    t_b["base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight"] = b2_b.permute(1, 2, 0).contiguous().reshape(H, r_b * E)

    ov_a = {
        "model.llm.layers.0.mlp.gate.weight": torch.randn((E, H), generator=gen, dtype=torch.bfloat16) * 0.3,
        "model.llm.layers.0.mlp.gate.bias": torch.randn((E,), generator=gen, dtype=torch.float32) * 0.3,
    }
    ov_b = {
        "model.llm.layers.0.mlp.gate.weight": torch.randn((E, H), generator=gen, dtype=torch.bfloat16) * 0.3,
        "model.llm.layers.0.mlp.gate.bias": torch.randn((E,), generator=gen, dtype=torch.float32) * 0.3,
    }

    save_file(shard_tensors, v5_dir / "model.safetensors", metadata={"format": "pt"})
    save_file(t_a, ad_a / "adapter_model.safetensors", metadata={"format": "pt"})
    save_file(t_b, ad_b / "adapter_model.safetensors", metadata={"format": "pt"})
    save_file(ov_a, ad_a / DIRECT_VLLM_OVERRIDES_FILENAME, metadata={"format": "pt"})
    save_file(ov_b, ad_b / DIRECT_VLLM_OVERRIDES_FILENAME, metadata={"format": "pt"})
    (ad_a / "adapter_config.json").write_text(json.dumps({"r": r_a, "lora_alpha": alpha_a}), encoding="utf-8")
    (ad_b / "adapter_config.json").write_text(json.dumps({"r": r_b, "lora_alpha": alpha_b}), encoding="utf-8")

    blend_report = blend_ct1_lora_adapters(
        adapter_a_dir=ad_a,
        adapter_b_dir=ad_b,
        output_adapter_dir=soup_dir,
        weight_b=w_b,
    )
    assert blend_report["backend"] == "torch"
    assert blend_report["r_out"] == r_a + r_b

    merge_ct1_lora_into_vllm_checkpoint(
        v5_vllm_dir=v5_dir,
        adapter_dir=soup_dir,
        output_vllm_dir=out_dir,
        target_num_passes=1,
        target_topk=4,
        prompt_template="ct1_b64",
    )

    with safe_open(soup_dir / "adapter_model.safetensors", framework="pt", device="cpu") as sf_soup:
        mult_out = float(blend_report["mult_out"])
        got_head_delta = mult_out * (
            sf_soup.get_tensor("base_model.model.lm_head.lora_B.weight")
            @ sf_soup.get_tensor("base_model.model.lm_head.lora_A.weight")
        )
        exp_head_delta = (
            w_a * mult_a * (t_a["base_model.model.lm_head.lora_B.weight"] @ t_a["base_model.model.lm_head.lora_A.weight"])
            + w_b * mult_b * (t_b["base_model.model.lm_head.lora_B.weight"] @ t_b["base_model.model.lm_head.lora_A.weight"])
        )
        assert float((got_head_delta - exp_head_delta).abs().max().item()) < 1e-5

    with safe_open(out_dir / "model.safetensors", framework="pt", device="cpu") as out_sf:
        # Exact MXFP8 match on w2_weight.
        delta_w2_a = mult_a * (b2_a @ a2_a)
        delta_w2_b = mult_b * (b2_b @ a2_b)
        exp_w2_q, exp_w2_s = encode_mxfp8(base_w2_dec + w_a * delta_w2_a + w_b * delta_w2_b)
        assert torch.equal(
            out_sf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight").view(torch.uint8),
            exp_w2_q.view(torch.uint8),
        )
        assert torch.equal(out_sf.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_scale"), exp_w2_s)

        # Exact MXFP8 match on interleaved w13_weight.
        w13_delta_a = mult_a * torch.stack([b13_a[:, :I, :] @ a13_a, b13_a[:, I:, :] @ a13_a], dim=2).flatten(1, 2)
        w13_delta_b = mult_b * torch.stack([b13_b[:, :I, :] @ a13_b, b13_b[:, I:, :] @ a13_b], dim=2).flatten(1, 2)
        exp_w13_q, exp_w13_s = encode_mxfp8(base_w13_dec + w_a * w13_delta_a + w_b * w13_delta_b)
        assert torch.equal(
            out_sf.get_tensor("model.llm.layers.0.mlp.experts.w13_weight").view(torch.uint8),
            exp_w13_q.view(torch.uint8),
        )
        assert torch.equal(out_sf.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_scale"), exp_w13_s)

        # Blended direct_vllm_overrides.safetensors match.
        exp_gw = (w_a * ov_a["model.llm.layers.0.mlp.gate.weight"].float() + w_b * ov_b["model.llm.layers.0.mlp.gate.weight"].float()).to(torch.bfloat16)
        exp_gb = w_a * ov_a["model.llm.layers.0.mlp.gate.bias"].float() + w_b * ov_b["model.llm.layers.0.mlp.gate.bias"].float()
        assert torch.equal(out_sf.get_tensor("model.llm.layers.0.mlp.gate.weight"), exp_gw)
        assert torch.allclose(out_sf.get_tensor("model.llm.layers.0.mlp.gate.bias"), exp_gb, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Wave 8B tests: v5 make_variants degradation, clean-target gold pairing,
#    topup/upstream gold & negative ingestion, clean-ref labeling, --reuse-mtp-path
# ---------------------------------------------------------------------------

def test_v5_make_variants_degrader_and_canonicalize_gold_funders() -> None:
    degrader = _load_make_variants_degrader()
    assert degrader is not None

    clean_text = (
        "This study was funded by the National Science Foundation (Grant DMS-2104567) "
        "and the Deutsche Forschungsgemeinschaft (DFG project 491234567)."
    )
    seed_int = int(statement_sha256(clean_text)[:15], 16)
    deg_a = _degrade_with_v5_variants(clean_text, seed_int, "en")
    deg_b = _degrade_with_v5_variants(clean_text, seed_int, "en")
    assert deg_a == deg_b
    assert deg_a != clean_text

    # Confirm exact parity with the real repo make_variants.py module.
    mv_path = (
        Path(__file__).resolve().parents[2]
        / "train"
        / "input-artifact-data-mix-grpo-mixed reward"
        / "inkling-2-mini-free"
        / "make_variants.py"
    )
    assert mv_path.is_file()
    spec = importlib.util.spec_from_file_location("_test_real_mv", mv_path)
    assert spec is not None and spec.loader is not None
    mv_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mv_mod)
    expected_deg, _ = mv_mod.make_degraded(clean_text, seed_int % (2**31 - 1), "en")
    assert deg_a == expected_deg

    # Canonicalization drops extra keys, fills missing lists, and verifies bijective CT1 round-trip.
    raw_gold = [
        {
            "funder_name": "National Science Foundation",
            "ror_id": "https://ror.org/021nxhr62",
            "awards": [{"award_ids": ["DMS-2104567"]}],
        },
        {
            "funder_name": None,
            "awards": [{"award_ids": ["491234567"], "funding_scheme": ["SFB"], "award_title": []}],
        },
    ]
    gold_res = canonicalize_gold_funders_to_ct1(raw_gold)
    assert gold_res is not None
    ct1_str, canon_json, n_funders = gold_res
    assert n_funders == 2
    assert CompactTupleV1Codec.decode_to_canonical_json(ct1_str) == canon_json
    assert orjson.loads(canon_json) == [
        {
            "funder_name": "National Science Foundation",
            "awards": [{"award_ids": ["DMS-2104567"], "funding_scheme": [], "award_title": []}],
        },
        {
            "funder_name": None,
            "awards": [{"award_ids": ["491234567"], "funding_scheme": ["SFB"], "award_title": []}],
        },
    ]
    assert canonicalize_gold_funders_to_ct1([]) == ("[]", "[]", 0)
    assert canonicalize_gold_funders_to_ct1(None) is None


def test_multilingual_mix_degraded_clean_gold_pairing_and_leakage_rejection(tmp_path: Path) -> None:
    from collections import Counter

    oa_stmt = "This work was supported by the National Natural Science Foundation of China (Grant No. 62176001)."
    oa_gold = [
        {
            "funder_name": "National Natural Science Foundation of China",
            "awards": [{"award_ids": ["62176001"], "funding_scheme": [], "award_title": []}],
        }
    ]
    oa_expected_ct1 = canonicalize_gold_funders_to_ct1(oa_gold)
    assert oa_expected_ct1 is not None

    # Find a non-OpenAlex statement whose deterministic seed has (seed_int & 1) == 0 so 50% branch triggers.
    non_oa_stmt = ""
    for k in range(50):
        cand = f"Research was supported by Wellcome Trust Fellowship WT-2026-{k:03d} at Oxford."
        if (int(statement_sha256(cand)[:15], 16) & 1) == 0:
            non_oa_stmt = cand
            break
    assert non_oa_stmt
    non_oa_gold = [
        {
            "funder_name": "Wellcome Trust",
            "awards": [{"award_ids": [f"WT-2026-{k:03d}"], "funding_scheme": ["Fellowship"], "award_title": []}],
        }
    ]
    non_oa_expected_ct1 = canonicalize_gold_funders_to_ct1(non_oa_gold)
    assert non_oa_expected_ct1 is not None

    # Precompute degraded form of a second OpenAlex statement and put THAT degraded form into eval split!
    heldout_deg_clean = "Supported by European Research Council grant ERC-99887766 in Brussels."
    heldout_deg_seed = int(statement_sha256(heldout_deg_clean)[:15], 16)
    heldout_deg_text = _degrade_with_v5_variants(heldout_deg_clean, heldout_deg_seed, "en")

    eval_dir = tmp_path / "eval_splits"
    eval_dir.mkdir()
    (eval_dir / "degraded_openalex_test.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "ev_id", "openalex_id": "W777777", "funding_statement": "Different eval text."}),
                json.dumps({"id": "ev_deg", "funding_statement": heldout_deg_text}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    mix_dir = tmp_path / "mix"
    (mix_dir / "data" / "multilingual").mkdir(parents=True)
    (mix_dir / "data" / "with_context").mkdir(parents=True)
    (mix_dir / "data" / "degraded").mkdir(parents=True)

    ml_rows = [
        {
            "id": "oa_clean_1",
            "openalex_id": "W100001",
            "source": "openalex_published_en",
            "statement_language": "en",
            "funding_statement": oa_stmt,
            "funders": oa_gold,
        },
        {
            "id": "non_oa_clean_1",
            "source": "single_pass_bank",
            "statement_language": "en",
            "funding_statement": non_oa_stmt,
            "funders": non_oa_gold,
        },
        {
            # Already-degraded record must NOT be double-degraded.
            "id": "already_deg_1",
            "source": "legacy_preprint",
            "statement_language": "en",
            "funding_statement": "Supported by <p>DFG</p> pr0ject 112233.",
            "original": "Supported by DFG project 112233.",
            "augmentation": {"tier": "medium", "degradations_applied": ["ocr", "markup_residue"], "seed": 7},
            "funders": [{"funder_name": "DFG", "awards": [{"award_ids": ["112233"], "funding_scheme": [], "award_title": []}]}],
        },
        {
            # Collides with held-out OpenAlex ID W777777 -> clean & degraded both blocked!
            "id": "leaked_oa_paper",
            "openalex_id": "https://openalex.org/W777777",
            "source": "openalex_published_en",
            "statement_language": "en",
            "funding_statement": "Brand new funding statement from leaked OpenAlex paper.",
            "funders": oa_gold,
        },
        {
            # Clean text is disjoint, but its deterministic degraded text collides with eval split!
            "id": "clean_ok_deg_collides",
            "openalex_id": "W200002",
            "source": "openalex_published_en",
            "statement_language": "en",
            "funding_statement": heldout_deg_clean,
            "funders": [{"funder_name": "ERC", "awards": [{"award_ids": ["ERC-99887766"], "funding_scheme": [], "award_title": []}]}],
        },
    ]
    (mix_dir / "data" / "multilingual" / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ml_rows) + "\n",
        encoding="utf-8",
    )

    ctx_row = {
        "id": "oa_ctx_1",
        "openalex_id": "W100003",
        "source": "openalex_non_english",
        "statement_language": "de",
        "funding_statement": "Gefördert durch die DFG (SFB-1234).",
        "full_text": "Einleitung.\n\nGefördert durch die DFG (SFB-1234).\n\nInteressenkonflikt: keine.",
        "funders": [{"funder_name": "DFG", "awards": [{"award_ids": ["SFB-1234"], "funding_scheme": [], "award_title": []}]}],
    }
    with gzip.open(mix_dir / "data" / "with_context" / "train.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(ctx_row, ensure_ascii=False) + "\n")

    synth_row = {
        "id": "synth_deg_1",
        "source": "legacy_synthetic",
        "statement_language": "en",
        "funding_statement": "Supported by <jats:funding-source>NIH</jats:funding-source> R01-999.",
        "funders": [{"funder_name": "NIH", "awards": [{"award_ids": ["R01-999"], "funding_scheme": [], "award_title": []}]}],
    }
    with gzip.open(mix_dir / "data" / "degraded" / "synthetic.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(synth_row, ensure_ascii=False) + "\n")

    guard = LeakageGuard.from_eval_and_benchmark(eval_dir)
    seen_norm: set[str] = set()
    rejections: Counter[str] = Counter()
    buckets = _load_multilingual_mix_candidates(mix_dir, guard, seen_norm, rejections)

    assert len(buckets["multilingual"]) == 4  # leaked_oa_paper blocked by paper_key_overlap
    assert len(buckets["degraded_openalex"]) == 2  # oa_clean_1 + oa_ctx_1 (heldout_deg_text blocked!)
    assert len(buckets["degraded"]) == 1  # non_oa_clean_1 only (already_deg_1 NOT double-degraded!)
    assert len(buckets["with_context"]) == 1
    assert len(buckets["synthetic_degraded"]) == 1

    deg_oa_bare = next(item for item in buckets["degraded_openalex"] if item.get("openalex_id") == "W100001")
    assert deg_oa_bare["statement"] != oa_stmt
    assert deg_oa_bare["original"] == oa_stmt
    assert deg_oa_bare["gold_ct1_target"] == oa_expected_ct1[0]

    deg_non_oa = buckets["degraded"][0]
    assert deg_non_oa["statement"] != non_oa_stmt
    assert deg_non_oa["original"] == non_oa_stmt
    assert deg_non_oa["gold_ct1_target"] == non_oa_expected_ct1[0]

    assert buckets["synthetic_degraded"][0]["gold_ct1_target"] == '[["NIH","R01-999"]]'
    assert rejections["paper_key_overlap"] == 1
    assert rejections["stmt_sha256_overlap"] == 1

    all_loaded = [item for items in buckets.values() for item in items]
    audit = guard.assert_dataset_clean(all_loaded)
    assert audit["stmt_sha256_overlaps"] == 0
    assert audit["paper_key_overlaps"] == 0


def test_topup_gold_negatives_and_upstream_assignment_loaders(tmp_path: Path) -> None:
    from collections import Counter
    import random as _random

    eval_dir = tmp_path / "eval_splits"
    eval_dir.mkdir()
    (eval_dir / "topup_multilingual_bare_test.jsonl").write_text(
        json.dumps({"id": "topup_eval_1", "openalex_id": "W999001", "funding_statement": "Held-out topup work."}) + "\n",
        encoding="utf-8",
    )

    topup_dir = tmp_path / "topup_harvest"
    (topup_dir / "final").mkdir(parents=True)
    (topup_dir / "verification" / "review_status" / "astra" / "reviewed").mkdir(parents=True)
    (topup_dir / "topup" / "candidates" / "U_ar").mkdir(parents=True)

    (topup_dir / "final" / "gold_openalex_non_english.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "u_clean_1",
                        "openalex_id": "W888001",
                        "statement_language": "ar",
                        "funding_statement": "تم دعم هذا البحث من قبل جامعة الملك سعود منحة رقم 42.",
                        "context_before": "مقدمة قصيرة للبحث العلمي حول الطاقة المتجددة.",
                        "context_after": "تضارب المصالح: لا يوجد.",
                        "funders": [{"funder_name": "جامعة الملك سعود", "awards": [{"award_ids": ["42"]}]}],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "u_leaked_1",
                        "openalex_id": "W999001",
                        "statement_language": "ar",
                        "funding_statement": "تم دعم هذا البحث من قبل مؤسسة محجوزة للاختبار.",
                        "funders": [],
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (topup_dir / "verification" / "review_status" / "astra" / "reviewed" / "rejected_openalex_published_en.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "work_id": "W888002",
                        "reason": "not_funding",
                        "continues_in": None,
                        "candidate_text": "The authors declare that no competing financial interests exist.",
                    }
                ),
                json.dumps(
                    {
                        "work_id": "W888003",
                        "reason": "not_funding",
                        "continues_in": "next_para",  # Must be skipped!
                        "candidate_text": "Ignored because continues_in is non-null.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Find an unverified candidate with even seed so its degraded variant is emitted with clean_ref_statement.
    cand_text = ""
    for idx in range(50):
        t = f"Supported by Arab Science Foundation Grant ASF-2026-{idx:03d} in Cairo."
        if (int(statement_sha256(t)[:15], 16) & 1) == 0:
            cand_text = t
            break
    assert cand_text
    (topup_dir / "topup" / "candidates" / "U_ar" / "shard-00000.jsonl").write_text(
        json.dumps({"work_id": "W888009", "statement_lang": "ar", "candidate_text": cand_text}) + "\n",
        encoding="utf-8",
    )

    upstream_dir = tmp_path / "upstream_grpo"
    (upstream_dir / "data" / "full").mkdir(parents=True)
    (upstream_dir / "data" / "full" / "train.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "up_multi_1",
                        "funding_statement": "Alice was supported by NIH R01-111 and Bob by NSF DMS-222.",
                        "funders": [
                            {"funder_name": "NIH", "awards": [{"award_ids": ["R01-111"]}]},
                            {"funder_name": "NSF", "awards": [{"award_ids": ["DMS-222"]}]},
                        ],
                    }
                ),
                json.dumps(
                    {
                        "id": "up_single_1",
                        "funding_statement": "Supported only by DOE DE-SC0001.",
                        "funders": [{"funder_name": "DOE", "awards": [{"award_ids": ["DE-SC0001"]}]}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    guard = LeakageGuard.from_eval_and_benchmark(eval_dir)
    seen_norm: set[str] = set()
    rejections: Counter[str] = Counter()

    topup_buckets = _load_topup_harvest_candidates(topup_dir, guard, seen_norm, rejections, _random.Random(42))
    assert rejections["paper_key_overlap"] == 1
    assert len(topup_buckets["topup_non_en"]) == 2  # u_clean_1 (gold) + W888009 (unverified)
    assert len(topup_buckets["with_context"]) == 1
    assert len(topup_buckets["empty_negative"]) == 2  # clean + degraded verified negative
    assert all(r["gold_ct1_target"] == "[]" for r in topup_buckets["empty_negative"])

    # Unverified degraded variant carries clean_ref_statement pointing to clean cand_text.
    unverified_deg = [r for r in topup_buckets["degraded"] if "clean_ref_statement" in r]
    assert len(unverified_deg) == 1
    assert unverified_deg[0]["clean_ref_statement"] == cand_text
    assert unverified_deg[0]["clean_ref_sha256"] == statement_sha256(cand_text)
    assert unverified_deg[0]["statement"] != cand_text

    # Direct upstream_grpo scan keeps only multi-funder-with-awards rows with gold_ct1_target.
    assign_rows = _load_reconstructed_assignment_candidates(
        None, upstream_dir, guard, seen_norm, rejections, rng=_random.Random(42)
    )
    assert len(assign_rows) == 1
    assert assign_rows[0]["gold_ct1_target"] == '[["NIH","R01-111"],["NSF","DMS-222"]]'


def test_run_v5_teacher_labeling_gold_zero_calls_and_clean_ref_dedup(tmp_path: Path) -> None:
    # 1. Pure gold_ct1_target pool MUST open teacher backend 0 times.
    class _MustNotOpenBackend:
        def open(self) -> None:
            raise AssertionError("Teacher backend must NOT be opened for gold_ct1_target rows!")

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            raise AssertionError("generate_windows must not be called")

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 0.0, 0.0)

    gold_ct1, gold_json, gold_n = canonicalize_gold_funders_to_ct1(
        [{"funder_name": "NSF", "awards": [{"award_ids": ["DMS-777"]}]}]
    ) or ("", "", 0)
    gold_pool = [
        {
            "statement": "Degraded <p>NSF</p> DM5-777.",
            "source_bucket": "degraded_openalex",
            "statement_language": "en",
            "gold_ct1_target": gold_ct1,
            "gold_teacher_json": gold_json,
            "gold_n_funders": gold_n,
        },
        {
            "statement": "No external funding received.",
            "source_bucket": "empty_negative",
            "statement_language": "en",
            "gold_ct1_target": "[]",
            "gold_teacher_json": "[]",
            "gold_n_funders": 0,
        },
    ]
    gold_stats = run_v5_teacher_labeling(
        pool_records=gold_pool,
        v5_vllm_dir=tmp_path,
        work_dir=tmp_path / "work_gold",
        backend_override=_MustNotOpenBackend(),
        token_encoder_override=_FakePromptEncoder(),
    )
    assert gold_stats["teacher_engine_opened"] is False
    assert gold_stats["gold_direct_hits"] == 2
    assert gold_stats["cache_misses_labeled"] == 0
    assert gold_stats["kept"] == 2
    gold_written = list(iter_jsonl(Path(gold_stats["train_path"]))) + list(iter_jsonl(Path(gold_stats["val_path"])))
    by_stmt = {r["statement"]: r["ct1_target"] for r in gold_written}
    assert by_stmt["Degraded <p>NSF</p> DM5-777."] == '[["NSF","DMS-777"]]'
    assert by_stmt["No external funding received."] == "[]"

    # 2. clean_ref_statement rows label ONLY the clean reference once (or reuse clean ref from cache).
    clean_s1 = "Funded by NIH grant R01-CLEAN1."
    deg_s1 = "Fund3d by <bold>NIH</bold> grant R01-CLEAN1."
    clean_s2 = "Funded by DFG grant DFG-CLEAN2."
    deg_s2 = "Fund3d by <p>DFG</p> grant DFG-CLEAN2."
    clean_s3 = "Funded by ERC grant ERC-CACHED3."
    deg_s3 = "Fund3d by <p>ERC</p> grant ERC-CACHED3."

    cache_dir = tmp_path / "clean_cache"
    cache_dir.mkdir()
    (cache_dir / "ct1_train.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "statement": clean_s3,
                        "ct1_target": '[["ERC","ERC-CACHED3"]]',
                        "teacher_json": '[{"funder_name":"ERC","awards":[{"award_ids":["ERC-CACHED3"],"funding_scheme":[],"award_title":[]}]}]',
                        "n_funders": 1,
                        "teacher_prompt_tokens": 50,
                        "teacher_completion_tokens": 12,
                    }
                ),
                # Legacy degraded-OCR cache entry without clean_ref_sha256 must NOT override clean_ref labeling.
                json.dumps(
                    {
                        "statement": deg_s2,
                        "ct1_target": '[["StaleOCR","BAD"]]',
                        "teacher_json": '[{"funder_name":"StaleOCR","awards":[{"award_ids":["BAD"],"funding_scheme":[],"award_title":[]}]}]',
                        "n_funders": 1,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    seen_by_teacher: list[str] = []

    class _CleanRefCheckingBackend:
        def open(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
            for batch in windows:
                gens: list[RawGeneration] = []
                for req in batch.requests:
                    seen_by_teacher.append(req.statement)
                    if "CLEAN1" in req.statement:
                        payload = '[{"funder_name":"NIH","awards":[{"award_ids":["R01-CLEAN1"],"funding_scheme":[],"award_title":[]}]}]'
                    elif "CLEAN2" in req.statement:
                        payload = '[{"funder_name":"DFG","awards":[{"award_ids":["DFG-CLEAN2"],"funding_scheme":[],"award_title":[]}]}]'
                    else:
                        raise AssertionError(f"Unexpected statement sent to teacher: {req.statement!r}")
                    gens.append(
                        RawGeneration(
                            unique_idx=req.unique_idx,
                            raw_text=f"<|message_model|><|content_text|>{payload}<|end_message|>",
                            error=None,
                            stop_reason="stop",
                            latency_ms=1.0,
                            prompt_tokens=req.prompt_token_count,
                            completion_tokens=20,
                        )
                    )
                yield CompletedWindow(window_seq=batch.window_seq, generations=tuple(gens))

        def metrics_snapshot(self) -> EngineMetricsSnapshot:
            return EngineMetricsSnapshot("offline-async", "mock", "Mock", 100.0, 0.1)

    mixed_pool = [
        {"statement": clean_s1, "source_bucket": "topup_non_en", "statement_language": "en"},
        {
            "statement": deg_s1,
            "source_bucket": "degraded",
            "statement_language": "en",
            "clean_ref_statement": clean_s1,
            "clean_ref_sha256": statement_sha256(clean_s1),
        },
        {
            "statement": deg_s2,
            "source_bucket": "degraded",
            "statement_language": "en",
            "clean_ref_statement": clean_s2,
            "clean_ref_sha256": statement_sha256(clean_s2),
        },
        {
            "statement": deg_s3,
            "source_bucket": "degraded",
            "statement_language": "en",
            "clean_ref_statement": clean_s3,
            "clean_ref_sha256": statement_sha256(clean_s3),
        },
    ]
    mixed_stats = run_v5_teacher_labeling(
        pool_records=mixed_pool,
        v5_vllm_dir=tmp_path,
        work_dir=tmp_path / "work_clean_ref",
        reuse_teacher_cache_dir=cache_dir,
        backend_override=_CleanRefCheckingBackend(),
        token_encoder_override=_FakePromptEncoder(),
    )
    # Teacher MUST see only the 2 uncached clean reference statements (once each), never any degraded statement.
    assert seen_by_teacher == [clean_s1, clean_s2]
    assert mixed_stats["kept"] == 4
    assert mixed_stats["cache_hits"] == 1
    assert mixed_stats["cache_misses_labeled"] == 2
    assert mixed_stats["clean_ref_resolved"] == 3

    written_rows = list(iter_jsonl(Path(mixed_stats["train_path"]))) + list(iter_jsonl(Path(mixed_stats["val_path"])))
    targets = {r["statement"]: r["ct1_target"] for r in written_rows}
    assert targets[clean_s1] == '[["NIH","R01-CLEAN1"]]'
    assert targets[deg_s1] == '[["NIH","R01-CLEAN1"]]'
    assert targets[deg_s2] == '[["DFG","DFG-CLEAN2"]]'
    assert targets[deg_s3] == '[["ERC","ERC-CACHED3"]]'

    # Reusing the persisted Wave 8B cache resolves all 4 rows (including standalone deg_s2) with 0 teacher calls.
    rerun_stats = run_v5_teacher_labeling(
        pool_records=mixed_pool,
        v5_vllm_dir=tmp_path,
        work_dir=tmp_path / "work_clean_ref_rerun",
        reuse_teacher_cache_dir=tmp_path / "work_clean_ref",
        backend_override=_MustNotOpenBackend(),
        token_encoder_override=_FakePromptEncoder(),
    )
    assert rerun_stats["teacher_engine_opened"] is False
    assert rerun_stats["cache_hits"] == 4
    assert rerun_stats["cache_misses_labeled"] == 0


def test_pipeline_reuse_mtp_path_parser_and_skip_stage4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_args = build_pipeline_parser().parse_args([])
    assert default_args.reuse_mtp_path is None

    reused_mtp = tmp_path / "pretrained_mtp.safetensors"
    reused_bytes = b"reused-dspark-mtp-weights-6.51-accept"
    reused_mtp.write_bytes(reused_bytes)

    eval_dir = tmp_path / "eval_splits"
    eval_dir.mkdir()
    (eval_dir / "bare_test.jsonl").write_text(
        json.dumps({"id": "ev1", "funding_statement": "Held-out eval statement."}) + "\n",
        encoding="utf-8",
    )
    arxiv_dir = tmp_path / "arxiv_data"
    arxiv_dir.mkdir()
    _write_arxiv_parquet(
        arxiv_dir / "shard-00000.parquet",
        [{"arxiv_id": "2401.00001v1", "doc_id": "b0", "predicted_statements": ["Benchmark sentence."]}],
    )

    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out_model"
    args = build_pipeline_parser().parse_args(
        [
            "--eval-bundle",
            str(eval_dir),
            "--arxiv-parquet-dir",
            str(arxiv_dir),
            "--work-dir",
            str(work_dir),
            "--output-model-dir",
            str(out_dir),
            "--reuse-mtp-path",
            str(reused_mtp),
            "--no-isolate-subprocesses",
            "--skip-smoke-eval",
            "--steps",
            "10",
        ]
    )
    assert args.reuse_mtp_path == reused_mtp

    monkeypatch.setattr(
        run_ct1_pipeline_h200,
        "curate_disjoint_pool",
        lambda **kwargs: ([{"statement": "Funded by NSF.", "source_bucket": "multilingual", "statement_language": "en"}], {"selected_count": 1}),
    )

    def _fake_teacher(**kwargs: Any) -> dict[str, Any]:
        wd = kwargs["work_dir"]
        tp = wd / "ct1_train.jsonl"
        vp = wd / "ct1_val.jsonl"
        tp.write_text('{"statement":"Funded by NSF.","ct1_target":"[[\\"NSF\\"]]"}\n', encoding="utf-8")
        vp.write_text('{"statement":"Funded by NSF.","ct1_target":"[[\\"NSF\\"]]"}\n', encoding="utf-8")
        return {"kept": 1, "train_path": str(tp), "val_path": str(vp)}

    monkeypatch.setattr(run_ct1_pipeline_h200, "run_v5_teacher_labeling", _fake_teacher)

    def _fake_train(**kwargs: Any) -> dict[str, Any]:
        ad = kwargs["adapter_output_dir"]
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text('{"r":64,"lora_alpha":64}\n', encoding="utf-8")
        return {"steps": 10}

    def _fake_merge(**kwargs: Any) -> dict[str, Any]:
        out_v = kwargs["output_vllm_dir"]
        out_v.mkdir(parents=True, exist_ok=True)
        (out_v / "wire_codec.json").write_text('{"wire_codec":"ct1","prompt_template":"ct1_b64","version":1}\n', encoding="utf-8")
        (out_v / "mtp.safetensors").write_bytes(b"stock-mtp-should-be-replaced")
        return {"wire_codec": "ct1"}

    def _must_not_finetune_mtp(**kwargs: Any) -> dict[str, Any]:
        raise AssertionError("finetune_dspark_mtp must be skipped when --reuse-mtp-path is provided!")

    bench_calls: list[tuple[str, bool]] = []

    def _fake_bench(ns: Any, *, model_dir: Path, benchmark_parquet: Path, report_path: Path, dspark_mtp: bool = True) -> dict[str, Any]:
        bench_calls.append((report_path.name, dspark_mtp))
        assert (model_dir / "mtp.safetensors").read_bytes() == reused_bytes
        return {"raw_stmts_per_sec": 1800.0, "schema_valid_rate": 1.0}

    monkeypatch.setattr(run_ct1_pipeline_h200, "train_ct1_lora", _fake_train)
    monkeypatch.setattr(run_ct1_pipeline_h200, "merge_ct1_lora_into_vllm_checkpoint", _fake_merge)
    monkeypatch.setattr(run_ct1_pipeline_h200, "finetune_dspark_mtp", _must_not_finetune_mtp)
    monkeypatch.setattr(run_ct1_pipeline_h200, "_run_bench_prod_1000", _fake_bench)

    manifest = run_pipeline(args)
    assert manifest["mtp_ab_gate"]["reused_mtp_path"] == str(reused_mtp)
    assert manifest["mtp_ab_gate"]["selected"] == "reused"
    assert (out_dir / "mtp.safetensors").read_bytes() == reused_bytes
    assert ("bench_prod_1000_reused_mtp.json", True) in bench_calls
    assert all(name != "bench_prod_1000_stock.json" for name, _ in bench_calls)


