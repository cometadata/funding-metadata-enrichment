from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from funding_entity_extractor.backends import CompletedWindow, EngineMetricsSnapshot
from funding_entity_extractor.codecs import (
    CompactTupleV1Codec,
    VALID_PROMPT_TEMPLATES,
    WireCodecManifest,
    decode_ct1_to_canonical_json,
    decode_ct1_to_dicts,
    detect_model_prompt_template,
    detect_model_wire_codec,
    encode_funders_to_ct1,
    normalize_wire_generation_text,
    read_model_wire_manifest,
)
from funding_entity_extractor.eval_runner import V5_EVAL_SUITES, EvalConfig, run_eval_suite
from funding_entity_extractor.models import RawGeneration
from funding_entity_extractor.planner import (
    StatementCache,
    WindowBatch,
    WindowPlanner,
    finalize_window_outputs,
)
from funding_entity_extractor.profiles import AssistantPrefillMode, TokenBudget
from funding_entity_extractor.run_driver import RunConfig, execute_parquet_pipeline


def _award(
    ids: list[str] | None = None,
    scheme: list[str] | None = None,
    title: list[str] | None = None,
) -> dict[str, list[str]]:
    return {
        "award_ids": list(ids or []),
        "funding_scheme": list(scheme or []),
        "award_title": list(title or []),
    }


def _funder(name: str | None, awards: list[dict[str, list[str]]]) -> dict[str, Any]:
    return {"funder_name": name, "awards": awards}


@pytest.mark.parametrize(
    ("funders", "expected_wire"),
    [
        ([], "[]"),
        ([_funder("NSF", [_award()])], '[["NSF"]]'),
        ([_funder(None, [_award()])], "[[null]]"),
        ([_funder("", [_award()])], '[[""]]'),
        ([_funder("NSF", [])], '[["NSF",[]]]'),
        ([_funder(None, [])], "[[null,[]]]"),
        ([_funder("NSF", [_award(["DMS-1234567"])])], '[["NSF","DMS-1234567"]]'),
        ([_funder("NSF", [_award([""])])], '[["NSF",""]]'),
        (
            [_funder("NIH", [_award(["R01-1", "R01-2"])])],
            '[["NIH",["R01-1","R01-2"]]]',
        ),
        (
            [_funder("NSF", [_award([], ["CAREER"], [])])],
            '[["NSF",[[[],["CAREER"]]]]]',
        ),
        (
            [_funder("ERC", [_award([], [], ["Quantum Gravity"])])],
            '[["ERC",[[[],[],["Quantum Gravity"]]]]]',
        ),
        (
            [_funder("ERC", [_award(["888"], ["Horizon 2020"], ["Dark Matter"])])],
            '[["ERC",[[["888"],["Horizon 2020"],["Dark Matter"]]]]]',
        ),
        (
            [_funder("DFG", [_award(), _award()])],
            '[["DFG",[[],[]]]]',
        ),
        (
            [_funder("DFG", [_award(), _award(["SFB-1"])])],
            '[["DFG",[[],[["SFB-1"]]]]]',
        ),
        (
            [_funder("DFG", [_award(["SFB-1"]), _award()])],
            '[["DFG",[[["SFB-1"]],[]]]]',
        ),
        (
            [
                _funder(
                    "国家自然科学基金委员会 (NSFC) \\alpha/\\beta",
                    [
                        _award(["12345678", "87654321"]),
                        _award([], ["青年科学基金项目"], ["量子计算中的\"关键\"问题"]),
                    ],
                )
            ],
            '[["国家自然科学基金委员会 (NSFC) \\\\alpha/\\\\beta",[[["12345678","87654321"]],[[],["青年科学基金项目"],["量子计算中的\\"关键\\"问题"]]]]]',
        ),
        (
            [
                _funder("NSF", [_award(["DMS-1"])]),
                _funder("DOE", []),
                _funder(None, [_award()]),
                _funder("ERC", [_award(["1", "2"]), _award([], ["Starting Grant"], ["T"])]),
            ],
            '[["NSF","DMS-1"],["DOE",[]],[null],["ERC",[[["1","2"]],[[],["Starting Grant"],["T"]]]]]',
        ),
    ],
)
def test_ct1_bijective_roundtrip_and_exact_wire_shapes(
    funders: list[dict[str, Any]],
    expected_wire: str,
):
    wire = encode_funders_to_ct1(funders)
    assert wire == expected_wire
    assert CompactTupleV1Codec.encode(funders) == expected_wire

    decoded_dicts = decode_ct1_to_dicts(wire)
    assert decoded_dicts == funders

    canonical_json = decode_ct1_to_canonical_json(wire)
    expected_canonical = json.dumps(funders, separators=(",", ":"), ensure_ascii=False)
    assert canonical_json == expected_canonical
    assert json.loads(canonical_json) == funders

    # Second round-trip proves strict bijection on canonical form.
    assert encode_funders_to_ct1(json.loads(canonical_json)) == wire
    assert normalize_wire_generation_text(wire, "ct1") == expected_canonical
    assert normalize_wire_generation_text(expected_canonical, "json") == expected_canonical


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "not json",
        "[",
        "{}",
        "123",
        "null",
        '["NSF"]',
        '[{"funder_name":"NSF","awards":[],"unknown_extra":1}]',
        "[[]]",
        '[["NSF","A1","extra"]]',
        "[[123]]",
        "[[true]]",
        "[[[]]]",
        '[[{"name":"NSF"}]]',
        '[["NSF",123]]',
        '[["NSF",null]]',
        '[["NSF",true]]',
        '[["NSF",{}]]',
        '[["NSF",["A1",["A2"]]]]',
        '[["NSF",[[],"A2"]]]',
        '[["NSF",[123]]]',
        '[["NSF",[[["A1"],[],[],[]]]]]',
        '[["NSF",[["A1"]]]]',
        '[["NSF",[[[123]]]]]',
        '[["NSF",[[["A1"],[null]]]]]',
        '[["NSF",[[["A1"],[],[true]]]]]',
        '[["NSF",[[["A1"],"not-a-list"]]]]',
        "[[NaN]]",
        "[[Infinity]]",
    ],
)
def test_ct1_rejects_malformed_inputs(bad_raw: str):
    with pytest.raises(ValueError):
        decode_ct1_to_canonical_json(bad_raw)


def test_normalize_wire_generation_text_rejects_unknown_codec():
    with pytest.raises(ValueError, match="Unsupported wire_codec"):
        normalize_wire_generation_text("[]", "yaml")  # type: ignore[arg-type]


def test_detect_model_wire_codec_manifest_and_fallbacks(tmp_path: Path):
    assert detect_model_wire_codec(None) == "json"
    assert detect_model_wire_codec("") == "json"
    assert detect_model_wire_codec("cometadata/remote-repo") == "json"
    assert detect_model_wire_codec("cometadata/remote-repo", default="ct1") == "ct1"

    no_manifest_dir = tmp_path / "model_plain"
    no_manifest_dir.mkdir()
    assert detect_model_wire_codec(no_manifest_dir) == "json"

    ct1_dir = tmp_path / "model_ct1"
    ct1_dir.mkdir()
    (ct1_dir / "wire_codec.json").write_text('{"wire_codec": "ct1"}\n', encoding="utf-8")
    assert detect_model_wire_codec(ct1_dir) == "ct1"
    assert detect_model_wire_codec(str(ct1_dir)) == "ct1"

    json_dir = tmp_path / "model_json"
    json_dir.mkdir()
    (json_dir / "wire_codec.json").write_text('{"wire_codec": "json"}\n', encoding="utf-8")
    assert detect_model_wire_codec(json_dir, default="ct1") == "json"

    bad_dir = tmp_path / "model_bad"
    bad_dir.mkdir()
    (bad_dir / "wire_codec.json").write_text('{"wire_codec": "xml"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid wire_codec"):
        detect_model_wire_codec(bad_dir)


def test_wire_codec_manifest_and_prompt_template_detection(tmp_path: Path):
    assert VALID_PROMPT_TEMPLATES == frozenset(("stock_137", "ct1_b64"))

    # Defaults for None, empty, remote repo ID, and local directory without manifest.
    assert read_model_wire_manifest(None) == WireCodecManifest()
    assert read_model_wire_manifest("") == WireCodecManifest()
    assert read_model_wire_manifest("cometadata/remote-repo") == WireCodecManifest()
    assert detect_model_prompt_template(None) == "stock_137"
    assert detect_model_prompt_template("cometadata/remote-repo") == "stock_137"
    assert detect_model_prompt_template("cometadata/remote-repo", default="ct1_b64") == "ct1_b64"

    plain_dir = tmp_path / "plain_ckpt"
    plain_dir.mkdir()
    assert read_model_wire_manifest(plain_dir) == WireCodecManifest("json", "stock_137", 1)

    # Manifest with wire_codec="ct1" omitting prompt_template defaults safely to ct1_b64.
    legacy_ct1_dir = tmp_path / "legacy_ct1"
    legacy_ct1_dir.mkdir()
    (legacy_ct1_dir / "wire_codec.json").write_text('{"wire_codec": "ct1"}\n', encoding="utf-8")
    assert read_model_wire_manifest(legacy_ct1_dir) == WireCodecManifest("ct1", "ct1_b64", 1)
    assert detect_model_prompt_template(legacy_ct1_dir) == "ct1_b64"

    # Full manifest with ct1_b64 and version.
    b64_dir = tmp_path / "ct1_b64_ckpt"
    b64_dir.mkdir()
    (b64_dir / "wire_codec.json").write_text(
        '{"wire_codec": "ct1", "prompt_template": "ct1_b64", "version": 2}\n',
        encoding="utf-8",
    )
    assert read_model_wire_manifest(b64_dir) == WireCodecManifest("ct1", "ct1_b64", 2)
    assert detect_model_wire_codec(b64_dir) == "ct1"
    assert detect_model_prompt_template(b64_dir) == "ct1_b64"

    # Explicit stock_137 overrides a custom default.
    stock_dir = tmp_path / "stock_ckpt"
    stock_dir.mkdir()
    (stock_dir / "wire_codec.json").write_text(
        '{"wire_codec": "json", "prompt_template": "stock_137"}\n',
        encoding="utf-8",
    )
    assert detect_model_prompt_template(stock_dir, default="ct1_b64") == "stock_137"

    # Validation errors on bad prompt_template, bad version, and bad dataclass construction.
    bad_tpl_dir = tmp_path / "bad_tpl"
    bad_tpl_dir.mkdir()
    (bad_tpl_dir / "wire_codec.json").write_text(
        '{"wire_codec": "ct1", "prompt_template": "ct1_b32"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid prompt_template"):
        read_model_wire_manifest(bad_tpl_dir)

    bad_ver_dir = tmp_path / "bad_ver"
    bad_ver_dir.mkdir()
    (bad_ver_dir / "wire_codec.json").write_text(
        '{"wire_codec": "ct1", "version": 0}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid version"):
        read_model_wire_manifest(bad_ver_dir)

    with pytest.raises(ValueError, match="Unsupported prompt_template"):
        WireCodecManifest(wire_codec="ct1", prompt_template="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported default prompt_template"):
        detect_model_prompt_template(None, default="invalid")  # type: ignore[arg-type]


class _DummyCt1Encoder:
    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return AssistantPrefillMode.DIRECT_TEXT

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return (200010, 200006)

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        return [(1, 2, 3) for _ in statements]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        return [max(1, len(t) // 4) for t in texts]

    def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        return ["" for _ in token_batches]


class _FakeCt1Backend:
    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses

    def open(self) -> None:
        return None

    def close(self) -> None:
        return None

    def generate_windows(self, windows: Iterable[WindowBatch]) -> Iterator[CompletedWindow]:
        for batch in windows:
            gens = tuple(
                RawGeneration(
                    unique_idx=req.unique_idx,
                    raw_text=self._responses[req.statement],
                    error=None,
                    stop_reason="stop",
                    latency_ms=1.0,
                    prompt_tokens=req.prompt_token_count,
                    completion_tokens=6,
                )
                for req in batch.requests
            )
            yield CompletedWindow(window_seq=batch.window_seq, generations=gens)

    def metrics_snapshot(self) -> EngineMetricsSnapshot:
        return EngineMetricsSnapshot("offline", "mock", "Mock H200", 1000.0, 0.1)


def test_ct1_wire_codec_plumbing_in_planner_driver_and_eval(tmp_path: Path):
    cache = StatementCache(max_entries=16)
    planner = WindowPlanner(
        budget=TokenBudget(max_model_len=1024, max_output_tokens=256, min_output_reserve=64),
        token_encoder=_DummyCt1Encoder(),
        cache=cache,
    )
    planned = planner.plan_flat_statements(["valid-ct1", "bad-ct1"])
    _, parsed = finalize_window_outputs(
        planned,
        [
            RawGeneration(0, '<|content_text|>[["NSF","DMS-1"]]<|end_message|>', None, "stop", 1.0, 3, 5),
            RawGeneration(1, '{"not":"ct1"}', None, "stop", 1.0, 3, 4),
        ],
        strip_inkling_envelope=True,
        cache=cache,
        wire_codec="ct1",
    )
    expected_json = '[{"funder_name":"NSF","awards":[{"award_ids":["DMS-1"],"funding_scheme":[],"award_title":[]}]}]'
    assert parsed[0].raw_text == expected_json
    assert parsed[0].error is None
    assert parsed[0].strict_json_ok is True
    assert parsed[0].cacheable is True
    assert parsed[0].funders_dicts == [_funder("NSF", [_award(["DMS-1"])])]

    assert parsed[1].funders_dicts is None
    assert parsed[1].error is not None and parsed[1].error.startswith("ParseError: Invalid CT1 output:")
    assert parsed[1].strict_json_ok is False
    assert parsed[1].cacheable is False
    assert cache.get("valid-ct1") is not None
    assert cache.get("bad-ct1") is None

    # Auto-detect wire_codec.json from local model dir in execute_parquet_pipeline and run_eval_suite.
    model_dir = tmp_path / "ct1_model"
    model_dir.mkdir()
    (model_dir / "wire_codec.json").write_text('{"wire_codec": "ct1"}\n', encoding="utf-8")

    in_path = tmp_path / "in.parquet"
    out_path = tmp_path / "out.parquet"
    pq.write_table(
        pa.table(
            {
                "arxiv_id": ["p1"],
                "row_idx": [0],
                "predicted_statements": [["Supported by NSF DMS-1."]],
            },
            schema=pa.schema(
                [
                    pa.field("arxiv_id", pa.string()),
                    pa.field("row_idx", pa.int64()),
                    pa.field("predicted_statements", pa.list_(pa.string())),
                ]
            ),
        ),
        in_path,
    )
    backend = _FakeCt1Backend({"Supported by NSF DMS-1.": '[["NSF","DMS-1"]]'})
    run_cfg = RunConfig.for_profile(
        "inkling-2-mini",
        input=str(in_path),
        output=str(out_path),
        model_path_or_repo=str(model_dir),
    )
    tel = execute_parquet_pipeline(run_cfg, token_encoder=_DummyCt1Encoder(), backend_override=backend)
    assert tel.parse_ok == 1
    out_tbl = pq.read_table(out_path)
    assert out_tbl.column("extraction_raw").to_pylist() == [[expected_json]]
    assert out_tbl.column("extracted_funders").to_pylist() == [[[_funder("NSF", [_award(["DMS-1"])])]]]

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    suite = V5_EVAL_SUITES[0]
    (splits_dir / suite.gold_filename).write_text(
        json.dumps({"row_key": "k1", "funding_statement": "Supported by NSF DMS-1."}) + "\n",
        encoding="utf-8",
    )
    eval_dir = tmp_path / "eval_out"
    eval_cfg = EvalConfig.for_profile(
        "inkling-2-mini",
        splits_dir=splits_dir,
        eval_dir=eval_dir,
        model_path_or_repo=str(model_dir),
        suites=(suite,),
    )
    report = run_eval_suite(eval_cfg, token_encoder=_DummyCt1Encoder(), backend_override=backend)
    assert report.passed is True
    assert report.schema_valid_array_rate == pytest.approx(1.0)
    pred = json.loads((eval_dir / suite.suite_name / "predictions.jsonl").read_text(encoding="utf-8"))
    assert pred["predicted_text"] == expected_json
    assert pred["json_ok"] is True
    assert pred["parse_ok"] is True
