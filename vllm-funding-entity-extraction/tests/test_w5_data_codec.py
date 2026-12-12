from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from adapt_ct1.generate_teacher_ct1 import (
    _load_reconstructed_assignment_candidates,
    _load_topup_harvest_candidates,
    build_parser,
    curate_disjoint_pool,
)
from adapt_ct1.leakage_guard import LeakageGuard, normalize_statement, statement_sha256
from funding_entity_extractor.codecs import (
    CompactTupleV1Codec,
    decode_ct1_to_canonical_json,
    decode_ct1_to_dicts,
)
from funding_entity_extractor.profiles import LoopGuardSpec, get_profile


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")


def test_load_topup_harvest_candidates_multilingual_variants_and_leakage_guard(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_splits"
    _write_jsonl(
        eval_dir / "bare_test.jsonl",
        [
            {
                "id": "eval_work_collision",
                "openalex_id": "https://openalex.org/W4407056469",
                "funding_statement": "Held-out eval statement matched by work_id.",
            },
            {
                "id": "eval_doi_collision",
                "doi": "https://doi.org/10.9999/LEAKED-TOPUP-DOI",
                "funding_statement": "Held-out eval statement matched by DOI.",
            },
            {
                "id": "eval_text_collision",
                "funding_statement": "Това изследване е финансирано от таен оценителен грант BG-999.",
            },
        ],
    )
    guard = LeakageGuard.from_eval_and_benchmark(eval_dir, None)

    topup_dir = tmp_path / "topup_harvest"
    cand_root = topup_dir / "topup" / "candidates"

    lang_templates = {
        "bg": "Това научно изследване беше финансирано от Български научен фонд по проект КП-06-{idx:03d}.",
        "ca": "Aquesta recerca ha estat finançada pel Ministeri de Ciència amb el projecte PID2023-{idx:04d}.",
        "ms": "Penyelidikan ini dibiayai sepenuhnya oleh Kementerian Pendidikan Tinggi melalui geran FRGS-{idx:04d}.",
        "sr": "Ово истраживање је подржано од стране Фонда за науку Републике Србије кроз пројекат IDEJE-{idx:04d}.",
    }

    long_before_p1 = "A" * 900
    long_before_p2 = "Introductory background sentence. " * 25
    long_after_p1 = "Concluding methodology remark. " * 25
    long_after_p2 = "Z" * 900

    for lang, tpl in lang_templates.items():
        rows: list[dict[str, Any]] = []
        for idx in range(1, 13):
            rows.append(
                {
                    "candidate_text": tpl.format(idx=idx),
                    "context_before": ["Ignored oldest paragraph.", long_before_p1, long_before_p2],
                    "context_after": [long_after_p1, long_after_p2, "Ignored trailing paragraph."],
                    # Omit statement_lang on one row per language to verify 2-letter folder fallback.
                    "statement_lang": "" if idx == 1 else lang,
                    "work_id": f"W900{lang}{idx:04d}",
                    "doi": f"10.5555/{lang}.{idx}",
                    "negative_declaration": idx == 12,
                }
            )
        # Filter edge cases: too short and too long.
        rows.append(
            {
                "candidate_text": "Too short funding text.",
                "context_before": [],
                "context_after": [],
                "statement_lang": lang,
                "work_id": f"Wshort{lang}",
                "doi": None,
                "negative_declaration": False,
            }
        )
        rows.append(
            {
                "candidate_text": "Long funding statement " + ("x" * 2900),
                "context_before": [],
                "context_after": [],
                "statement_lang": lang,
                "work_id": f"Wlong{lang}",
                "doi": None,
                "negative_declaration": False,
            }
        )
        _write_jsonl(
            cand_root / f"U_{lang}" / "shard-00000.jsonl.gz" if lang == "sr" else cand_root / f"U_{lang}" / "shard-00000.jsonl",
            rows,
            gz=(lang == "sr"),
        )

    # Leaked records + U_remined folder behavior.
    _write_jsonl(
        cand_root / "U_remined" / "shard-00000.jsonl",
        [
            {
                "candidate_text": "Brand new text but colliding work_id must be blocked in all variants 12345.",
                "context_before": ["Before leaked work."],
                "context_after": ["After leaked work."],
                "statement_lang": "bg",
                "work_id": "W4407056469",
                "doi": "10.5555/clean-doi-1",
                "negative_declaration": False,
            },
            {
                "candidate_text": "Brand new text but colliding DOI must be blocked in all variants 67890.",
                "context_before": ["Before leaked doi."],
                "context_after": ["After leaked doi."],
                "statement_lang": "ca",
                "work_id": "W9999990001",
                "doi": "10.9999/leaked-topup-doi",
                "negative_declaration": False,
            },
            {
                "candidate_text": "  ТОВА ИЗСЛЕДВАНЕ Е ФИНАНСИРАНО ОТ ТАЕН ОЦЕНИТЕЛЕН ГРАНТ bg-999.  ",
                "context_before": ["Before leaked text."],
                "context_after": ["After leaked text."],
                "statement_lang": "bg",
                "work_id": "W9999990002",
                "doi": "10.5555/clean-doi-2",
                "negative_declaration": False,
            },
            {
                "candidate_text": "Remined row without statement_lang must never use remined as language code 4242.",
                "context_before": [],
                "context_after": [],
                "statement_lang": "",
                "work_id": "W9999990003",
                "doi": None,
                "negative_declaration": False,
            },
        ],
    )

    seen_norm: set[str] = set()
    rejections: Counter[str] = Counter()
    buckets = _load_topup_harvest_candidates(
        topup_dir,
        guard,
        seen_norm,
        rejections,
        random.Random(42),
    )

    all_items = [item for items in buckets.values() for item in items]
    assert all_items
    guard.assert_dataset_clean(all_items)

    # All 4 missing languages must produce bare, context, negative, and degraded records.
    langs_present = {item["statement_language"] for item in all_items}
    assert {"bg", "ca", "ms", "sr"}.issubset(langs_present)
    assert "remined" not in langs_present

    assert len(buckets["topup_non_en"]) >= 44
    assert len(buckets["empty_negative"]) == 4
    assert len(buckets["with_context"]) >= 40
    assert len(buckets["degraded"]) >= 8

    for lang in ("bg", "ca", "ms", "sr"):
        assert any(i["statement_language"] == lang for i in buckets["topup_non_en"])
        assert any(i["statement_language"] == lang for i in buckets["with_context"])
        assert any(i["statement_language"] == lang for i in buckets["empty_negative"])
        assert any(i["statement_language"] == lang for i in buckets["degraded"])

    # Context checks: <= 3600 chars, excludes 3rd-away paragraphs, preserves bare statement.
    for item in buckets["with_context"]:
        stmt = item["statement"]
        assert len(stmt) <= 3600
        assert item["original"] in stmt
        assert "Ignored oldest paragraph." not in stmt
        assert "Ignored trailing paragraph." not in stmt

    # Degraded checks: v5 make_variants corruptions differ from bare and track clean_ref_statement.
    for item in buckets["degraded"]:
        clean_ref = item["clean_ref_statement"]
        deg = item["statement"]
        assert clean_ref and deg != clean_ref
        assert item["clean_ref_sha256"] == statement_sha256(clean_ref)

    # Leaked works must never appear in any variant.
    joined_all = "\n".join(i["statement"] for i in all_items)
    assert "colliding work_id" not in joined_all
    assert "colliding DOI" not in joined_all
    assert "BG-999" not in joined_all
    assert "bg-999" not in joined_all
    assert rejections["paper_key_overlap"] == 2
    assert rejections["stmt_sha256_overlap"] == 1

    # Missing or None directory returns empty gracefully.
    assert _load_topup_harvest_candidates(None, guard, set(), Counter(), random.Random(0)) == {}
    assert (
        _load_topup_harvest_candidates(tmp_path / "does_not_exist", guard, set(), Counter(), random.Random(0))
        == {}
    )


def test_reconstructed_assignment_candidates_and_curate_disjoint_pool(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_splits"
    _write_jsonl(
        eval_dir / "award_ownership_test.jsonl",
        [
            {
                "id": "eval_own_1",
                "doi": "10.1000/leaked-assignment-doi",
                "funding_statement": "Held-out ownership statement.",
            }
        ],
    )
    guard = LeakageGuard.from_eval_and_benchmark(eval_dir, None)

    upstream_dir = tmp_path / "upstream_grpo"
    _write_jsonl(
        upstream_dir / "data" / "full" / "train.jsonl",
        [
            {
                "id": "up_0",
                "doi": "10.1000/clean-assign-0",
                "funding_statement": "Supported by NIH grant R01-111 and NSF grant DMS-222.",
                "funders": [],
            },
            {
                "id": "up_1",
                "doi": "10.1000/leaked-assignment-doi",
                "funding_statement": "Leaked upstream source statement with NIH R01-999.",
                "funders": [],
            },
            {
                "id": "up_2",
                "doi": "10.1000/clean-assign-2",
                "funding_statement": "Funded by DOE DE-SC001 and ERC 888999.",
                "funders": [],
            },
        ],
    )

    mix_dir = tmp_path / "multilingual_mix"
    _write_jsonl(
        mix_dir / "data" / "assignment_training" / "train.jsonl",
        [
            {"source": {"row_index": 0}},
            {"source": {"row_index": 1}},
        ],
    )
    _write_jsonl(
        mix_dir / "data" / "assignment_swaps" / "train.jsonl",
        [
            {"source_line": 3},
        ],
    )

    tools_dir = mix_dir / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    # Stub helpers implementing the exact CLI contract from prepare.py:301-333.
    (tools_dir / "resolve_assignment_data.py").write_text(
        "\n".join(
            [
                "import argparse, json",
                "from pathlib import Path",
                "p = argparse.ArgumentParser()",
                "p.add_argument('recipes')",
                "p.add_argument('--output', required=True)",
                "p.add_argument('--source-file', required=True)",
                "a = p.parse_args()",
                "rows = [",
                "  {'funding_statement': 'Supported by NIH grant R01-111 and NSF grant DMS-222.', 'funders': [{'funder_name': 'NIH', 'awards': [{'award_ids': ['R01-111']}]}]},",
                "  {'funding_statement': 'Supported by NSF grant R01-111 and NIH grant DMS-222.', 'funders': [{'funder_name': 'NSF', 'awards': [{'award_ids': ['R01-111']}]}]},",
                "  {'funding_statement': 'Leaked original variant A.', 'funders': []},",
                "  {'funding_statement': 'Leaked edited variant B.', 'funders': []},",
                "]",
                "Path(a.output).write_text('\\n'.join(json.dumps(r) for r in rows) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tools_dir / "reconstruct_assignment_swaps.py").write_text(
        "\n".join(
            [
                "import argparse, json",
                "from pathlib import Path",
                "p = argparse.ArgumentParser()",
                "p.add_argument('recipes')",
                "p.add_argument('output')",
                "p.add_argument('--source-file', required=True)",
                "a = p.parse_args()",
                "rows = [{",
                "  'original': {'funding_statement': 'Funded by DOE DE-SC001 and ERC 888999.', 'funders': [{'funder_name': 'DOE', 'awards': [{'award_ids': ['DE-SC001']}]}]},",
                "  'edited': {'funding_statement': 'Funded by ERC DE-SC001 and DOE 888999.', 'funders': [{'funder_name': 'ERC', 'awards': [{'award_ids': ['DE-SC001']}]}]},",
                "}]",
                "Path(a.output).write_text('\\n'.join(json.dumps(r) for r in rows) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    seen_norm: set[str] = set()
    rejections: Counter[str] = Counter()
    items = _load_reconstructed_assignment_candidates(
        mix_dir, upstream_dir, guard, seen_norm, rejections
    )
    stmts = {item["statement"] for item in items}
    assert stmts == {
        "Supported by NIH grant R01-111 and NSF grant DMS-222.",
        "Supported by NSF grant R01-111 and NIH grant DMS-222.",
        "Funded by DOE DE-SC001 and ERC 888999.",
        "Funded by ERC DE-SC001 and DOE 888999.",
    }
    assert all(item["source_bucket"] == "assignment" for item in items)
    assert rejections["paper_key_overlap"] == 2
    guard.assert_dataset_clean(items)

    # Full curate_disjoint_pool integration + parser defaults check.
    pool, report = curate_disjoint_pool(
        guard=guard,
        multilingual_mix_dir=mix_dir,
        upstream_grpo_dir=upstream_dir,
        max_samples=50,
    )
    assert report["reconstructed_assignment_loaded"] == 4
    assert report["by_source_bucket"]["assignment"] == 4
    assert report["leakage_audit"]["paper_key_overlaps"] == 0
    assert len(pool) == 4

    # Subprocess error in helper is caught gracefully with warning.
    (tools_dir / "reconstruct_assignment_swaps.py").write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    fallback_items = _load_reconstructed_assignment_candidates(
        mix_dir, upstream_dir, guard, set(), Counter()
    )
    assert len(fallback_items) == 2

    parsed_cli = build_parser().parse_args([])
    assert parsed_cli.topup_harvest_dir == Path("/datasets/topup_harvest")
    assert parsed_cli.upstream_grpo_dir == Path("/datasets/upstream_grpo")
    assert parsed_cli.max_train_samples == 22000


def test_ct1_codec_canonical_dict_fallback_and_strict_rejection() -> None:
    # 1. Pure CT1 still decodes identically.
    assert CompactTupleV1Codec.decode_to_dicts('[["NSF","DMS-1"]]') == [
        {
            "funder_name": "NSF",
            "awards": [{"award_ids": ["DMS-1"], "funding_scheme": [], "award_title": []}],
        }
    ]

    # 2. Pure canonical JSON dict fallback (full, partial award keys, empty awards, omitted awards, null name).
    canonical_payload = json.dumps(
        [
            {
                "funder_name": "NIH",
                "awards": [
                    {
                        "award_ids": ["R01-GM12345"],
                        "funding_scheme": ["R01"],
                        "award_title": ["Cellular Dynamics"],
                    },
                    {"award_ids": ["P30-CA001"]},
                ],
            },
            {"funder_name": "DFG"},
            {"funder_name": "DOE", "awards": []},
            {"funder_name": None, "awards": [{"funding_scheme": ["Horizon 2020"]}]},
        ],
        ensure_ascii=False,
    )
    expected = [
        {
            "funder_name": "NIH",
            "awards": [
                {
                    "award_ids": ["R01-GM12345"],
                    "funding_scheme": ["R01"],
                    "award_title": ["Cellular Dynamics"],
                },
                {"award_ids": ["P30-CA001"], "funding_scheme": [], "award_title": []},
            ],
        },
        {
            "funder_name": "DFG",
            "awards": [{"award_ids": [], "funding_scheme": [], "award_title": []}],
        },
        {"funder_name": "DOE", "awards": []},
        {
            "funder_name": None,
            "awards": [{"award_ids": [], "funding_scheme": ["Horizon 2020"], "award_title": []}],
        },
    ]
    assert decode_ct1_to_dicts(canonical_payload) == expected
    assert json.loads(decode_ct1_to_canonical_json(canonical_payload)) == expected

    # 3. Mixed CT1 tuples + canonical dicts in one list.
    mixed = '[["NSF","DMS-1"],{"funder_name":"ERC","awards":[{"award_ids":["888"],"award_title":["Quantum"]}]}]'
    expected_mixed = [
        {
            "funder_name": "NSF",
            "awards": [{"award_ids": ["DMS-1"], "funding_scheme": [], "award_title": []}],
        },
        {
            "funder_name": "ERC",
            "awards": [{"award_ids": ["888"], "funding_scheme": [], "award_title": ["Quantum"]}],
        },
    ]
    assert CompactTupleV1Codec.decode_to_dicts(mixed) == expected_mixed
    assert CompactTupleV1Codec.decode_to_canonical_json(mixed) == json.dumps(
        expected_mixed, separators=(",", ":")
    )

    # 4. Malformed dicts and non-list/non-mapping entries must still raise ValueError strictly.
    bad_inputs = [
        '{"funder_name":"NSF","awards":[]}',
        "[{}]",
        '[{"name":"NSF","awards":[]}]',
        '[{"funder_name":"NSF","awards":[],"extra":1}]',
        '[{"funder_name":123,"awards":[]}]',
        '[{"funder_name":true,"awards":[]}]',
        '[{"funder_name":"NSF","awards":null}]',
        '[{"funder_name":"NSF","awards":"R01"}]',
        '[{"funder_name":"NSF","awards":[["R01"]]}]',
        '[{"funder_name":"NSF","awards":[{"award_ids":["R01"],"unknown":[]}]}]',
        '[{"funder_name":"NSF","awards":[{"award_ids":"R01"}]}]',
        '[{"funder_name":"NSF","awards":[{"award_ids":null}]}]',
        '[{"funder_name":"NSF","awards":[{"award_ids":[123]}]}]',
        '[{"funder_name":"NSF","awards":[{"funding_scheme":[null]}]}]',
        '[{"funder_name":"NSF","awards":[{"award_title":[false]}]}]',
        "[123]",
        "[null]",
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            CompactTupleV1Codec.decode_to_dicts(bad)


def test_default_inkling_profile_max_num_seqs_and_loop_guard() -> None:
    profile = get_profile("inkling-2-mini")
    assert profile.engine.max_num_seqs == 1024
    assert profile.engine.max_num_batched_tokens == 16384
    assert profile.engine.loop_guard.enabled is False

    comp_cfg = profile.engine.compilation_config_dict()
    assert comp_cfg is not None
    assert comp_cfg["max_decode_cudagraph_capture_requests"] == 1024
    assert comp_cfg["max_decode_cudagraph_capture_tokens"] == 8192
    assert comp_cfg["max_prefill_cudagraph_capture_tokens"] == 16384

    custom_guard = LoopGuardSpec(enabled=True, min_period_tokens=4, min_consecutive_repeats=5)
    assert custom_guard.min_period_tokens == 4
    with pytest.raises(ValueError, match="loop guard"):
        LoopGuardSpec(enabled=True, min_period_tokens=3, min_consecutive_repeats=5)
    with pytest.raises(ValueError, match="loop guard"):
        LoopGuardSpec(enabled=True, min_period_tokens=4, min_consecutive_repeats=2)
