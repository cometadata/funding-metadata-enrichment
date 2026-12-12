"""Unit tests for paper-disjoint data preparation, top-up stratification, and script-aware degradation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import prepare


class TestPrepareSplits(unittest.TestCase):
    def test_conflict_resolution_prefers_higher_authority_source(self):
        stmt = "Supported by NIH grant R01-12345."
        legacy_row = {
            "row_key": "degraded/train/1",
            "funding_statement": stmt,
            "original": stmt,
            "funders": [
                {"funder_name": "NIH", "awards": [{"award_ids": ["R01-12345"], "funding_scheme": [], "award_title": []}]}
            ],
            "id": "p1",
            "source": "legacy_preprint",
            "statement_language": "en",
            "representation": "degraded/train",
        }
        reviewed_row = {
            "row_key": "assignment_training/train/1",
            "funding_statement": stmt,
            "original": stmt,
            "funders": [
                {
                    "funder_name": "National Institutes of Health",
                    "awards": [{"award_ids": ["R01-12345"], "funding_scheme": ["R01"], "award_title": []}],
                }
            ],
            "id": "p1",
            "source": "assignment_training",
            "statement_language": "en",
            "representation": "assignment_training/train",
        }
        parts, audit = prepare.partition_groups([legacy_row, reviewed_row], [])
        self.assertEqual(audit["conflicts_resolved"], 1)
        all_rows = [r for rows in parts.values() for r in rows]
        self.assertEqual(len(all_rows), 1)
        self.assertEqual(all_rows[0]["source"], "assignment_training")
        self.assertEqual(all_rows[0]["funders"][0]["funder_name"], "National Institutes of Health")

    def test_transitive_benchmark_exclusion_across_doi_pmcid_and_text(self):
        train_a = {
            "row_key": "oa/1",
            "funding_statement": "Supported by Joint Grant 1425.",
            "original": "Supported by Joint Grant 1425.",
            "funders": [],
            "doi": "https://doi.org/10.1186/S12978-015-0005-Z",
            "pmcid": "PMC4367832",
            "source": "openalex_published_en",
            "statement_language": "en",
            "representation": "degraded/train",
        }
        train_b = {
            "row_key": "oa/2",
            "funding_statement": "Different representation of same paper.",
            "original": "Different representation of same paper.",
            "funders": [],
            "pmcid": "PMC4367832",
            "source": "openalex_published_en",
            "statement_language": "en",
            "representation": "with_context/train",
        }
        train_c = {
            "row_key": "oa/3",
            "funding_statement": "Supported by Completely Unrelated Grant 9999.",
            "original": "Supported by Completely Unrelated Grant 9999.",
            "funders": [],
            "doi": "10.1000/unrelated",
            "source": "openalex_published_en",
            "statement_language": "en",
            "representation": "degraded/train",
        }
        heldout_ownership = {
            "id": "case-1",
            "funding_statement": "Excerpt text",
            "source_doi": "10.1186/s12978-015-0005-z",
        }
        parts, audit = prepare.partition_groups([train_a, train_b, train_c], [heldout_ownership])
        self.assertEqual(audit["heldout_train_rows_removed"], 2)
        kept = [r["row_key"] for rows in parts.values() for r in rows]
        self.assertEqual(kept, ["oa/3"])

    def test_synthetic_excluded_from_rl_partitions(self):
        synth_rows = [
            {
                "row_key": f"synth/{i}",
                "funding_statement": f"Synthetic funding statement {i}",
                "original": f"Synthetic funding statement {i}",
                "funders": [{"funder_name": f"Funder {i}", "awards": []}],
                "id": f"s-{i}",
                "source": "legacy_synthetic",
                "statement_language": "en",
                "representation": "degraded/synthetic",
            }
            for i in range(30)
        ]
        parts, _ = prepare.partition_groups(synth_rows, [], synth_sft_groups=20, synth_eval_groups=5)
        self.assertEqual(parts["rl"], [])
        self.assertEqual(parts["rl_eval"], [])
        self.assertEqual(len(parts["sft"]), 20)
        self.assertEqual(len(parts["sft_eval"]), 5)

    def test_canonicalize_funders_key_order(self):
        raw = [{"funder_name": "NSF", "awards": [{"award_title": ["T"], "funding_scheme": ["S"], "award_ids": ["0856285"]}]}]
        out = prepare.canonicalize_funders(raw)
        self.assertEqual(list(out[0].keys()), ["funder_name", "awards"])
        self.assertEqual(list(out[0]["awards"][0].keys()), ["award_ids", "funding_scheme", "award_title"])

    def test_trim_neighbor_side_preserves_statement_and_bounds_context(self):
        long_before = "\n\n".join(f"Paragraph before {i} " + ("word " * 120) for i in range(60))
        long_after = "\n\n".join(f"Paragraph after {i} " + ("word " * 120) for i in range(60))
        rec = {
            "id": "u1",
            "funding_statement": "Supported by JSPS KAKENHI Grant Number JP21H04907.",
            "context_before": long_before,
            "context_after": long_after,
        }
        full_text, was_trimmed = prepare.build_topup_full_text(rec, max_side_chars=4000)
        self.assertTrue(was_trimmed)
        self.assertIn(rec["funding_statement"], full_text)
        self.assertLess(len(full_text), 11000)

    def test_stratified_topup_holdout_keeps_components_intact(self):
        components = {
            i: [{"id": f"ja_{i}", "statement_language": "ja", "funding_statement": f"JSPS {i}", "funders": [], "source": "openalex_non_english"}]
            for i in range(10)
        }
        components[99] = [
            {"id": "ja_dup_a", "statement_language": "ja", "funding_statement": "Shared text", "funders": [], "source": "openalex_non_english"},
            {"id": "ja_dup_b", "statement_language": "ja", "funding_statement": "Shared text", "funders": [], "source": "openalex_non_english"},
        ]
        test_recs, train_comps = prepare.split_topup_test_vs_train(components)
        test_ids = {r["id"] for r in test_recs}
        train_ids = {r["id"] for members in train_comps.values() for r in members}
        self.assertFalse(test_ids & train_ids)
        self.assertEqual(len(test_ids) + len(train_ids), 12)
        # Paired component members must stay together in either test or train
        self.assertIn(len({"ja_dup_a", "ja_dup_b"} & test_ids), (0, 2))

    def test_script_aware_degradation_is_deterministic(self):
        row = {
            "row_key": "bare/1",
            "id": "w1",
            "funding_statement": "本研究は科研費（JP20K12345）の助成を受けたものです。",
            "statement_language": "ja",
        }
        d1 = prepare.make_degraded_row(row, "degraded_openalex/bare", "oa_bare_deg")
        d2 = prepare.make_degraded_row(row, "degraded_openalex/bare", "oa_bare_deg")
        self.assertEqual(d1["funding_statement"], d2["funding_statement"])
        self.assertEqual(d1["augmentation"], d2["augmentation"])


if __name__ == "__main__":
    unittest.main()
