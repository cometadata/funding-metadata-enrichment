"""Regression tests for multilingual normalization, JSON format gating, and mixed-reward shaping."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluate_predictions import Award, Funder, award_ids_match, normalize_award_id, similarity
from funding_reward import (
    FundingExtractionEnv,
    compute_shaped_reward,
    extract_funders_with_status,
)


class _DummyRenderer:
    def build_generation_prompt(self, messages):
        return messages

    def get_stop_sequences(self):
        return []

    def parse_response(self, action):
        return {"role": "assistant", "content": action}, True


def test_multilingual_acronyms_and_cjk_abbreviations():
    # Cyrillic acronyms
    assert similarity("РНФ", "Российский научный фонд") >= 0.8
    assert similarity("РФФИ", "Российский фонд фундаментальных исследований") >= 0.8
    assert similarity("РНФ", "Российский фонд фундаментальных исследований") < 0.8

    # CJK institutional abbreviations
    assert similarity("厚労省", "厚生労働省") >= 0.8
    assert similarity("科技部", "科学技术部") >= 0.8
    assert similarity("文科省", "文部科学省") >= 0.8
    # Generic suffix / unrelated CJK organizations must NOT match
    assert similarity("大学", "東京大学") < 0.8
    assert similarity("日本", "日本学術振興会") < 0.8
    assert similarity("日本学術振興会", "日本医療研究開発機構") < 0.8

    # Extended Latin diacritics
    assert similarity("NCN", "Narodowe Centrum Nauki") >= 0.8
    assert similarity("GAČR", "Grantová agentura České republiky") >= 0.8


def test_unicode_award_id_normalization():
    assert award_ids_match("№ 23–44–001", "23-44-001")
    assert award_ids_match("２０２０－ＡＢＣ", "2020-ABC")
    assert award_ids_match("#12345\u300067", "1234567")
    assert normalize_award_id("2020—01−99") == "20200199"


def test_extract_funders_with_status():
    funders, ok = extract_funders_with_status("[]")
    assert funders == [] and ok is True

    funders, ok = extract_funders_with_status("not json")
    assert funders == [] and ok is False

    funders, ok = extract_funders_with_status('[{"funder_name": "NSF", "awards": []}')
    assert funders == [] and ok is False

    funders, ok = extract_funders_with_status('"just a string"')
    assert funders == [] and ok is False


def test_env_penalizes_garbage_on_empty_gold_and_rewards_valid_empty_array():
    renderer = _DummyRenderer()
    env = FundingExtractionEnv(renderer=renderer, funding_statement="No funding.", gold_funders=[])

    bad = asyncio.run(env.step("Sorry, there is no funding here."))
    assert bad.reward == 0.0
    assert bad.metrics["format_valid"] == 0.0

    good = asyncio.run(env.step("[]"))
    assert good.reward == 1.0
    assert good.metrics["format_valid"] == 1.0

    fp = asyncio.run(env.step('[{"funder_name": "Hallucinated Org", "awards": []}]'))
    assert fp.reward == 0.0
    assert fp.metrics["format_valid"] == 1.0


def test_f1_four_field_masking_and_owner_set_reward():
    gold = [
        Funder("National Science Foundation", [Award(award_ids=["G1"], funding_scheme=["Scheme X"], award_title=["Title Y"])]),
        Funder("Wellcome Trust", [Award(award_ids=["G1"], funding_scheme=[], award_title=[])]),
    ]
    pred_both = [
        Funder("National Science Foundation", [Award(award_ids=["G1"], funding_scheme=["Scheme X"], award_title=["Title Y"])]),
        Funder("Wellcome Trust", [Award(award_ids=["G1"], funding_scheme=[], award_title=[])]),
    ]
    pred_one_owner = [
        Funder("National Science Foundation", [Award(award_ids=["G1"], funding_scheme=["Scheme X"], award_title=["Title Y"])]),
        Funder("Wellcome Trust", [Award(award_ids=[], funding_scheme=[], award_title=[])]),
    ]
    w = (0.40, 0.30, 0.125, 0.125)
    r_both, m_both = compute_shaped_reward(
        gold, pred_both, weights=w, flat_id_weight=0.05, beta=1.0, owner_set_weight=0.15
    )
    r_one, m_one = compute_shaped_reward(
        gold, pred_one_owner, weights=w, flat_id_weight=0.05, beta=1.0, owner_set_weight=0.15
    )
    assert abs(r_both - 1.0) < 1e-6
    assert m_both["owner_set_score"] == 1.0
    assert m_one["owner_set_score"] < 0.5
    assert r_both > r_one + 0.15

    # Masking scheme & title (e.g. legacy_preprint) still normalizes perfect funder+ID to 1.0
    pred_no_opt = [
        Funder("National Science Foundation", [Award(award_ids=["G1"], funding_scheme=[], award_title=[])]),
        Funder("Wellcome Trust", [Award(award_ids=["G1"], funding_scheme=[], award_title=[])]),
    ]
    r_masked, _ = compute_shaped_reward(
        gold,
        pred_no_opt,
        weights=w,
        flat_id_weight=0.05,
        beta=1.0,
        score_scheme=False,
        score_title=False,
        owner_set_weight=0.15,
    )
    assert abs(r_masked - 1.0) < 1e-6
