"""Unit tests for free-tier Tinker guards, checkpoint selection, scoring, and paired bootstrap CIs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import evaluate
import train


def _make_fake_tinker(state_base_models: dict[str, str]):
    class _Future:
        def __init__(self, val):
            self._val = val

        def result(self):
            return self._val

    class RestClient:
        def get_weights_info_by_tinker_path(self, tinker_path: str):
            base = state_base_models.get(tinker_path, train.FREE_MODEL)
            return _Future(types.SimpleNamespace(base_model=base))

    class ServiceClient:
        def create_lora_training_client(self, base_model: str, rank: int = 64):
            return ("lora", base_model, rank)

        async def create_lora_training_client_async(self, base_model: str, rank: int = 64):
            return ("lora_async", base_model, rank)

        def create_sampling_client(self, model_path: str | None = None, base_model: str | None = None):
            return ("samp", base_model, model_path)

        async def create_sampling_client_async(self, model_path: str | None = None, base_model: str | None = None):
            return ("samp_async", base_model, model_path)

        def create_training_client_from_state(self, path: str, user_metadata=None):
            return ("state", path)

        async def create_training_client_from_state_async(self, path: str, user_metadata=None):
            return ("state_async", path)

        def create_training_client_from_state_with_optimizer(self, path: str, user_metadata=None):
            return ("state_opt", path)

        async def create_training_client_from_state_with_optimizer_async(self, path: str, user_metadata=None):
            return ("state_opt_async", path)

    return types.SimpleNamespace(ServiceClient=ServiceClient, RestClient=RestClient)


class TestFreeTierGuards(unittest.TestCase):
    def test_hooks_enforce_free_model_across_all_constructors(self):
        fake = _make_fake_tinker({
            "tinker://free-run/weights/000100": train.FREE_MODEL,
            "tinker://paid-run/weights/000100": "thinkingmachines/Inkling-2-Mini:peft:262144",
        })
        train.install_free_tier_hooks(fake)
        client = fake.ServiceClient()

        # Free model succeeds
        self.assertEqual(client.create_lora_training_client(train.FREE_MODEL)[1], train.FREE_MODEL)
        self.assertEqual(
            asyncio.run(
                client.create_sampling_client_async(
                    base_model=train.FREE_MODEL, model_path="tinker://free-run/weights/000100"
                )
            )[1],
            train.FREE_MODEL,
        )
        self.assertEqual(client.create_training_client_from_state("tinker://free-run/weights/000100")[1], "tinker://free-run/weights/000100")

        # Non-free base_model is blocked
        with self.assertRaises(AssertionError):
            client.create_lora_training_client("thinkingmachines/Inkling-2-Mini")
        with self.assertRaises(AssertionError):
            asyncio.run(client.create_lora_training_client_async("thinkingmachines/Inkling-2-Mini:peft:262144"))

        # Non-free state path is blocked even if free base_model is passed alongside it
        with self.assertRaises(AssertionError):
            client.create_sampling_client(
                base_model=train.FREE_MODEL, model_path="tinker://paid-run/weights/000100"
            )
        with self.assertRaises(AssertionError):
            asyncio.run(
                client.create_sampling_client_async(
                    base_model=train.FREE_MODEL, model_path="tinker://paid-run/weights/000100"
                )
            )
        with self.assertRaises(AssertionError):
            client.create_training_client_from_state("tinker://paid-run/weights/000100")
        with self.assertRaises(AssertionError):
            asyncio.run(client.create_training_client_from_state_with_optimizer_async("tinker://paid-run/weights/000100"))


class TestCheckpointAndCostGates(unittest.TestCase):
    def test_best_sft_and_grpo_selection_and_zero_cost_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "sft").mkdir()
            (run / "grpo").mkdir()
            (run / "sft/checkpoints.jsonl").write_text(
                "\n".join([
                    json.dumps({"name": "000025", "state_path": "s25", "rolling": True}),
                    json.dumps({"name": "000050", "state_path": "s50", "sampler_path": "p50"}),
                    json.dumps({"name": "000100", "state_path": "s100", "sampler_path": "p100"}),
                ]) + "\n",
                encoding="utf-8",
            )
            (run / "sft/metrics.jsonl").write_text(
                "\n".join([
                    json.dumps({"step": 25, "test/nll": 0.005, "cost/cumulative_usd": 0.0}),
                    json.dumps({"step": 50, "test/nll": 0.014, "cost/cumulative_usd": 0.0}),
                    json.dumps({"step": 100, "test/nll": 0.011, "cost/cumulative_usd": 0.0}),
                ]) + "\n",
                encoding="utf-8",
            )
            best_sft = train.best_sft_checkpoint(run)
            self.assertEqual(best_sft["name"], "000100")
            self.assertEqual(train.verify_zero_cost(run, "sft"), 0.0)

            (run / "grpo/checkpoints.jsonl").write_text(
                "\n".join([
                    json.dumps({"name": "000020", "batch": 20, "state_path": "g20", "sampler_path": "gp20"}),
                    json.dumps({"name": "000040", "batch": 40, "state_path": "g40", "sampler_path": "gp40"}),
                ]) + "\n",
                encoding="utf-8",
            )
            (run / "grpo/metrics.jsonl").write_text(
                "\n".join([
                    json.dumps({"step": 20, "test/env/all/reward/total": 0.921, "cost/cumulative_usd": 0.0}),
                    json.dumps({"step": 40, "test/env/all/reward/total": 0.915, "cost/cumulative_usd": 0.0}),
                ]) + "\n",
                encoding="utf-8",
            )
            best_rl = train.best_grpo_checkpoint(run)
            self.assertEqual(best_rl["name"], "000020")

            (run / "grpo/metrics.jsonl").write_text(
                json.dumps({"step": 20, "cost/step_usd": 0.01}) + "\n", encoding="utf-8"
            )
            with self.assertRaises(RuntimeError):
                train.verify_zero_cost(run, "grpo")


class TestEvaluationAndOwnership(unittest.TestCase):
    def test_historical_unicode_bootstrap_and_ownership(self):
        gold = [
            {
                "row_key": "bare/test/1",
                "id": "w1",
                "funding_statement": "Поддержано РНФ № 23–44–001.",
                "funders": [
                    {
                        "funder_name": "Российский научный фонд",
                        "awards": [{"award_ids": ["23-44-001"], "funding_scheme": [], "award_title": []}],
                    }
                ],
                "source": "openalex_non_english",
                "statement_language": "ru",
            },
            {
                "row_key": "bare/test/2",
                "id": "w2",
                "funding_statement": "Supported by NSF 0856285.",
                "funders": [
                    {
                        "funder_name": "NSF",
                        "awards": [{"award_ids": ["0856285"], "funding_scheme": [], "award_title": []}],
                    }
                ],
                "source": "legacy_preprint",
                "statement_language": "en",
            },
        ]
        preds_better = [
            {
                "row_key": "bare/test/1",
                "funding_statement": gold[0]["funding_statement"],
                "predicted_text": '[{"funder_name":"РНФ","awards":[{"award_ids":["№ 23–44–001"],"funding_scheme":[],"award_title":[]}]}]',
                "predicted_funders": [
                    {"funder_name": "РНФ", "awards": [{"award_ids": ["№ 23–44–001"], "funding_scheme": [], "award_title": []}]}
                ],
                "stop_reason": "stop",
                "n_output_tokens": 25,
                "parse_ok": True,
            },
            {
                "row_key": "bare/test/2",
                "funding_statement": gold[1]["funding_statement"],
                "predicted_text": '[{"funder_name":"NSF","awards":[{"award_ids":["0856285"],"funding_scheme":[],"award_title":[]}]}]',
                "predicted_funders": [
                    {"funder_name": "NSF", "awards": [{"award_ids": [856285], "funding_scheme": [], "award_title": []}]}
                ],
                "stop_reason": "stop",
                "n_output_tokens": 20,
                "parse_ok": True,
            },
        ]
        # Fix leading zero in second pred to test exact match
        preds_better[1]["predicted_funders"][0]["awards"][0]["award_ids"] = ["0856285"]
        preds_base = [
            dict(preds_better[0], predicted_text="[]", predicted_funders=[]),
            preds_better[1],
        ]

        modes_better, cnt_better = evaluate.score_all_modes(gold, preds_better)
        _, cnt_base = evaluate.score_all_modes(gold, preds_base)
        self.assertEqual(modes_better["unicode_balanced"]["funder"]["f1"], 1.0)
        self.assertEqual(modes_better["unicode_balanced"]["award_id"]["f1"], 1.0)

        ci = evaluate.paired_intervals(
            cnt_base["unicode_balanced"],
            cnt_better["unicode_balanced"],
            [evaluate.paper_key(r) for r in gold],
            replicates=500,
        )
        self.assertGreaterEqual(ci["funder"][1], ci["funder"][0])

        stmt = "Joint grant by NSF and BSF 2021700."
        own_gold = [
            {
                "id": "c1",
                "cohort": "shared",
                "stratum": "implicit",
                "funding_statement": stmt,
                "funding_statement_sha256": hashlib.sha256(stmt.encode()).hexdigest(),
                "focal_award_id": "2021700",
                "owners": ["NSF", "BSF"],
            }
        ]
        own_pred = [
            {
                "id": "c1",
                "funding_statement": stmt,
                "predicted_funders": [
                    {"funder_name": "NSF", "awards": [{"award_ids": ["2021700"], "funding_scheme": [], "award_title": []}]},
                    {"funder_name": "BSF", "awards": [{"award_ids": ["2021700"], "funding_scheme": [], "award_title": []}]},
                ],
            }
        ]
        own_res = evaluate.score_ownership(own_gold, own_pred)
        self.assertEqual(own_res["shared"]["exact_owner_set_rate"], 1.0)
        self.assertEqual(own_res["shared"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
