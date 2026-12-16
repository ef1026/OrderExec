import copy
import unittest
import numpy as np

from development.predict.common.plan6_selection import choose_axis, score_days, final_round_mapping


def candidate(value, sse=(5., 5.), complexity=10):
    days = [{"day": f"2023-07-0{i+1}", "key_hash": str(i), "mean": {"count": [1]*6, "sse": [error]*6}}
            for i, error in enumerate(sse)]
    return {"value": value, "complexity": complexity, "rounds": 20, "input_dim": complexity,
            "folds": [{"scale": [1.]*6, "seed_days": [copy.deepcopy(days) for _ in range(3)]} for _ in range(3)]}


class SelectionRules(unittest.TestCase):
    def test_one_se_simple_choice_and_unpaired_rejection(self):
        best = candidate("C", (1., 9.), 30)
        simple = candidate("B", (1.1, 9.1), 10)
        worse = candidate("A", (20., 20.), 5)
        result = choose_axis([best, simple, worse], "config")
        self.assertEqual(result["chosen"], "B")
        self.assertEqual(result["best_score_candidate"], "C")
        self.assertNotIn("A", result["eligible"])
        simple["folds"][0]["seed_days"][0][0]["key_hash"] = "wrong"
        with self.assertRaisesRegex(ValueError, "populations"):
            choose_axis([best, simple], "config")

    def test_count_weighting_seed_loss_not_prediction_ensemble(self):
        days = [{"day": "a", "key_hash": "a", "mean": {"count": [1]*6, "sse": [100]*6}},
                {"day": "b", "key_hash": "b", "mean": {"count": [9]*6, "sse": [0]*6}}]
        self.assertEqual(score_days([days, days, days], [1]*6), 10)
        for axis, first, second in (("window", "W0", "W1"), ("mode", "T1", "T2"), ("pack", "P1", "P2")):
            result = choose_axis([candidate(second), candidate(first)], axis)
            self.assertEqual(result["chosen"], first)

    def test_branch_type_fallback_and_median_ceil(self):
        tasks, records = [], {}
        for fold in (1, 2, 3):
            for seed in (0, 1, 2):
                key = f"{fold}-{seed}"
                tasks.append({"task_id": key, "family": "mlp", "symbol": "IM", "config": "A", "mode": "T2",
                              "pack": "P2", "window": "W0", "fold": fold, "seed": seed})
                records[key] = {"members": {"joint": {"selection": {"network": {"epochs": fold+seed+1}}}}}
        result = final_round_mapping(tasks, records, "mlp", "IM", "C", "T2")
        self.assertTrue(result["fallback_same_family_target_A"])
        self.assertEqual(result["selected"]["joint"]["network"]["epochs"], 4)
        self.assertEqual(len(result["source_task_ids"]), 9)


if __name__ == "__main__":
    unittest.main()
