import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from development.predict.common.plan6_comparison import compare_family, comparison_rows, require_paired, read_metrics
from development.predict.common.plan6_metrics import mean_statistics, bootstrap_indices
from development.predict.common.plan6_storage import PartitionWriter, json_new


class FinalComparisons(unittest.TestCase):
    def fixture(self):
        def days(offset):
            result = []
            for d in range(6):
                y = np.ones((d+1, 6))
                valid = np.ones_like(y, bool)
                result.append({"day": f"2025-01-{d+1:02}", "key_hash": str(d), "ready_count": len(y),
                    "count": [len(y)]*6, "zero": mean_statistics(np.zeros_like(y), y, valid),
                    "mean": mean_statistics(y+offset, y, valid)})
            return result
        return [days(x) for x in (1, 2, 3)], days(4)

    def test_seed_rmse_is_mean_of_roots_and_all_baselines_share_samples(self):
        seeds, ridge = self.fixture()
        result = compare_family(seeds, ridge, [1]*6, bootstrap_indices(6, draws=20), bootstrap_indices(6, draws=20, block=5))
        self.assertEqual(result["seed_metrics"]["rmse"]["mean"], [2]*6)
        self.assertEqual(result["seed_metrics"]["rmse"]["sample_std"], [1]*6)
        self.assertNotEqual(result["seed_metrics"]["rmse"]["mean"][0], np.sqrt(14/3))
        self.assertFalse(result["predictions_ensembled"])
        self.assertAlmostEqual(result["baselines"]["P2_ridge"]["family_daily"]["improvement_S"], 16-14/3)
        tasks = [{"task_id": f"seed{x}"} for x in range(3)]
        rows, scores = comparison_rows("IM", "historical_2025", "mlp", tasks, {"task_id": "ridge"}, "keys", result)
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(scores), 6)
        self.assertEqual(rows[0]["mse_improvement_pct"], 93.75)
        self.assertEqual(rows[0]["n"], 21)
        self.assertEqual(rows[0]["mse_improvement_pct_lower_95"], 93.75)

    def test_equal_counts_cannot_hide_changed_keys_or_labels(self):
        seeds, ridge = self.fixture()
        for kind in ("key", "label", "date", "count"):
            bad = copy.deepcopy(seeds[0])
            if kind == "key":
                bad[0]["key_hash"] = "different"
            elif kind == "label":
                bad[0]["zero"]["sse"][0] += 1
            elif kind == "date":
                bad.pop()
            else:
                bad[0]["mean"]["count"][0] += 1
            with self.assertRaises(ValueError):
                require_paired(bad, ridge)

    def test_reader_uses_frozen_partition_identity_and_rejects_wrong_dates(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            identity = {"task_id": "example", "split": "historical_2025", "dates": ["2025-01-01"], "evaluation_scale": [1]*6}
            folder = run/"metrics/example/historical_2025"
            with PartitionWriter(folder, identity, free_floor=0) as writer:
                json_new(writer.path/"days.json", [{"day": "2025-01-01"}])
                writer.commit({"summary": {"count": [1]*6}})
            days, meta, source = read_metrics(run, {"task_id": "example"}, "historical_2025")
            self.assertEqual(meta["evaluation_scale"], [1]*6)
            self.assertEqual(len(source), 64)
            identity = {**identity, "task_id": "bad", "dates": ["2025-01-02"]}
            with PartitionWriter(run/"metrics/bad/historical_2025", identity, free_floor=0) as writer:
                json_new(writer.path/"days.json", days)
                writer.commit({"summary": {}})
            with self.assertRaisesRegex(ValueError, "coverage"):
                read_metrics(run, {"task_id": "bad"}, "historical_2025")


if __name__ == "__main__":
    unittest.main()
