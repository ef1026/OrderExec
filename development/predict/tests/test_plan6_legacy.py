import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from development.predict.common.plan6_legacy import reference_inventory, aligned_legacy_features, common_statistics
from development.predict.common.plan6_storage import digest, json_new


class HistoricalReferences(unittest.TestCase):
    def test_only_causal_unavailability_may_remove_rows(self):
        labels = {"target_ticks": np.ones((3, 6)), "valid_mask": np.ones((3, 6), bool)}
        prediction = np.zeros((3, 6))
        prediction[1] = np.nan
        available = np.array([True, False, True])
        labels["valid_mask"][2, 0] = False
        record = common_statistics(prediction, available, labels)
        self.assertEqual(record["count"], [1, 2, 2, 2, 2, 2])
        self.assertEqual(record["mean"]["sse"], [1, 2, 2, 2, 2, 2])
        self.assertEqual(record["legacy_unavailable_count"], 1)
        labels["valid_mask"][1] = False
        available[1] = True
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            common_statistics(prediction, available, labels)

    def test_exact_keys_and_explicit_old_readiness(self):
        session = SimpleNamespace(session_id=0, ts=np.array([10, 20, 30]), contract=np.array(["a"]*3))
        data = {"x": np.array([[1., 2.], [3., 4.]]), "raw_row": np.array([0, 2]), "session_id": np.array([0, 0]),
                "timestamp_ns": np.array([10, 30]), "contract": np.array(["a", "a"])}
        features = np.array([[1., 2.], [9., 9.], [3., 4.]])
        with patch("development.predict.common.features.feature_matrix", return_value=(features, np.array([True, True, False]), [])):
            x, available = aligned_legacy_features(data, [session], "IM")
            np.testing.assert_array_equal(x, data["x"])
            np.testing.assert_array_equal(available, [True, False])
            data["timestamp_ns"][1] = 29
            with self.assertRaisesRegex(ValueError, "keys differ"):
                aligned_legacy_features(data, [session], "IM")

    def test_historical_source_manifest_does_not_hide_changed_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for symbol in ("IM", "ETF"):
                for method in ("ridge", "mlp"):
                    for seed in ((0,) if method == "ridge" else (0, 1, 2)):
                        folder = root/f"models/{symbol}_{method}_{seed}"
                        folder.mkdir(parents=True)
                        (folder/"weights.bin").write_bytes(b"test fixture")
                        json_new(folder/"complete.json", {"symbol": symbol, "method": method, "seed": seed, "decay": 0,
                            "group": "E5" if symbol == "IM" else "E6",
                            "horizons_seconds": [1, 2, 4, 8, 16, 32] if symbol == "IM" else [3, 6, 12, 24, 48, 96],
                            "files_sha256": {"weights.bin": digest(folder/"weights.bin")}})
                        rows.append({"path": str(folder.relative_to(root)), "complete_sha256": digest(folder/"complete.json")})
            frozen = root/"development/predict/runs/shared/decoupled_20261205_03/models_frozen.json"
            frozen.parent.mkdir(parents=True)
            json_new(frozen, {"models": rows})
            receipt = root/"compatibility.json"
            json_new(receipt, {"passed": True, "references": rows, "model_manifest_sha256": digest(frozen)})
            inventory = reference_inventory(root, receipt)
            self.assertEqual(len(inventory["references"]), 8)
            (root/rows[0]["path"]/"weights.bin").write_bytes(b"changed fixture")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                reference_inventory(root, receipt)


if __name__ == "__main__":
    unittest.main()
