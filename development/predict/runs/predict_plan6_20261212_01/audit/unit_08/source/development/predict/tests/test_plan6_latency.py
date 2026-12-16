from dataclasses import replace
import unittest

import numpy as np

from development.predict.common.plan6_latency import construct_inputs, timing_distribution, REPETITIONS
from development.predict.tests.test_plan6_features import session


class LatencyInputs(unittest.TestCase):
    def test_causal_feature_timing_does_not_include_future_snapshots(self):
        own, donor = session("IM"), session("ETF")
        data = {"raw_row": np.array([80, 100]), "timestamp_ns": own.ts[[80, 100]]}
        task = {"symbol": "IM", "family": "gru", "pack": "P4", "lag_ms": 1000}
        before = construct_inputs(task, data, np.array([0, 1]), own, donor)
        changed_own = replace(own, bid=own.bid.copy(), ask=own.ask.copy(), volume=own.volume.copy())
        changed_donor = replace(donor, bid=donor.bid.copy(), ask=donor.ask.copy(), turnover=donor.turnover.copy())
        changed_own.bid[101:] += 1000
        changed_own.ask[101:] += 1000
        changed_own.volume[101:] += 1000
        changed_donor.bid[101:] += 1
        changed_donor.ask[101:] += 1
        changed_donor.turnover[101:] += 1000
        after = construct_inputs(task, data, np.array([0, 1]), changed_own, changed_donor)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        self.assertEqual(before["sequence"].shape, (2, 61, 12))
        self.assertEqual(before["x"].shape, (2, 92))

    def test_latency_units_and_incomplete_measurement_rejection(self):
        record = timing_distribution([.002]*REPETITIONS)
        self.assertEqual(record["mean_ms"], 2.)
        self.assertEqual(record["p99_ms"], 2.)
        with self.assertRaises(ValueError):
            timing_distribution([.002]*(REPETITIONS-1))


if __name__ == "__main__":
    unittest.main()
