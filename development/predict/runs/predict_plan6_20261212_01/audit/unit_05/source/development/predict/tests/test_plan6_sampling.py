import unittest
import numpy as np
from development.predict.common.plan6_sampling import sample_rows, history_policy, normalize_weights
from development.predict.common.market import NS


class SamplingContract(unittest.TestCase):
    def test_sparse_session_still_one_per_clock_bin_and_deterministic(self):
        start = int(np.datetime64("2022-07-22T09:30:00", "ns").astype(np.int64))
        ts = start+np.arange(60, 160)*NS
        ready = np.ones(100, bool)
        rows = sample_rows(ts, ready, "IM", "2022-07-22", 0)
        bins = (ts[rows]-start)*1000//(7200*NS)
        self.assertEqual(len(rows), len(np.unique(bins)))
        self.assertLess(len(rows), 100)
        np.testing.assert_array_equal(rows, sample_rows(ts, ready, "IM", "2022-07-22", 0))

    def test_windows_use_calendar_age_and_normalization_uses_fit_subset(self):
        days = np.arange(300)
        row_days = np.array([0, 47, 48, 173, 174, 236, 299])
        keep, _ = history_policy(days, row_days, "W1")
        np.testing.assert_array_equal(keep, [0, 0, 0, 0, 1, 1, 1])
        keep, _ = history_policy(days, row_days, "W2")
        np.testing.assert_array_equal(keep, [0, 0, 1, 1, 1, 1, 1])
        _, weight = history_policy(days, row_days, "W3")
        self.assertEqual(weight[-2], .5)
        self.assertEqual(weight[-1], 1.)
        normalized = normalize_weights(weight[-2:])
        np.testing.assert_allclose(normalized, [2/3, 4/3])
        with self.assertRaises(ValueError):
            history_policy(np.arange(125), np.array([1]), "W0")


if __name__ == "__main__":
    unittest.main()
