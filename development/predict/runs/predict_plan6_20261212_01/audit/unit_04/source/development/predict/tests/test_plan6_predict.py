import unittest
import numpy as np
from development.predict.common.plan6_predict import day_statistics, calibration_statistics


class PredictionStatistics(unittest.TestCase):
    def test_invalid_future_target_keeps_prediction_population(self):
        y = np.ones((4, 6))
        valid = np.ones_like(y, bool)
        valid[0, 0] = False
        y[0, 0] = np.nan
        result = day_statistics({"mean_ticks": np.zeros_like(y)}, {"target_ticks": y, "valid_mask": valid})
        self.assertEqual(result["ready_count"], 4)
        self.assertEqual(result["mean"]["count"], [3, 4, 4, 4, 4, 4])
        self.assertEqual(result["complete_mean"]["count"], [3]*6)
        prediction = np.zeros_like(y)
        prediction[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite prediction"):
            day_statistics({"mean_ticks": prediction}, {"target_ticks": y, "valid_mask": valid})

    def test_frozen_calibration_bins_include_tails_and_ties(self):
        p = np.repeat(np.array([-2., 0., 2.])[:, None], 6, axis=1)
        labels = {"target_ticks": p+1, "valid_mask": np.ones_like(p, bool)}
        bins = calibration_statistics(p, labels, [[0.]*9]*6)
        self.assertEqual(bins[0]["count"], [1]+[0]*8+[2])
        self.assertEqual(sum(bins[0]["sum_target"]), 3)


if __name__ == "__main__":
    unittest.main()
