import unittest
import numpy as np
from development.predict.common.plan6_metrics import (
    mean_statistics, aggregate_mean, bootstrap_indices, paired_bootstrap, holm,
    probability_statistics, quantile_statistics, aggregate_probability, aggregate_quantile,
)


class MetricContract(unittest.TestCase):
    def test_aggregate_weights_ticks_not_days_and_handles_undefined(self):
        y = np.tile(np.arange(1, 5.)[:, None], (1, 6))
        p, valid = np.ones_like(y), np.ones_like(y, bool)
        days = [mean_statistics(p[:1], y[:1], valid[:1]), mean_statistics(p[1:], y[1:], valid[1:])]
        summary = aggregate_mean(days, np.ones(6))
        np.testing.assert_array_equal(summary["mse"], [3.5]*6)
        self.assertAlmostEqual(summary["S"], 3.5)
        self.assertEqual(summary["pearson_ic"], [None]*6)
        self.assertEqual(summary["nonzero_direction_accuracy"], [1]*6)
        p[0, 0] = np.nan
        valid[0, 0] = False
        with self.assertRaises(ValueError):
            mean_statistics(p, y, valid)

    def test_common_paired_draws_ratio_and_zero_baseline(self):
        model = np.tile(np.array([1., 9.])[:, None], (1, 6))
        base, n = 4*model, np.tile(np.array([1, 3])[:, None], (1, 6))
        indices = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        result = paired_bootstrap(model, base, n, n, np.ones(6), indices)
        self.assertEqual(result["improvement_S"], 7.5)
        self.assertEqual(result["intervals"]["S_improvement_percent"]["observed"], 75)
        self.assertEqual(result["intervals"]["S_improvement_percent"]["lower"], 75)
        self.assertEqual(result["intervals"]["S_improvement_percent"]["upper"], 75)
        self.assertEqual(result["one_sided_centered_p"], .2)
        base[:, 0] = 0
        result = paired_bootstrap(model, base, n, n, np.ones(6), indices)
        interval = result["intervals"]["mse_improvement_percent"]
        self.assertIsNone(interval["observed"][0])
        self.assertIsNone(interval["lower"][0])
        self.assertEqual(interval["undefined_draws"][0], 4)
        self.assertIsNone(result["intervals"]["mean_horizon_mse_improvement_percent"]["observed"])
        with self.assertRaises(ValueError):
            paired_bootstrap(model, base, n, n+1, np.ones(6), indices)

    def test_blocks_stay_contiguous_and_holm_keeps_missing_comparisons(self):
        a = bootstrap_indices(12, draws=8, block=5)
        np.testing.assert_array_equal(a, bootstrap_indices(12, draws=8, block=5))
        np.testing.assert_array_equal(np.diff(a[:, :5], axis=1), np.ones((8, 4)))
        np.testing.assert_array_equal(np.diff(a[:, 5:10], axis=1), np.ones((8, 4)))
        self.assertTrue((a >= 0).all() and (a < 12).all())
        result = holm([.001, .01, .03, None], family_size=4)
        np.testing.assert_allclose(result["adjusted_p"], [.004, .03, .06, 1])
        self.assertEqual(result["reject_005"], [True, True, False, False])
        with self.assertRaises(ValueError):
            holm([.01]*43)

    def test_probability_zero_class_and_quantile_reordering(self):
        p = np.array([[0., 1., 0.], [0., .25, .75]])
        result = probability_statistics(p, np.array([-1., 2.]))
        self.assertEqual(result["zero_probability_actual_class"], 1)
        self.assertAlmostEqual(result["sum_brier"], 2.125)
        self.assertEqual(result["reliability_bins"][1]["count"][-1], 1)
        result = quantile_statistics(np.array([[2., 0., 1.]]), np.array([1.]))
        self.assertEqual(result["crossed_count"], 1)
        self.assertEqual(result["covered_count"], 1)
        self.assertEqual(result["width_sum"], 2)
        np.testing.assert_allclose(result["ordered_pinball_sum"], [.1, 0., .1])

    def test_probability_and_quantile_aggregation_are_count_weighted(self):
        perfect = probability_statistics(np.array([[0., 1., 0.]]), np.array([0.]))
        wrong = probability_statistics(np.array([[1., 0., 0.]]*3), np.array([1.]*3))
        aggregate = aggregate_probability([perfect, wrong])
        self.assertEqual(aggregate["count"], 4)
        self.assertEqual(aggregate["brier"], 1.5)
        single = quantile_statistics(np.array([[0., 1., 2.]]), np.array([1.]))
        daily = {key: [value]*6 for key, value in single.items()}
        aggregate = aggregate_quantile([daily, daily], [2]*6)
        self.assertEqual(aggregate["count"], [2]*6)
        self.assertAlmostEqual(aggregate["normalized_ordered_pinball"], 1/30)
        self.assertEqual(aggregate["coverage_80"], [1]*6)


if __name__ == "__main__":
    unittest.main()
