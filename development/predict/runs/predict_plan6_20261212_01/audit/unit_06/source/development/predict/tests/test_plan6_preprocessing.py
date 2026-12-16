import unittest
import numpy as np
from development.predict.common.plan6_preprocessing import RobustInputs, TargetScale


class PreprocessingContract(unittest.TestCase):
    def test_missing_placeholders_excluded_and_flags_unchanged(self):
        x = np.array([[10., 1., 0.], [20., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        seen = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0]], bool)
        scale = RobustInputs.fit(x, seen, [False, True, False])
        self.assertEqual(scale.center[0], 15)
        self.assertEqual(scale.scale[0], 5)
        self.assertTrue(scale.all_missing[2])
        z = scale.transform(x, seen)
        np.testing.assert_array_equal(z[:, 0], [-1, 1, 0, 0])
        np.testing.assert_array_equal(z[:, 1], x[:, 1])
        np.testing.assert_array_equal(z[:, 2], 0)
        # Validation extremes are transformed with frozen training statistics.
        np.testing.assert_array_equal(scale.transform(np.array([[115., 1., 999.]]),
                                                      np.array([[1, 1, 0]], bool)), [[20., 1., 0.]])

    def test_sequence_tokens_count_each_occurrence(self):
        x = np.array([[[0.], [10.]], [[10.], [20.]]])
        scale = RobustInputs.fit(x, np.ones_like(x, bool), [False])
        self.assertEqual(scale.observed_counts[0], 4)
        self.assertEqual(scale.center[0], 10)
        self.assertEqual(scale.scale[0], 5)

    def test_target_unweighted_and_amplitude_no_mean(self):
        y = np.array([[2., 7.], [4., np.nan], [6., 7.]])
        valid = np.isfinite(y)
        scale = TargetScale.fit(y, valid)
        np.testing.assert_allclose(scale.mean, [4, 7])
        np.testing.assert_allclose(scale.std, [np.sqrt(8/3), 1])
        self.assertTrue(scale.constant[1])
        np.testing.assert_allclose(scale.inverse(scale.transform(y, valid))[valid], y[valid])
        amplitude = scale.transform(y, valid, amplitude=True)
        np.testing.assert_allclose(scale.inverse(amplitude, amplitude=True)[valid], y[valid])
        self.assertEqual(amplitude[0, 1], 7)


if __name__ == "__main__":
    unittest.main()
