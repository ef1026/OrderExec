import unittest
import numpy as np
from development.predict.common.plan6_population import selected_rows


class PopulationContract(unittest.TestCase):
    def test_complete_independent_masked_populations(self):
        valid = np.array([[1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]], bool)
        np.testing.assert_array_equal(selected_rows(valid, "T0-I", 0), [1, 0, 0, 0])
        np.testing.assert_array_equal(selected_rows(valid, "T0-J", None), [1, 0, 0, 0])
        np.testing.assert_array_equal(selected_rows(valid, "T1", 0), [1, 1, 0, 0])
        np.testing.assert_array_equal(selected_rows(valid, "T2", None), [1, 1, 1, 0])
        for mode in ("T3", "T4"):
            np.testing.assert_array_equal(selected_rows(valid, mode, 1), [1, 0, 1, 0])
        with self.assertRaises(ValueError):
            selected_rows(valid, "T0-I", None)
        with self.assertRaises(ValueError):
            selected_rows(valid, "T2", 0)


if __name__ == "__main__":
    unittest.main()
