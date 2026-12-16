"""Synthetic P0 contract tests. No training or simulator execution."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.market import NS, Session, causal_state, book_valid
from common.labels import forward_labels
from common.p0 import nearest_rank


def session(seconds, symbol="IM"):
    ts = np.rint(np.asarray(seconds)*NS).astype(np.int64)
    n = len(ts)
    b = np.tile([100., 99., 98., 97., 96.], (n, 1))
    a = np.tile([101., 102., 103., 104., 105.], (n, 1))
    return Session(symbol, "2024-01-02", 0, ts, np.full(n, "contract"), b, a,
                   np.full((n, 5), 10.), np.full((n, 5), 10.))


class P0Tests(unittest.TestCase):
    def test_prefix_causality(self):
        s = session(np.arange(100))
        before = causal_state(s)
        s.bid[80:] = 0
        s.ts[85:] += 10*NS
        after = causal_state(s)
        for key in before:
            np.testing.assert_array_equal(before[key][:80], after[key][:80])
        self.assertFalse(before["history_ready"][59])
        self.assertTrue(before["history_ready"][60])

    def test_gap_invalid_and_contract_reset(self):
        s = session(np.r_[np.arange(61), np.arange(64, 130)])
        self.assertFalse(causal_state(s)["history_ready"][61])
        s.bid_qty[20, 0] = 0
        self.assertFalse(causal_state(s)["history_ready"][60])
        s.contract[40:] = "new_contract"
        self.assertNotEqual(causal_state(s)["segment"][39], causal_state(s)["segment"][40])

    def test_levels_not_compacted(self):
        s = session([0, 1])
        s.bid[0, 1] = 0
        self.assertTrue(book_valid(s, 1)[0])
        self.assertFalse(book_valid(s, 5)[0])
        self.assertEqual(s.bid[0, 2], 98)

    def test_forward_and_tolerance(self):
        s = session([0, 1.1, 2, 3, 4])
        s.bid[1] += .2
        s.ask[1] += .2
        eps = {str(h): 100_000_000 for h in (1, 2, 4, 8, 16, 32)}
        y = forward_labels(s, eps)
        self.assertTrue(y["valid_mask"][0, 0])
        self.assertEqual(y["matched_time_ns"][0, 0], 1_100_000_000)
        self.assertAlmostEqual(y["target_ticks"][0, 0], 1)
        eps["1"] -= 1
        y = forward_labels(s, eps)
        self.assertFalse(y["valid_mask"][0, 0])
        self.assertTrue(np.isnan(y["target_ticks"][0, 0]))
        self.assertEqual(y["invalid_reason"][0, 0], "over_tolerance")

    def test_boundary_does_not_search_next_segment(self):
        s = session([0, 1, 10, 11])
        y = forward_labels(s)
        self.assertFalse(y["valid_mask"][0, 1])
        self.assertFalse(forward_labels(s, split_end_ns=0)["valid_mask"][0, 0])
        self.assertTrue(forward_labels(s, split_end_ns=NS)["valid_mask"][0, 0])

    def test_duplicate_target_is_preserved(self):
        s = session([0, 2])
        y = forward_labels(s)
        self.assertTrue(y["valid_mask"][0, :2].all())
        self.assertEqual(y["matched_time_ns"][0, 0], y["matched_time_ns"][0, 1])

    def test_no_cross_session_or_day(self):
        for sid, day in ((0, "2024-01-02"), (1, "2024-01-02"), (0, "2024-01-03")):
            s = session([0, 1])
            s.session_id, s.day = sid, day
            self.assertFalse(forward_labels(s)["valid_mask"][-1].any())

    def test_nearest_rank(self):
        self.assertEqual(nearest_rank({0: 99, 100: 1}, .99), 0)
        self.assertEqual(nearest_rank({0: 98, 100: 2}, .99), 100)

    def test_empty(self):
        s = session([])
        self.assertEqual(forward_labels(s)["valid_mask"].shape, (0, 6))
        self.assertEqual(len(causal_state(s)["history_ready"]), 0)


if __name__ == "__main__":
    unittest.main()
