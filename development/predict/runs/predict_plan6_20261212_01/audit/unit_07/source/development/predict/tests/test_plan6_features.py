"""Causal and numerical contracts for plan6 sections 3–6."""
import unittest
from dataclasses import replace

import numpy as np

from development.predict.common.features import feature_matrix
from development.predict.common.market import NS
from development.predict.common.plan6_features import (
    TradeSession, Context, feature_blocks, cross_features, assemble, schema,
    sequence_batch, sequence_schema,
)


def session(symbol="IM", n=181):
    tick, lot, multiplier = (.2, 1, 200) if symbol == "IM" else (.001, 100, 1)
    start = int(np.datetime64("2022-07-22T09:30:00", "ns").astype(np.int64))
    mid = (4000 if symbol == "IM" else 4) + np.arange(n)*tick
    bid = mid[:, None] - tick*(np.arange(5)[None, :]+.5)
    ask = mid[:, None] + tick*(np.arange(5)[None, :]+.5)
    qty = np.full((n, 5), 10.*lot)
    if symbol == "IM":
        bid[:, 1:] = ask[:, 1:] = qty[:, 1:] = 0
    return TradeSession(symbol, "2022-07-22", 0, start+np.arange(n)*NS,
                        np.full(n, "contract"), bid, ask, qty.copy(), qty.copy(),
                        np.arange(n)*lot, np.cumsum(mid*lot*multiplier), mid)


def prefix(s, count):
    return replace(s, **{k: v[:count].copy() for k, v in vars(s).items()
                         if isinstance(v, np.ndarray)})


class FeatureContract(unittest.TestCase):
    def test_f0_exact_and_dimensions(self):
        for symbol in ("IM", "ETF"):
            s = session(symbol)
            blocks, observed, ready = feature_blocks(Context(s))
            old, old_ready, names = feature_matrix(s, "E5" if symbol == "IM" else "E6", 0.)
            np.testing.assert_array_equal(old, blocks[0])
            np.testing.assert_array_equal(old_ready, ready)
            self.assertEqual(names, schema(symbol, "P0"))
            blocks[5], observed[5] = cross_features(Context(s), Context(session("ETF" if symbol == "IM" else "IM"), 1))
            for pack in ("P0", "P1", "P2", "P4") + (("P3",) if symbol == "ETF" else ()):
                x, seen = assemble(symbol, pack, blocks, observed)
                self.assertEqual(x.shape, seen.shape)
                self.assertEqual(x.shape[1], len(schema(symbol, pack)))
                self.assertTrue(np.isfinite(x[ready]).all())

    def test_path_window_includes_entry_event_excludes_left_endpoint(self):
        s = session()
        # Net +4 ticks over (60,64], exactly four one-tick events.
        ctx = Context(s)
        blocks, _, _ = feature_blocks(ctx)
        np.testing.assert_allclose(blocks[1][64, 12:15], [4, 2, 1], atol=1e-10)
        self.assertAlmostEqual(ctx.mean_depth(s.ts[64], 4), 20)
        self.assertAlmostEqual(blocks[1][64, 17], 1)
        # Left-continuous depth integral: depth is 20 for one second, 40 for three.
        s.bid_qty[61:, 0] = s.ask_qty[61:, 0] = 20
        self.assertAlmostEqual(Context(s).mean_depth(s.ts[64], 4), 35)

    def test_trade_reset_missing_and_normal_zero_have_distinct_observation_masks(self):
        s = session()
        s.volume[70:] = s.volume[69]
        s.turnover[70:] = s.turnover[69]
        blocks, seen, _ = feature_blocks(Context(s))
        np.testing.assert_array_equal(blocks[2][71, :5], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(seen[2][71, :5], [1, 1, 0, 1, 1])
        s.volume[70:] -= 100
        s.turnover[70:] -= 100000000
        blocks, seen, _ = feature_blocks(Context(s))
        np.testing.assert_array_equal(blocks[2][70, :5], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(seen[2][70, :5], [0, 0, 0, 0, 1])
        self.assertEqual(seen[2][71, 0], True)  # reset no longer in one-second window

    def test_vwap_multiplier_and_lot(self):
        for symbol in ("IM", "ETF"):
            s = session(symbol)
            ctx = Context(s)
            volume, amount, complete, positive, vwap = ctx.trades(s.ts[70], 1)
            self.assertTrue(complete and positive)
            self.assertAlmostEqual(vwap, s.last[70])
            self.assertAlmostEqual(volume, ctx.lot)
            self.assertGreater(amount, 0)

    def test_prefix_invariance_and_sequence_shapes(self):
        for symbol in ("IM", "ETF"):
            s = session(symbol)
            full, short = Context(s), Context(prefix(s, 101))
            a, ao, ar = feature_blocks(full)
            b, bo, br = feature_blocks(short)
            np.testing.assert_array_equal(ar[:101], br)
            for group in b:
                np.testing.assert_array_equal(a[group][:101], b[group])
                np.testing.assert_array_equal(ao[group][:101], bo[group])
            x, seen = sequence_batch(full, [80, 100])
            y, yseen = sequence_batch(short, [80, 100])
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(seen, yseen)
            self.assertEqual(x.shape, (2, 61 if symbol == "IM" else 21, len(sequence_schema(symbol))))
            np.testing.assert_array_equal(x[:, 0, 6:9], 0)
            np.testing.assert_array_equal(x[:, 0, 11], 0)
            np.testing.assert_array_equal(x[:, 0, 5], 0)
            np.testing.assert_allclose(x[:, -1, 5], 60, atol=1e-8)

    def test_sequence_zero_trades_does_not_mask_ofi(self):
        s = session()
        s.volume[70:] = s.volume[69]
        s.turnover[70:] = s.turnover[69]
        x, seen = sequence_batch(Context(s), [90])
        self.assertGreater(x[0, -1, 6], 0)
        self.assertTrue(seen[0, -1, 6])
        np.testing.assert_array_equal(x[0, -1, [7, 8, 11]], 0)
        self.assertTrue(seen[0, -1, 7])
        self.assertFalse(seen[0, -1, 8])

    def test_cross_lag_staleness_and_level_one_only(self):
        own, donor = session("IM"), session("ETF")
        donor.bid[80:, 4] = 0  # missing deep levels must not invalidate donor level one
        f, seen = cross_features(Context(own), Context(donor, 1), lag_ms=500)
        self.assertEqual(f[100, 6], 1)
        self.assertEqual(f[100, 7], 1)
        short, _ = cross_features(Context(prefix(own, 101)), Context(prefix(donor, 100), 1), 500)
        np.testing.assert_array_equal(f[:101], short)
        stale, _ = cross_features(Context(own), Context(prefix(donor, 90), 1), 1000)
        np.testing.assert_array_equal(stale[100], 0)
        self.assertTrue(seen[100].all())

    def test_gaps_contract_and_bad_book_restart_history(self):
        for kind in ("gap", "contract", "book"):
            s = session()
            if kind == "gap":
                s.ts[80:] += 10*NS
            elif kind == "contract":
                s.contract[80:] = "new"
            else:
                s.bid[80, 0] = 0
            ctx = Context(s)
            _, _, ready = feature_blocks(ctx)
            self.assertTrue(ready[79])
            self.assertFalse(ready[100])
            self.assertTrue(ready[150])
            x, seen = sequence_batch(ctx, [100])
            self.assertFalse(seen[0, 0, 0])
            self.assertEqual(x[0, 0, 10], 0)


if __name__ == "__main__":
    unittest.main()
