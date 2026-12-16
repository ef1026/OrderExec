"""Boundary tests for causal inputs, transforms, executor isolation and paired statistics."""
from copy import deepcopy
from dataclasses import replace
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_p0 import session
from common.market import NS, causal_state
from common.features import feature_matrix, kernel, window_means, column_weights, feature_columns, DIMS
from common.preprocessing import scaled_targets, prepare_input
from common.metrics import calibration_edges, calibration_statistics, day_statistics, aggregate
from common.statistics import cluster_interval
from common.training import registrations, unique_models
from common.dataset import write_common_index
from common.market import HORIZONS
from method.oracle_executor.experiment import SignalExecutorV1, OracleProvider, E, A, KEYS
from method.oracle_executor.report import paired_rows


class FeatureTests(unittest.TestCase):
    def test_shared_index_preserves_both_symbols_six_horizons(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with TemporaryDirectory() as temporary:
            paths = []
            for symbol in ("ETF", "IM"):
                rows = {"symbol": [symbol]*2, "day": ["2024-01-02"]*2, "split": ["train"]*2,
                        "contract": ["contract"]*2, "session_id": [0, 0], "timestamp_ns": [10*NS, 11*NS], "row_index": [0, 1]}
                for h in HORIZONS[symbol]:
                    rows[f"matched_ns_{h}"] = [(10+h)*NS, (11+h)*NS]
                path = Path(temporary)/f"{symbol}.parquet"
                pq.write_table(pa.table(rows), path)
                paths.append(path)
            target = Path(temporary)/"shared.parquet"
            self.assertEqual(write_common_index(paths, target), 4)
            result = pq.read_table(target).to_pylist()
            for row in result:
                self.assertEqual(row["horizons_seconds"], list(HORIZONS[row["symbol"]]))
                self.assertEqual(row["matched_time_ns"], [row["timestamp_ns"]+h*NS for h in row["horizons_seconds"]])
            with self.assertRaises(FileExistsError):
                write_common_index(paths, target)

    def test_time_weighted_mean_and_open_left_ofi(self):
        means = window_means(np.array([0, 2, 5])*NS, np.array([[1.], [4.], [9.]]))
        self.assertAlmostEqual(means[1][-1, 0], (2*1+3*4)/5)
        s = session(np.arange(100), "ETF")
        s.bid_qty[:, 0] = 10+np.arange(100)
        k = kernel(s)
        self.assertEqual(k["ofi"][0][60, 0], 1)
        self.assertEqual(k["ofi"][1][60, 0], 5)
        self.assertEqual(k["ofi"][-1][60, 0], 60)
        s.bid_qty[60, 0] += 100
        changed = kernel(s)
        self.assertEqual(changed["ofi"][1][60, 0], 105)
        self.assertEqual(changed["base"][1][60, 1], k["base"][1][60, 1])

    def test_all_features_prefix_invariant_and_column_order(self):
        s = session(np.arange(100), "ETF")
        s.bid_qty += np.arange(100)[:, None]
        later = deepcopy(s)
        later.bid[81:] += 2
        later.bid_qty[81:] *= 3
        for group in DIMS:
            for decay in (0., .8):
                x, valid, columns = feature_matrix(s, group, decay)
                other, other_valid, _ = feature_matrix(later, group, decay)
                np.testing.assert_array_equal(x[:81], other[:81])
                np.testing.assert_array_equal(valid[:81], other_valid[:81])
                self.assertEqual(columns, feature_columns(group))
                self.assertEqual(x.shape[1], DIMS[group])

    def test_original_ranks_and_decay(self):
        s = session(np.arange(100), "ETF")
        s.bid_qty[:, 4] = 100
        x0, _, _ = feature_matrix(s, "E1", 0.)
        x8, _, _ = feature_matrix(s, "E1", .8)
        self.assertAlmostEqual(x0[80, 3], 90/190)
        w = np.exp(-.8*np.arange(5))
        expected = 90*w[4]/((s.bid_qty[80]+s.ask_qty[80])@w)
        self.assertAlmostEqual(x8[80, 3], expected)
        for g in ("E3", "E5"):
            np.testing.assert_array_equal(feature_matrix(s, g, 0.)[0], feature_matrix(s, g, .8)[0])
        s.bid[80, 1] = 0
        self.assertFalse(feature_matrix(s, "E2", 0.)[1][80])
        self.assertEqual(s.bid[80, 2], 98.)
        self.assertEqual(column_weights("E6", .8)[0], 1)
        self.assertAlmostEqual(column_weights("E6", .8)[7], np.exp(-3.2))

    def test_gap_ofi_not_bridged(self):
        s = session(np.r_[np.arange(61), np.arange(70, 140)], "ETF")
        s.bid_qty[61:, 0] = 90
        k = kernel(s)
        self.assertEqual(k["ofi"][0][61, 0], 0)
        self.assertFalse(k["valid"][61])

    def test_target_roundtrip_and_alias_registration(self):
        y = np.arange(60).reshape(10, 6)
        mean, std = y.mean(axis=0), y.std(axis=0)
        np.testing.assert_allclose(scaled_targets(y, mean, std)*std+mean, y, atol=1e-12)
        self.assertEqual(len(registrations()), 160)
        self.assertEqual(len(unique_models()), 96)

    def test_preprocessor_fits_only_training_and_preserves_train_parameters(self):
        train = np.arange(300*20, dtype=float).reshape(300, 20)
        with TemporaryDirectory() as temporary:
            with patch("common.preprocessing.load_arrays", return_value=(train, np.zeros((300, 6)), {"split": "train"})) as load:
                with patch("common.preprocessing.config_fingerprint", return_value="test"):
                    with patch("common.preprocessing.transform_split") as transform:
                        prepare_input(Path(temporary), "smoke", "IM", "E3", 0.)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(load.call_args.args[3], "train")
            self.assertEqual([c.args[-1] for c in transform.call_args_list], ["train", "model_validation"])
            import joblib
            fitted = joblib.load(Path(temporary)/"development/predict/runs/shared/smoke/preprocessing/IM/E3_lambda_0.0/quantile.joblib")
            self.assertEqual(fitted.n_quantiles_, 256)
            np.testing.assert_array_equal(fitted.quantiles_[[0, -1]], train[[0, -1]])


def state(side="BUY", ts=60, deadline=120, symbol="IM", qty=100, lot=1):
    order = E.Order(symbol, side, qty, 0, deadline*NS, lot, 1., qty)
    s = E.State(order)
    s.tick = E.Tick(ts*NS, ((100., 500),), ((101., 500),), 100., 0, 0)
    return s


def provider_for(s, value=.5, valid=None, tau=None):
    p = Mock()
    hs = np.asarray((1, 2, 4, 8, 16, 32) if s.order.symbol=="IM" else (3, 6, 12, 24, 48, 96))
    p.get.return_value = (True, np.full(6, value), np.ones(6, bool) if valid is None else valid,
                          s.tick.ts+hs*NS if tau is None else tau)
    return p


class OracleTests(unittest.TestCase):
    def test_off_never_reads_provider(self):
        s = state()
        poison = Mock()
        poison.get.side_effect = AssertionError("off accessed future")
        off = SignalExecutorV1("IM", "off", poison)
        self.assertEqual(off.decide(s), A.BestLimit().decide(s))
        poison.get.assert_not_called()

    def test_threshold_sign_cooldown_reset_and_rounding(self):
        for side, value in (("BUY", .5), ("SELL", -.5)):
            s = state(side)
            p = provider_for(s, value)
            algo = SignalExecutorV1("IM", "oracle", p)
            self.assertEqual(algo.decide(s).reason, "forecast_ioc")
            s.tick.ts += 2*NS
            self.assertEqual(algo.decide(s).tif, "GTC")
            s.tick.ts += NS
            self.assertEqual(algo.decide(s).tif, "IOC")
            algo.reset(s.order)
            self.assertIsNone(algo.last_cross)
            self.assertEqual(algo.logs, [])
        s = state(symbol="ETF", qty=1_000_000, lot=100)
        s.tick.asks = ((101., 250),)
        algo = SignalExecutorV1("ETF", "oracle", provider_for(s))
        self.assertEqual(algo.decide(s).quantity, 200)
        algo.reset(s.order)
        s.tick.asks = ((101., 99),)
        self.assertEqual(algo.decide(s).tif, "GTC")

    def test_deadline_actual_match_mask_and_fallback(self):
        s = state(ts=90)
        p = provider_for(s, value=2.)
        ready, values, valid, tau = p.get.return_value
        values[-1] = -1000
        tau[4] = s.order.deadline+1
        p.get.return_value = ready, values, valid, tau
        algo = SignalExecutorV1("IM", "oracle", p)
        self.assertEqual(algo.decide(s).tif, "IOC")
        self.assertEqual(algo.logs[-1]["available_horizons"], [1, 2, 4, 8])
        algo.reset(s.order)
        p.get.return_value = ready, values, np.zeros(6, bool), tau
        self.assertEqual(algo.decide(s).tif, "GTC")
        p.get.return_value = False, values, valid, tau
        self.assertEqual(algo.decide(s).tif, "GTC")
        s.tick.ts = 96*NS
        p.get.side_effect = AssertionError("urgent read oracle")
        self.assertEqual(algo.decide(s), A.BestLimit().decide(s))

    def test_prices_after_deadline_cannot_change_action(self):
        raw = session(np.arange(180))
        raw.bid[75:] += .2
        raw.ask[75:] += .2
        modified = deepcopy(raw)
        modified.bid[101:] += 20
        modified.ask[101:] += 20
        eps = {str(h): 0 for h in (1, 2, 4, 8, 16, 32)}
        s = state(ts=70, deadline=100)
        first = SignalExecutorV1("IM", "oracle", OracleProvider([raw], eps))
        second = SignalExecutorV1("IM", "oracle", OracleProvider([modified], eps))
        self.assertEqual(first.decide(s), second.decide(s))
        self.assertEqual(first.logs[-1]["score"], second.logs[-1]["score"])

    def test_no_spread_gate_bypass_or_positive_zero(self):
        s = state()
        p = provider_for(s, .499)
        algo = SignalExecutorV1("IM", "oracle", p)
        self.assertEqual(algo.decide(s).tif, "GTC")
        s.tick.asks = ((106., 500),)
        p = provider_for(s, 100.)
        self.assertEqual(SignalExecutorV1("IM", "oracle", p).decide(s).tif, "GTC")
        s.tick.asks = ((100., 500),)
        self.assertEqual(SignalExecutorV1("IM", "oracle", provider_for(s, 0.)).decide(s).tif, "GTC")

    def test_full_simulator_off_and_twap_reproduction(self):
        for side in ("BUY", "SELL"):
            order = state(side, qty=5).order
            ticks = [E.Tick(i*NS, ((100., 10),), ((101., 10),), 100. if i%2 else 101., 5, 500.) for i in range(121)]
            for fill in ("queue", "cross"):
                sim = E.Sim(fill=fill)
                for original, wrapped in ((A.BestLimit(), SignalExecutorV1("IM", "off")),
                                          (A.Twap(), A.Twap(interval=5., ttl=5., urgent=.2))):
                    f1, c1 = E.simulate(order, ticks, original, sim)
                    f2, c2 = E.simulate(order, ticks, wrapped, sim)
                    self.assertEqual(f1, f2)
                    slots = lambda children: [tuple(getattr(c, k) for k in c.__slots__) for c in children]
                    self.assertEqual(slots(c1), slots(c2))
                    self.assertEqual(E.measure(order, E.INSTRUMENTS["IM"], ticks, [], f1, c1),
                                     E.measure(order, E.INSTRUMENTS["IM"], ticks, [], f2, c2))
                    for child in c2:
                        if child.active is not None:
                            self.assertGreaterEqual(child.active, child.sent+500_000_000)
                    self.assertTrue(all(a.end<=b.sent for a, b in zip(c2[:-1], c2[1:])))

    def test_displayed_liquidity_not_replenished_without_increase(self):
        order = state(qty=10).order
        ticks = [E.Tick(i*NS, ((100., 2),), ((101., 2),), 100.5, 0, 0) for i in range(121)]
        fills, _ = E.simulate(order, ticks, A.Twap(), E.Sim(fill="cross"))
        self.assertEqual(sum(f[1] for f in fills), 2)


class StatisticsTests(unittest.TestCase):
    def test_pairing_rejects_missing_duplicate(self):
        key = dict(zip(KEYS, ["IM", "contract", "2024-01-02", 0, 0, 120*NS, "BUY", 5, "queue"]))
        rows = [{**key, "algo": algo, "is_bps": cost} for algo, cost in (("twap", 4.), ("signal_off_v1", 3.), ("oracle_v1", 1.))]
        pair = paired_rows(rows)[0]
        self.assertEqual(pair["oracle_minus_twap"], -3.)
        self.assertEqual(pair["oracle_minus_twap"], pair["oracle_minus_off"]+pair["off_minus_twap"])
        with self.assertRaises(ValueError):
            paired_rows(rows[:2])
        with self.assertRaises(ValueError):
            paired_rows(rows+rows[:1])

    def test_bootstrap_resamples_whole_days_weighted_by_counts(self):
        self.assertEqual(cluster_interval([1.], [1]), (None, None))
        self.assertEqual(cluster_interval([2., 20.], [1, 10]), (2., 2.))
        sums, counts = np.array([1., 20., 3.]), np.array([1, 10, 1])
        rng = np.random.default_rng(0)
        draws = rng.integers(0, 3, size=(2000, 3))
        expected = np.quantile(sums[draws].sum(axis=1)/counts[draws].sum(axis=1), [.025, .975])
        np.testing.assert_array_equal(cluster_interval(sums, counts), expected)

    def test_constant_ic_zero_baseline_and_calibration(self):
        y, pred = np.zeros(10), np.ones(10)
        stats = day_statistics(y, pred)
        self.assertIsNone(stats["ic"])
        result = aggregate([stats])
        self.assertIsNone(result["skill"])
        self.assertIsNone(result["nonzero_direction_accuracy"])
        edges = calibration_edges(pred)
        self.assertEqual(len(edges), 2)
        np.testing.assert_array_equal(calibration_statistics(y, pred, edges), [[10, 10, 0]])


if __name__ == "__main__":
    unittest.main()
