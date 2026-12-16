import math
import unittest
from types import SimpleNamespace

import numpy as np

import evaluate as E
from development.execution.experiment import behavior_hash, registry
from development.execution.method.signal_twap.executor import ScheduledIOC, SignalTWAP, discrete_target
from development.execution.signals import OracleSignals, level_one
from development.predict.common.market import Session, causal_state

NS = E.SEC


class Constant:
    def __init__(self, value):
        self.value = value
    def get(self, ts, horizon, deadline):
        return self.value, "oracle", ts+horizon*NS


def book_session():
    ts = np.arange(200, dtype=np.int64)*NS
    bids = np.tile(np.array([100, 99, 98, 97, 96.]), (len(ts), 1))
    asks = bids+np.array([1, 3, 5, 7, 9])
    return Session("IM", "2025-07-01", 0, ts, np.full(len(ts), "IM"),
                   bids, asks, np.full_like(bids, 10), np.full_like(asks, 10))


class ExecutorTests(unittest.TestCase):
    def test_integer_optimizer_matches_exhaustive(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            lot = int(rng.choice([1, 100]))
            q = 20*lot
            filled, scheduled = rng.integers(0, 21, 2)*lot
            cost = float(rng.uniform(.1, 3))
            gamma, xi = rng.choice([.25, .5, 1., 2., 4.], 2)
            signal = float(rng.normal())
            result = discrete_target(q, lot, filled, scheduled, signal, gamma, xi, cost)
            lo, hi = filled, q
            objective = lambda c: gamma*((c-scheduled)/q)**2-(xi*(cost+signal)-cost)*c/q
            expected = min(range(int(lo), int(hi)+lot, lot), key=lambda c: (objective(c), c))
            self.assertEqual(result, expected)

    def test_full_future_cost_axis_not_signal_only(self):
        # With zero price change and a nonzero spread, xi != 1 changes urgency.
        low = discrete_target(100, 1, 0, 50, 0, 1, .5, 1)
        neutral = discrete_target(100, 1, 0, 50, 0, 1, 1, 1)
        high = discrete_target(100, 1, 0, 50, 0, 1, 2, 1)
        self.assertEqual((low, neutral, high), (25, 50, 100))
        # Equal xi/gamma does not imply equal actions when the entire cost is scaled.
        self.assertNotEqual(discrete_target(100, 1, 0, 50, .1, 1, 1, .5),
                            discrete_target(100, 1, 0, 50, .1, 2, 2, .5))

    def test_monotonic_signal_and_irreversible_fills(self):
        values = [discrete_target(100, 1, 40, 50, a, 1, 1, 0) for a in [-2, -1, 0, 1, 2]]
        self.assertEqual(values, sorted(values))
        self.assertEqual(discrete_target(100, 1, 80, 20, -100, 1, 1, 0), 80)

    def test_zero_signal_matches_twap_all_grid_and_late_start(self):
        for symbol, duration, intervals, tail in [("IM", 32, (4, 2), 4), ("ETF", 96, (12, 6), 12)]:
            inst = E.INSTRUMENTS[symbol]
            for interval in intervals:
                for side in ("BUY", "SELL"):
                    for lag in (0, .5, 5.5):
                        order = E.Order(symbol, side, inst.quantity, int(lag*NS), duration*NS,
                                        inst.lot, inst.tick, inst.max_child)
                        ticks = [E.Tick(int(t*NS), ((100., 2*inst.lot),), ((100.+inst.tick, 2*inst.lot),),
                                        100., inst.lot, 100.) for t in np.arange(lag, duration+.01, .5)]
                        expected = E.simulate(order, ticks, ScheduledIOC(duration, interval, tail), E.Sim())
                        for gamma in (.25, .5, 1, 2, 4):
                            for xi in (1,):
                                algo = SignalTWAP(duration, interval, tail, gamma, xi, None, zero=True)
                                result = E.simulate(order, ticks, algo, E.Sim())
                                self.assertEqual(behavior_hash(*result), behavior_hash(*expected))

    def test_ioc_fill_modes(self):
        order = E.Order("IM", "BUY", 5, 0, 32*NS, 1, .2, 5)
        ticks = [E.Tick(i*NS//2, ((100., 1),), ((100.2, 1),), 100., 1, 100.) for i in range(65)]
        hashes = []
        for gamma, xi in ((1, 2),):
            for fill in ("queue", "cross"):
                algo = SignalTWAP(32, 4, 4, gamma, xi, Constant(.1))
                result = E.simulate(order, ticks, algo, E.Sim(fill=fill))
                hashes.append(behavior_hash(*result))
        self.assertEqual(len(set(hashes)), 1)

    def test_window_target_is_fixed_and_feedback_updates_due(self):
        order = E.Order("IM", "BUY", 5, 0, 32*NS, 1, .2, 5)
        state = E.State(order)
        provider = Constant(1)
        algo = SignalTWAP(32, 4, 4, 1, 1, provider, trace=True)
        state.tick = E.Tick(0, ((100., 10),), ((100.2, 10),), 100, 0, 0)
        algo.observe(state)
        first = algo.target
        provider.value = -10
        state.tick.ts = NS
        state.filled = 1
        algo.observe(state)
        self.assertEqual(algo.target, first)
        self.assertEqual(algo.decide(state).quantity, first-1)
        state.tick.ts = 4*NS
        algo.observe(state)
        self.assertEqual(len(algo.logs), 2)
        self.assertLessEqual(algo.target, first)

    def test_buy_sell_symmetry(self):
        targets = []
        for side, value in (("BUY", .2), ("SELL", -.2)):
            o = E.Order("IM", side, 5, 0, 32*NS, 1, .2, 5)
            st = E.State(o)
            st.tick = E.Tick(0, ((100, 10),), ((100.2, 10),), 100, 0, 0)
            algo = SignalTWAP(32, 4, 4, 1, 1, Constant(value))
            algo.observe(st)
            targets.append(algo.target)
        self.assertEqual(*targets)

    def test_tail_ignores_provider_and_deadline(self):
        o = E.Order("IM", "BUY", 5, 0, 32*NS, 1, .2, 5)
        st = E.State(o)
        st.tick = E.Tick(28*NS, ((100, 10),), ((100.2, 1), (100.4, 5)), 100, 0, 0)
        algo = SignalTWAP(32, 4, 4, 1, 1, None)
        algo.observe(st)
        self.assertEqual(algo.decide(st).limit, 100.4)
        self.assertEqual(algo.decide(st).reason, "deadline_sweep")

    def test_oracle_strict_level_one_and_no_future_readiness(self):
        s = book_session()
        clean = OracleSignals([s], {str(h): NS for h in (1, 2, 4, 8, 16, 32)})
        s.bid[:, 1:] = np.nan
        s.ask[:, 1:] = 999
        dirty = OracleSignals([s], {str(h): NS for h in (1, 2, 4, 8, 16, 32)})
        for t in (0, 59, 60, 100):
            self.assertEqual(clean.get(t*NS, 4, 150*NS), dirty.get(t*NS, 4, 150*NS))
        self.assertEqual(clean.get(59*NS, 4, 150*NS)[1], "history_not_ready")
        one = level_one(s)
        before = causal_state(one)["history_ready"].copy()
        one.bid[120:, 0] = np.nan
        np.testing.assert_array_equal(before[:120], causal_state(one)["history_ready"][:120])

    def test_label_deadline_tolerance_and_missing_timestamp(self):
        s = book_session()
        s.ts[64:] += NS//2
        provider = OracleSignals([s], {str(h): NS for h in (1, 2, 4, 8, 16, 32)})
        self.assertEqual(provider.get(60*NS, 4, 64*NS)[1], "matched_after_deadline")
        self.assertEqual(provider.get(60*NS, 4, 63*NS)[1], "beyond_deadline")
        tighter = OracleSignals([s], {str(h): 0 for h in (1, 2, 4, 8, 16, 32)})
        self.assertEqual(tighter.get(60*NS, 4, 70*NS)[1], "invalid_label")
        with self.assertRaises(KeyError):
            provider.get(60*NS+1, 4, 70*NS)


if __name__ == "__main__":
    unittest.main()
