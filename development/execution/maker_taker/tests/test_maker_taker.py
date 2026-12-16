import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import evaluate as E
from development.execution.maker_taker import fit
from development.execution.maker_taker.executor import Executor
from development.execution.signal_twap.executor import NS, ScheduledIOC


ORDER = E.Order("IM", "BUY", 5, 0, 32*NS, 1, .2, 5)


def tick(t, ask=100.2, volume=0, depth=10):
    return E.Tick(int(t*NS), ((ask-.2, depth),), ((ask, depth),), 100., volume, 0)


class Provider:
    blind = False
    source = "ridge"
    ready = True

    def vector(self, ts, deadline):
        return (0.,)*6, (self.ready,)*6, "model" if self.ready else "no_signal"


class MakerTakerTests(unittest.TestCase):
    def test_take_and_wait(self):
        for fill in ("queue", "cross"):
            window = [tick(i/2, 100.2+i%2*.2) for i in range(65)]
            expected = E.simulate(ORDER, window, ScheduledIOC(32, 2, 4), E.Sim(fill=fill))
            algo = Executor(32, 2, 4, None, "take", True)
            actual = E.simulate(ORDER, window, algo, E.Sim(fill=fill))
            self.assertEqual(actual[0], expected[0])
            def orders(xs):
                return [tuple(getattr(c, k) for k in c.__slots__) for c in xs]
            self.assertEqual(orders(actual[1]), orders(expected[1]))
            wait = Executor(32, 2, 4, None, "wait")
            _, children = E.simulate(ORDER, window, wait, E.Sim(fill=fill))
            self.assertEqual([c.sent for c in children], [28*NS, int(28.5*NS)])

    def test_make_arrival_taker_and_cancel_race(self):
        algo = Executor(32, 2, 4, None, "make", True)
        fills, _ = E.simulate(ORDER, [tick(0), tick(.5, 100.)], algo, E.Sim())
        self.assertEqual(fills[0][3], "taker")
        # At slot 6 the target is 3. One lot matches at expiry, another while canceling.
        window = [tick(12), tick(12.5, depth=1), tick(13, volume=2), tick(13.5, volume=1)]
        fills, children = E.simulate(ORDER, window, algo, E.Sim())
        self.assertEqual([(f[1], f[3]) for f in fills], [(1, "maker"), (1, "maker")])
        self.assertEqual(len(children), 1)
        child = children[0]
        self.assertEqual((child.cancel, child.status, child.remaining),
                         (int(13.5*NS), "CANCELED", 1))
        fills, children = E.simulate(ORDER, window, algo, E.Sim(fill="cross"))
        self.assertEqual(fills, [])
        self.assertEqual(children[0].status, "CANCELED")

    def test_blocked_slots_and_tail(self):
        algo = Executor(32, 2, 4, None, "make", True)
        window = [tick(t) for t in (24, 25.9, 26, 26.5, 27, 27.5, 28, 28.5, 29)]
        _, children = E.simulate(ORDER, window, algo, E.Sim())
        self.assertEqual([r["route_ts"] for r in algo.logs], [24*NS, 27*NS])
        self.assertEqual([c.sent for c in children], [24*NS, 27*NS, int(28.5*NS)])
        self.assertEqual(children[-1].reason, "deadline_sweep")

    def test_etf_ttl_and_next_slot(self):
        etf = E.Order("ETF", "BUY", 1000000, 0, 96*NS, 100, .001, 1000000)
        algo = Executor(96, 6, 12, None, "make", True)
        _, children = E.simulate(etf, [tick(t) for t in (0, 3, 6, 9)], algo, E.Sim())
        self.assertEqual(children[0].cancel, int(6.5*NS))
        self.assertEqual(algo.logs[1]["route_ts"], 9*NS)

    def test_train_reload_ties_and_no_signal(self):
        case = ("p", ORDER, [tick(i/2) for i in range(65)], [])
        p = Provider()
        with tempfile.TemporaryDirectory() as tmp:
            shared, out = Path(tmp)/"shared", Path(tmp)/"fit"
            audit = fit.collect([case], shared)
            table = pq.read_table(shared/"counterfactuals.parquet")
            self.assertEqual(audit["trajectories"], 1 + 2*len(table))
            self.assertEqual(len(set(table["prefix_sha256"].to_pylist())), len(table))
            fit.fit(shared, p, out)
            model = fit.load(out)
            self.assertEqual(model["coef"].shape, (2, 18))
            state = E.State(ORDER)
            state.tick = tick(0)
            model["coef"].fill(0)
            for scores, ready, route in [([0, 0], True, "TAKE"), ([-1, -1], True, "MAKE"),
                                          ([1, -1], True, "WAIT"), ([-1, 1], False, "TAKE")]:
                model["intercept"] = np.array(scores)
                p.ready = ready
                algo = Executor(32, 2, 4, p, model, True)
                algo.observe(state)
                algo.decide(state)
                self.assertEqual(algo.logs[0]["route"], route)
            p.ready, p.blind, p.source = True, True, "blind"
            fit.fit(shared, p, Path(tmp)/"blind")
            self.assertEqual(fit.load(Path(tmp)/"blind")["coef"].shape, (2, 6))
            with self.assertRaises(ValueError):
                Executor(32, 2, 4, p, model)
