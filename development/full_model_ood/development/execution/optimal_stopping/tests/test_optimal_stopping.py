"""E3 checks of stopping expectation, inventory and real IOC send timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

import evaluate as E
from development.execution.common.im_values import MARKET
from development.execution.optimal_stopping import fit
from development.execution.optimal_stopping.executor import Executor


class Provider:
    blind = False

    def __init__(self, missing=False):
        self.missing = missing

    def vector(self, ts, deadline):
        return (0.,)*6, (not self.missing,)*6, "missing" if self.missing else "zero"


def two_slot_market(folder):
    # Waiting leads to a second decision. Half the paths cost (4,0), half (0,4).
    # Neither decision is clairvoyant. Attempting immediately costs 1 and completes.
    rows = []
    for i in range(20):
        base = dict(parent_id=str(i), remaining=1, deadline=32*E.SEC, sign=1,
                    scheduled=4, filled=4, **dict.fromkeys(MARKET, 0.))
        rows.append(dict(**base, ts=0, slot=0, action=1, g=1., next_index=-1, suffix=1.))
        for action in [0, 1]:
            cost = 4. if i % 2 == action else 0.
            rows.append(dict(**base, ts=0, slot=0, action=0, g=0., next_index=len(rows)+1, suffix=cost))
            rows.append(dict(**base, ts=2*E.SEC, slot=1, action=action, g=cost, next_index=-1, suffix=cost))
    pl.DataFrame(rows).write_parquet(folder/"transitions.parquet")
    pl.DataFrame(dict(parent_id=[str(i) for i in range(20)], deadline=[32*E.SEC]*20)
                 ).write_parquet(folder/"trajectories.parquet")


def tick(seconds, price):
    return E.Tick(int(seconds*E.SEC), ((price-.2, 10),), ((price, 10),), 0., 0., 0.)


class OptimalStoppingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.order = E.Order("IM", "BUY", 5, 0, 32*E.SEC, 1, .2, 5)
        two_slot_market(self.folder)
        fit.fit(self.folder, Provider(), self.folder/"policy")
        self.policy = fit.load(self.folder/"policy")

    def test_wait_uses_min_of_means_and_tie_waits(self):
        algo = Executor(32, 2, 4, Provider(), self.policy, trace=True)
        state = E.State(self.order)
        state.filled, state.tick = 4, tick(0, 100.)
        algo.observe(state)
        self.assertEqual(algo.logs[0]["costs"], [2., 1.])
        self.assertEqual(algo.logs[0]["wait_advantage"], 1.)
        self.assertEqual(algo.target, 5)
        state.tick = tick(2, 101.)
        algo.observe(state)
        self.assertEqual(algo.logs[1]["costs"], [2., 2.])
        self.assertEqual(algo.target, 4)
        self.assertIsNone(algo.decide(state))

    def test_missing_signal_and_blind_retraining(self):
        p = Provider(missing=True)
        summary = fit.fit(self.folder, p, self.folder/"missing")
        self.assertEqual(summary["eligible"], 0)
        self.assertEqual(summary["fitted"], 0)
        algo = Executor(32, 2, 4, p, self.policy, trace=True)
        E.simulate(self.order, [tick(25, 100.), tick(26, 101.), tick(28, 100.)], algo, E.Sim())
        self.assertEqual([row["action"] for row in algo.logs], [1, 1])
        self.assertEqual(algo.logs[1]["filled"], 0)
        self.assertEqual(algo.logs[0]["fallback"], "missing_signal")
        p.blind, p.missing = True, False
        fit.fit(self.folder, p, self.folder/"blind")
        blind = fit.load(self.folder/"blind")
        self.assertEqual(len(blind["cells"][0, 1][0]["coef"]), 9)
        self.assertEqual(len(self.policy["cells"][0, 1][0]["coef"]), 21)
        with self.assertRaises(ValueError):
            Executor(32, 2, 4, Provider(), blind)

    def test_pending_ioc_crosses_slot_and_tail(self):
        algo = Executor(32, 2, 4, Provider(missing=True), self.policy, trace=True)
        ticks = [tick(s, 100.) for s in [25.9, 26., 26.5, 27.9, 28., 28.5, 29.]]
        fills, children = E.simulate(self.order, ticks, algo, E.Sim())
        self.assertEqual([c.sent for c in children], [ticks[0].ts, ticks[4].ts])
        self.assertEqual([f[1] for f in fills], [1, 4])
        self.assertEqual(algo.logs[1]["filled"], 0)
        self.assertEqual(algo.logs[1]["target"], 1)
        # An in-flight order crossing the sweep boundary must still execute first.
        fills, children = E.simulate(self.order, ticks[3:], algo, E.Sim())
        self.assertEqual([c.sent for c in children], [ticks[3].ts, ticks[5].ts])
        self.assertEqual([f[1] for f in fills], [1, 4])
        self.assertEqual(algo.logs[0]["slot"], 13)


if __name__ == "__main__":
    unittest.main()
