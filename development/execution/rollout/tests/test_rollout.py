import unittest
from types import SimpleNamespace

import numpy as np

import evaluate as E
from development.execution.common.planning import nodes
from development.execution.forecast_mpc.executor import Executor as MPC
from development.execution.rollout.executor import Executor, candidates, rollout


class RolloutTests(unittest.TestCase):
    def test_candidates_cost_and_joint_optimum(self):
        rng = np.random.default_rng(1)
        for sym, qty, lot, tick, interval in (("IM", 5, 1, .2, 2), ("ETF", 10**6, 100, .001, 6)):
            order = E.Order(sym, "BUY", qty, 0, 16*interval*E.SEC, lot, tick, qty)
            algo = Executor(interval*16, interval, interval*2, None, True)
            for k in range(14):
                _, w, s = nodes(qty, lot, 16, interval, interval*2, interval*(16-k))
                f = int(rng.integers(qty//lot))*lot
                p = np.r_[0., rng.normal(size=len(s))]
                x, info = algo.plan(order, f, p, w, s, .5)
                actions = [a["q"] for a in info["candidates"]]
                self.assertEqual(actions, sorted(set(actions)))
                self.assertIn(max(0, s[0]-f), actions)
                self.assertGreaterEqual(info["improvement"], -1e-13)
                self.assertAlmostEqual(sum(x), 1-f/qty)
                for a in info["candidates"]:
                    self.assertAlmostEqual(sum(a["cost"].values()), a["objective"])
                if sym == "ETF":
                    _, joint = MPC(96, 6, 12, None).plan(order, f, p, w, s, .5)
                    self.assertLessEqual(joint["objective"], info["objective"]+1e-7)

    def test_partial_fill_and_causality(self):
        o = E.Order("ETF", "BUY", 10**6, 0, 96*E.SEC, 100, .001, 10**6)
        self.assertEqual(candidates(o, 0, 62500), [0, 31200, 62500, 93700, 125000, 10**6])
        self.assertEqual(rollout(o.quantity, 0, 125000, (62500, 125000, 187500))[1], 0.)
        provider = SimpleNamespace(vector=lambda *_: ((0.,)*6, (True,)*5+(False,), "model"))
        algo = Executor(96, 6, 12, provider, True)
        now = E.Tick(0, [(10., 100)], [(10.001, 100)], 10., 0, 0)
        earlier = []
        for price in (9., 11.):
            later = E.Tick(6*E.SEC, [(price, 100)], [(price+.001, 100)], price, 0, 0)
            E.simulate(o, [now, later], algo, E.Sim())
            earlier.append(algo.logs[0]["target"])
        self.assertEqual(*earlier)
        state = E.State(o)
        state.tick, state.filled = later, 40000
        algo.reset(o)
        algo.observe(state)
        self.assertEqual(algo.logs[0]["baseline_q"], 85000)
