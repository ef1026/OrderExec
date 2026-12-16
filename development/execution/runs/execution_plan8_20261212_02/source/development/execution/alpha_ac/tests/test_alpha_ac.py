import itertools
import unittest
from types import SimpleNamespace

import numpy as np

import evaluate as E
from development.execution.alpha_ac.executor import Executor, integer_plan
from development.execution.common.planning import solve


class AlphaACTests(unittest.TestCase):
    def test_analytic_inventory_and_drift(self):
        w = (.25, 1., 1., 1., 2.)
        r, targets = .7, np.ones(4)
        x, _ = solve(np.zeros(5), w, r, targets, 0., 0.)
        np.testing.assert_allclose(x, r*np.array(w)/sum(w))
        p = np.array([0., .2, .5, .3, -.1])
        exposure = []
        for risk in (0., .01, .1, 1.):
            x, info = solve(p, w, r, targets, risk, 0.)
            left = r - np.cumsum(x)[:-1]
            exposure.append(left**2 @ w[:-1])
            self.assertAlmostEqual(p @ x, np.diff(p) @ left)
            self.assertLessEqual(info["residual"], 1e-9)
        self.assertTrue((np.diff(exposure) <= 1e-12).all())

    def test_integer_recursion_exhaustive(self):
        w = (.3, 1., 2.)
        for remaining in range(1, 6):
            for p in (np.array([0., .2, -.1]), np.zeros(3), np.array([0., 1., .6])):
                choices = []
                for q in itertools.product(range(remaining+1), repeat=3):
                    if sum(q) == remaining:
                        x = np.array(q) / 5
                        left = remaining/5 - np.cumsum(x)
                        cost = p @ x + sum(x*x/w) + .01*(left[:-1]**2 @ w[:-1])
                        choices.append((round(cost, 12), q))
                np.testing.assert_allclose(integer_plan(p, w, 5, remaining)*5, min(choices)[1])
        # One lot, indifferent between first and tail at p1=.098.
        np.testing.assert_allclose(integer_plan(np.array([0., .098]), (1., 2.), 5, 1), [0., .2])

    def test_mirror_and_complete(self):
        for symbol, q, lot, tick, duration in (("IM", 5, 1, .2, 32), ("ETF", 10**6, 100, .001, 96)):
            logs = []
            for side in ("BUY", "SELL"):
                order = E.Order(symbol, side, q, E.SEC, duration*E.SEC, lot, tick, q)
                state = E.State(order)
                state.tick = E.Tick(E.SEC, [(10., q)], [(10.+tick, q)], 10., 0, 0)
                provider = SimpleNamespace(vector=lambda *_: ((order.sign*.1,)*6, (True,)*5+(False,), "model"))
                algo = Executor(duration, duration//16, duration//8, provider, True)
                algo.observe(state)
                logs.append(algo.logs[0])
                state.filled = q
                algo.provider = None
                self.assertEqual(algo.choose_target(state, q, E.SEC)[0], q)
            self.assertEqual(logs[0]["target"], logs[1]["target"])
            np.testing.assert_allclose(logs[0]["x"], logs[1]["x"])
            self.assertAlmostEqual(sum(logs[0]["x"]), 1.)
