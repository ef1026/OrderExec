import itertools
import unittest
from types import SimpleNamespace

import numpy as np

import evaluate as E
from development.execution.common.planning import curve, project, round_lot, solve
from development.execution.forecast_mpc.executor import Executor


class ForecastMPCTests(unittest.TestCase):
    def observe(self, values, variant="full", ts=0, filled=0, valid=True):
        order = E.Order("ETF", "BUY", 10**6, ts, 96*E.SEC, 100, .001, 10**6)
        state = E.State(order)
        state.filled = filled
        state.tick = E.Tick(ts, [(10., 100)], [(10.001, 100)], 10., 0, 0)
        def get(now, h, deadline):
            self.assertEqual((now, h, deadline), (ts, 6, order.deadline))
            return (values[1], "model", -1) if valid else (0., "missing", -1)
        mask = tuple(valid and ts+h*E.SEC <= order.deadline for h in (3,6,12,24,48,96))
        provider = SimpleNamespace(get=get, vector=lambda *_: (values, mask, "model" if valid else "missing"))
        algo = Executor(96, 6, 12, provider, True, variant)
        algo.observe(state)
        return algo.logs[0]

    def test_curve_masks_variants_and_fallback(self):
        np.testing.assert_allclose(curve((0, 1, 2, 4, 8), (2, 4, 8), (.2, .5, 9), (True, True, False)),
                                   [0., .1, .2, .5, .5])
        up = (0., .2, 1., 2., 3., 4.)
        turn = (0., .2, -2., -2., -2., -2.)
        self.assertNotEqual(self.observe(up)["target"], self.observe(turn)["target"])
        self.assertEqual(self.observe(up, "short")["x"], self.observe(turn, "short")["x"])
        self.assertEqual(self.observe((0.,)*6)["x"], self.observe((0.,)*6, "short")["x"])
        for variant in ("full", "short"):
            self.assertEqual(self.observe(up, variant, filled=90000, valid=False)["target"], 90000)
        row = self.observe(up, ts=81*E.SEC, filled=120000)
        self.assertEqual(row["mask"], (True, True, True, False, False, False))
        self.assertEqual(row["w"], (.5, 2.))
        self.assertEqual(row["delta"], (0., 3.))
        self.assertLessEqual(abs(row["target"]-row["continuous_target"]), 50)
        self.assertAlmostEqual(sum(row["x"]), .88)
        row = self.observe(up, ts=84*E.SEC-1)
        self.assertGreater(row["enumerated"], 0)
        self.assertLessEqual(row["residual"], 1e-9)

    def test_projection_and_lot(self):
        np.testing.assert_allclose(project(np.array([.6, .4, -.5]), .8), [.5, .3, 0.])
        self.assertEqual([round_lot(q, 100, 200) for q in (-5, 50, 51, 150, 300)], [0, 0, 100, 100, 200])

    def test_all_faces(self):
        rng = np.random.default_rng(0)
        for size in range(2, 7):
            for _ in range(8):
                r = rng.uniform(.01, 1)
                w = (rng.uniform(.01, 1),) + (1.,)*(size-2) + (2.,)
                p = np.r_[0., rng.normal(size=size-1)]
                target = np.arange(16-size, 15) / 16
                def objective(x):
                    diff = 1-r + x.cumsum()[:-1] - target
                    return x @ p + sum(x**2/w) + 4*sum(diff**2*w[:-1]) + x[-1]**2
                # Recover quadratic coefficients from function evaluations.
                origin = objective(np.zeros(size))
                eye = np.eye(size)
                gradient = np.array([(objective(e)-objective(-e))/2 for e in eye])
                h = np.array([[objective(u+v)-objective(u)-objective(v)+origin for u in eye] for v in eye])
                trials = []
                for n in range(1, size+1):
                    for idx in itertools.combinations(range(size), n):
                        ix = list(idx)
                        eq = np.ones((n+1, n+1))
                        eq[:-1, :-1], eq[-1, -1] = h[np.ix_(ix,ix)], 0.
                        x = np.zeros(size)
                        x[ix] = np.linalg.solve(eq, np.r_[-gradient[ix], r])[:-1]
                        if min(x) >= -1e-12:
                            trials.append((objective(x), x[0]))
                x, info = solve(p, w, r, target, 4., 1.)
                expected, first = min(trials)
                self.assertAlmostEqual(objective(x), expected, places=9)
                self.assertAlmostEqual(x[0], first, places=9)
                self.assertLessEqual(info["residual"], 1e-9)
