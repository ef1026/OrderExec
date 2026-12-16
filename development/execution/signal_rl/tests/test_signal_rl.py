import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import evaluate as E
from development.execution.signal_rl import fit
from development.execution.signal_rl.executor import Executor, action_grid, distribution
from development.execution.signal_twap.executor import NS


class Provider:
    source = "ridge"
    blind = False

    def vector(self, ts, deadline):
        if deadline == 132*NS:
            return (0.,)*6, (False,)*6, "no_signal"
        return (0.,)*6, tuple(ts+h*NS <= deadline for h in (1, 2, 4, 8, 16, 32)), "model"


def cases():
    rows = []
    for i in range(5):
        t = i*100*NS
        order = E.Order("IM", "BUY" if i % 2 else "SELL", 5, t, t+32*NS, 1, .2, 5)
        w = []
        for j in range(65):
            price = 100. + (j//4)*.2
            w.append(E.Tick(t+j*NS//2, ((price,10),), ((price+.2,10),), price, 1, 0))
        rows.append((str(i), order, w, []))
    return rows


class PPOTests(unittest.TestCase):
    def test_actions_and_degenerate_distribution(self):
        order = E.Order("ETF", "BUY", 1000000, 0, 96*NS, 100, .001, 1000000)
        amounts, valid = action_grid(order, 70000, 62500)
        self.assertEqual(amounts, (0,31200,62500,70000,70000,70000,62500))
        self.assertEqual(valid, (True,True,True,True,False,False,False))
        weights = fit._network(9, 7).state_dict()
        model = {name: t.numpy() for name, t in weights.items()}
        for remaining in (70000, 0):
            _, valid = action_grid(order, remaining, 62500)
            p, _ = distribution(model, np.ones(9, np.float32), valid)
            self.assertAlmostEqual(float(p.sum()), 1., places=6)
            self.assertFalse(p[~np.array(valid)].any())
            if remaining == 0:
                self.assertEqual(p[0], 1.)

    def test_terminal_return_reload_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"resume", Path(tmp)/"full"
            p = Provider()
            data = cases()
            fit.fit(data, p, a, 0, 1)
            fit.fit(data[::-1], p, a, 0, 2)
            fit.fit(data, p, b, 0, 2)
            saved, full = fit.load(a), fit.load(b)
            for key, value in saved.items():
                np.testing.assert_array_equal(value, full[key])
            self.assertEqual(len(saved["mean"]), 21)
            for row in pq.read_table(a/"episodes_02.parquet").to_pylist():
                self.assertEqual(row["reward_bps"], row["e0_is_bps"] - row["is_bps"])
                if row["parent_id"] == "1":
                    self.assertEqual(row["actions"], 0)
                    self.assertEqual(row["reward_bps"], 0)
            _, order, w, _ = data[0]
            algo = Executor(32, 2, 4, p, saved, True)
            queue = E.simulate(order, w, algo, E.Sim())
            logs = algo.logs
            self.assertEqual(algo.steps, [])
            cross = E.simulate(order, w, algo, E.Sim(fill="cross"))
            self.assertEqual(queue[0], cross[0])
            self.assertEqual(logs, algo.logs)
            self.assertTrue(all(r["ts"] < 28*NS for r in logs))
            with self.assertRaises(ValueError):
                fit.fit(data, p, a, 2, 2)

    def test_blind_and_deterministic_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p = Provider()
            p.source, p.blind = "blind", True
            fit.fit(cases(), p, folder, 1, 1)
            model = fit.load(folder)
            self.assertEqual(len(model["mean"]), 9)
            self.assertTrue(json.loads((folder/"training.json").read_text())["reload_verified"])
            model["actor.weight"].fill(0)
            model["actor.bias"].fill(0)
            algo = Executor(32, 2, 4, p, model, True)
            _, order, w, _ = cases()[0]
            _, children = E.simulate(order, w, algo, E.Sim())
            self.assertTrue(all(r["q"] == 0 for r in algo.logs))
            self.assertEqual(children[0].sent, 28*NS)
