"""Artificial IM transitions and end-to-end replay checks (plan8 §§6–7)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

import evaluate as E
from development.execution.common.im_values import MARKET
from development.execution.discrete_dp import fit
from development.execution.discrete_dp.executor import Executor
from development.execution.optimal_stopping import fit as stopping


class Provider:
    blind = False

    def vector(self, ts, deadline):
        return (1.,)*6, (True,)*6, "model"


def toy_rows(folder):
    # k=0, R=3, g=q². At k'=2 pay 4R'+(R'-v)². All observations equal within a cell.
    rows = []
    for parent in range(20):
        for q in range(4):
            for v in range(4-q):
                terminal = 4*(3-q)+(3-q-v)**2
                shared = dict(parent_id=str(parent), deadline=32*E.SEC, sign=1,
                              **dict.fromkeys(MARKET, 0.))
                rows.append(dict(**shared, slot=0, ts=0, remaining=3, action=q, g=q*q,
                                 next_index=len(rows)+1 if q < 3 else -1, scheduled=1,
                                 filled=2, suffix=q*q+terminal))
                if q < 3:
                    rows.append(dict(**shared, slot=2, ts=4*E.SEC, remaining=3-q, action=v,
                                     g=terminal, next_index=-1, scheduled=1, filled=2+q,
                                     suffix=terminal))
    pl.DataFrame(rows).write_parquet(folder/"transitions.parquet")
    pl.DataFrame(dict(parent_id=[str(i) for i in range(20)], deadline=[32*E.SEC]*20)
                 ).write_parquet(folder/"trajectories.parquet")


class DiscreteDPTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.order = E.Order("IM", "BUY", 5, 0, 32*E.SEC, 1, .2, 5)
        self.book = [E.Tick(i*E.SEC//2, ((100., 5),), ((100.2, 5),), 0., 0., 0.) for i in range(65)]

    def test_reverse_induction_matches_exhaustive_actions(self):
        toy_rows(self.folder)
        for module, cap in ((fit, 5), (stopping, 1)):
            out = self.folder/str(cap)
            module.fit(self.folder, Provider(), out)
            artifact = module.load(out)
            exhaustive = [q*q+min(4*(3-q)+(3-q-v)**2 for v in range(min(3-q, cap)+1))
                          for q in range(min(3, cap)+1)]
            self.assertEqual([c["intercept"] for c in artifact["cells"][0, 3]], exhaustive)
            self.assertTrue(artifact["cells"][1, 3][0]["pooled"])
            self.assertEqual(artifact["cells"][1, 3][0]["parents"], 20)
            self.assertEqual(artifact["cells"][3, 3][0]["coef"], None)
        artifact = fit.load(self.folder/"5")
        algo = Executor(32, 2, 4, Provider(), artifact, trace=True)
        state = E.State(self.order)
        state.tick, state.filled = self.book[0], 2
        algo.observe(state)
        self.assertEqual(algo.target, 4)
        self.assertEqual(algo.logs[0]["costs"], [12, 9, 8, 9])
        self.assertEqual(algo.logs[0]["next_best_gap"], 1.)
        with self.assertRaises(ValueError):
            stopping.load(self.folder/"5")

    def test_repeated_paths_are_not_distinct_parents(self):
        toy_rows(self.folder)
        rows = pl.read_parquet(self.folder/"transitions.parquet")
        rows.with_columns(pl.lit("same").alias("parent_id")).write_parquet(self.folder/"transitions.parquet")
        result = fit.fit(self.folder, Provider(), self.folder/"policy")
        self.assertEqual(result["fitted"], 0)
        self.assertEqual(result["observed_fraction"], 1.)
        algo = Executor(32, 2, 4, Provider(), fit.load(self.folder/"policy"), trace=True)
        E.simulate(self.order, self.book[44:], algo, E.Sim())
        self.assertEqual(algo.logs[0]["fallback"], "unsupported")
        self.assertEqual(algo.logs[0]["action"], 4)

    def test_cost_and_actual_successor_when_slots_skipped(self):
        rows = [dict(ts=1, slot=0, mid=101., remaining=5),
                dict(ts=5, slot=2, mid=102., remaining=3)]
        # First fill exactly at t', next at 6, remaining 2 marked at 104.
        cost = fit.label_segments(self.order, rows, [(5, 2, 101.5), (6, 1, 103.)], 104., 100., 10)
        self.assertEqual([r["g"] for r in rows], [4., 5.])
        self.assertEqual([r["next_index"] for r in rows], [11, -1])
        self.assertEqual(cost, 14.)

    def test_queue_cross_partial_fills_and_empty_ordinary_period(self):
        ticks = [E.Tick(i*E.SEC, ((100., 1),), ((100.2, 1),), 0., 0., 0.) for i in [0, 6, 31, 32]]
        order = E.Order("IM", "SELL", 5, 0, 32*E.SEC, 1, .2, 5)
        cases = [("b", self.order, ticks, []), ("s", order, ticks, []), ("tail", order, ticks[2:], [])]
        result = fit.collect(cases, self.folder)
        self.assertLess(result["max_error_bps"], 1e-8)
        self.assertEqual(result["no_updates"], 4)
        self.assertEqual(result["rows"], 16)
        paths = pl.read_parquet(self.folder/"transitions.parquet")
        self.assertEqual(paths["next_slot"].to_list(), [3, -1]*8)
        fit.collect(cases, self.folder/"again")
        self.assertTrue(paths.equals(pl.read_parquet(self.folder/"again"/"transitions.parquet")))
        fit.fit(self.folder, Provider(), self.folder/"policy")
        algo = Executor(32, 2, 4, Provider(), fit.load(self.folder/"policy"), trace=True)
        queue, _ = E.simulate(order, ticks, algo, E.Sim())
        self.assertEqual(algo.logs[0]["signals"], (-1.,)*6)
        cross, _ = E.simulate(order, ticks, algo, E.Sim(fill="cross"))
        self.assertEqual(queue, cross)
        self.assertEqual(sum(f[1] for f in queue), 1)
        self.assertEqual(algo.logs[0]["filled"], 0)


if __name__ == "__main__":
    unittest.main()
