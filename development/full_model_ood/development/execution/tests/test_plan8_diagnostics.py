"""Plan8 diagnostics use all parents and distinguish decision time from fill time."""
from collections import Counter
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from development.execution.common.diagnostics import aggregate
from development.execution.common.partitions import write
from development.execution.common.replay import diagnostics, write_table


class DiagnosticsTest(unittest.TestCase):
    def test_cross_slot_fills_and_exact_pooled_quantiles(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            specs = [dict(strategy_id=method, symbol="IM", method_id=method,
                          batch="batch_0001" if method == "E0" else "batch_0002")
                     for method in ("E0", "E4")]
            write(root/"registry.json", {"strategies": specs})
            paths = []
            for day in ("2025-10-09", "2025-10-10"):
                for spec in specs:
                    method = spec["method_id"]
                    path = root/"daily"/"execution_validation"/"IM"/day/spec["batch"]
                    paths.append(path)
                    path.mkdir(parents=True)
                    rows, details = [], []
                    for fill in ("queue", "cross"):
                        for j in range(1 if day.endswith("09") else 2):
                            key = dict(strategy_id=method, fill=fill, split="execution_validation",
                                       day=day, parent_id=day+str(j))
                            rows.append(dict(**key, is_bps=1. if method=="E0" else .5, pre_tail_remaining=3))
                            counts = Counter()
                            slots, children = [], []
                            if method == "E4":
                                usec = 1 if day.endswith("09") else 20
                                counts.update(action_2=1, action_0=1, feasible_actions=12, masked_actions=3)
                                d = dict(filled=0, scheduled=1, signal_reason="model", decision_ns=usec*1000,
                                         read_ns=1000, solve_ns=(usec-1)*1000, signals=(0.,1.,0.,0.,0.,0.),
                                         mask=(True,True,False,False,False,False), wait_advantage=.3)
                                slots = [dict(d, ts=19, slot=0, target=2, action=2),
                                         dict(d, ts=20, slot=1, target=0, action=0)]
                                children = [SimpleNamespace(sent=19, filled=1, end=24, reason="twap"),
                                            SimpleNamespace(sent=280, filled=3, end=285, reason="deadline_sweep")]
                            diag = diagnostics(slots, counts, SimpleNamespace(quantity=5, deadline=320),
                                               method, children)
                            details.append(dict(**key, **diag))
                    write_table(path/"parents.parquet", rows)
                    write_table(path/"diagnostics.parquet", details)
            out = root/"analysis"
            result = aggregate(root, "execution_validation", out, paths[::-1])
            self.assertEqual(result, {"rows": 4, "im_decisions": 4})
            with (out/"diagnostics_summary.csv").open() as f:
                summary = {r["strategy_id"]: r for r in csv.DictReader(f) if r["fill"] == "queue"}
            self.assertEqual(summary["E0"]["read_p50_us"], "")
            row = summary["E4"]
            self.assertEqual(float(row["decision_p50_us"]), 20.)
            self.assertEqual(float(row["target_change_rate"]), 1.)
            self.assertEqual(float(row["zero_rate"]), .5)
            self.assertEqual(float(row["zero_fill_rate"]), 0.)
            self.assertEqual(float(row["multi_lot_rate"]), .5)
            self.assertEqual(float(row["masked_action_rate"]), .25)
            with (out/"im_decisions.csv").open() as f:
                slots = {r["slot"]: r for r in csv.DictReader(f) if r["fill"] == "queue"}
            self.assertEqual(slots["0"]["filled_quantity"], "3")
            self.assertEqual(slots["1"]["filled_quantity"], "0")
            self.assertEqual(slots["1"]["fill_rate"], "")
            self.assertEqual(float(slots["1"]["saving_bps"]), .5)
            self.assertEqual(float(slots["1"]["advantage_p95"]), .3)


if __name__ == "__main__":
    unittest.main()
