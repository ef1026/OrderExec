import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from development.execution.common.plan8_registry import registry
from development.execution.experiments.plan8 import analysis as A


class Plan8StatisticsTests(unittest.TestCase):
    def test_bootstrap_recomputes_individual_tail_and_ties(self):
        day = np.repeat([0, 1, 2], [3, 9, 11])
        x = np.array([7., 9., 9.] + list(range(9)) + list(range(11)))
        done = x < 8
        left = np.maximum(0, x-7)
        weights = A.bootstrap_days(3)
        self.assertEqual(weights.shape, (2000, 3))
        np.testing.assert_equal(weights, A.bootstrap_days(3))
        stats = A.bootstrap(x, done, left, day, weights)
        for i, w in enumerate(weights[:40]):
            idx = np.repeat(np.arange(len(x)), w[day])
            p95 = np.quantile(x[idx], .95)
            mean_by_day = [x[day == j].mean() for j in range(3)]
            expected = [x[idx].mean(), p95, x[idx][x[idx] >= p95].mean(), done[idx].mean(),
                        left[idx].sum(), np.average(mean_by_day, weights=w)]
            np.testing.assert_allclose(stats[i], expected)

    def test_qualification_tolerance(self):
        ref = dict(mean_is_bps=1., cvar95_bps=3., incomplete=1, unfilled=100)
        self.assertEqual(A.failures(dict(ref, mean_is_bps=.5, cvar95_bps=3.+1e-11), ref), "")
        trial = dict(ref, mean_is_bps=1.-1e-11, cvar95_bps=3.+1e-8, incomplete=2, unfilled=101)
        self.assertEqual(A.failures(trial, ref), "mean_is,cvar95,completion,unfilled")

    def test_duplicate_missing_extra_swapped_identity(self):
        parent = dict(symbol="IM", contract="x", day="2025-01-02", nominal_ns=1, start_ns=1,
                      deadline_ns=20, side="BUY", quantity=5, parent_id="p")
        parents = pd.DataFrame([parent])
        data = pd.DataFrame([dict(parent, strategy_id="s", fill=fill, run_id="r", split="split",
                                  filled=5, unfilled=0, completed=True, is_bps=1.,
                                  order_hash="1", fill_hash="2", behavior_hash="3")
                             for fill in ("queue", "cross")])
        def check(rows):
            A.validate_day(rows, parents, ["s"], "r", "split")
        check(data)
        for sample, reason in [(pd.concat([data, data]), "duplicate"), (data.iloc[:1], "missing=1"),
                               (data.assign(parent_id="bad"), "extra=2"),
                               (data.assign(side="SELL"), "parent key")]:
            with self.assertRaisesRegex(ValueError, reason):
                check(sample)

    def test_entire_matrix(self):
        with TemporaryDirectory() as tmp, patch.object(A, "BOOTSTRAPS", 32), \
                patch("development.execution.common.plan8_registry.models", return_value={}):
            root = Path(tmp)
            reg = registry({})
            (root/"registry.json").write_text(json.dumps(reg))
            dates = {split: {sym:[day] for sym in ("IM", "ETF")}
                     for split,day in (("execution_validation","2025-01-02"),
                                       ("historical_review","2026-01-03"))}
            (root/"manifest.json").write_text(json.dumps(dict(dates=dates, smoke=False)))
            for split, symbols in dates.items():
                paths = []
                for sym, days in symbols.items():
                    day = days[0]
                    parents = [dict(symbol=sym, contract="x", day=day, nominal_ns=1, start_ns=1,
                                    deadline_ns=100, side=side, quantity=5, parent_id=side)
                               for side in ("BUY","SELL")]
                    common = root/"parents"/sym/day
                    common.mkdir(parents=True)
                    (common/"parents.json").write_text(json.dumps(dict(parents=parents)))
                    for batch in ("batch_0001","batch_0002"):
                        folder = root/"daily"/split/sym/day/batch
                        folder.mkdir(parents=True)
                        paths.append(folder)
                        rows = []
                        for spec in reg["strategies"]:
                            if spec["symbol"] != sym or spec["batch"] != batch:
                                continue
                            method = spec["method_id"]
                            cost = 10. if method == "E0" else 9. if method == "E1" else 8.
                            if method == "E8" and spec["source_kind"] == "mlp":
                                cost = 4.+spec["predictor_seed"]+.5*spec["policy_seed"]
                            for fill in ("queue","cross"):
                                for parent in parents:
                                    rows.append(dict(parent, run_id=root.name, split=split,
                                        strategy_id=spec["strategy_id"], fill=fill, is_bps=cost,
                                        unfilled=0, filled=5, completed=True, cancel_qty=0,
                                        order_hash="a",fill_hash="b",behavior_hash="c",
                                        **{m:1. for m in A.MEANS}))
                        pd.DataFrame(rows).to_parquet(folder/"parents.parquet")
                folder = root/"analysis"/split
                outputs = A.analyze(root, split, folder, paths)
                self.assertEqual(outputs["rows"], 195*2*2)
                summary = pd.read_csv(folder/outputs["seed_summary"])
                e8 = summary[(summary.method_id=="E8") & (summary.source_kind=="mlp") &
                             (summary.comparison=="e1") & (summary.signal_mode=="normal")]
                self.assertTrue((e8[e8.level=="policy"].saving_bps_policy_sd == .5).all())
                pooled = e8[e8.level=="pooled"]
                self.assertEqual(len(pooled), 4)
                self.assertTrue((pooled.saving_bps == 3.5).all())
                self.assertTrue((pooled.saving_bps_predictor_sd == 1.).all())
                qualified = pd.read_csv(folder/outputs["qualification"])
                self.assertEqual(len(qualified),390)
                self.assertFalse(qualified[qualified.source=="oracle"].upgrade.any())
                if split == "historical_review":
                    real = qualified[(qualified.method_id=="E8") & qualified.eligible_signal]
                    self.assertEqual(len(real),48)
                    self.assertTrue(real.historical_continuity.all())
                self._diagnostics(folder, reg)
            self._plot_inputs(root, reg)
            delivery = root/"delivery"
            manifest = A.report(root, delivery)
            md = (delivery/manifest["report"]).read_text()
            self.assertIn("历史延续", md)
            self.assertEqual(len(manifest["figures"]), 15)
            for figure in manifest["figures"]:
                self.assertIn(figure["path"], md)
                self.assertEqual(A.sha(delivery/figure["path"]), figure["sha256"])
                for source in figure["sources"]:
                    self.assertEqual(A.sha(root/source["path"]), source["sha256"])

    @staticmethod
    def _diagnostics(folder, reg):
        rows, im = [], []
        for s in reg["strategies"]:
            for fill in ("queue", "cross"):
                rows.append(dict(method_id=s["method_id"], strategy_id=s["strategy_id"], fill=fill,
                                 route_TAKE=2, route_MAKE=1, route_WAIT=1,
                                 **{f"action_{i}":i for i in range(7)},
                                 read_p95_us=1., decision_p95_us=4., solve_p50_us=2., solve_p95_us=3.,
                                 solve_p99_us=5., max_residual=1e-13))
                if s["method_id"] in ("E3","E4"):
                    im.append(dict(strategy_id=s["strategy_id"], fill=fill, remaining=3, slot=4,
                                   advantage_p50=.1, attempt_rate=.5, decisions=6,
                                   **{f"action_{i}":1 for i in range(6)}))
        pd.DataFrame(rows).to_csv(folder/"diagnostics_summary.csv", index=False)
        pd.DataFrame(im).to_csv(folder/"im_decisions.csv", index=False)

    @staticmethod
    def _plot_inputs(root, reg):
        for s in reg["fits"].values():
            if s["method_id"] == "E8":
                folder = root/s["folder"]
                folder.mkdir(parents=True)
                epochs = [dict(epoch=i, parents=2,reward_bps=.1*i,entropy=.1,completion_rate=.95)
                          for i in range(1,11)]
                (folder/"training.json").write_text(json.dumps(dict(epochs=epochs)))
        path = root/"daily"/"execution_validation"/"ETF"/"2025-01-02"/"batch_0001"
        with gzip.open(path/"traces.jsonl.gz", "wt") as stream:
            for s in reg["strategies"]:
                if s["symbol"] == "ETF" and s["source"] == "ridge":
                    w = dict(ts=1, filled=0, delta=[0.,6.], x=[.3,.7], p=[0.,.1], slot=13)
                    row = dict(parent_id="p", fill="queue", strategy_id=s["strategy_id"], windows=[w])
                    stream.write(json.dumps(row)+"\n")
