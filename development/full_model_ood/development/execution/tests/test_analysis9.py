"""Synthetic two-period audits. No market or Oracle labels are accessed."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

from development.execution.experiments.plan9 import analysis as A, storage
from development.execution.experiments.plan9.registry import registry


def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj),encoding="utf8")


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = registry({})["strategies"]

    def test_controls_and_validation_counts(self):
        rows = []
        for symbol in ("IM","ETF"):
            sample = [dict(s,fill=f,split=A.VALIDATION,saving_bps=.5,passed=True)
                      for s in self.specs if s["symbol"]==symbol for f in A.FILLS]
            lookup = {(r["method_id"], r["variant"], r["source"], r["window"], r["policy_seed"],
                       r["signal_mode"], r["fill"]):i for i,r in enumerate(sample)}
            for r in sample:
                refs = A.controls(r,lookup)
                self.assertNotIn(None,refs.values())
                if "zero" in refs and r["window"]:
                    self.assertEqual(sample[refs["zero"]]["fit_id"],r["fit_id"])
            rows.extend(sample)
        self.assertEqual(len(rows),39338)
        summary = pd.DataFrame(rows)
        selection = A.select_windows(summary)
        self.assertEqual(selection.selected.sum(),203)
        self.assertEqual(set(selection.selected_window),{"D1"})
        self.assertEqual(len(A.review_ids(self.specs,selection)),6713)

    def test_worse_fill_and_seed_gate(self):
        specs = [s for s in self.specs if s["symbol"]=="ETF" and s["method_id"]=="PPO-08"
                 and s["source_kind"] in ("P2","oracle","blind")]
        scores = {"D1":(.1,.2),"D2":(.3,.4),"D3":(.6,.1),"D4":(.4,.3),"D5":(.8,.8),"D6":(.1,.2)}
        rows = pd.DataFrame([dict(s,fill=f,split=A.VALIDATION,passed=True,saving_bps=scores[s["window"]][i])
                             for s in specs for i,f in enumerate(A.FILLS)])
        rows.loc[(rows.window=="D5") & (rows["fill"]=="cross") & (rows.predictor_seed==2)
                 & (rows.policy_seed==0),"passed"] = False
        sel = A.select_windows(rows)
        self.assertEqual(sel[sel.selected].window.tolist(),["D2"])
        locked = A.review_ids(specs,sel)
        review = rows[rows.strategy_id.isin(locked)].copy()
        self.assertEqual(set(review[review.window=="D2"].source_kind),{"blind","P2"})
        self.assertEqual(set(review[review.window=="D2"].signal_mode),{"normal","zero","blind"})
        self.assertEqual(set(review[review.source_kind=="oracle"].window),{"D1","D6"})
        review["split"] = A.REVIEW
        review.loc[(review["fill"]=="queue") & (review.policy_seed==1) & (review.window=="D2"),"passed"]=False
        A.stability(review,rows)
        self.assertFalse(review[review.window=="D2"].stable.any())
        self.assertTrue(A.normal(review[review.window=="D1"]).stable.all())
        with self.assertRaises(ValueError):
            A.select_windows(review)
        with self.assertRaisesRegex(ValueError,"missing/duplicate"):
            A.select_windows(rows.drop(A.normal(rows).index[0]))
        rows["passed"] = False
        self.assertEqual(set(A.select_windows(rows).selected_window),{"none"})

    def test_quality_and_day_bootstrap(self):
        ref = dict(mean_is_bps=1.,cvar95_bps=4.,incomplete=1,unfilled=20)
        item = dict(ref,mean_is_bps=.5,cvar95_bps=5.)
        A.qualify(item,ref)
        self.assertFalse(item["passed"])
        self.assertTrue(item["quality_regression"])
        item = dict(ref,mean_is_bps=1.-1e-11)
        A.qualify(item,ref)
        self.assertFalse(item["passed"])
        x = np.array([6.,9.,9.,*(range(12)),*(range(11))])
        day = np.repeat(np.arange(3),[3,12,11])
        weights = A.bootstrap_days(3)
        self.assertEqual(weights.shape,(2000,3))
        draws = A.bootstrap(x,x<8,x,day,weights)
        for i,w in enumerate(weights[:30]):
            y = np.repeat(x,w[day])
            q = np.quantile(y,.95)
            np.testing.assert_allclose(draws[i,:5],[y.mean(),q,y[y>=q].mean(),(y<8).mean(),y.sum()])

    def test_nested_seed_variation_and_strategy_tails(self):
        specs = [s for s in self.specs if s["symbol"]=="IM" and
                 (s["method_id"]=="E0" or (s["method_id"]=="PPO-00" and s["variant"]=="main"
                  and s["window"]=="D1" and s["source_kind"] in ("P0","P1","blind")))]
        rows, draws = [], []
        for s in specs:
            shift = (s["predictor_seed"] or 0) + .25*(s["policy_seed"] or 0)
            # Each actual policy has a distinct constant IS; pooling parent rows
            # before computing tails would yield a larger CVaR.
            cost = 5. if s["method_id"]=="E0" else 1.+shift
            for fill in A.FILLS:
                row = dict(s,fill=fill,rep=len(draws),split=A.VALIDATION,mean_is_bps=cost,
                           p95_bps=cost,cvar95_bps=cost,completion_rate=1.,unfilled=0,
                           day_mean_bps=cost,incomplete=0)
                rows.append(row)
                draws.append(np.tile([row[k] for k in A.METRICS],(8,1)))
        _,_,seeds = A.compare(rows,np.array(draws))
        chosen = seeds[(seeds.source_kind=="P1") & (seeds.signal_mode=="normal") &
                       (seeds.comparison=="e0")]
        self.assertEqual(len(chosen),2)
        for r in chosen.itertuples():
            self.assertEqual(r.n,9)
            self.assertAlmostEqual(r.saving_bps,2.75)
            self.assertAlmostEqual(r.cvar95_saving_bps_low,2.75)
            self.assertAlmostEqual(r.saving_bps_policy_sd,.25)
            self.assertAlmostEqual(r.saving_bps_predictor_sd,1.)

    def test_bad_partition_keys(self):
        parent = dict(symbol="IM",contract="IM2501",day="2025-11-03",parent_id="p",side="BUY",
                      nominal_ns=1,start_ns=1,deadline_ns=2,quantity=5)
        parents = pa.Table.from_pylist([parent])
        rows = [dict(parent,fill=f,run_id="r",split=A.VALIDATION,strategy_id="s") for f in A.FILLS]
        def check(sample):
            return A.align(pa.Table.from_pylist(sample),parents,["s"],"r",A.VALIDATION)
        self.assertEqual(check(rows[::-1]).to_pylist(),rows)
        for sample in (rows[:1],rows*2,[dict(rows[0],parent_id="bad"),rows[1]],
                       [dict(rows[0],start_ns=2),rows[1]]):
            with self.assertRaises(ValueError):
                check(sample)


class PipelineTests(unittest.TestCase):
    def build(self, root):
        reg = registry({})
        specs = [s for s in reg["strategies"] if s["symbol"]=="IM" and
                 s["method_id"] in ("E0","E3","E7","PPO-00") and s["source_kind"] in ("none","P0","blind")]
        fit_ids = {s["fit_id"] for s in specs}
        fits = {k:v for k,v in reg["fits"].items() if k in fit_ids}
        save(root/"registry.json",dict(strategies=specs,fits=fits))
        for fit in fits.values():
            record = dict(parents=10)
            if fit["method_id"].startswith("PPO"):
                record.update(updates=10,epochs=[dict(epoch=i,stage="main",updates=1,reward_bps=.1,
                           is_bps=1.,unfilled=0,completion_rate=1.,entropy=.3) for i in range(1,11)])
            save(root/fit["folder"]/"training.json",record)
        dates = {A.VALIDATION:{"IM":["2025-10-10","2025-10-13"]},
                 A.REVIEW:{"IM":["2026-01-05","2026-01-06"]}}
        save(root/"manifest.json",dict(smoke=False,dates=dates))
        for split in dates:
            for day in dates[split]["IM"]:
                common = [dict(symbol="IM",day=day,contract="x",parent_id=f"{day}_{side}",side=side,
                               quantity=5,nominal_ns=1,start_ns=2,deadline_ns=33) for side in ("BUY","SELL")]
                save(root/"parents"/"IM"/day/"parents.json",dict(parents=common))

    def partitions(self,root,split):
        batches = defaultdict(list)
        retained = set(A.read(root/"review.lock.json")["review_ids"]) if split==A.REVIEW else None
        for spec in A.read(root/"registry.json")["strategies"]:
            if retained is None or spec["strategy_id"] in retained:
                batches[spec["batch"]].append(spec)
        for batch,specs in batches.items():
            for day in A.read(root/"manifest.json")["dates"][split]["IM"]:
                public = A.read(root/"parents"/"IM"/day/"parents.json")["parents"]
                path = root/"daily"/split/"IM"/day/batch
                path.mkdir(parents=True)
                records = []
                for s in specs:
                    pair = []
                    for fill in A.FILLS:
                        x = 3. if s["method_id"]=="E0" else .5 if s["window"]=="D4" else 2.
                        if s["method_id"]=="E7" and fill=="cross":
                            x += .1
                        row = dict.fromkeys(storage.FIELDS,1)
                        row.update(is_bps=x,unfilled=0,completed=True,filled=5,cancel_qty=0,
                                   **dict.fromkeys([*A.HASHES,"target_hash"],"ab"*32))
                        diag = dict.fromkeys(A.DIAGNOSTIC_COLS,0)
                        pair.append([storage.fields(row,diag)]*len(public))
                    records.append(pair)
                meta = storage.store(path,public,specs,records,["{}"]*(4*len(specs)))
                self.assertLess(meta["stored_rows"],meta["rows"])
                save(path/"complete.json",dict(result=meta))

    def test_analysis_and_locked_replay(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.build(root)
            self.partitions(root,A.VALIDATION)
            val = A.analyze(root,A.VALIDATION,root/"analysis"/A.VALIDATION)
            self.assertEqual(val["selected"],4)
            save(root/"review.lock.json",dict(review_ids=val["review_ids"]))
            out = root/"analysis"/A.REVIEW
            self.partitions(root,A.REVIEW)
            review = A.analyze(root,A.REVIEW,out)
            self.assertEqual(review["rows"],len(val["review_ids"])*8)
            primary = pd.read_parquet(out/review["qualification"])
            self.assertEqual(set(primary.window.dropna()),{"D1","D4","D6"})
            self.assertTrue(A.normal(primary).stable.all())
            paired = pd.read_parquet(out/review["comparisons"])
            self.assertIn("d1",set(paired.comparison))
            self.assertIn("blind",set(paired.comparison))
            save(root/"review.lock.json",dict(review_ids=val["review_ids"][1:]))
            with self.assertRaisesRegex(ValueError,"lock"):
                A.analyze(root,A.REVIEW,out)

    def test_summary_matches_original_and_releases_only_verified_scratch(self):
        from development.execution.experiments.plan9 import compact
        from development.execution.common.partitions import publish
        from development.execution.common.plan8_registry import sha
        with TemporaryDirectory() as temp:
            root=Path(temp)
            self.build(root)
            split=A.VALIDATION
            self.partitions(root,split)
            full=root/"full"
            expected=A.analyze(root,split,full)
            manifest=A.read(root/"manifest.json")
            save(root/"manifest.json",dict(manifest,retention="summary"))
            specs={s["strategy_id"]:s for s in A.read(root/"registry.json")["strategies"]}
            receipts={}
            for path in (root/"daily"/split/"IM").glob("*/*/complete.json"):
                day=path.parent.parent.name
                rel=str(path.parent.relative_to(root))
                parents=A.read(root/"parents"/"IM"/day/"parents.json")["parents"]
                result=A.read(path)["result"]
                table=storage.restore(path.parent,result,parents,root.name,split,A.PARENT_COLS+A.DIAGNOSTIC_COLS)
                ids=result["strategies"]
                data,info=compact.encode(table,parents,[specs[s] for s in ids],root.name,split)
                compact.save(root,rel,data,info)
                save(path,dict(result=dict(compact=info)))
                receipts[rel]=sha(path)
                with self.assertRaises(ValueError):
                    compact.decode(data[:-1],info,pa.Table.from_pylist(parents),sorted(ids))
                with self.assertRaises(ValueError):
                    compact.decode(data,info,pa.Table.from_pylist(parents[::-1]),sorted(ids))
            inv=root/"audit"/split/"receipts.json"
            save(inv,receipts)
            with self.assertRaises(ValueError):
                compact.release(root,split,receipts)
            actual=publish(root,"analysis/"+split,dict(inventory=sha(inv)),lambda folder:A.analyze(root,split,folder))
            self.assertEqual(actual["result"],expected)
            for name in ["qualification","comparisons","seed_summary"]:
                f=expected[name]
                pd.testing.assert_frame_equal(pd.read_parquet(full/f),pd.read_parquet(root/"analysis"/split/f),
                                              check_exact=True)
            unrelated=root/"scratch"/"leave.npz"
            unrelated.write_bytes(b"keep")
            compact.release(root,split,receipts)
            compact.release(root,split,receipts)
            self.assertEqual(list((root/"scratch").rglob("*.npz")),[unrelated])

