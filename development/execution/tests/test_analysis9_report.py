"""End-to-end figure and provenance check with synthetic metrics for every identity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from development.execution.experiments.plan9 import analysis as A
from development.execution.experiments.plan9.registry import FOLDS, registry
from development.execution.tests.test_analysis9 import save


def forecast(root):
    folds = {}
    days = pd.bdate_range("2024-01-01",periods=704).strftime("%Y-%m-%d").tolist()
    dates = {split:{sym:ts for sym in ("IM","ETF")} for split,ts in
             (("execution_fit",days[:425]),(A.VALIDATION,days[425:485]),(A.REVIEW,days[485:]))}
    for sym,n in (("IM",19),("ETF",13)):
        i = 0
        folds[sym] = {}
        for fold,size in zip(FOLDS,(58,59,64,61,57,60,66,279)):
            folds[sym][fold] = dict(output=days[i:i+size],information_cutoff_ns=0,
                train_end="2023-09-30",validation_end="2023-12-31",models={str(k):{} for k in range(n)},
                selection=dict(p5=["P0"]*6))
            i += size
    save(root/"references"/"predict.json",dict(run_id="synthetic",folds=folds))
    save(root/"manifest.json",dict(smoke=False,dates=dates))
    save(root/"scheduling"/"usage.jsonl",dict(phase="test",elapsed_s=2,output_bytes=10,peak_rss_kib=100))


def build_report_tables(root):
    reg = registry({})
    save(root/"registry.json",reg)
    forecast(root)
    val = root/"analysis"/A.VALIDATION
    val.mkdir(parents=True)
    fits = pd.DataFrame(reg["fits"].values()).drop(columns="parameters")
    fits = fits.assign(updates=10,pooled=1,unsupported=0)
    fits.to_parquet(val/"fits.parquet",index=False)
    curves = fits.loc[fits.method_id.str.startswith("PPO"),["fit_id"]].merge(
        pd.DataFrame(dict(stage=["main"]*10,epoch=range(1,11),reward_bps=np.arange(10)*.1)),how="cross")
    curves.to_parquet(val/"training.parquet",index=False)
    df = pd.DataFrame(reg["strategies"]).drop(columns="parameters").merge(
        pd.DataFrame(dict(fill=A.FILLS)),how="cross")
    df = df.assign(split=A.VALIDATION,saving_bps=np.where(df.window=="D6",.2,.1),
        passed=True,quality_regression=False,parents=2,mean_is_bps=1.,is_net_bps=1.,
        p50_bps=1.,p95_bps=1.5,cvar95_bps=2.,completion_rate=1.,unfilled=0,
        finish_seconds=20.,maker_share=.5,cancel_qty=2,maker_markout5_bps=.1,pre_tail_remaining=1.,
        blocked=1,attempt_fill_rate=.9,trade_probability=.2,conditional_qty=1.,mean_max_wait_streak=3.,
        switch_rate=.3,duplicate_targets=10,goal_completion_rate=.7)
    df.loc[(df.source_kind=="P2") & (df["fill"]=="cross"),"passed"]=False
    selection = A.select_windows(df)
    selection.to_csv(val/"selection.csv",index=False)
    ids = A.review_ids(reg["strategies"],selection)
    save(root/"review.lock.json",dict(review_ids=ids))
    hist = df[df.strategy_id.isin(ids)].copy()
    hist["split"] = A.REVIEW
    hist.loc[(hist.source_kind=="P1") & (hist.window=="D6"),"passed"]=False
    A.stability(hist,df)
    for split,table in ((A.VALIDATION,df),(A.REVIEW,hist)):
        folder = root/"analysis"/split
        folder.mkdir(exist_ok=True)
        table.to_parquet(folder/"qualification.parquet",index=False)
        group = [*A.GROUP,"window","signal_mode","fill"]
        rows = table[group+["saving_bps","passed"]].drop_duplicates(group)
        summary = rows.merge(pd.DataFrame(dict(comparison=["e0","d1","zero","blind"])),how="cross")
        summary = summary.rename(columns={"passed":"all_pass"}).assign(saving_bps_low=.01)
        summary.to_parquet(folder/"seed_summary.parquet",index=False)


class ReportTests(unittest.TestCase):
    def test_report_inputs_and_hashes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_report_tables(root)
            out = root/"delivery"
            meta = A.report(root,out)
            text = (out/meta["report"]).read_text()
            self.assertEqual(A.sha(out/meta["report"]),meta["sha256"])
            self.assertEqual(len(meta["figures"]),8)
            self.assertEqual(meta["selection"],174)
            self.assertEqual(meta["confirmed"],145)
            for fig in meta["figures"]:
                self.assertIn(fig["path"],text)
                self.assertEqual(fig["sha256"],A.sha(out/fig["path"]))
                for source in fig["sources"]:
                    self.assertEqual(source["sha256"],A.sha(root/source["path"]))
