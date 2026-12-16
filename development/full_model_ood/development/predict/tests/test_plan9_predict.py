"""Exercise the Plan9 time split, real training interfaces and in-memory route assembly."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from development.predict import run_plan9 as api
from development.predict.common.market import NS
from development.predict.common.plan9_data import FOLDS, QUARTERS, check_dates, open_data
from development.predict.common.plan9_predict import combine, select


TRAIN, VALID, OUTPUT = "2022-07-22", "2023-10-09", "2024-01-02"


def synthetic(root, symbol, day, perturb=False):
    """Two sessions. Future prices can change after the middle of session two."""
    path = root/"data"/symbol/f"{day}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tick, spacing = (.2, 1) if symbol == "IM" else (.001, 3)
    n = 180
    index = np.arange(n*2)
    times = np.repeat([34200, 46800], n)+spacing*(index % n)
    ts = np.datetime64(day, "ns")+times.astype("timedelta64[s]")
    rng = np.random.default_rng(int(day.replace("-", "")))
    bids = (5000 + rng.integers(-3, 4, n*2))*tick
    if perturb:
        bids[n+n//2:] += 30*tick
    volume = np.cumsum(rng.integers(0, 20, n*2))
    multiplier = 200 if symbol == "IM" else 1
    data = dict(datetime=ts, seq=index, contract=[symbol]*len(index), volume=volume, last=bids,
                turnover=np.cumsum(np.diff(volume, prepend=0)*bids*multiplier))
    for level in range(1, 6):
        data[f"b{level}"] = bids-(level-1)*tick
        data[f"a{level}"] = bids+level*tick
        for side in "ab":
            data[f"{side}{level}_v"] = rng.integers(1, 100, n*2)
    pq.write_table(pa.table(data), path)
    return int(ts[n+n//2].astype(np.int64))


class Plan9Forecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_quarter_coverage_and_counts(self):
        tasks = [task for symbol in ("IM", "ETF") for f in FOLDS for task in api.tasks(symbol, f)]
        self.assertEqual(len({(t["symbol"], t["fold"], t["source"]) for t in tasks}), 256)
        self.assertEqual(sum(t["symbol"] == "IM" for t in tasks), 152)
        self.assertEqual(sum(t["window"] == "W3" for t in tasks), 24)
        for sym in ("IM", "ETF"):
            days = sorted(p.stem for p in (Path("data")/sym).glob("*.parquet")
                          if TRAIN <= p.stem < "2026-12")
            self.assertEqual(len(days), 1056)
            covered = []
            for i, fold in enumerate(FOLDS):
                train = [d for d in days if d < QUARTERS[i]]
                valid = [d for d in days if QUARTERS[i] <= d < QUARTERS[i+1]]
                self.assertEqual(check_dates(train, valid, False, fold), fold)
                with self.assertRaises(ValueError):
                    check_dates(train+[valid[0]], valid, False, fold)
                with self.assertRaises(ValueError):
                    check_dates(train[:-1], valid, False, fold)
                if fold != "EVAL":
                    covered.extend(d for d in days if QUARTERS[i+1] <= d < QUARTERS[i+2])
            self.assertEqual(covered, [d for d in days if "2024" <= d < "2025-10"])
            self.assertEqual(len(covered), 425)

    def test_selection_uses_seed_means_and_tie_order(self):
        tasks = api.tasks("IM", "F1")
        records = {}
        for task in tasks:
            scores = [1.]*6
            if task["route"] == "P1":
                scores[0] = [0., 0., 4.][task["seed"]]
            if task["route"] in ("P3", "P4"):
                scores[1] = .8
            if task["route"] == "LSTM":
                scores[2] = .7
            records[task["source"]] = dict(task=task, smoke=True, input_sha256="same", horizons=list(range(6)),
                validation_keys="keys", tolerance_ns={}, valid=[3]*6, reload_exact=True, mse_ticks=scores,
                train_days=[TRAIN], valid_days=[VALID], train_end_ns=1, information_cutoff_ns=2)
        choice = select(records, tasks)
        self.assertEqual(choice["p5"], ["P0", "P3", "LSTM", "P0", "P0", "P0"])
        base = {t["source"]: np.full((4, 6), float(i)) for i,t in enumerate(tasks)}
        combined = combine(base, choice)
        self.assertEqual(len(combined), 19)
        for seed in range(3):
            np.testing.assert_array_equal(combined[f"P5_s{seed}"][:, 2], base[f"LSTM_s{seed}"][:, 2])
            np.testing.assert_array_equal(combined[f"P6_s{seed}"],
                sum(base[f"P{p}_s{seed}"] for p in (1, 2, 3))/3)
        records["P1_s0"]["validation_keys"] = "changed"
        with self.assertRaises(ValueError):
            select(records, tasks)
        base["P2_s0"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            combine(base, choice)

    def test_train_reload_and_late_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for day in (TRAIN, VALID):
                synthetic(root, "IM", day)
            shared = root/"cache"
            api.prepare("IM", [TRAIN], [VALID], shared, smoke=True, root=root)
            task = api.tasks("IM", "F1")[0]
            _, tr, val = open_data(shared, task, [TRAIN], [VALID], True)
            self.assertTrue(np.any(~tr["valid_mask"].all(1)))
            self.assertTrue(np.any(~val["valid_mask"].all(1)))
            self.assertEqual(tr["sequence"].shape[1:], (61, 12))
            self.assertFalse(tr["x"].flags.writeable)
            result = api.train(task, [TRAIN], [VALID], root/"first", smoke=True, shared=shared)
            repeat = api.train(task, [TRAIN], [VALID], root/"repeat", smoke=True, shared=shared)
            self.assertEqual(result, repeat)
            self.assertTrue(result["reload_exact"])
            with self.assertRaises(ValueError):
                api.train(task, [TRAIN], [OUTPUT], root/"mismatch", smoke=True, shared=shared)

    @unittest.skipUnless(find_spec("lightgbm") and find_spec("xgboost"), "requires the Plan6 tree environment")
    def test_full_smoke(self):
        for symbol in ("ETF", "IM"):
            with self.subTest(symbol=symbol), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for day in (TRAIN, VALID, OUTPUT):
                    synthetic(root, symbol, day)
                shared = root/"cache"
                api.prepare(symbol, [TRAIN], [VALID], shared, True, root)
                models = {}
                for task in api.tasks(symbol, "F1"):
                    path = root/"models"/task["source"]
                    models[task["source"]] = path
                    api.train(task, [TRAIN], [VALID], path, smoke=True, shared=shared)
                selection = api.freeze(symbol, "F1", models, root/"freeze")
                self.assertEqual(selection["p6"], ["P1", "P2", "P3" if symbol == "IM" else "P4"])
                self.assertLess(selection["information_cutoff_ns"], int(np.datetime64(OUTPUT, "ns").astype(np.int64)))
                predictor = api.load(models, root/"freeze")
                with self.assertRaises(ValueError):
                    api.predict_day(predictor, VALID, root)
                with patch("development.predict.common.labels.forward_labels", side_effect=AssertionError):
                    data, audit = api.predict_day(predictor, OUTPUT, root)
                score = api.score_day(predictor, OUTPUT, data, root)
                self.assertEqual(len(data["ticks"]), 19)
                self.assertTrue(all(n < audit["ready"] for n in score["valid"]))
                self.assertFalse(set(data) & {"target_ticks", "valid_mask", "matched_time_ns"})
                reloaded = api.load(models, root/"freeze")
                self.assertEqual(audit, api.predict_day(reloaded, OUTPUT, root)[1])
                cut = synthetic(root, symbol, OUTPUT, perturb=True)
                changed, after = api.predict_day(reloaded, OUTPUT, root)
                prefix = data["ts"][data["raw"]] < cut
                for key, arr in data["ticks"].items():
                    np.testing.assert_array_equal(arr[prefix], changed["ticks"][key][prefix])
                self.assertNotEqual(audit["prediction_sha256"], after["prediction_sha256"])
                with (models["P0"]/"h0"/"models.joblib").open("ab") as file:
                    file.write(b"damaged")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    api.load(models, root/"freeze")


if __name__ == "__main__":
    unittest.main()
