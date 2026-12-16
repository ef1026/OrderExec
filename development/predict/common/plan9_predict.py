"""Freeze a fold's candidates, make timestamp-aligned predictions, and audit separately."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .market import NS
from .p0 import digest
from .plan6_features import sequence_batch
from .plan6_registry import SEQUENCE
from .plan9_data import (BATCH, FOLDS, QUARTERS, array_sha, check_dates, day_inputs, fingerprint, read, save)
from .plan9_fit import Member


def select(records, tasks):
    """Compare candidate seed MSEs, never the MSE of an across-seed average."""
    if set(records) != {t["source"] for t in tasks}:
        raise ValueError("missing or extra prediction candidates")
    first = records["P0"]
    common = ("train_days", "valid_days", "smoke", "input_sha256", "validation_keys",
              "tolerance_ns", "valid", "horizons", "train_end_ns", "information_cutoff_ns")
    groups = {}
    for t in tasks:
        result = records[t["source"]]
        if result["task"] != t or any(result[k] != first[k] for k in common):
            raise ValueError("different source, time identity, or validation coverage")
        if (not result["reload_exact"] or len(result["mse_ticks"]) != 6
                or not np.isfinite(result["mse_ticks"]).all() or min(result["valid"]) <= 0):
            raise ValueError("invalid validation metrics")
        groups.setdefault(t["route"], []).append(t["source"])
    scores = {r: np.mean([records[s]["mse_ticks"] for s in sources], axis=0).tolist()
              for r, sources in groups.items()}
    winners = [min(groups, key=lambda r: scores[r][h]) for h in range(6)]
    ensemble = ["P1", "P2", "P3" if tasks[0]["symbol"] == "IM" else "P4"]
    return dict(p5=winners, p6=ensemble, mean_mse_ticks=scores, sources=groups,
                seed_mse_ticks={s: records[s]["mse_ticks"] for s in records},
                tie_order=list(groups), **{k: first[k] for k in common})


def freeze_candidates(symbol, fold, tasks, models, folder):
    paths = {key: Path(path)/"fit.json" for key, path in models.items()}
    choice = select({key: read(path) for key, path in paths.items()}, tasks)
    check_dates(choice["train_days"], choice["valid_days"], choice["smoke"], fold)
    start = QUARTERS[FOLDS.index(fold)+1]+"-01"
    if (choice["information_cutoff_ns"] >= int(np.datetime64(start, "ns").astype(np.int64))
            or choice["train_end_ns"] >= int(np.datetime64(choice["valid_days"][0], "ns").astype(np.int64))):
        raise ValueError("model information crosses prediction boundary")
    params = dict(symbol=symbol, fold=fold, model_sha256={k: digest(v) for k,v in paths.items()},
                  freeze_time=datetime.now(timezone.utc).isoformat(), **choice)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/"selection.json", params)
    return params


def combine(base, choice):
    """Inputs share one causal ready mask, one timestamp vector and six nominal horizons."""
    common_shape = base["P0"].shape
    if (len(common_shape) != 2 or common_shape[1] != 6 or
            any(a.shape != common_shape or not np.isfinite(a).all() for a in base.values())):
        raise ValueError("missing or incompatible candidate predictions")
    result = {"P0": base["P0"]}
    for seed in range(3):
        def values(route):
            return base[route if route == "P0" else f"{route}_s{seed}"]
        for p in range(1, 5):
            result[f"P{p}_s{seed}"] = values(f"P{p}")
        result[f"P5_s{seed}"] = np.column_stack([values(r)[:, h] for h, r in enumerate(choice["p5"])])
        result[f"P6_s{seed}"] = sum(values(r) for r in choice["p6"])/3.
    return result


class Predictor:
    def __init__(self, models, folder, tasks, device):
        self.selection = s = read(Path(folder)/"selection.json")
        self.symbol, self.fold, self.tolerance_ns = s["symbol"], s["fold"], s["tolerance_ns"]
        self.models = {}
        if set(models) != {t["source"] for t in tasks}:
            raise ValueError("incomplete frozen candidate set")
        records = {}
        for task in tasks:
            key = task["source"]
            path = Path(models[key])
            if digest(path/"fit.json") != s["model_sha256"][key]:
                raise ValueError("changed fitted candidate")
            records[key] = record = read(path/"fit.json")
            names = ["joint"] if task["mode"] in ("T0-J", "T2") else [f"h{j}" for j in range(6)]
            if set(names) != set(record["members"]):
                raise ValueError("missing fitted horizon")
            members = []
            for name in names:
                item = record["members"][name]
                weight = "models.joblib" if task["family"] in ("ridge", "xgboost", "lightgbm") else "model.pt"
                if (digest(path/name/weight) != item["weights_sha256"]
                        or digest(path/name/"preprocessing.json") != item["preprocessing_sha256"]):
                    raise ValueError("wrong weight or preprocessing fingerprint")
                members.append(Member(path/name, device))
            self.models[key] = members
        if any(s[k] != value for k,value in select(records, tasks).items()):
            raise ValueError("frozen selection does not match candidate scores")
        self.identity = fingerprint({k:v for k,v in s.items() if k != "freeze_time"})

    def predict(self, table, sequence):
        base = {}
        for source, members in self.models.items():
            x = sequence if members[0].p.family in SEQUENCE else table
            base[source] = np.column_stack([m.predict(x) for m in members])
        return combine(base, self.selection)


def predict_day(predictor, day, root=Path(".")):
    symbol = predictor.symbol
    i = FOLDS.index(predictor.fold)
    midnight = int(np.datetime64(day, "ns").astype(np.int64))
    if not QUARTERS[i+1] <= day < QUARTERS[i+2] or predictor.selection["information_cutoff_ns"] >= midnight:
        raise ValueError("wrong fold or prediction before the model became available")
    keys, matrices, flags, indices, contexts, batches = [], [], [], [], {}, []
    for ctx, x, observed, ready in day_inputs(Path(root), symbol, day):
        s = ctx.s
        reason = np.where(ready, 0, np.where(~ctx.state["valid"], 1,
                          np.where(~ctx.state["history_ready"], 2, 3))).astype(np.int8)
        keys.append(dict(ts=s.ts, contract=s.contract.astype(str), session=np.full(len(s.ts), s.session_id, np.int8),
                         raw=ready, raw_reason=reason))
        rows = np.flatnonzero(ready)
        matrices.append(x[rows])
        flags.append(observed[rows])
        indices.append(rows)
        contexts[s.session_id] = ctx
    data = {k: np.concatenate([a[k] for a in keys]) for k in keys[0]}
    if (np.diff(data["ts"]) <= 0).any():
        raise ValueError("duplicate or unordered prediction timestamps")
    x, observed, rows = map(np.concatenate, (matrices, flags, indices))
    sessions = data["session"][data["raw"]]
    # Match the exact Plan6 daily batch boundaries. History is always session-local.
    for i in range(0, len(rows), BATCH):
        sl = slice(i, i+BATCH)
        table = dict(x=x[sl], observed=observed[sl])
        sequence = None
        if symbol == "IM":
            values = np.empty((len(x[sl]), 61, 12))
            seen = np.empty_like(values, dtype=bool)
            for sid, ctx in contexts.items():
                keep = sessions[sl] == sid
                if keep.any():
                    values[keep], seen[keep] = sequence_batch(ctx, rows[sl][keep])
            sequence = dict(table, sequence=values, sequence_observed=seen)
        batches.append(predictor.predict(table, sequence))
    names = ["P0"]+[f"P{r}_s{s}" for r in range(1, 7) for s in range(3)]
    ticks = {k: np.concatenate([a[k] for a in batches]) if batches else np.empty((0, 6)) for k in names}
    n = int(data["raw"].sum())
    if any(a.shape != (n, 6) or a.dtype != np.float64 or not np.isfinite(a).all() for a in ticks.values()):
        raise ValueError("prediction completeness or dtype mismatch")
    audit = dict(symbol=symbol, day=day, fold=predictor.fold, identity=predictor.identity,
                 batch_size=BATCH, rows=len(data["ts"]), ready=n, shape=[n, 6], dtype="float64",
                 reasons=np.bincount(data["raw_reason"], minlength=4).tolist(),
                 input_key_hashes={k: array_sha(v) for k,v in data.items()},
                 prediction_sha256={k: array_sha(v) for k,v in ticks.items()})
    return dict(data, ticks=ticks), audit


def score_day(predictor, day, data, root=Path(".")):
    """Offline only. Never supplies labels, matched timestamps or masks to execution."""
    from .labels import forward_labels
    from .market import read_day
    sessions, _ = read_day(Path(root)/"data"/predictor.symbol/f"{day}.parquet", predictor.symbol)
    end = int(np.datetime64(day, "ns").astype(np.int64))+86400*NS-1
    labels = [forward_labels(s, predictor.tolerance_ns, end) for s in sessions]
    np.testing.assert_array_equal(data["ts"], np.concatenate([s.ts for s in sessions]))
    y, valid = (np.concatenate([lab[k] for lab in labels])[data["raw"]] for k in ("target_ticks", "valid_mask"))
    scores = {}
    for key, pred in data["ticks"].items():
        diff = np.where(valid, pred-y, 0.)
        scores[key] = dict(sse_ticks2=(diff**2).sum(axis=0).tolist(),
                           sae_ticks=np.abs(diff).sum(axis=0).tolist(), error_sum_ticks=diff.sum(axis=0).tolist())
    return dict(symbol=predictor.symbol, fold=predictor.fold, day=day, valid=valid.sum(0).tolist(), errors=scores)
