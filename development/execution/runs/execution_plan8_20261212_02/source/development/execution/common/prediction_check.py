"""P0 only. Reconcile frozen raw features and tick forecasts from H1 2025."""
from functools import lru_cache
from math import ceil
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

import evaluate as E
from development.execution.signal_twap.executor import discrete_target
from development.predict.common.features import config_name
from development.predict.common.market import HORIZONS
from .forecasts import load_model
from .plan8_registry import SHARED, read, registry, sha

_SPLIT = "model_validation"


def _verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f"frozen prediction input changed: {path}")


def _targets(spec, values, spread, diagnostics):
    """Paired E1 probes at F=S_previous, for both signs and all ordinary slots."""
    inst = E.INSTRUMENTS[spec["symbol"]]
    params = spec["parameters"]
    for side, sign in (("BUY", 1), ("SELL", -1)):
        stats = diagnostics.setdefault(spec["strategy_id"] + "_" + side,
                                       dict(probes=0, changed=0, higher=0, lower=0))
        stats["probes"] += 14 * len(spread)
        # Identical inputs need no solve. Both probes use the actual E1 rounding rule.
        for i in np.flatnonzero(values[0] != values[1]):
            filled = 0
            for slot in range(14):
                scheduled = ceil((slot + 1) * inst.quantity / (16 * inst.lot)) * inst.lot
                before, after = (discrete_target(inst.quantity, inst.lot, filled, scheduled,
                                                 sign * float(v[i]), current_cost=spread[i]/2,
                                                 **params) for v in values)
                stats["changed"] += int(before != after)
                stats["higher"] += int(after > before)
                stats["lower"] += int(after < before)
                filled = scheduled


def _compare(summary, specs, name, original, current, spread):
    diff = np.abs(original - current)
    if not np.isfinite(diff).all() or diff.max() > summary["tolerance_ticks"]:
        raise ValueError(f"{summary['predictor_id']} {name} max error {diff.max()} ticks")
    result = summary.setdefault(name, dict(rows=0, max_by_horizon_ticks=[0.]*6, e1={}))
    result["rows"] += len(diff)
    result["max_by_horizon_ticks"] = np.maximum(result["max_by_horizon_ticks"], diff.max(0)).tolist()
    result["max_abs_ticks"] = max(result["max_by_horizon_ticks"])
    for spec in specs:
        # The second horizon equals the B interval for IM and ETF.
        _targets(spec, (original[:, 1], current[:, 1]), spread, result["e1"])


@lru_cache(maxsize=1)
def _retirement_index(intent, expected):
    _verified(intent,expected)
    return {item['path']:item for item in read(intent)['entries']}


def _restore(pred, day, expected, target):
    """Reconstruct only explicitly retired validation rows into the P0 staging area."""
    archive = read(pred/'storage_archive.json')
    intent = Path(archive['archive_intent'])
    retired = read(Path(archive['archive_completion']))
    if not (retired['passed'] and retired['protocol']==archive['protocol']=='legacy_prediction_statistics_archive_v1'
            and retired['intent_sha256']==archive['archive_intent_sha256']
            and archive['original_complete_sha256']==sha(pred/'complete.json')):
        raise ValueError('unverified retirement')
    index = _retirement_index(intent,archive['archive_intent_sha256'])
    item = index[str((pred/(day+'.parquet')).resolve())]
    if item['sha256']!=expected or item['keep_reproduction_sample']:
        raise ValueError('missing non-retired prediction')
    sys.path.insert(0,str(Path('development/maintenance').resolve()))
    try:
        from reconstruct_legacy_prediction import reconstruct
        record = reconstruct(Path('.'),pred.parent.parent,_SPLIT,day,target)
    finally:
        sys.path.pop(0)
    _verified(target,expected)
    return dict(original_sha256=expected,bytes=record['bytes'],exact=record['exact_original_parquet_bytes'],
                archive_intent_sha256=archive['archive_intent_sha256'])


def check(records, predictors, folder=None):
    """Use one full nonempty day per month, fixed before looking at any prediction."""
    validation = SHARED / "prediction_model_validation_complete.json"
    _verified(validation, read(SHARED / "models_frozen.json")["validation_manifest_sha256"])
    frozen = read(validation)["models"]
    e1 = [s for s in registry("P0")["strategies"] if s["method_id"] == "E1"]
    output = {}
    for key, record in records.items():
        symbol, group, source = record["symbol"], record["group"], record["source"]
        specs = [s for s in e1 if (s["symbol"], s["input_group"], s["source"]) == (symbol, group, source)]
        if not specs:
            raise ValueError(f"no E1 probes registered for {key}")
        active, restored = predictors[key], load_model(record)
        model, = (m for m in frozen if not m["is_alias"] and
                  all(m[k] == restored.metadata[k] for k in ("symbol", "method", "group", "decay", "seed")))
        pred = Path(record["path"]) / "predictions" / _SPLIT
        _verified(pred / "complete.json", model["manifest_sha256"])
        marker = read(pred / "complete.json")
        dataset = SHARED / "datasets" / symbol / _SPLIT
        _verified(dataset / "manifest.json", marker["data_manifest_sha256"])
        manifest = read(dataset / "manifest.json")
        if (marker["model_complete_sha256"] != record["complete_sha256"]
                or manifest["split"] != marker["split"] or marker["split"] != _SPLIT
                or manifest["symbol"] != symbol or manifest["rows"] != marker["rows"]):
            raise ValueError(f"wrong validation sample for {key}")
        selected = {}
        for d in manifest["days"]:
            if not "2025-01-01" <= d["day"] <= "2025-06-30":
                raise ValueError("prediction check requires H1 2025 only")
            if d["stop"] > d["start"]:
                selected.setdefault(d["day"][:7], d)
        if len(selected) != 6:
            raise ValueError("expected six nonempty months of validation data")
        summary = dict(predictor_id=record["predictor_id"], horizons_seconds=list(HORIZONS[symbol]),
                       tolerance_ticks=1e-10 if source == "ridge" else 1e-5,
                       validation_rows=marker["rows"], validation_complete_sha256=model["manifest_sha256"],
                       dataset_manifest_sha256=marker["data_manifest_sha256"], days={},
                       probe_state="F=S_previous, ordinary slots 0..13, current half-spread")
        output[key] = summary
        for d in selected.values():
            day = d["day"]
            raw, archived = dataset / "days" / (day + ".npz"), pred / (day + ".parquet")
            ref, = (r for r in marker["predictions"] if r["day"] == day)
            _verified(raw, d["source_sha256"])
            if not archived.exists() and folder is not None:
                archived = folder/'reconstructed'/key/(day+'.parquet')
                summary.setdefault('reconstructed',{})[day] = _restore(pred,day,ref['sha256'],archived)
            _verified(archived, ref["sha256"])
            with np.load(raw, allow_pickle=False) as data:
                # Deep-book decay is applied once, after the quantile transform.
                x, ts = data[config_name(group, 0.)], data["timestamp_ns"]
            columns = [f"prediction_ticks_{h}" for h in HORIZONS[symbol]]
            table = pq.read_table(archived, columns=["timestamp_ns", *columns], use_threads=False)
            if not len(x) == len(table) == ref["rows"] == d["stop"] - d["start"]:
                raise ValueError(f"{key}: inconsistent validation size on {day}")
            np.testing.assert_array_equal(table["timestamp_ns"].to_numpy(), ts)
            original = np.column_stack([table[c].to_numpy() for c in columns])
            current = np.vstack([active.predict(x[j:j+8192]) for j in range(0, len(x), 8192)])
            _compare(summary, specs, "archived_vs_batch", original, current, x[:, 0])
            _compare(summary, specs, "batch_vs_reload", current[:8192],
                     restored.predict(x[:8192]), x[:8192, 0])
            ix = np.linspace(0, len(x)-1, min(8, len(x)), dtype=int)
            single = np.vstack([restored.predict(x[j:j+1]) for j in ix])
            _compare(summary, specs, "batch_vs_single", current[ix], single, x[ix, 0])
            summary["days"][day] = dict(rows=len(x), input_sha256=d["source_sha256"],
                                        prediction_sha256=ref["sha256"])
    return output
