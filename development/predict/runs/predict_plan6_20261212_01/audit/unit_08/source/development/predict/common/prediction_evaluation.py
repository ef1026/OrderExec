"""Prediction-only evaluation; final evaluation requires frozen validation selections."""
from pathlib import Path
import csv
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .artifacts import shared, read_json, write_json, sha, config_fingerprint, stage_guard
from .training import unique_models, registrations, model_dir, Predictor
from .dataset import load_arrays
from .preprocessing import CHUNK
from .market import HORIZONS
from .metrics import day_statistics, aggregate, calibration_edges, calibration_statistics
from .statistics import cluster_interval


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"empty report: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model(root, run_id, symbol, method, group, decay, seed, split):
    folder = model_dir(root, run_id, symbol, method, group, decay, seed)
    output = folder/"predictions"/split
    output.mkdir(parents=True, exist_ok=False)
    predictor = Predictor(folder)
    assert predictor.metadata["config_fingerprint"] == config_fingerprint(root, run_id)
    x, y, manifest = load_arrays(root, run_id, symbol, split, group, decay)
    dataset = shared(root, run_id)/"datasets"/symbol/split
    hs = HORIZONS[symbol]
    daily, predictions_manifest = [], []
    for d in manifest["days"]:
        lo, hi = d["start"], d["stop"]
        if hi == lo:
            continue
        pred = np.concatenate([predictor.predict(x[start:min(start+CHUNK, hi)]) for start in range(lo, hi, CHUNK)])
        with np.load(dataset/"days"/f"{d['day']}.npz", allow_pickle=False) as raw:
            rows = {"symbol": [symbol]*(hi-lo), "day": [d["day"]]*(hi-lo), "contract": raw["contract"],
                    "session_id": raw["session_id"], "timestamp_ns": raw["timestamp_ns"]}
            for j, h in enumerate(hs):
                rows[f"target_ticks_{h}"] = y[lo:hi, j]
                rows[f"prediction_ticks_{h}"] = pred[:, j]
                rows[f"target_time_ns_{h}"] = raw["timestamp_ns"]+h*1_000_000_000
                rows[f"matched_time_ns_{h}"] = raw["matched_time_ns"][:, j]
                rows[f"alignment_delay_ns_{h}"] = raw["matched_time_ns"][:, j]-rows[f"target_time_ns_{h}"]
                daily.append({"day": d["day"], "horizon": h, **day_statistics(y[lo:hi, j], pred[:, j])})
        path = output/f"{d['day']}.parquet"
        pq.write_table(pa.table(rows), path, compression="zstd")
        predictions_manifest.append({"day": d["day"], "rows": hi-lo, "sha256": sha(path)})
    edge_path = folder/"calibration_edges.json"
    if split == "model_validation":
        edge_values = {}
        for h in hs:
            values = np.concatenate([pq.read_table(output/f"{d['day']}.parquet", columns=[f"prediction_ticks_{h}"])[0].to_numpy()
                                     for d in predictions_manifest])
            edge_values[str(h)] = calibration_edges(values)[1:-1].tolist()
        write_json(edge_path, {"fit_split": "model_validation", "interior_edges": edge_values,
                              "outer_edges": ["-inf", "+inf"], "duplicate_edges": "merged"})
    edges = {int(h): np.r_[-np.inf, e, np.inf] for h, e in read_json(edge_path)["interior_edges"].items()}
    cal = {h: np.zeros((len(edges[h])-1, 3)) for h in hs}
    for d in predictions_manifest:
        table = pq.read_table(output/f"{d['day']}.parquet")
        for h in hs:
            cal[h] += calibration_statistics(table[f"target_ticks_{h}"].to_numpy(), table[f"prediction_ticks_{h}"].to_numpy(), edges[h])
    calibration = [{"horizon": h, "bin": i, "lower": str(edges[h][i]), "upper": str(edges[h][i+1]), "count": int(n),
                    "mean_prediction": p/n if n else None, "mean_target": y/n if n else None, "bias": (p-y)/n if n else None}
                   for h, bins in cal.items() for i, (n, p, y) in enumerate(bins)]
    metrics = [{"horizon": h, **aggregate([d for d in daily if d["horizon"]==h])} for h in hs]
    for j, m in enumerate(metrics):
        m["standardized_mse"] = m["mse"]/predictor.scale[j]**2
    pq.write_table(pa.Table.from_pylist(daily), output/"daily_metrics.parquet")
    write_json(output/"metrics.json", metrics)
    write_json(output/"calibration.json", calibration)
    write_json(output/"complete.json", {"predictions": predictions_manifest, "rows": len(x), "split": split,
               "model_complete_sha256": sha(folder/"complete.json"), "data_manifest_sha256": sha(dataset/"manifest.json"),
               "metrics_sha256": sha(output/"metrics.json"), "config_fingerprint": config_fingerprint(root, run_id)})
    return {"symbol": symbol, "method": method, "group": group, "decay": decay, "seed": seed, "rows": len(x)}


def evaluate_prediction(root, run_id, split, scheduler):
    out = stage_guard(root, run_id)
    if split == "final_evaluation":
        frozen = read_json(out/"models_frozen.json")
        assert frozen["config_fingerprint"] == config_fingerprint(root, run_id)
        for path, expected in frozen["code_sha256"].items():
            assert sha(Path(root)/path) == expected, f"code changed since model freeze: {path}"
        for model in frozen["models"]:
            folder = Path(root)/model["path"]
            assert sha(folder/"complete.json") == model["complete_sha256"]
            assert sha(folder/"calibration_edges.json") == model["calibration_edges_sha256"]
    tasks = [{"kind": "evaluate_model", "split": split, **{k: r[k] for k in ("symbol", "method", "group", "decay", "seed")}}
             for r in unique_models()]
    scheduler(tasks)
    collect(root, run_id, split)


def collect(root, run_id, split):
    out = shared(root, run_id)
    metrics, daily, calibration, markers, comparisons = [], [], [], [], []
    for r in registrations():
        folder = model_dir(root, run_id, r["symbol"], r["method"], r["group"], r["decay"], r["seed"])
        path = folder/"predictions"/split
        marker = read_json(path/"complete.json")
        assert marker["config_fingerprint"] == config_fingerprint(root, run_id)
        key = {**r, "split": split}
        rows = read_json(path/"metrics.json")
        score = float(np.mean([m["standardized_mse"] for m in rows]))
        metrics.extend([{**key, **m, "mean_six_standardized_mse": score} for m in rows])
        day_rows = pq.read_table(path/"daily_metrics.parquet").to_pylist()
        daily.extend([{**key, **d} for d in day_rows])
        calibration.extend([{**key, **c} for c in read_json(path/"calibration.json")])
        markers.append({**r, "manifest_sha256": sha(path/"complete.json")})
        if r["method"] == "mlp":
            reference = model_dir(root, run_id, r["symbol"], "ridge", r["group"], r["decay"], 0)/"predictions"/split
            baseline = {(d["day"], d["horizon"]): d for d in pq.read_table(reference/"daily_metrics.parquet").to_pylist()}
            for h in HORIZONS[r["symbol"]]:
                selected = [d for d in day_rows if d["horizon"] == h]
                assert all(d["n"]==baseline[(d["day"], h)]["n"] for d in selected)
                differences = [d["sse"]-baseline[(d["day"], h)]["sse"] for d in selected]
                counts = [d["n"] for d in selected]
                lo, hi = cluster_interval(differences, counts)
                comparisons.append({**key, "horizon": h, "mlp_minus_ridge_mse": sum(differences)/sum(counts),
                                    "ci95_low": lo, "ci95_high": hi,
                                    "days_mlp_lower_mse": sum(d<0 for d in differences), "days": len(counts)})
    write_csv(out/f"prediction_{split}_metrics.csv", metrics)
    write_csv(out/f"prediction_{split}_calibration.csv", calibration)
    write_csv(out/f"prediction_{split}_paired_comparisons.csv", comparisons)
    pq.write_table(pa.Table.from_pylist(daily), out/f"prediction_{split}_daily_metrics.parquet")
    seed_summary = []
    for symbol in HORIZONS:
        for config in sorted({r["config"] for r in metrics if r["symbol"]==symbol}):
            for h in HORIZONS[symbol]:
                rows = [r for r in metrics if r["symbol"]==symbol and r["config"]==config and r["method"]=="mlp" and r["horizon"]==h]
                assert len(rows) == 3
                item = {"symbol": symbol, "config": config, "horizon": h, "split": split, "seeds": 3}
                for name in ("mse", "mae", "skill", "ic", "daily_ic_mean", "nonzero_direction_accuracy", "mean_six_standardized_mse"):
                    values = [r[name] for r in rows if r[name] is not None]
                    item[name+"_mean"] = float(np.mean(values)) if values else None
                    item[name+"_std"] = float(np.std(values, ddof=1)) if len(values)>1 else None
                seed_summary.append(item)
    write_csv(out/f"prediction_{split}_seed_summary.csv", seed_summary)
    write_json(out/f"prediction_{split}_complete.json", {"config_fingerprint": config_fingerprint(root, run_id),
               "models": markers, "registered_runs": len(markers), "unique_models": len(unique_models()),
               "metrics_sha256": sha(out/f"prediction_{split}_metrics.csv")})
