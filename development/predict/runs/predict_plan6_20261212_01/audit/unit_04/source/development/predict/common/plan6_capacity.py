"""Read-only capacity calculation from existing daily coverage and the plan6 registry.

No features, training, or predictions are generated. Float storage estimates are
uncompressed payload sizes, not promises about compression or measured model size.
"""
import argparse
import json
import shutil
from pathlib import Path

from .plan6_registry import registrations, verify_registry, FOLDS, NEURAL

GIB = 1024**3


def estimate(root):
    import pyarrow.parquet as pq
    from sklearn.tree import _tree
    source = root / "development/predict/runs/shared/decoupled_20261205_03"
    rows = pq.read_table(source / "prediction_sample_counts.parquet").to_pylist()
    tasks = registrations()
    coverage = {}
    for symbol in ("IM", "ETF"):
        for fold, splits in FOLDS.items():
            for split, (start, end) in splits.items():
                selected = [r for r in rows if r["symbol"] == symbol and start <= r["day"] <= end]
                coverage[symbol, fold, split] = {
                    "days": len({r["day"] for r in selected}),
                    "ready": sum(r["history_valid"] for r in selected),
                    "anchor_upper": sum(min(1000, r["history_valid"]) for r in selected),
                }

    prediction = {stage: 0 for stage in ("inner_valid", "outer_eval")}
    native_prediction = dict(prediction)
    forest_upper = 0
    max_matrix = 0
    for task in tasks:
        channels = 36 if task["mode"] == "T3" else 18 if task["mode"] == "T4" else 6
        for stage in prediction:
            prediction[stage] += coverage[task["symbol"], task["fold"], stage]["ready"] * channels * 4
            native_prediction[stage] += (coverage[task["symbol"], task["fold"], stage]["ready"]
                                         * channels * (4 if task["family"] in NEURAL else 8))
        for stage in ("inner_train", "outer_refit"):
            start, end = FOLDS[task["fold"]][stage]
            daily = {}
            for r in rows:
                if r["symbol"] == task["symbol"] and start <= r["day"] <= end:
                    daily[r["day"]] = daily.get(r["day"], 0) + min(1000, r["history_valid"])
            days = sorted(daily)
            if task["window"] in ("W1", "W2"):
                days = days[-(126 if task["window"] == "W1" else 252):]
            n = sum(daily[day] for day in days)
            max_matrix = max(max_matrix, n * task["input_dim"] * 8)
            if task["family"] in ("random_forest", "extra_trees"):
                depth, leaf = {"A": (12, 200), "B": (8, 500), "C": (16, 200), "D": (12, 500)}[task["config"]]
                # Deliberately ignore label/class filtering and bootstrap reductions:
                # this is a safe structural upper estimate, not expected fitted size.
                leaves = min(2**depth, max(1, n//leaf))
                nodes = 2*leaves-1
                if task["mode"] == "T0-J":
                    value_fields = [6]
                elif task["mode"] == "T3":
                    value_fields = [3, 1, 1]*6
                else:
                    value_fields = [1]*6
                forest_upper += 400*nodes*sum(_tree.NODE_DTYPE.itemsize+8*v for v in value_fields)

    manifest = json.loads((source / "data_manifest.json").read_text())["files"]
    raw = {s: sum(x["rows"] for x in manifest if x["symbol"] == s) for s in ("IM", "ETF")}
    tabular = sum(raw[s]*d*4 for s, d in (("IM", 92), ("ETF", 146)))
    full_sequences = raw["IM"]*61*12*4 + raw["ETF"]*21*28*4
    anchors = {s: sum(min(1000, r["history_valid"]) for r in rows
                      if r["symbol"] == s and r["day"] <= "2024-12-31") for s in ("IM", "ETF")}
    sampled_sequences = anchors["IM"]*61*12*4 + anchors["ETF"]*21*28*4
    available = shutil.disk_usage(root).free
    return {
        "registry": verify_registry(tasks),
        "source": str(source / "prediction_sample_counts.parquet"),
        "assumptions": [
            "Existing history_valid counts; plan6 feature/label audit still required.",
            "Prediction payload uses float32: tree float64 storage can double it.",
            "No compression assumed; no per-model copy of sample keys or labels.",
            "T3 saves six means, 18 probabilities and 12 amplitudes; T4 saves 18 quantiles.",
            "Forest size is structural upper estimate before class/label filtering, not a measured forecast.",
            "Final 134 groups, boosting models, forest leaf-label distributions and temporary files are additional.",
        ],
        "disk_free_gib": available/GIB,
        "disk_budget_with_20pct_of_available_reserved_gib": available*.8/GIB,
        "raw_rows": raw,
        "training_anchor_upper": anchors,
        "all_days_shared_max_pack_float32_gib": tabular/GIB,
        "all_raw_rows_materialized_sequences_float32_gib": full_sequences/GIB,
        "training_anchor_sequences_once_float32_gib": sampled_sequences/GIB,
        "development_prediction_float32_uncompressed_gib": {k: v/GIB for k, v in prediction.items()},
        "development_predictions_total_float32_gib": sum(prediction.values())/GIB,
        "development_predictions_total_float64_gib": 2*sum(prediction.values())/GIB,
        "development_predictions_neural_float32_tree_float64_gib": sum(native_prediction.values())/GIB,
        "forest_node_arrays_structural_upper_gib": forest_upper/GIB,
        "largest_single_training_matrix_float64_gib": max_matrix/GIB,
        "coverage": [{"symbol": k[0], "fold": k[1], "stage": k[2], **v} for k, v in coverage.items()],
        "training_started": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = estimate(args.root.resolve())
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(encoded)
    print(encoded)
