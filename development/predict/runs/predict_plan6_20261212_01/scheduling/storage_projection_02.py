"""Resource-only ledger using audited coverage, fixed registry and measured forests."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[3]
sys.path.insert(0, str(ROOT))
from development.predict.common.plan6_registry import registrations, FOLDS, FAMILIES, NEURAL, dimensions
from development.predict.common.plan6_neural import build
from development.predict.common.plan6_storage import digest, json_new

GIB = 1024**3
rows = [json.loads(line) for line in (RUN/"audit/data_01/days.jsonl").read_text().splitlines()]
measurement_path = RUN/"audit/capacity_fit_01/complete.json"
measurements = json.loads(measurement_path.read_text())
assert measurements["passed"] and len(measurements["measurements"]) == 8
measured = measurements["measurements"]
nodes_per_row = max(m["complexity"]["tree_nodes"]/m["fit_rows"] for m in measured)
regression_bytes_per_node = max(m["model_bytes"]/m["complexity"]["tree_nodes"] for m in measured if m["mode"] == "T1")
quantile_bytes_per_row = max(m["model_bytes"]/m["fit_rows"] for m in measured if m["mode"] == "T4")


def ready(symbol, interval):
    return sum(s["ready"] for r in rows if r["symbol"] == symbol and interval[0] <= r["day"] <= interval[1] for s in r["sessions"])


def output_bytes_per_row(family, mode):
    # Inverse scaling stores float64 means/amplitudes/quantiles. NN probabilities
    # retain float32. Both raw and reordered quantile arrays are persisted.
    return 288 if mode == "T4" else (216 if family in NEURAL else 288) if mode == "T3" else 48


def population(task, interval):
    selected = [r for r in rows if r["symbol"] == task["symbol"] and interval[0] <= r["day"] <= interval[1]]
    if task["window"] in ("W1", "W2"):
        selected = selected[-(126 if task["window"] == "W1" else 252):]
    if task["mode"] in ("T0-I", "T0-J"):
        return [sum(s["anchor_complete_labels"] for r in selected for s in r["sessions"])]*6
    return [sum(s["anchor_per_horizon"][h] for r in selected for s in r["sessions"]) for h in range(6)]


@lru_cache(None)
def neural_member_bytes(family, d, c, output, config):
    model = build(family, d, c, output, config)
    return sum(v.numel()*v.element_size() for v in model.state_dict().values())+16384


def projected_model_bytes(task, interval):
    family, mode, config = (task[k] for k in ("family", "mode", "config"))
    joint = mode in ("T0-J", "T2")
    if family in NEURAL:
        output = 6 if joint else 5 if mode == "T3" else 3 if mode == "T4" else 1
        return neural_member_bytes(family, dimensions(task["symbol"], task["pack"]), 12 if task["symbol"] == "IM" else 28, output, config)*(1 if joint else 6)
    if family == "ridge":
        return 6*(8*(dimensions(task["symbol"], task["pack"])+1)+16384)
    counts = population(task, interval)
    if family in ("extra_trees", "random_forest"):
        if mode == "T4":
            return sum(counts)*quantile_bytes_per_row
        depth, minimum = {"A": (12, 200), "B": (8, 500), "C": (16, 200), "D": (12, 500)}[config]
        def nodes(n):
            return min(nodes_per_row*n, 400*(2*min(2**depth, max(1, n//minimum))-1))
        size = nodes(counts[0])*112/72 if joint else sum(nodes(n) for n in counts)*(232/72 if mode == "T3" else 1)
        return size*regression_bytes_per_node
    leaves = ({"A": 15, "B": 7, "C": 31, "D": 15}[config] if family == "lightgbm"
              else 2**{"A": 4, "B": 3, "C": 6, "D": 4}[config])
    branches = 6 if joint else 5 if mode == "T3" else 3 if mode == "T4" else 1
    # This is a planning allowance, NOT a serialization-size theorem: 96 B/node,
    # every boosting fit at the 2000-round cap, with all three classes present.
    return 2000*(2*leaves-1)*96*branches*(1 if joint else 6)+16384


def main():
    tasks = registrations()
    development_predictions, development_models = defaultdict(float), defaultdict(float)
    for task in tasks:
        development_predictions[task["family"]] += ready(task["symbol"], FOLDS[task["fold"]]["outer_eval"])*output_bytes_per_row(task["family"], task["mode"])
        for stage in ("inner_train", "outer_refit"):
            development_models[task["family"]] += projected_model_bytes(task, FOLDS[task["fold"]][stage])
    final_predictions, final_models = defaultdict(float), defaultdict(float)
    for symbol in ("IM", "ETF"):
        n = ready(symbol, ("2025-01-01", "2026-11-30"))
        for family in (*FAMILIES, "ridge"):
            variants = [("T1", "A", "P2", 1)] if family == "ridge" else [("T3", "C", "P4", 3), ("T4", "A", "P2", 3)]
            for mode, config, pack, seeds in variants:
                task = {"symbol": symbol, "family": family, "mode": mode, "config": config, "pack": pack, "window": "W0"}
                final_predictions[family] += seeds*n*output_bytes_per_row(family, mode)
                final_models[family] += seeds*projected_model_bytes(task, ("2022-07-22", "2024-12-31"))
    components = {"development_predictions_uncompressed": dict(development_predictions),
                  "final_predictions_uncompressed_max_route": dict(final_predictions),
                  "development_models_projection": dict(development_models), "final_models_projection_max_route": dict(final_models)}
    totals = {name: sum(values.values()) for name, values in components.items()}
    allowances = {"final_shared_cache_and_combination_probes": 32*GIB, "metadata_statistics_reports_and_failed_attempts": 24*GIB,
                  "concurrent_temporary_write_allowance": 16*GIB}
    nominal = sum(totals.values())+sum(allowances.values())
    forest = sum(v for key, values in components.items() if "models" in key for family, v in values.items() if family in ("extra_trees", "random_forest"))
    conservative = nominal+.5*forest
    record = {"capacity_measurement_sha256": digest(measurement_path), "audit_days_sha256": digest(RUN/"audit/data_01/days.jsonl"),
              "development_groups": 4299, "final_groups_max": 134, "components_bytes": components,
              "totals_gib": {k: v/GIB for k, v in totals.items()}, "additional_allowances_bytes": allowances,
              "forest_fit_ratios": {"nodes_per_fit_row": nodes_per_row, "regression_bytes_per_node": regression_bytes_per_node,
                                   "T4_model_bytes_per_fit_row": quantile_bytes_per_row},
              "nominal_total_gib": nominal/GIB, "nominal_plus_20pct_gib": nominal*1.2/GIB,
              "forest_plus_50pct_total_gib": conservative/GIB, "forest_plus_50pct_and_20pct_margin_gib": conservative*1.2/GIB,
              "prediction_compression_credit": 0, "usable_archive_capacity_admitted_bytes": 0, "formal_admission_passed": False,
              "limitations": ["Forest bytes/row extrapolation is measured, not a hard upper bound; RF leaf distributions were not measured directly.",
                  "Boosting allowance assumes 96 compressed bytes/node at 2000 rounds; it is not a measured file-size bound.",
                  "Neural weights use actual architectures plus 16 KiB/member serialization overhead; metadata has a separate allowance.",
                  "Final route uses all T3/C/P4 mean models as a storage scenario, not a selected scientific configuration.",
                  "Final-period labels and performance were not read; only causal ready counts determine output bytes.",
                  "Existing cache/engineering artifacts are already on disk, so compare new demand to current free capacity.",
                  "Shared filesystem free space changes; actual writing and headroom must be monitored throughout execution."]}
    json_new(RUN/"audit/storage_projection_02.json", record)
    print(json.dumps({k: record[k] for k in ("totals_gib", "nominal_plus_20pct_gib", "forest_plus_50pct_and_20pct_margin_gib", "formal_admission_passed")}, indent=2))


if __name__ == "__main__":
    main()
