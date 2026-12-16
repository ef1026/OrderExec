"""Final, same-population comparisons; consumes frozen results without fitting."""
import json
from pathlib import Path

import numpy as np

from .plan6_metrics import (aggregate_mean, bootstrap_indices, comparison_statistics,
                           paired_bootstrap, holm, nullable)
from .plan6_registry import FAMILIES
from .plan6_storage import PartitionWriter, digest, fingerprint, json_new, verify_partition


def require_paired(model_days, baseline_days):
    dates = [day["day"] for day in baseline_days]
    if not dates or dates != sorted(set(dates)):
        raise ValueError("baseline dates must be complete, unique and ordered")
    if [day["day"] for day in model_days] != dates:
        raise ValueError("model and baseline dates differ; inner joins are prohibited")
    for model, baseline in zip(model_days, baseline_days, strict=True):
        if model["key_hash"] != baseline["key_hash"] or model["ready_count"] != baseline["ready_count"]:
            raise ValueError("model and baseline sample keys or ready coverage differ")
        if model["zero"] != baseline["zero"]:
            raise ValueError("model and baseline labels or evaluation populations differ")
        if model["mean"]["count"] != baseline["mean"]["count"] or model["count"] != baseline["count"]:
            raise ValueError("model and baseline valid counts differ")


def seed_summary(values):
    """Undefined seed metrics remain undefined, rather than dropping a seed."""
    values = np.asarray(values, dtype=float)
    return {"mean": nullable(values.mean(0)),
            "sample_std": nullable(values.std(0, ddof=1)) if len(values) > 1 else None,
            "seed_count": len(values), "undefined_seeds": (~np.isfinite(values)).sum(0).tolist()}


def compare_family(seed_days, ridge_days, scale, daily_indices, block_indices):
    if len(seed_days) != 3:
        raise ValueError("a final family comparison requires all three seeds")
    for days in seed_days:
        require_paired(days, ridge_days)
    scale = np.asarray(scale, float)
    counts = np.asarray([day["count"] for day in ridge_days])
    model_sse = np.stack([[day["mean"]["sse"] for day in days] for days in seed_days], axis=1)
    summaries = [aggregate_mean([day["mean"] for day in days], scale) for days in seed_days]
    result = {"per_seed_metrics": summaries,
              "seed_metrics": {key: seed_summary([s[key] for s in summaries])
                               for key in ("mse", "rmse", "mae", "S", "pearson_ic", "mean_bias", "nonzero_direction_accuracy")},
              "baselines": {}, "predictions_ensembled": False}
    for name, field in (("P2_ridge", "mean"), ("zero", "zero")):
        baseline = np.asarray([day[field]["sse"] for day in ridge_days])
        baseline_summary = aggregate_mean([day[field] for day in ridge_days], scale)
        per_seed = []
        for seed in range(3):
            per_seed.append({"seed": seed,
                "daily": paired_bootstrap(model_sse[:, seed], baseline, counts, counts, scale, daily_indices),
                "block_5": paired_bootstrap(model_sse[:, seed], baseline, counts, counts, scale, block_indices)})
        point = [comparison_statistics(model_sse[:, seed].sum(0), baseline.sum(0), counts.sum(0), scale) for seed in range(3)]
        result["baselines"][name] = {"metrics": baseline_summary, "per_seed": per_seed,
            "seed_comparisons": {key: seed_summary([p[key] for p in point]) for key in point[0]},
            "family_daily": paired_bootstrap(model_sse, baseline, counts, counts, scale, daily_indices),
            "family_block_5": paired_bootstrap(model_sse, baseline, counts, counts, scale, block_indices)}
    return result


def read_metrics(run, task, split):
    folder = run/"metrics"/task["task_id"]/split
    meta = verify_partition(folder)
    identity = meta["identity"]
    if identity["task_id"] != task["task_id"] or identity["split"] != split:
        raise ValueError("comparison metric task or period mismatch")
    days = json.loads((folder/meta["attempt"]/"days.json").read_text())
    if [day["day"] for day in days] != identity["dates"]:
        raise ValueError("comparison day coverage differs from frozen metric manifest")
    return days, {**identity, "summary": meta["summary"]}, digest(folder/"complete.json")


def comparison_rows(symbol, split, family, tasks, reference, sample_id, result):
    horizons = [1, 2, 4, 8, 16, 32] if symbol == "IM" else [3, 6, 12, 24, 48, 96]
    rows, scores = [], []
    for seed, task in enumerate(tasks):
        metric = result["per_seed_metrics"][seed]
        for baseline_id, comparison in result["baselines"].items():
            baseline = comparison["metrics"]
            intervals = comparison["per_seed"][seed]["daily"]["intervals"]
            common = {"symbol": symbol, "split": split, "family": family, "task_id": task["task_id"],
                      "seed": seed, "sample_set_id": sample_id, "baseline_id": baseline_id,
                      "baseline_task_id": reference["task_id"] if baseline_id == "P2_ridge" else None}
            for h, seconds in enumerate(horizons):
                row = {**common, "horizon_seconds": seconds, "n": metric["count"][h],
                       "mse": metric["mse"][h], "rmse": metric["rmse"][h], "mae": metric["mae"][h],
                       "baseline_mse": baseline["mse"][h], "baseline_rmse": baseline["rmse"][h], "baseline_mae": baseline["mae"][h]}
                for field, name in (("delta_mse", "delta_mse"), ("mse_improvement_percent", "mse_improvement_pct")):
                    for src, suffix in (("observed", ""), ("lower", "_lower_95"), ("upper", "_upper_95"), ("undefined_draws", "_undefined_draws")):
                        row[name+suffix] = intervals[field][src][h]
                row["undefined_relative_reason"] = "zero_baseline_mse_or_invalid_resample" if row["mse_improvement_pct_lower_95"] is None else None
                rows.append(row)
            score = {**common, "S_model": metric["S"], "S_baseline": baseline["S"]}
            for field, name in (("delta_S", "delta_S"), ("S_improvement_percent", "S_improvement_pct"),
                                ("mean_horizon_mse_improvement_percent", "mean_horizon_mse_improvement_pct")):
                for src, suffix in (("observed", ""), ("lower", "_lower_95"), ("upper", "_upper_95"), ("undefined_draws", "_undefined_draws")):
                    score[name+suffix] = intervals[field][src]
            scores.append(score)
    return rows, scores


def analyze_final(run):
    """All 134 receipts are verified before reading any family result for reporting."""
    from .plan6_final import final_entries, PERIODS
    from ..run_plan6 import validate_completed, verify_static, verify_code, verify_environment
    run = Path(run)
    verify_static(run)
    verify_environment(run/"environment.json")
    context = json.loads((run/"context.json").read_text())
    if verify_code(run) != context["code_hash"]:
        raise ValueError("comparison source changed")
    entries = final_entries(run)
    tasks = [entry["task"] for entry in entries]
    if not all(validate_completed(run, context, task) for task in tasks):
        raise ValueError("final comparisons require all 134 completed tasks")
    sources = {task["task_id"]: digest(run/"completed"/f"{task['task_id']}.json") for task in tasks}
    identity = {"selection_lock_sha256": digest(run/"selection.lock.json"), "code_hash": context["code_hash"],
                "completed_receipts": sources, "bootstrap_draws": 2000, "seed": 0, "block": 5}
    folder = run/"metrics/final_comparison"
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    with PartitionWriter(folder, identity) as writer:
        tests, all_rows, all_scores, ancillary = [], [], [], []
        for symbol in ("IM", "ETF"):
            reference = next(t for t in tasks if t["symbol"] == symbol and t["purpose"] == "reference")
            for split in PERIODS:
                baseline_days, base_meta, baseline_hash = read_metrics(run, reference, split)
                scale = base_meta["evaluation_scale"]
                indices = bootstrap_indices(len(baseline_days))
                blocks = bootstrap_indices(len(baseline_days), block=5)
                sample_id = fingerprint({"symbol": symbol, "split": split,
                    "days": [{key: d[key] for key in ("day", "key_hash", "count", "ready_count")} for d in baseline_days]})
                writer.npz(f"resamples_{symbol}_{split}.npz", {"daily": indices, "block_5": blocks})
                for family in FAMILIES:
                    chosen = sorted([t for t in tasks if t["symbol"] == symbol and t["family"] == family and t["purpose"] == "mean"], key=lambda t: t["seed"])
                    if [t["seed"] for t in chosen] != [0, 1, 2]:
                        raise ValueError("missing or duplicate final seeds")
                    data = [read_metrics(run, t, split) for t in chosen]
                    if any(meta["evaluation_scale"] != scale for _, meta, _ in data):
                        raise ValueError("model and baseline evaluation scales differ")
                    result = compare_family([d for d, _, _ in data], baseline_days, scale, indices, blocks)
                    result.update(symbol=symbol, split=split, family=family, sample_set_id=sample_id,
                        model_metric_sha256={t["task_id"]: item[2] for t, item in zip(chosen, data)},
                        baseline_metric_sha256=baseline_hash, evaluation_scale=scale)
                    name = f"{symbol}_{split}_{family}.json"
                    json_new(writer.path/name, result)
                    primary = result["baselines"]["P2_ridge"]["family_daily"]
                    tests.append({"symbol": symbol, "split": split, "family": family, "result_file": name,
                                  "p_raw": primary["one_sided_centered_p"], "improvement_S": primary["improvement_S"]})
                    rows, scores = comparison_rows(symbol, split, family, chosen, reference, sample_id, result)
                    all_rows.extend(rows)
                    all_scores.extend(scores)
                for task in tasks:
                    if task["symbol"] != symbol:
                        continue
                    days, meta, source = read_metrics(run, task, split)
                    if meta["evaluation_scale"] != scale:
                        raise ValueError("ancillary evaluation scale differs")
                    # Quantile tasks have no conditional-mean field, but must still
                    # cover the identical days, keys and future-label populations.
                    proxy = [{**day, "mean": day["zero"]} for day in days]
                    require_paired(proxy, baseline_days)
                    ancillary.append({"task": task, "split": split, "metric_sha256": source,
                        "summary": meta["summary"], "sample_set_id": sample_id})
        adjusted = holm([test["p_raw"] for test in tests])
        for test, p, reject in zip(tests, adjusted["adjusted_p"], adjusted["reject_005"], strict=True):
            test.update(p_holm=p, reject_005=reject)
        json_new(writer.path/"primary_tests_44.json", {"tests": tests, "holm": adjusted,
            "intervals_are_pointwise_not_simultaneous": True, "historically_exposed_periods": True})
        json_new(writer.path/"horizon_comparisons.json", all_rows)
        json_new(writer.path/"score_comparisons.json", all_scores)
        json_new(writer.path/"all_final_summaries.json", ancillary)
        return writer.commit({"primary_tests": len(tests), "horizon_rows": len(all_rows), "score_rows": len(all_scores),
                              "final_tasks": len(tasks), "delivery_complete": False})
