"""Measure fixed-400-tree artifacts on actual fold-3 refit populations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import shutil
import time

from .plan6_registry import registrations, FOLDS
from .plan6_storage import digest, fingerprint, json_new
from .plan6_train import fit_member


def measure(context, task, horizon, dates):
    started = time.monotonic()
    # Forest tree counts are fixed in the plan and require no validation selection.
    meta = fit_member(context, task, "outer_refit", horizon, dates, [], [1.]*6,
                      {"regression": {"rounds": 400, "actual_fits": 1}})
    folder = Path(context["output_run"])/"models"/task["task_id"]/"outer_refit"/f"h{horizon}"
    output = {"task_id": task["task_id"], "symbol": task["symbol"], "family": task["family"],
              "config": task["config"], "mode": task["mode"], "horizon_index": horizon,
              "training_days": len(dates), "fit_rows": meta["fit_rows"], "complexity": meta["complexity"],
              "model_bytes": meta["files"]["models.joblib"]["bytes"], "artifact_bytes": sum(v["bytes"] for v in meta["files"].values()),
              "seconds": time.monotonic()-started, "peak_worker_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              "used_for_model_selection": False, "model_manifest_sha256": digest(folder/"complete.json")}
    json_new(Path(context["output_run"])/f"measurement_{task['task_id']}_h{horizon}.json", output)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if shutil.disk_usage(args.root).free < 10*1024**3+32*1024**3:
        raise OSError("capacity measurements require a 32 GiB write reservation above the 10 GiB floor")
    args.output.mkdir(parents=True, exist_ok=False)
    code = {str(p.relative_to(args.root)): digest(p) for pattern in ("common/plan6_*.py", "method/*/plan6_*.py")
            for p in (args.root/"development/predict").glob(pattern)}
    for name in code:
        target = args.output/"source"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.root/name, target)
    receipt = json.loads((args.cache_run/"audit/cache_development_01.json").read_text())
    context = {"root": str(args.root), "cache_run": str(args.cache_run), "output_run": str(args.output),
               "schema_hash": receipt["schema_hash"], "code_hash": fingerprint(code), "device": "cpu",
               "environment_hash": digest(args.cache_run/"audit/environment_01.json"),
               "data_hash": digest(args.cache_run/"audit/data_01/complete.json"), "smoke": False}
    tasks = [t for t in registrations() if t["fold"] == 3 and t["seed"] == 0 and t["pack"] == "P2" and t["window"] == "W0"
             and ((t["family"] == "random_forest" and t["mode"] == "T1" and t["config"] == "C")
                  or (t["family"] == "extra_trees" and t["mode"] == "T4" and t["config"] == "A"))]
    assert len(tasks) == 4
    start, end = FOLDS[3]["outer_refit"]
    dates = {symbol: sorted(p["day"] for p in receipt["partitions"] if p["symbol"] == symbol and start <= p["day"] <= end)
             for symbol in ("IM", "ETF")}
    json_new(args.output/"context.json", context)
    json_new(args.output/"code_manifest.json", code)
    json_new(args.output/"registered_tasks.json", tasks)
    json_new(args.output/"purpose.json", {"purpose": "capacity_only", "forest_tree_count": 400,
             "uses_validation_or_final_period_scores": False, "write_reservation_bytes": 32*1024**3,
             "formal_registry_coverage_credit": False, "horizon_indices": [0, 5]})
    results, failures = [], []
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(measure, context, task, h, dates[task["symbol"]]): (task["task_id"], h) for task in tasks for h in (0, 5)}
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                print(json.dumps(result), flush=True)
            except Exception as error:
                import traceback
                failure = {"task": futures[future], "error": repr(error), "traceback": traceback.format_exc()}
                failures.append(failure)
                print(json.dumps(failure), flush=True)
    output = {"passed": len(results) == 8 and not failures, "measurements": results, "failures": failures}
    json_new(args.output/("complete.json" if output["passed"] else "failed.json"), output)
    raise SystemExit(not output["passed"])


if __name__ == "__main__":
    main()
