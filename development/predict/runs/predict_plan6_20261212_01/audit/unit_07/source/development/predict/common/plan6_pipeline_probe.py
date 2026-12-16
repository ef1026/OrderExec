"""Registered two-day engineering integration of fit/refit/frozen inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

from .plan6_registry import registrations, NEURAL
from .plan6_storage import digest, fingerprint, json_new, verify_partition
from .plan6_population import evaluation_scale
from .plan6_train import fit_group
from .plan6_predict import evaluate_group, causal_batches
from .plan6_model_io import FrozenGroup
from .plan6_data import load_day


def run_task(context, task):
    context = {**context, "device": "cuda:0" if task["family"] in NEURAL else "cpu"}
    torch.set_num_threads(2)
    dates = ["2022-07-22", "2022-07-25"]
    scale = evaluation_scale(context["cache_run"], context["schema_hash"], task["symbol"], dates).std.tolist()
    started = time.monotonic()
    selected = fit_group(context, task, "inner_fit", dates, dates, scale)
    refit = fit_group(context, task, "outer_refit", dates, [], scale, selected)
    # These two-day fits reuse engineering dates only; never enter development selection.
    if task["family"] != "ridge" and selected != refit:
        raise ValueError("refit changed inner-selected iteration counts")
    folder = Path(context["output_run"])/"models"/task["task_id"]/"outer_refit"
    group = FrozenGroup(folder, context["device"])
    data = load_day(context["cache_run"], context["schema_hash"], task["symbol"], dates[0], task["pack"])
    _, _, inputs = next(causal_batches(context["root"], data, task["symbol"], dates[0], group.uses_sequence, 128))
    first = group.predict(inputs, context["schema_hash"])
    again = FrozenGroup(folder, context["device"]).predict(inputs, context["schema_hash"])
    for key in first:
        np.testing.assert_array_equal(first[key], again[key])
    for invalid, schema in (({**inputs, "valid_mask": np.ones((128, 6), bool)}, context["schema_hash"]), (inputs, "wrong")):
        try:
            group.predict(invalid, schema)
        except ValueError:
            pass
        else:
            raise AssertionError("future inputs or wrong schema were accepted")
    metric = evaluate_group(context, task, "outer_refit", "engineering_evaluation", dates, scale)
    for name in (selected if len(selected) == 1 else ["h0"]):
        meta = verify_partition(folder/name)
        record = json.loads((folder/name/meta["attempt"]/"parameters_history.json").read_text())
        if task["family"] in NEURAL and record["early_stopping"]:
            raise AssertionError("outer neural fit performed early stopping")
    result = {"task_id": task["task_id"], "family": task["family"], "mode": task["mode"], "symbol": task["symbol"],
              "seconds": time.monotonic()-started, "worker_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              "metric_days": metric["days"], "reload_exact": True, "future_input_rejected": True}
    json_new(Path(context["output_run"])/f"result_{task['task_id']}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    code = {str(p.relative_to(args.root)): digest(p) for pattern in ("common/plan6_*.py", "method/*/plan6_*.py")
            for p in (args.root/"development/predict").glob(pattern)}
    for name in code:
        target = args.output/"source"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.root/name, target)
    schema_hash = json.loads((args.cache_run/"audit/cache_development_01.json").read_text())["schema_hash"]
    context = {"root": str(args.root), "cache_run": str(args.cache_run), "output_run": str(args.output),
               "schema_hash": schema_hash, "code_hash": fingerprint(code),
               "environment_hash": digest(args.cache_run/"audit/environment_01.json"),
               "data_hash": digest(args.cache_run/"audit/data_01/complete.json"), "smoke": True,
               "prediction_batch_size": 1024}
    modes = {"lightgbm": "T1", "catboost": "T2", "xgboost": "T3", "extra_trees": "T4", "random_forest": "T0-J",
             "mlp": "T1", "residual_mlp": "T0-J", "tcn": "T3", "gru": "T4", "lstm": "T0-I", "transformer": "T2", "ridge": "T1"}
    tasks = [t for t in registrations() if t["family"] in modes and t["mode"] == modes[t["family"]]
             and t["symbol"] == "IM" and t["pack"] == "P2" and t["window"] == "W0"
             and t["config"] == "A" and t["seed"] == 0 and t["fold"] == 1]
    assert len(tasks) == 12
    json_new(args.output/"context.json", context)
    json_new(args.output/"code_manifest.json", code)
    json_new(args.output/"registry.json", tasks)
    results, failures = [], []
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=spawn) as cpu, ProcessPoolExecutor(1, mp_context=spawn) as gpu:
        futures = {(gpu if task["family"] in NEURAL else cpu).submit(run_task, context, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps(result), flush=True)
            except Exception as error:
                import traceback
                failure = {"task_id": task["task_id"], "family": task["family"], "error": repr(error), "traceback": traceback.format_exc()}
                failures.append(failure)
                print(json.dumps(failure), flush=True)
    receipt = {"passed": len(results) == len(tasks) and not failures, "completed": len(results), "total": len(tasks), "failures": failures}
    json_new(args.output/("complete.json" if receipt["passed"] else "failed.json"), receipt)
    print(json.dumps(receipt), flush=True)
    raise SystemExit(not receipt["passed"])


if __name__ == "__main__":
    main()
