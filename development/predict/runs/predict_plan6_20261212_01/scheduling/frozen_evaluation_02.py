"""Re-evaluate immutable engineering models with the unit_05 implementation."""
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
SOURCE = RUN / "audit/unit_05/source"
sys.path.insert(0, str(SOURCE))
from development.predict.common.plan6_predict import evaluate_group
from development.predict.common.plan6_storage import digest, fingerprint, json_new, verify_partition


def evaluate(task, context, scale):
    torch.set_num_threads(2)
    context = {**context, "device": "cpu" if task["family"] == "extra_trees" else "cuda:0"}
    result = evaluate_group(context, task, "outer_refit", "engineering_evaluation", ["2022-07-22", "2022-07-25"], scale)
    for day in ("2022-07-22", "2022-07-25"):
        parts = []
        for parent in (RUN/"audit/pipeline_probe_01", Path(context["output_run"])):
            folder = parent/"predictions"/task["task_id"]/"engineering_evaluation/IM"/day
            meta = verify_partition(folder)
            parts.append(folder/meta["attempt"]/"outputs.npz")
        with np.load(parts[0], allow_pickle=False) as old, np.load(parts[1], allow_pickle=False) as new:
            assert set(old.files) == set(new.files)
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])
    field = "quantile" if task["mode"] == "T4" else "probability" if task["mode"] == "T3" else "day_equal_mean"
    assert field in result["summary"]
    return {"task_id": task["task_id"], "family": task["family"], "mode": task["mode"], "new_summary_field": field,
            "all_output_arrays_exact": True, "metric_manifest_sha256": digest(Path(context["output_run"])/"metrics"/task["task_id"]/"engineering_evaluation/complete.json")}


def main():
    output = RUN/"audit/frozen_evaluation_02"
    output.mkdir(exist_ok=False)
    (output/"models").mkdir()
    old = RUN/"audit/pipeline_probe_01"
    tasks = [t for t in json.loads((old/"registry.json").read_text()) if t["family"] in ("mlp", "tcn", "extra_trees")]
    assert len(tasks) == 3
    manifest = json.loads((RUN/"audit/unit_05/code_manifest.json").read_text())
    for name, expected in manifest.items():
        assert digest(SOURCE/name) == expected
    context = {**json.loads((old/"context.json").read_text()), "output_run": str(output), "code_hash": fingerprint(manifest)}
    for task in tasks:
        (output/"models"/task["task_id"]).symlink_to(old/"models"/task["task_id"], target_is_directory=True)
    json_new(output/"context.json", context)
    json_new(output/"purpose.json", {"formal_coverage_credit": False, "new_training": False, "source_snapshot": str(SOURCE),
                                    "old_models_read_only": True, "dates": ["2022-07-22", "2022-07-25"]})
    spawn = multiprocessing.get_context("spawn")
    results=[]
    with ProcessPoolExecutor(1, mp_context=spawn) as gpu, ProcessPoolExecutor(1, mp_context=spawn) as cpu:
        futures=[]
        for task in tasks:
            meta = verify_partition(old/"metrics"/task["task_id"]/"engineering_evaluation")
            futures.append((cpu if task["family"] == "extra_trees" else gpu).submit(evaluate, task, context, meta["identity"]["evaluation_scale"]))
        for future in as_completed(futures):
            result=future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    json_new(output/"complete.json", {"passed": len(results)==3, "results": results})


if __name__ == "__main__":
    main()
