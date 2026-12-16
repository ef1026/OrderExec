"""Compare frozen smoke identities under a different worker schedule."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import joblib
import numpy as np
import torch

from .plan6_smoke import run_task, tree_outputs
from .plan6_registry import NEURAL
from .plan6_population import prepare_training, StreamingValidation
from .plan6_storage import digest, json_new, verify_partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = [task for task in json.loads((args.source/"registry.json").read_text()) if task["mode"] == "T1"]
    root = Path(tasks[0]["root"])
    for name, expected in json.loads((args.source/"code_manifest.json").read_text()).items():
        if digest(root/name) != expected:
            raise ValueError("source changed since original smoke run")
    args.output.mkdir(parents=True, exist_ok=False)
    original = {(task["symbol"], task["family"]): dict(task) for task in tasks}
    for task in tasks:
        task["output"] = str(args.output)
    json_new(args.output/"registry.json", tasks)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as cpu, ProcessPoolExecutor(max_workers=2, mp_context=context) as gpu:
        futures = [(gpu if task["family"] in NEURAL else cpu).submit(run_task, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps({"finished": result["family"], "symbol": result["symbol"]}), flush=True)
    results = []
    for task in tasks:
        symbol, family = task["symbol"], task["family"]
        source = Path(original[symbol, family]["output"])/symbol/family/"T1"
        actual = args.output/symbol/family/"T1"
        a, b = verify_partition(source), verify_partition(actual)
        if a["identity"] != b["identity"]:
            raise ValueError("parallel probe identity differs")
        sa, sb = source/a["attempt"], actual/b["attempt"]
        if family in NEURAL:
            wa = torch.load(sa/"model.pt", weights_only=True)["state_dict"]
            wb = torch.load(sb/"model.pt", weights_only=True)["state_dict"]
            for name in wa:
                torch.testing.assert_close(wa[name], wb[name], rtol=0, atol=0)
            compared = "all_neural_state_tensors_exact"
        else:
            ma, mb = joblib.load(sa/"models.joblib"), joblib.load(sb/"models.joblib")
            prepared = prepare_training(task["run"], task["schema_hash"], symbol, task["dates"],
                family, "P2", "T1", "W0", horizon=0, smoke=True)
            validation = StreamingValidation(root, task["run"], task["schema_hash"], task["dates"], prepared)
            count = 0
            for batch in validation.batches(1024):
                ya = tree_outputs(ma, family, "T1", batch["x"], prepared.target_scaler)
                yb = tree_outputs(mb, family, "T1", batch["x"], prepared.target_scaler)
                np.testing.assert_array_equal(ya["mean_ticks"], yb["mean_ticks"])
                count += len(batch["x"])
            compared = f"all_{count}_validation_predictions_exact"
        results.append({"symbol": symbol, "family": family, "comparison": compared})
    json_new(args.output/"complete.json", {"passed": True, "original_workers": {"cpu": 4, "gpu": 1},
        "new_workers": {"cpu": 1, "gpu": 2}, "comparisons": results, "source": str(args.source),
        "source_receipt_sha256": digest(args.source/"complete.json")})
    print(json.dumps({"passed": True, "comparisons": len(results)}), flush=True)


if __name__ == "__main__":
    main()
