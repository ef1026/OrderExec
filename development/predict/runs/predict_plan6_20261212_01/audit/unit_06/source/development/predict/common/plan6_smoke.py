"""Parallel plan6 engineering smoke: two fixed early days, no model selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import time

import joblib
import numpy as np
import torch

from .plan6_registry import FAMILIES, NEURAL, JOINT, MASKED, dimensions
from .plan6_population import prepare_training, StreamingValidation
from .plan6_fit_neural import fit_neural, on_device
from .plan6_neural import build, direction_outputs, ordered_quantiles
from .plan6_trees import fit_branch, predict_branch, FORESTS
from .plan6_storage import PartitionWriter, verify_partition, json_new, digest, fingerprint
from ..method.extra_trees.plan6_quantiles import LeafDistribution


def tree_smoke(family, mode, prepared, validation):
    train = prepared.arrays
    valid = list(validation.batches(65536))
    vx = np.concatenate([v["x"] for v in valid])
    vy = np.concatenate([v["y"] for v in valid])
    vw = np.ones(len(vx))
    x, y, w = train["x"], train["y"], train["weight"]
    if y.shape[1] == 1:
        y, vy = y[:, 0], vy[:, 0]
    models, histories = {}, {}

    def fit(name, objective, tx=x, ty=y, tw=w, ex=vx, ey=vy, ew=vw, **kwargs):
        model, info = fit_branch(family, "A", 0, objective, tx, ty, tw,
                                 (ex, ey, ew), rounds=20, **kwargs)
        models[name], histories[name] = model, info
        return model

    if mode == "T3":
        classes, vclasses = np.sign(y).astype(int)+1, np.sign(vy).astype(int)+1
        present = np.unique(classes)
        models["present_classes"] = present
        if len(present) > 1:
            known = np.isin(vclasses, present)
            if not known.any():
                raise ValueError("no observed validation class for smoke classifier")
            fit("classifier", "classification", ty=np.searchsorted(present, classes),
                ex=vx[known], ey=np.searchsorted(present, vclasses[known]), ew=vw[known], classes=len(present))
        else:
            histories["classifier"] = {"constant_class": int(present[0]), "actual_fits": 0}
        for name, category in (("up", 2), ("down", 0)):
            tr, va = classes == category, vclasses == category
            if tr.any():
                if not va.any():
                    raise ValueError("no validation amplitude population in smoke")
                fit(name, "regression", tx=x[tr], ty=abs(y[tr]), tw=w[tr]/w[tr].mean(),
                    ex=vx[va], ey=abs(vy[va]), ew=vw[va])
            else:
                histories[name] = {"constant_amplitude": 0., "actual_fits": 0}
    elif mode == "T4" and family in FORESTS:
        model = fit("regression", "regression")
        models["leaf_distribution"] = LeafDistribution.fit(model, x, y, w)
        histories["leaf_distribution"] = models["leaf_distribution"].audit
    elif mode == "T4":
        for q in (.1, .5, .9):
            fit(str(q), "quantile", quantile=q)
    else:
        fit("regression", {"T0-J": "joint", "T2": "masked"}.get(mode, "regression"))
    return models, histories, vx[:128]


def tree_outputs(models, family, mode, x, target):
    if mode == "T3":
        present = models["present_classes"]
        probability = np.zeros((len(x), 3))
        probability[:, present] = (predict_branch(models["classifier"], family, x, True)
                                    if "classifier" in models else np.ones((len(x), 1)))
        amplitude = np.column_stack([np.maximum(0, predict_branch(models[name], family, x))
                                     if name in models else np.zeros(len(x)) for name in ("up", "down")])*target.std[0]
        mean = probability[:, 2]*amplitude[:, 0]-probability[:, 0]*amplitude[:, 1]
        return {"mean_ticks": mean[:, None], "probabilities": probability, "amplitude_ticks": amplitude}
    if mode == "T4":
        q = models["leaf_distribution"].predict(models["regression"], x) if family in FORESTS else np.column_stack([
            predict_branch(models[str(tau)], family, x) for tau in (.1, .5, .9)])
        q = target.inverse(q)
        return {"raw_quantile_ticks": q, "quantile_ticks": np.sort(q, axis=1)}
    mean = predict_branch(models["regression"], family, x)
    if mean.ndim == 1:
        mean = mean[:, None]
    return {"mean_ticks": target.inverse(mean)}


def neural_outputs(model, batch, mode, prepared, objective, device):
    b = on_device(batch, device)
    model.eval()
    with torch.no_grad():
        raw = model(b["x"], b["sequence"])
        if mode == "T3":
            mean, probability, amplitude = direction_outputs(raw, objective.present.to(device))
            return {"mean_ticks": mean.cpu().numpy()[:, None]*prepared.target_scaler.std,
                    "probabilities": probability.cpu().numpy(),
                    "amplitude_ticks": amplitude.cpu().numpy()*prepared.target_scaler.std}
        if mode == "T4":
            q = prepared.target_scaler.inverse(ordered_quantiles(raw).cpu().numpy())
            return {"raw_quantile_ticks": q, "quantile_ticks": q.copy()}
        return {"mean_ticks": prepared.target_scaler.inverse(raw.cpu().numpy())}


def run_task(task):
    torch.set_num_threads(2)
    family, mode, symbol = task["family"], task["mode"], task["symbol"]
    folder = Path(task["output"])/symbol/family/mode
    identity = {key: task[key] for key in ("family", "mode", "symbol", "schema_hash", "code_hash", "dates", "device")}
    identity.update(config="A", seed=0, stage="smoke", maximum_epochs=2, maximum_trees_or_rounds=20)
    if (folder/"complete.json").exists():
        verify_partition(folder, identity)
        return {"symbol": symbol, "family": family, "mode": mode, "reused": True}
    started = time.monotonic()
    with PartitionWriter(folder, identity) as writer:
        horizon = None if mode in ("T0-J", "T2") else 0
        prepared = prepare_training(task["run"], task["schema_hash"], symbol, task["dates"],
            family, "P2", mode, "W0", horizon=horizon, smoke=True)
        validation = StreamingValidation(task["root"], task["run"], task["schema_hash"], task["dates"], prepared)
        json_new(writer.path/"preprocessing.json", prepared.record())
        if family in NEURAL:
            outputs = 6 if horizon is None else 5 if mode == "T3" else 3 if mode == "T4" else 1
            population = prepared.population()
            model, info = fit_neural(family, "A", 0, mode, population, validation,
                dimensions(symbol, "P2"), 12 if symbol == "IM" else 28, outputs,
                device=task["device"], epochs=2)
            batch = next(validation.batches(128))
            expected = neural_outputs(model, batch, mode, prepared, population.objective(mode), task["device"])
            checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                          "family": family, "d": dimensions(symbol, "P2"), "c": 12 if symbol == "IM" else 28,
                          "o": outputs, "config": "A"}
            torch.save(checkpoint, writer.path/"model.pt")
            loaded = torch.load(writer.path/"model.pt", weights_only=True)
            restored = build(loaded["family"], loaded["d"], loaded["c"], loaded["o"], loaded["config"]).to(task["device"])
            restored.load_state_dict(loaded["state_dict"])
            actual = neural_outputs(restored, batch, mode, prepared, population.objective(mode), task["device"])
        else:
            models, info, vx = tree_smoke(family, mode, prepared, validation)
            expected = tree_outputs(models, family, mode, vx, prepared.target_scaler)
            joblib.dump(models, writer.path/"models.joblib", compress=3)
            restored = joblib.load(writer.path/"models.joblib")
            actual = tree_outputs(restored, family, mode, vx, prepared.target_scaler)
        for key, values in expected.items():
            if not np.isfinite(values).all():
                raise ValueError("nonfinite smoke predictions")
            np.testing.assert_array_equal(values, actual[key])
        writer.npz("probe_predictions.npz", expected)
        json_new(writer.path/"parameters_history.json", info)
        summary = {"passed": True, "symbol": symbol, "family": family, "mode": mode,
                   "training_rows": len(prepared.arrays["x"]), "seconds": time.monotonic()-started,
                   "worker_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   "validation_reuses_training_dates": True, "used_for_selection": False,
                   "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        writer.commit(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cache-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    schema_hash = json.loads(args.cache_receipt.read_text())["schema_hash"]
    dates = ["2022-07-22", "2022-07-25"]
    code = list((args.root/"development/predict/common").glob("plan6*.py"))+list((args.root/"development/predict/method").glob("*/plan6*.py"))
    code_manifest = {str(p.relative_to(args.root)): digest(p) for p in code}
    code_hash = fingerprint(code_manifest)
    tasks = []
    for symbol in ("IM", "ETF"):
        for family in FAMILIES:
            modes = ["T0-I", "T1", "T3", "T4"]+(["T0-J"] if family in JOINT else [])+(["T2"] if family in MASKED else [])
            for mode in modes:
                tasks.append({"root": str(args.root), "run": str(args.run), "output": str(args.output),
                              "schema_hash": schema_hash, "code_hash": code_hash, "dates": dates,
                              "family": family, "mode": mode, "symbol": symbol,
                              "device": args.device if family in NEURAL else "cpu"})
    if not (args.output/"registry.json").exists():
        json_new(args.output/"registry.json", tasks)
        json_new(args.output/"code_manifest.json", code_manifest)
        for path in code:
            target = args.output/"source"/path.relative_to(args.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        shutil.copy2(args.run/"plan6_snapshot.md", args.output/"plan6_snapshot.md")
        shutil.copy2(args.run/"scheduling/resource_policy.json", args.output/"resource_policy.json")
    elif json.loads((args.output/"registry.json").read_text()) != tasks:
        raise ValueError("smoke registry changed; use a new output directory")
    context = multiprocessing.get_context("spawn")
    failures, results = [], []
    with ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=context) as cpu, ProcessPoolExecutor(max_workers=1, mp_context=context) as gpu:
        futures = {(gpu if task["family"] in NEURAL else cpu).submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps({"done": len(results), "total": len(tasks), **result}), flush=True)
            except Exception as error:
                item = {"symbol": task["symbol"], "family": task["family"], "mode": task["mode"], "error": repr(error)}
                failures.append(item)
                print(json.dumps({"failed": item}), flush=True)
    receipt = {"passed": not failures and len(results) == len(tasks), "tasks": len(tasks),
               "succeeded": len(results), "failures": failures, "code_hash": code_hash, "schema_hash": schema_hash}
    name = "complete.json" if receipt["passed"] else f"failed_{time.time_ns()}.json"
    json_new(args.output/name, receipt)
    print(json.dumps(receipt), flush=True)
    raise SystemExit(not receipt["passed"])


if __name__ == "__main__":
    main()
