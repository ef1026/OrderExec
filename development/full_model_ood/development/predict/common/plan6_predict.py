"""All-ready prediction, followed by separate keyed offline label evaluation."""
import json
import hashlib
from pathlib import Path
import time

import numpy as np

from .plan6_data import load_day, load_partition, paths
from .plan6_features import read_trade_day, Context, sequence_batch
from .plan6_model_io import FrozenGroup
from .plan6_metrics import (mean_statistics, aggregate_mean, probability_statistics, quantile_statistics,
                           aggregate_probability, aggregate_quantile, nullable)
from .plan6_storage import PartitionWriter, verify_partition, digest, json_new, fingerprint


def causal_batches(root, data, symbol, day, uses_sequence, batch_size):
    contexts = None
    if uses_sequence:
        sessions, _ = read_trade_day(Path(root)/"data"/symbol/f"{day}.parquet", symbol)
        contexts = {session.session_id: Context(session) for session in sessions}
    for start in range(0, len(data["x"]), batch_size):
        end = min(start+batch_size, len(data["x"]))
        inputs = {key: data[key][start:end] for key in ("x", "observed")}
        if contexts is not None:
            length, channels = (61, 12) if symbol == "IM" else (21, 28)
            seq = np.empty((end-start, length, channels))
            seen = np.empty(seq.shape, bool)
            covered = np.zeros(end-start, bool)
            for sid, ctx in contexts.items():
                selected = data["session_id"][start:end] == sid
                if selected.any():
                    seq[selected], seen[selected] = sequence_batch(ctx, data["raw_row"][start:end][selected])
                    covered |= selected
            if not covered.all():
                raise ValueError("prediction rows lack a causal session context")
            inputs.update(sequence=seq, sequence_observed=seen)
        yield start, end, inputs


def day_statistics(outputs, labels):
    y, valid = labels["target_ticks"], labels["valid_mask"]
    result = {"count": valid.sum(0).tolist(), "complete_count": int(valid.all(1).sum()),
              "ready_count": len(y), "zero": mean_statistics(np.zeros_like(y), y, valid)}
    if "mean_ticks" in outputs:
        result["mean"] = mean_statistics(outputs["mean_ticks"], y, valid)
        result["complete_mean"] = mean_statistics(outputs["mean_ticks"], y, np.repeat(valid.all(1)[:, None], 6, axis=1))
        result["amplitude_distribution"] = [np.quantile(outputs["mean_ticks"][:, h], [0, .01, .1, .5, .9, .99, 1]).tolist()
                                             for h in range(6)]
    if "probabilities" in outputs:
        result["probability"] = [probability_statistics(outputs["probabilities"][valid[:, h], h], y[valid[:, h], h]) for h in range(6)]
    if "raw_quantile_ticks" in outputs:
        result["quantile"] = [quantile_statistics(outputs["raw_quantile_ticks"][valid[:, h], h], y[valid[:, h], h]) for h in range(6)]
    return result


def calibration_statistics(prediction, labels, edges):
    result = []
    for h in range(6):
        valid = labels["valid_mask"][:, h]
        p, y = prediction[valid, h], labels["target_ticks"][valid, h]
        index = np.searchsorted(edges[h], p, side="right")
        result.append({"count": np.bincount(index, minlength=10).tolist(),
                       "sum_prediction": np.bincount(index, weights=p, minlength=10).tolist(),
                       "sum_target": np.bincount(index, weights=y, minlength=10).tolist()})
    return result


def inner_calibration(context, task, dates):
    """Freeze nine decile boundaries per horizon from inner predictions only."""
    if task["mode"] == "T4":
        return None
    model_path = Path(context["output_run"])/"models"/task["task_id"]/"inner_fit"
    folder = Path(context["output_run"])/"metrics"/task["task_id"]/"calibration"
    identity = {"task_id": task["task_id"], "dates": dates, "code_hash": context["code_hash"],
                "model_manifest_sha256": digest(model_path/"complete.json"), "population": "all_inner_ready_predictions",
                "feature_manifests": {day: digest(paths(context["cache_run"], context["schema_hash"], task["symbol"], day)[0]/"complete.json") for day in dates}}
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)["edges"]
    group = FrozenGroup(model_path, context["device"])
    predictions = []
    for day in dates:
        data = load_day(context["cache_run"], context["schema_hash"], task["symbol"], day, task["pack"], task["lag_ms"] or 1000)
        for _, _, inputs in causal_batches(context["root"], data, task["symbol"], day, group.uses_sequence,
                                           context.get("prediction_batch_size", 1024)):
            predictions.append(group.predict(inputs, context["schema_hash"])["mean_ticks"])
    values = np.concatenate(predictions)
    edges = np.quantile(values, np.arange(1, 10)/10, axis=0, method="linear").T.tolist()
    with PartitionWriter(folder, identity) as writer:
        json_new(writer.path/"calibration.json", {"edges": edges, "count": len(values),
            "quantiles": (np.arange(1, 10)/10).tolist(), "ties": "searchsorted_side_right; repeated_edges_leave_empty_bins",
            "labels_read": False, "method": "linear"})
        writer.commit({"edges": edges, "count": len(values)})
    return edges



def materialize_outputs(context, task, day, group):
    symbol, schema_hash = task["symbol"], context["schema_hash"]
    # This read does not open the labels directory; all-ready rows are immutable.
    data = load_day(context["cache_run"], schema_hash, symbol, day, task["pack"], task["lag_ms"] or 1000)
    pieces, seconds = {}, 0.
    for start, end, inputs in causal_batches(context["root"], data, symbol, day, group.uses_sequence,
                                            context.get("prediction_batch_size", 1024)):
        begin = time.monotonic()
        outputs = group.predict(inputs, schema_hash)
        seconds += time.monotonic()-begin
        for key, value in outputs.items():
            if value.shape[0] != end-start:
                raise ValueError("prediction dropped ready rows")
            pieces.setdefault(key, []).append(value)
    outputs = {key: np.concatenate(parts) for key, parts in pieces.items()}
    if not outputs or any(len(value) != len(data["x"]) for value in outputs.values()):
        raise ValueError("incomplete all-ready prediction")
    return data, outputs, seconds


def output_hashes(outputs):
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                  "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest()} for key, value in outputs.items()}


def predict_day(context, task, stage, split, day, group, calibration_edges=None):
    symbol, schema_hash = task["symbol"], context["schema_hash"]
    fp, lp = paths(context["cache_run"], schema_hash, symbol, day)
    folder = Path(context["output_run"])/"predictions"/task["task_id"]/split/symbol/day
    identity = {"task_id": task["task_id"], "model_manifest_sha256": digest(group.folder/"complete.json"),
                "feature_manifest_sha256": digest(fp/"complete.json"), "schema_hash": schema_hash,
                "symbol": symbol, "day": day, "stage": stage, "split": split,
                "code_hash": context["code_hash"], "calibration_edges": calibration_edges,
                "device": context["device"], "smoke": context["smoke"],
                "prediction_storage": context.get("prediction_storage", "disk")}
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    with PartitionWriter(folder, identity) as writer:
        data, outputs, seconds = materialize_outputs(context, task, day, group)
        # Shared feature keys are losslessly referenced, not copied into every task.
        key_hash = fingerprint({key: data[key].tolist() for key in ("timestamp_ns", "session_id", "contract")})
        if context.get("prediction_storage", "disk") == "disk":
            writer.npz("outputs.npz", outputs)
        hashes = output_hashes(outputs)
        # Only after prediction is complete may the separate evaluator open labels.
        labels, lm = load_partition(lp, "labels.npz")
        if lm["key_hash"] != key_hash or lm["feature_manifest_sha256"] != identity["feature_manifest_sha256"]:
            raise ValueError("evaluation feature/label fingerprint mismatch")
        for key in ("timestamp_ns", "session_id", "contract"):
            np.testing.assert_array_equal(data[key], labels[key])
        statistics = day_statistics(outputs, labels)
        if calibration_edges is not None and "mean_ticks" in outputs:
            statistics["calibration"] = calibration_statistics(outputs["mean_ticks"], labels, calibration_edges)
        json_new(writer.path/"statistics.json", statistics)
        return writer.commit({"key_hash": key_hash, "label_manifest_sha256": digest(lp/"complete.json"),
            "ready_count": len(data["x"]), "prediction_seconds": seconds,
            "raw_output_bytes": sum(value.nbytes for value in outputs.values()), "output_hashes": hashes,
            "prediction_storage": context.get("prediction_storage", "disk"),
            "dtypes": {key: str(value.dtype) for key, value in outputs.items()}})


def evaluate_group(context, task, stage, split, dates, evaluation_std, calibration_edges=None):
    model_path = Path(context["output_run"])/"models"/task["task_id"]/stage
    group = FrozenGroup(model_path, device=context["device"])
    days, manifests = [], {}
    for day in dates:
        meta = predict_day(context, task, stage, split, day, group, calibration_edges)
        path = Path(context["output_run"])/"predictions"/task["task_id"]/split/task["symbol"]/day
        statistics = json.loads((path/meta["attempt"]/"statistics.json").read_text())
        days.append({"day": day, "key_hash": meta["key_hash"], **statistics})
        manifests[day] = digest(path/"complete.json")
    folder = Path(context["output_run"])/"metrics"/task["task_id"]/split
    identity = {"task_id": task["task_id"], "split": split, "dates": dates,
                "prediction_manifests": manifests, "evaluation_scale": list(evaluation_std)}
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    with PartitionWriter(folder, identity) as writer:
        summary = {"zero": aggregate_mean([day["zero"] for day in days], evaluation_std)}
        if "mean" in days[0]:
            summary["mean"] = aggregate_mean([day["mean"] for day in days], evaluation_std)
            summary["complete_mean"] = aggregate_mean([day["complete_mean"] for day in days], evaluation_std)
            daily = [aggregate_mean([day["mean"]], evaluation_std) for day in days]
            summary["day_equal_mean"] = {key: nullable(np.mean([[np.nan if v is None else v for v in d[key]] for d in daily], axis=0))
                                          for key in ("mse", "rmse", "mae")}
            ic = np.asarray([[np.nan if v is None else v for v in d["pearson_ic"]] for d in daily])
            summary["daily_ic_defined_days"] = np.isfinite(ic).sum(0).tolist()
            summary["daily_ic_mean"] = nullable(np.divide(np.nansum(ic, axis=0), np.isfinite(ic).sum(0),
                out=np.full(6, np.nan), where=np.isfinite(ic).sum(0) != 0))
        if "probability" in days[0]:
            summary["probability"] = [aggregate_probability([day["probability"][h] for day in days]) for h in range(6)]
        if "quantile" in days[0]:
            summary["quantile"] = aggregate_quantile([{key: [horizon[key] for horizon in day["quantile"]]
                                                         for key in day["quantile"][0]} for day in days], evaluation_std)
        json_new(writer.path/"days.json", days)
        json_new(writer.path/"summary.json", summary)
        return writer.commit({"days": len(days), "summary": summary})
