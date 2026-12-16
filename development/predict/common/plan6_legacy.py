"""Read-only historical references, reported on explicit causal common samples."""
import json
from pathlib import Path
import sys

import numpy as np

from .plan6_metrics import mean_statistics, aggregate_mean, comparison_statistics, nullable
from .plan6_storage import PartitionWriter, digest, fingerprint, json_new, verify_partition


def reference_inventory(root, compatibility_receipt):
    root = Path(root)
    receipt = json.loads(Path(compatibility_receipt).read_text())
    source = root/"development/predict/runs/shared/decoupled_20261205_03/models_frozen.json"
    if not receipt["passed"] or digest(source) != receipt["model_manifest_sha256"]:
        raise ValueError("historical inventory differs from compatibility-verified sources")
    selected = {item["path"]: item["complete_sha256"] for item in receipt["references"]}
    actual = {item["path"]: item["complete_sha256"] for item in json.loads(source.read_text())["models"] if item["path"] in selected}
    if actual != selected or len(actual) != 8 or len(receipt["references"]) != 8:
        raise ValueError("historical reference inventory must contain eight unchanged models")
    records = []
    for name, expected in selected.items():
        folder = root/name
        if digest(folder/"complete.json") != expected:
            raise ValueError("historical model manifest changed")
        meta = json.loads((folder/"complete.json").read_text())
        symbol, method, seed = (meta[k] for k in ("symbol", "method", "seed"))
        if (meta["group"] != ("E5" if symbol == "IM" else "E6") or meta["decay"] != 0
                or meta["horizons_seconds"] != ([1, 2, 4, 8, 16, 32] if symbol == "IM" else [3, 6, 12, 24, 48, 96])):
            raise ValueError("unregistered historical input or horizons")
        for artifact, sha in meta["files_sha256"].items():
            if digest(folder/artifact) != sha:
                raise ValueError("historical model artifact changed")
        records.append({"reference_id": f"legacy_{symbol}_{method}_seed{seed}", "path": name,
                        "symbol": symbol, "method": method, "seed": seed, "complete_sha256": expected})
    expected = {f"legacy_{s}_{method}_seed{seed}" for s in ("IM", "ETF")
                for method in ("ridge", "mlp") for seed in ((0,) if method == "ridge" else (0, 1, 2))}
    if {r["reference_id"] for r in records} != expected:
        raise ValueError("historical reference family or seed coverage differs")
    return {"references": sorted(records, key=lambda r: r["reference_id"]),
            "source_manifest_sha256": digest(source), "compatibility_receipt_sha256": digest(compatibility_receipt)}


def aligned_legacy_features(data, sessions, symbol):
    from .features import feature_matrix
    x = np.empty_like(data["x"])
    available = np.zeros(len(x), bool)
    assigned = np.zeros(len(x), bool)
    for session in sessions:
        take = data["session_id"] == session.session_id
        rows = data["raw_row"][take]
        if np.any(rows < 0) or np.any(rows >= len(session.ts)):
            raise ValueError("historical input row index is out of range")
        for expected, actual in ((session.ts[rows], data["timestamp_ns"][take]),
                                 (session.contract[rows], data["contract"][take])):
            if not np.array_equal(expected, actual):
                raise ValueError("historical feature keys differ; nearest-time joins are prohibited")
        features, ready, _ = feature_matrix(session, "E5" if symbol == "IM" else "E6", 0.)
        x[take], available[take], assigned[take] = features[rows], ready[rows], True
    if not assigned.all():
        raise ValueError("historical inputs lack a session")
    np.testing.assert_array_equal(x[available], data["x"][available])
    return x, available


def common_statistics(prediction, available, labels):
    if available.dtype != bool or available.shape != (len(prediction),) or prediction.shape != labels["target_ticks"].shape:
        raise ValueError("historical common-sample shape mismatch")
    if labels["valid_mask"].shape != prediction.shape:
        raise ValueError("historical valid-mask shape mismatch")
    # Missing historical inputs are a documented causal coverage limitation.
    # Nonfinite outputs on available inputs remain errors, even for invalid labels.
    y, valid = labels["target_ticks"][available], labels["valid_mask"][available]
    return {"mean": mean_statistics(prediction[available], y, valid),
            "zero": mean_statistics(np.zeros_like(y), y, valid),
            "count": valid.sum(0).tolist(), "ready_count": int(available.sum()),
            "new_ready_count": len(prediction), "legacy_unavailable_count": int((~available).sum())}


def predict_reference_day(context, symbol, day, records, predictors):
    from .market import read_day
    from .plan6_data import load_day, paths, load_partition
    run = Path(context["output_run"])
    fp, lp = paths(context["cache_run"], context["schema_hash"], symbol, day)
    identity = {"symbol": symbol, "day": day, "code_hash": context["code_hash"],
                "environment_hash": context["environment_hash"], "schema_hash": context["schema_hash"],
                "sources": {r["reference_id"]: r["complete_sha256"] for r in records},
                "feature_manifest_sha256": digest(fp/"complete.json"), "smoke": context["smoke"],
                "prediction_storage": context.get("prediction_storage", "disk")}
    folder = run/"references/legacy_predictions"/symbol/day
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    with PartitionWriter(folder, identity) as writer:
        data = load_day(context["cache_run"], context["schema_hash"], symbol, day, "P0")
        raw_path = Path(context["root"])/"data"/symbol/f"{day}.parquet"
        feature_meta = verify_partition(fp)
        if digest(raw_path) != feature_meta["identity"]["source_sha256"][symbol]:
            raise ValueError("historical raw feature source changed")
        sessions, _ = read_day(raw_path, symbol)
        x, available = aligned_legacy_features(data, sessions, symbol)
        outputs = np.full((len(x), len(records), 6), np.nan)
        rows = np.flatnonzero(available)
        for index, record in enumerate(records):
            for start in range(0, len(rows), 1024):
                take = rows[start:start+1024]
                p = predictors[record["reference_id"]].predict(x[take])
                if p.shape != (len(take), 6) or not np.isfinite(p).all():
                    raise ValueError("historical available-input predictions are invalid")
                outputs[take, index] = p
        # Legacy availability and predictions are saved before labels are read.
        if context.get("prediction_storage", "disk") == "disk":
            writer.npz("outputs.npz", {"mean_ticks": outputs, "available": available})
        else:
            writer.npz("availability.npz", {"available": available})
        key_hash = fingerprint({key: data[key].tolist() for key in ("timestamp_ns", "session_id", "contract")})
        labels, label_meta = load_partition(lp, "labels.npz")
        if label_meta["key_hash"] != key_hash or label_meta["feature_manifest_sha256"] != identity["feature_manifest_sha256"]:
            raise ValueError("historical evaluation labels differ from feature keys")
        common_key = fingerprint({"all_ready_keys": key_hash, "available_rows": rows.tolist()})
        statistics = {r["reference_id"]: {"day": day, "key_hash": common_key,
            **common_statistics(outputs[:, i], available, labels)} for i, r in enumerate(records)}
        json_new(writer.path/"statistics.json", statistics)
        return writer.commit({"key_hash": key_hash, "common_key_hash": common_key,
            "reference_ids": [r["reference_id"] for r in records], "label_manifest_sha256": digest(lp/"complete.json"),
            "ready_count": len(x), "available_count": len(rows), "missing_input_reason": "original_feature_matrix_not_ready"})


def write_common_metrics(run, task_id, split, days, scale, source_manifests):
    folder = run/"metrics/legacy_common"/task_id/split
    identity = {"task_id": task_id, "split": split, "evaluation_scale": scale,
                "dates": [d["day"] for d in days], "source_manifests": source_manifests}
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    with PartitionWriter(folder, identity) as writer:
        summary = aggregate_mean([day["mean"] for day in days], scale)
        json_new(writer.path/"days.json", days)
        json_new(writer.path/"summary.json", summary)
        return writer.commit({"summary": summary, "main_ranking_population": False})


def evaluate_references(context, tasks, periods, inventory):
    from .training import Predictor
    from .plan6_data import paths, load_partition
    run, root = Path(context["output_run"]), Path(context["root"])
    # The historical loader imports method.mlp.model; point it at this run's
    # frozen source rather than changing the old loader or its source models.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    predictors = {r["reference_id"]: Predictor(root/r["path"]) for r in inventory["references"]}
    all_rows, summaries, evidence = [], [], {}
    for symbol in ("IM", "ETF"):
        records = [r for r in inventory["references"] if r["symbol"] == symbol]
        candidates = [t for t in tasks if t["symbol"] == symbol and t["mode"] != "T4"]
        for split, dates in periods[symbol].items():
            if context["smoke"] and max(dates) > "2024-12-31":
                raise ValueError("engineering reference checks cannot read historical-review labels")
            scale = json.loads((run/"scales"/f"{symbol}_final_fit.json").read_text())["scale"]["std"]
            legacy_days = {r["reference_id"]: [] for r in records}
            candidate_days = {t["task_id"]: [] for t in candidates}
            source_hashes = {key: {} for key in (*legacy_days, *candidate_days)}
            for day in dates:
                meta = predict_reference_day(context, symbol, day, records, predictors)
                folder = run/"references/legacy_predictions"/symbol/day
                source_hash = digest(folder/"complete.json")
                stats = json.loads((folder/meta["attempt"]/"statistics.json").read_text())
                for reference_id in legacy_days:
                    legacy_days[reference_id].append(stats[reference_id])
                    source_hashes[reference_id][day] = source_hash
                with np.load(folder/meta["attempt"]/("outputs.npz" if "outputs.npz" in meta["files"] else "availability.npz"), allow_pickle=False) as outputs:
                    available = outputs["available"]
                _, lp = paths(context["cache_run"], context["schema_hash"], symbol, day)
                if digest(lp/"complete.json") != meta["label_manifest_sha256"]:
                    raise ValueError("historical comparison label source changed")
                labels, _ = load_partition(lp, "labels.npz")
                for task in candidates:
                    pdir = run/"predictions"/task["task_id"]/split/symbol/day
                    pm = verify_partition(pdir)
                    if pm["key_hash"] != meta["key_hash"] or pm["label_manifest_sha256"] != meta["label_manifest_sha256"]:
                        raise ValueError("new and historical model predictions use different evaluation keys or labels")
                    if "outputs.npz" in pm["files"]:
                        with np.load(pdir/pm["attempt"]/"outputs.npz", allow_pickle=False) as outputs:
                            common = common_statistics(outputs["mean_ticks"], available, labels)
                    else:
                        from .plan6_model_io import FrozenGroup
                        from .plan6_predict import materialize_outputs, output_hashes
                        from .plan6_neural import seed_everything
                        seed_everything(task["seed"])
                        model_folder = run/"models"/task["task_id"]/pm["identity"]["stage"]
                        if digest(model_folder/"complete.json") != pm["identity"]["model_manifest_sha256"]:
                            raise ValueError("prediction replay model changed")
                        group = FrozenGroup(model_folder, pm["identity"]["device"])
                        replay_context = {**context, "device": pm["identity"]["device"]}
                        _, replay, _ = materialize_outputs(replay_context, task, day, group)
                        if output_hashes(replay) != pm["output_hashes"]:
                            raise ValueError("in-memory prediction replay differs from original")
                        common = common_statistics(replay["mean_ticks"], available, labels)
                        del replay, group
                    candidate_days[task["task_id"]].append({"day": day, "key_hash": meta["common_key_hash"], **common})
                    source_hashes[task["task_id"]][day] = {"prediction": digest(pdir/"complete.json"), "legacy_prediction": source_hash}
            stats_by_id = {}
            for identity, days in {**legacy_days, **candidate_days}.items():
                result = write_common_metrics(run, identity, split, days, scale, source_hashes[identity])
                stats_by_id[identity] = result["summary"]
                evidence[f"{identity}/{split}"] = digest(run/"metrics/legacy_common"/identity/split/"complete.json")
                summaries.append({"identity": identity, "symbol": symbol, "split": split, "summary": result["summary"],
                    "new_ready_count": sum(d["new_ready_count"] for d in days), "legacy_ready_count": sum(d["ready_count"] for d in days),
                    "legacy_unavailable_count": sum(d["legacy_unavailable_count"] for d in days)})
            sample_id = fingerprint({"symbol": symbol, "split": split,
                "keys": [(d["day"], d["key_hash"], d["count"]) for d in next(iter(legacy_days.values()))]})
            for task in candidates:
                model = stats_by_id[task["task_id"]]
                for reference in records:
                    baseline = stats_by_id[reference["reference_id"]]
                    if model["count"] != baseline["count"]:
                        raise ValueError("historical comparison sample counts differ")
                    # Unit counts here compare already-aggregated MSE values. No
                    # seed averaging or prediction ensembling is performed.
                    delta = comparison_statistics(np.asarray(model["mse"], float), np.asarray(baseline["mse"], float),
                                                  np.ones(6), np.asarray(scale))
                    all_rows.append({"symbol": symbol, "split": split, "task_id": task["task_id"], "family": task["family"],
                        "seed": task["seed"], "reference": reference, "sample_set_id": sample_id,
                        "model": model, "baseline": baseline, **{k: nullable(v) for k, v in delta.items()}})
    output = run/"metrics/legacy_comparison"
    identity = {"code_hash": context["code_hash"], "inventory": inventory, "source_manifests": evidence,
                "formal_main_ranking": False, "smoke": context["smoke"]}
    if (output/"complete.json").exists():
        return verify_partition(output, identity)
    with PartitionWriter(output, identity) as writer:
        json_new(writer.path/"comparisons.json", all_rows)
        json_new(writer.path/"summaries.json", summaries)
        json_new(writer.path/"interpretation.json", {"descriptive_only": True, "new_training": 0,
            "main_44_test_family_member": False, "historical_2025_first_half_used_for_old_model_selection": True,
            "old_models_previously_used_development_labels": True, "common_population_recomputed_for_new_models": True})
        return writer.commit({"comparisons": len(all_rows), "historical_models": len(predictors), "delivery_complete": False})


def analyze_references(run):
    import os
    admission = json.loads((Path(run)/"scheduling/admission.json").read_text())
    os.environ.update(CUDA_VISIBLE_DEVICES=str(admission["gpu_index"]), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from .plan6_final import final_entries, PERIODS
    from ..run_plan6 import validate_completed, verify_static, verify_code, verify_environment
    run = Path(run)
    verify_static(run)
    verify_environment(run/"environment.json")
    context = json.loads((run/"context.json").read_text())
    if verify_code(run) != context["code_hash"]:
        raise ValueError("historical comparison source changed")
    tasks = [e["task"] for e in final_entries(run)]
    if not all(validate_completed(run, context, task) for task in tasks):
        raise ValueError("historical comparisons require all 134 verified final models")
    original = json.loads((run/"references/inventory.json").read_text())
    inventory = reference_inventory(context["root"], Path(context["cache_run"])/"audit/references_isolated_01/complete.json")
    if original != inventory:
        raise ValueError("historical sources differ from the formal freeze")
    ready = json.loads((run/"audit/final_ready.json").read_text())
    if ready["selection_lock_sha256"] != digest(run/"selection.lock.json"):
        raise ValueError("historical comparison selection lock changed")
    for symbol, expected in ready["evaluation_scale_sha256"].items():
        if digest(run/"scales"/f"{symbol}_final_fit.json") != expected:
            raise ValueError("historical comparison evaluation scale changed")
    cache_receipt = run/"audit/cache_final_01.json"
    if digest(cache_receipt) != ready["cache_receipt_sha256"]:
        raise ValueError("final historical cache receipt changed")
    partitions = json.loads(cache_receipt.read_text())["partitions"]
    periods = {symbol: {split: sorted(p["day"] for p in partitions if p["symbol"] == symbol and start <= p["day"] <= end)
                        for split, (start, end) in PERIODS.items()} for symbol in ("IM", "ETF")}
    return evaluate_references(context, tasks, periods, inventory)
