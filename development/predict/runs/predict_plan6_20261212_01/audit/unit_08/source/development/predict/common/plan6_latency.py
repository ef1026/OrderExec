"""Fixed-query timing of frozen six-horizon interfaces, including causal features."""
from dataclasses import fields, replace
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from .plan6_registry import NEURAL, SEQUENCE, feature_groups
from .plan6_storage import PartitionWriter, digest, json_new, verify_partition

WARMUP = 3
REPETITIONS = 20
BATCHES = (1, 128)


def prefix(session, cutoff):
    end = np.searchsorted(session.ts, cutoff, side="right")
    return replace(session, **{field.name: getattr(session, field.name)[:end]
                              for field in fields(session) if isinstance(getattr(session, field.name), np.ndarray)})


def construct_inputs(task, data, rows, own_session, donor_session):
    from .plan6_features import Context, feature_blocks, cross_features, assemble, sequence_batch
    cutoff = int(data["timestamp_ns"][rows].max())
    own = prefix(own_session, cutoff)
    raw = data["raw_row"][rows]
    if not np.array_equal(own.ts[raw], data["timestamp_ns"][rows]):
        raise ValueError("timing feature rows do not match the frozen cache")
    ctx = Context(own)
    blocks, observed, ready = feature_blocks(ctx)
    if not ready[raw].all():
        raise ValueError("timing input is not causally ready")
    if 5 in feature_groups(task["symbol"], task["pack"]):
        donor = Context(prefix(donor_session, cutoff), 1)
        blocks[5], observed[5] = cross_features(ctx, donor, task["lag_ms"] or 1000)
    x, seen = assemble(task["symbol"], task["pack"], blocks, observed)
    result = {"x": x[raw], "observed": seen[raw]}
    if task["family"] in SEQUENCE or task["pack"] == "flat_P2":
        result["sequence"], result["sequence_observed"] = sequence_batch(ctx, raw)
    return result


def timing_distribution(values):
    value = np.asarray(values, float)*1000
    if value.shape != (REPETITIONS,) or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError("incomplete timing observations")
    return {"samples_ms": value.tolist(), "mean_ms": float(value.mean()),
            "p50_ms": float(np.quantile(value, .5)), "p95_ms": float(np.quantile(value, .95)),
            "p99_ms": float(np.quantile(value, .99)), "minimum_ms": float(value.min())}


def measure_task(context, task, stage, day, device):
    import torch
    from .plan6_features import read_trade_day
    from .plan6_data import load_day, paths
    from .plan6_model_io import FrozenGroup
    from .plan6_neural import seed_everything
    root, run = Path(context["root"]), Path(context["output_run"])
    symbol = task["symbol"]
    other = "ETF" if symbol == "IM" else "IM"
    fp, _ = paths(context["cache_run"], context["schema_hash"], symbol, day)
    feature = verify_partition(fp)
    sources = feature["identity"]["source_sha256"]
    for s in (symbol, other):
        if digest(root/"data"/s/f"{day}.parquet") != sources[s]:
            raise ValueError("latency raw input differs from the frozen feature sources")
    folder = run/"audit/latency"/task["task_id"]
    model_path = run/"models"/task["task_id"]/stage
    identity = {"task_id": task["task_id"], "model_manifest_sha256": digest(model_path/"complete.json"),
                "code_hash": context["code_hash"], "environment_hash": context["environment_hash"], "day": day,
                "feature_manifest_sha256": digest(fp/"complete.json"), "device": device,
                "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "") if device.startswith("cuda") else None,
                "warmup": WARMUP, "repetitions": REPETITIONS, "batch_sizes": list(BATCHES), "smoke": context["smoke"]}
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    torch.set_num_threads(2)
    seed_everything(task["seed"])
    group = FrozenGroup(model_path, device)
    data = load_day(context["cache_run"], context["schema_hash"], symbol, day, task["pack"], task["lag_ms"] or 1000)
    own, _ = read_trade_day(root/"data"/symbol/f"{day}.parquet", symbol)
    donor, _ = read_trade_day(root/"data"/other/f"{day}.parquet", other)
    first = next((s for s in own if np.count_nonzero(data["session_id"] == s.session_id) >= max(BATCHES)), None)
    if first is None:
        raise ValueError("registered timing day lacks 128 ready rows in one session")
    donor_session = next(s for s in donor if s.session_id == first.session_id)
    population = np.flatnonzero(data["session_id"] == first.session_id)[:max(BATCHES)]
    synchronize = torch.cuda.synchronize if device.startswith("cuda") else lambda: None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    results = []
    with PartitionWriter(folder, identity) as writer:
        for batch in BATCHES:
            rows = population[-batch:]
            generate = lambda: construct_inputs(task, data, rows, first, donor_session)
            inputs = generate()
            for key in ("x", "observed"):
                np.testing.assert_array_equal(inputs[key], data[key][rows])
            reference = group.predict(inputs, context["schema_hash"])
            for _ in range(WARMUP):
                group.predict(generate(), context["schema_hash"])
            times = {key: [] for key in ("feature_generation", "cached_feature_model_path", "feature_plus_model")}
            for _ in range(REPETITIONS):
                synchronize()
                start = time.perf_counter()
                fresh = generate()
                times["feature_generation"].append(time.perf_counter()-start)
                synchronize()
                start = time.perf_counter()
                outputs = group.predict(inputs, context["schema_hash"])
                synchronize()
                times["cached_feature_model_path"].append(time.perf_counter()-start)
                start = time.perf_counter()
                end_to_end = group.predict(generate(), context["schema_hash"])
                synchronize()
                times["feature_plus_model"].append(time.perf_counter()-start)
                for key in reference:
                    np.testing.assert_array_equal(outputs[key], reference[key])
                    np.testing.assert_array_equal(end_to_end[key], reference[key])
                for key in inputs:
                    np.testing.assert_array_equal(fresh[key], inputs[key])
            results.append({"batch_size": batch, "first_timestamp_ns": int(data["timestamp_ns"][rows[0]]),
                "last_timestamp_ns": int(data["timestamp_ns"][rows[-1]]),
                "own_prefix_rows": int(np.searchsorted(first.ts, data["timestamp_ns"][rows[-1]], side="right")),
                "output_shapes": {k: list(v.shape) for k, v in reference.items()},
                "timings": {key: timing_distribution(value) for key, value in times.items()}})
        record = {"task": task, "measurements": results, "platform": platform.platform(), "processor": platform.processor(),
            "torch_cpu_threads": torch.get_num_threads(), "tree_threads": 4 if task["family"] not in NEURAL and task["family"] != "ridge" else None,
            "gpu_name": torch.cuda.get_device_name() if device.startswith("cuda") else None,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
            "inputs": "first 128 causal-ready rows of first eligible session on first development date; batch 1 uses last of these rows",
            "feature_implementation": "session-prefix recomputation using current shared feature_blocks; no future snapshots provided",
            "model_path_includes": ["input transforms", "all six horizons or shared output", "target inverse transforms", "host output transfer"],
            "excluded": ["raw file IO", "model loading", "network transport", "order execution"],
            "interpretation": "warm fixed-query measurements of this implementation; batch timings are not single-event latency or a production SLA",
            "labels_read": False, "all_repeat_predictions_exact": True}
        json_new(writer.path/"timings.json", record)
        return writer.commit({"measurements": len(results), "all_repeat_predictions_exact": True})


def benchmark_final(run):
    from ..run_plan6 import verify_static, verify_code, verify_environment, validate_completed, host_memory, gpu_available
    run = Path(run)
    verify_static(run)
    verify_environment(run/"environment.json")
    context = json.loads((run/"context.json").read_text())
    if verify_code(run) != context["code_hash"]:
        raise ValueError("latency source differs from formal freeze")
    admission = json.loads((run/"scheduling/admission.json").read_text())
    os.environ.update(CUDA_VISIBLE_DEVICES=str(admission["gpu_index"]), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    from .plan6_final import final_entries
    tasks = [entry["task"] for entry in final_entries(run)]
    if not all(validate_completed(run, context, task) for task in tasks):
        raise ValueError("latency audit requires all 134 verified final tasks")
    manifests = {}
    for task in tasks:
        total, available = host_memory()
        if available-32*1024**3 < .2*total:
            raise RuntimeError("insufficient host memory for the reserved latency probe")
        gpu = task["family"] in NEURAL
        if gpu and not gpu_available(admission["gpu_index"], admission["gpu_reservation_bytes"]):
            raise RuntimeError("insufficient GPU headroom for latency probe")
        measure_task(context, task, "final_fit", context["calendars"][task["symbol"]][0], "cuda:0" if gpu else "cpu")
        manifests[task["task_id"]] = digest(run/"audit/latency"/task["task_id"]/"complete.json")
    record = {"passed": len(manifests) == 134, "models": manifests, "selection_lock_sha256": digest(run/"selection.lock.json"),
              "formal_labels_read_by_benchmark": False, "warmup": WARMUP, "repetitions": REPETITIONS, "batches": list(BATCHES)}
    path = run/"audit/latency_complete.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("completed latency audit changed")
    else:
        json_new(path, record)
    return record
