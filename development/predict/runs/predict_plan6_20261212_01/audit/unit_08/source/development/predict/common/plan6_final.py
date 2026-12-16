"""Selection-locked final fits and two historical periods, with no new selection."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

from .plan6_storage import digest, json_new, verify_partition
from .plan6_registry import task_id, FAMILIES, NEURAL, SEQUENCE, JOINT, MASKED, dimensions
from .plan6_population import evaluation_scale
from .plan6_train import fit_group
from .plan6_predict import evaluate_group

PERIODS = {"historical_2025": ("2025-01-01", "2025-12-31"),
           "historical_2026": ("2026-01-01", "2026-11-30")}


def combination_probe(context, task):
    import torch
    torch.set_num_threads(2)
    parent = Path(context["output_run"])
    context = {**context, "output_run": str(parent/"audit/final_combo_probe_01"), "smoke": True,
               "device": "cuda:0" if task["family"] in NEURAL else "cpu"}
    dates = context["calendars"][task["symbol"]][:2]
    scale = evaluation_scale(context["cache_run"], context["schema_hash"], task["symbol"], dates).std.tolist()
    fit_group(context, task, "inner_fit", dates, dates, scale)
    path = Path(context["output_run"])/"models"/task["task_id"]/"inner_fit/complete.json"
    return {"task_id": task["task_id"], "manifest_sha256": digest(path), "dates": dates,
            "used_for_selection": False, "rounds_not_transferred_to_final_fit": True}


def freeze_final_selection(context):
    from .plan6_selection import select_development
    from ..run_plan6 import host_memory, gpu_available
    run = Path(context["output_run"])
    if (run/"selection.lock.json").exists():
        lock = json.loads((run/"selection.lock.json").read_text())
        probe = run/"audit/final_combo_probe_01/complete.json"
        if digest(probe) != lock["interface_probe_sha256"]:
            raise ValueError("final combination verification changed after selection lock")
        final_entries(run)
        return lock
    draft_path = run/"selection.json"
    draft = json.loads(draft_path.read_text()) if draft_path.exists() else select_development(run)
    admission = json.loads((run/"scheduling/admission.json").read_text())
    total, available = host_memory()
    if available-64*1024**3 < .2*total or not gpu_available(admission["gpu_index"], admission["gpu_reservation_bytes"]):
        raise RuntimeError("insufficient resources for final-combination interface checks")
    if shutil.disk_usage(run).free < 10*1024**3+admission["final_preparation_reservation_bytes"]:
        raise OSError("final-combination probes lack their reserved temporary space")
    output = run/"audit/final_combo_probe_01"
    output.mkdir(exist_ok=True)
    identity = {"selection_draft_sha256": digest(draft_path), "code_hash": context["code_hash"],
                "smoke": True, "dates": {s: context["calendars"][s][:2] for s in ("IM", "ETF")}}
    if (output/"identity.json").exists():
        if json.loads((output/"identity.json").read_text()) != identity:
            raise ValueError("final interface-probe identity changed")
    else:
        json_new(output/"identity.json", identity)
    if (output/"complete.json").exists():
        verification = json.loads((output/"complete.json").read_text())
    else:
        results, failures = [], []
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(4, mp_context=spawn) as cpu, ProcessPoolExecutor(1, mp_context=spawn) as gpu:
            futures = {(gpu if entry["task"]["family"] in NEURAL else cpu).submit(combination_probe, context, entry["task"]): entry["task"]["task_id"]
                       for entry in draft["final_groups"]}
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as error:
                    failures.append({"task_id": futures[future], "error": repr(error)})
        verification = {"passed": not failures and len(results) == 134, "results": results, "failures": failures,
                        "selection_unchanged_by_probe_metrics": True}
        if not verification["passed"]:
            import time
            json_new(output/f"failed_{time.time_ns()}.json", verification)
            raise RuntimeError("final combination interface checks failed")
        json_new(output/"complete.json", verification)
    if not verification["passed"] or {r["task_id"] for r in verification["results"]} != {e["task"]["task_id"] for e in draft["final_groups"]}:
        raise ValueError("incomplete final interface verification")
    for result in verification["results"]:
        path = output/"models"/result["task_id"]/"inner_fit"
        if digest(path/"complete.json") != result["manifest_sha256"]:
            raise ValueError("interface-verified model manifest changed")
        verify_partition(path)
    lock = {**draft, "interface_probe_sha256": digest(output/"complete.json")}
    json_new(run/"selection.lock.json", lock)
    return lock


def final_entries(run):
    lock = json.loads((Path(run)/"selection.lock.json").read_text())
    entries = lock["final_groups"]
    if lock["development_groups"] != 4299 or lock["final_periods_used_for_selection"]:
        raise ValueError("invalid development selection lock")
    if len(entries) != 134 or len({e["task"]["task_id"] for e in entries}) != 134:
        raise ValueError("final registry must contain all 134 distinct groups")
    observed = set()
    for entry in entries:
        task = entry["task"]
        if task["fold"] != "final" or task["task_id"] != task_id(task):
            raise ValueError("final task identity mismatch")
        if task["config"] not in "ABCD" or task["window"] not in ("W0", "W1", "W2", "W3", "W4"):
            raise ValueError("unregistered final configuration or history policy")
        if (task["pack"] not in ("P0", "P1", "P2", "P3", "P4") or task["input_dim"] != dimensions(task["symbol"], task["pack"])
                or task["sequence"] != (task["family"] in SEQUENCE) or task["lag_ms"] != (1000 if task["pack"] == "P4" else None)):
            raise ValueError("unregistered final input, sequence or delay")
        if (task["mode"] not in ("T0-I", "T0-J", "T1", "T2", "T3", "T4")
                or (task["mode"] == "T0-J" and task["family"] not in JOINT)
                or (task["mode"] == "T2" and task["family"] not in MASKED)
                or (task["purpose"] == "mean" and task["mode"] == "T4")):
            raise ValueError("unsupported final target mode")
        observed.add((task["symbol"], task["family"], task["purpose"], task["seed"]))
        if task["purpose"] == "quantile" and any(task[key] != value for key, value in
                {"mode": "T4", "pack": "P2", "config": "A", "window": "W0"}.items()):
            raise ValueError("final quantile route changed")
        if task["purpose"] == "reference" and any(task[key] != value for key, value in
                {"family": "ridge", "mode": "T1", "pack": "P2", "config": "A", "window": "W0", "seed": 0}.items()):
            raise ValueError("final primary Ridge reference changed")
    expected = {(s, f, purpose, seed) for s in ("IM", "ETF") for f in FAMILIES
                for purpose in ("mean", "quantile") for seed in (0, 1, 2)} | {(s, "ridge", "reference", 0) for s in ("IM", "ETF")}
    if observed != expected:
        raise ValueError("missing or extra final family/seed/purpose")
    return entries


def prepare_final(context):
    """Called only after all development metrics and the selection lock exist."""
    run, cache, root = (Path(context[key]) for key in ("output_run", "cache_run", "root"))
    final_entries(run)
    lock = json.loads((run/"selection.lock.json").read_text())
    if len(lock["metric_manifests"]) != 4299:
        raise ValueError("incomplete development evidence")
    for task, expected in lock["metric_manifests"].items():
        path = run/"metrics"/task/"outer_eval"
        if digest(path/"complete.json") != expected:
            raise ValueError("development evidence changed after selection")
        verify_partition(path)
    contract = json.loads((cache/"schemas"/f"{context['schema_hash']}.json").read_text())
    for name, expected in contract["code"].items():
        if digest(root/name) != expected:
            raise ValueError("original cache-builder source changed")
    receipt_path = run/"audit/cache_final_01.json"
    if not receipt_path.exists():
        admission = json.loads((run/"scheduling/admission.json").read_text())
        if shutil.disk_usage(cache).free < 10*1024**3+admission["final_cache_reservation_bytes"]:
            raise OSError("final cache preparation lacks its reserved space above the 10 GiB floor")
        # Execute the verified original cache builder at its original canonical
        # path so its schema identity remains identical to the development cache.
        subprocess.run([sys.executable, "-m", "development.predict.common.plan6_data", "--root", str(root),
            "--run", str(cache), "--audit", str(cache/"audit/data_01"), "--start", "2025-01-01", "--end", "2026-11-30",
            "--workers", "2", "--receipt", str(receipt_path)], cwd=root,
            env={**os.environ, "PYTHONPATH": str(root)}, check=True)
    receipt = json.loads(receipt_path.read_text())
    if receipt["schema_hash"] != context["schema_hash"]:
        raise ValueError("final cache schema differs from frozen models")
    audited = [json.loads(line) for line in (cache/"audit/data_01/days.jsonl").read_text().splitlines()]
    expected_days = {(row["symbol"], row["day"]) for row in audited if "2025-01-01" <= row["day"] <= "2026-11-30"}
    actual_days = [(row["symbol"], row["day"]) for row in receipt["partitions"]]
    if set(actual_days) != expected_days or len(actual_days) != len(expected_days):
        raise ValueError("historical cache date coverage is incomplete or duplicated")
    for symbol in ("IM", "ETF"):
        dates = context["calendars"][symbol]
        if max(dates) > "2024-12-31":
            raise ValueError("final training calendar includes review-period data")
        path = run/"scales"/f"{symbol}_final_fit.json"
        record = {"dates": dates, "scale": evaluation_scale(cache, context["schema_hash"], symbol, dates).record()}
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError("final evaluation scale changed")
        else:
            json_new(path, record)
    ready = {"selection_lock_sha256": digest(run/"selection.lock.json"), "cache_receipt_sha256": digest(receipt_path),
             "expected_final_groups": 134, "periods": {k: list(v) for k, v in PERIODS.items()},
             "evaluation_scale_sha256": {symbol: digest(run/"scales"/f"{symbol}_final_fit.json") for symbol in ("IM", "ETF")}}
    path = run/"audit/final_ready.json"
    if path.exists():
        if json.loads(path.read_text()) != ready:
            raise ValueError("final preparation changed")
    else:
        json_new(path, ready)
    return ready


def work_final(context, entry):
    import torch
    torch.set_num_threads(2)
    task = entry["task"]
    context = {**context, "device": "cuda:0" if task["family"] in NEURAL else "cpu"}
    run = Path(context["output_run"])
    ready = json.loads((run/"audit/final_ready.json").read_text())
    if ready["selection_lock_sha256"] != digest(run/"selection.lock.json"):
        raise ValueError("final selection lock changed")
    if entry not in final_entries(run):
        raise ValueError("unregistered final combination")
    cache_receipt = run/"audit/cache_final_01.json"
    if digest(cache_receipt) != ready["cache_receipt_sha256"]:
        raise ValueError("final cache receipt changed")
    dates = context["calendars"][task["symbol"]]
    scale_path = run/"scales"/f"{task['symbol']}_final_fit.json"
    if digest(scale_path) != ready["evaluation_scale_sha256"][task["symbol"]]:
        raise ValueError("frozen final evaluation scale changed")
    scale_record = json.loads(scale_path.read_text())
    if scale_record["dates"] != dates or max(dates) > "2024-12-31":
        raise ValueError("final training dates mismatch")
    scale = scale_record["scale"]["std"]
    selections = entry["round_mapping"]["selected"]
    calibration = entry["calibration_mapping"]
    edges = None
    if calibration is not None:
        source = run/"metrics"/calibration["source_task_id"]/"calibration"
        if digest(source/"complete.json") != calibration["manifest_sha256"]:
            raise ValueError("frozen calibration source changed")
        if verify_partition(source)["edges"] != calibration["edges"]:
            raise ValueError("calibration edges differ from selection lock")
        edges = calibration["edges"]
    fit_group(context, task, "final_fit", dates, [], scale, selections)
    model_path = run/"models"/task["task_id"]/"final_fit/complete.json"
    model_hash = digest(model_path)
    partitions = json.loads(cache_receipt.read_text())["partitions"]
    metrics = {}
    for split, (start, end) in PERIODS.items():
        evaluation_dates = sorted(p["day"] for p in partitions if p["symbol"] == task["symbol"] and start <= p["day"] <= end)
        if not evaluation_dates:
            raise ValueError("missing historical review period")
        evaluate_group(context, task, "final_fit", split, evaluation_dates, scale, edges)
        if digest(model_path) != model_hash:
            raise ValueError("model changed between historical periods")
        metrics[split] = digest(run/"metrics"/task["task_id"]/split/"complete.json")
    receipt = {"task": task, **{key: context[key] for key in ("code_hash", "environment_hash", "data_hash", "schema_hash")},
               "selection_lock_sha256": ready["selection_lock_sha256"], "final_model_sha256": model_hash,
               "final_metric_sha256": metrics, "same_model_for_both_periods": True}
    path = run/"completed"/f"{task['task_id']}.json"
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("final completion receipt changed")
    else:
        json_new(path, receipt)
