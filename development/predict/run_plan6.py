"""Frozen plan6 development runner; resource preflight is required before launch."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from .common.plan6_registry import registrations, verify_registry, FOLDS, NEURAL
from .common.plan6_storage import digest, fingerprint, json_new, verify_partition
from .common.plan6_resources import resource_observations

GIB = 1024**3


def calendar(context, symbol, interval):
    return [day for day in context["calendars"][symbol] if interval[0] <= day <= interval[1]]


def scales(context, task):
    result = {}
    for stage in ("inner_train", "outer_refit"):
        path = Path(context["output_run"])/"scales"/f"{task['symbol']}_fold{task['fold']}_{stage}.json"
        record = json.loads(path.read_text())
        if record["dates"] != calendar(context, task["symbol"], FOLDS[task["fold"]][stage]):
            raise ValueError("frozen evaluation scale date mismatch")
        result[stage] = record["scale"]["std"]
    return result


def work(context, task):
    import torch
    from .common.plan6_train import fit_group
    from .common.plan6_predict import inner_calibration, evaluate_group
    torch.set_num_threads(2)
    context = {**context, "device": "cuda:0" if task["family"] in NEURAL else "cpu"}
    split = FOLDS[task["fold"]]
    dates = {name: calendar(context, task["symbol"], interval) for name, interval in split.items()}
    if not all(dates.values()) or dates["inner_train"][-1] >= dates["inner_valid"][0] or dates["outer_refit"][-1] >= dates["outer_eval"][0]:
        raise ValueError("invalid forward chronology")
    scale = scales(context, task)
    selected = fit_group(context, task, "inner_fit", dates["inner_train"], dates["inner_valid"], scale["inner_train"])
    edges = inner_calibration(context, task, dates["inner_valid"])
    fit_group(context, task, "outer_refit", dates["outer_refit"], [], scale["outer_refit"], selected)
    evaluate_group(context, task, "outer_refit", "outer_eval", dates["outer_eval"], scale["outer_refit"], edges)
    path = Path(context["output_run"])/"completed"/f"{task['task_id']}.json"
    receipt = {"task": task, "code_hash": context["code_hash"], "environment_hash": context["environment_hash"],
               "data_hash": context["data_hash"], "schema_hash": context["schema_hash"],
               "artifacts": {kind: digest(Path(context["output_run"])/kind/task["task_id"]/stage/"complete.json")
                             for kind, stage in (("models", "inner_fit"), ("metrics", "outer_eval"))}}
    # Record both model-stage hashes without dictionary-key aliasing.
    receipt["outer_model_sha256"] = digest(Path(context["output_run"])/"models"/task["task_id"]/"outer_refit/complete.json")
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("completed task receipt changed")
    else:
        json_new(path, receipt)


def freeze(root, cache_run, output, preflight):
    from .common.plan6_population import evaluation_scale
    from .common.plan6_legacy import reference_inventory
    root, cache_run, output = map(lambda p: Path(p).resolve(), (root, cache_run, output))
    admission = json.loads(Path(preflight).read_text())
    if not admission.get("passed") or not admission.get("measured_capacity") or not admission.get("preprocessing_decision_resolved"):
        raise ValueError("formal freeze requires measured capacity and a resolved preprocessing decision")
    if admission["plan_sha256"] != digest(root/"plan/plan6.md"):
        raise ValueError("capacity admission refers to another plan")
    output.mkdir(parents=True, exist_ok=False)
    tasks = registrations()
    for name in ("models", "predictions", "metrics", "completed", "scales", "logs", "scheduling", "audit", "references"):
        (output/name).mkdir()
    base = root/"development/predict"
    sources = list(base.glob("*.py"))+[p for part in ("common", "method", "tests") for p in (base/part).rglob("*.py")]
    code = {str(p.relative_to(root)): digest(p) for p in sources}
    for name in code:
        target = output/"source"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/name, target)
    receipt = json.loads((cache_run/"audit/cache_development_01.json").read_text())
    verified = json.loads((cache_run/"audit/cache_development_verified_01.json").read_text())
    context = {"root": str(root), "cache_run": str(cache_run), "output_run": str(output),
               "schema_hash": receipt["schema_hash"], "code_hash": fingerprint(code),
               "environment_hash": digest(cache_run/"audit/environment_01.json"),
               "data_hash": digest(cache_run/"audit/data_01/complete.json"),
               "cache_verification_sha256": digest(cache_run/"audit/cache_development_verified_01.json"),
               "smoke": False, "prediction_batch_size": 1024,
               "prediction_storage": admission.get("prediction_storage", "disk"),
               "calendars": {s: sorted(p["day"] for p in receipt["partitions"] if p["symbol"] == s) for s in ("IM", "ETF")}}
    if (len(receipt["partitions"]) != 1188 or not verified.get("passed") or verified.get("verified_partitions") != 1188
            or verified.get("schema_hash") != receipt["schema_hash"]):
        raise ValueError("incomplete development cache admission")
    json_new(output/"context.json", context)
    json_new(output/"code_manifest.json", code)
    json_new(output/"registry.json", tasks)
    json_new(output/"registry_counts.json", verify_registry(tasks))
    json_new(output/"scheduling/admission.json", admission)
    shutil.copy2(root/"plan/plan6.md", output/"plan6_snapshot.md")
    shutil.copy2(cache_run/"audit/environment_01.json", output/"environment.json")
    shutil.copy2(cache_run/"audit/data_01/complete.json", output/"data_manifest.json")
    shutil.copy2(cache_run/"audit/data_01/days.jsonl", output/"data_days.jsonl")
    json_new(output/"references/inventory.json", reference_inventory(root, cache_run/"audit/references_isolated_01/complete.json"))
    for symbol in ("IM", "ETF"):
        for fold, split in FOLDS.items():
            for stage in ("inner_train", "outer_refit"):
                dates = calendar(context, symbol, split[stage])
                scale = evaluation_scale(cache_run, context["schema_hash"], symbol, dates)
                json_new(output/"scales"/f"{symbol}_fold{fold}_{stage}.json", {"dates": dates, "scale": scale.record()})
    frozen = [output/name for name in ("context.json", "code_manifest.json", "registry.json", "registry_counts.json",
              "plan6_snapshot.md", "environment.json", "data_manifest.json", "data_days.jsonl", "scheduling/admission.json", "references/inventory.json")]
    frozen += list((output/"scales").glob("*.json"))
    json_new(output/"freeze.complete.json", {"files": {str(path.relative_to(output)): digest(path) for path in frozen}})
    return context


def host_memory():
    values = {line.split(":")[0]: int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()}
    return values["MemTotal"], values["MemAvailable"]


def verify_environment(path):
    import hashlib
    import importlib.metadata
    record = json.loads(Path(path).read_text())
    if sys.version != record["python"]:
        raise ValueError("frozen Python version changed")
    for name, specification in record["packages"].items():
        distribution = importlib.metadata.distribution(name)
        records = [p for p in distribution.files if str(p).endswith(".dist-info/RECORD")]
        if distribution.version != specification["version"] or len(records) != 1:
            raise ValueError(f"frozen package version changed: {name}")
        # environment_01 captured importlib.metadata text (universal newlines),
        # so compare the same representation rather than raw wheel CRLF bytes.
        record_hash = hashlib.sha256(distribution.read_text("RECORD").encode()).hexdigest()
        if record_hash != specification["distribution_record_sha256"]:
            raise ValueError(f"frozen package record changed: {name}")


def verify_code(run):
    manifest = json.loads((run/"code_manifest.json").read_text())
    for name, value in manifest.items():
        if digest(run/"source"/name) != value:
            raise ValueError(f"frozen source changed: {name}")
    return fingerprint(manifest)


def verify_static(run):
    record = json.loads((Path(run)/"freeze.complete.json").read_text())
    for name, expected in record["files"].items():
        if digest(Path(run)/name) != expected:
            raise ValueError(f"frozen run configuration changed: {name}")


def validate_completed(run, context, task):
    path = run/"completed"/f"{task['task_id']}.json"
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    if receipt["task"] != task or any(receipt[key] != context[key] for key in ("code_hash", "environment_hash", "data_hash", "schema_hash")):
        raise ValueError("completed task identity mismatch")
    final = task["fold"] == "final"
    if final and receipt["selection_lock_sha256"] != digest(run/"selection.lock.json"):
        raise ValueError("completed final task used a different selection lock")
    model_stages = (("final_fit", receipt["final_model_sha256"]),) if final else (
        ("inner_fit", receipt["artifacts"]["models"]), ("outer_refit", receipt["outer_model_sha256"]))
    for stage, expected in model_stages:
        folder = run/"models"/task["task_id"]/stage
        if digest(folder/"complete.json") != expected:
            raise ValueError("completed model manifest changed")
        meta = verify_partition(folder)
        members = json.loads((folder/meta["attempt"]/"members.json").read_text())["members"]
        for name, record in members.items():
            if digest(folder/name/"complete.json") != record["manifest_sha256"]:
                raise ValueError("completed member manifest changed")
            verify_partition(folder/name)
    metric_stages = receipt["final_metric_sha256"] if final else {"outer_eval": receipt["artifacts"]["metrics"]}
    if final and set(metric_stages) != {"historical_2025", "historical_2026"}:
        raise ValueError("final task lacks one historical period")
    for split, expected in metric_stages.items():
        folder = run/"metrics"/task["task_id"]/split
        if digest(folder/"complete.json") != expected:
            raise ValueError("completed metrics manifest changed")
        meta = verify_partition(folder)
        for day, expected in meta["identity"]["prediction_manifests"].items():
            path = run/"predictions"/task["task_id"]/split/task["symbol"]/day
            if digest(path/"complete.json") != expected:
                raise ValueError("completed prediction manifest changed")
            verify_partition(path)
    return True


def gpu_available(index, reservation):
    result = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=10, check=True)
    total, free = [int(value.strip())*1024**2 for value in result.stdout.strip().split(",")]
    return free-reservation >= .2*total


def core_runtime(run, scope, path):
    settings = json.loads(Path(path).read_text())
    allowed = {"cpu_workers", "task_ram_reservation_bytes", "task_write_reservation_bytes", "final_preparation_reservation_bytes"}
    if (settings["original_registry_sha256"] != digest(run/"registry.json")
            or settings["core_registry_sha256"] != digest(scope/"registry.json")
            or set(settings["admission_overrides"])-allowed):
        raise ValueError("Core policy changed registry or a protected setting")
    if settings["gpu_slots_per_device"] not in (2, 3, 4) or not 128*GIB <= settings["ram_budget_bytes"] <= 224*GIB:
        raise ValueError("Core resource policy exceeds the staged limit")
    overrides = settings["admission_overrides"]
    if not 1 <= overrides["cpu_workers"] <= 16 or overrides["final_preparation_reservation_bytes"] != 0:
        raise ValueError("Invalid core CPU or preparation reservation")
    if (set(overrides["task_ram_reservation_bytes"]) != {"table", "sequence_or_flat"}
            or set(overrides["task_write_reservation_bytes"]) != {"forest", "other"}
            or min(overrides["task_ram_reservation_bytes"].values()) < 6*GIB
            or overrides["task_ram_reservation_bytes"]["sequence_or_flat"] < 20*GIB
            or overrides["task_write_reservation_bytes"]["forest"] < 4*GIB
            or overrides["task_write_reservation_bytes"]["other"] < 2*GIB):
        raise ValueError("Core reservations below the measured/structural admission floors")
    for evidence in settings["evidence"]:
        if digest(evidence["path"]) != evidence["sha256"] or not json.loads(Path(evidence["path"]).read_text())["passed"]:
            raise ValueError("Core runtime evidence changed")
    if not settings["evidence"]:
        raise ValueError("Core resource changes require verification evidence")
    return settings


def scoped_development_tasks(run, scope, original):
    tasks = json.loads((scope/"registry.json").read_text())
    source = {t["task_id"]: t for t in original}
    stage_path = scope/"stage.json"
    kind, expected = "core162", 162
    if stage_path.exists():
        stage = json.loads(stage_path.read_text())
        if stage["scope"] != "supplemental24":
            raise ValueError("Unknown development scope")
        selection_path = Path(stage["selection_path"])
        if digest(selection_path) != stage["selection_sha256"]:
            raise ValueError("Supplemental selection fingerprint changed")
        selection = json.loads(selection_path.read_text())
        if (selection["core_development_groups"] != 162 or selection["supplemental_groups"] != 24
                or selection["historical_periods_used_for_selection"]
                or tasks != selection["supplemental_registry"]
                or len(selection["completed_receipts"]) != 162):
            raise ValueError("Supplemental queue requires complete frozen core selection")
        for key, expected_hash in selection["completed_receipts"].items():
            if digest(run/"completed"/f"{key}.json") != expected_hash:
                raise ValueError("Core completion evidence changed")
        kind, expected = "supplemental24", 24
    if (len(tasks) != expected or len({t["task_id"] for t in tasks}) != expected
            or any(source.get(t["task_id"]) != t for t in tasks)):
        raise ValueError("Scoped tasks must be unchanged identities from the frozen registry")
    return tasks, kind


def schedule(run, phase="development", runtime_policy=None, core_scope=None):
    run = Path(run).resolve()
    verify_static(run)
    context = json.loads((run/"context.json").read_text())
    verify_environment(run/"environment.json")
    if verify_code(run) != context["code_hash"]:
        raise ValueError("context/source fingerprint mismatch")
    admission = json.loads((run/"scheduling/admission.json").read_text())
    slots_per_gpu, bind_cpu, policy = 1, False, None
    ram_budget = 128*GIB
    if core_scope is not None:
        if phase not in ("development", "final") or runtime_policy is not None:
            raise ValueError("Core scope uses its separately registered resource policy")
        core_scope = Path(core_scope).resolve()
        settings = core_runtime(run, core_scope, core_scope/"runtime.json")
        core_runtime_hash = digest(core_scope/"runtime.json")
        admission = {**admission, **settings["admission_overrides"]}
        slots_per_gpu, bind_cpu = settings["gpu_slots_per_device"], True
        ram_budget = settings["ram_budget_bytes"]
    if runtime_policy is not None:
        policy = json.loads(Path(runtime_policy).read_text())
        if set(policy) != {"base_admission_sha256", "gpu_slots_per_device", "worker_cpu_affinity", "evidence"}:
            raise ValueError("runtime policy may only change GPU slots and CPU affinity")
        if policy["base_admission_sha256"] != digest(run/"scheduling/admission.json"):
            raise ValueError("runtime policy refers to a different frozen admission")
        slots_per_gpu, bind_cpu = policy["gpu_slots_per_device"], policy["worker_cpu_affinity"]
        if type(slots_per_gpu) is not int or slots_per_gpu not in (1, 2) or type(bind_cpu) is not bool:
            raise ValueError("unverified runtime concurrency")
        if not policy["evidence"]:
            raise ValueError("runtime concurrency needs measured evidence")
        for item in policy["evidence"]:
            if digest(item["path"]) != item["sha256"] or not json.loads(Path(item["path"]).read_text()).get("passed"):
                raise ValueError("runtime concurrency evidence changed")
    if not 1 <= admission["cpu_workers"] <= min(32, int(.75*os.cpu_count())//4):
        raise ValueError("CPU workers exceed the registered process/thread budget")
    if phase == "development":
        tasks = json.loads((run/"registry.json").read_text())
        verify_registry(tasks)
        if core_scope is not None:
            tasks, scope_kind = scoped_development_tasks(run, core_scope, tasks)
    elif phase == "final":
        from .common.plan6_final import final_entries
        tasks = [entry["task"] for entry in final_entries(run)]
        if core_scope is not None:
            stage = json.loads((core_scope/"stage.json").read_text())
            if (stage["scope"] != "final14" or len(tasks) != 14
                    or tasks != json.loads((core_scope/"registry.json").read_text())
                    or stage["selection_lock_sha256"] != digest(run/"selection.lock.json")):
                raise ValueError("Final scope differs from the frozen fourteen-group registry")
            scope_kind = "final14"
        if not (run/"audit/final_ready.json").exists():
            raise ValueError("final preparation is not complete")
    else:
        raise ValueError("unknown experiment phase")
    gpu_indices = admission.get("gpu_indices", [admission["gpu_index"]])
    if not gpu_indices or len(set(gpu_indices)) != len(gpu_indices):
        raise ValueError("GPU allocation requires distinct physical devices")
    cpu_slots = None
    if bind_cpu:
        if shutil.which("taskset") is None:
            raise RuntimeError("CPU affinity requires taskset")
        cores = sorted(os.sched_getaffinity(0))
        required = 4*(admission["cpu_workers"]+len(gpu_indices)*slots_per_gpu)
        if len(cores) < required:
            raise ValueError("not enough allowed CPUs for disjoint worker affinity")
        cpu_slots = [cores[i:i+4] for i in range(0, required, 4)]
    # Interleave queue, family and symbol, keeping every family eligible immediately.
    tasks.sort(key=lambda t: (t["seed"], t["fold"], t.get("owner_queue", "final"), t["config"], t["pack"], t["mode"], t["window"], t["family"], t["symbol"]))
    if core_scope is not None:
        tasks.sort(key=lambda t: (0 if t["family"] == "ridge" else 1 if (t["mode"],t["window"]) == ("T1","W0") else 2,
                                  t["fold"], t["family"], t["symbol"], t["mode"], t["window"]))
    pending = [t for t in tasks if not validate_completed(run, context, t)]
    active, failures = {}, []
    attempt = time.time_ns()
    lock = run/"scheduling/scheduler.lock"
    if lock.exists():
        owner = json.loads(lock.read_text())
        try:
            os.kill(owner["pid"], 0)
        except ProcessLookupError:
            lock.rename(run/"scheduling"/f"abandoned_scheduler_{attempt}.json")
        else:
            raise RuntimeError("a scheduler is already running")
    json_new(lock, {"pid": os.getpid(), "started_ns": attempt})
    if policy is not None:
        json_new(run/"scheduling"/f"runtime_policy_{attempt}.json", {
            "policy": policy, "policy_sha256": digest(runtime_policy),
            "scheduler_source_sha256": digest(__file__), "frozen_worker_code_hash": context["code_hash"],
            "worker_cpu_slots": cpu_slots, "ram_budget_bytes": 128*GIB})
    if core_scope is not None:
        json_new(run/"scheduling"/f"core_policy_{attempt}.json", {
            "scope": str(core_scope), "scope_registry_sha256": digest(core_scope/"registry.json"),
            "runtime_sha256": digest(core_scope/"runtime.json"), "settings": settings,
            "scheduler_source_sha256": digest(__file__), "frozen_worker_code_hash": context["code_hash"],
            "worker_cpu_slots": cpu_slots, "ram_budget_bytes": ram_budget})
    log = (run/"scheduling"/f"resources_{attempt}.jsonl").open("x")
    last_record = 0.
    try:
        while pending or active:
            pointer = None if core_scope is None else core_scope/"runtime.current.json"
            if pointer is not None and pointer.exists():
                revision = json.loads(pointer.read_text())
                candidate = core_scope/revision["filename"]
                if Path(revision["filename"]).name != revision["filename"] or digest(candidate) != revision["sha256"]:
                    raise ValueError("Core runtime revision fingerprint changed")
                if revision["sha256"] != core_runtime_hash:
                    updated = core_runtime(run, core_scope, candidate)
                    changes = updated["admission_overrides"]
                    if (changes["cpu_workers"] < admission["cpu_workers"] or updated["gpu_slots_per_device"] < slots_per_gpu
                            or updated["ram_budget_bytes"] < ram_budget):
                        raise ValueError("Live core expansion cannot shrink occupied resource limits")
                    required = 4*(changes["cpu_workers"]+len(gpu_indices)*updated["gpu_slots_per_device"])
                    if len(cores) < required:
                        raise ValueError("Insufficient disjoint CPU cores for runtime expansion")
                    admission.update(changes)
                    slots_per_gpu, ram_budget = updated["gpu_slots_per_device"], updated["ram_budget_bytes"]
                    cpu_slots = [cores[i:i+4] for i in range(0, required, 4)]
                    core_runtime_hash = revision["sha256"]
                    json_new(core_scope/f"runtime_applied_{time.time_ns()}.json", {
                        "runtime_sha256": core_runtime_hash, "settings": updated,
                        "active_tasks_preserved": list(active), "worker_cpu_slots": cpu_slots})
            for key, item in list(active.items()):
                code = item["process"].poll()
                if code is not None:
                    item["stream"].close()
                    if code:
                        failures.append({"task_id": key, "exit_code": code, "log": item["log"]})
                    del active[key]
            total, available = host_memory()
            reserves = sum(item["ram"] for item in active.values())
            cpu_active = sum(not item["gpu"] for item in active.values())
            busy_gpu = {item["gpu_index"] for item in active.values() if item["gpu"]}
            gpu_headroom = {index: gpu_available(index, 0 if index in busy_gpu else slots_per_gpu*admission["gpu_reservation_bytes"]) for index in gpu_indices}
            free_gpu = [index for index in gpu_indices
                        if gpu_available(index, slots_per_gpu*admission["gpu_reservation_bytes"])
                        for _ in range(slots_per_gpu-sum(item["gpu_index"] == index for item in active.values()))]
            for key, item in active.items():
                if item["gpu"] and not gpu_headroom[item["gpu_index"]]:
                    item["process"].terminate()
                    failures.append({"task_id": key, "gpu_headroom_stop": item["gpu_index"], "time_ns": time.time_ns()})
            for task in list(pending):
                # This installed XGBoost build initializes CUDA for multiclass
                # intercepts even with device=cpu. Reserve a GPU slot solely for
                # that runtime context; work() still trains these trees on CPU.
                gpu = task["family"] in NEURAL or (admission.get("xgboost_cpu_cuda_context", False)
                      and task["family"] == "xgboost" and task["mode"] == "T3")
                ram = admission["task_ram_reservation_bytes"]["sequence_or_flat" if task["sequence"] else "table"]
                disk = admission["task_write_reservation_bytes"]["forest" if task["family"] in ("random_forest", "extra_trees") else "other"]
                if (gpu and not free_gpu) or (not gpu and cpu_active >= admission["cpu_workers"]) or reserves+ram > ram_budget:
                    continue
                if available-reserves-ram < .2*total or os.getloadavg()[0] > .75*os.cpu_count():
                    continue
                placement_file = run/"scheduling"/f"placement_{task['task_id']}.json"
                future_cache = 0 if (run/"audit/final_ready.json").exists() else admission.get("final_preparation_reservation_bytes", 0)
                options = [(str(run), 10*GIB+future_cache), (admission["archive_root"], admission["archive_free_floor_bytes"])]
                if placement_file.exists():
                    old = json.loads(placement_file.read_text())
                    options = [(old["root"], old["floor"])]
                placement = None
                for path, floor in options:
                    reserved = sum(item["disk"] for item in active.values() if item["storage_root"] == path)
                    if shutil.disk_usage(path).free-reserved-disk >= floor:
                        placement = {"root": path, "floor": floor}
                        break
                if placement is None:
                    continue
                if not placement_file.exists():
                    if placement["root"] != str(run):
                        target = Path(placement["root"])/run.name/task["task_id"]
                        for kind in ("models", "predictions", "metrics"):
                            (target/kind).mkdir(parents=True, exist_ok=False)
                            (run/kind/task["task_id"]).symlink_to(target/kind, target_is_directory=True)
                    json_new(placement_file, placement)
                logfile = run/"logs"/f"{task['task_id']}_{attempt}.txt"
                stream = logfile.open("x")
                physical_gpu = free_gpu.pop(0) if gpu else None
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if physical_gpu is None else str(physical_gpu), "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                       "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(run/"source")}
                stream.write(json.dumps({"task_id": task["task_id"], "phase": phase, "physical_gpu_index": physical_gpu,
                                         "ram_reservation_bytes": ram, "disk_reservation_bytes": disk})+"\n")
                stream.flush()
                cpu_slot = None
                command = [sys.executable, "-m", "development.predict.run_plan6", "worker", "--run", str(run), "--phase", phase, "--task", task["task_id"]]
                if core_scope is not None and phase == "final":
                    command = [sys.executable, str(core_scope/"source/run_plan6_final_scope.py"),
                               "--action", "worker", "--run", str(run), "--scope", str(core_scope), "--task", task["task_id"]]
                if cpu_slots is not None:
                    cpu_slot = next(i for i in range(len(cpu_slots)) if i not in {v["cpu_slot"] for v in active.values()})
                    command = ["taskset", "-c", ",".join(map(str, cpu_slots[cpu_slot])), *command]
                    stream.write(json.dumps({"cpu_affinity": cpu_slots[cpu_slot]})+"\n")
                    stream.flush()
                process = subprocess.Popen(command,
                                           cwd=run/"source", env=env, stdout=stream, stderr=subprocess.STDOUT)
                active[task["task_id"]] = {"process": process, "stream": stream, "gpu": gpu, "gpu_index": physical_gpu, "ram": ram, "disk": disk,
                                           "storage_root": placement["root"], "log": str(logfile), "cpu_slot": cpu_slot}
                pending.remove(task)
                reserves += ram
                cpu_active += not gpu
            # Protect shared host memory and storage; failed jobs remain recoverable.
            archive_active = any(item["storage_root"] == admission["archive_root"] for item in active.values())
            if active and (available < .2*total or shutil.disk_usage(run).free < 12*GIB
                           or (archive_active and shutil.disk_usage(admission["archive_root"]).free < admission["archive_free_floor_bytes"]+2*GIB)):
                for item in active.values():
                    item["process"].terminate()
                failures.append({"resource_stop": True, "host_available_bytes": available, "time_ns": time.time_ns()})
                pending.clear()
            if time.monotonic()-last_record >= 15:
                observations = resource_observations(active)
                if active and observations.get("worker_rss_sum_bytes", 0) > ram_budget:
                    for item in active.values():
                        item["process"].terminate()
                    failures.append({"own_ram_budget_stop": True, "rss_bytes": observations["worker_rss_sum_bytes"], "time_ns": time.time_ns()})
                    pending.clear()
                log.write(json.dumps({"time_ns": time.time_ns(), "pending": len(pending), "active": list(active), "failures": len(failures),
                    "physical_gpu_assignment": {key: item["gpu_index"] for key, item in active.items()}, "gpu_headroom_ok": gpu_headroom,
                    "worker_cpu_affinity": {key: None if item["cpu_slot"] is None else cpu_slots[item["cpu_slot"]] for key, item in active.items()},
                    "host_available_bytes": available, "ram_reserved_bytes": reserves, "data1_free_bytes": shutil.disk_usage(run).free,
                    "archive_free_bytes": shutil.disk_usage(admission["archive_root"]).free, "observations": observations})+"\n")
                log.flush()
                last_record = time.monotonic()
            time.sleep(2)
        receipt = {"phase": phase, "completed": sum((run/"completed"/f"{task['task_id']}.json").exists() for task in tasks),
                   "expected": len(tasks), "failures": failures}
        if core_scope is not None:
            receipt.update(scope=scope_kind, scope_registry_sha256=digest(core_scope/"registry.json"))
        receipt["passed"] = receipt["completed"] == len(tasks) and not failures
        json_new(run/"scheduling"/f"finished_{attempt}.json", receipt)
        if not receipt["passed"]:
            raise RuntimeError("development coverage incomplete; preserved failures require review")
    finally:
        for item in active.values():
            item["process"].terminate()
            item["process"].wait()
            item["stream"].close()
        log.close()
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "schedule", "prepare-final", "compare-final", "compare-references", "benchmark-final", "worker"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--cache-run", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--runtime-policy", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--phase", choices=("development", "final"), default="development")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.root, args.cache_run, args.run, args.preflight)
    elif args.action == "schedule":
        schedule(args.run, args.phase, args.runtime_policy)
    elif args.action == "compare-final":
        from .common.plan6_comparison import analyze_final
        analyze_final(args.run)
    elif args.action == "compare-references":
        from .common.plan6_legacy import analyze_references
        analyze_references(args.run)
    elif args.action == "benchmark-final":
        from .common.plan6_latency import benchmark_final
        benchmark_final(args.run)
    elif args.action == "prepare-final":
        verify_static(args.run)
        verify_environment(args.run/"environment.json")
        context = json.loads((args.run/"context.json").read_text())
        if verify_code(args.run) != context["code_hash"]:
            raise ValueError("final preparation source changed")
        tasks = json.loads((args.run/"registry.json").read_text())
        verify_registry(tasks)
        if not all(validate_completed(args.run, context, task) for task in tasks):
            raise ValueError("final selection requires complete verified development coverage")
        admission = json.loads((args.run/"scheduling/admission.json").read_text())
        os.environ.update(CUDA_VISIBLE_DEVICES=str(admission["gpu_index"]), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        from .common.plan6_final import freeze_final_selection, prepare_final
        freeze_final_selection(context)
        prepare_final(context)
    else:
        verify_static(args.run)
        context = json.loads((args.run/"context.json").read_text())
        verify_environment(args.run/"environment.json")
        if verify_code(args.run) != context["code_hash"]:
            raise ValueError("worker source changed")
        try:
            if args.phase == "development":
                task = next(t for t in json.loads((args.run/"registry.json").read_text()) if t["task_id"] == args.task)
                work(context, task)
            else:
                from .common.plan6_final import final_entries, work_final
                entry = next(e for e in final_entries(args.run) if e["task"]["task_id"] == args.task)
                work_final(context, entry)
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
