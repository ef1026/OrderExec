"""One process-wide task budget shared by concurrent prediction and execution commands."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .artifacts import shared, write_json, read_json

TIERS = [1, 2, 4, 8, 16, 32]


def snapshot():
    a = np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    time.sleep(.2)
    b = np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    d = b-a
    cpu = float(100*(1-(d[3]+d[4])/d.sum()))
    memory = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    gpu = {int(line.split(',')[0]): int(line.split(',')[1]) for line in raw.splitlines()}
    return {"time": time.time(), "cpu_percent": cpu, "memory_available": memory, "gpu_free_mib": gpu}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def run_jobs(root, run_id, jobs):
    folder = shared(root, run_id)/"scheduling"
    folder.mkdir(exist_ok=True)
    state_path = folder/"budget.json"
    lock_path = folder/"budget.lock"
    owner = str(os.getpid())
    pending, running = list(jobs), {}
    results = []
    while pending or running:
        snap = snapshot()
        with lock_path.open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read_json(state_path) if state_path.exists() else {
                "tier": 1, "active": {}, "completed": 0, "last_change": time.time(), "tier_completed": 0}
            for pid, rec in list(state["active"].items()):
                if not alive(int(pid)):
                    # A missing process is not proof of success: its owning coordinator must record completion.
                    state["active"].pop(pid)
            for pid, (process, job, log) in list(running.items()):
                code = process.poll()
                if code is not None:
                    log.close()
                    state["active"].pop(str(pid), None)
                    running.pop(pid)
                    if code:
                        write_json(state_path, state)
                        raise RuntimeError(f"worker failed ({code}): {job}; inspect scheduling logs")
                    state["completed"] += 1
                    state["tier_completed"] += 1
                    results.append(job)
            used_gpu = {v["gpu"] for v in state["active"].values() if v["gpu"] is not None}
            healthy = snap["cpu_percent"] <= 90 and snap["memory_available"] > 8*2**30 and all(
                snap["gpu_free_mib"].get(g, 0) > 15360 for g in used_gpu)
            reason = "steady"
            if not healthy:
                old = state["tier"]
                state["tier"] = TIERS[max(0, TIERS.index(old)-1)]
                state["last_change"], state["tier_completed"] = time.time(), 0
                reason = "resource_backoff"
            elif state["tier_completed"] >= state["tier"] and time.time()-state["last_change"] >= 10 and state["tier"] < 32:
                state["tier"] = TIERS[TIERS.index(state["tier"])+1]
                state["last_change"], state["tier_completed"] = time.time(), 0
                reason = "stable_tier_probe"
            free_memory = snap["memory_available"]
            if healthy:
                while pending and len(state["active"]) < state["tier"] and free_memory > 8*2**30:
                    task = dict(pending[0])
                    gpu = None
                    if task["kind"] == "train_model" and task["method"] == "mlp":
                        # Reserve 2 GiB above threshold while the previous task is loading.
                        reserved = {g: sum(r.get("reserved_gpu_mib", 0) for r in state["active"].values()
                                          if r["gpu"] == g and time.time()-r["started"] < 30)
                                    for g in snap["gpu_free_mib"]}
                        choices = {g: free-reserved[g] for g, free in snap["gpu_free_mib"].items() if free-reserved[g] > 15360+2048}
                        if not choices:
                            break
                        gpu = max(choices, key=choices.get)
                    pending.pop(0)
                    task["device"] = "cpu" if gpu is None else f"cuda:{gpu}"
                    identity = f"{owner}_{len(results)+len(running)}_{time.time_ns()}"
                    task_path = folder/f"{identity}.json"
                    write_json(task_path, task)
                    log = (folder/f"{identity}.log").open('w')
                    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "POLARS_MAX_THREADS": "1"}
                    process = subprocess.Popen([sys.executable, str(Path(root)/"development/predict/run.py"),
                                                "worker", "--run-id", run_id, "--task", str(task_path)],
                                               cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                    running[process.pid] = process, task, log
                    state["active"][str(process.pid)] = {"owner": owner, "gpu": gpu, "started": time.time(),
                                                        "reserved_gpu_mib": 2048 if gpu is not None else 0,
                                                        "task": task}
                    free_memory -= 4*2**30
            peaks = {}
            for pid in state["active"]:
                p = Path('/proc')/pid/'status'
                if p.exists():
                    peaks[pid] = {line.split(':')[0]: line.split(':')[1].strip() for line in p.read_text().splitlines()
                                  if line.startswith(('VmRSS:', 'VmHWM:'))}
            with (folder/'resource_history.jsonl').open('a') as f:
                f.write(json.dumps({**snap, "tier": state["tier"], "active": len(state["active"]),
                                    "participating_gpu": sorted(used_gpu), "peaks": peaks, "reason": reason})+'\n')
            write_json(state_path, state)
        if running:
            time.sleep(1)
        elif pending:
            time.sleep(5)
    return results
