"""Reproducible P0 inspection and training-period alignment freeze. No model fitting."""
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from .labels import forward_labels
from .market import HORIZONS, NS, causal_state, read_day


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def code_hashes(root):
    paths = [root / n for n in ("AGENTS.md", "plan1.md", "plan2.md", "proposal.md", "algos.py", "evaluate.py", "requirements.txt")]
    dev = root / "development"
    paths += [p for p in dev.rglob("*") if p.is_file()
              and p.suffix in (".py", ".json", ".txt", ".md")
              and "runs" not in p.relative_to(dev).parts
              and ".venv" not in p.relative_to(dev).parts]
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(paths))}


def cpu_snapshot():
    return np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])


def preflight(root, run_id):
    out = root / "development/predict/runs/shared" / run_id
    out.mkdir(parents=True, exist_ok=False)
    versions = {p: importlib.metadata.version(p) for p in
                ("numpy", "polars", "pyarrow", "matplotlib", "scikit-learn", "joblib", "torch")}
    if versions["scikit-learn"] != "1.9.1":
        raise RuntimeError("plan requires scikit-learn==1.9.1")
    a = cpu_snapshot()
    time.sleep(1)
    d = cpu_snapshot()-a
    cpu = float(100 * (1-(d[3]+d[4])/d.sum()))
    import torch
    gpu = []
    for index in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(index)
        with torch.cuda.device(index):
            free, total = torch.cuda.mem_get_info()
        gpu.append({"index": index, "name": prop.name, "capability": list(torch.cuda.get_device_capability(index)),
                    "free_bytes": free, "total_bytes": total})
    candidates = [g for g in gpu if g["free_bytes"] > 15*2**30]
    if not candidates:
        raise RuntimeError("no GPU exceeds plan's 15 GiB free-memory threshold")
    device = max(candidates, key=lambda g: g["free_bytes"])["index"]
    # Tiny deterministic forward operation only: no model, loss, optimizer or training.
    with torch.cuda.device(device):
        x = torch.ones((16, 16), device=f"cuda:{device}")
        result = float((x @ x).sum().item())
        torch.cuda.synchronize()
        del x
        torch.cuda.empty_cache()
    assert result == 4096.0
    env = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
           "python": sys.version, "executable": sys.executable, "prefix": sys.prefix,
           "platform": platform.platform(), "packages": versions, "cpu_utilization_percent_sample": cpu,
           "meminfo": Path('/proc/meminfo').read_text(), "disk": dict(zip(("total", "used", "free"), shutil.disk_usage(root))),
           "torch_cuda": torch.version.cuda, "gpu": gpu, "gpu_check_device": device,
           "gpu_check_result": result, "nvidia_smi": subprocess.check_output(
               ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.free", "--format=csv"], text=True)}
    write_json(out / "environment.json", env)
    (out / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    cfgdir = root / "development/predict/configs"
    feature = json.loads((cfgdir / "feature_scan.json").read_text())
    training = json.loads((cfgdir / "first_round_training.json").read_text())
    for symbol, hs in HORIZONS.items():
        assert feature["symbols"][symbol]["horizons_seconds"] == list(hs)
    assert [r["input_dim"] for r in feature["representations"].values()] == [20, 40, 20, 40, 25, 65]
    assert feature["level_decay_values"] == [0, .2, .4, .6, .8]
    assert training["date_splits_inclusive"]["train"] == ["2022-07-22", "2024-12-31"]
    write_json(out / "config_snapshot.json", {"feature": feature, "training": training})
    with (root / "data/manifest.csv").open() as f:
        source = {(r["symbol"], r["day"]): r for r in csv.DictReader(f)}
    files = sorted((root / "data").glob("*/*.parquet"))
    actual_keys = {(p.parent.name, p.stem) for p in files}
    assert actual_keys == set(source), "data files differ from source manifest"
    required = {"datetime", "seq", "contract", "last", "volume", "turnover"} | {
        f"{s}{k}{suffix}" for s in "ab" for k in range(1, 6) for suffix in ("", "_v")}
    records = []
    for p in files:
        meta = pq.ParquetFile(p)
        r = source[p.parent.name, p.stem]
        assert set(meta.schema_arrow.names) == required, str(p)
        assert meta.metadata.num_rows == int(r["ticks"]), str(p)
        assert p.stat().st_size == int(r["bytes"]), str(p)
        records.append({"path": str(p.relative_to(root)), "symbol": p.parent.name,
                        "day": p.stem, "rows": meta.metadata.num_rows,
                        "bytes": p.stat().st_size, "sha256": digest(p),
                        "known_incomplete": p.parent.name == "ETF" and p.stem == "2022-09-02"})
    write_json(out / "data_manifest.json", {"source_sha256": digest(root / "data/manifest.csv"), "files": records})
    write_json(out / "code_manifest.json", code_hashes(root))
    write_json(out / "preflight_pass.json", {"passed": True, "files": len(records), "formal_training": False, "backtest": False})
    print(json.dumps({"preflight": "PASS", "files": len(records), "packages": versions, "gpu_test_device": device}), flush=True)


def update_hist(hist, values):
    vals, counts = np.unique(values, return_counts=True)
    hist.update({int(v): int(n) for v, n in zip(vals, counts)})


def nearest_rank(hist, p):
    goal = math.ceil(p*sum(hist.values()))
    cumulative = 0
    for value, count in sorted(hist.items()):
        cumulative += count
        if cumulative >= goal:
            return value
    raise ValueError("empty histogram")


def freeze_alignment(root, run_id):
    out = root / "development/predict/runs/shared" / run_id
    assert (out / "preflight_pass.json").is_file(), "preflight required"
    assert not (out / "p0_pass.json").exists(), "run already frozen"
    assert json.loads((out / "code_manifest.json").read_text()) == code_hashes(root), "code/config changed after preflight"
    data = json.loads((out / "data_manifest.json").read_text())
    # Verify all source bytes remain unchanged; only training-period books are loaded below.
    for r in data["files"]:
        assert digest(root / r["path"]) == r["sha256"], r["path"]
    train = [r for r in data["files"] if "2022-07-22" <= r["day"] <= "2024-12-31"]
    hist = {s: {h: Counter() for h in hs} for s, hs in HORIZONS.items()}
    intervals = {s: Counter() for s in HORIZONS}
    anchors = Counter()
    daily = []
    for i, r in enumerate(train):
        s = r["symbol"]
        sessions, stats = read_day(root/r["path"], s)
        item = {"symbol": s, "day": r["day"], **stats, "invalid_l1": 0,
                "invalid_required_depth": 0, "history_ready_required_depth": 0, "gap_breaks": 0,
                "known_incomplete": r["known_incomplete"]}
        for session in sessions:
            state = causal_state(session)
            deep = causal_state(session, 5 if s == "ETF" else 1)
            labels = forward_labels(session)
            anchors[s] += int(state["valid"].sum())
            item["invalid_l1"] += int((~state["valid"]).sum())
            item["invalid_required_depth"] += int((~deep["valid"]).sum())
            item["history_ready_required_depth"] += int(deep["history_ready"].sum())
            dt = np.diff(session.ts)
            update_hist(intervals[s], dt)
            item["gap_breaks"] += int((dt > (2 if s == "IM" else 4)*NS).sum())
            for j, h in enumerate(HORIZONS[s]):
                update_hist(hist[s][h], labels["alignment_delay_ns"][:, j][labels["valid_mask"][:, j]])
        daily.append(item)
        if (i+1) % 100 == 0:
            print(f"alignment inspection {i+1}/{len(train)} training days", flush=True)
    policy = {"method": "min(nearest_rank_P99_delay_ns,horizon_ns/10)",
              "fit_dates_inclusive": ["2022-07-22", "2024-12-31"], "tolerance_ns": {}}
    report = []
    for s, hs in HORIZONS.items():
        policy["tolerance_ns"][s] = {}
        for h in hs:
            counts = hist[s][h]
            assert counts, f"no candidates: {s}/{h}"
            eps = min(nearest_rank(counts, .99), h*NS//10)
            retained = sum(n for delay, n in counts.items() if delay <= eps)
            assert retained, f"no accepted labels: {s}/{h}"
            policy["tolerance_ns"][s][str(h)] = eps
            row = {"symbol": s, "horizon_seconds": h, "valid_anchors": anchors[s],
                   "matched_candidates": sum(counts.values()), "no_match": anchors[s]-sum(counts.values()),
                   "exact_matches": counts[0], "epsilon_ns": eps, "accepted": retained,
                   "retention_of_candidates": retained/sum(counts.values()),
                   "retention_of_anchors": retained/anchors[s], "maximum_delay_ns": max(counts)}
            row.update({f"p{p}_delay_ns": nearest_rank(counts, p/100) for p in (50, 90, 95, 99)})
            report.append(row)
    write_csv(out / "alignment_report.csv", report)
    interval_report = [{"symbol": s, "interval_count": sum(c.values()),
                        **{f"p{p}_seconds": nearest_rank(c, p/100)/NS for p in (50, 90, 95, 99)},
                        "max_seconds": max(c)/NS} for s, c in intervals.items()]
    write_csv(out / "interval_report.csv", interval_report)
    # Second pass measures common full-label/history coverage; no training samples or models are built.
    for item, r in zip(daily, train):
        s = r["symbol"]
        item.update(all_labels_valid=0, full_history_and_all_labels=0, repeated_adjacent_targets=0)
        for session in read_day(root/r["path"], s)[0]:
            labels = forward_labels(session, policy["tolerance_ns"][s])
            all_ok = labels["valid_mask"].all(axis=1)
            history = causal_state(session, 5 if s == "ETF" else 1)["history_ready"]
            item["all_labels_valid"] += int(all_ok.sum())
            item["full_history_and_all_labels"] += int((all_ok & history).sum())
            pair_ok = labels["valid_mask"][:, :-1] & labels["valid_mask"][:, 1:]
            equal = labels["matched_time_ns"][:, :-1] == labels["matched_time_ns"][:, 1:]
            item["repeated_adjacent_targets"] += int((pair_ok & equal).sum())
    write_csv(out / "sample_counts.csv", daily)
    for s in HORIZONS:
        assert sum(d["full_history_and_all_labels"] for d in daily if d["symbol"] == s) > 0, s
    # All tests must pass before any config is frozen. These tests never train or backtest.
    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                            str(root/"development/predict/tests"), "-p", "test_p0.py", "-v"],
                           cwd=root, capture_output=True, text=True)
    (out / "p0_tests.txt").write_text(tests.stdout+tests.stderr)
    if tests.returncode:
        raise RuntimeError("P0 interface tests failed; inspect p0_tests.txt")
    cfgdir = root / "development/predict/configs"
    assert not (cfgdir / "alignment_policy.json").exists(), "refuse overwrite of frozen alignment policy"
    policy["data_manifest_sha256"] = digest(out / "data_manifest.json")
    policy["run_id"] = run_id
    write_json(out / "alignment_policy.json", policy)
    write_json(cfgdir / "alignment_policy.json", policy)
    training_path = cfgdir / "first_round_training.json"
    training = json.loads(training_path.read_text())
    assert training["samples"]["label_alignment_tolerance_seconds"] is None
    training["samples"]["label_alignment_tolerance_seconds"] = {
        s: {h: eps/NS for h, eps in vals.items()} for s, vals in policy["tolerance_ns"].items()}
    write_json(training_path, training)
    write_json(out / "frozen_config_snapshot.json", {p.name: json.loads(p.read_text()) for p in cfgdir.glob("*.json")})
    write_json(out / "frozen_code_manifest.json", code_hashes(root))
    checks = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
    write_json(out / "p0_pass.json", {"passed": True, "run_id": run_id, "artifacts_sha256": checks,
                                      "training_days_inspected": len(train), "formal_training": False, "backtest": False})
    print(json.dumps({"P0": "PASS", "training_days": len(train), "tolerance_ns": policy["tolerance_ns"]}), flush=True)
