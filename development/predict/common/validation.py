"""Test and isolated smoke gates required before formal experiments."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pyarrow.parquet as pq
from .artifacts import shared, read_json, write_json, sha, stage_guard, config_fingerprint
from .dataset import consolidate, load_arrays
from .preprocessing import target_stats, prepare_input, scaled_targets
from .training import model_dir, Predictor
from .market import HORIZONS


def code_hashes(root):
    return {str(p.relative_to(Path(root))): sha(p) for p in sorted((Path(root)/"development/predict").rglob("*.py"))}


def verify(root, run_id):
    out = stage_guard(root, run_id)
    log = out/"experiment_tests.txt"
    with log.open("w") as f:
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "development/predict/tests", "-v"],
                                cwd=root, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"tests failed; inspect {log}")
    write_json(out/"tests_pass.json", {"passed": True, "code_sha256": code_hashes(root), "log_sha256": sha(log)})


def smoke(root, run_id, scheduler):
    out = stage_guard(root, run_id)
    tested = read_json(out/"tests_pass.json")
    assert tested["code_sha256"] == code_hashes(root), "code changed since tests"
    smoke_id = run_id+"_smoke"
    smoke_out = shared(root, smoke_id)
    smoke_out.mkdir(parents=True, exist_ok=False)
    for name in ("p0_pass.json", "alignment_policy.json"):
        shutil.copy2(out/name, smoke_out/name)
    with (out/"sample_counts.csv").open() as f:
        rows = list(csv.DictReader(f))
    days = {symbol: sorted({r["day"] for r in rows if r["symbol"]==symbol and int(r["full_history_and_all_labels"])>0})[:2]
            for symbol in HORIZONS}
    assert all(len(ds)==2 for ds in days.values())
    write_json(smoke_out/"smoke_design.json", {"parent_run_id": run_id, "days": days, "epochs": 2,
               "purpose": "shape, file and reload validation only; training days reused as validation; excluded from formal selection"})
    jobs = [{"kind": "dataset_day", "symbol": symbol, "day": day, "split": split}
            for symbol in HORIZONS for day in days[symbol] for split in ("train", "model_validation")]
    scheduler(smoke_id, jobs)
    for symbol in HORIZONS:
        for split in ("train", "model_validation"):
            consolidate(root, smoke_id, symbol, split)
        target_stats(root, smoke_id, symbol)
        prepare_input(root, smoke_id, symbol, "E5", 0.)
    scheduler(smoke_id, [{"kind": "train_model", "symbol": symbol, "method": method, "group": "E5", "decay": 0.,
                          "seed": 0, "max_epochs": 2} for symbol in HORIZONS for method in ("ridge", "mlp")])
    checks = []
    for symbol in HORIZONS:
        for method in ("ridge", "mlp"):
            folder = model_dir(root, smoke_id, symbol, method, "E5", 0.)
            p = Predictor(folder)
            x, y, _ = load_arrays(root, smoke_id, symbol, "model_validation", "E5", 0.)
            before = p.predict(x[:128])
            after = Predictor(folder).predict(x[:128])
            np.testing.assert_array_equal(before, after)
            assert before.shape==(128, 6) and np.isfinite(before).all()
            np.testing.assert_allclose(scaled_targets(y[:128], p.mean, p.scale)*p.scale+p.mean, y[:128], atol=1e-12)
            if method == "mlp":
                assert p.metadata["epochs"]<=2
            checks.append({"symbol": symbol, "method": method, "shape": list(before.shape), "reload_equal": True})
    from method.oracle_executor.experiment import run_experiment, output_dir
    run_experiment(root, smoke_id, "execution_validation", ["queue", "cross"],
                   lambda jobs: scheduler(smoke_id, jobs), days_override=days)
    for symbol in HORIZONS:
        for fill in ("queue", "cross"):
            folder = output_dir(root, smoke_id, symbol, "execution_validation", fill)
            rows = pq.read_table(folder/"parents.parquet").to_pylist()
            assert {r["side"] for r in rows}=={"BUY", "SELL"}
            assert {r["day"] for r in rows}==set(days[symbol])
            assert {r["algo"] for r in rows}=={"twap", "signal_off_v1", "oracle_v1"}
    write_json(out/"smoke_pass.json", {"passed": True, "smoke_run_id": smoke_id, "days": days,
               "prediction_checks": checks, "execution_fills": ["queue", "cross"], "execution_sides": ["BUY", "SELL"],
               "code_sha256": code_hashes(root), "config_fingerprint": config_fingerprint(root, run_id)})


def formal_guard(root, run_id):
    out = stage_guard(root, run_id)
    smoke_pass = read_json(out/"smoke_pass.json")
    assert smoke_pass["passed"] and smoke_pass["code_sha256"] == code_hashes(root)
    assert smoke_pass["config_fingerprint"] == config_fingerprint(root, run_id)
    initial = read_json(out/"code_manifest.json")
    for name in ("algos.py", "evaluate.py", "requirements.txt", "plan/plan1.md"):
        assert sha(Path(root)/name) == initial[name], f"protected file changed: {name}"
    evidence = {"code_sha256": code_hashes(root), "config_fingerprint": config_fingerprint(root, run_id),
                "data_manifest_sha256": sha(out/"data_manifest.json"), "smoke_pass_sha256": sha(out/"smoke_pass.json")}
    path = out/"formal_stage_frozen.json"
    if path.exists():
        assert read_json(path)==evidence, "formal experiment fingerprint changed"
    else:
        write_json(path, evidence)
