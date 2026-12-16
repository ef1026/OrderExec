"""Freeze -> test -> smoke -> validation -> select -> evaluation -> report."""
import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[key] = "1"
ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "development").parent
sys.path.insert(0, str(ROOT))

from development.execution.experiment import (aggregate, dump, registry, run_day,
                                             select_candidates, sha, verify_partition)


def freeze(run):
    root = ROOT/"development/execution"
    out = root/"runs"/run
    config = json.loads((root/"configs/signal_twap.json").read_text())
    sources = [ROOT/"algos.py", ROOT/"evaluate.py", ROOT/"proposal2.md",
               ROOT/"development/predict/common/market.py", ROOT/"development/predict/common/labels.py",
               ROOT/config["alignment_policy"], root/"README.md", root/"requirements.txt", root/"configs/signal_twap.json"]
    sources += [p for p in root.rglob("*.py") if "runs" not in p.relative_to(root).parts]
    # Keep one path per source, preferring the historical import path for snapshots.
    sources = {p.resolve(): p for p in sorted(sources, key=lambda p: -len(p.parts))}.values()
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(sources))}
    data, jobs = {}, {}
    for split, (lo, hi) in config["splits"].items():
        jobs[split] = []
        dates = {}
        for symbol in config["symbols"]:
            files = sorted(p for p in (ROOT/"data"/symbol).glob("*.parquet") if lo <= p.stem <= hi)
            assert len(files) == config["expected_days"][split], (split, symbol, len(files))
            dates[symbol] = [p.stem for p in files]
            for p in files:
                data[str(p.relative_to(ROOT))] = sha(p)
                jobs[split].append([run, split, symbol, p.stem])
        assert dates["IM"] == dates["ETF"], "symbol calendars differ"
    identity = hashlib.sha256(json.dumps({"sources": hashes, "data": data}, sort_keys=True).encode()).hexdigest()
    if (out/"manifest.json").exists():
        manifest = json.loads((out/"manifest.json").read_text())
        assert manifest["identity"] == identity, "run fingerprint changed: use a new run ID"
        return out, manifest
    assert not out.exists(), "new run ID must not refer to an incomplete directory"
    out.mkdir(parents=True)
    for source in hashes:
        dest = out/"source"/source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/source, dest)
    manifest = {"identity": identity, "run_id": run, "config": config, "sources": hashes, "data": data,
                "jobs": jobs, "registry": registry(config), "alignment": json.loads((ROOT/config["alignment_policy"]).read_text()),
                "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
                "platform": platform.platform(),
                "packages": {name: importlib.metadata.version(name) for name in
                             ("numpy", "pandas", "polars", "pyarrow", "matplotlib")},
                "training_runs": 0, "model_inference_runs": 0}
    dump(out/"manifest.json", manifest)
    dump(out/"registry.json", manifest["registry"])
    return out, manifest


def execute_stage(out, manifest, split, workers):
    jobs = manifest["jobs"][split]
    done = 0
    started = time.monotonic()
    # Polars/Arrow have live thread pools after the real-data smoke checks.
    # Never fork their locks into workers; each worker starts a fresh runtime.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_day, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except BaseException:
                dump(out/"failure.json", {"job": job, "traceback": traceback.format_exc()})
                raise
            done += 1
            dump(out/"progress.json", {"stage": split, "done": done, "total": len(jobs),
                                      "last": job, "elapsed_seconds": time.monotonic()-started})
            if done % 10 == 0 or done == len(jobs):
                print(f"{split}: {done}/{len(jobs)} days, last={job[2:]}, {result['rows']} rows", flush=True)
    return aggregate(manifest["run_id"], split)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    assert args.run_id.replace("_", "").isalnum()
    out, manifest = freeze(args.run_id)
    workers = min(max(1, args.workers), manifest["config"]["maximum_workers"])
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                             "development/execution/tests", "-v"], cwd=ROOT, capture_output=True, text=True)
    (out/"tests.log").write_text(result.stdout+result.stderr)
    assert result.returncode == 0, (out/"tests.log").read_text()
    print("Unit tests passed; starting real-data smoke checks", flush=True)
    smoke = []
    for symbol in ("IM", "ETF"):
        job = next(j for j in manifest["jobs"]["validation"] if j[2] == symbol)
        smoke.append(run_day(job))
        print(f"smoke {symbol}: {smoke[-1]['parents']} parents, {smoke[-1]['seconds']:.1f}s", flush=True)
    dump(out/"smoke.json", smoke)
    if args.smoke_only:
        return
    validation = execute_stage(out, manifest, "validation", workers)
    candidates = {"identity": manifest["identity"], "selected_from": "validation_only",
                  "frozen_utc": datetime.now(timezone.utc).isoformat(),
                  "candidates": select_candidates(validation),
                  "validation_summary_sha": sha(out/"metrics/validation/summary.csv")}
    frozen = out/"selected.json"
    if frozen.exists():
        old = json.loads(frozen.read_text())
        assert old["candidates"] == candidates["candidates"]
    else:
        dump(frozen, candidates)
    print("Validation candidates frozen; beginning historical evaluation", flush=True)
    execute_stage(out, manifest, "evaluation", workers)
    from development.execution.reporting import make_report
    make_report(out)
    for path, checksum in manifest["sources"].items():
        assert sha(ROOT/path) == checksum
    for path, checksum in manifest["data"].items():
        assert sha(ROOT/path) == checksum
    partitions = [verify_partition(out/"daily"/split/j[2]/j[3], manifest["identity"])
                  for split, jobs in manifest["jobs"].items() for j in jobs]
    assert len(partitions) == 690 and all(partitions)
    dump(out/"complete.json", {"identity": manifest["identity"], "partitions": len(partitions),
         "independent_parent_simulations": sum(p["rows"] for p in partitions),
         "strategy_fill_period_combinations": 104*2*2,
         "source_and_data_unchanged": True, "all_fill_checks_passed": True,
         "selected_sha": sha(frozen), "report_sha": sha(out/"report.md"),
         "training_runs": 0, "model_inference_runs": 0})
    print(f"COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()
