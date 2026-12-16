"""Reuse a verified training-only alignment checkpoint in a fresh run directory."""
from pathlib import Path
import shutil
from .artifacts import shared, read_json, write_json, sha
from .p0 import code_hashes


def reuse_alignment(root, run_id, source_run_id):
    out, source = shared(root, run_id), shared(root, source_run_id)
    assert out != source and not (out/"p0_pass.json").exists()
    assert read_json(out/"preflight_pass.json")["passed"]
    original = read_json(source/"p0_pass.json")
    assert original["passed"]
    for name, expected in original["artifacts_sha256"].items():
        assert sha(source/name)==expected, f"source P0 artifact changed: {name}"
    assert sha(out/"data_manifest.json")==sha(source/"data_manifest.json"), "P0 data changed"
    previous = read_json(source/"frozen_code_manifest.json")
    for name in ("development/predict/common/market.py", "development/predict/common/labels.py", "development/predict/tests/test_p0.py"):
        assert sha(Path(root)/name)==previous[name], f"P0 time rules changed: {name}"
    frozen = read_json(source/"frozen_config_snapshot.json")
    for name, expected in frozen.items():
        assert read_json(Path(root)/"development/predict/configs"/name)==expected, f"P0 configuration changed: {name}"
    for name in ("alignment_policy.json", "alignment_report.csv", "interval_report.csv", "sample_counts.csv", "p0_tests.txt", "frozen_config_snapshot.json"):
        shutil.copy2(source/name, out/name)
    write_json(out/"frozen_code_manifest.json", code_hashes(Path(root)))
    write_json(out/"p0_reuse.json", {"source_run_id": source_run_id, "source_p0_sha256": sha(source/"p0_pass.json"),
               "data_manifest_sha256": sha(out/"data_manifest.json"), "unchanged_time_rules_verified": True,
               "reason": "recover shared-index implementation in a fresh run without re-estimating frozen label tolerances"})
    write_json(out/"p0_pass.json", {"passed": True, "run_id": run_id, "source_run_id": source_run_id,
               "training_days_inspected": original["training_days_inspected"], "formal_training": False, "backtest": False,
               "artifacts_sha256": {p.name: sha(p) for p in out.iterdir() if p.is_file()}})
