"""Immutable stage fingerprints and shared artifact locations."""
import hashlib
import json
from pathlib import Path


def shared(root, run_id):
    return Path(root)/"development/predict/runs/shared"/run_id


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def config_fingerprint(root, run_id):
    out = shared(root, run_id)
    policy = read_json(out/"alignment_policy.json")
    config = {p.name: read_json(p) for p in (Path(root)/"development/predict/configs").glob("*.json")
              if p.name != "oracle_execution.json"}
    return hashlib.sha256(json.dumps({"config": config, "alignment": policy}, sort_keys=True).encode()).hexdigest()


def splits(root):
    return read_json(Path(root)/"development/predict/configs/first_round_training.json")["date_splits_inclusive"]


def stage_guard(root, run_id):
    out = shared(root, run_id)
    assert read_json(out/"p0_pass.json")["passed"]
    policy = Path(root)/"development/predict/configs/alignment_policy.json"
    assert sha(policy) == sha(out/"alignment_policy.json"), "alignment configuration changed"
    return out
