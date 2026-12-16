"""Post-run independent coverage, trace optimality and completion audit."""
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
root = out.parents[3]
sys.path.insert(0, str(root))
from development.execution.experiment import dump, sha

m = json.loads((out/"manifest.json").read_text())
selected = json.loads((out/"selected.json").read_text())
specs = {r["strategy"]: r for r in m["registry"]}
assert len(specs) == 104
assert sum(r["kind"] == "oracle" for r in specs.values()) == 100
assert all(r["kind"] in ("oracle", "twap") for r in specs.values())
for r in specs.values():
    if r["kind"] == "oracle":
        assert r["gamma"] in [.25, .5, 1, 2, 4] and r["xi_scale"] in [.25, .5, 1, 2, 4]
for key, value in m["sources"].items():
    assert sha(root/key) == value
for key, value in m["data"].items():
    assert sha(root/key) == value

counts = Counter()
signal_reasons = Counter()
parts = []
selected_ids = {c["strategy"] for c in selected["candidates"]}
selection_mtime = (out/"selected.json").stat().st_mtime_ns
for split, jobs in m["jobs"].items():
    for _, _, symbol, day in jobs:
        folder = out/"daily"/split/symbol/day
        done = json.loads((folder/"complete.json").read_text())
        assert done["identity"] == m["identity"]
        if split == "evaluation":
            assert selection_mtime <= (folder/"parents.parquet").stat().st_mtime_ns
        for name, checksum in done["files"].items():
            assert sha(folder/name) == checksum
        frame = pd.read_parquet(folder/"parents.parquet")
        expected = {r["strategy"] for r in specs.values() if r["symbol"] == symbol}
        assert set(frame.strategy) == expected and set(frame["fill"]) == {"queue", "cross"}
        assert not frame.duplicated(["parent", "strategy", "fill"]).any()
        assert frame.groupby("parent").size().eq(104).all()
        assert np.isfinite(frame.is_bps).all()
        assert frame.groupby(["parent", "strategy"]).behavior_sha256.nunique().eq(1).all()
        counts["independent_parent_simulations"] += len(frame)
        counts["unique_parents"] += frame.parent.nunique()
        counts["skipped_windows"] += len(done["skipped_windows"])
        counts["partitions"] += 1
        if split == "evaluation":
            parts.append(frame[(frame["fill"] == "queue") & (frame.strategy.isin(selected_ids) | (frame.kind == "twap"))])
        with gzip.open(folder/"traces.jsonl.gz", "rt") as f:
            for line in f:
                trace = json.loads(line)
                o = trace["order"]
                q, lot = o["quantity"], o["lot"]
                spec = specs[trace["strategy"]]
                previous_slot = -1
                for log in trace["decisions"]:
                    counts["decisions_audited"] += 1
                    signal_reasons[log["signal_reason"]] += 1
                    assert log["slot"] > previous_slot
                    previous_slot = log["slot"]
                    assert log["filled"] == sum(v[1] for v in trace["fills"] if v[0] <= log["ts"])
                    assert 0 <= log["target"] <= q and log["target"] % lot == 0
                    assert o["start"] <= log["ts"] < o["deadline"]-spec["tail"]*10**9
                    if log["signal_reason"] == "oracle":
                        assert log["ts"]+spec["interval"]*10**9 <= log["matched_time_ns"] <= o["deadline"]
                        assert log["gamma"] == spec["gamma"] and log["xi_scale"] == spec["xi_scale"]
                        assert abs(log["future_cost"]-spec["xi_scale"]*(log["current_cost"]+log["signed_signal"])) < 1e-10
                        def objective(target):
                            x = (target-log["filled"])/q
                            return (log["current_cost"]*x
                                    +spec["gamma"]*((log["filled"]+target-log["filled"]-log["scheduled"])/q)**2
                                    +log["future_cost"]*(1-log["filled"]/q-x))
                        actual = objective(log["target"])
                        # Convex quadratic + integer lattice: both neighbours
                        # certify the global feasible minimum independently.
                        for alternate in [log["target"]-lot, log["target"]+lot]:
                            if log["filled"] <= alternate <= q:
                                assert actual <= objective(alternate)+1e-10
                        counts["integer_optimality_checks"] += 1
                    else:
                        assert log["target"] == log["scheduled"]
                assert sum(v[1] for v in trace["fills"]) <= q
                assert all(o["start"] <= v[0] <= o["deadline"] and v[1] % lot == 0 for v in trace["fills"])
                assert all(c["tif"] == "IOC" and 0 < c["quantity"] <= o["max_child"] for c in trace["children"])
                counts["traces_audited"] += 1

frame = pd.concat(parts, ignore_index=True)
completion = []
for cand in selected["candidates"]:
    r = frame[frame.strategy == cand["strategy"]].set_index("parent")
    b = frame[frame.strategy == f"{cand['symbol']}_{cand['scheme']}_twap"].set_index("parent").loc[r.index]
    assert len(r) == len(b)
    losses = r[~r.completed & b.completed]
    gains = r[r.completed & ~b.completed]
    summary = pd.read_csv(out/"metrics/evaluation/summary.csv")
    saved = summary[(summary.strategy == cand["strategy"]) & (summary["fill"] == "queue")].iloc[0]
    assert abs(saved.mean_is_bps-r.is_bps.mean()) < 1e-10
    assert abs(saved.saving_bps-(b.is_bps-r.is_bps).mean()) < 1e-10
    completion.append({**cand, "parents": len(r), "oracle_incomplete": int((~r.completed).sum()),
                       "twap_incomplete": int((~b.completed).sum()),
                       "oracle_only_incomplete": losses.index.tolist(),
                       "twap_only_incomplete": gains.index.tolist()})
assert counts["partitions"] == 690
assert counts["independent_parent_simulations"] == json.loads((out/"complete.json").read_text())["independent_parent_simulations"]
dump(out/"independent_audit.json", {"passed": True, "counts": dict(counts),
    "signal_reasons_in_traces": dict(signal_reasons), "source_and_data_hashes_verified": True,
    "selection_precedes_all_evaluation_partitions": True, "completion_comparison": completion})
print(json.dumps(dict(counts), indent=2))
