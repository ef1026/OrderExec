"""Reconcile plan8 E0 and historical E1 replays against the original parent rows."""
from math import isclose

import pyarrow.parquet as pq

from .plan8_registry import FOUR, FIVE, SETTINGS, read, sha

_MANIFESTS = {
    FOUR: "a8e361f6bf2fe36522b9b0d55997fdcff755270d5e6c5027472f2583f13d2a1d",
    FIVE: "c4c573e3b6d4a181ac239db2f837e8908ac0ddf085353ea29e09dbac01fc0594",
}
_EQUAL = ("day", "contract", "side", "deadline_ns", "quantity", "filled", "unfilled",
          "completed", "children", "cancels")
_COSTS = ("is_bps", "is_net_bps", "is_ticks")
_COLUMNS = ("strategy", "parent", "fill", "actual_start_ns", "behavior_sha256", *_EQUAL, *_COSTS)


def _match(sym, spec, registry):
    twap = spec["method_id"] == "E0"
    method = "twap" if twap else spec["source_kind"]
    expected = dict(symbol=sym, scheme="B", method=method, **SETTINGS[sym],
                    group=None if method in ("twap", "oracle") else "E3",
                    seed=0 if method == "ridge" else spec["predictor_seed"],
                    gamma=spec["parameters"].get("gamma"), xi_scale=spec["parameters"].get("xi_scale"))
    old, = (r for r in registry if all(r[k] == v for k, v in expected.items()))
    return old["strategy"]


def _check(rows, old, mapping, count):
    current = {}
    for row in rows:
        sid = row["strategy_id"]
        if sid in mapping:
            key = mapping[sid], row["parent_id"], row["fill"]
            if key in current:
                raise ValueError(f"duplicate replay key {key}")
            current[key] = row
    if len(old) != len(current) or len(old) != count * 2 * len(mapping):
        raise ValueError(f"historical row counts differ: {len(old)} vs {len(current)}")
    maximum = 0.
    for ref in old:
        key = ref["strategy"], ref["parent"], ref["fill"]
        row = current.pop(key, None)
        if row is None:
            raise ValueError(f"missing replay or duplicate historical key {key}")
        if (ref["behavior_sha256"] != row["behavior_hash"] or
                ref["actual_start_ns"] != row["start_ns"] or
                any(ref[k] != row[k] for k in _EQUAL)):
            raise ValueError(f"historical parent or action mismatch {key}")
        for k in _COSTS:
            if not isclose(ref[k], row[k], rel_tol=0., abs_tol=1e-10):
                raise ValueError(f"historical {k} mismatch {key}")
        maximum = max(maximum, abs(ref["is_bps"] - row["is_bps"]))
    return maximum


def compare(sym, day, specs, rows):
    """Read just this day's registered controls. Round 5 references round 4's E0."""
    split = "validation" if day < "2026-01-01" else "evaluation"
    evidence = {}
    for variant, root in (("round4", FOUR), ("round5", FIVE)):
        selected = [s for s in specs if (s["method_id"] == "E0" and root == FOUR)
                    or (s["historical"] and s["variant"] == variant)]
        if not selected:
            continue
        path = root / "manifest.json"
        if sha(path) != _MANIFESTS[root]:
            raise ValueError(f"changed historical manifest {path}")
        m = read(path)
        mapping = {s["strategy_id"]: _match(sym, s, m["registry"]) for s in selected}
        if len(set(mapping.values())) != len(selected):
            raise ValueError("ambiguous historical strategy mapping")
        folder = root / "daily" / split / sym / day
        marker = folder / "complete.json"
        meta = read(marker)
        data = folder / "parents.parquet"
        if ((meta["identity"], meta["split"], meta["symbol"], meta["day"])
                != (m["identity"], split, sym, day)
                or sha(data) != meta["files"][data.name]):
            raise ValueError(f"historical partition mismatch {folder}")
        old = pq.read_table(data, columns=list(_COLUMNS), use_threads=False,
                            filters=[("strategy", "in", list(mapping.values()))]).to_pylist()
        maximum = _check(rows, old, mapping, meta["parents"])
        evidence[variant] = dict(mapping=mapping, rows=len(old), max_abs_error_bps=maximum,
                                 files={str(path): _MANIFESTS[root], str(marker): sha(marker),
                                        str(data): meta["files"][data.name]})
    return evidence
