"""Independent day tasks and auditable artifacts for the Oracle-only experiment."""
import gzip
import hashlib
import json
import os
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import evaluate as E
from development.execution.method.signal_twap.executor import ScheduledIOC, SignalTWAP
from development.execution.signals import OracleSignals

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(temp, path)


def registry(config):
    rows = []
    for symbol, settings in config["symbols"].items():
        for scheme in ("A", "B"):
            base = {"symbol": symbol, "scheme": scheme, "duration": settings["duration"],
                    "tail": settings["tail"], "interval": settings[scheme]}
            rows.append({**base, "strategy": f"{symbol}_{scheme}_twap", "kind": "twap",
                         "gamma": None, "xi_scale": None, "ratio": None})
            for gamma in config["gamma"]:
                for xi in config["xi_scale"]:
                    rows.append({**base, "strategy": f"{symbol}_{scheme}_g{gamma:g}_x{xi:g}",
                                 "kind": "oracle", "gamma": gamma, "xi_scale": xi, "ratio": xi/gamma})
    assert len(rows) == 104 and len({r["strategy"] for r in rows}) == 104
    return rows


def behavior_hash(fills, children):
    values = {"fills": fills, "children": [
        {k: getattr(c, k) for k in c.__slots__ if k != "reason"} for c in children]}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def verify_partition(folder, identity):
    marker = folder/"complete.json"
    if not marker.exists():
        return None
    record = json.loads(marker.read_text())
    assert record["identity"] == identity, "partition fingerprint mismatch"
    for name, checksum in record["files"].items():
        assert sha(folder/name) == checksum, f"corrupt partition {folder/name}"
    return record


def run_day(job):
    run, split, symbol, day = job
    out = ROOT/"development/execution/runs"/run
    manifest = json.loads((out/"manifest.json").read_text())
    config = manifest["config"]
    folder = out/"daily"/split/symbol/day
    previous = verify_partition(folder, manifest["identity"])
    if previous:
        return {**previous, "resumed": True}
    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    source = ROOT/"data"/symbol/f"{day}.parquet"
    assert sha(source) == manifest["data"][f"data/{symbol}/{day}.parquet"]
    tolerances = manifest["alignment"]["tolerance_ns"][symbol]
    model_providers = {}
    if manifest.get("models"):
        from development.predict.method.signal_twap.provider import prepare
        model_providers = prepare(ROOT, out, manifest, symbol, day)
    provider = OracleSignals.from_day(ROOT, symbol, day, tolerances)
    contract, sessions = E.load_day(symbol, date.fromisoformat(day))
    inst = E.INSTRUMENTS[symbol]
    specs = [r for r in manifest["registry"] if r["symbol"] == symbol]
    made = []
    for spec in specs:
        common = {k: spec[k] for k in ("duration", "interval", "tail")}
        algo = ScheduledIOC(**common) if spec["kind"] == "twap" else SignalTWAP(
            **common, gamma=spec["gamma"], xi_scale=spec["xi_scale"],
            provider=model_providers[spec["model_id"]] if spec["kind"] == "model" else provider)
        made.append((spec, algo))
    rows, traces, skipped, parents = [], [], [], []
    seen_sides = set()
    duration = config["symbols"][symbol]["duration"]
    for sec, order, window, after in E.build(symbol, sessions, date.fromisoformat(day),
            duration/60, config["stride_minutes"], config["skip_open_minutes"], inst.quantity):
        if order is None:
            skipped.append(sec)
            continue
        parent = f"{symbol}_{day}_{sec}_{order.side}"
        parents.append(parent)
        trace = order.side not in seen_sides
        seen_sides.add(order.side)
        for fill_mode in config["fills"]:
            sim = E.Sim(config["latency_ms"], config["cancel_ms"], fill_mode)
            for spec, algo in made:
                algo.trace = trace
                fills, children = E.simulate(order, window, algo, sim)
                assert all(c.tif == "IOC" for c in children)
                assert sum(f[1] for f in fills) <= order.quantity
                assert all(order.start <= f[0] <= order.deadline for f in fills)
                assert all(f[1] > 0 and f[1] % order.lot == 0 for f in fills)
                metrics = E.measure(order, inst, window, after, fills, children)
                row = {**spec, "day": day, "split": split, "contract": contract, "parent": parent,
                       "side": order.side, "nominal_start_seconds": sec, "actual_start_ns": order.start,
                       "deadline_ns": order.deadline, "fill": fill_mode, **metrics,
                       "unfilled": order.quantity-metrics["filled"],
                       "behavior_sha256": behavior_hash(fills, children),
                       "updates": algo.counts["updates"], "signal_updates": algo.counts["oracle"]+algo.counts["model"],
                       "model_updates": algo.counts["model"],
                       "invalid_current_book": algo.counts["invalid_current_book"],
                       "invalid_adjacent_ofi": algo.counts["invalid_adjacent_ofi"],
                       "history_not_ready": algo.counts["history_not_ready"],
                       "invalid_label": algo.counts["invalid_label"],
                       "matched_after_deadline": algo.counts["matched_after_deadline"],
                       "beyond_deadline": algo.counts["beyond_deadline"]}
                assert np.isfinite(row["is_bps"])
                rows.append(row)
                if trace:
                    traces.append({"parent": parent, "strategy": spec["strategy"], "fill": fill_mode,
                        "order": asdict(order), "decisions": algo.logs, "fills": fills,
                        "children": [{k: getattr(c, k) for k in c.__slots__} for c in children],
                        "behavior_sha256": row["behavior_sha256"]})
    frame = pd.DataFrame(rows)
    assert len(parents) == len(set(parents)) and len(parents) > 0
    assert len(frame) == len(parents)*len(specs)*len(config["fills"])
    assert not frame.duplicated(["parent", "strategy", "fill"]).any()
    # These are full independent replay comparisons, not aliases copied to rows.
    assert frame.groupby(["parent", "strategy"])["behavior_sha256"].nunique().max() == 1
    numeric = ["is_bps", "is_ticks", "completed", "fill_rate", "sweep_share", "children"]
    assert (frame.groupby(["parent", "strategy"])[numeric].nunique() <= 1).all().all()
    controls_verified = 0
    if manifest.get("models"):
        reference = ROOT/manifest["oracle_source"]/"daily"/split/symbol/day
        source_manifest = json.loads((ROOT/manifest["oracle_source"]/"manifest.json").read_text())
        assert verify_partition(reference, source_manifest["identity"])
        previous = pd.read_parquet(reference/"parents.parquet")
        controls = frame[frame.kind != "model"].set_index(["parent", "strategy", "fill"]).sort_index()
        expected = previous[previous.strategy.isin(controls.index.get_level_values("strategy"))].set_index(["parent", "strategy", "fill"]).sort_index()
        assert controls.index.equals(expected.index)
        for key in ["behavior_sha256", *numeric, "unfilled", "updates", "signal_updates"]:
            np.testing.assert_array_equal(controls[key].to_numpy(), expected[key].to_numpy(), err_msg=key)
        with gzip.open(reference/"traces.jsonl.gz", "rt") as stream:
            old_traces = {(r['parent'], r['strategy'], r['fill']): r for r in map(json.loads, stream)}
        for r in traces:
            key = (r['parent'], r['strategy'], r['fill'])
            if key in old_traces:
                assert json.loads(json.dumps(r)) == old_traces[key], key
        controls_verified = len(controls)
    temp = folder/"parents.parquet.tmp"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temp, compression="zstd")
    os.replace(temp, folder/"parents.parquet")
    temp = folder/"traces.jsonl.gz.tmp"
    with gzip.open(temp, "wt") as f:
        for row in traces:
            f.write(json.dumps(row)+"\n")
    os.replace(temp, folder/"traces.jsonl.gz")
    record = {"identity": manifest["identity"], "split": split, "symbol": symbol, "day": day,
              "rows": len(rows), "parents": len(parents), "skipped_windows": skipped,
              "source_rows": provider.coverage, "seconds": time.monotonic()-started,
              "source_control_rows_verified": controls_verified,
              "independent_fill_modes_equal": True,
              "trace_count": len(traces), "files": {name: sha(folder/name) for name in
                                                     ("parents.parquet", "traces.jsonl.gz")}}
    dump(folder/"complete.json", record)
    return record


def aggregate(run, split):
    out = ROOT/"development/execution/runs"/run
    manifest = json.loads((out/"manifest.json").read_text())
    all_frames = []
    for job in manifest["jobs"][split]:
        _, _, symbol, day = job
        folder = out/"daily"/split/symbol/day
        assert verify_partition(folder, manifest["identity"]) is not None
        all_frames.append(pd.read_parquet(folder/"parents.parquet"))
    df = pd.concat(all_frames, ignore_index=True)
    summaries, daily = [], []
    repeats = manifest["config"]["bootstrap_repeats"]
    for (symbol, scheme, fill), block in df.groupby(["symbol", "scheme", "fill"]):
        base = block[block.kind == "twap"].set_index("parent")
        for strategy, part in block.groupby("strategy"):
            part = part.set_index("parent").sort_index()
            assert part.index.equals(base.sort_index().index)
            diff = base.loc[part.index, "is_bps"]-part.is_bps
            c = part.is_bps.to_numpy()
            p95 = float(np.quantile(c, .95))
            per_day = pd.DataFrame({"saving": diff, "day": part.day}).groupby("day").saving.agg(["sum", "count"])
            rng = np.random.default_rng(manifest["config"]["bootstrap_seed"])
            ix = rng.integers(0, len(per_day), (repeats, len(per_day)))
            means = per_day["sum"].to_numpy()[ix].sum(axis=1)/per_day["count"].to_numpy()[ix].sum(axis=1)
            lo, hi = np.quantile(means, [.025, .975])
            spec = next(r for r in manifest["registry"] if r["strategy"] == strategy)
            summaries.append({**spec, "split": split, "fill": fill, "parents": len(c),
                "days": len(per_day), "mean_is_bps": float(c.mean()), "p95_is_bps": p95,
                "cvar95_is_bps": float(c[c >= p95].mean()), "completion": float(part.completed.mean()),
                "fill_rate": float(part.fill_rate.mean()), "sweep_share": float(part.sweep_share.mean()),
                "unfilled": int(part.unfilled.sum()), "saving_bps": float(diff.mean()),
                "saving_ci_low": float(lo), "saving_ci_high": float(hi),
                "signal_coverage": float(part.signal_updates.sum()/max(1, part.updates.sum()))})
            for day, group in part.groupby("day"):
                daily.append({"strategy": strategy, "symbol": symbol, "scheme": scheme, "fill": fill,
                    "day": day, "parents": len(group), "mean_is_bps": float(group.is_bps.mean()),
                    "saving_bps": float(diff.loc[group.index].mean()), "completion": float(group.completed.mean())})
    target = out/"metrics"/split
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(target/"summary.csv", index=False)
    pd.DataFrame(daily).to_csv(target/"daily.csv", index=False)
    dump(target/"complete.json", {"identity": manifest["identity"], "rows": len(df),
         "strategy_fill_combinations": len(summaries), "parents": df.parent.nunique(),
         "files": {n: sha(target/n) for n in ("summary.csv", "daily.csv")}})
    return pd.DataFrame(summaries)


def select_candidates(frame):
    selected = []
    # queue and cross are exactly equal, so selecting on queue cannot introduce
    # a fill-model preference; equality is verified independently in every job.
    for (symbol, scheme), block in frame[frame["fill"] == "queue"].groupby(["symbol", "scheme"]):
        baseline = block[block.kind == "twap"].iloc[0]
        choices = block[block.kind == "oracle"].copy()
        eligible = choices[(choices.saving_bps > 1e-12)
                           & (choices.completion >= baseline.completion-1e-12)
                           & (choices.cvar95_is_bps <= baseline.cvar95_is_bps+1e-12)]
        pool = eligible if len(eligible) else choices
        best = pool.mean_is_bps.min()
        pool = pool[pool.mean_is_bps <= best+1e-12].copy()
        pool["distance"] = abs(np.log2(pool.gamma))+abs(np.log2(pool.xi_scale))
        winner = pool.sort_values(["distance", "gamma", "xi_scale"]).iloc[0]
        selected.append({"symbol": symbol, "scheme": scheme, "strategy": winner.strategy,
                         "gamma": float(winner.gamma), "xi_scale": float(winner.xi_scale),
                         "eligible": bool(len(eligible)), "validation_saving_bps": float(winner.saving_bps),
                         "status": "candidate" if len(eligible) else "diagnostic_only_no_eligible_candidate"})
    return selected
