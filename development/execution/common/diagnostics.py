"""Plan8 §§6–7,12. Pool individual timings, not averages of daily percentiles."""
from collections import Counter, defaultdict
import csv
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .plan8_registry import read


TOTALS = ("eligible", "covered", "optimized", "changed", "fallback", "unsupported", "iterations",
          "enumerated", "scored", "out_of_range", "masked_actions", "feasible_actions")
VECTORS = dict(actions=[f"action_{i}" for i in range(7)],
               routes=["route_TAKE", "route_MAKE", "route_WAIT"],
               available=[f"available_{i}" for i in range(6)],
               zero_values=[f"zero_{i}" for i in range(6)])
TIMES = ("read", "decision", "solve")


def _ratio(a, b):
    return a/b if b else None


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def _summarize(key, spec, count, timings):
    row = dict(strategy_id=key[0], fill=key[1], symbol=spec["symbol"], method_id=spec["method_id"],
               parents=count["parents"], max_residual=count["max_residual"])
    row.update({name: count[name] for name in TOTALS})
    for names in VECTORS.values():
        row.update({name: count[name] for name in names})
    for name in TIMES:
        samples = np.concatenate(timings[name])
        qs = np.percentile(samples, [50, 95, 99])/1000 if len(samples) else [None]*3
        row.update({f"{name}_p{p}_us": q for p, q in zip((50, 95, 99), qs)})
        row[name+"_count"] = len(samples)
    for i in range(6):
        row[f"availability_rate_{i}"] = _ratio(count[f"available_{i}"], count["eligible"])
        row[f"zero_rate_{i}"] = _ratio(count[f"zero_{i}"], count[f"available_{i}"])
    row.update(coverage_rate=_ratio(count["covered"], count["eligible"]),
               target_change_rate=_ratio(count["changed"], count["optimized"]),
               zero_rate=_ratio(sum(count[n] for n in VECTORS["zero_values"]),
                                sum(count[n] for n in VECTORS["available"])),
               multi_lot_rate=_ratio(count["multiple"], count["im_decisions"]),
               zero_fill_rate=_ratio(count["attempts"]-count["fills"], count["attempts"]),
               masked_action_rate=_ratio(count["masked_actions"], count["feasible_actions"]),
               pre_tail_remaining=count["pre_tail_remaining"]/count["parents"])
    return row


def _im_summary(key, count, advantages):
    # Conditional parent-level savings: each parent visits a physical slot at most once.
    qs = np.percentile(advantages, [5, 50, 95]) if advantages else [None]*3
    row = dict(strategy_id=key[0], fill=key[1], slot=key[2], remaining=key[3],
               decisions=count["decisions"], attempts=count["attempts"], fills=count["fills"],
               fallback=count["fallback"], attempt_rate=count["attempts"]/count["decisions"],
               fill_rate=_ratio(count["fills"], count["attempts"]),
               filled_quantity=count["qty"], saving_bps=count["saving"]/count["decisions"],
               advantage_n=len(advantages), advantage_p05=qs[0], advantage_p50=qs[1], advantage_p95=qs[2])
    row.update({f"action_{i}": count[i] for i in range(6)})
    return row


def _batch(paths, specs, baseline, summary, im):
    totals = defaultdict(Counter)
    timings = defaultdict(lambda: defaultdict(list))
    slots, advantages = defaultdict(Counter), defaultdict(list)
    keys = ["strategy_id", "fill", "parent_id", "split", "day"]
    for path in paths:
        diag = pq.read_table(path/"diagnostics.parquet")
        parents = pq.read_table(path/"parents.parquet", columns=keys+["is_bps", "pre_tail_remaining"])
        if not diag.select(keys).equals(parents.select(keys)):
            raise ValueError(f"diagnostic/parent order mismatch in {path}")
        groups = zip(diag["strategy_id"].to_pylist(), diag["fill"].to_pylist())
        offset = 0
        for key, rows in groupby(groups):
            n = sum(1 for _ in rows)
            d = diag.slice(offset, n)
            p = parents.slice(offset, n)
            offset += n
            count = totals[key]
            count["parents"] += n
            count["pre_tail_remaining"] += int(p["pre_tail_remaining"].to_numpy().sum())
            count["max_residual"] = max(count["max_residual"], float(d["residual"].to_numpy().max()))
            for col in TOTALS:
                count[col] += int(d[col].to_numpy().sum())
            for col, names in VECTORS.items():
                values = d[col].combine_chunks().flatten().to_numpy().reshape(n, len(names))
                count.update(dict(zip(names, values.sum(axis=0).tolist())))
            for name in TIMES:
                values = d[name+"_ns"].combine_chunks().flatten().to_numpy()
                timings[key][name].append(values)
            if specs[key[0]]["method_id"] not in ("E3", "E4"):
                continue
            for parent_id, cost, updates in zip(p["parent_id"].to_pylist(), p["is_bps"].to_numpy(),
                                                d["im_updates"].to_pylist()):
                saving = baseline[parent_id, key[1]]-cost
                for u in updates:
                    k = (*key, u["slot"], u["remaining"])
                    cell = slots[k]
                    attempted = u["action"] > 0
                    filled = u["filled"] > 0
                    count["im_decisions"] += 1
                    count["multiple"] += u["action"] > 1
                    count["attempts"] += attempted
                    count["fills"] += filled
                    cell["decisions"] += 1
                    cell["attempts"] += attempted
                    cell["fills"] += filled
                    cell["qty"] += u["filled"]
                    cell["fallback"] += u["fallback"]
                    cell["saving"] += saving
                    cell[u["action"]] += 1
                    if u["advantage"] is not None:
                        advantages[k].append(u["advantage"])
    summary.extend(_summarize(k, specs[k[0]], totals[k], timings[k]) for k in sorted(totals))
    im.extend(_im_summary(k, slots[k], advantages[k]) for k in sorted(slots))


def aggregate(root: Path, split: str, folder: Path, paths: list[Path]):
    """Consume verified directories one (symbol, batch) at a time to bound timing memory."""
    specs = {s["strategy_id"]: s for s in read(root/"registry.json")["strategies"]}
    e0 = {s["symbol"]: sid for sid, s in specs.items() if s["method_id"] == "E0"}
    batches, baseline = defaultdict(list), {}
    for path in sorted(paths):
        period, sym, day, batch = path.parts[-4:]
        if period != split:
            raise ValueError(f"wrong diagnostic split: {path}")
        batches[sym, batch].append(path)
        if sym == "IM" and batch == specs[e0[sym]]["batch"]:
            ref = pq.read_table(path/"parents.parquet", columns=["parent_id", "fill", "is_bps"],
                                filters=[("strategy_id", "=", e0[sym])])
            for row in ref.to_pylist():
                key = row["parent_id"], row["fill"]
                if key in baseline:
                    raise ValueError(f"duplicate E0 reference: {key}")
                baseline[key] = row["is_bps"]
    summary, im = [], []
    for batch in batches.values():
        _batch(batch, specs, baseline, summary, im)
    expected = {(s, f) for s in specs for f in ("queue", "cross")}
    if {(r["strategy_id"], r["fill"]) for r in summary} != expected or len(summary) != len(expected):
        raise ValueError("missing or duplicate diagnostic strategy/fill")
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder/"diagnostics_summary.csv", summary)
    _write(folder/"im_decisions.csv", im)
    return dict(rows=len(summary), im_decisions=len(im))
