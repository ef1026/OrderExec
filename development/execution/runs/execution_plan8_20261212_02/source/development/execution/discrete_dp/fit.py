"""Source-independent IM exploration and E4 action-value fitting (plan8 §§6–7)."""
import hashlib
import json

import numpy as np
import polars as pl

import evaluate as E
from development.execution.common.im_values import (
    MARKET, fit_values, load_values, write_json,
)
from development.execution.common.state import TrackedIOC, market


class Exploration(TrackedIOC):
    def __init__(self, parent_id, trajectory):
        self.parent_id, self.trajectory = parent_id, trajectory
        super().__init__(32, 2, 4)

    def reset(self, order):
        super().reset(order)
        if order is None:
            return
        key = json.dumps([0, self.parent_id, self.trajectory]).encode()
        self.rng = np.random.Generator(np.random.PCG64(int(hashlib.sha256(key).hexdigest(), 16)))
        self.rows = []

    def choose_target(self, state, scheduled, now):
        o, r, f = state.order, state.remaining, state.filled
        if not r:
            return f, {"signal_reason": "complete"}
        q = max(0, scheduled-f) if self.rng.random() < 0.5 else int(self.rng.integers(r+1))
        features = market(state, scheduled, 32, self.last_qty, self.last_ts)
        self.rows.append(dict(parent_id=self.parent_id, trajectory=self.trajectory,
                              ts=now, deadline=o.deadline, sign=o.sign, slot=int(self.last_slot),
                              filled=f, remaining=r, scheduled=scheduled, mid=state.tick.mid,
                              same_qty=state.same[0][1], opposite_qty=state.opposite[0][1],
                              last_qty=self.last_qty, last_ts=self.last_ts, action=q,
                              **dict(zip(MARKET, features))))
        return f+q, {"signal_reason": "explore"}


def label_segments(order, rows, fills, cleanup, arrival, offset):
    """Attach costs in parent-normalized ticks. next_index points into the shared table."""
    if not rows:
        cost = sum(q*(p-arrival) for _, q, p, *_ in fills)
        cost += (order.quantity-sum(f[1] for f in fills))*(cleanup-arrival)
        return order.sign*cost/(order.quantity*order.tick)
    suffix = 0.
    for i in reversed(range(len(rows))):
        row = rows[i]
        successor = rows[i+1] if i+1 < len(rows) else None
        end = successor["ts"] if successor else order.deadline
        segment = [(q, p) for ts, q, p, *_ in fills if row["ts"] < ts <= end]
        left = row["remaining"]-sum(q for q, _ in segment)
        if successor and left != successor["remaining"]:
            raise ValueError("inventory mismatch at actual IM successor")
        mark = successor["mid"] if successor else cleanup
        cost = sum(q*(p-row["mid"]) for q, p in segment) + left*(mark-row["mid"])
        g = order.sign*cost/(order.quantity*order.tick)
        suffix += g
        row.update(g=g, suffix=suffix, segment_filled=row["remaining"]-left,
                   next_slot=successor["slot"] if successor else -1,
                   next_index=offset+i+1 if successor else -1)
    return suffix+order.sign*(rows[0]["mid"]-arrival)/order.tick


def collect(cases, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows, audits = [], []
    for parent_id, order, window, after in cases:
        if order.symbol != "IM" or (order.quantity, order.max_child, order.lot) != (5, 5, 1):
            raise ValueError("E3/E4 require the plan8 IM parent")
        end = next(t for t in reversed(window) if t.mid is not None)
        cleanup = (end.asks if order.sign == 1 else end.bids)[0][0]
        for trajectory in range(4):
            algo = Exploration(parent_id, trajectory)
            fills, children = E.simulate(order, window, algo, E.Sim(fill="queue"))
            result = E.measure(order, E.INSTRUMENTS["IM"], window, after, fills, children)
            arrival = result["arrival_mid"]
            cost = label_segments(order, algo.rows, fills, cleanup, arrival, len(rows))
            error = abs(cost*order.tick*1e4/arrival-result["is_bps"])
            if not error <= 1e-8:
                raise ValueError(f"IM segment IS mismatch for {parent_id}, trajectory {trajectory}")
            rows.extend(algo.rows)
            audits.append(dict(parent_id=parent_id, deadline=order.deadline, trajectory=trajectory,
                               updates=len(algo.rows), is_bps=result["is_bps"], error_bps=error))
    audit = pl.DataFrame(audits)
    audit.write_parquet(folder/"trajectories.parquet")
    # Even a split containing only late arrivals must have a readable empty schema.
    schema = {"parent_id": pl.String, "mid": pl.Float64, "g": pl.Float64, "suffix": pl.Float64,
              **dict.fromkeys(MARKET, pl.Float64),
              **dict.fromkeys(("trajectory", "ts", "deadline", "sign", "slot", "filled",
                               "remaining", "scheduled", "same_qty", "opposite_qty", "last_qty",
                               "last_ts", "action", "segment_filled", "next_slot", "next_index"),
                              pl.Int64)}
    pl.DataFrame(rows, schema=schema).write_parquet(folder/"transitions.parquet")
    summary = dict(parents=audit["parent_id"].n_unique(), trajectories=len(audits), rows=len(rows),
                   no_updates=int((audit["updates"] == 0).sum()), max_error_bps=audit["error_bps"].max(),
                   rng="PCG64 seeded by SHA256(json.dumps([0, parent_id, trajectory]))")
    write_json(folder/"exploration.json", summary)
    return summary


def fit(shared, provider, folder):
    return fit_values(shared, provider, folder, cap=5)


def load(folder):
    return load_values(folder, cap=5)
