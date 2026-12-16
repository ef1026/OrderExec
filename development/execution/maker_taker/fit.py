"""E7. Full E0-prefix replays on queue, followed by source-specific Ridge fits."""
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge

import evaluate as E
from development.execution.common.plan8_registry import SETTINGS
from development.execution.common.state import signal
from development.execution.signal_twap.executor import NS
from development.predict.common.market import HORIZONS
from .executor import Executor, features, FIELDS, ROUTES


class _Intervention(Executor):
    """Force an action on one eligible slot only. The baseline has slot=None."""
    def __init__(self, symbol, route="TAKE", slot=None):
        self.slot, self.action = slot, route
        super().__init__(**SETTINGS[symbol], provider=None, artifact=route, trace=True)

    def choose_route(self, state):
        action = self.action if self.last_slot == self.slot else "TAKE"
        row = features(state, self.target, self.duration_ns / NS)
        return action, dict(signal_reason="forced", x=row)


def _replay(case, route="TAKE", slot=None):
    _, order, window, after = case
    algo = _Intervention(order.symbol, route, slot)
    fills, children = E.simulate(order, window, algo, E.Sim(fill="queue"))
    cost = E.measure(order, E.INSTRUMENTS[order.symbol], window, after, fills, children)["is_bps"]
    return cost, algo.logs, fills, children


def _prefix(run, point, route):
    # The decision follows this tick's matches. Exclude the new child and any
    # mutable Working fields whose final values might depend on later events.
    _, logs, fills, children = run
    ts = point["route_ts"]
    hit = next(log for log in logs if log["slot"] == point["slot"])
    if hit["route"] != route or hit["route_ts"] != ts or hit["x"] != point["x"]:
        raise ValueError("E7 counterfactual missed its E0 decision point")
    prefix = ([(c.sent, c.quantity, c.limit, c.tif, c.reason) for c in children if c.sent < ts],
              [f for f in fills if f[0] <= ts],
              [(r["ts"], r["slot"], r["target"]) for r in logs if r["ts"] <= ts])
    return hashlib.sha256(repr(prefix).encode()).hexdigest()


def collect(cases, folder):
    """Persist only signal-independent training rows; all prices stay in simulate."""
    folder.mkdir(parents=True, exist_ok=True)
    rows, counts = [], []
    path = folder / "counterfactuals.parquet"
    writer = None
    try:
        for i, case in enumerate(cases):
            key, order, _, _ = case
            base = _replay(case)
            counts.append(1)
            for point in base[1]:
                if point["route"] is None:
                    continue
                prefix = _prefix(base, point, "TAKE")
                row = dict(parent_id=key, symbol=order.symbol, slot=point["slot"], ts=point["route_ts"],
                           deadline=order.deadline, sign=order.sign, prefix_sha256=prefix,
                           take_bps=base[0], **dict(zip(FIELDS, point["x"])))
                for action in ROUTES[1:]:
                    run = _replay(case, action, point["slot"])
                    if _prefix(run, point, action) != prefix:
                        raise ValueError(f"E7 prefix mismatch for {key}")
                    row[action.lower() + "_bps"] = run[0] - base[0]
                    counts[-1] += 1
                rows.append(row)
            if len(rows) >= 8192 or i == len(cases)-1:
                if rows:
                    batch = pa.Table.from_pylist(rows)
                    if writer is None:
                        writer = pq.ParquetWriter(path, batch.schema)
                    writer.write_table(batch)
                    rows.clear()
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError("no eligible E7 fit decisions")
    pq.write_table(pa.table(dict(parent_id=[c[0] for c in cases], queue_replays=counts,
                                 deadline=[c[1].deadline for c in cases])), folder / "replays.parquet")
    return dict(parents=len(cases), trajectories=sum(counts), rows=(sum(counts)-len(cases))//2,
                mean_replays=sum(counts)/len(counts), max_replays=max(counts))


def load(folder):
    prep = json.loads((folder / "preprocessing.json").read_text(encoding="utf8"))
    with np.load(folder / "routes.npz") as file:
        return dict(file, source=prep["source"])


def fit(shared, provider, folder):
    folder.mkdir(parents=True, exist_ok=True)
    data = pq.read_table(shared / "counterfactuals.parquet")
    fields = list(FIELDS)
    if not provider.blind:
        symbol = data["symbol"][0].as_py()
        fields.extend(f"{prefix}_{h}s" for prefix in ("signed_ticks", "mask")
                      for h in HORIZONS[symbol])
    x = np.empty((len(data), len(fields)))
    x[:, :6] = np.column_stack([data[f] for f in FIELDS])
    usable = np.zeros(len(data), dtype=bool)
    for i, args in enumerate(zip(*(data[k].to_pylist() for k in ("ts", "deadline", "sign")))):
        values, mask, _ = signal(provider, *args)
        usable[i] = any(mask)
        if not provider.blind:
            x[i, 6:] = values + mask
    if not usable.any():
        raise ValueError("E7 fit has no usable signal")
    x = x[usable]
    y = np.column_stack([data[k] for k in ("make_bps", "wait_bps")])[usable]
    mean, scale = x.mean(0), x.std(0)
    constant = np.ptp(x, axis=0) == 0
    scale[constant], mean[constant] = 1., x[0, constant]
    z = (x - mean) / scale
    # Multi-output ridge solves the two independent alpha=1 problems together.
    model = Ridge(alpha=1., fit_intercept=True).fit(z, y)
    np.savez(folder / "routes.npz", mean=mean, scale=scale, lower=x.min(0), upper=x.max(0),
             coef=model.coef_, intercept=model.intercept_)
    prep = dict(fields=fields, mean=mean.tolist(), scale=scale.tolist(),
                source=getattr(provider, "source", None),
                labels=["MAKE-TAKE_bps", "WAIT-TAKE_bps"], missing_before_scaling=0)
    (folder / "preprocessing.json").write_text(json.dumps(prep, allow_nan=False), encoding="utf8")
    saved = load(folder)
    pred = ((x - saved["mean"]) / saved["scale"]) @ saved["coef"].T + saved["intercept"]
    original = model.predict(z)
    np.testing.assert_allclose(pred, original, atol=1e-12, rtol=1e-12)
    keys = data["parent_id"].filter(pa.array(usable))
    pq.write_table(data.select(["parent_id", "slot", "ts"]).append_column(
        "usable", pa.array(usable)), folder / "samples.parquet")
    replays = pq.read_table(shared / "replays.parquet")
    dates = replays["deadline"].to_numpy().astype("datetime64[ns]").astype("datetime64[D]")
    stats = dict(rows=len(data), samples=len(x), coverage=float(usable.mean()),
                 dates=np.unique(dates).astype(str).tolist(), parents=len(replays),
                 trajectories=sum(replays["queue_replays"].to_pylist()),
                 supported_parents=len(keys.unique()), reload_verified=True)
    for i, action in enumerate(ROUTES[1:]):
        stats[action] = dict(mean_delta_bps=float(y[:, i].mean()),
                             mse_bps2=float(((y[:, i] - pred[:, i]) ** 2).mean()))
    check = dict(rows=len(pred), max_abs_error_bps=float(np.max(np.abs(original - pred))))
    for name, payload in (("reload", check), ("training", stats)):
        (folder / (name + ".json")).write_text(json.dumps(payload, allow_nan=False), encoding="utf8")
    return stats
