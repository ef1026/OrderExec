"""Plan8 §§6–7. Shared IM fitted Bellman recursion, separate tables per action cap/source."""
import json

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge

from development.execution.common.state import TrackedIOC, market, signal
from development.execution.signal_twap.executor import NS


MARKET = ("r_fraction", "time_fraction", "ahead_fraction", "cost_ticks",
          "log_same", "log_opposite", "last_fraction", "elapsed_fraction", "no_previous")
HORIZONS = (1, 2, 4, 8, 16, 32)
SLOTS = 14
MIN_PARENTS = 20


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def load_values(folder, cap):
    prep = json.loads((folder/"preprocessing.json").read_text())
    if prep["cap"] != cap:
        raise ValueError("wrong IM action table")
    cells = {}
    for row in json.loads((folder/"values.json").read_text()):
        key = row["slot"], row["remaining"]
        if key not in cells:
            cells[key] = []
        if row["action"] != len(cells[key]):
            raise ValueError("IM action table out of order")
        cells[key].append(row)
    return dict(cap=cap, blind=prep["blind"], source=prep["source"], mean=np.array(prep["mean"]),
                scale=np.array(prep["scale"]), cells=cells)


def estimate(cell, x):
    if cell["coef"] is None:
        return None
    z = x if cell["pooled"] else x[..., :-1]
    return z @ cell["coef"] + cell["intercept"]


class ValueIOC(TrackedIOC):
    def __init__(self, duration, interval, tail, provider, artifact, trace=False):
        if artifact["cap"] != self.cap or artifact["blind"] != provider.blind:
            raise ValueError("incompatible IM policy or provider")
        if artifact["source"] != getattr(provider, "source", None):
            raise ValueError("IM policy source mismatch")
        self.provider, self.artifact = provider, artifact
        super().__init__(duration, interval, tail, trace)

    def choose_target(self, state, scheduled, now):
        o, r, f = state.order, state.remaining, state.filled
        if not r:
            return f, dict(signal_reason="complete", remaining=0, signals=(0.,)*6, mask=(False,)*6)
        values, mask, reason = signal(self.provider, now, o.deadline, o.sign)
        features = market(state, scheduled, self.duration_ns/NS, self.last_qty, self.last_ts)
        if not self.provider.blind:
            features += values+mask
        art = self.artifact
        x = (np.asarray(features+(self.last_slot/SLOTS,))-art["mean"])/art["scale"]
        cells = art["cells"][self.last_slot, r]
        costs = [float(estimate(c, x)) if c["coef"] is not None and any(mask) else None
                 for c in cells]
        ranked = sorted((value, q) for q, value in enumerate(costs) if value is not None)
        fallback = None
        if ranked:
            action = ranked[0][1]
        else:
            fallback = "unsupported" if any(mask) else "missing_signal"
            self.counts[fallback] += 1
            action = min(self.cap, max(0, scheduled-f))
        self.counts["masked_actions"] += sum(c["coef"] is None for c in cells)
        self.counts["feasible_actions"] += len(cells)
        self.counts["multiple_lots"] += int(action > 1)
        self.counts[f"action_{action}"] += 1
        return f+action, dict(signal_reason=reason, mask=mask, signals=values, remaining=r,
                              action=action, fallback=fallback, actions=list(range(len(cells))),
                              support=[c["parents"] for c in cells], pooled=[c["pooled"] for c in cells],
                              costs=costs, next_best_gap=ranked[1][0]-ranked[0][0] if len(ranked)>1 else None,
                              wait_advantage=costs[0]-costs[1] if None not in costs[:2] else None)


def design_matrix(rows, provider, cap):
    names = list(MARKET)
    if not provider.blind:
        names += [f"{field}_{h}s" for field in ("signed_ticks", "mask") for h in HORIZONS]
    names.append("slot_over_14")
    x = np.empty((len(rows), len(names)), dtype=float)
    ready = np.empty(len(rows), dtype=bool)
    if len(rows):
        x[:, :len(MARKET)] = rows.select(MARKET).to_numpy()
        x[:, -1] = rows["slot"].to_numpy()/SLOTS
        keys = rows.select("ts", "deadline", "sign").iter_rows()
        for i, args in enumerate(keys):
            values, mask, _ = signal(provider, *args)
            ready[i] = any(mask)
            if not provider.blind:
                x[i, len(MARKET):-1] = values+mask
    eligible = ready & (rows["action"].to_numpy() <= cap)
    sample = x[eligible]
    mean, scale = np.zeros(len(names)), np.ones(len(names))
    if len(sample):
        mean, scale = sample.mean(axis=0), sample.std(axis=0)
        scale[np.ptp(sample, axis=0) == 0] = 1.
    prep = dict(columns=names, mean=mean.tolist(), scale=scale.tolist(), blind=provider.blind,
                source=getattr(provider, "source", None),
                cap=cap, ddof=0, missing="zero before scaling", slot_over_14="pooled only")
    return (x-mean)/scale, ready, eligible, prep


def fit_values(shared, provider, folder, cap):
    """Successors are actual update rows. Pool only this and already solved later slots."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = pl.read_parquet(shared/"transitions.parquet")
    audit = pl.read_parquet(shared/"trajectories.parquet")
    x, ready, eligible, prep = design_matrix(rows, provider, cap)
    write_json(folder/"preprocessing.json", prep)
    slot, remaining, action, successor, g, suffix, scheduled, filled = (
        rows[name].to_numpy() for name in
        ("slot", "remaining", "action", "next_index", "g", "suffix", "scheduled", "filled"))
    parents = rows["parent_id"].rank("dense").to_numpy()
    due = np.clip(scheduled-filled, 0, cap)
    target = np.empty(len(rows))
    # -1 denotes a terminal row. Its continuation is exactly zero.
    continuation = np.full(len(rows)+1, np.nan)
    continuation[-1] = 0.
    cells, history, checks = [], [], []
    # source codes: 0 = optimized/terminal, 1 = forced TWAP estimate, 2 = exploration suffix.
    source = np.zeros(len(rows)+1, dtype=np.uint8)
    for k in reversed(range(SLOTS)):
        here = slot == k
        target[here] = g[here]+continuation[successor[here]]
        for r in range(1, 6):
            idx = np.flatnonzero(here & (remaining == r))
            pred = np.full((len(idx), min(cap, r)+1), np.inf)
            for q in range(pred.shape[1]):
                candidates = (remaining == r) & (action == q)
                train = candidates & eligible & here
                local = len(np.unique(parents[train]))
                pooled = local < MIN_PARENTS
                selection = candidates & ((slot >= k) if pooled else here)
                train = np.flatnonzero(selection & eligible)
                support = len(np.unique(parents[train]))
                key = dict(slot=k, remaining=r, action=q, parents=support,
                           local_parents=local, pooled=pooled)
                cell = dict(**key, coef=None, intercept=None)
                mse = None
                if support >= MIN_PARENTS:
                    z = x[train] if pooled else x[train, :-1]
                    ridge = Ridge(alpha=1., fit_intercept=True).fit(z, target[train])
                    cell.update(coef=ridge.coef_.tolist(), intercept=float(ridge.intercept_))
                    pred[:, q] = estimate(cell, x[idx])
                    fitted = ridge.predict(z)
                    mse = float(np.mean((target[train]-fitted)**2))
                    checks.append((k, r, q, train, fitted))
                cells.append(cell)
                count = int(selection.sum())
                history.append(dict(**key, rows=len(train), available=count,
                                    coverage=len(train)/count if count else None,
                                    fallback_estimated=int((source[successor[train]] == 1).sum()),
                                    fallback_observed=int((source[successor[train]] == 2).sum()),
                                    mean_y=float(target[train].mean()) if len(train) else None, mse=mse))
            # Missing signal at a successor forces its TWAP action, even if another looks cheaper.
            best = np.where(ready[idx], pred.min(axis=1), pred[np.arange(len(idx)), due[idx]])
            observed = ~np.isfinite(best)
            source[idx] = np.where(observed, 2, ~ready[idx])
            continuation[idx] = np.where(observed, suffix[idx], best)
    if not np.isfinite(target).all():
        raise ValueError("invalid IM successor or non-finite Bellman target")
    write_json(folder/"values.json", cells)
    loaded = load_values(folder, cap)
    np.testing.assert_array_equal(loaded["mean"], prep["mean"])
    np.testing.assert_array_equal(loaded["scale"], prep["scale"])
    max_error = 0.
    for k, r, q, train, fitted in checks:
        restored = estimate(loaded["cells"][k, r][q], x[train])
        max_error = max(max_error, float(np.max(abs(restored-fitted))))
        np.testing.assert_allclose(restored, fitted, rtol=0., atol=1e-10)
    write_json(folder/"reload.json", dict(checked_cells=len(checks), max_abs_error=max_error))
    dates = audit["deadline"].to_numpy().astype("datetime64[ns]").astype("datetime64[D]")
    continuations = source[successor[eligible & (successor >= 0)]]
    observed = int((continuations == 2).sum())
    summary = dict(dates=np.unique(dates).astype(str).tolist(), parents=audit["parent_id"].n_unique(),
                   trajectories=len(audit), nodes=len(rows), eligible=int(eligible.sum()),
                   units="ticks per parent unit", alpha=1., min_parents=MIN_PARENTS,
                   fitted=len(checks), pooled=sum(c["pooled"] and c["coef"] is not None for c in cells),
                   unsupported=len(cells)-len(checks), continuations=len(continuations),
                   fallback_estimated=int((continuations == 1).sum()), fallback_observed=observed,
                   observed_fraction=observed/len(continuations) if len(continuations) else None)
    write_json(folder/"training.json", dict(**summary, cells=history))
    return summary
