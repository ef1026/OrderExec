"""Causal current-book and time-weighted window features from original depth ranks."""
import numpy as np
from .market import NS, TICK, Session, causal_state

WINDOWS = (0, 5, 15, 30, 60)
LAMBDAS = (0., .2, .4, .6, .8)
GROUPS = {"IM": ("E3", "E5"), "ETF": ("E1", "E2", "E3", "E4", "E5", "E6")}
DIMS = {"E1": 20, "E2": 40, "E3": 20, "E4": 40, "E5": 25, "E6": 65}


def window_means(ts, values):
    values = np.nan_to_num(values, nan=0., posinf=0., neginf=0.)
    if not len(ts):
        return [values.copy() for _ in WINDOWS]
    integral = np.vstack([np.zeros(values.shape[1]),
                          np.cumsum(np.diff(ts)[:, None]/NS*values[:-1], axis=0)])
    result = [values]
    for h in WINDOWS[1:]:
        target = ts-h*NS
        j = np.maximum(np.searchsorted(ts, target, side="right")-1, 0)
        start_integral = integral[j] + (target-ts[j])[:, None]/NS*values[j]
        result.append((integral-start_integral)/h)
    return result


def kernel(s: Session):
    depth = 5 if s.symbol == "ETF" else 1
    state = causal_state(s, depth)
    n = len(s.ts)
    lot = 100 if s.symbol == "ETF" else 1
    base = np.column_stack([(s.ask[:, 0]-s.bid[:, 0])/TICK[s.symbol],
                            np.log1p(np.maximum(s.bid_qty[:, 0], 0)/lot),
                            np.log1p(np.maximum(s.ask_qty[:, 0], 0)/lot)])
    denom = s.bid_qty+s.ask_qty
    imbalance = np.divide(s.bid_qty-s.ask_qty, denom, out=np.zeros_like(denom), where=denom>0)
    events = np.zeros((n, 5))
    adjacent = np.zeros(n, bool)
    if n > 1:
        adjacent[1:] = state["valid"][1:] & state["valid"][:-1] & (state["segment"][1:]==state["segment"][:-1])
        events[1:] = ((s.bid[1:] >= s.bid[:-1])*s.bid_qty[1:]
                      -(s.bid[1:] <= s.bid[:-1])*s.bid_qty[:-1]
                      -(s.ask[1:] <= s.ask[:-1])*s.ask_qty[1:]
                      +(s.ask[1:] >= s.ask[:-1])*s.ask_qty[:-1])
    events[~adjacent] = 0
    events = np.nan_to_num(events)
    cumulative = np.vstack([np.zeros(5), np.cumsum(events, axis=0)])
    ofi = [events]
    for h in WINDOWS[1:]:
        before = np.searchsorted(s.ts, s.ts-h*NS, side="right")
        ofi.append(cumulative[1:]-cumulative[before])
    return {"base": window_means(s.ts, base), "imbalance": window_means(s.ts, imbalance),
            "ofi": ofi, "valid": state["history_ready"] & adjacent}


def feature_matrix(s: Session, group: str, decay: float, prepared=None):
    if group not in GROUPS[s.symbol]:
        raise ValueError(f"unsupported input {s.symbol}/{group}")
    k = kernel(s) if prepared is None else prepared
    if group == "E1":
        weights = np.exp(-decay*np.arange(5))
        total = (s.bid_qty+s.ask_qty)@weights
        raw = np.divide((s.bid_qty-s.ask_qty)@weights, total, out=np.zeros(len(total)), where=total>0)
        selected = window_means(s.ts, raw[:, None])
        names = ["weighted_imbalance"]
    elif group == "E2":
        selected = k["imbalance"]
        names = [f"imbalance_{j}" for j in range(1, 6)]
    elif group == "E3":
        selected = [x[:, :1] for x in k["ofi"]]
        names = ["ofi_1"]
    elif group == "E4":
        selected = k["ofi"]
        names = [f"ofi_{j}" for j in range(1, 6)]
    else:
        depth = 1 if group == "E5" else 5
        selected = [np.column_stack([i[:, :depth], o[:, :depth]]) for i, o in zip(k["imbalance"], k["ofi"])]
        names = [f"imbalance_{j}" for j in range(1, depth+1)]+[f"ofi_{j}" for j in range(1, depth+1)]
    columns = [f"w{h}_{name}" for h in WINDOWS for name in ["spread_ticks", "log_bid1_lots", "log_ask1_lots", *names]]
    x = np.column_stack([np.column_stack([b, f]) for b, f in zip(k["base"], selected)])
    assert x.shape[1] == DIMS[group]
    valid = k["valid"] & np.isfinite(x).all(axis=1)
    return x, valid, columns


def feature_columns(group):
    names = {"E1": ["weighted_imbalance"], "E2": [f"imbalance_{j}" for j in range(1, 6)],
             "E3": ["ofi_1"], "E4": [f"ofi_{j}" for j in range(1, 6)],
             "E5": ["imbalance_1", "ofi_1"],
             "E6": [f"imbalance_{j}" for j in range(1, 6)]+[f"ofi_{j}" for j in range(1, 6)]}[group]
    return [f"w{h}_{name}" for h in WINDOWS for name in ["spread_ticks", "log_bid1_lots", "log_ask1_lots", *names]]


def column_weights(group, decay):
    if group not in ("E2", "E4", "E6"):
        return np.ones(DIMS[group])
    w = np.exp(-decay*np.arange(5))
    return np.tile(np.r_[np.ones(3), w, w] if group == "E6" else np.r_[np.ones(3), w], 5)


def canonical(group, decay):
    return 0. if group in ("E3", "E5") else float(decay)


def config_name(group, decay):
    return f"{group}_lambda_{decay:.1f}"
