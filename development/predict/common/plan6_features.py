"""Plan6 causal features and lazy sequence batches, independent of future labels."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .features import feature_matrix, feature_columns
from .market import Session, NS, TICK, STALE, read_day, causal_state
from .plan6_registry import feature_groups, dimensions

WINDOWS = {"IM": (1, 2, 4, 16, 60), "ETF": (3, 6, 12, 24, 60)}
LOT = {"IM": 1, "ETF": 100}
MULTIPLIER = {"IM": 200, "ETF": 1}


@dataclass
class TradeSession(Session):
    volume: np.ndarray
    turnover: np.ndarray
    last: np.ndarray


def read_trade_day(path, symbol):
    """Use the legacy book reader and exactly the same timestamp/seq deduplication."""
    sessions, counts = read_day(Path(path), symbol)
    names = ("datetime", "seq", "volume", "turnover", "last")
    table = pq.read_table(path, columns=list(names), use_threads=False)
    raw = {c: table[c].to_numpy(zero_copy_only=False) for c in names}
    ts = raw["datetime"].astype("datetime64[ns]").astype(np.int64)
    order = np.lexsort((raw["seq"], ts))
    if len(order):
        order = order[np.r_[ts[order][:-1] != ts[order][1:], True]]
    ts = ts[order]
    result = []
    for s in sessions:
        pos = np.searchsorted(ts, s.ts)
        if not np.array_equal(ts[pos], s.ts):
            raise ValueError("book/trade timestamp alignment differs")
        result.append(TradeSession(**vars(s), **{
            name: raw[name][order[pos]].astype(np.float64) for name in names[2:]}))
    return result, counts


def schema(symbol, pack):
    groups = {}
    groups[0] = feature_columns("E5" if symbol == "IM" else "E6")
    groups[1] = [f"f1_w{w}_{name}" for w in WINDOWS[symbol] for name in
                 ("return_ticks", "path_vol_ticks", "efficiency", "depth_ofi", "imbalance_change", "quote_rate")]
    groups[2] = [f"f2_w{w}_{name}" for w in WINDOWS[symbol] for name in
                 ("log_volume_lots", "log_turnover_yuan", "vwap_offset_ticks", "volume_depth", "trade_unavailable")]
    groups[3] = ([f"f3_bid_gap{k}" for k in range(1, 5)]
                 + [f"f3_ask_gap{k}" for k in range(1, 5)]
                 + [f"f3_cumulative_imbalance{k}" for k in range(2, 6)]
                 + ["f3_log_bid_depth", "f3_log_ask_depth"])
    groups[4] = ["f4_time_sin", "f4_time_cos", "f4_afternoon", "f4_snapshot_interval"]
    groups[5] = ([f"f5_return_bps_{h}" for h in (3, 6, 12)]
                 + ["f5_imbalance", "f5_depth_ofi6", "f5_depth_ofi24", "f5_age_seconds", "f5_available"])
    return [name for g in feature_groups(symbol, pack) for name in groups[g]]


def sequence_schema(symbol):
    names = ["spread_ticks", "log_bid1_lots", "log_ask1_lots", "imbalance1",
             "microprice_offset_ticks", "relative_first_mid_ticks", "interval_depth_ofi",
             "interval_log_volume", "interval_vwap_offset", "quote_age", "quote_valid", "trade_valid"]
    if symbol == "ETF":
        names += [f"log_{side}{k}_lots" for side in ("bid", "ask") for k in range(2, 6)]
        names += [f"{side}_gap{k}" for side in ("bid", "ask") for k in range(1, 5)]
    return names


class Context:
    def __init__(self, session, depth=None):
        self.s = session
        self.ts = session.ts
        self.tick = TICK[session.symbol]
        self.lot = LOT[session.symbol]
        depth = depth or (5 if session.symbol == "ETF" else 1)
        view = session if depth != 1 else replace(session, bid=session.bid[:, :1],
            ask=session.ask[:, :1], bid_qty=session.bid_qty[:, :1], ask_qty=session.ask_qty[:, :1])
        self.state = causal_state(view, depth)
        n = len(self.ts)
        boundaries = np.r_[True, np.diff(self.state["segment"]) != 0] if n else np.empty(0, bool)
        self.starts = np.maximum.accumulate(np.where(boundaries, np.arange(n), 0)) if n else np.empty(0, int)
        b, a = session.bid[:, 0], session.ask[:, 0]
        B, A = session.bid_qty[:, 0], session.ask_qty[:, 0]
        self.mid = (b+a)/2
        self.depth = B+A
        self.imb = np.divide(B-A, self.depth, out=np.zeros(n), where=self.depth > 0)
        self.spread = (a-b)/self.tick
        self.adjacent = np.zeros(n, bool)
        self.ofi = np.zeros(n)
        self.delta_mid = np.zeros(n)
        self.changed = np.zeros(n)
        if n > 1:
            self.adjacent[1:] = (self.state["valid"][1:] & self.state["valid"][:-1]
                                & ~boundaries[1:])
            self.ofi[1:] = ((b[1:] >= b[:-1])*B[1:] - (b[1:] <= b[:-1])*B[:-1]
                            - (a[1:] <= a[:-1])*A[1:] + (a[1:] >= a[:-1])*A[:-1])
            self.delta_mid[1:] = np.diff(self.mid)/self.tick
            self.changed[1:] = ((b[1:] != b[:-1]) | (a[1:] != a[:-1])
                                | (B[1:] != B[:-1]) | (A[1:] != A[:-1]))
        for values in (self.ofi, self.delta_mid, self.changed):
            values[~self.adjacent] = 0
        self.dv, self.da = np.zeros(n), np.zeros(n)
        self.trade_ok = np.zeros(n, bool)
        if n > 1:
            self.dv[1:], self.da[1:] = np.diff(session.volume), np.diff(session.turnover)
            self.trade_ok[1:] = (self.adjacent[1:] & np.isfinite(session.volume[1:])
                & np.isfinite(session.volume[:-1]) & np.isfinite(session.turnover[1:])
                & np.isfinite(session.turnover[:-1]) & (self.dv[1:] >= 0) & (self.da[1:] >= 0)
                & ((self.dv[1:] > 0) == (self.da[1:] > 0)))
        self.dv[~self.trade_ok] = 0
        self.da[~self.trade_ok] = 0
        self.prefixes = {}
        for key, values in {"ofi": self.ofi, "squared": self.delta_mid**2,
                            "absolute": abs(self.delta_mid), "changed": self.changed,
                            "volume": self.dv, "turnover": self.da,
                            "bad_trade": (~self.trade_ok).astype(float)}.items():
            self.prefixes[key] = np.r_[0., np.cumsum(values)]
        dep = np.where(np.isfinite(self.depth), self.depth, 0.)
        self.depth_integral = np.r_[0., np.cumsum(np.diff(self.ts)/NS*dep[:-1])] if n else np.empty(0)

    def asof(self, query):
        return np.searchsorted(self.ts, query, side="right")-1

    def window(self, key, query, seconds):
        hi = np.searchsorted(self.ts, query, side="right")
        lo = np.searchsorted(self.ts, query-np.int64(seconds*NS), side="right")
        return self.prefixes[key][hi]-self.prefixes[key][lo]

    def integral(self, query):
        j = np.maximum(self.asof(query), 0)
        return self.depth_integral[j]+(query-self.ts[j])/NS*np.nan_to_num(self.depth[j])

    def mean_depth(self, query, seconds):
        return (self.integral(query)-self.integral(query-np.int64(seconds*NS)))/seconds

    def normalized_ofi(self, query, seconds):
        den = self.mean_depth(query, seconds)
        return np.divide(self.window("ofi", query, seconds), den,
                         out=np.zeros_like(den, dtype=float), where=den > 0)

    def trades(self, query, seconds):
        volume = self.window("volume", query, seconds)
        turnover = self.window("turnover", query, seconds)
        complete = self.window("bad_trade", query, seconds) == 0
        positive = complete & (volume > 0) & (turnover > 0)
        vwap = np.divide(turnover, volume*MULTIPLIER[self.s.symbol],
                         out=np.zeros_like(turnover), where=positive)
        return volume, turnover, complete, positive, vwap


def feature_blocks(ctx):
    """Return raw values, per-cell observed flags, and common past-only readiness."""
    s, ts = ctx.s, ctx.ts
    if not len(ts):
        widths = (25 if s.symbol == "IM" else 65, 30, 25, 14, 4)
        return ({i: np.empty((0, w)) for i, w in enumerate(widths)},
                {i: np.empty((0, w), bool) for i, w in enumerate(widths)}, np.empty(0, bool))
    f0, ready, _ = feature_matrix(s, "E5" if s.symbol == "IM" else "E6", 0.)
    blocks = {0: f0}
    observed = {0: np.isfinite(f0)}
    f1, f2, o2 = [], [], []
    for w in WINDOWS[s.symbol]:
        j = np.maximum(ctx.asof(ts-w*NS), 0)
        change = (ctx.mid-ctx.mid[j])/ctx.tick
        path = ctx.window("absolute", ts, w)
        f1.extend([change, np.sqrt(np.maximum(ctx.window("squared", ts, w), 0)),
                   np.divide(abs(change), path, out=np.zeros_like(path), where=path > 0),
                   ctx.normalized_ofi(ts, w), ctx.imb-ctx.imb[j], ctx.window("changed", ts, w)/w])
        volume, turnover, complete, positive, vwap = ctx.trades(ts, w)
        depth = ctx.mean_depth(ts, w)
        ratio = np.divide(volume, depth, out=np.zeros_like(volume), where=depth > 0)
        f2.extend([np.where(complete, np.log1p(volume/ctx.lot), 0),
                   np.where(complete, np.log1p(turnover), 0),
                   np.where(positive, (vwap-ctx.mid)/ctx.tick, 0),
                   np.where(complete, ratio, 0), (~positive).astype(float)])
        o2.extend([complete, complete, positive, complete, np.ones(len(ts), bool)])
    blocks[1], blocks[2] = np.column_stack(f1), np.column_stack(f2)
    observed[1], observed[2] = np.isfinite(blocks[1]), np.column_stack(o2)
    if s.symbol == "ETF":
        bsum, asum = np.cumsum(s.bid_qty, axis=1), np.cumsum(s.ask_qty, axis=1)
        den = bsum+asum
        imbalance = np.divide(bsum-asum, den, out=np.zeros_like(den), where=den > 0)
        blocks[3] = np.column_stack([-np.diff(s.bid, axis=1)/ctx.tick, np.diff(s.ask, axis=1)/ctx.tick,
                                     imbalance[:, 1:], np.log1p(bsum[:, -1]/ctx.lot),
                                     np.log1p(asum[:, -1]/ctx.lot)])
        observed[3] = np.isfinite(blocks[3])
    midnight = int(np.datetime64(s.day, "ns").astype(np.int64))
    u = (ts-midnight)/NS-(34200 if s.session_id == 0 else 46800-7200)
    duration = 14400 if s.symbol == "IM" else 14220
    interval = np.where(ctx.adjacent, np.r_[0., np.diff(ts)/NS], 0.)
    blocks[4] = np.column_stack([np.sin(2*np.pi*u/duration), np.cos(2*np.pi*u/duration),
                                np.full(len(ts), s.session_id), interval])
    observed[4] = np.isfinite(blocks[4])
    for g in blocks:
        if not np.isfinite(blocks[g][ready]).all():
            raise ValueError(f"nonfinite ready input: {s.symbol}/{s.day}/F{g}")
    return blocks, observed, ready


def cross_features(own, donor, lag_ms=1000):
    n = len(own.ts)
    result, observed = np.zeros((n, 8)), np.zeros((n, 8), bool)
    observed[:, -1] = True
    if not n or not len(donor.ts):
        return result, observed
    cutoff = own.ts-int(lag_ms)*1_000_000
    pos = donor.asof(cutoff)
    safe = np.maximum(pos, 0)
    selected = donor.ts[safe]
    valid = ((pos >= 0) & donor.state["valid"][safe]
             & (cutoff-selected <= STALE[donor.s.symbol]*NS)
             & (selected-donor.ts[donor.starts[safe]] >= 24*NS))
    for j, w in enumerate((3, 6, 12)):
        past = np.maximum(donor.asof(selected-w*NS), 0)
        result[:, j] = np.divide(donor.mid[safe], donor.mid[past],
                                out=np.ones(n), where=donor.mid[past] > 0)*1e4-1e4
    result[:, 3] = donor.imb[safe]
    result[:, 4] = donor.normalized_ofi(selected, 6)
    result[:, 5] = donor.normalized_ofi(selected, 24)
    result[:, 6] = (own.ts-selected)/NS
    result[~valid] = 0
    result[:, 7] = valid
    observed[valid, :7] = True
    if not np.isfinite(result).all():
        raise ValueError("nonfinite cross features")
    return result, observed


def assemble(symbol, pack, blocks, observed):
    groups = feature_groups(symbol, pack)
    x = np.column_stack([blocks[g] for g in groups])
    mask = np.column_stack([observed[g] for g in groups])
    if pack != "flat_P2" and x.shape[1] != dimensions(symbol, pack):
        raise ValueError("feature dimension mismatch")
    return x, mask


def sequence_batch(ctx, rows):
    """Only materialize the requested batch, never all overlapping daily sequences."""
    s = ctx.s
    rows = np.asarray(rows, dtype=np.int64)
    step = 1 if s.symbol == "IM" else 3
    query = s.ts[rows, None]+np.arange(-60, 1, step)[None, :]*NS
    pos = ctx.asof(query)
    safe = np.maximum(pos, 0)
    valid = ((pos >= 0) & ctx.state["valid"][safe]
             & (ctx.state["segment"][safe] == ctx.state["segment"][rows, None])
             & (query-s.ts[safe] <= STALE[s.symbol]*NS))
    first = np.argmax(valid, axis=1)
    first_mid = ctx.mid[safe[np.arange(len(rows)), first]][:, None]
    volume, _, complete, positive, vwap = ctx.trades(query, step)
    interval = valid & np.column_stack([np.zeros(len(rows), bool), valid[:, :-1]])
    complete &= interval
    positive &= interval
    fields = [ctx.spread[safe], np.log1p(np.maximum(s.bid_qty[safe, 0], 0)/ctx.lot),
              np.log1p(np.maximum(s.ask_qty[safe, 0], 0)/ctx.lot), ctx.imb[safe],
              ctx.spread[safe]*ctx.imb[safe]/2, (ctx.mid[safe]-first_mid)/ctx.tick,
              np.where(interval, ctx.normalized_ofi(query, step), 0),
              np.where(complete, np.log1p(volume/ctx.lot), 0),
              np.where(positive, (vwap-ctx.mid[safe])/ctx.tick, 0),
              (query-s.ts[safe])/NS, valid.astype(float), positive.astype(float)]
    flags = [valid]*6+[interval, complete, positive, valid,
                       np.ones_like(valid), np.ones_like(valid)]
    if s.symbol == "ETF":
        for qty in (s.bid_qty, s.ask_qty):
            for k in range(1, 5):
                fields.append(np.log1p(np.maximum(qty[safe, k], 0)/ctx.lot))
                flags.append(valid)
        for prices, sign in ((s.bid, -1), (s.ask, 1)):
            for k in range(4):
                fields.append(sign*(prices[safe, k+1]-prices[safe, k])/ctx.tick)
                flags.append(valid)
    x, seen = np.stack(fields, axis=-1), np.stack(flags, axis=-1)
    x[~seen] = 0
    if not np.isfinite(x).all():
        raise ValueError("nonfinite sequence token")
    return x, seen
