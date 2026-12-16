"""P0 causal raw-book interface. No future labels are exposed here."""
from dataclasses import dataclass
from pathlib import Path

import os
import numpy as np
import pyarrow.parquet as pq

NS = 1_000_000_000
HORIZONS = {"IM": (1, 2, 4, 8, 16, 32), "ETF": (3, 6, 12, 24, 48, 96)}
TICK = {"IM": 0.2, "ETF": 0.001}
STALE = {"IM": 2, "ETF": 4}


def data_symbol(symbol):
    return os.environ.get("ORDEREXEC_SHFE", symbol) if symbol == "IM" else symbol


@dataclass
class Session:
    symbol: str
    day: str
    session_id: int
    ts: np.ndarray
    contract: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_qty: np.ndarray
    ask_qty: np.ndarray


def read_day(path: Path, symbol: str) -> tuple[list[Session], dict]:
    cols = ["datetime", "seq", "contract"] + [
        f"{side}{k}{suffix}" for side in "ba" for k in range(1, 6)
        for suffix in ("", "_v")
    ]
    if path.parent.name == "IM":
        path = path.parent.parent/data_symbol(symbol)/path.name
    table = pq.read_table(path, columns=cols, use_threads=False)
    raw = {c: table[c].to_numpy(zero_copy_only=False) for c in cols}
    ts = raw["datetime"].astype("datetime64[ns]").astype(np.int64)
    order = np.lexsort((raw["seq"], ts))
    ordered_ts = ts[order]
    keep = np.r_[ordered_ts[:-1] != ordered_ts[1:], True]
    order = order[keep]
    raw = {c: x[order] for c, x in raw.items()}
    ts = ts[order]
    midnight = int(np.datetime64(path.stem, "ns").astype(np.int64))
    spans = [(34200, 41400), (46800, 54000 if symbol == "IM" else 53820)]
    sessions = []
    for sid, (start, end) in enumerate(spans):
        rows = (ts >= midnight + start * NS) & (ts <= midnight + end * NS)
        def book(side, suffix):
            return np.column_stack([raw[f"{side}{k}{suffix}"][rows] for k in range(1, 6)]).astype(float)
        sessions.append(Session(symbol, path.stem, sid, ts[rows], raw["contract"][rows],
                                book("b", ""), book("a", ""), book("b", "_v"), book("a", "_v")))
    return sessions, {"raw_rows": table.num_rows, "duplicate_timestamp_rows": table.num_rows-len(ts),
                      "session_rows": sum(len(s.ts) for s in sessions)}


def book_valid(s: Session, depth: int) -> np.ndarray:
    b, a = s.bid[:, :depth], s.ask[:, :depth]
    bq, aq = s.bid_qty[:, :depth], s.ask_qty[:, :depth]
    valid = (np.isfinite(b) & np.isfinite(a) & np.isfinite(bq) & np.isfinite(aq)
             & (b > 0) & (a > 0) & (bq > 0) & (aq > 0)).all(axis=1)
    valid &= s.bid[:, 0] <= s.ask[:, 0]
    if depth > 1:
        valid &= (np.diff(b, axis=1) < 0).all(axis=1) & (np.diff(a, axis=1) > 0).all(axis=1)
    # Raw level one must agree with load_day's filtered, sorted book.
    good_b = np.isfinite(s.bid) & (s.bid > 0) & (s.bid_qty > 0)
    good_a = np.isfinite(s.ask) & (s.ask > 0) & (s.ask_qty > 0)
    best_b = np.where(good_b, s.bid, -np.inf).max(axis=1)
    best_a = np.where(good_a, s.ask, np.inf).min(axis=1)
    return valid & (best_b == s.bid[:, 0]) & (best_a == s.ask[:, 0])


def causal_state(s: Session, depth: int = 1) -> dict:
    """All values at row i depend on rows <= i, including history readiness."""
    valid = book_valid(s, depth)
    n = len(s.ts)
    if not n:
        return {"valid": valid, "segment": np.empty(0, np.int64), "history_ready": valid.copy()}
    breaks = np.r_[True, (np.diff(s.ts) > STALE[s.symbol] * NS)
                   | (s.contract[1:] != s.contract[:-1]) | ~valid[:-1]] | ~valid
    segment = np.cumsum(breaks)
    starts = np.maximum.accumulate(np.where(breaks, np.arange(n), 0))
    ready = valid & (s.ts - s.ts[starts] >= 60 * NS)
    return {"valid": valid, "segment": segment, "history_ready": ready}
