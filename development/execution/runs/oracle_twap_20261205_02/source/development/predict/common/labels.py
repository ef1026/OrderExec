"""Offline-only forward labels; never pass this module's results into model features."""
import numpy as np
from .market import HORIZONS, NS, TICK, Session, causal_state


def forward_labels(s: Session, tolerance_ns: dict | None = None,
                   split_end_ns: int | None = None) -> dict:
    hs = np.asarray(HORIZONS[s.symbol], dtype=np.int64)
    target = s.ts[:, None] + hs[None, :] * NS
    n = len(s.ts)
    shape = target.shape
    tau = np.full(shape, -1, np.int64)
    delay = np.full(shape, -1, np.int64)
    values = np.full(shape, np.nan)
    reason = np.full(shape, "no_match", dtype="U24")
    ok = np.zeros(shape, bool)
    if n:
        state = causal_state(s)
        pos = np.searchsorted(s.ts, target, side="left")
        safe = np.minimum(pos, n-1)
        anchor = state["valid"][:, None]
        same = state["segment"][safe] == state["segment"][:, None]
        ok = anchor & (pos < n) & state["valid"][safe] & same
        reason[~np.broadcast_to(anchor, shape)] = "invalid_anchor"
        reason[(pos < n) & ~same & anchor] = "segment_boundary"
        if split_end_ns is not None:
            reason[ok & (s.ts[safe] > split_end_ns)] = "split_boundary"
            ok &= s.ts[safe] <= split_end_ns
        tau[ok] = s.ts[safe][ok]
        delay[ok] = (s.ts[safe] - target)[ok]
        if tolerance_ns is not None:
            eps = np.asarray([tolerance_ns[str(int(h))] for h in hs], np.int64)
            rejected = ok & (delay > eps)
            reason[rejected] = "over_tolerance"
            ok &= ~rejected
        mid = (s.bid[:, 0]+s.ask[:, 0])/2
        change = (mid[safe]-mid[:, None])/TICK[s.symbol]
        values[ok] = change[ok]
        reason[ok] = "valid"
    return {"symbol": s.symbol, "day": s.day, "session_id": s.session_id, "contract": s.contract,
            "horizons_seconds": hs, "timestamp_ns": s.ts, "target_time_ns": target,
            "matched_time_ns": tau, "alignment_delay_ns": delay, "target_ticks": values,
            "valid_mask": ok, "invalid_reason": reason}
