"""Oracle-only data adapter: strict raw level-one readiness and frozen labels."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from development.predict.common.market import read_day, causal_state, NS
from development.predict.common.labels import forward_labels


def level_one(session):
    # Strip deep levels BEFORE any validity/segment checks; book_valid also
    # checks sorted best price, so merely passing depth=1 would not suffice.
    return replace(session, bid=session.bid[:, :1], ask=session.ask[:, :1],
                   bid_qty=session.bid_qty[:, :1], ask_qty=session.ask_qty[:, :1])


class OracleSignals:
    def __init__(self, sessions, tolerances):
        self.rows = {}
        self.coverage = {"rows": 0, "ready": 0}
        for raw in sessions:
            s = level_one(raw)
            state = causal_state(s, 1)
            labels = forward_labels(s, tolerances)
            hs = labels["horizons_seconds"].tolist()
            self.horizon_index = {int(h): i for i, h in enumerate(hs)}
            for i, ts in enumerate(s.ts):
                self.rows[int(ts)] = (bool(state["history_ready"][i]),
                                     labels["target_ticks"][i], labels["valid_mask"][i],
                                     labels["matched_time_ns"][i])
            self.coverage["rows"] += len(s.ts)
            self.coverage["ready"] += int(state["history_ready"].sum())

    def get(self, ts, horizon, deadline):
        if horizon*NS > deadline-ts:
            return 0.0, "beyond_deadline", -1
        record = self.rows.get(ts)
        if record is None:
            raise KeyError(f"missing exact Oracle timestamp {ts}")
        ready, y, valid, tau = record
        if not ready:
            return 0.0, "history_not_ready", -1
        j = self.horizon_index[horizon]
        if not valid[j]:
            return 0.0, "invalid_label", int(tau[j])
        if tau[j] > deadline:
            return 0.0, "matched_after_deadline", int(tau[j])
        assert np.isfinite(y[j]) and ts+horizon*NS <= tau[j] <= deadline
        return float(y[j]), "oracle", int(tau[j])

    @classmethod
    def from_day(cls, root, symbol, day, tolerances):
        return cls(read_day(Path(root)/"data"/symbol/f"{day}.parquet", symbol)[0], tolerances)
