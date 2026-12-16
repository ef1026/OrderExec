"""Causal observations shared by plan8 learned execution policies."""
from math import log1p

from development.execution.signal_twap.executor import ScheduledIOC


def market(state, scheduled, duration, last_qty=0, last_ts=None):
    o, t = state.order, state.tick
    return (state.remaining/o.quantity, (o.deadline-t.ts)/(duration*1e9),
            (state.filled-scheduled)/o.quantity, o.sign*(state.opposite[0][0]-t.mid)/o.tick,
            log1p(state.same[0][1]/o.lot), log1p(state.opposite[0][1]/o.lot),
            last_qty/o.quantity, 0. if last_ts is None else (t.ts-last_ts)/(duration*1e9),
            float(last_ts is None))


def signal(provider, ts, deadline, sign):
    values, mask, reason = provider.vector(ts, deadline)
    return tuple(sign*x for x in values), mask, reason


class TrackedIOC(ScheduledIOC):
    """Remember sends, including retries. An update while blocked is not a send."""
    def reset(self, order):
        super().reset(order)
        self.last_qty, self.last_ts = 0, None

    def decide(self, state):
        child = super().decide(state)
        if child is not None:
            self.last_qty, self.last_ts = child.quantity, state.tick.ts
        return child
