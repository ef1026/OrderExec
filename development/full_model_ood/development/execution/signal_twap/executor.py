"""Quantity control only. The original simulator owns all fills and latency."""
import math
from collections import Counter

import algos as A

NS = 1_000_000_000


def discrete_target(quantity, lot, filled, scheduled, signed_signal, gamma, xi_scale, current_cost):
    """Exact convex minimization on the integer cumulative-target lattice.

    J(y)=gamma*((y-scheduled)/Q)^2-(xi*(c+a)-c)*y/Q, up to constants.
    Filled inventory is irreversible. No additional schedule corridor.
    Equal objectives choose the smaller target.
    """
    lower = max(filled, 0)
    upper = quantity
    lower = math.ceil(lower/lot)*lot
    upper = math.floor(upper/lot)*lot
    advantage = xi_scale*(current_cost+signed_signal)-current_cost
    optimum = scheduled + quantity*advantage/(2*gamma)
    optimum = min(upper, max(lower, optimum))
    candidates = {lower, upper, math.floor(optimum/lot)*lot, math.ceil(optimum/lot)*lot}
    candidates = [v for v in candidates if lower <= v <= upper]
    def objective(v):
        return gamma*((v-scheduled)/quantity)**2-advantage*v/quantity
    return min(candidates, key=lambda v: (objective(v), v))


class ScheduledIOC(A.Algo):
    """Matching TWAP, nominal-time anchored; one fixed target per control slot."""
    def __init__(self, duration, interval, tail, trace=False):
        super().__init__(interval=interval, ttl=interval, urgent=tail/duration)
        self.duration_ns = int(duration*NS)
        self.tail_ns = int(tail*NS)
        self.nslots = duration//interval
        assert self.nslots*interval == duration
        self.trace = trace
        self.reset(None)

    def reset(self, order):
        self.last_slot = -1
        self.target = 0
        self.logs = []
        self.counts = Counter()

    def urgent_start(self, order):
        return order.deadline-self.tail_ns

    def choose_target(self, state, scheduled, now):
        return scheduled, {"signal_reason": "twap", "signed_signal": 0.0}

    def observe(self, state):
        if self.is_urgent(state):
            return
        if not state.opposite or not state.same:
            self.counts["invalid_book"] += 1
            return
        o, now = state.order, state.tick.ts
        nominal = o.deadline-self.duration_ns
        slot = min(self.nslots-1, (now-nominal)//self.interval_ns)
        if slot == self.last_slot:
            return
        assert slot > self.last_slot and slot >= 0
        self.last_slot = slot
        scheduled = min(o.quantity, math.ceil(o.quantity*(slot+1)/(self.nslots*o.lot))*o.lot)
        self.target, detail = self.choose_target(state, scheduled, now)
        self.counts[detail["signal_reason"]] += 1
        self.counts["updates"] += 1
        assert 0 <= self.target <= o.quantity and self.target % o.lot == 0
        if self.trace:
            self.logs.append({"ts": now, "slot": int(slot), "filled": state.filled,
                              "scheduled": scheduled, "target": self.target,
                              "delay_ns": now-(nominal+slot*self.interval_ns), **detail})

    def decide(self, state):
        if not state.opposite:
            return None
        if self.is_urgent(state):
            return self.sweep(state)
        due = max(0, self.target-state.filled)
        if not due:
            return None
        return A.Child(due, state.opposite[0][0], "IOC", "twap")


class SignalTWAP(ScheduledIOC):
    def __init__(self, duration, interval, tail, gamma, xi_scale, provider,
                 zero=False, trace=False):
        assert gamma > 0 and xi_scale > 0
        self.gamma, self.xi_scale = float(gamma), float(xi_scale)
        self.provider, self.zero = provider, zero
        super().__init__(duration, interval, tail, trace)

    def choose_target(self, state, scheduled, now):
        o = state.order
        if self.zero:
            signal, reason, matched = 0.0, "zero", -1
        else:
            signal, reason, matched = self.provider.get(now, self.interval_ns//NS, o.deadline)
        signed = o.sign*signal
        cost = o.sign*(state.opposite[0][0]-state.tick.mid)/o.tick
        # A missing/invalid Oracle signal skips optimization for this slot.
        # It must not delete a parent or fabricate a completed fill.
        if reason not in ("oracle", "zero", "model"):
            return scheduled, {"signal_reason": reason, "signed_signal": 0.0,
                               "matched_time_ns": matched, "current_cost": cost,
                               "future_cost": None, "gamma": self.gamma, "xi_scale": self.xi_scale}
        target = discrete_target(o.quantity, o.lot, state.filled, scheduled,
                                 signed, self.gamma, self.xi_scale, cost)
        return target, {"signal_reason": reason, "signed_signal": signed,
                        "matched_time_ns": matched, "current_cost": cost,
                        "future_cost": self.xi_scale*(cost+signed),
                        "gamma": self.gamma, "xi_scale": self.xi_scale}

    def decide(self, state):
        child = super().decide(state)
        if child is not None and child.reason == "twap":
            return child._replace(reason="forecast_ioc" if not self.zero else "twap")
        return child
