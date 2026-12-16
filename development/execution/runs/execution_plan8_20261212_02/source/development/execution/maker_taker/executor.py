"""E7. Keep the E0 schedule and route once, only when the simulator is idle."""
import numpy as np

from algos import Child
from development.execution.common.state import market, signal
from development.execution.signal_twap.executor import ScheduledIOC, NS

ROUTES = ("TAKE", "MAKE", "WAIT")
FIELDS = ("remaining_fraction", "due_fraction", "time_fraction", "spread_cost_ticks",
          "log_same_lots", "log_opposite_lots")


def features(state, scheduled, duration):
    r, t, gap, cost, same, opposite, *_ = market(state, scheduled, duration)
    return r, -gap, t, cost, same, opposite


class Executor(ScheduledIOC):
    def __init__(self, duration, interval, tail, provider, artifact, trace=False):
        if isinstance(artifact, dict) and artifact.get("source") != getattr(provider, "source", None):
            raise ValueError("E7 fit source does not match provider")
        self.provider, self.artifact = provider, artifact
        super().__init__(duration, interval, tail, trace)

    def reset(self, order):
        super().reset(order)
        self.route = None
        if order is not None:
            self.ttl_ns = NS // 2 if order.symbol == "IM" else 3 * NS

    def choose_target(self, state, scheduled, now):
        self.route = None
        return scheduled, dict(signal_reason="no_route", signals=(), mask=(), route=None)

    def choose_route(self, state):
        model = self.artifact
        if isinstance(model, str):
            if model.upper() not in ROUTES:
                raise ValueError(model)
            return model.upper(), dict(signal_reason="forced", signals=(), mask=())
        o = state.order
        values, mask, reason = signal(self.provider, state.tick.ts, o.deadline, o.sign)
        detail = dict(signals=values, mask=mask, signal_reason=reason)
        if not any(mask):
            return "TAKE", detail
        row = features(state, self.target, self.duration_ns / NS)
        if not self.provider.blind:
            row += values + mask
        x = np.asarray(row)
        scores = model["coef"] @ ((x - model["mean"]) / model["scale"]) + model["intercept"]
        outside = (x < model["lower"]) | (x > model["upper"])
        self.counts["scored"] += 1
        self.counts["out_of_range"] += int(outside.any())
        for i in np.flatnonzero(outside):
            self.counts[f"out_of_range_{i}"] += 1
        costs = (0., *scores.tolist())
        detail.update(scores_bps=costs, out_of_range=outside.tolist())
        return ROUTES[costs.index(min(costs))], detail

    def decide(self, state):
        child = super().decide(state)
        if child is None or self.is_urgent(state):
            return child
        if self.route is not None:
            return child if self.route == "TAKE" else None
        if not state.same:
            return child
        self.route, detail = self.choose_route(state)
        self.counts["route_" + self.route] += 1
        self.counts["no_route"] -= 1
        self.counts[detail["signal_reason"]] += 1
        if self.trace:
            self.logs[-1].update(route=self.route, route_ts=state.tick.ts,
                                 route_filled=state.filled, **detail)
        if self.route == "MAKE":
            return Child(child.quantity, state.same[0][0], "GTC", "make")
        return child if self.route == "TAKE" else None
