"""Plan 9 policies. The simulator alone owns pending orders, fills and TTLs."""
import numpy as np

from development.execution.signal_rl.executor import Executor as Vanilla, action_grid
from development.execution.common.planning import round_lot
from development.execution.common.state import market, signal
from development.execution.maker_taker.executor import Executor as Routing
from development.execution.signal_twap.executor import NS


def unique(amounts):
    return tuple(amounts.index(q) == i for i, q in enumerate(amounts))


def shifted(state, base, offsets):
    o = state.order
    unit = 1 if o.symbol == "IM" else o.quantity/16
    amounts = tuple(round_lot(base + k*unit, o.lot, min(state.remaining, o.max_child)) for k in offsets)
    return amounts, unique(amounts)


def normalize(artifact, z):
    return ((np.asarray(z) - artifact["mean"])/artifact["scale"]).astype(np.float32)


def forward(weights, x):
    h = np.tanh(weights["body.0.weight"] @ x + weights["body.0.bias"])
    h = np.tanh(weights["body.2.weight"] @ h + weights["body.2.bias"])
    return heads(weights, h)


def heads(weights, h):
    logits = weights["actor.weight"] @ h + weights["actor.bias"]
    value = (weights["critic.weight"] @ h + weights["critic.bias"])[0]
    return logits, value


def softmax(logits, valid=None):
    if valid is not None:
        logits[~np.asarray(valid)] = -np.inf
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def draw(probs, amounts, sampler):
    if not np.isfinite(probs).all():
        raise FloatingPointError("non-finite action probabilities")
    if sampler is None:
        return max(range(len(probs)), key=lambda i: (probs[i], -amounts[i]))
    cdf = probs.cumsum(dtype=np.float64)
    return int(cdf.searchsorted(sampler.random() * cdf[-1], side="right"))


def record(algo, now, step, detail, amounts, probs):
    _, valid, action, lp, value = step[:5]
    if not np.isfinite(value) or not np.isfinite(lp):
        raise FloatingPointError("non-finite policy value or log probability")
    if algo.sampler is not None:
        algo.steps.append(step)
        algo.times.append(now)
    algo.counts["actions"] += 1
    algo.counts[f"action_{action}"] += 1
    if algo.trace:
        p = probs[probs > 0]
        detail.update(action=action, action_mask=valid, quantities=amounts,
                      probabilities=probs.tolist(), entropy=float(-(p*np.log(p)).sum()),
                      log_prob=float(lp), value=float(value))


class Quantity(Vanilla):
    """A single discrete quantity decision, with a fixed target for IOC retries."""
    def reset(self, order):
        super().reset(order)
        self.times = []

    def grid(self, state, scheduled, detail):
        return action_grid(state.order, state.remaining, scheduled-state.filled)

    def distribution(self, x, valid, detail):
        logits, value = forward(self.artifact, x)
        return softmax(logits, valid), value

    def policy(self, state, scheduled, z, detail):
        x = normalize(self.artifact, z)
        amounts, valid = self.grid(state, scheduled, detail)
        probs, value = self.distribution(x, valid, detail)
        action = draw(probs, amounts, self.sampler)
        record(self, state.tick.ts, (x, valid, action, np.log(probs[action]), value),
               detail, amounts, probs)
        q = amounts[action]
        detail.update(q=q)
        self.counts["waits"] += int(q == 0)
        return state.filled + q, detail


class Diagnostic(Quantity):
    """PPO-00 only. These fixed-weight probes never participate in training."""
    def policy(self, state, scheduled, z, detail):
        amounts, valid = self.grid(state, scheduled, detail)
        probs, _ = self.distribution(normalize(self.artifact, z), valid, detail)
        if self.mode == "sample":
            q = amounts[draw(probs, amounts, self.rng)]
        elif self.mode == "expectation":
            q = round_lot(float(probs @ amounts), state.order.lot,
                          min(state.remaining, state.order.max_child))
        elif self.mode == "median":
            cdf = 0.
            for q, p in sorted(zip(amounts, probs)):
                cdf += float(p)
                if cdf >= .5:
                    break
        else:
            q = 0 if probs[0] >= .5 else amounts[1 + draw(probs[1:], amounts[1:], None)]
        detail.update(diagnostic=self.mode, q=q, quantities=amounts, action_mask=valid,
                      probabilities=probs.tolist())
        return state.filled + q, detail


class Route(Routing):
    """Use E7's one-route-per-slot logic. Only actual IOC sends enter the history."""
    def __init__(self, *args, **kwargs):
        self.sampler = None
        super().__init__(*args, **kwargs)

    def reset(self, order):
        super().reset(order)
        self.times, self.steps = [], []
        self.last_qty, self.last_ts = 0, None

    def decide(self, state):
        child = super().decide(state)
        if child is not None and child.tif == "IOC":
            self.last_qty, self.last_ts = child.quantity, state.tick.ts
        return child

    def inputs(self, state, scheduled):
        o, now = state.order, state.tick.ts
        values, mask, reason = signal(self.provider, now, o.deadline, o.sign)
        detail = dict(signal_reason=reason, signals=values, mask=mask)
        if not any(mask):
            return None, detail
        z = market(state, scheduled, self.duration_ns / NS, self.last_qty, self.last_ts)
        if not self.provider.blind:
            z += values + mask
        return normalize(self.artifact, z), detail


class BlindExperts:
    """Zero drift at nominally legal horizons, without consulting a predictor."""
    def __init__(self, interval):
        self.horizons = tuple(interval * k // 2 for k in (1, 2, 4, 8, 16, 32))

    def vector(self, ts, deadline):
        return (0.,)*6, tuple(ts+h*NS <= deadline for h in self.horizons), "zero"

    def get(self, ts, h, deadline):
        return 0., "zero" if ts+h*NS <= deadline else "beyond_deadline", -1


def center(symbol):
    return (8., 1.) if symbol == "IM" else (4., 2.)
