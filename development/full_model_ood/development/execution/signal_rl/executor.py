"""E8. Signal-conditioned quantity policy at the E0 ordinary control slots."""
import numpy as np

from development.execution.common.state import market, signal, TrackedIOC
from development.execution.signal_twap.executor import NS


def action_grid(order, remaining, due):
    cap = min(order.max_child, remaining)
    if order.symbol == "IM":
        return tuple(range(6)), tuple(i <= cap for i in range(6))
    # [0,.5,1,1.5,2,3] * Q/16, in lots. Integer ties round down.
    lots = order.quantity // order.lot
    quantities = tuple(min(cap, ((k * lots + 15) // 32) * order.lot)
                       for k in (0, 1, 2, 3, 4, 6)) + (min(cap, max(0, due)),)
    return quantities, tuple(quantities.index(q) == i for i, q in enumerate(quantities))


def distribution(model, x, valid):
    """Single-state float32 forward pass, shared by training and evaluation."""
    h = np.tanh(model["body.0.weight"] @ x + model["body.0.bias"])
    h = np.tanh(model["body.2.weight"] @ h + model["body.2.bias"])
    logits = model["actor.weight"] @ h + model["actor.bias"]
    logits[~np.asarray(valid)] = -np.inf
    weights = np.exp(logits - logits.max())
    value = (model["critic.weight"] @ h + model["critic.bias"])[0]
    return weights / weights.sum(), value


class Executor(TrackedIOC):
    def __init__(self, duration, interval, tail, provider, artifact, trace=False):
        if artifact is not None and artifact.get("source") != getattr(provider, "source", None):
            raise ValueError("PPO fit source does not match provider")
        self.provider, self.artifact = provider, artifact
        self.sampler = None  # set only by fit for stochastic episodes
        super().__init__(duration, interval, tail, trace)

    def reset(self, order):
        super().reset(order)
        self.steps = []

    def choose_target(self, state, scheduled, now):
        if not state.remaining:
            return state.filled, dict(signal_reason="completed", signals=(), mask=())
        o = state.order
        values, mask, reason = signal(self.provider, now, o.deadline, o.sign)
        detail = dict(signal_reason=reason, signals=values, mask=mask)
        if not any(mask):
            return max(scheduled, state.filled), detail
        z = market(state, scheduled, self.duration_ns / NS, self.last_qty, self.last_ts)
        if not self.provider.blind:
            z += values + mask
        return self.policy(state, scheduled, z, detail)

    def policy(self, state, scheduled, z, detail):
        model = self.artifact
        x = ((np.asarray(z) - model["mean"]) / model["scale"]).astype(np.float32)
        amounts, valid = action_grid(state.order, state.remaining, scheduled - state.filled)
        probs, value = distribution(model, x, valid)
        if not np.isfinite(probs).all() or not np.isfinite(value):
            raise FloatingPointError("non-finite PPO output")
        if self.sampler is None:
            action = max(range(len(probs)), key=lambda i: (probs[i], -amounts[i]))
        else:
            cdf = probs.cumsum(dtype=np.float64)
            action = int(cdf.searchsorted(self.sampler.random() * cdf[-1], side="right"))
            self.steps.append((x, valid, action, np.log(probs[action]), value))
        self.counts["actions"] += 1
        self.counts[f"action_{action}"] += 1
        if self.trace:
            p = probs[probs > 0]
            detail.update(action=action, q=amounts[action], action_mask=valid,
                          quantities=amounts, probabilities=probs.tolist(),
                          entropy=float(-(p * np.log(p)).sum()))
        return state.filled + amounts[action], detail
