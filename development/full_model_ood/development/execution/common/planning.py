"""Plan8 §§3.4, 5, 8–9. Deterministic plans never update simulated fills."""
from functools import lru_cache
from itertools import combinations
from math import ceil
from time import perf_counter_ns

import numpy as np

from development.execution.common.state import signal
from development.execution.signal_twap.executor import NS, ScheduledIOC

GAMMA, KAPPA = 4., 1.


def round_lot(q, lot, cap):
    """Nearest legal additional quantity. Half a lot rounds down."""
    return min(cap // lot, max(0, ceil(q / lot - .5))) * lot


@lru_cache(maxsize=1024)
def nodes(quantity, lot, slots, interval, tail, left):
    """Nanosecond inputs. Include now and one virtual sweep at D-tail."""
    count = (left - tail + interval - 1) // interval
    first = left - tail - (count - 1) * interval
    delta = (0.,) + tuple((first + i * interval) / NS for i in range(count))
    w = (first / interval,) + (1.,) * (count - 1) + (tail / interval,)
    end = slots - tail // interval
    schedule = tuple(ceil(quantity * (k + 1) / (slots * lot)) * lot
                     for k in range(end - count, end))
    return delta, w, schedule


def curve(delta, horizons, values, mask):
    knots, prices = [0.], [0.]
    for h, a, valid in zip(horizons, values, mask):
        if valid:
            knots.append(h)
            prices.append(a)
    return np.interp(delta, knots, prices)


class PlanningIOC(ScheduledIOC):
    variants = ("full",)

    def __init__(self, duration, interval, tail, provider, trace=False, variant="full"):
        if variant not in self.variants:
            raise ValueError(variant)
        self.provider, self.variant = provider, variant
        self.horizons = tuple(interval * k // 2 for k in (1, 2, 4, 8, 16, 32))
        super().__init__(duration, interval, tail, trace)

    def choose_target(self, state, scheduled, now):
        o, filled, remaining = state.order, state.filled, state.remaining
        feasible = max(filled, scheduled)
        detail = dict(remaining=remaining, feasible=feasible, continuous_target=None,
                      signals=(0.,) * 6, mask=(False,) * 6, read_ns=0, solve_ns=0)
        if remaining == 0:
            return filled, dict(detail, signal_reason="complete", action_reason="complete")

        started = perf_counter_ns()
        if self.variant == "short":
            ticks, reason, _ = self.provider.get(now, self.horizons[1], o.deadline)
            valid = reason in ("model", "oracle", "zero")
            mask = (False, valid, False, False, False, False)
            values = (0., o.sign * ticks if valid else 0., 0., 0., 0., 0.)
        else:
            values, mask, reason = signal(self.provider, now, o.deadline, o.sign)
        read = perf_counter_ns()
        detail.update(signals=values, mask=mask, signal_reason=reason, read_ns=read-started)
        if not any(mask):
            return feasible, dict(detail, action_reason="fallback_twap")

        delta, w, schedule = nodes(o.quantity, o.lot, int(self.nslots), self.interval_ns,
                                   self.tail_ns, o.deadline - now)
        assert scheduled == schedule[0]
        p = curve(delta, self.horizons, values, mask)
        c = o.sign * (state.opposite[0][0] - state.tick.mid) / o.tick
        x, diagnostics = self.plan(o, filled, p, w, schedule, c)
        q = float(x[0]) * o.quantity
        target = filled + round_lot(q, o.lot, min(remaining, o.max_child))
        detail.update(diagnostics, continuous_target=filled+q, tail_qty=float(x[-1])*o.quantity,
                      action_reason="plan", solve_ns=perf_counter_ns()-read)
        if self.trace:
            detail.update(delta=delta, w=w, p=p.tolist(), current_cost=c, x=x.tolist(),
                          r=np.maximum(0., remaining / o.quantity - x.cumsum()).tolist())
        return target, detail


def costs(x, p, w, r, c, targets, gamma, kappa):
    """AC uses target 1 and kappa=0. MPC and rollout share identical terms."""
    deviation = 1 - r + x[:-1].cumsum() - targets
    parts = dict(spread=float(c*r), drift=float(p @ x), size=float((x*x / w).sum()),
                 tail=float(kappa*x[-1]**2))
    parts["tracking" if kappa else "risk"] = float(gamma * (deviation**2 @ w[:-1]))
    return dict(objective=sum(parts.values()), cost=parts)


@lru_cache(maxsize=512)
def quadratic(w, gamma, kappa):
    # B maps planned increments to cumulative fills at ordinary nodes only.
    b = np.tri(len(w)-1, len(w))
    weighted = 2 * gamma * b.T * w[:-1]
    h = np.diag(2 / np.asarray(w)) + weighted @ b
    h[-1, -1] += 2*kappa
    return h, weighted, float(np.linalg.eigvalsh(h)[-1])


def project(y, r):
    descending = np.sort(y)[::-1]
    levels = (descending.cumsum() - r) / np.arange(1, len(y)+1)
    return np.maximum(0., y - levels.max())


def face(h, g, r, active):
    """Solve equality-constrained KKT on a given set of nonzero coordinates."""
    n = len(active)
    kkt = np.ones((n+1, n+1))
    kkt[:n, :n] = h[np.ix_(active, active)]
    kkt[n, n] = 0
    rhs = np.empty(n+1)
    rhs[:n], rhs[n] = -g[active], r
    x = np.zeros_like(g)
    x[active] = np.linalg.solve(kkt, rhs)[:n]
    return x


def solve(p, w, r, targets, gamma, kappa):
    """Projected gradient with certified KKT early exit, see plan8 §8."""
    h, weighted, M = quadratic(w, gamma, kappa)
    # c*sum(x) is constant. Leave it out of gradients, include it in costs.
    g = p + weighted @ (1-r - np.asarray(targets))

    def step(x):
        y = project(x - (h @ x + g) / M, r)
        return y, float(np.abs(y-x).max())

    def certified(x):
        if x.min() < -1e-12:
            return None
        np.maximum(x, 0., out=x)
        if abs(x.sum()-r) > 1e-10:
            return None
        grad = h @ x + g
        if grad[x > 0].max() - grad.min() > 1e-9:
            return None
        _, residual = step(x)
        if residual <= 1e-9:
            return x, dict(residual=residual, iterations=iteration, enumerated=enumerated)

    iteration = enumerated = 0
    if w[0] > 1e-6:
        x = np.asarray(w) * (r / sum(w))
        tried = set()
        for iteration in range(1, 2001):
            # Try the positive face, discarding negative trial coordinates.
            # A rejected trial never changes the projected gradient iterate.
            active = np.flatnonzero(x)
            while active.size and active.tobytes() not in tried:
                tried.add(active.tobytes())
                trial = face(h, g, r, active)
                result = certified(trial)
                if result is not None:
                    return result
                active = np.flatnonzero(trial > 0)
            y, residual = step(x)
            if residual <= 1e-9 and abs(x.sum()-r) <= 1e-10:
                return x, dict(residual=residual, iterations=iteration, enumerated=0)
            x = y

    # Very short first interval or iteration limit. Strict convexity makes
    # the first face passing the global KKT checks a certificate of optimality.
    for size in range(len(p), 0, -1):
        for indices in combinations(range(len(p)), size):
            enumerated += 1
            result = certified(face(h, g, r, np.asarray(indices)))
            if result is not None:
                return result
    raise ArithmeticError("uncertified plan", p.tolist(), w, r, targets, gamma, kappa)
