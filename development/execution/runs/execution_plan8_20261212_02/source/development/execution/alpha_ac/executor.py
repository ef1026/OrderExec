"""E2. Alpha-AC with fixed inventory risk and quadratic size penalties."""
from functools import lru_cache

import numpy as np

from development.execution.common.planning import PlanningIOC, costs, solve

RHO = .01


@lru_cache(maxsize=256)
def transitions(quantity, weight):
    return tuple(tuple((q/quantity, (q/quantity)**2/weight + RHO*weight*((m-q)/quantity)**2)
                       for q in range(m+1)) for m in range(quantity+1))


def integer_plan(p, w, quantity, remaining):
    """IM deterministic recursion at one snapshot. State is remaining lots."""
    # The common spread c times total remaining is independent of the plan.
    value = [p[-1].item()*m/quantity + (m/quantity)**2/w[-1] for m in range(remaining+1)]
    policy = []
    for price, weight in zip(p[:-1].tolist()[::-1], w[:-1][::-1]):
        actions, previous = [], []
        for m, row in enumerate(transitions(quantity, weight)[:remaining+1]):
            best, action = float("inf"), 0
            for q, (x, penalty) in enumerate(row):
                candidate = price*x + penalty + value[m-q]
                if candidate < best - 1e-13:
                    best, action = candidate, q
            actions.append(action)
            previous.append(best)
        policy.append(actions)
        value = previous
    path = []
    for actions in reversed(policy):
        q = actions[remaining]
        path.append(q)
        remaining -= q
    return np.asarray(path + [remaining]) / quantity


class Executor(PlanningIOC):
    name = "alpha_ac"

    def plan(self, order, filled, p, w, schedule, c):
        left = order.quantity - filled
        r = left / order.quantity
        targets = np.ones(len(schedule))
        if order.symbol == "IM":
            x, info = integer_plan(p, w, order.quantity, left), {}
        else:
            x, info = solve(p, w, r, targets, RHO, 0.)
        info.update(costs(x, p, w, r, c, targets, RHO, 0.))
        return x, info
