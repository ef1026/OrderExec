"""E6. One simulated step, then catch up to E0 at each nominal window."""
import numpy as np

from development.execution.common.planning import GAMMA, KAPPA, PlanningIOC, costs, round_lot


def candidates(order, filled, scheduled):
    cap = min(order.quantity - filled, order.max_child)
    if order.symbol == "IM":
        return range(cap+1)
    standard = order.quantity / 16
    return sorted({round_lot(q, order.lot, cap) for q in
                   (0, scheduled-filled, .5*standard, standard, 1.5*standard, 2*standard, cap)})


def rollout(quantity, filled, q, schedule):
    previous = filled + q
    path = [q]
    for target in schedule[1:]:
        due = max(0, target - previous)
        path.append(due)
        previous += due
    return np.asarray(path + [quantity-previous]) / quantity


class Executor(PlanningIOC):
    name = "rollout"

    def plan(self, order, filled, p, w, schedule, c):
        quantity = order.quantity
        r = (quantity - filled) / quantity
        targets = np.asarray(schedule) / quantity
        due = min(order.max_child, max(0, schedule[0]-filled))
        trials = []
        for q in candidates(order, filled, schedule[0]):
            x = rollout(quantity, filled, q, schedule)
            parts = costs(x, p, w, r, c, targets, GAMMA, KAPPA)
            trials.append(dict(q=q, **parts))
            if q == due:
                baseline = parts["objective"]
        optimum = min(t["objective"] for t in trials)
        winner = min((t for t in trials if t["objective"] <= optimum + 1e-13),
                     key=lambda t: (t["q"] != due, t["q"]))
        info = dict(winner, candidate_count=len(trials), improvement=baseline-winner["objective"])
        if self.trace:
            info.update(candidates=trials, baseline_q=due)
        return rollout(quantity, filled, winner["q"], schedule), info
