"""E5. ETF receding-horizon quantity planning, full curve or delta only."""
import numpy as np

from development.execution.common.planning import GAMMA, KAPPA, PlanningIOC, costs, solve


class Executor(PlanningIOC):
    name = "forecast_mpc"
    variants = ("full", "short")

    def plan(self, order, filled, p, w, schedule, c):
        r = (order.quantity - filled) / order.quantity
        targets = np.asarray(schedule) / order.quantity
        x, info = solve(p, w, r, targets, GAMMA, KAPPA)
        info.update(costs(x, p, w, r, c, targets, GAMMA, KAPPA))
        return x, info
