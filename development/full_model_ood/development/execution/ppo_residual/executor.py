"""PPO-01. Residual around the currently feasible TWAP debt."""
from development.execution.common.ppo9_policy import Quantity, shifted

OFFSETS = {"IM": (-1, 0, 1, 2), "ETF": (-1, -.5, 0, .5, 1, 2)}


class Executor(Quantity):
    def grid(self, state, scheduled, detail):
        return shifted(state, max(0, scheduled - state.filled), OFFSETS[state.order.symbol])
