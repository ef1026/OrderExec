"""PPO-04. Choose fixed E1 parameter identities and solve on the current book."""
from itertools import product

from development.execution.common.ppo9_policy import Quantity, center
from development.execution.signal_twap.executor import discrete_target


def pairs(symbol):
    g, b = center(symbol)
    return tuple((g*i, b*j) for i, j in product((.5, 1., 2.), (.5, 1., 1.5)))


class Executor(Quantity):
    def reset(self, order):
        super().reset(order)
        self.previous_pair = None

    def choose_target(self, state, scheduled, now):
        if not self.provider.blind and state.remaining:
            _, mask, reason = self.provider.vector(now, state.order.deadline)
            if not mask[1]:
                return max(scheduled, state.filled), dict(signal_reason=reason, signals=(), mask=(),
                                                         fallback="missing_delta")
        return super().choose_target(state, scheduled, now)

    def grid(self, state, scheduled, detail):
        o = state.order
        c = o.sign*(state.opposite[0][0] - state.tick.mid)/o.tick
        a = 0. if self.provider.blind else detail["signals"][1]
        quantities = tuple(discrete_target(o.quantity, o.lot, state.filled, scheduled, a, g, b, c)
                           - state.filled for g, b in pairs(o.symbol))
        detail["duplicate_targets"] = len(quantities) - len(set(quantities))
        return quantities, (True,)*9

    def policy(self, state, scheduled, z, detail):
        target, detail = super().policy(state, scheduled, z, detail)
        if self.trace:
            pair = pairs(state.order.symbol)[detail["action"]]
            detail["parameters"] = pair
            detail["switched"] = self.previous_pair is not None and self.previous_pair != pair
            self.previous_pair = pair
        return target, detail
