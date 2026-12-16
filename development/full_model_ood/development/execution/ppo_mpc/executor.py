"""PPO-06. Lot-rounded offsets around E5 Full's first action."""
from development.execution.common.ppo9_policy import Quantity, BlindExperts, shifted
from development.execution.forecast_mpc.executor import Executor as MPC

OFFSETS = (-1, -.5, 0, .5, 1)


class Executor(Quantity):
    def __init__(self, duration, interval, tail, provider, artifact, trace=False):
        super().__init__(duration, interval, tail, provider, artifact, trace)
        self.mpc = MPC(duration, interval, tail, BlindExperts(interval) if provider.blind else provider)

    def grid(self, state, scheduled, detail):
        target, info = self.mpc.choose_target(state, scheduled, state.tick.ts)
        detail.update(mpc_target=target, residual=info.get("residual"))
        return shifted(state, target - state.filled, OFFSETS)
