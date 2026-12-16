"""PPO-05. Expert identities on the actual current inventory and clock."""
from development.execution.common.ppo9_policy import Quantity, BlindExperts, center
from development.execution.signal_twap.executor import SignalTWAP
from development.execution.alpha_ac.executor import Executor as AC
from development.execution.rollout.executor import Executor as Rollout
from development.execution.forecast_mpc.executor import Executor as MPC


class Executor(Quantity):
    def __init__(self, duration, interval, tail, provider, artifact, trace=False):
        super().__init__(duration, interval, tail, provider, artifact, trace)
        p = BlindExperts(interval) if provider.blind else provider
        args = (duration, interval, tail)
        g, b = center(artifact["symbol"])
        self.experts = {"E1": SignalTWAP(*args, g, b, p), "E2": AC(*args, p),
                        "E6": Rollout(*args, p)}
        if artifact["symbol"] == "ETF":
            self.experts.update(E5_full=MPC(*args, p), E5_short=MPC(*args, p, variant="short"))

    def grid(self, state, scheduled, detail):
        targets = [max(scheduled, state.filled)]
        for expert in self.experts.values():
            target, _ = expert.choose_target(state, scheduled, state.tick.ts)
            targets.append(max(target, state.filled))
        detail["experts"] = ("E0", *self.experts)
        return tuple(t-state.filled for t in targets), (True,)*len(targets)
