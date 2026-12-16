"""PPO-02. IM stopping with a mandatory attempt as opportunities run out."""
from development.execution.common.ppo9_policy import Quantity


class Executor(Quantity):
    def grid(self, state, scheduled, detail):
        opportunities = 14 - self.last_slot
        detail["opportunities"] = opportunities
        return (0, 1), (opportunities > state.remaining, True)
