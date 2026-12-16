"""PPO-08. Exactly the E7 decision points and GTC handling."""
import numpy as np

from development.execution.maker_taker.executor import ROUTES
from development.execution.common.ppo9_policy import Route, forward, softmax, draw, record


class Executor(Route):
    def choose_route(self, state):
        x, detail = self.inputs(state, self.target)
        if x is None:
            return "TAKE", detail
        logits, value = forward(self.artifact, x)
        probs = softmax(logits)
        action = draw(probs, (0, 1, 2), self.sampler)
        q = self.target - state.filled
        record(self, state.tick.ts, (x, (True,)*3, action, np.log(probs[action]), value),
               detail, (q, q, 0), probs)
        self.counts["waits"] += int(action == 2)
        detail["q"] = 0 if action == 2 else q
        return ROUTES[action], detail
