"""PPO-12. Four-slot nominal blocks, E8 quantity grid plus E7 routing."""
from math import ceil

import numpy as np

from development.execution.common.ppo9_policy import Route, shifted, unique, softmax, forward, draw, record
from development.execution.signal_rl.executor import action_grid


class Executor(Route):
    def reset(self, order):
        super().reset(order)
        self.block, self.goal = -1, None
        self.pending = "TAKE"

    def choose_target(self, state, scheduled, now):
        self.route = None
        if not state.remaining:
            return state.filled, dict(signal_reason="completed", mask=(), signals=(), route=None)
        x, detail = self.inputs(state, scheduled)
        self.reason = detail["signal_reason"]
        if x is None:
            self.pending = "TAKE"
            return max(scheduled, state.filled), detail
        o, stage = state.order, self.artifact["stage"]
        block = self.last_slot // 4
        end = min(14, 4*(block+1))
        if self.block != block:
            self.block = block
            base = ceil(end*o.quantity/(16*o.lot))*o.lot
            if stage == "low":
                self.goal = max(state.filled, base)
            else:
                amounts, valid = shifted(state, base - state.filled, (-1, 0, 1))
                logits, value = forward(self.artifact["high"], x)
                probs = softmax(logits, valid)
                a = draw(probs, amounts, self.sampler)
                self.goal = state.filled + amounts[a]
                decision = {}
                record(self, now, (x, valid, a, np.log(probs[a]), value), decision, amounts, probs)
                detail["high"] = decision
        gap = max(0, self.goal - state.filled)
        z = np.append(x, np.array([gap/o.quantity, (end-self.last_slot)/4], np.float32))
        raw, legal = action_grid(o, state.remaining, scheduled - state.filled)
        clipped = tuple(min(gap, q) for q in raw)
        keep = unique(clipped)
        valid = (True,) + tuple(v and first for v, first in zip(legal[1:], keep[1:]) for _ in range(2))
        amounts = (0,) + tuple(q for q in clipped[1:] for _ in range(2))
        logits, value = forward(self.artifact["low"], z)
        probs = softmax(logits, valid)
        a = draw(probs, amounts, self.sampler if stage == "low" else None)
        if stage == "low":
            record(self, now, (z, valid, a, np.log(probs[a]), value), detail, amounts, probs)
        elif self.trace:
            detail.update(action=a, quantities=amounts, action_mask=valid, probabilities=probs.tolist())
        self.pending = "WAIT" if not a else "TAKE" if a % 2 else "MAKE"
        self.counts["waits"] += int(not a)
        if not a:
            self.counts["route_WAIT"] += 1
            detail["route"] = "WAIT"
        detail.update(goal=self.goal, goal_end=end, q=amounts[a], proposed_route=self.pending)
        return state.filled + amounts[a], detail

    def choose_route(self, state):
        # The low-level action is fixed for the slot. The exchange may still block it.
        self.counts["no_route"] += 1
        self.counts[self.reason] -= 1
        return self.pending, dict(signal_reason=self.reason)
