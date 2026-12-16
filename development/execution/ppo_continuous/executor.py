"""PPO-07. Trade gate plus a continuous Beta sample on the legal positive interval."""
from math import lgamma, log, log1p

import numpy as np
import torch

from development.execution.common.planning import round_lot
from development.execution.common.ppo9_policy import Quantity, normalize, forward, softmax, draw, record


class Executor(Quantity):
    def policy(self, state, scheduled, z, detail):
        x = normalize(self.artifact, z)
        logits, value = forward(self.artifact, x)
        gate = softmax(logits[:2])
        trade = draw(gate, (0, 1), self.sampler)
        lot, cap = state.order.lot, min(state.remaining, state.order.max_child)
        a, b = (np.logaddexp(0., logits[2:])+1.).tolist()
        lp = log(float(gate[trade]))
        u, raw = .5, float(lot)
        if trade and cap > lot:
            u = self.sampler.beta(a, b) if self.sampler is not None else a/(a+b)
            lp += lgamma(a+b)-lgamma(a)-lgamma(b)+(a-1)*log(u)+(b-1)*log1p(-u)
            raw += u*(cap-lot)
        q = round_lot(raw, lot, cap) if trade else 0
        step = (x, (True, True), trade, np.float32(lp), value, (u, float(cap > lot)))
        record(self, state.tick.ts, step, detail, (0, cap), gate)
        detail.update(q=q, fraction=u if trade and cap > lot else None,
                      raw_quantity=raw if trade else 0., beta=(a, b), single_positive=cap == lot)
        self.counts["waits"] += int(not trade)
        return state.filled + q, detail


def likelihood(logits, valid, action, extra):
    gate = logits[:, :2].log_softmax(1)
    shapes = torch.nn.functional.softplus(logits[:, 2:]) + 1.
    beta = torch.distributions.Beta(shapes[:, 0], shapes[:, 1])
    u, active = extra.unbind(1)
    lp = gate.gather(1, action[:, None]).squeeze(1)
    entropy = -(gate.exp()*gate).sum(1)
    return (lp + active*action*beta.log_prob(u),
            (entropy + gate[:, 1].exp()*active*beta.entropy()).mean())
