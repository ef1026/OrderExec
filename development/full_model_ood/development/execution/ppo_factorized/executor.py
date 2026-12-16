"""PPO-03. Bernoulli gate and conditional positive quantity."""
import torch
from development.execution.common.ppo9_policy import Quantity, forward, softmax


class Executor(Quantity):
    def distribution(self, x, valid, detail):
        logits, value = forward(self.artifact, x)
        gate = softmax(logits[:2])
        conditional = softmax(logits[2:], valid[1:])
        if self.trace:
            detail.update(trade_probability=float(gate[1]), positive_probabilities=conditional.tolist())
        probs = logits[1:]
        probs[0], probs[1:] = gate[0], gate[1]*conditional
        return probs, value


def likelihood(logits, valid, action, extra):
    gate = logits[:, :2].log_softmax(1)
    positive = logits[:, 2:].masked_fill(~valid[:, 1:], -torch.inf).log_softmax(1)
    joint = torch.cat([gate[:, :1], gate[:, 1:] + positive], 1)
    lp = joint.gather(1, action[:, None]).squeeze(1)
    entropy = -(joint.exp() * joint.masked_fill(~valid, 0.)).sum(1).mean()
    return lp, entropy
