"""PPO-09. Causal GRU, reset per parent, trained on padded complete sequences."""
import numpy as np
import torch
from torch import nn

from development.execution.common.ppo9_policy import Quantity, heads, softmax


def network(width, actions):
    net = nn.Module()
    net.projection = nn.Linear(width, 32)
    net.memory = nn.GRU(32, 64, batch_first=True)
    net.actor = nn.Linear(64, actions)
    net.critic = nn.Linear(64, 1)
    return net


class Executor(Quantity):
    def reset(self, order):
        super().reset(order)
        self.hidden = np.zeros(64, np.float32)

    def distribution(self, x, valid, detail):
        m = self.artifact
        embed = np.tanh(m["projection.weight"] @ x + m["projection.bias"])
        wx = m["memory.weight_ih_l0"] @ embed + m["memory.bias_ih_l0"]
        wh = m["memory.weight_hh_l0"] @ self.hidden + m["memory.bias_hh_l0"]
        gates = 1. / (1. + np.exp(-np.clip(wx[:128] + wh[:128], -80., 80.)))
        proposal = np.tanh(wx[128:] + gates[:64]*wh[128:])
        self.hidden = proposal + gates[64:]*(self.hidden - proposal)
        logits, value = heads(m, self.hidden)
        return softmax(logits, valid), value


def sequences(net, x, lengths, shuffle):
    """Shuffle parents, never time. Exclude all padding from both losses."""
    groups = torch.arange(len(x)).split(lengths)
    for batch in torch.randperm(len(groups), generator=shuffle).split(256):
        indices = nn.utils.rnn.pad_sequence([groups[i] for i in batch], batch_first=True,
                                           padding_value=-1)
        mask = indices >= 0
        h, _ = net.memory(net.projection(x[indices.clamp_min(0)]).tanh())
        yield indices[mask], h[mask]
