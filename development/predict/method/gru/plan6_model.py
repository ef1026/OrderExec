import torch
from torch import nn


class GRU(nn.Module):
    recurrent_class = nn.GRU

    def __init__(self, d, c, o, config):
        super().__init__()
        width = {"A": 32, "B": 16, "C": 64, "D": 32}[config]
        self.recurrent = self.recurrent_class(c, width, num_layers=2 if config == "C" else 1,
            batch_first=True, bidirectional=False, dropout=.1 if config == "C" else 0, bias=True)
        self.head = nn.Sequential(nn.Linear(width+d, 32), nn.GELU(),
                                 nn.Dropout(.2 if config == "D" else .1), nn.Linear(32, o))

    def encode(self, sequence):
        # Omitted initial state means fresh zeros for each independent sample.
        return self.recurrent(sequence)[0]

    def forward(self, table, sequence):
        return self.head(torch.cat([self.encode(sequence)[:, -1], table], dim=1))
