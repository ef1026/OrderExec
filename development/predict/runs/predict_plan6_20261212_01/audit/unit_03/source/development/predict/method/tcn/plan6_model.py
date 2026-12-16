import torch
from torch import nn
from torch.nn import functional as F


class CausalLayer(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.left = 2*dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation, padding=0)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(F.pad(x.transpose(1, 2), (self.left, 0))).transpose(1, 2)
        return self.dropout(F.gelu(self.norm(x)))


class CausalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.branch = nn.Sequential(CausalLayer(width, dilation, dropout),
                                    CausalLayer(width, dilation, dropout))

    def forward(self, x):
        return x+self.branch(x)


class TCN(nn.Module):
    def __init__(self, d, c, o, config):
        super().__init__()
        width = {"A": 32, "B": 16, "C": 64, "D": 32}[config]
        p = .2 if config == "D" else .1
        self.projection = nn.Linear(c, width)
        self.blocks = nn.Sequential(*[CausalBlock(width, r, p) for r in (1, 2, 4, 8, 16)])
        self.head = nn.Sequential(nn.Linear(width+d, 32), nn.GELU(), nn.Dropout(p), nn.Linear(32, o))

    def encode(self, sequence):
        return self.blocks(self.projection(sequence))

    def forward(self, table, sequence):
        return self.head(torch.cat([self.encode(sequence)[:, -1], table], dim=1))
