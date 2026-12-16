from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                    nn.GELU(), nn.Linear(2*width, width), nn.Dropout(dropout))

    def forward(self, x):
        return x+self.branch(x)


class ResidualMLP(nn.Module):
    def __init__(self, d, o, config):
        super().__init__()
        width, count, dropout = {"A": (64, 2, .1), "B": (32, 2, .1),
                                 "C": (128, 3, .1), "D": (64, 2, .2)}[config]
        self.network = nn.Sequential(nn.Linear(d, width),
            *[ResidualBlock(width, dropout) for _ in range(count)], nn.LayerNorm(width), nn.Linear(width, o))

    def forward(self, table, sequence=None):
        return self.network(table)
