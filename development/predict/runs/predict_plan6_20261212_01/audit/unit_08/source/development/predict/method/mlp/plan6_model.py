"""Plan6 MLP; the historical model.py remains unchanged."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, d, o, config):
        super().__init__()
        widths = {"A": (64, 32), "B": (32, 16), "C": (128, 64), "D": (64, 32)}[config]
        layers = []
        for width in widths:
            layers.extend([nn.Linear(d, width), nn.ReLU()])
            if config == "D":
                layers.append(nn.Dropout(.2))
            d = width
        self.network = nn.Sequential(*layers, nn.Linear(d, o))

    def forward(self, table, sequence=None):
        return self.network(table)
