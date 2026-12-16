import math
import torch
from torch import nn
from torch.nn import functional as F


class EncoderBlock(nn.Module):
    def __init__(self, width, heads, p):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=p, batch_first=True, bias=True)
        self.attention_dropout = nn.Dropout(p)
        self.ff1, self.ff2 = nn.Linear(width, 4*width), nn.Linear(4*width, width)
        self.ff_activation_dropout, self.ff_output_dropout = nn.Dropout(p), nn.Dropout(p)

    def forward(self, x, valid):
        n, length, _ = x.shape
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        allowed = causal[None] & valid[:, None, :]
        # An invalid query may attend to itself only to avoid an all-masked softmax;
        # it is zeroed below and is never a key for a valid query in any layer.
        allowed |= (~valid)[:, :, None] & torch.eye(length, dtype=torch.bool, device=x.device)[None]
        mask = (~allowed).repeat_interleave(self.heads, dim=0)
        z = self.norm1(x)
        attended = self.attention(z, z, z, attn_mask=mask, need_weights=False)[0]
        u = x+self.attention_dropout(attended)
        v = self.ff_activation_dropout(F.gelu(self.ff1(self.norm2(u))))
        return (u+self.ff_output_dropout(self.ff2(v))).masked_fill(~valid[:, :, None], 0)


class Transformer(nn.Module):
    def __init__(self, d, c, o, config):
        super().__init__()
        width, heads, count = {"A": (32, 4, 2), "B": (16, 2, 1),
                                "C": (64, 4, 2), "D": (32, 4, 2)}[config]
        p = .2 if config == "D" else .1
        self.projection = nn.Linear(c, width)
        positions = torch.arange(61, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, width, 2, dtype=torch.float32)*(-math.log(10000.)/width))
        encoding = torch.zeros(61, width)
        encoding[:, 0::2], encoding[:, 1::2] = torch.sin(positions*frequencies), torch.cos(positions*frequencies)
        self.register_buffer("positions", encoding)
        self.blocks = nn.ModuleList([EncoderBlock(width, heads, p) for _ in range(count)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width+d, 32), nn.GELU(), nn.Dropout(p), nn.Linear(32, o))

    def encode(self, sequence):
        valid = sequence[:, :, 10] > .5
        x = self.projection(sequence)+self.positions[:sequence.shape[1]]
        for block in self.blocks:
            x = block(x, valid)
        return self.norm(x).masked_fill(~valid[:, :, None], 0)

    def forward(self, table, sequence):
        return self.head(torch.cat([self.encode(sequence)[:, -1], table], dim=1))
