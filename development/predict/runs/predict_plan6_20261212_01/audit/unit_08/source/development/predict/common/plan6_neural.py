"""Plan6 neural factory and explicit optimizer parameter groups."""
import random
import numpy as np
import torch
from torch import nn

from ..method.mlp.plan6_model import MLP
from ..method.residual_mlp.plan6_model import ResidualMLP
from ..method.tcn.plan6_model import TCN
from ..method.gru.plan6_model import GRU
from ..method.lstm.plan6_model import LSTM
from ..method.transformer.plan6_model import Transformer


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def build(family, d, c, o, config):
    cls = {"mlp": MLP, "residual_mlp": ResidualMLP, "tcn": TCN,
           "gru": GRU, "lstm": LSTM, "transformer": Transformer}[family]
    return cls(d, o, config) if family in ("mlp", "residual_mlp") else cls(d, c, o, config)


def optimizer(model, config):
    norm_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    decay, exempt, names = [], [], {"decay": [], "exempt": []}
    for name, parameter in model.named_parameters():
        no_decay = id(parameter) in norm_ids or "bias" in name.rsplit(".", 1)[-1]
        (exempt if no_decay else decay).append(parameter)
        names["exempt" if no_decay else "decay"].append(name)
        if not no_decay and parameter.ndim < 2:
            raise ValueError(f"unregistered vector weight decay: {name}")
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-3 if config == "D" else 1e-4},
                            {"params": exempt, "weight_decay": 0.}],
                            lr=.001, betas=(.9, .999), eps=1e-8, foreach=False, fused=False)
    return opt, names


def ordered_quantiles(raw):
    a, b, c = raw.unbind(dim=-1)
    return torch.stack([b-nn.functional.softplus(a), b, b+nn.functional.softplus(c)], dim=-1)


def direction_outputs(raw, present):
    logits = raw[:, :3].masked_fill(~present[None, :], -torch.inf)
    probabilities = logits.softmax(dim=-1)
    amplitudes = nn.functional.softplus(raw[:, 3:])
    # amplitudes order is up, down; absent directions have exactly zero amplitude.
    amplitudes = amplitudes*present[[2, 0]][None, :]
    mean = probabilities[:, 2]*amplitudes[:, 0]-probabilities[:, 0]*amplitudes[:, 1]
    return mean, probabilities, amplitudes
