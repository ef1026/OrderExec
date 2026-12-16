"""Weighted full-training objectives with additive, unbiased minibatch estimates.

Pass the effective batch size, not the microbatch size, when accumulating.
Validation uses its own full-set denominators and sample count.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .plan6_neural import ordered_quantiles, direction_outputs


@dataclass
class Objective:
    mode: str
    count: int
    denominator: torch.Tensor
    present: torch.Tensor | None = None

    @classmethod
    def fit(cls, mode, y, valid, weight):
        if y.ndim != 2 or valid.shape != y.shape or weight.shape != (len(y),):
            raise ValueError("objective array shape")
        if not len(y) or not torch.isfinite(y[valid]).all() or not (weight > 0).all():
            raise ValueError("empty or invalid objective population")
        den = (valid*weight[:, None]).sum(0)
        if (den <= 0).any():
            raise ValueError("a horizon has no training labels")
        if mode == "T3":
            if y.shape[1] != 1 or not valid.all():
                raise ValueError("T3 requires one fully observed horizon")
            classes = torch.sign(y[:, 0]).long()+1
            class_den = torch.stack([weight[classes == k].sum() for k in range(3)])
            return cls(mode, len(y), torch.cat([weight.sum()[None], class_den[[2, 0]]]), class_den > 0)
        return cls(mode, len(y), den)

    def to(self, device):
        return Objective(self.mode, self.count, self.denominator.to(device),
                         None if self.present is None else self.present.to(device))

    def loss(self, raw, y, valid, weight, effective_batch_size=None, present=None):
        batch = len(y) if effective_batch_size is None else effective_batch_size
        factor = self.count/batch
        safe_y = torch.where(valid, y, torch.zeros_like(y))
        if self.mode == "T3":
            active = self.present if present is None else present
            _, probability, amplitude = direction_outputs(raw, active)
            classes = torch.sign(safe_y[:, 0]).long()+1
            # Exact missing-class probabilities stay zero in outputs; logarithms alone
            # are protected, including validation classes absent from training.
            ce = -probability.gather(1, classes[:, None]).squeeze(1).clamp_min(1e-15).log()
            total = (ce*weight).sum()/self.denominator[0]
            for j, k in enumerate((2, 0)):
                selected = classes == k
                if self.denominator[j+1] > 0:
                    error = (amplitude[:, j]-safe_y[:, 0].abs()).square()
                    total = total+(torch.where(selected, error, 0)*weight).sum()/self.denominator[j+1]
            return factor*total
        if self.mode == "T4":
            q = ordered_quantiles(raw)
            e = safe_y-q
            tau = raw.new_tensor([.1, .5, .9])
            errors = torch.maximum(tau*e, (tau-1)*e).mean(dim=1, keepdim=True)
        else:
            errors = (raw-safe_y).square()
        errors = torch.where(valid, errors, torch.zeros_like(errors))
        return factor*((errors*weight[:, None]).sum(0)/self.denominator).mean()
