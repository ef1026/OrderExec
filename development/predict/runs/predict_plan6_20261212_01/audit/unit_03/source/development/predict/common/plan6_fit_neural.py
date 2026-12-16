"""Deterministic neural fit, true effective batches, inner stopping and fixed refit."""
import hashlib
import time

import numpy as np
import torch

from .plan6_neural import build, optimizer, seed_everything
from .plan6_losses import Objective


class ArrayPopulation:
    """Prepared training arrays; validation may instead provide a streaming object.

    Streaming objects expose size, objective(mode), and batches(batch_size).
    Training arrays are CPU resident; only one microbatch moves to the GPU.
    """
    def __init__(self, x, y, valid, weight, sequence=None):
        self.x = np.asarray(x, np.float32)
        self.y = np.asarray(y, np.float32)
        self.valid = np.asarray(valid, bool)
        self.weight = np.asarray(weight, np.float32)
        self.sequence = None if sequence is None else np.asarray(sequence, np.float32)
        self.size = len(x)
        if self.y.shape != self.valid.shape or any(len(a) != self.size for a in (y, valid, weight)):
            raise ValueError("population shape mismatch")

    def objective(self, mode):
        return Objective.fit(mode, torch.from_numpy(self.y), torch.from_numpy(self.valid), torch.from_numpy(self.weight))

    def batches(self, batch_size, order=None):
        order = np.arange(self.size) if order is None else order
        for start in range(0, self.size, batch_size):
            ix = order[start:start+batch_size]
            yield {"x": self.x[ix], "y": self.y[ix], "valid": self.valid[ix], "weight": self.weight[ix],
                   "sequence": None if self.sequence is None else self.sequence[ix]}


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def on_device(batch, device, start=0, end=None):
    return {name: None if value is None else torch.as_tensor(value[start:end], device=device)
            for name, value in batch.items()}


def clip_gradients(model):
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    # Squaring finite float32 gradients can overflow float32 during L2 reduction.
    # Accumulate the norm in float64; model, optimizer, gradients remain float32.
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.double()) for g in gradients]))
    if not torch.isfinite(norm):
        raise ValueError("nonfinite neural gradient")
    coefficient = (1./(norm+1e-6)).clamp(max=1.)
    for gradient in gradients:
        gradient.mul_(coefficient.to(dtype=gradient.dtype))
    return norm.item()


def validation_loss(model, population, mode, train_objective, device, batch_size):
    objective = population.objective(mode).to(device)
    total = 0.
    model.eval()
    with torch.no_grad():
        for batch in population.batches(batch_size):
            b = on_device(batch, device)
            raw = model(b["x"], b["sequence"])
            loss = objective.loss(raw, b["y"], b["valid"], b["weight"],
                                  effective_batch_size=objective.count, present=train_objective.present)
            total += float(loss.item())
    if not np.isfinite(total):
        raise ValueError("nonfinite validation loss")
    return total


def fit_neural(family, config, seed, mode, train, validation, d, c, o, device="cpu",
               epochs=50, early_stopping=True, microbatch_size=None):
    if not 1 <= epochs <= 50 or (early_stopping and validation is None):
        raise ValueError("invalid neural fit schedule")
    seed_everything(seed)
    model = build(family, d, c, o, config).to(device)
    initial_hash = state_hash(model)
    opt, groups = optimizer(model, config)
    objective = train.objective(mode).to(device)
    effective = 256 if family in ("tcn", "gru", "lstm", "transformer") else 1024
    micro = effective if microbatch_size is None else microbatch_size
    if not 1 <= micro <= effective:
        raise ValueError("microbatch exceeds registered effective batch")
    rng = np.random.default_rng(seed)
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        model.train()
        estimated_training_loss = 0.
        for batch in train.batches(effective, rng.permutation(train.size)):
            actual_batch = len(batch["x"])
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.
            for start in range(0, actual_batch, micro):
                b = on_device(batch, device, start, start+micro)
                raw = model(b["x"], b["sequence"])
                loss = objective.loss(raw, b["y"], b["valid"], b["weight"], effective_batch_size=actual_batch)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite neural training loss")
                loss.backward()
                batch_loss += loss.item()
            clip_gradients(model)
            opt.step()
            estimated_training_loss += batch_loss*actual_batch/train.size
        score = validation_loss(model, validation, mode, objective, device, micro) if early_stopping else None
        history.append({"epoch": epoch, "training_online_loss": estimated_training_loss,
                        "validation_loss": score, "seconds": time.monotonic()-started})
        if early_stopping:
            if best_epoch == 0 or (score < best_loss and best_loss-score >= 1e-5):
                best_loss, best_epoch, stale = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= 5:
                    break
        else:
            best_epoch = epoch
    if early_stopping:
        model.load_state_dict(best_state)
    model.eval()
    result = {"best_epoch": best_epoch, "best_validation_loss": best_loss if early_stopping else None,
              "epochs_executed": len(history), "early_stopping": early_stopping, "history": history,
              "parameter_count": sum(p.numel() for p in model.parameters()), "architecture": repr(model),
              "decay_groups": groups, "initial_state_sha256": initial_hash, "state_sha256": state_hash(model),
              "optimizer": {k: v for k, v in opt.defaults.items()}, "effective_batch_size": effective,
              "microbatch_size": micro, "device": str(device), "dtype": "float32",
              "gradient_clip_norm": 1., "gradient_norm_accumulation_dtype": "float64",
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else 0,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if str(device).startswith("cuda") else 0}
    return model, result
