"""Fixed d-64-32-6 MLP, AdamW and strict validation early stopping."""
import os
import random
import time
import numpy as np
import torch
from torch import nn
from common.artifacts import write_json
from common.preprocessing import training_arrays, CHUNK, scaled_targets


def network(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 6))


def fit(root, run_id, symbol, group, decay, folder, seed=0, device="cpu", max_epochs=50):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x, y, mean, scale, weights = training_arrays(root, run_id, symbol, group, decay, "train")
    vx, vy, _, _, _ = training_arrays(root, run_id, symbol, group, decay, "model_validation")
    xt = torch.from_numpy(np.asarray(x*weights, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(scaled_targets(y, mean, scale), dtype=np.float32))
    model = network(x.shape[1]).to(device)
    matrices = [p for p in model.parameters() if p.ndim > 1]
    biases = [p for p in model.parameters() if p.ndim == 1]
    optimizer = torch.optim.AdamW([{"params": matrices, "weight_decay": 1e-4},
                                   {"params": biases, "weight_decay": 0.}], lr=1e-3, betas=(.9, .999), eps=1e-8)
    best, stale, history, best_epoch = float("inf"), 0, [], 0
    for epoch in range(1, max_epochs+1):
        started, total = time.monotonic(), 0.
        model.train()
        permutation = torch.randperm(len(xt))
        for rows in permutation.split(2048):
            xb, yb = xt[rows].to(device), yt[rows].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(xb)-yb)**2)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(rows)
        model.eval()
        error = 0.
        with torch.no_grad():
            for start in range(0, len(vy), CHUNK):
                inputs = torch.from_numpy(np.asarray(vx[start:start+CHUNK]*weights, dtype=np.float32)).to(device)
                pred = model(inputs).cpu().numpy().astype(np.float64)
                error += np.square(pred-scaled_targets(vy[start:start+CHUNK], mean, scale)).sum()
        score = float(error/vy.size)
        if not np.isfinite(score):
            raise ValueError("nonfinite MLP validation loss")
        improved = score < best
        if improved:
            best, best_epoch, stale = score, epoch, 0
            torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "input_dim": x.shape[1], "epoch": epoch, "seed": seed}, folder/"model.pt")
        else:
            stale += 1
        history.append({"epoch": epoch, "train_mse": total/len(xt), "validation_mse": score,
                        "improved": improved, "seconds": time.monotonic()-started})
        write_json(folder/"epochs.json", history)
        print(f"epoch={epoch} train={total/len(xt):.8f} val={score:.8f} best={best_epoch}", flush=True)
        if stale >= 5:
            break
    model.load_state_dict(torch.load(folder/"model.pt", map_location=device, weights_only=True)["state_dict"])
    return {"best_validation_mse": best, "best_epoch": best_epoch, "epochs": len(history),
            "model_file": "model.pt", "train_rows": len(xt), "device": device,
            "deterministic_algorithms": True, "tf32": False, "dtype": "float32", "seed": seed,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0}
