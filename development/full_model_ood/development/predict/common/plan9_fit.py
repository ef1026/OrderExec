"""Use Plan6's inner fit exactly once per fold; the validation quarter is never refit."""
from pathlib import Path

import joblib
import numpy as np
import torch

from .market import HORIZONS
from .p0 import digest
from .plan6_features import schema
from .plan6_fit_neural import ArrayPopulation, fit_neural
from .plan6_model_io import predict_transformed, restore_preprocessing
from .plan6_neural import build
from .plan6_population import PreparedTraining, selected_rows, target_columns
from .plan6_preprocessing import RobustInputs, TargetScale, binary_columns
from .plan6_registry import NEURAL, SEQUENCE, dimensions
from .plan6_sampling import history_policy, normalize_weights
from .plan6_train import fit_tree_models
from .plan9_data import BATCH, array_sha, fingerprint, open_data, read, save
from ..method.ridge.plan6_model import fit_branch as fit_ridge


class Validation:
    """Float64 table batches for the Plan6 Ridge and tree trainers."""
    def __init__(self, arrays):
        self.x, self.y = arrays["x"], arrays["y"]

    def batches(self, size):
        for i in range(0, len(self.x), size):
            yield dict(x=self.x[i:i+size], y=self.y[i:i+size])


def _arrays(p, data, rows, weights):
    n = len(rows)
    if not n:
        raise ValueError("no valid labels for selected estimator")
    x = np.empty((n, data["x"].shape[1]), np.float32 if p.family in NEURAL else float)
    seq = np.empty((n, 61, 12), np.float32) if p.uses_sequence else None
    # Limit temporary float64 sequence copies during scaling.
    names = ["x", "observed"] + (["sequence", "sequence_observed"] if p.uses_sequence else [])
    for i in range(0, n, 4096):
        sl = slice(i, i+4096)
        x[sl], s = p.inputs({k: data[k][rows[sl]] for k in names})
        if seq is not None:
            seq[sl] = s
    y, valid = target_columns(data, p.horizon)
    y, valid = y[rows], valid[rows]
    return dict(x=x, sequence=seq, y=p.target_scaler.transform(y, valid, p.mode == "T3"),
                valid=valid, weight=weights)


def _prepare(task, h, info, train, valid, weight):
    family, mode, sym = task["family"], task["mode"], task["symbol"]
    rows = np.flatnonzero(selected_rows(train["valid_mask"], mode, h))
    y, mask = target_columns(train, h)
    target = TargetScale.fit(y[rows], mask[rows])
    scaler = seq_scaler = None
    if family in NEURAL or family == "ridge":
        scaler = RobustInputs.fit(train["x"][rows], train["observed"][rows],
                                  binary_columns(schema(sym, "P2")))
    if family in SEQUENCE:
        seq_scaler = RobustInputs(**{k: np.asarray(v) for k, v in info["sequence_scalers"][h].items()})
    p = PreparedTraining(family, sym, "P2", mode, h, scaler, seq_scaler, target, {},
                         dict(fit_rows=len(rows), window=task["window"], fold=task["fold"]))
    p.arrays = _arrays(p, train, rows, normalize_weights(weight[rows]))
    vrows = np.flatnonzero(selected_rows(valid["valid_mask"], mode, h))
    va = _arrays(p, valid, vrows, np.ones(len(vrows)))
    return p, ArrayPopulation(**va) if family in NEURAL else Validation(va)


class Member:
    """Small frozen model reader. No task-local training arrays survive reload."""
    def __init__(self, path, device):
        self.device = device
        self.p = restore_preprocessing(read(path/"preprocessing.json"))
        if self.p.family in NEURAL:
            data = torch.load(path/"model.pt", map_location="cpu", weights_only=True)
            self.model = build(self.p.family, data["d"], data["c"], data["o"], "A").to(device)
            self.model.load_state_dict(data["state_dict"])
            self.model.eval()
        else:
            self.model = joblib.load(path/"models.joblib")

    def predict(self, inputs):
        if set(inputs)-{"x", "observed", "sequence", "sequence_observed"}:
            raise ValueError("predictor accepts causal feature arrays only")
        x, seq = self.p.inputs(inputs)
        return _predict(self.model, self.p, x, seq, self.device)


def _predict(model, p, x, seq, device):
    value = predict_transformed(model, p.family, p.mode, x, seq, p.target_scaler, device=device)["mean_ticks"]
    if not np.isfinite(value).all():
        raise ValueError("non-finite prediction")
    return value


def _member(task, h, folder, device, smoke, info, train, valid, weight):
    p, validation = _prepare(task, h, info, train, valid, weight)
    family, mode = p.family, p.mode
    folder.mkdir()
    save(folder/"preprocessing.json", p.record())
    if family in NEURAL:
        d, c, o = dimensions(p.symbol, "P2"), 12, 6 if h is None else 1
        model, history = fit_neural(family, "A", task["seed"], mode, p.population(), validation,
                                     d, c, o, device=device, epochs=2 if smoke else 50)
        choice = dict(epochs=history["best_epoch"])
        weights = folder/"model.pt"
        torch.save(dict(d=d, c=c, o=o, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}),
                   weights)
    else:
        if family == "ridge":
            model, history = fit_ridge(p.arrays["x"], p.arrays["y"], p.arrays["weight"], validation,
                                       p.target_scaler.std[0], p.target_scaler.std[0])
            choice, model = history["selection"], dict(regression=model)
        else:
            model, history, choice = fit_tree_models(task, p, validation, smoke=smoke)
        weights = folder/"models.joblib"
        joblib.dump(model, weights, compress=3)
    del validation
    save(folder/"history.json", history)
    save(folder/"selection.json", choice)
    seq = p.arrays["sequence"]
    probe = _predict(model, p, p.arrays["x"][:128], None if seq is None else seq[:128], device)
    del model, p
    member = Member(folder, device)
    rows = np.flatnonzero(selected_rows(train["valid_mask"], mode, h))[:128]
    names = ["x", "observed"] + (["sequence", "sequence_observed"] if member.p.uses_sequence else [])
    np.testing.assert_array_equal(probe, member.predict({k: train[k][rows] for k in names}))
    # P5 compares all candidates on the same valid timestamps, including T0-J.
    # Do not narrow this scoring population to the objective's training mask.
    y, mask = target_columns(valid, h)
    sse = np.zeros(y.shape[1])
    import hashlib
    stream = hashlib.sha256()
    for i in range(0, len(y), BATCH):
        sl = slice(i, i+BATCH)
        prediction = member.predict({k: valid[k][sl] for k in names})
        stream.update(np.ascontiguousarray(prediction).view(np.uint8))
        sse += np.where(mask[sl], (prediction-y[sl])**2, 0.).sum(0)
    counts = mask.sum(0)
    return dict(selection=choice, weights_sha256=digest(weights), preprocessing_sha256=digest(folder/"preprocessing.json"),
                state_sha256=history.get("state_sha256"), validation_sha256=stream.hexdigest(),
                valid=counts.tolist(), mse_ticks=(sse/counts).tolist(), reload_exact=True)


def fit(task, train_days, valid_days, folder, device, smoke, shared):
    device = str(device)
    if device.startswith("cuda") and task["family"] not in NEURAL:
        raise ValueError("tree and Ridge training require the CPU")
    info, train, valid = open_data(shared, task, train_days, valid_days, smoke)
    _, weight = history_policy(train_days, np.asarray(train_days)[train["day_index"]],
                               task["window"], minimum_days=1 if smoke else 126)
    folder.mkdir(parents=True, exist_ok=True)
    groups = [None] if task["mode"] in ("T2", "T0-J") else range(6)
    members = {}
    for h in groups:
        key = "joint" if h is None else f"h{h}"
        members[key] = _member(task, h, folder/key, device, smoke, info, train, valid, weight)
    scores = sum((m["mse_ticks"] for m in members.values()), [])
    result = dict(task=task, device=device, smoke=smoke, input_sha256=fingerprint(info),
                  train_days=train_days, valid_days=valid_days, tolerance_ns=info["tolerance_ns"],
                  train_end_ns=max(info["train"]["last_ts"], info["train"]["last_match"]),
                  information_cutoff_ns=max(info["valid"]["last_ts"], info["valid"]["last_match"]),
                  horizons=list(HORIZONS[task["symbol"]]), valid=info["valid"]["valid"],
                  validation_keys=fingerprint([array_sha(valid["ts"]), array_sha(valid["valid_mask"])]),
                  members=members, mse_ticks=scores, reload_exact=True)
    save(folder/"fit.json", result)
    return result
