"""Frozen prediction interface: no targets or future-validity fields accepted."""
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .plan6_features import schema, sequence_schema
from .plan6_population import PreparedTraining
from .plan6_preprocessing import RobustInputs, TargetScale
from .plan6_registry import NEURAL
from .plan6_neural import build, direction_outputs, ordered_quantiles
from .plan6_trees import predict_branch
from .plan6_storage import verify_partition, digest


def restore_preprocessing(record):
    def restore(cls, value):
        return None if value is None else cls(**{key: np.asarray(item) for key, item in value.items()})
    p = PreparedTraining(record["family"], record["symbol"], record["pack"], record["mode"],
                         record["horizon_index"], restore(RobustInputs, record["input_scaling"]),
                         restore(RobustInputs, record["sequence_scaling"]),
                         restore(TargetScale, record["target_scaling"]), {}, record)
    if record["table_columns"] != schema(p.symbol, p.pack):
        raise ValueError("frozen table column order mismatch")
    if p.uses_sequence and record["sequence_columns"] != sequence_schema(p.symbol):
        raise ValueError("frozen sequence column order mismatch")
    return p


def predict_transformed(models, family, mode, x, sequence, target, present=None, device="cpu"):
    if family in NEURAL:
        models.eval()
        with torch.no_grad():
            raw = models(torch.as_tensor(x, device=device),
                         None if sequence is None else torch.as_tensor(sequence, device=device))
            if mode == "T3":
                mean, probability, amplitude = direction_outputs(raw, torch.as_tensor(present, device=device))
                return {"mean_ticks": mean.cpu().numpy()[:, None]*target.std,
                        "probabilities": probability.cpu().numpy(),
                        "amplitude_ticks": amplitude.cpu().numpy()*target.std}
            if mode == "T4":
                q = target.inverse(ordered_quantiles(raw).cpu().numpy())
                return {"raw_quantile_ticks": q, "quantile_ticks": q.copy()}
            return {"mean_ticks": target.inverse(raw.cpu().numpy())}
    if family == "ridge":
        return {"mean_ticks": target.inverse(models["regression"].predict(x)[:, None])}
    if mode == "T3":
        classes = models["present_classes"]
        probability = np.zeros((len(x), 3))
        probability[:, classes] = (predict_branch(models["classifier"], family, x, True)
                                    if "classifier" in models else np.ones((len(x), 1)))
        amplitude = np.column_stack([np.maximum(0, predict_branch(models[name], family, x))
                                     if name in models else np.zeros(len(x)) for name in ("up", "down")])*target.std[0]
        mean = probability[:, 2]*amplitude[:, 0]-probability[:, 0]*amplitude[:, 1]
        return {"mean_ticks": mean[:, None], "probabilities": probability, "amplitude_ticks": amplitude}
    if mode == "T4":
        if "leaf_distribution" in models:
            q = models["leaf_distribution"].predict(models["regression"], x)
        else:
            q = np.column_stack([predict_branch(models[str(tau)], family, x) for tau in (.1, .5, .9)])
        q = target.inverse(q)
        return {"raw_quantile_ticks": q, "quantile_ticks": np.sort(q, axis=1)}
    mean = predict_branch(models["regression"], family, x)
    if mean.ndim == 1:
        mean = mean[:, None]
    return {"mean_ticks": target.inverse(mean)}


class FrozenModel:
    def __init__(self, folder, device="cpu", identity=None):
        self.folder = Path(folder)
        self.manifest = verify_partition(self.folder, identity)
        artifact = self.folder/self.manifest["attempt"]
        self.preprocessing = restore_preprocessing(json.loads((artifact/"preprocessing.json").read_text()))
        self.metadata = json.loads((artifact/"model_contract.json").read_text())
        self.device = device
        if self.preprocessing.family in NEURAL:
            loaded = torch.load(artifact/"model.pt", map_location="cpu", weights_only=True)
            self.model = build(loaded["family"], loaded["d"], loaded["c"], loaded["o"], loaded["config"]).to(device)
            self.model.load_state_dict(loaded["state_dict"])
            self.model.eval()
        else:
            self.model = joblib.load(artifact/"models.joblib")

    def predict(self, inputs, schema_hash):
        allowed = {"x", "observed", "sequence", "sequence_observed"}
        if set(inputs)-allowed or not {"x", "observed"}.issubset(inputs):
            raise ValueError("prediction accepts only causal feature arrays and observation flags")
        p = self.preprocessing
        if schema_hash != p.provenance["schema_hash"]:
            raise ValueError("prediction feature schema mismatch")
        if not len(inputs["x"]):
            raise ValueError("empty prediction batch must be skipped by caller")
        x, sequence = p.inputs(inputs)
        if not np.isfinite(x).all() or (sequence is not None and not np.isfinite(sequence).all()):
            raise ValueError("nonfinite inference inputs")
        result = predict_transformed(self.model, p.family, p.mode, x, sequence, p.target_scaler,
                                     self.metadata.get("present_classes"), self.device)
        if any(not np.isfinite(value).all() for value in result.values()):
            raise ValueError("nonfinite prediction")
        return result


class FrozenGroup:
    def __init__(self, folder, device="cpu", identity=None):
        self.folder = Path(folder)
        self.manifest = verify_partition(self.folder, identity)
        record = json.loads((self.folder/self.manifest["attempt"]/"members.json").read_text())
        self.task = record["task"]
        expected = ["joint"] if self.task["mode"] in ("T0-J", "T2") else [f"h{h}" for h in range(6)]
        if list(record["members"]) != expected:
            raise ValueError("incomplete horizon group")
        self.models = []
        for name, item in record["members"].items():
            path = self.folder/name
            if digest(path/"complete.json") != item["manifest_sha256"]:
                raise ValueError("member model fingerprint mismatch")
            self.models.append(FrozenModel(path, device=device))
        self.uses_sequence = self.models[0].preprocessing.uses_sequence

    def predict(self, inputs, schema_hash):
        parts = [model.predict(inputs, schema_hash) for model in self.models]
        if len(parts) == 1:
            result = parts[0]
        else:
            result = {key: np.concatenate([part[key] for part in parts], axis=1) if key == "mean_ticks"
                      else np.stack([part[key] for part in parts], axis=1) for key in parts[0]}
        first = result.get("mean_ticks", result.get("quantile_ticks"))
        if first.shape[1] != 6:
            raise ValueError("prediction group must expose six horizons")
        return result
