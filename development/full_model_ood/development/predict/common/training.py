"""Registration, immutable model artifacts, inference and model-selection gate."""
from pathlib import Path
import shutil
import joblib
import numpy as np
from .artifacts import shared, read_json, write_json, sha, config_fingerprint, stage_guard
from .features import GROUPS, LAMBDAS, DIMS, canonical, config_name, column_weights, feature_columns
from .market import HORIZONS
from .dataset import raw_configs
from .preprocessing import target_stats, transform_dir


def registrations():
    return [{"symbol": symbol, "method": method, "group": group, "decay": decay,
             "canonical_decay": canonical(group, decay), "seed": seed,
             "config": config_name(group, decay), "canonical_config": config_name(group, canonical(group, decay)),
             "is_alias": decay != canonical(group, decay)}
            for symbol, groups in GROUPS.items() for method in ("ridge", "mlp") for group in groups
            for decay in LAMBDAS for seed in ((0,) if method=="ridge" else (0, 1, 2))]


def model_dir(root, run_id, symbol, method, group, decay, seed=0):
    suffix = run_id if method == "ridge" else f"{run_id}_seed{seed}"
    return Path(root)/"development/predict/runs"/method/config_name(group, canonical(group, decay))/symbol/suffix


def unique_models():
    return [r for r in registrations() if not r["is_alias"]]


def train_model(root, run_id, symbol, method, group, decay, seed=0, device="cpu", max_epochs=50):
    folder = model_dir(root, run_id, symbol, method, group, decay, seed)
    folder.mkdir(parents=True, exist_ok=False)
    source = transform_dir(root, run_id, symbol, group, decay)
    shutil.copy2(source/"quantile.joblib", folder/"quantile.joblib")
    shutil.copy2(source/"metadata.json", folder/"preprocessing.json")
    shutil.copy2(shared(root, run_id)/"preprocessing"/symbol/"target_scaling.json", folder/"target_scaling.json")
    if method == "ridge":
        from method.ridge.model import fit
    else:
        from method.mlp.model import fit
    metadata = {"symbol": symbol, "method": method, "group": group, "decay": decay, "seed": seed,
                "horizons_seconds": list(HORIZONS[symbol]), "columns": feature_columns(group),
                "input_dim": DIMS[group], "output_dim": 6, "column_weights": column_weights(group, decay).tolist(),
                "config_fingerprint": config_fingerprint(root, run_id), "run_id": run_id}
    write_json(folder/"parameters.json", metadata)
    result = fit(root, run_id, symbol, group, decay, folder, seed=seed, device=device, max_epochs=max_epochs)
    write_json(folder/"complete.json", {**metadata, **result,
               "files_sha256": {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
    return {"folder": str(folder), **result}


def train_predictors(root, run_id, methods, scheduler):
    out = stage_guard(root, run_id)
    assert read_json(out/"datasets_complete.json")["config_fingerprint"] == config_fingerprint(root, run_id)
    write_json(out/"experiment_registry.json", registrations())
    tasks = []
    for symbol in GROUPS:
        target_stats(root, run_id, symbol)
        for group, decay in raw_configs(symbol):
            tasks.append({"kind": "prepare_input", "symbol": symbol, "group": group, "decay": decay})
    scheduler(tasks)
    tasks = [{"kind": "train_model", **{k: r[k] for k in ("symbol", "method", "group", "seed")},
              "decay": r["canonical_decay"]} for r in unique_models() if r["method"] in methods]
    scheduler(tasks)
    write_json(out/"training_complete.json", {"config_fingerprint": config_fingerprint(root, run_id),
               "methods": methods, "unique_models": len(tasks), "registered_runs": len(registrations())})


class Predictor:
    """Online-compatible interface: raw features only; never accepts labels or their masks."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.metadata = read_json(self.folder/"complete.json")
        for name, expected in self.metadata["files_sha256"].items():
            assert sha(self.folder/name) == expected, f"model artifact changed: {name}"
        self.qt = joblib.load(self.folder/"quantile.joblib")
        self.weights = np.asarray(self.metadata["column_weights"])
        scaling = read_json(self.folder/"target_scaling.json")
        self.mean, self.scale = np.asarray(scaling["mean"]), np.asarray(scaling["scale"])
        if self.metadata["method"] == "ridge":
            self.model = joblib.load(self.folder/"model.joblib")
        else:
            import torch
            from method.mlp.model import network
            torch.set_num_threads(1)
            self.model = network(self.metadata["input_dim"])
            self.model.load_state_dict(torch.load(self.folder/"model.pt", map_location="cpu", weights_only=True)["state_dict"])
            self.model.eval()

    def predict_transformed(self, x):
        if self.metadata["method"] == "ridge":
            z = self.model.predict(x*self.weights)
        else:
            import torch
            with torch.no_grad():
                z = self.model(torch.from_numpy(np.asarray(x*self.weights, dtype=np.float32))).numpy().astype(np.float64)
        return z*self.scale+self.mean

    def predict(self, raw_features):
        if raw_features.shape[1] != self.metadata["input_dim"]:
            raise ValueError("feature dimension mismatch")
        return self.predict_transformed(self.qt.transform(raw_features))


def freeze_models(root, run_id):
    out = stage_guard(root, run_id)
    validation = read_json(out/"prediction_model_validation_complete.json")
    assert validation["config_fingerprint"] == config_fingerprint(root, run_id)
    models = []
    for r in unique_models():
        folder = model_dir(root, run_id, r["symbol"], r["method"], r["group"], r["decay"], r["seed"])
        predictor = Predictor(folder)
        assert predictor.metadata["config_fingerprint"] == config_fingerprint(root, run_id)
        assert (folder/"calibration_edges.json").exists()
        models.append({"path": str(folder.relative_to(Path(root))), "complete_sha256": sha(folder/"complete.json"),
                       "calibration_edges_sha256": sha(folder/"calibration_edges.json")})
    write_json(out/"models_frozen.json", {"models": models, "config_fingerprint": config_fingerprint(root, run_id),
               "validation_manifest_sha256": sha(out/"prediction_model_validation_complete.json"),
               "code_sha256": {str(p.relative_to(Path(root))): sha(p) for p in (Path(root)/"development/predict").rglob("*.py")}})
