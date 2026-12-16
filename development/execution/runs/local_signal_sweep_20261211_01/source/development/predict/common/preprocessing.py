"""Training-only fitted transforms shared by Ridge and MLP."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import QuantileTransformer
from .artifacts import shared, read_json, write_json, sha, config_fingerprint
from .dataset import load_arrays, raw_configs
from .features import config_name, column_weights, WINDOWS
from .market import HORIZONS

CHUNK = 65536


def transform_dir(root, run_id, symbol, group, decay):
    raw_decay = decay if group == "E1" else 0.
    return shared(root, run_id)/"preprocessing"/symbol/config_name(group, raw_decay)


def target_stats(root, run_id, symbol):
    y = np.load(shared(root, run_id)/"datasets"/symbol/"train/y.npy", mmap_mode="r")
    mean, std = y.mean(axis=0), y.std(axis=0, ddof=0)
    value = {"mean": mean.tolist(), "std": std.tolist(), "scale": np.where(std==0, 1., std).tolist(),
             "constant_targets": (std==0).tolist(), "fit_split": "train", "n": len(y),
             "horizons_seconds": list(HORIZONS[symbol]), "train_y_sha256": sha(shared(root, run_id)/"datasets"/symbol/"train/y.npy")}
    path = shared(root, run_id)/"preprocessing"/symbol/"target_scaling.json"
    if path.exists():
        assert read_json(path) == value, "target scaling changed"
    else:
        write_json(path, value)
    return value


def prepare_input(root, run_id, symbol, group, decay):
    folder = transform_dir(root, run_id, symbol, group, decay)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"quantile.joblib"
    if path.exists():
        raise FileExistsError(path)
    x, _, manifest = load_arrays(root, run_id, symbol, "train", group, decay)
    if len(x) < 256:
        raise ValueError("QuantileTransformer requires at least 256 training samples")
    qt = QuantileTransformer(n_quantiles=256, output_distribution="normal", random_state=0, subsample=10000)
    qt.fit(x)
    joblib.dump(qt, path)
    write_json(folder/"metadata.json", {"fit_split": "train", "fit_rows": len(x),
               "fit_data_manifest": manifest, "config_fingerprint": config_fingerprint(root, run_id),
               "quantile_sha256": sha(path), "windows_seconds": list(WINDOWS),
               "post_transform_weighted_groups": ["E2", "E4", "E6"]})
    for split in ("train", "model_validation"):
        transform_split(root, run_id, symbol, group, decay, split)
    return {"symbol": symbol, "group": group, "decay": decay, "fit_rows": len(x)}


def transform_split(root, run_id, symbol, group, decay, split):
    folder = transform_dir(root, run_id, symbol, group, decay)
    metadata = read_json(folder/"metadata.json")
    assert metadata["config_fingerprint"] == config_fingerprint(root, run_id)
    assert metadata["quantile_sha256"] == sha(folder/"quantile.joblib")
    path = folder/f"{split}.npy"
    if path.exists():
        check = read_json(folder/f"{split}.json")
        assert check["sha256"] == sha(path)
        return
    x, _, manifest = load_arrays(root, run_id, symbol, split, group, decay)
    qt = joblib.load(folder/"quantile.joblib")
    result = np.lib.format.open_memmap(path, mode="w+", shape=x.shape, dtype=np.float64)
    for start in range(0, len(x), CHUNK):
        result[start:start+CHUNK] = qt.transform(x[start:start+CHUNK])
    result.flush()
    write_json(folder/f"{split}.json", {"sha256": sha(path), "data_manifest": manifest,
                                       "quantile_sha256": metadata["quantile_sha256"]})


def training_arrays(root, run_id, symbol, group, decay, split):
    folder = transform_dir(root, run_id, symbol, group, decay)
    x = np.load(folder/f"{split}.npy", mmap_mode="r")
    y = np.load(shared(root, run_id)/"datasets"/symbol/split/"y.npy", mmap_mode="r")
    scaling = read_json(shared(root, run_id)/"preprocessing"/symbol/"target_scaling.json")
    return x, y, np.asarray(scaling["mean"]), np.asarray(scaling["scale"]), column_weights(group, decay)


def scaled_targets(y, mean, scale):
    return (y-mean)/scale
