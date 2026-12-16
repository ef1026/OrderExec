"""Six-output Ridge selected exclusively on model-validation standardized MSE."""
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from common.preprocessing import training_arrays, CHUNK, scaled_targets
from common.artifacts import write_json


def fit(root, run_id, symbol, group, decay, folder, **unused):
    x, y, mean, scale, weights = training_arrays(root, run_id, symbol, group, decay, "train")
    vx, vy, _, _, _ = training_arrays(root, run_id, symbol, group, decay, "model_validation")
    train_x, train_y = np.asarray(x)*weights, scaled_targets(y, mean, scale)
    alphas = sorted(set([len(y)*rho for rho in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)]+[20.]))
    candidates, best, best_key = [], None, (float("inf"), float("inf"))
    for alpha in alphas:
        model = Ridge(alpha=alpha, fit_intercept=True).fit(train_x, train_y)
        error = 0.
        for start in range(0, len(vy), CHUNK):
            pred = model.predict(vx[start:start+CHUNK]*weights)
            error += np.square(pred-scaled_targets(vy[start:start+CHUNK], mean, scale)).sum()
        loss = float(error/vy.size)
        if not np.isfinite(loss):
            raise ValueError("nonfinite Ridge validation loss")
        candidates.append({"alpha": alpha, "rho_effective": alpha/len(y), "validation_mse": loss})
        if (loss, -alpha) < best_key:
            best, best_key = model, (loss, -alpha)
    joblib.dump(best, folder/"model.joblib")
    write_json(folder/"candidates.json", candidates)
    return {"best_validation_mse": best_key[0], "alpha": float(best.alpha), "train_rows": len(y),
            "model_file": "model.joblib", "device": "cpu", "fit_intercept": True}
