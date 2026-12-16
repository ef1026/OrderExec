"""Independent-horizon Ridge baseline, with portable alpha/rho identities."""
import numpy as np
from sklearn.linear_model import Ridge


def alpha_candidates(n):
    identities = [{"kind": "fixed", "alpha": 20.}]+[{"kind": "rho", "rho": rho} for rho in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)]
    unique = {}
    for identity in identities:
        alpha = resolve_alpha(identity, n)
        if alpha in unique:
            unique[alpha]["aliases"].append(identity)
        else:
            unique[alpha] = {"alpha": alpha, "identity": identity, "aliases": [identity]}
    return [unique[alpha] for alpha in sorted(unique)]


def resolve_alpha(identity, n):
    if identity["kind"] == "fixed" and identity["alpha"] == 20:
        return 20.
    if identity["kind"] == "rho" and identity["rho"] in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        return n*identity["rho"]
    raise ValueError("unregistered Ridge regularization identity")


def fit_branch(x, y, weight, validation=None, target_std=1., evaluation_std=1., selection=None):
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or len(x) != len(y) or not np.isfinite(y).all():
        raise ValueError("Ridge requires one finite target")
    if selection is not None:
        alpha = resolve_alpha(selection, len(y))
        model = Ridge(alpha=alpha, fit_intercept=True).fit(x, y, sample_weight=weight)
        return model, {"selection": selection, "alpha": alpha, "training_rows": len(y),
                       "candidate_history": None, "resolved_parameters": model.get_params()}
    if validation is None or target_std <= 0 or evaluation_std <= 0:
        raise ValueError("inner Ridge requires validation and fixed target/evaluation scales")
    candidates, best, best_key = [], None, (float("inf"), float("inf"))
    chosen = None
    for candidate in alpha_candidates(len(y)):
        model = Ridge(alpha=candidate["alpha"], fit_intercept=True).fit(x, y, sample_weight=weight)
        error, count = 0., 0
        for batch in validation.batches(65536):
            residual = (model.predict(batch["x"])-batch["y"][:, 0])*target_std/evaluation_std
            error += float(np.square(residual).sum())
            count += len(residual)
        loss = error/count if count else float("nan")
        if not np.isfinite(loss):
            raise ValueError("nonfinite Ridge validation score")
        candidates.append({**candidate, "validation_unified_mse": loss, "validation_count": count})
        if (loss, -candidate["alpha"]) < best_key:
            best, best_key, chosen = model, (loss, -candidate["alpha"]), candidate["identity"]
    return best, {"selection": chosen, "alpha": float(best.alpha), "training_rows": len(y),
                  "candidate_history": candidates, "resolved_parameters": best.get_params()}
