"""Single branch fitting; horizon/class population selection belongs to the runner."""
import importlib
import numpy as np

FORESTS = ("extra_trees", "random_forest")


def parameter_record(value):
    """Represent library NaN defaults explicitly without permitting NaN metrics."""
    if isinstance(value, dict):
        return {key: parameter_record(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [parameter_record(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite_float": "NaN" if np.isnan(value) else "+Infinity" if value > 0 else "-Infinity"}
    return value


def predict_branch(model, family, x, classification=False):
    if family not in FORESTS:
        return model.predict_proba(x) if classification else model.predict(x)
    # sklearn's shared parallel accumulator sums in completion order, which can
    # change final float64 bits. Keep four workers but reduce in tree index order.
    from joblib import Parallel, delayed
    method = "predict_proba" if classification else "predict"
    predictions = Parallel(n_jobs=model.n_jobs, prefer="threads", return_as="generator")(
        delayed(getattr(tree, method))(x) for tree in model.estimators_)
    total = None
    for prediction in predictions:
        if total is None:
            total = prediction.astype(np.float64, copy=True)
        else:
            total += prediction
    return total/len(model.estimators_)


def fit_branch(family, config, seed, objective, x, y, weight, validation=None,
               rounds=None, quantile=None, classes=3, early_stopping=True):
    if objective in ("joint", "masked") and family not in (("catboost",) if objective == "masked" else ("catboost", *FORESTS)):
        raise ValueError("unsupported shared objective")
    if objective == "quantile" and family in FORESTS:
        raise ValueError("forest quantiles require empirical leaf distributions")
    if objective == "quantile" and quantile not in (.1, .5, .9):
        raise ValueError("unregistered quantile")
    if not len(x) or len(y) != len(x) or len(weight) != len(x):
        raise ValueError("invalid branch population")
    if early_stopping and validation is None and family not in FORESTS:
        raise ValueError("inner fit requires validation")
    params = importlib.import_module(f"development.predict.method.{family}.plan6_model").parameters(
        config, seed, objective, (400 if family in FORESTS else 2000) if rounds is None else rounds,
        quantile, classes)
    classifier = objective == "classification"
    if family == "lightgbm":
        import lightgbm as lib
        model = (lib.LGBMClassifier if classifier else lib.LGBMRegressor)(**params)
        kwargs = {}
        if early_stopping:
            vx, vy, vw = validation
            kwargs = dict(eval_set=[(vx, vy)], eval_sample_weight=[vw],
                          callbacks=[lib.early_stopping(100, verbose=False)])
        model.fit(x, y, sample_weight=weight, **kwargs)
        best = model.best_iteration_ or model.n_estimators_
        history = model.evals_result_
    elif family == "catboost":
        import catboost as lib
        if early_stopping:
            params.update(od_type="Iter", od_wait=100, use_best_model=True)
        else:
            params["use_best_model"] = False
        model = (lib.CatBoostClassifier if classifier else lib.CatBoostRegressor)(**params)
        pool = lib.Pool(x, y, weight=weight)
        valid_pool = lib.Pool(validation[0], validation[1], weight=validation[2]) if early_stopping else None
        model.fit(pool, eval_set=valid_pool)
        best = model.tree_count_
        history = model.get_evals_result()
    elif family == "xgboost":
        import xgboost as lib
        if early_stopping:
            params["early_stopping_rounds"] = 100
        model = (lib.XGBClassifier if classifier else lib.XGBRegressor)(**params)
        kwargs = {}
        if early_stopping:
            vx, vy, vw = validation
            kwargs = dict(eval_set=[(vx, vy)], sample_weight_eval_set=[vw])
        model.fit(x, y, sample_weight=weight, verbose=False, **kwargs)
        best = model.best_iteration+1 if early_stopping else model.n_estimators
        history = model.evals_result() if early_stopping else {}
    elif family in FORESTS:
        from sklearn import ensemble
        prefix = "ExtraTrees" if family == "extra_trees" else "RandomForest"
        model = getattr(ensemble, prefix+("Classifier" if classifier else "Regressor"))(**params)
        model.fit(x, y, sample_weight=weight)
        best, history = model.n_estimators, {}
    else:
        raise ValueError(family)
    prediction = predict_branch(model, family, x[:2], classifier)
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite fitted branch")
    resolved = model.get_all_params() if family == "catboost" else model.get_params(deep=True)
    return model, {"best_rounds": int(best), "explicit_parameters": params,
                   "resolved_parameters": parameter_record(resolved), "history": history}
