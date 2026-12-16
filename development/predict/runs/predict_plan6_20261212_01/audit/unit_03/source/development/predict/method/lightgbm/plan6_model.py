def parameters(config, seed, objective, rounds=2000, quantile=None, classes=3):
    leaves, depth, minimum, l2 = {"A": (15, 4, 500, 10), "B": (7, 3, 1000, 10),
                                 "C": (31, 5, 500, 10), "D": (15, 4, 1000, 30)}[config]
    p = dict(boosting_type="gbdt", device_type="cpu", learning_rate=.03,
             n_estimators=rounds, max_bin=127, colsample_bytree=.8, subsample=.8,
             subsample_freq=1, reg_alpha=0., reg_lambda=l2, min_split_gain=0.,
             num_leaves=leaves, max_depth=depth, min_child_samples=minimum,
             n_jobs=4, deterministic=True, force_col_wise=True, verbosity=-1,
             random_state=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed,
             objective={"regression": "regression_l2", "classification": "multiclass", "quantile": "quantile"}[objective])
    if objective == "classification":
        p["num_class"] = classes
    if objective == "quantile":
        p["alpha"] = quantile
    return p
