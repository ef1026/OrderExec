def parameters(config, seed, objective, rounds=2000, quantile=None, classes=3):
    depth, minimum, l2 = {"A": (4, 500, 10), "B": (3, 1000, 10),
                          "C": (6, 500, 10), "D": (4, 1000, 30)}[config]
    if objective == "classification":
        minimum = 40 if config in ("B", "D") else 20
    p = dict(booster="gbtree", device="cpu", tree_method="hist", grow_policy="depthwise",
             learning_rate=.03, n_estimators=rounds, max_bin=128, subsample=.8,
             colsample_bytree=.8, colsample_bylevel=1., colsample_bynode=1.,
             reg_alpha=0., gamma=0., max_depth=depth, min_child_weight=minimum,
             reg_lambda=l2, n_jobs=4, random_state=seed, verbosity=0,
             objective={"regression": "reg:squarederror", "classification": "multi:softprob",
                        "quantile": "reg:quantileerror"}[objective])
    if objective == "classification":
        p.update(num_class=classes, eval_metric="mlogloss")
    elif objective == "quantile":
        p["quantile_alpha"] = quantile
    return p
