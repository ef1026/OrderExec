def parameters(config, seed, objective, rounds=400, quantile=None, classes=3):
    depth, leaf, features = {"A": (12, 200, .7), "B": (8, 500, .7),
                             "C": (16, 200, .7), "D": (12, 500, .5)}[config]
    p = dict(n_estimators=rounds, criterion="log_loss" if objective == "classification" else "squared_error",
             min_samples_split=2, bootstrap=False, max_samples=None, oob_score=False,
             ccp_alpha=0., min_impurity_decrease=0., max_leaf_nodes=None, min_weight_fraction_leaf=0.,
             max_depth=depth, min_samples_leaf=leaf, max_features=features, n_jobs=4, random_state=seed)
    if objective == "classification":
        p["class_weight"] = None
    return p
