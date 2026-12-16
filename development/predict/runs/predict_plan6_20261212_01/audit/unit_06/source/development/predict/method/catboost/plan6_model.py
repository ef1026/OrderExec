def parameters(config, seed, objective, rounds=2000, quantile=None, classes=3):
    depth, l2 = {"A": (4, 10), "B": (3, 10), "C": (6, 10), "D": (4, 30)}[config]
    loss = {"regression": "RMSE", "classification": "MultiClass", "joint": "MultiRMSE",
            "masked": "MultiRMSEWithMissingValues", "quantile": f"Quantile:alpha={quantile}"}[objective]
    p = dict(task_type="CPU", grow_policy="SymmetricTree", boosting_type="Plain", learning_rate=.03,
             iterations=rounds, bootstrap_type="Bernoulli", subsample=.8, rsm=.8, border_count=128,
             random_strength=1., has_time=True, thread_count=4, depth=depth, l2_leaf_reg=l2,
             random_seed=seed, loss_function=loss, allow_writing_files=False, verbose=False)
    if objective == "classification":
        p["classes_count"] = classes
    return p
