from ..extra_trees.plan6_model import parameters as extra_parameters


def parameters(config, seed, objective, rounds=400, quantile=None, classes=3):
    return dict(extra_parameters(config, seed, objective, rounds, quantile, classes),
                bootstrap=True, max_samples=.7)
