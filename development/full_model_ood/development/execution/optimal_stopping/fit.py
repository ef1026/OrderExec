"""E3 fits only wait/one-lot actions on the read-only IM exploration table."""
from development.execution.common.im_values import fit_values, load_values


def fit(shared, provider, folder):
    return fit_values(shared, provider, folder, cap=1)


def load(folder):
    return load_values(folder, cap=1)
