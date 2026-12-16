"""Train-window-only robust inputs and unweighted target moments."""
from dataclasses import dataclass
import numpy as np


def binary_columns(names):
    return np.asarray([name.endswith("trade_unavailable") or name in
                       ("f4_afternoon", "f5_available", "quote_valid", "trade_valid") for name in names])


@dataclass
class RobustInputs:
    center: np.ndarray
    scale: np.ndarray
    binary: np.ndarray
    observed_counts: np.ndarray
    constant: np.ndarray
    all_missing: np.ndarray

    @classmethod
    def fit(cls, x, observed, binary):
        if x.shape != observed.shape or x.shape[-1] != len(binary):
            raise ValueError("preprocessing schema mismatch")
        x, observed = x.reshape(-1, x.shape[-1]), observed.reshape(-1, x.shape[-1])
        center, scale = np.zeros(x.shape[1]), np.ones(x.shape[1])
        counts = observed.sum(axis=0)
        constant = np.zeros(x.shape[1], bool)
        for j in range(x.shape[1]):
            values = x[observed[:, j], j]
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite observed training feature {j}")
            if len(values):
                q1, median, q3 = np.quantile(values, [.25, .5, .75], method="linear")
                constant[j] = q1 == q3
                if not binary[j]:
                    center[j], scale[j] = median, q3-q1 if q3 > q1 else 1
                elif not np.isin(values, [0, 1]).all():
                    raise ValueError(f"nonbinary flag {j}")
        return cls(center, scale, np.asarray(binary, bool), counts, constant, counts == 0)

    def transform(self, x, observed, dtype=np.float32):
        if x.shape != observed.shape or x.shape[-1] != len(self.center):
            raise ValueError("preprocessing schema mismatch")
        values = np.where(observed, x, self.center)
        result = np.where(observed, (values-self.center)/self.scale, 0).astype(dtype)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite transformed feature")
        return result

    def record(self):
        return {name: value.tolist() for name, value in vars(self).items()}


@dataclass
class TargetScale:
    mean: np.ndarray
    std: np.ndarray
    counts: np.ndarray
    constant: np.ndarray

    @classmethod
    def fit(cls, y, valid):
        if y.ndim != 2 or valid.shape != y.shape:
            raise ValueError("target shape mismatch")
        counts = valid.sum(0)
        if (counts == 0).any():
            raise ValueError("no valid labels for a horizon")
        mean, std = [], []
        for j in range(y.shape[1]):
            values = y[valid[:, j], j]
            if not np.isfinite(values).all():
                raise ValueError("nonfinite valid target")
            mean.append(values.mean())
            std.append(values.std(ddof=0))
        std = np.asarray(std)
        return cls(np.asarray(mean), np.where(std == 0, 1, std), counts, std == 0)

    def transform(self, y, valid, amplitude=False):
        # Missing labels remain NaN offline; objective masks them before arithmetic.
        values = (y-(0 if amplitude else self.mean))/self.std
        return np.where(valid, values, np.nan)

    def inverse(self, value, amplitude=False):
        return value*self.std+(0 if amplitude else self.mean)

    def record(self):
        return {name: value.tolist() for name, value in vars(self).items()}
