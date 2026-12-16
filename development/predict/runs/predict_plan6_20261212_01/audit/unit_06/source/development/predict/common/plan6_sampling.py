"""Plan6 past-only anchors and date-based training weights."""
import numpy as np
from .market import NS


def sample_rows(ts, ready, symbol, day, sid):
    rows = np.flatnonzero(ready)
    if not len(rows):
        return rows
    start = 34200 if sid == 0 else 46800
    end = 41400 if sid == 0 else (54000 if symbol == "IM" else 53820)
    midnight = int(np.datetime64(day, "ns").astype(np.int64))
    bins = np.minimum(999, (ts[rows]-midnight-start*NS)*1000//((end-start)*NS))
    if (bins < 0).any() or (ts[rows] > midnight+end*NS).any():
        raise ValueError("anchor outside session")
    rng = np.random.default_rng(np.random.SeedSequence([0, 0 if symbol == "IM" else 1,
                                                       int(day.replace("-", "")), sid]))
    boundaries = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1])+1, len(rows)]
    return np.asarray([rows[rng.integers(a, b)] for a, b in zip(boundaries[:-1], boundaries[1:])])


def history_policy(trading_days, row_days, policy, minimum_days=126):
    """trading_days is the full allowed symbol calendar through this fit cutoff."""
    days = np.asarray(trading_days)
    if len(days) < minimum_days or not np.all(days[1:] > days[:-1]):
        raise ValueError("insufficient or unordered training calendar")
    position = np.searchsorted(days, row_days)
    if (position >= len(days)).any() or not np.array_equal(days[position], row_days):
        raise ValueError("training row outside allowed calendar")
    age = len(days)-1-position
    keep = np.ones(len(row_days), bool)
    weight = np.ones(len(row_days))
    if policy in ("W1", "W2"):
        keep = age < (126 if policy == "W1" else 252)
    elif policy in ("W3", "W4"):
        weight = 2.**(-age/(63 if policy == "W3" else 126))
    elif policy != "W0":
        raise ValueError(policy)
    # Normalize after each task's horizon/class mask, using normalize_weights.
    return keep, weight


def normalize_weights(weight):
    if not len(weight) or not np.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("invalid fit weights")
    return weight/weight.mean()
