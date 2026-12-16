"""Paired day-cluster summaries; overlapping observations remain in their day."""
import numpy as np


def cluster_interval(day_sums, day_counts, repeats=2000, seed=0):
    sums, counts = np.asarray(day_sums, float), np.asarray(day_counts, float)
    if len(sums) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(repeats, len(sums)))
    samples = sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    return float(low), float(high)


def pearson_from_sums(n, sx, sy, sxx, syy, sxy):
    vx, vy = sxx-sx*sx/n, syy-sy*sy/n
    if n < 2 or vx <= 0 or vy <= 0:
        return None
    return float(np.clip((sxy-sx*sy/n)/np.sqrt(vx*vy), -1, 1))
