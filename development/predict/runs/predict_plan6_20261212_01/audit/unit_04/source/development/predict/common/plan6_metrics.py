"""Plan6 daily sufficient statistics, paired uncertainty and fixed-family Holm."""
import numpy as np


def mean_statistics(prediction, target, valid):
    if prediction.shape != target.shape or valid.shape != target.shape or target.shape[1] != 6:
        raise ValueError("six-horizon metric shape mismatch")
    if not np.isfinite(prediction).all() or not np.isfinite(target[valid]).all():
        raise ValueError("missing or nonfinite prediction cannot be removed by an inner join")
    result = {key: [] for key in ("count", "sse", "sae", "sum_y", "sum_p", "sum_y2", "sum_p2", "sum_py",
                                  "zero_count", "nonzero_count", "direction_correct")}
    for h in range(6):
        y, p = target[valid[:, h], h], prediction[valid[:, h], h]
        nonzero = y != 0
        values = (len(y), np.square(p-y).sum(), np.abs(p-y).sum(), y.sum(), p.sum(),
                  np.square(y).sum(), np.square(p).sum(), (p*y).sum(), (y == 0).sum(),
                  nonzero.sum(), (np.sign(p[nonzero]) == np.sign(y[nonzero])).sum())
        for key, value in zip(result, values):
            result[key].append(float(value) if key.startswith("s") else int(value))
    return result


def nullable(values):
    values = np.asarray(values)
    if values.ndim == 0:
        return float(values) if np.isfinite(values) else None
    return [nullable(value) for value in values]


def divide(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)


def aggregate_mean(days, evaluation_scale):
    totals = {key: np.asarray([day[key] for day in days], float).sum(0) for key in days[0]}
    n = totals["count"]
    mse, mae = divide(totals["sse"], n), divide(totals["sae"], n)
    covariance = totals["sum_py"]-divide(totals["sum_p"]*totals["sum_y"], n)
    vp = np.maximum(0, totals["sum_p2"]-divide(totals["sum_p"]**2, n))
    vy = np.maximum(0, totals["sum_y2"]-divide(totals["sum_y"]**2, n))
    ic = divide(covariance, np.sqrt(vp*vy))
    scale = np.asarray(evaluation_scale)
    if scale.shape != (6,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid frozen evaluation scale")
    return {"count": n.astype(int).tolist(), "mse": nullable(mse), "rmse": nullable(np.sqrt(mse)),
            "mae": nullable(mae), "S": nullable(np.mean(mse/scale**2)), "pearson_ic": nullable(ic),
            "mean_bias": nullable(divide(totals["sum_p"]-totals["sum_y"], n)),
            "zero_share": nullable(divide(totals["zero_count"], n)),
            "nonzero_direction_accuracy": nullable(divide(totals["direction_correct"], totals["nonzero_count"])),
            "undefined_horizons": np.flatnonzero(n == 0).tolist()}


def bootstrap_indices(days, draws=2000, block=1, seed=0):
    if days < 2 or block < 1 or days < block:
        raise ValueError("insufficient days for requested bootstrap")
    rng = np.random.default_rng(seed)
    if block == 1:
        return rng.integers(0, days, size=(draws, days), dtype=np.int32)
    starts = rng.integers(0, days-block+1, size=(draws, (days+block-1)//block))
    return (starts[:, :, None]+np.arange(block)[None, None, :]).reshape(draws, -1)[:, :days]


def comparison_statistics(model_sse, baseline_sse, counts, scale):
    model = divide(model_sse, counts)
    baseline = divide(baseline_sse, counts)
    model_score, baseline_score = ((x/scale**2).mean(-1) for x in (model, baseline))
    relative = (1-divide(model, baseline))*100
    return {"delta_mse": model-baseline, "mse_improvement_percent": relative,
            "delta_S": model_score-baseline_score,
            "S_improvement_percent": (1-divide(model_score, baseline_score))*100,
            "mean_horizon_mse_improvement_percent": relative.mean(-1)}


def paired_bootstrap(model_sse, baseline_sse, counts, baseline_counts, evaluation_scale, indices):
    """Seed losses may be averaged here; seed predictions must never be averaged."""
    model_sse, baseline_sse, counts = np.asarray(model_sse), np.asarray(baseline_sse), np.asarray(counts)
    if model_sse.ndim == 3:
        model_sse = model_sse.mean(axis=1)
    if baseline_sse.ndim == 3:
        baseline_sse = baseline_sse.mean(axis=1)
    if model_sse.shape != baseline_sse.shape or counts.shape != model_sse.shape or counts.shape[1] != 6:
        raise ValueError("paired metric shapes differ")
    if not np.array_equal(counts, baseline_counts):
        raise ValueError("baseline and model sample populations differ")
    if any(not np.isfinite(a).all() or (a < 0).any() for a in (model_sse, baseline_sse, counts)):
        raise ValueError("invalid sufficient statistics")
    if len(counts) < 2 or indices.shape[1] != len(counts) or indices.min() < 0 or indices.max() >= len(counts):
        raise ValueError("invalid common bootstrap indices")
    scale = np.asarray(evaluation_scale, float)
    if scale.shape != (6,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid frozen evaluation scale")
    observed = comparison_statistics(model_sse.sum(0), baseline_sse.sum(0), counts.sum(0), scale)
    draws = {key: [] for key in observed}
    for start in range(0, len(indices), 50):
        ix = indices[start:start+50]
        values = comparison_statistics(model_sse[ix].sum(1), baseline_sse[ix].sum(1), counts[ix].sum(1), scale)
        for key in draws:
            draws[key].append(values[key])
    draws = {key: np.concatenate(value) for key, value in draws.items()}
    intervals = {}
    for key, value in draws.items():
        finite = np.isfinite(value)
        quantile = np.quantile(value, [.025, .975], axis=0)
        intervals[key] = {"observed": nullable(observed[key]), "lower": nullable(quantile[0]),
                          "upper": nullable(quantile[1]), "undefined_draws": (~finite).sum(0).tolist()}
    improvement, resampled = -observed["delta_S"], -draws["delta_S"]
    p = ((1+np.count_nonzero(resampled-improvement >= improvement))/(len(indices)+1)
         if np.isfinite(improvement) and np.isfinite(resampled).all() else None)
    return {"intervals": intervals, "improvement_S": nullable(improvement), "one_sided_centered_p": p,
            "draws": len(indices), "aggregation": "paired_day_sse_over_count_seed_loss_mean"}


def holm(p_values, family_size=44):
    if len(p_values) != family_size:
        raise ValueError("missing comparisons cannot shrink the registered test family")
    values = np.asarray([1. if p is None else p for p in p_values])
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("invalid p-value")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.minimum(1, np.maximum.accumulate(values[order]*(family_size-np.arange(family_size))))
    adjusted = np.empty(family_size)
    adjusted[order] = adjusted_sorted
    return {"adjusted_p": adjusted.tolist(),
            "reject_005": [p is not None and q <= .05 for p, q in zip(p_values, adjusted)],
            "missing_comparisons": [i for i, p in enumerate(p_values) if p is None], "family_size": family_size}


def probability_statistics(probability, target):
    if probability.shape != (len(target), 3) or not np.isfinite(probability).all() or (probability < 0).any():
        raise ValueError("invalid direction probabilities")
    np.testing.assert_allclose(probability.sum(1), 1, rtol=1e-6, atol=1e-6)
    classes = np.sign(target).astype(int)+1
    truth = np.eye(3)[classes]
    actual = probability[np.arange(len(target)), classes]
    confusion = np.zeros((3, 3), np.int64)
    np.add.at(confusion, (classes, probability.argmax(1)), 1)
    bins = []
    for j in range(3):
        index = np.minimum((probability[:, j]*10).astype(int), 9)
        bins.append({"count": np.bincount(index, minlength=10).tolist(),
                     "sum_probability": np.bincount(index, weights=probability[:, j], minlength=10).tolist(),
                     "sum_actual": np.bincount(index, weights=truth[:, j], minlength=10).tolist()})
    return {"count": len(target), "sum_logloss": float(-np.log(np.maximum(actual, 1e-15)).sum()),
            "sum_brier": float(np.square(probability-truth).sum()), "confusion": confusion.tolist(),
            "zero_probability_actual_class": int((actual == 0).sum()), "reliability_bins": bins}


def quantile_statistics(raw, target):
    if raw.shape != (len(target), 3) or not np.isfinite(raw).all() or not np.isfinite(target).all():
        raise ValueError("invalid quantile observations")
    ordered = np.sort(raw, axis=1)
    tau = np.asarray([.1, .5, .9])
    result = {"count": len(target), "crossed_count": int((np.diff(raw, axis=1) < 0).any(1).sum())}
    for name, q in (("raw", raw), ("ordered", ordered)):
        e = target[:, None]-q
        result[name+"_pinball_sum"] = np.maximum(tau*e, (tau-1)*e).sum(0).tolist()
    result.update(covered_count=int(((target >= ordered[:, 0]) & (target <= ordered[:, 2])).sum()),
                  width_sum=float((ordered[:, 2]-ordered[:, 0]).sum()))
    return result


def aggregate_quantile(days, evaluation_scale):
    totals = {key: np.asarray([day[key] for day in days], float).sum(0) for key in days[0]}
    n = totals["count"]
    raw = divide(totals["raw_pinball_sum"], n[..., None])
    ordered = divide(totals["ordered_pinball_sum"], n[..., None])
    return {"count": n.astype(int).tolist(), "raw_pinball": nullable(raw), "ordered_pinball": nullable(ordered),
            "crossing_rate": nullable(divide(totals["crossed_count"], n)),
            "coverage_80": nullable(divide(totals["covered_count"], n)), "mean_width_ticks": nullable(divide(totals["width_sum"], n)),
            "normalized_raw_pinball": nullable(np.mean(raw/np.asarray(evaluation_scale)[:, None])),
            "normalized_ordered_pinball": nullable(np.mean(ordered/np.asarray(evaluation_scale)[:, None]))}


def aggregate_probability(days):
    n = sum(day["count"] for day in days)
    bins = []
    for category in range(3):
        sums = {key: np.asarray([day["reliability_bins"][category][key] for day in days]).sum(0)
                for key in ("count", "sum_probability", "sum_actual")}
        bins.append({**{key: value.tolist() for key, value in sums.items()},
                     "predicted_frequency": nullable(divide(sums["sum_probability"], sums["count"])),
                     "actual_frequency": nullable(divide(sums["sum_actual"], sums["count"]))})
    return {"count": n, "logloss": nullable(divide(sum(day["sum_logloss"] for day in days), n)),
            "brier": nullable(divide(sum(day["sum_brier"] for day in days), n)),
            "confusion": np.asarray([day["confusion"] for day in days]).sum(0).tolist(),
            "zero_probability_actual_class": sum(day["zero_probability_actual_class"] for day in days),
            "reliability_bins": bins}
