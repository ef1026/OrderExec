"""Daily sufficient statistics and paired day-cluster prediction metrics."""
import numpy as np
from .statistics import cluster_interval, pearson_from_sums


def day_statistics(y, pred):
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("prediction metrics require nonempty finite common samples")
    diff = pred-y
    true_class, pred_class = np.sign(y).astype(int)+1, np.sign(pred).astype(int)+1
    confusion = np.bincount(true_class*3+pred_class, minlength=9)
    return {"n": len(y), "sse": float(diff@diff), "sae": float(np.abs(diff).sum()),
            "zero_sse": float(y@y), "sum_pred": float(pred.sum()), "sum_y": float(y.sum()),
            "sum_pred2": float(pred@pred), "sum_y2": float(y@y), "sum_pred_y": float(pred@y),
            "zero_count": int((y==0).sum()), "nonzero_count": int((y!=0).sum()),
            "nonzero_correct": int(((y!=0)&(np.sign(y)==np.sign(pred))).sum()),
            **{f"confusion_{i}_{j}": int(confusion[i*3+j]) for i in range(3) for j in range(3)},
            "ic": pearson_from_sums(len(y), pred.sum(), y.sum(), pred@pred, y@y, pred@y)}


def aggregate(days):
    keys = [k for k in days[0] if k in ("n", "sse", "sae", "zero_sse", "sum_pred", "sum_y", "sum_pred2", "sum_y2", "sum_pred_y",
                                       "zero_count", "nonzero_count", "nonzero_correct") or k.startswith("confusion_")]
    totals = {k: sum(d[k] for d in days) for k in keys}
    n = totals["n"]
    get_ic = lambda t: pearson_from_sums(t["n"], t["sum_pred"], t["sum_y"], t["sum_pred2"], t["sum_y2"], t["sum_pred_y"])
    ics = [d["ic"] for d in days if d["ic"] is not None]
    result = {"samples": n, "days": len(days), "mse": totals["sse"]/n, "mae": totals["sae"]/n,
              "zero_mse": totals["zero_sse"]/n, "skill": 1-totals["sse"]/totals["zero_sse"] if totals["zero_sse"] else None,
              "ic": get_ic(totals), "daily_ic_mean": float(np.mean(ics)) if ics else None,
              "daily_ic_valid_days": len(ics), "true_zero_fraction": totals["zero_count"]/n,
              "nonzero_direction_accuracy": totals["nonzero_correct"]/totals["nonzero_count"] if totals["nonzero_count"] else None,
              "bias": (totals["sum_pred"]-totals["sum_y"])/n,
              **{k: v for k, v in totals.items() if k.startswith("confusion_")}}
    for metric, numerator in (("mse", "sse"), ("mae", "sae")):
        lo, hi = cluster_interval([d[numerator] for d in days], [d["n"] for d in days])
        result[f"{metric}_ci95_low"], result[f"{metric}_ci95_high"] = lo, hi
    if totals["zero_sse"] and all(d["zero_sse"] > 0 for d in days):
        lo, hi = cluster_interval([d["sse"] for d in days], [d["zero_sse"] for d in days])
        result["skill_ci95_low"], result["skill_ci95_high"] = (None, None) if lo is None else (1-hi, 1-lo)
    else:
        result["skill_ci95_low"], result["skill_ci95_high"] = None, None
    lo, hi = cluster_interval(ics, np.ones(len(ics)))
    result["daily_ic_mean_ci95_low"], result["daily_ic_mean_ci95_high"] = lo, hi
    return result


def calibration_edges(pred):
    if np.min(pred) == np.max(pred):
        return np.array([-np.inf, np.inf])
    return np.r_[-np.inf, np.unique(np.quantile(pred, np.arange(1, 10)/10)), np.inf]


def calibration_statistics(y, pred, edges):
    bins = np.searchsorted(edges[1:-1], pred, side="right")
    n = len(edges)-1
    return np.column_stack([np.bincount(bins, minlength=n), np.bincount(bins, weights=pred, minlength=n),
                            np.bincount(bins, weights=y, minlength=n)])
