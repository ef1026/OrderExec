"""Read-only plan6 source/coverage audit; never trains or reads final-period labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from .features import kernel
from .labels import forward_labels
from .market import NS, HORIZONS, STALE
from .plan6_features import read_trade_day, Context, MULTIPLIER
from .plan6_sampling import sample_rows


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def quantiles(values):
    values = values[np.isfinite(values)]
    return None if not len(values) else np.quantile(values, [0, .01, .5, .99, 1]).tolist()


def audit_day(args):
    root, item = args
    path = Path(root)/item["path"]
    actual_sha = sha(path)
    metadata = pq.ParquetFile(path).metadata
    if actual_sha != item["sha256"] or metadata.num_rows != item["rows"]:
        raise ValueError(f"source changed since historical manifest: {path}")
    sessions, counts = read_trade_day(path, item["symbol"])
    result = {**item, **counts, "sha256": actual_sha, "sessions": []}
    for s in sessions:
        ctx = Context(s)
        ready = kernel(s)["valid"]
        selected = sample_rows(s.ts, ready, s.symbol, s.day, s.session_id)
        dv, da = np.diff(s.volume), np.diff(s.turnover)
        record = {"session_id": s.session_id, "rows": len(s.ts),
                  "first_ns": int(s.ts[0]) if len(s.ts) else None,
                  "last_ns": int(s.ts[-1]) if len(s.ts) else None,
                  "contracts": np.unique(s.contract).tolist(),
                  "book_valid": int(ctx.state["valid"].sum()), "ready": int(ready.sum()),
                  "anchor_count": len(selected),
                  "anchor_timestamp_sha256": hashlib.sha256(s.ts[selected].tobytes()).hexdigest(),
                  "interval_seconds_min_p01_median_p99_max": quantiles(np.diff(s.ts)/NS),
                  "gaps_over_stale": int((np.diff(s.ts) > STALE[s.symbol]*NS).sum()),
                  "volume_resets": int((dv < 0).sum()), "turnover_resets": int((da < 0).sum()),
                  "positive_volume_zero_turnover": int(((dv > 0) & (da == 0)).sum()),
                  "zero_volume_positive_turnover": int(((dv == 0) & (da > 0)).sum()),
                  "nonfinite_volume": int((~np.isfinite(s.volume)).sum()),
                  "nonfinite_turnover": int((~np.isfinite(s.turnover)).sum()),
                  "valid_trade_increments": int(ctx.trade_ok.sum())}
        # Unit inference and label coverage use only the development/training period.
        if s.day <= "2024-12-31":
            good = ctx.trade_ok & (ctx.dv > 0) & np.isfinite(s.last) & (s.last > 0)
            implied = np.divide(ctx.da, ctx.dv*s.last, out=np.zeros(len(s.ts)), where=good)
            vwap = np.divide(ctx.da, ctx.dv*MULTIPLIER[s.symbol],
                             out=np.zeros(len(s.ts)), where=good)
            record["unit_check_count"] = int(good.sum())
            record["implied_multiplier_min_p01_median_p99_max"] = quantiles(implied[good])
            record["vwap_minus_last_ticks_min_p01_median_p99_max"] = quantiles((vwap[good]-s.last[good])/ctx.tick)
            record["volume_increment_integer_deviation_max"] = float(np.max(abs(ctx.dv[good]-np.rint(ctx.dv[good])))) if good.any() else None
            tolerances = ([.1, .2, .4, .8, 1, 1] if s.symbol == "IM"
                          else [.3, .6, 1.2, 2.4, 3.082, 3.08])
            labels = forward_labels(s, {str(h): round(e*NS) for h, e in zip(HORIZONS[s.symbol], tolerances)})
            valid = labels["valid_mask"]
            record["ready_per_horizon"] = (ready[:, None] & valid).sum(0).tolist()
            record["anchor_per_horizon"] = valid[selected].sum(0).tolist()
            record["anchor_complete_labels"] = int(valid[selected].all(axis=1).sum())
            record["label_invalid_reason_counts"] = {str(k): int(v) for k, v in
                zip(*np.unique(labels["invalid_reason"], return_counts=True))}
        result["sessions"].append(record)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.root/"development/predict/runs/shared/decoupled_20261205_03/data_manifest.json"
    items = json.loads(source.read_text())["files"]
    actual = {str(p.relative_to(args.root)) for symbol in ("IM", "ETF")
              for p in (args.root/"data"/symbol).glob("*.parquet")}
    if actual != {i["path"] for i in items}:
        raise ValueError("raw file inventory changed")
    start = time.time()
    summary = {"source_manifest_sha256": sha(source), "audit_code_sha256": sha(__file__),
               "python": sys.version, "final_period_labels_read": False,
               "files": 0, "raw_rows": {}, "unit_checks": {}, "training_started": False}
    ratios = {s: [] for s in ("IM", "ETF")}
    with (args.output/"days.jsonl").open("x") as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(audit_day, [(str(args.root), item) for item in items], chunksize=1):
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
            summary["files"] += 1
            symbol = record["symbol"]
            summary["raw_rows"][symbol] = summary["raw_rows"].get(symbol, 0)+record["rows"]
            for s in record["sessions"]:
                q = s.get("implied_multiplier_min_p01_median_p99_max")
                if q is not None:
                    ratios[symbol].append(q[2])
            if summary["files"] % 100 == 0:
                stream.flush()
                print(json.dumps({"audited": summary["files"], "elapsed_seconds": round(time.time()-start, 1)}), flush=True)
    for symbol, values in ratios.items():
        summary["unit_checks"][symbol] = {"training_session_median_implied_multiplier_quantiles": quantiles(np.asarray(values)),
                                           "expected_multiplier": MULTIPLIER[symbol]}
    summary["days_sha256"] = sha(args.output/"days.jsonl")
    summary["elapsed_seconds"] = time.time()-start
    (args.output/"complete.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
