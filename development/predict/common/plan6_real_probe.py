"""Real-data feature preflight and lossless cache-size measurement, no fitting."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from .plan6_features import read_trade_day, Context, feature_blocks, cross_features, assemble, sequence_batch
from .plan6_sampling import sample_rows
from .plan6_audit import sha


def truncate(s, count):
    return replace(s, **{k: v[:count] for k, v in vars(s).items() if isinstance(v, np.ndarray)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (args.data_audit/"days.jsonl").read_text().splitlines()]
    dates = {symbol: sorted(r["day"] for r in records if r["symbol"] == symbol and r["day"] <= "2024-12-31"
                             and sum(s["ready"] for s in r["sessions"]) > 0)[:2] for symbol in ("IM", "ETF")}
    results = []
    for symbol in ("IM", "ETF"):
        other = "ETF" if symbol == "IM" else "IM"
        for day in dates[symbol]:
            own, _ = read_trade_day(args.root/"data"/symbol/f"{day}.parquet", symbol)
            donor, _ = read_trade_day(args.root/"data"/other/f"{day}.parquet", other)
            for s, ds in zip(own, donor, strict=True):
                started = time.time()
                ctx, dctx = Context(s), Context(ds, 1)
                blocks, seen, ready = feature_blocks(ctx)
                anchors = sample_rows(s.ts, ready, symbol, day, s.session_id)
                rows = np.flatnonzero(ready)
                blocks[5], seen[5] = cross_features(ctx, dctx)
                x, observed = assemble(symbol, "P4", blocks, seen)
                seq, seq_observed = sequence_batch(ctx, anchors)
                if len(rows):
                    cutoff = rows[len(rows)//2]+1
                    short = Context(truncate(s, cutoff))
                    sb, so, sr = feature_blocks(short)
                    donor_cut = np.searchsorted(ds.ts, s.ts[cutoff-1]-1_000_000_000, side="right")
                    sb[5], so[5] = cross_features(short, Context(truncate(ds, donor_cut), 1))
                    sx, sm = assemble(symbol, "P4", sb, so)
                    np.testing.assert_array_equal(x[:cutoff], sx)
                    np.testing.assert_array_equal(observed[:cutoff], sm)
                    np.testing.assert_array_equal(ready[:cutoff], sr)
                    selected = anchors[anchors < cutoff]
                    a, am = sequence_batch(ctx, selected)
                    b, bm = sequence_batch(short, selected)
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(am, bm)
                cache = args.output/f"{symbol}_{day}_{s.session_id}.npz"
                payload = dict(x=x[rows], observed=observed[rows], timestamp_ns=s.ts[rows],
                               sequence=seq, sequence_observed=seq_observed, anchor_timestamp_ns=s.ts[anchors])
                np.savez_compressed(cache, **payload)
                with np.load(cache, allow_pickle=False) as restored:
                    for key, value in payload.items():
                        np.testing.assert_array_equal(restored[key], value)
                results.append({"symbol": symbol, "day": day, "session_id": s.session_id,
                                "ready_rows": len(rows), "anchors": len(anchors),
                                "uncompressed_payload_bytes": sum(a.nbytes for a in payload.values()),
                                "lossless_npz_bytes": cache.stat().st_size, "cache_sha256": sha(cache),
                                "elapsed_seconds": time.time()-started})
    output = {"passed": True, "training_started": False, "dates": dates, "sessions": results,
              "data_audit_sha256": sha(args.data_audit/"complete.json"), "code_sha256": sha(__file__)}
    (args.output/"complete.json").write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
