"""Plan9 fold-local P2 populations. Scratch .npy files are for a caller-owned RAM directory."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .labels import forward_labels
from .market import HORIZONS, NS
from .p0 import digest, nearest_rank, update_hist
from .plan6_features import (Context, assemble, feature_blocks, read_trade_day, schema,
                             sequence_batch, sequence_schema)
from .plan6_population import selected_rows
from .plan6_preprocessing import RobustInputs, binary_columns
from .plan6_sampling import sample_rows


from development.execution.experiments.plan11.market import BOUNDS, SIZES
from .market import data_symbol

QUARTERS = tuple(d[:7] for d in BOUNDS[:10][1:]) + (BOUNDS[-1][:7],)
FOLDS = tuple(f"F{i}" for i in range(1,8))+("EVAL",)
COUNTS = SIZES[:9]+(sum(SIZES[9:]),)
BATCH = 1024


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def check_dates(train, valid, smoke, fold=None):
    if not train or not valid or sorted(set(train+valid)) != train+valid:
        raise ValueError("unordered, duplicate or empty prediction dates")
    if not BOUNDS[0] <= train[0] < valid[0] or valid[-1] >= BOUNDS[9]:
        raise ValueError("outside permitted prediction history")
    if smoke:
        return fold
    i = QUARTERS.index(valid[0][:7])
    if (i >= len(FOLDS) or (fold is not None and fold != FOLDS[i])
            or train[0] != BOUNDS[0] or train[-1] >= QUARTERS[i] or valid[-1] >= QUARTERS[i+1]
            or len(train) != sum(COUNTS[:i+1]) or len(valid) != COUNTS[i+1]):
        raise ValueError("wrong quarterly prediction fold")
    return FOLDS[i]


def day_inputs(root, symbol, day):
    """No label computation here. Each session keeps its unfiltered book index."""
    sessions, _ = read_trade_day(root/"data"/data_symbol(symbol)/f"{day}.parquet", symbol)
    for session in sessions:
        ctx = Context(session)
        blocks, masks, ready = feature_blocks(ctx)
        x, observed = assemble(symbol, "P2", blocks, masks)
        yield ctx, x, observed, ready


def alignment(hist, symbol):
    return {str(h): min(nearest_rank(c, .99), h*NS//10)
            for h, c in zip(HORIZONS[symbol], hist, strict=True)}


def _allocate(path, capacity, symbol):
    path.mkdir()
    d = len(schema(symbol, "P2"))
    shapes = dict(x=(float, d), observed=(bool, d), ts=(np.int64,), day_index=(np.int16,),
                  target_ticks=(float, 6), valid_mask=(bool, 6), matched_time_ns=(np.int64, 6))
    if symbol == "IM":
        shapes.update(sequence=(float, 61, 12), sequence_observed=(bool, 61, 12))
    return {k: np.lib.format.open_memmap(path/f"{k}.npy", mode="w+", dtype=dtype,
                                         shape=(capacity, *tail)) for k, (dtype, *tail) in shapes.items()}


def _populate(root, folder, symbol, days, anchors, tolerance):
    paths = [root/"data"/data_symbol(symbol)/f"{d}.parquet" for d in days]
    capacity = len(days)*2000 if anchors else sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
    data = _allocate(folder, capacity, symbol)
    hist = [Counter() for _ in HORIZONS[symbol]]
    n, dates = 0, []
    for j, day in enumerate(days):
        end = int(np.datetime64(day, "ns").astype(np.int64))+86400*NS-1
        if day == BOUNDS[0]:
            dates.append(dict(day=day, rows=0, reason="no_previous_contract"))
            continue
        start = n
        for ctx, x, seen, ready in day_inputs(root, symbol, day):
            s = ctx.s
            rows = sample_rows(s.ts, ready, symbol, day, s.session_id) if anchors else np.flatnonzero(ready)
            stop = n+len(rows)
            sl = slice(n, stop)
            data["x"][sl], data["observed"][sl] = x[rows], seen[rows]
            data["ts"][sl], data["day_index"][sl] = s.ts[rows], j
            if symbol == "IM":
                for b in range(0, len(rows), BATCH):
                    seq, obs = sequence_batch(ctx, rows[b:b+BATCH])
                    seq_slice = slice(n+b, n+b+len(seq))
                    data["sequence"][seq_slice], data["sequence_observed"][seq_slice] = seq, obs
            # Selection and feature construction above cannot consult future-label validity.
            labels = forward_labels(s, split_end_ns=end)
            if anchors:
                for h, counts in enumerate(hist):
                    update_hist(counts, labels["alignment_delay_ns"][:, h][labels["valid_mask"][:, h]])
            for k in ("target_ticks", "valid_mask", "matched_time_ns"):
                data[k][sl] = labels[k][rows]
            n = stop
        dates.append(dict(day=day, rows=n-start, sha256=digest(paths[j]), keys=array_sha(data["ts"][start:n])))
    if not n or (np.diff(data["ts"][:n]) <= 0).any():
        raise ValueError("missing or duplicate training keys")
    if anchors:
        tolerance = alignment(hist, symbol)
    hs = HORIZONS[symbol]
    for h, horizon in enumerate(hs):
        actual = data["matched_time_ns"][:n, h]
        mask = data["valid_mask"][:n, h]
        delay = actual-data["ts"][:n]-horizon*NS
        if (delay[mask] < 0).any() or (actual[mask] > end).any():
            raise ValueError("matched label outside permitted training interval")
        mask &= delay <= tolerance[str(horizon)]
        data["target_ticks"][:n, h][~mask] = np.nan
    info = dict(days=dates, rows=n, valid=data["valid_mask"][:n].sum(axis=0).tolist(),
                last_ts=int(data["ts"][n-1]), last_match=int(data["matched_time_ns"][:n].max()),
                bytes=sum(a.nbytes for a in data.values()), fields=list(data))
    return {k: v[:n] for k, v in data.items()}, info, tolerance


def _sequence_scale(data, h):
    # Restrict one channel at a time to avoid copying the entire 61x12 fold per horizon.
    keep = selected_rows(data["valid_mask"], "T1", h)
    binary = binary_columns(sequence_schema("IM"))
    columns = [RobustInputs.fit(data["sequence"][keep, :, j:j+1],
                                data["sequence_observed"][keep, :, j:j+1], binary[j:j+1])
               for j in range(len(binary))]
    return {key: [getattr(c, key)[0].item() for c in columns] for key in vars(columns[0])}


def prepare(symbol, train_days, valid_days, folder, smoke=False, root=Path(".")):
    """Build the common anchors and all-ready validation population once per symbol/fold."""
    train_days, valid_days = list(train_days), list(valid_days)
    fold = check_dates(train_days, valid_days, smoke)
    root, folder = Path(root), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    train, tr, tolerance = _populate(root, folder/"train", symbol, train_days, True, None)
    scalers = [_sequence_scale(train, h) for h in range(6)] if symbol == "IM" else []
    del train
    _, va, _ = _populate(root, folder/"valid", symbol, valid_days, False, tolerance)
    info = dict(symbol=symbol, fold=fold, smoke=smoke, train=tr, valid=va, tolerance_ns=tolerance,
                tolerance_formula="min(nearest_rank_P99_delay_ns,horizon_ns/10)",
                sequence_scalers=scalers, bytes=tr["bytes"]+va["bytes"])
    save(folder/"prepared.json", info)
    return dict(train_rows=tr["rows"], valid_rows=va["rows"], tolerance_ns=tolerance,
                bytes=info["bytes"], input_sha256=fingerprint(info))


def open_data(folder, task, train, valid, smoke):
    folder = Path(folder)
    info = read(folder/"prepared.json")
    if (info["symbol"] != task["symbol"] or info["smoke"] != smoke
            or (not smoke and info["fold"] != task["fold"])):
        raise ValueError("training population identity mismatch")
    result = []
    for part, days in (("train", train), ("valid", valid)):
        subset = info[part]
        if [r["day"] for r in subset["days"]] != list(days):
            raise ValueError("training population date mismatch")
        result.append({k: np.load(folder/part/f"{k}.npy", mmap_mode="r")[:subset["rows"]]
                       for k in subset["fields"]})
    return info, *result
