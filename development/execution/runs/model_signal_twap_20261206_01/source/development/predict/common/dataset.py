"""Daily causal feature construction and shared chronological prediction datasets."""
from pathlib import Path
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .artifacts import shared, read_json, write_json, config_fingerprint, stage_guard, splits, sha
from .features import GROUPS, LAMBDAS, DIMS, config_name, feature_matrix, kernel
from .labels import forward_labels
from .market import NS, HORIZONS, read_day


def raw_configs(symbol):
    return [(g, lam) for g in GROUPS[symbol] for lam in (LAMBDAS if g == "E1" else (0.,))]


def sample_rows(ts, valid, symbol, day, sid):
    rows = np.flatnonzero(valid)
    if len(rows) < 1000:
        return rows
    start = 34200 if sid == 0 else 46800
    end = 41400 if sid == 0 else (54000 if symbol == "IM" else 53820)
    midnight = int(np.datetime64(day, "ns").astype(np.int64))
    bins = np.minimum(999, ((ts[rows]-midnight-start*NS)*1000//((end-start)*NS)))
    rng = np.random.default_rng(np.random.SeedSequence([0, 0 if symbol == "IM" else 1,
                                                       int(day.replace("-", "")), sid]))
    boundaries = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1])+1, len(rows)]
    return np.asarray([rows[rng.integers(a, b)] for a, b in zip(boundaries[:-1], boundaries[1:])])


def day_dataset(root, run_id, symbol, day, split):
    out = shared(root, run_id)/"datasets"/symbol/split/"days"
    out.mkdir(parents=True, exist_ok=True)
    target = out/f"{day}.npz"
    if target.exists():
        raise FileExistsError(target)
    policy = read_json(shared(root, run_id)/"alignment_policy.json")["tolerance_ns"][symbol]
    configs = raw_configs(symbol)
    xs = {config_name(g, l): [] for g, l in configs}
    ys, times, matched, session_ids, contracts = [], [], [], [], []
    counts = []
    for s in read_day(Path(root)/"data"/symbol/f"{day}.parquet", symbol)[0]:
        k = kernel(s)
        labels = forward_labels(s, policy)
        matrices = {}
        common = k["valid"] & labels["valid_mask"].all(axis=1)
        for group, decay in configs:
            x, valid, columns = feature_matrix(s, group, decay, k)
            common &= valid
            matrices[config_name(group, decay)] = x
        rows = sample_rows(s.ts, common, symbol, day, s.session_id) if split == "train" else np.flatnonzero(common)
        counts.append({"symbol": symbol, "day": day, "split": split, "session_id": s.session_id,
                       "raw_session_rows": len(s.ts), "history_valid": int(k["valid"].sum()),
                       "six_labels_valid": int(labels["valid_mask"].all(axis=1).sum()),
                       "common_valid": int(common.sum()), "selected": len(rows)})
        for name, x in matrices.items():
            xs[name].append(x[rows])
        ys.append(labels["target_ticks"][rows])
        times.append(s.ts[rows])
        matched.append(labels["matched_time_ns"][rows])
        session_ids.append(np.full(len(rows), s.session_id, np.int8))
        contracts.append(s.contract[rows].astype(str))
    data = {name: np.concatenate(arrays) for name, arrays in xs.items()}
    data.update(y=np.concatenate(ys), timestamp_ns=np.concatenate(times), matched_time_ns=np.concatenate(matched),
                session_id=np.concatenate(session_ids), contract=np.concatenate(contracts))
    np.savez_compressed(target, **data)
    write_json(target.with_suffix(".json"), {"counts": counts, "sha256": sha(target),
               "source_sha256": sha(Path(root)/"data"/symbol/f"{day}.parquet"),
               "config_fingerprint": config_fingerprint(root, run_id)})
    return {"symbol": symbol, "day": day, "split": split, "rows": len(data["y"])}


def consolidate(root, run_id, symbol, split):
    folder = shared(root, run_id)/"datasets"/symbol/split
    paths = sorted((folder/"days").glob("*.npz"))
    sizes = [sum(c["selected"] for c in read_json(p.with_suffix(".json"))["counts"]) for p in paths]
    n = sum(sizes)
    if not n:
        raise ValueError(f"no rows: {symbol}/{split}")
    shapes = {config_name(g, d): (n, DIMS[g]) for g, d in raw_configs(symbol)}
    shapes.update(y=(n, 6), timestamp_ns=(n,), matched_time_ns=(n, 6), session_id=(n,))
    arrays = {k: np.lib.format.open_memmap(folder/f"{k}.npy", mode="w+", shape=shape,
               dtype=np.float64 if k == "y" or k.startswith("E") else np.int64) for k, shape in shapes.items()}
    records = []
    index_writer = None
    offset = 0
    for p, size in zip(paths, sizes):
        with np.load(p, allow_pickle=False) as data:
            for key, array in arrays.items():
                array[offset:offset+size] = data[key]
            rows = {"symbol": [symbol]*size, "day": [p.stem]*size, "split": [split]*size,
                    "contract": data["contract"], "session_id": data["session_id"],
                    "timestamp_ns": data["timestamp_ns"], "row_index": np.arange(offset, offset+size)}
            for j, h in enumerate(HORIZONS[symbol]):
                rows[f"matched_ns_{h}"] = data["matched_time_ns"][:, j]
            table = pa.table(rows)
            if size:
                if index_writer is None:
                    index_writer = pq.ParquetWriter(folder/"sample_index.parquet", table.schema)
                index_writer.write_table(table)
            records.append({"day": p.stem, "start": offset, "stop": offset+size,
                            "source_sha256": sha(p)})
            offset += size
    for a in arrays.values():
        a.flush()
    if index_writer:
        index_writer.close()
    write_json(folder/"manifest.json", {"symbol": symbol, "split": split, "rows": n, "days": records,
               "horizons": list(HORIZONS[symbol]), "config_fingerprint": config_fingerprint(root, run_id),
               "files_sha256": {p.name: sha(p) for p in folder.glob("*.npy")}})
    return n


def write_common_index(paths, target):
    """Keep six matched times with explicit horizons instead of symbol-specific column names."""
    if Path(target).exists():
        raise FileExistsError(target)
    writer = None
    total = 0
    try:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=65536):
                table = pa.Table.from_batches([batch])
                symbol = table["symbol"][0].as_py()
                assert set(table["symbol"].to_pylist()) == {symbol}
                hs = HORIZONS[symbol]
                matched = np.column_stack([table[f"matched_ns_{h}"].to_numpy() for h in hs])
                common = table.select(["symbol", "day", "split", "contract", "session_id", "timestamp_ns", "row_index"])
                for name, values in (("horizons_seconds", np.tile(hs, (len(table), 1))), ("matched_time_ns", matched)):
                    common = common.append_column(name, pa.FixedSizeListArray.from_arrays(pa.array(values.ravel(), type=pa.int64()), 6))
                if writer is None:
                    writer = pq.ParquetWriter(target, common.schema)
                writer.write_table(common)
                total += len(common)
    finally:
        if writer is not None:
            writer.close()
    if not total:
        raise ValueError("shared sample index has no rows")
    return total


def build_data(root, run_id, scheduler):
    out = stage_guard(root, run_id)
    todo = []
    for symbol in GROUPS:
        for split, (start, end) in splits(root).items():
            if split == "execution_validation":
                continue
            paths = sorted(p for p in (Path(root)/"data"/symbol).glob("*.parquet") if start <= p.stem <= end)
            for p in paths:
                todo.append({"kind": "dataset_day", "symbol": symbol, "day": p.stem, "split": split})
    scheduler(todo)
    counts = []
    for symbol in GROUPS:
        for split in ("train", "model_validation", "final_evaluation"):
            n = consolidate(root, run_id, symbol, split)
            counts.append({"symbol": symbol, "split": split, "rows": n})
    index_rows = write_common_index(sorted((out/"datasets").glob("*/*/sample_index.parquet")), out/"sample_index.parquet")
    assert index_rows == sum(r["rows"] for r in counts)
    all_counts = [row for p in (out/"datasets").glob("*/*/days/*.json") for row in read_json(p)["counts"]]
    pq.write_table(pa.Table.from_pylist(all_counts), out/"prediction_sample_counts.parquet")
    write_json(out/"datasets_complete.json", {"counts": counts, "config_fingerprint": config_fingerprint(root, run_id)})


def load_arrays(root, run_id, symbol, split, group, decay):
    folder = shared(root, run_id)/"datasets"/symbol/split
    raw_decay = decay if group == "E1" else 0.
    return (np.load(folder/f"{config_name(group, raw_decay)}.npy", mmap_mode="r"),
            np.load(folder/"y.npy", mmap_mode="r"), read_json(folder/"manifest.json"))
