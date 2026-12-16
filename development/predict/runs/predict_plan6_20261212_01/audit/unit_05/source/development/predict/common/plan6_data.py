"""Shared past-only feature partitions; labels are a separate keyed artifact."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .labels import forward_labels
from .market import NS, HORIZONS
from .plan6_features import Context, read_trade_day, feature_blocks, cross_features, assemble, schema, sequence_schema
from .plan6_registry import feature_groups
from .plan6_sampling import sample_rows
from .plan6_storage import digest, fingerprint, json_new, PartitionWriter, verify_partition

LAGS = (500, 1000, 3000)
TOLERANCES = {"IM": (.1, .2, .4, .8, 1, 1), "ETF": (.3, .6, 1.2, 2.4, 3.082, 3.08)}


def cache_contract(root):
    files = [Path(__file__), *[Path(__file__).with_name(name+".py") for name in
             ("plan6_features", "plan6_sampling", "features", "market", "labels", "plan6_storage")]]
    return {"code": {str(p.relative_to(root)): digest(p) for p in files},
            "features": {s: schema(s, "P4") for s in ("IM", "ETF")},
            "sequences": {s: sequence_schema(s) for s in ("IM", "ETF")},
            "lags_ms": list(LAGS), "tolerances_seconds": {k: list(v) for k, v in TOLERANCES.items()},
            "input_dtype": "float64", "train_sequence_dtype": "float64",
            "training_anchor_cutoff": "2024-12-31"}


def paths(run, schema_hash, symbol, day):
    return (Path(run)/"shared_cache"/schema_hash/symbol/day,
            Path(run)/"indices"/schema_hash/symbol/day)


def build_day(task):
    root, run, schema_hash, symbol, day, sources = task
    root, run = Path(root), Path(run)
    other = "ETF" if symbol == "IM" else "IM"
    for s in (symbol, other):
        if digest(root/"data"/s/f"{day}.parquet") != sources[s]:
            raise ValueError("raw source changed before cache build")
    identity = {"schema_hash": schema_hash, "symbol": symbol, "day": day, "source_sha256": sources}
    features_path, labels_path = paths(run, schema_hash, symbol, day)
    complete_features = (features_path/"complete.json").exists()
    complete_labels = (labels_path/"complete.json").exists()
    if complete_features:
        verify_partition(features_path, identity)
    if complete_labels:
        verify_partition(labels_path, identity)
    if complete_features and complete_labels:
        return {"symbol": symbol, "day": day, "reused": True}
    own, _ = read_trade_day(root/"data"/symbol/f"{day}.parquet", symbol)
    donor, _ = read_trade_day(root/"data"/other/f"{day}.parquet", other)
    values, label_values, sequence_values = [], [], []
    ready_counts, anchor_counts = [], []
    from .plan6_features import sequence_batch
    for s, ds in zip(own, donor, strict=True):
        ctx, dc = Context(s), Context(ds, 1)
        blocks, observed, ready = feature_blocks(ctx)
        rows = np.flatnonzero(ready)
        anchors = sample_rows(s.ts, ready, symbol, day, s.session_id) if day <= "2024-12-31" else np.empty(0, int)
        keys = {"timestamp_ns": s.ts[rows], "session_id": np.full(len(rows), s.session_id, np.int8),
                "contract": s.contract[rows].astype(str), "raw_row": rows.astype(np.int32),
                "anchor": np.isin(rows, anchors)}
        f5 = {lag: cross_features(ctx, dc, lag) for lag in LAGS}
        blocks[5], observed[5] = f5[1000]
        x, seen = assemble(symbol, "P4", blocks, observed)
        values.append({**keys, "x": x[rows], "observed": seen[rows],
                       **{f"f5_{lag}": f5[lag][0][rows] for lag in (500, 3000)},
                       **{f"f5_observed_{lag}": f5[lag][1][rows] for lag in (500, 3000)}})
        sequence, sequence_seen = sequence_batch(ctx, anchors) if len(anchors) else (
            np.empty((0, 61 if symbol == "IM" else 21, 12 if symbol == "IM" else 28)),
            np.empty((0, 61 if symbol == "IM" else 21, 12 if symbol == "IM" else 28), bool))
        sequence_values.append({"sequence": sequence, "observed": sequence_seen,
                                "timestamp_ns": s.ts[anchors], "session_id": np.full(len(anchors), s.session_id, np.int8)})
        # Labels cannot affect keys, readiness, anchors, or input construction above.
        end = int(np.datetime64(day, "ns").astype(np.int64))+86400*NS-1
        label = forward_labels(s, {str(h): round(e*NS) for h, e in zip(HORIZONS[symbol], TOLERANCES[symbol])}, end)
        label_values.append({**{k: keys[k] for k in ("timestamp_ns", "session_id", "contract")},
            **{k: label[k][rows] for k in ("target_ticks", "valid_mask", "target_time_ns", "matched_time_ns",
                                          "alignment_delay_ns", "invalid_reason")}})
        ready_counts.append(len(rows))
        anchor_counts.append(len(anchors))
    combine = lambda parts: {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    inputs, seqs, labels = combine(values), combine(sequence_values), combine(label_values)
    key_hash = fingerprint({key: inputs[key].tolist() for key in ("timestamp_ns", "session_id", "contract")})
    if not complete_features:
        with PartitionWriter(features_path, identity) as writer:
            writer.npz("features.npz", inputs)
            writer.npz("anchor_sequences.npz", seqs)
            writer.commit({"key_hash": key_hash, "ready_counts": ready_counts, "anchor_counts": anchor_counts})
    if not complete_labels:
        with PartitionWriter(labels_path, identity) as writer:
            writer.npz("labels.npz", labels)
            writer.commit({"key_hash": key_hash, "feature_manifest_sha256": digest(features_path/"complete.json")})
    return {"symbol": symbol, "day": day, "ready_counts": ready_counts, "anchor_counts": anchor_counts, "reused": False}


def load_partition(folder, name, identity=None):
    meta = verify_partition(folder, identity)
    with np.load(Path(folder)/meta["attempt"]/name, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}, meta


def load_day(run, schema_hash, symbol, day, pack, lag_ms=1000, labels=False, anchors=False, sequences=False):
    fp, lp = paths(run, schema_hash, symbol, day)
    data, fm = load_partition(fp, "features.npz")
    if fm["identity"]["schema_hash"] != schema_hash or fm["identity"]["symbol"] != symbol or fm["identity"]["day"] != day:
        raise ValueError("feature partition identity mismatch")
    names = schema(symbol, "P4")
    columns = [names.index(name) for name in schema(symbol, "P2" if pack == "flat_P2" else pack)]
    if 5 in feature_groups(symbol, pack) and lag_ms != 1000:
        if lag_ms not in LAGS:
            raise ValueError("unregistered lag")
        data["x"][:, -8:] = data[f"f5_{lag_ms}"]
        data["observed"][:, -8:] = data[f"f5_observed_{lag_ms}"]
    data["x"], data["observed"] = data["x"][:, columns], data["observed"][:, columns]
    for key in list(data):
        if key.startswith("f5_"):
            del data[key]
    if labels:
        lab, lm = load_partition(lp, "labels.npz", fm["identity"])
        if lm["key_hash"] != fm["key_hash"] or lm["feature_manifest_sha256"] != digest(fp/"complete.json"):
            raise ValueError("feature/label key manifest mismatch")
        for key in ("timestamp_ns", "session_id", "contract"):
            np.testing.assert_array_equal(lab[key], data[key])
        data.update({key: value for key, value in lab.items() if key not in data})
    if anchors:
        selected = data["anchor"]
        data = {key: value[selected] for key, value in data.items()}
        if sequences:
            seq, _ = load_partition(fp, "anchor_sequences.npz", fm["identity"])
            for key in ("timestamp_ns", "session_id"):
                np.testing.assert_array_equal(seq[key], data[key])
            data["sequence"], data["sequence_observed"] = seq["sequence"], seq["observed"]
    elif sequences:
        raise ValueError("full evaluation sequences must be generated lazily")
    return data


def build_cache(root, run, audit, start, end, workers=2):
    root, run = Path(root).resolve(), Path(run).resolve()
    contract = cache_contract(root)
    schema_hash = fingerprint(contract)
    schemas = run/"schemas"
    schemas.mkdir(parents=True, exist_ok=True)
    contract_path = schemas/f"{schema_hash}.json"
    if not contract_path.exists():
        json_new(contract_path, contract)
    elif json.loads(contract_path.read_text()) != contract:
        raise ValueError("schema hash collision")
    audited = [json.loads(line) for line in (Path(audit)/"days.jsonl").read_text().splitlines()]
    source_hashes = {(r["symbol"], r["day"]): r["sha256"] for r in audited}
    tasks = [(str(root), str(run), schema_hash, r["symbol"], r["day"],
              {symbol: source_hashes[symbol, r["day"]] for symbol in ("IM", "ETF")})
             for r in audited if start <= r["day"] <= end]
    output = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(build_day, tasks, chunksize=1):
            output.append(result)
            if len(output) % 20 == 0:
                print(json.dumps({"cache_days": len(output), "total": len(tasks)}), flush=True)
    return {"schema_hash": schema_hash, "days": len(output), "start": start, "end": end,
            "partitions": output, "data_audit_sha256": digest(Path(audit)/"complete.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--start", default="2022-07-22")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--receipt", type=Path, required=True)
    args = p.parse_args()
    result = build_cache(args.root, args.run, args.audit, args.start, args.end, args.workers)
    json_new(args.receipt, result)
    print(json.dumps({k: v for k, v in result.items() if k != "partitions"}), flush=True)


if __name__ == "__main__":
    main()
