"""Task-local training populations and full-day streamed inner validation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .plan6_data import load_day, load_partition, paths
from .plan6_features import schema, sequence_schema, read_trade_day, Context, sequence_batch
from .plan6_preprocessing import RobustInputs, TargetScale, binary_columns
from .plan6_registry import NEURAL, SEQUENCE
from .plan6_sampling import history_policy, normalize_weights
from .plan6_fit_neural import ArrayPopulation
from .plan6_losses import Objective
from .plan6_storage import digest


def selected_rows(valid, mode, horizon):
    if valid.ndim != 2 or valid.shape[1] != 6:
        raise ValueError("six horizon validity required")
    if mode in ("T0-I", "T0-J"):
        if (mode == "T0-I") != (horizon is not None):
            raise ValueError("complete-label independent/shared horizon mismatch")
        return valid.all(axis=1)
    if mode == "T2":
        if horizon is not None:
            raise ValueError("masked target must be shared")
        return valid.any(axis=1)
    if mode in ("T1", "T3", "T4"):
        if horizon is None:
            raise ValueError("independent target requires horizon")
        return valid[:, horizon]
    raise ValueError(mode)


def target_columns(data, horizon):
    columns = slice(None) if horizon is None else slice(horizon, horizon+1)
    return data["target_ticks"][:, columns], data["valid_mask"][:, columns]


def anchor_data(run, schema_hash, symbol, dates, pack, lag_ms, sequences):
    parts = []
    for day in dates:
        data = load_day(run, schema_hash, symbol, day, pack, lag_ms, labels=True, anchors=True, sequences=sequences)
        keep = ["x", "observed", "target_ticks", "valid_mask", "timestamp_ns", "session_id", "contract", "matched_time_ns"]
        if sequences:
            keep += ["sequence", "sequence_observed"]
        parts.append({**{k: data[k] for k in keep}, "day": np.full(len(data["x"]), day, dtype="U10")})
    if not parts:
        raise ValueError("no training days")
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


@dataclass
class PreparedTraining:
    family: str
    symbol: str
    pack: str
    mode: str
    horizon: int | None
    input_scaler: RobustInputs | None
    sequence_scaler: RobustInputs | None
    target_scaler: TargetScale
    arrays: dict
    provenance: dict

    @property
    def uses_sequence(self):
        return self.family in SEQUENCE or self.pack == "flat_P2"

    def inputs(self, data):
        dtype = np.float32 if self.family in NEURAL else np.float64
        x = data["x"] if self.input_scaler is None else self.input_scaler.transform(data["x"], data["observed"], dtype)
        sequence = None
        if self.uses_sequence:
            sequence = self.sequence_scaler.transform(data["sequence"], data["sequence_observed"], dtype)
            if self.pack == "flat_P2":
                x = np.column_stack([sequence.reshape(len(x), -1), x])
                sequence = None
        return x, sequence

    def population(self):
        return ArrayPopulation(**self.arrays)

    def record(self):
        return {"family": self.family, "symbol": self.symbol, "pack": self.pack, "mode": self.mode,
                "horizon_index": self.horizon, "target_scaling": self.target_scaler.record(),
                "input_scaling": None if self.input_scaler is None else self.input_scaler.record(),
                "sequence_scaling": None if self.sequence_scaler is None else self.sequence_scaler.record(),
                "table_columns": schema(self.symbol, self.pack),
                "sequence_columns": sequence_schema(self.symbol) if self.uses_sequence else None,
                "input_order": "sequence_oldest_to_newest_then_table" if self.pack == "flat_P2" else "table_with_optional_sequence",
                **self.provenance}


def prepare_training(run, schema_hash, symbol, calendar, family, pack, mode, window,
                     horizon=None, lag_ms=1000, smoke=False):
    calendar = sorted(calendar)
    chosen = calendar[-126:] if window == "W1" else calendar[-252:] if window == "W2" else calendar
    seq = family in SEQUENCE or pack == "flat_P2"
    data = anchor_data(run, schema_hash, symbol, chosen, pack, lag_ms, seq)
    keep, weight = history_policy(calendar, data["day"], window, minimum_days=1 if smoke else 126)
    keep &= selected_rows(data["valid_mask"], mode, horizon)
    end = int(np.datetime64(calendar[-1], "ns").astype(np.int64))+86400*1_000_000_000-1
    if np.any(data["matched_time_ns"][data["valid_mask"]] > end):
        raise ValueError("training label exceeds actual fit cutoff")
    weight = normalize_weights(weight[keep])
    data = {key: value[keep] for key, value in data.items()}
    y, valid = target_columns(data, horizon)
    target = TargetScale.fit(y, valid)
    scale_inputs = family in NEURAL or family == "ridge"
    table_scaler = RobustInputs.fit(data["x"], data["observed"], binary_columns(schema(symbol, pack))) if scale_inputs else None
    seq_scaler = RobustInputs.fit(data["sequence"], data["sequence_observed"], binary_columns(sequence_schema(symbol))) if seq else None
    provenance = {"schema_hash": schema_hash, "window": window, "calendar_days": len(calendar), "used_days": chosen,
                  "fit_rows": len(y), "smoke": smoke, "training_end": calendar[-1], "lag_ms": lag_ms,
                  "feature_manifests": {day: digest(paths(run, schema_hash, symbol, day)[0]/"complete.json") for day in chosen},
                  "label_manifests": {day: digest(paths(run, schema_hash, symbol, day)[1]/"complete.json") for day in chosen},
                  "input_statistics_population": "actual_fit_rows_before_time_weights",
                  "validation_population": "complete_labels" if mode.startswith("T0") else "per_horizon_or_union"}
    prepared = PreparedTraining(family, symbol, pack, mode, horizon, table_scaler, seq_scaler, target, {}, provenance)
    x, sequence = prepared.inputs(data)
    prepared.arrays = {"x": x, "y": target.transform(y, valid, amplitude=mode == "T3"),
                       "valid": valid, "weight": weight, "sequence": sequence}
    return prepared


class StreamingValidation:
    def __init__(self, root, run, schema_hash, dates, prepared):
        self.root, self.run, self.schema_hash = Path(root), Path(run), schema_hash
        self.dates, self.prepared = sorted(dates), prepared
        self._objective = None
        self.size = 0

    def objective(self, mode):
        if mode != self.prepared.mode:
            raise ValueError("validation objective mismatch")
        if self._objective is None:
            targets, masks = [], []
            for day in self.dates:
                _, lp = paths(self.run, self.schema_hash, self.prepared.symbol, day)
                data, _ = load_partition(lp, "labels.npz")
                rows = selected_rows(data["valid_mask"], mode, self.prepared.horizon)
                y, valid = target_columns(data, self.prepared.horizon)
                targets.append(self.prepared.target_scaler.transform(y[rows], valid[rows], amplitude=mode == "T3"))
                masks.append(valid[rows])
            y, valid = np.concatenate(targets), np.concatenate(masks)
            self.size = len(y)
            self._objective = Objective.fit(mode, torch.as_tensor(y, dtype=torch.float32),
                torch.as_tensor(valid), torch.ones(len(y), dtype=torch.float32))
        return self._objective

    def batches(self, batch_size, order=None):
        if order is not None:
            raise ValueError("validation must be chronological")
        p = self.prepared
        observed_count = 0
        for day in self.dates:
            data = load_day(self.run, self.schema_hash, p.symbol, day, p.pack,
                            p.provenance["lag_ms"], labels=True)
            rows = np.flatnonzero(selected_rows(data["valid_mask"], p.mode, p.horizon))
            contexts = None
            if p.uses_sequence:
                sessions, _ = read_trade_day(self.root/"data"/p.symbol/f"{day}.parquet", p.symbol)
                contexts = {s.session_id: Context(s) for s in sessions}
            for start in range(0, len(rows), batch_size):
                ix = rows[start:start+batch_size]
                batch = {key: value[ix] for key, value in data.items()}
                if contexts is not None:
                    length, channels = (61, 12) if p.symbol == "IM" else (21, 28)
                    seq = np.empty((len(ix), length, channels))
                    seen = np.empty(seq.shape, bool)
                    for sid, ctx in contexts.items():
                        selected = batch["session_id"] == sid
                        if selected.any():
                            seq[selected], seen[selected] = sequence_batch(ctx, batch["raw_row"][selected])
                    batch["sequence"], batch["sequence_observed"] = seq, seen
                x, seq = p.inputs(batch)
                y, valid = target_columns(batch, p.horizon)
                y = p.target_scaler.transform(y, valid, amplitude=p.mode == "T3")
                observed_count += len(ix)
                yield {"x": x, "sequence": seq, "y": y, "valid": valid, "weight": np.ones(len(ix), np.float32)}
        if self._objective is not None and observed_count != self.size:
            raise ValueError("validation population changed")


def evaluation_scale(run, schema_hash, symbol, calendar):
    """Common W0 scale, independent of candidate input/target/window selection."""
    data = anchor_data(run, schema_hash, symbol, sorted(calendar), "P0", 1000, False)
    return TargetScale.fit(data["target_ticks"], data["valid_mask"])
