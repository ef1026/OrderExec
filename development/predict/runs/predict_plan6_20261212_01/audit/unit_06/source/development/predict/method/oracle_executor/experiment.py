"""Fixed Oracle signal experiment using the unchanged original simulator."""
from dataclasses import asdict
from datetime import date
from pathlib import Path
import json
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import algos as A
import evaluate as E
from common.artifacts import read_json, write_json, shared, sha, stage_guard, splits
from common.market import HORIZONS, causal_state, read_day
from common.labels import forward_labels

CONFIG = {"interval": 15., "ttl": 15., "urgent": .2, "cooldown_seconds": 3.,
          "spread_cap_ticks": {"IM": 5., "ETF": 3.}, "take": 1,
          "signal_reduction": "mean_signed_available_horizons", "threshold": "half_current_spread",
          "twap": {"interval": 5., "ttl": 5., "urgent": .2},
          "minutes": 2., "stride": 5., "skip_open": 5., "latency_ms": 500, "cancel_ms": 500}
KEYS = ["symbol", "contract", "day", "nominal_start_ns", "actual_start_ns", "deadline_ns", "side", "quantity", "fill_mode"]


class OracleProvider:
    def __init__(self, sessions, tolerances):
        self.lookup = {}
        for s in sessions:
            labels = forward_labels(s, tolerances)
            ready = causal_state(s)["history_ready"]
            for i, ts in enumerate(s.ts):
                self.lookup[int(ts)] = (bool(ready[i]), labels["target_ticks"][i],
                                       labels["valid_mask"][i], labels["matched_time_ns"][i])

    def get(self, ts):
        return self.lookup.get(ts)


class SignalExecutorV1(A.BestLimit):
    def __init__(self, symbol, mode, provider=None):
        super().__init__(interval=15., ttl=15., urgent=.2)
        self.symbol, self.mode, self.provider = symbol, mode, provider
        self.spec = "oracle_v1" if mode == "oracle" else "signal_off_v1"
        self.hs = np.asarray(HORIZONS[symbol], np.int64)
        self.reset(None)

    def reset(self, order):
        self.last_cross = None
        self.logs = []

    def decide(self, state):
        child = super().decide(state)
        if self.mode == "off":
            return child
        t, o = state.tick, state.order
        row = {"timestamp_ns": t.ts, "remaining_seconds": (o.deadline-t.ts)/E.SEC,
               "history_ready": False, "eligible": False, "score": None, "spread_ticks": None,
               "available_horizons": [], "default_tif": None if child is None else child.tif,
               "default_quantity": 0 if child is None else child.quantity,
               "default_limit": None if child is None else child.limit,
               "unavailable_missing": 0, "unavailable_deadline": 0, "reason": "base_rule"}
        if child is not None and child.tif == "GTC" and child.quantity > 0:
            row["eligible"] = True
            record = self.provider.get(t.ts) if self.provider is not None else None
            if record is not None and record[0]:
                ready, y, valid, tau = record
                row["history_ready"] = ready
                nominal = self.hs*E.SEC <= o.deadline-t.ts
                actual = tau <= o.deadline
                mask = nominal & valid & actual
                row["unavailable_missing"] = int((~valid).sum())
                row["unavailable_deadline"] = int((~nominal | (valid & ~actual)).sum())
                row["available_horizons"] = self.hs[mask].tolist()
                if mask.any():
                    score = float(np.mean(o.sign*y[mask]))
                    spread = (t.asks[0][0]-t.bids[0][0])/o.tick
                    row.update(score=score, spread_ticks=spread, reason="passive_signal")
                    cooldown = self.last_cross is None or t.ts-self.last_cross >= 3*E.SEC
                    if score > 0 and score >= spread/2 and spread <= CONFIG["spread_cap_ticks"][self.symbol]+1e-9 and cooldown:
                        price, size = state.opposite[0]
                        q = min(child.quantity, size)//o.lot*o.lot
                        if q:
                            self.last_cross = t.ts
                            child = A.Child(int(q), price, "IOC", "forecast_ioc")
                            row["reason"] = "forecast_ioc"
                else:
                    row["reason"] = "no_available_horizon"
            else:
                row["reason"] = "history_not_ready"
        row.update(actual_tif=None if child is None else child.tif,
                   actual_quantity=0 if child is None else child.quantity,
                   actual_limit=None if child is None else child.limit)
        self.logs.append(row)
        return child


def output_dir(root, run_id, symbol, split, fill):
    return Path(root)/"development/predict/runs/oracle_executor/oracle_executor"/symbol/run_id/split/fill


def run_day(root, run_id, symbol, day, split, fill):
    folder = output_dir(root, run_id, symbol, split, fill)
    (folder/"daily").mkdir(parents=True, exist_ok=True)
    path = folder/"daily"/f"{day}.parquet"
    if path.exists():
        raise FileExistsError(path)
    inst = E.INSTRUMENTS[symbol]
    contract, sessions = E.load_day(symbol, date.fromisoformat(day))
    raw = read_day(Path(root)/"data"/symbol/f"{day}.parquet", symbol)[0]
    tolerance = read_json(shared(root, run_id)/"alignment_policy.json")["tolerance_ns"][symbol]
    provider = OracleProvider(raw, tolerance)
    oracle = SignalExecutorV1(symbol, "oracle", provider)
    off = SignalExecutorV1(symbol, "off")
    twap = A.Twap(**CONFIG["twap"])
    twap.spec = "twap"
    sim = E.Sim(latency_ms=500, cancel_ms=500, fill=fill)
    rows, logs, trajectories = [], [], []
    traced = set()
    skipped = 0
    midnight = int(np.datetime64(day, "ns").astype(np.int64))
    for sec, order, window, after in E.build(symbol, sessions, date.fromisoformat(day), 2., 5., 5., inst.quantity):
        if order is None:
            skipped += 1
            continue
        key = {"symbol": symbol, "contract": contract, "day": day, "nominal_start_ns": midnight+sec*E.SEC,
               "actual_start_ns": order.start, "deadline_ns": order.deadline, "side": order.side,
               "quantity": order.quantity, "fill_mode": fill}
        for algo in (twap, off, oracle):
            fills, children = E.simulate(order, window, algo, sim)
            metric = E.measure(order, inst, window, after, fills, children)
            rows.append({**key, "algo": algo.spec, **metric, "unfilled": order.quantity-metric["filled"]})
            if algo is oracle:
                logs.extend([{**key, **r} for r in oracle.logs])
            trace_key = (order.side, algo.spec)
            if trace_key not in traced:
                traced.add(trace_key)
                trajectories.append({**key, "algo": algo.spec, "order": asdict(order), "sim": asdict(sim),
                    "ticks": [{slot: getattr(t, slot) for slot in t.__slots__} for t in window], "fills": fills,
                    "children": [{slot: getattr(c, slot) for slot in c.__slots__} for c in children],
                    "metrics": metric})
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), path)
    else:
        write_json(path.with_suffix(".empty.json"), {"day": day, "skipped": skipped})
    (folder/"decisions").mkdir(exist_ok=True)
    if logs:
        pq.write_table(pa.Table.from_pylist(logs), folder/"decisions"/f"{day}.parquet")
    write_json(folder/"daily"/f"{day}.json", {"skipped": skipped, "parents_per_strategy": len(rows)//3,
                 "trajectories": trajectories, "source_sha256": sha(Path(root)/"data"/symbol/f"{day}.parquet")})
    return {"symbol": symbol, "day": day, "fill": fill, "parent_rows": len(rows)}


def prepare_config(root, run_id):
    stage_guard(root, run_id)
    path = Path(root)/"development/predict/configs/oracle_execution.json"
    if path.exists():
        assert read_json(path) == CONFIG, "executor config changed"
    else:
        write_json(path, CONFIG)
    return CONFIG


def run_experiment(root, run_id, split, fills, scheduler, days_override=None):
    prepare_config(root, run_id)
    if split == "final_evaluation":
        frozen = read_json(shared(root, run_id)/"execution_frozen.json")
        assert frozen["config"] == CONFIG
        assert frozen["algorithm_sha256"] == sha(__file__)
        assert frozen["baseline_algos_sha256"] == sha(ROOT/"algos.py")
        assert frozen["simulator_sha256"] == sha(ROOT/"evaluate.py")
        for p, expected in frozen["code_sha256"].items():
            assert sha(Path(root)/p) == expected, f"code changed since execution freeze: {p}"
    start, end = splits(root)[split]
    tasks = []
    for symbol in HORIZONS:
        days = sorted(p.stem for p in (Path(root)/"data"/symbol).glob("*.parquet") if start<=p.stem<=end)
        if days_override is not None:
            days = days_override[symbol]
        for fill in fills:
            for day in days:
                tasks.append({"kind": "oracle_day", "symbol": symbol, "day": day, "split": split, "fill": fill})
    scheduler(tasks)
    from .report import summarize_experiment
    return summarize_experiment(root, run_id, split, fills)


def freeze_execution(root, run_id):
    marker = shared(root, run_id)/"execution_validation_complete.json"
    assert marker.exists(), "validation execution report missing"
    write_json(shared(root, run_id)/"execution_frozen.json", {"config": CONFIG,
               "algorithm_sha256": sha(__file__), "validation_manifest_sha256": sha(marker),
               "baseline_algos_sha256": sha(ROOT/"algos.py"), "simulator_sha256": sha(ROOT/"evaluate.py"),
               "code_sha256": {str(p.relative_to(Path(root))): sha(p) for p in (Path(root)/"development/predict").rglob("*.py")}})
