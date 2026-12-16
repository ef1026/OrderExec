"""Explicit, deduplicated plan6 research tasks; no fitting or evaluation side effects."""
import hashlib
import json
from collections import Counter

FAMILIES = ("lightgbm", "catboost", "xgboost", "extra_trees", "random_forest",
            "mlp", "residual_mlp", "tcn", "gru", "lstm", "transformer")
NEURAL = FAMILIES[5:]
SEQUENCE = ("tcn", "gru", "lstm", "transformer")
JOINT = ("catboost", "extra_trees", "random_forest", *NEURAL)
MASKED = ("catboost", *NEURAL)
FOLDS = {
    1: {"inner_train": ("2022-07-22", "2023-03-31"),
        "inner_valid": ("2023-04-01", "2023-06-30"),
        "outer_refit": ("2022-07-22", "2023-06-30"),
        "outer_eval": ("2023-07-01", "2023-12-31")},
    2: {"inner_train": ("2022-07-22", "2023-09-30"),
        "inner_valid": ("2023-10-01", "2023-12-31"),
        "outer_refit": ("2022-07-22", "2023-12-31"),
        "outer_eval": ("2024-01-01", "2024-06-30")},
    3: {"inner_train": ("2022-07-22", "2024-03-31"),
        "inner_valid": ("2024-04-01", "2024-06-30"),
        "outer_refit": ("2022-07-22", "2024-06-30"),
        "outer_eval": ("2024-07-01", "2024-12-31")},
}


def feature_groups(symbol, pack):
    if symbol not in ("IM", "ETF"):
        raise ValueError(symbol)
    if pack == "flat_P2":
        pack = "P2"
    base, _, omitted = pack.partition("-F")
    groups = {"P0": [0], "P1": [0, 1, 4], "P2": [0, 1, 2, 4],
              "P3": [0, 1, 2, 3, 4],
              "P4": [0, 1, 2, *([3] if symbol == "ETF" else []), 4, 5]}[base]
    if base == "P3" and symbol != "ETF":
        raise ValueError("IM has no deep-book feature pack")
    if omitted:
        if base != "P4" or int(omitted) not in groups or omitted == "0":
            raise ValueError(pack)
        groups = [g for g in groups if g != int(omitted)]
    return groups


def dimensions(symbol, pack):
    widths = [25 if symbol == "IM" else 65, 30, 25, 14, 4, 8]
    result = sum(widths[g] for g in feature_groups(symbol, pack))
    if pack == "flat_P2":
        result += 61*12 if symbol == "IM" else 21*28
    return result


def task_identity(task):
    keys = ("symbol", "family", "pack", "mode", "window", "config", "lag_ms",
            "fold", "seed", "sequence")
    return {k: task[k] for k in keys}


def task_id(task):
    encoded = json.dumps(task_identity(task), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:24]


def registrations():
    tasks = {}

    def add(queue, symbol, family, pack="P2", mode="T1", window="W0",
            config="A", lag_ms=1000, seeds=(0, 1, 2)):
        if pack == "P4-F5":
            pack = "P2" if symbol == "IM" else "P3"
        if 5 not in feature_groups(symbol, pack):
            lag_ms = None
        for fold in FOLDS:
            for seed in seeds:
                row = dict(symbol=symbol, family=family, pack=pack, mode=mode,
                           window=window, config=config, lag_ms=lag_ms, fold=fold,
                           seed=seed, sequence=family in SEQUENCE or pack == "flat_P2")
                key = task_id(row)
                if key in tasks:
                    if task_identity(tasks[key]) != row:
                        raise RuntimeError("task hash collision")
                    if queue not in tasks[key]["queues"]:
                        tasks[key]["queues"].append(queue)
                else:
                    tasks[key] = dict(row, task_id=key, owner_queue=queue,
                                      queues=[queue], input_dim=dimensions(symbol, pack))

    for symbol in ("IM", "ETF"):
        for family in FAMILIES:
            for config in "ABCD":
                add("A", symbol, family, config=config)
    for symbol in ("IM", "ETF"):
        packs = ("P0", "P1", "P2", "P4") if symbol == "IM" else ("P0", "P1", "P2", "P3", "P4")
        for family in FAMILIES:
            for pack in packs:
                add("B", symbol, family, pack=pack)
            for mode in ("T0-I", "T1", "T3", "T4"):
                add("C", symbol, family, mode=mode)
            if family in JOINT:
                add("C", symbol, family, mode="T0-J")
            if family in MASKED:
                add("C", symbol, family, mode="T2")
            for window in ("W1", "W2", "W3", "W4"):
                add("D", symbol, family, window=window)
            for group in ([1, 2, 4, 5] if symbol == "IM" else [1, 2, 3, 4, 5]):
                add("E", symbol, family, pack=f"P4-F{group}")
            for lag in (500, 3000):
                add("E", symbol, family, pack="P4", lag_ms=lag)
        add("flat_control", symbol, "mlp", pack="flat_P2")
        add("flat_control", symbol, "ridge", pack="flat_P2", seeds=(0,))
        for pack in packs:
            add("ridge_reference", symbol, "ridge", pack=pack, seeds=(0,))
    return list(tasks.values())


def verify_registry(tasks):
    counts = dict(Counter(t["owner_queue"] for t in tasks))
    expected = dict(A=792, B=693, C=882, D=792, E=1089,
                    flat_control=24, ridge_reference=27)
    if counts != expected or len({t["task_id"] for t in tasks}) != 4299:
        raise ValueError((counts, expected))
    for t in tasks:
        if t["task_id"] != task_id(t):
            raise ValueError("identity mismatch")
        if t["mode"] == "T2" and t["family"] not in MASKED:
            raise ValueError("unsupported masked task")
        if t["mode"] == "T0-J" and t["family"] not in JOINT:
            raise ValueError("unsupported shared task")
        if t["family"] == "ridge" and t["seed"] != 0:
            raise ValueError("duplicated deterministic baseline")
    return {"development_groups": len(tasks), "new_groups_by_queue": counts,
            "logical_fit_stages": len(tasks)*2, "final_groups_maximum": 134}
