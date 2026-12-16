"""Prespecified development-only one-SE axes and fixed final round mappings."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .plan6_registry import FAMILIES, NEURAL, registrations, dimensions, task_id
from .plan6_storage import verify_partition, digest, fingerprint, json_new


def score_days(seed_days, scale, indices=None):
    counts = np.asarray([day["mean"]["count"] for day in seed_days[0]], float)
    sse = []
    for days in seed_days:
        if [d["day"] for d in days] != [d["day"] for d in seed_days[0]]:
            raise ValueError("seed dates differ")
        if [d["key_hash"] for d in days] != [d["key_hash"] for d in seed_days[0]]:
            raise ValueError("seed sample keys differ")
        np.testing.assert_array_equal(counts, [day["mean"]["count"] for day in days])
        sse.append([day["mean"]["sse"] for day in days])
    sse = np.mean(sse, axis=0)
    if indices is None:
        return float(np.mean(sse.sum(0)/counts.sum(0)/np.asarray(scale)**2))
    result = []
    for start in range(0, len(indices), 50):
        ix = indices[start:start+50]
        result.extend(np.mean(sse[ix].sum(1)/counts[ix].sum(1)/np.asarray(scale)**2, axis=1))
    return np.asarray(result)


def choose_axis(candidates, axis):
    """Each candidate has three folds of three individual-seed daily losses."""
    if axis not in ("config", "pack", "mode", "window") or not candidates:
        raise ValueError("unregistered or empty selection axis")
    rows = []
    reference = candidates[0]
    for candidate in candidates:
        if len(candidate["folds"]) != 3:
            raise ValueError("three completed development folds required")
        scores = []
        for fold, reference_fold in zip(candidate["folds"], reference["folds"], strict=True):
            if len(fold["seed_days"]) != 3:
                raise ValueError("three completed seeds required for family selection")
            keys = [(d["day"], d["key_hash"], d["mean"]["count"]) for d in fold["seed_days"][0]]
            expected = [(d["day"], d["key_hash"], d["mean"]["count"]) for d in reference_fold["seed_days"][0]]
            if keys != expected or fold["scale"] != reference_fold["scale"]:
                raise ValueError("candidate evaluation populations or scales differ")
            scores.append(score_days(fold["seed_days"], fold["scale"]))
        rows.append({"value": candidate["value"], "score": float(np.mean(scores)), "fold_scores": scores,
                     "complexity": candidate["complexity"], "rounds": candidate["rounds"], "input_dim": candidate["input_dim"]})
    best = min(range(len(rows)), key=lambda i: (rows[i]["score"], rows[i]["value"]))
    rng = np.random.default_rng(0)
    draws = []
    for fold in candidates[best]["folds"]:
        n = len(fold["seed_days"][0])
        if n < 2:
            raise ValueError("insufficient development days for standard error")
        indices = rng.integers(0, n, (2000, n), dtype=np.int32)
        draws.append(score_days(fold["seed_days"], fold["scale"], indices))
    standard_error = float(np.mean(draws, axis=0).std(ddof=1))
    eligible = [row for row in rows if row["score"] <= rows[best]["score"]+standard_error]
    if axis == "config":
        priority = lambda row: (row["complexity"], row["rounds"], row["value"])
    elif axis == "pack":
        priority = lambda row: (row["input_dim"], row["value"])
    elif axis == "mode":
        priority = lambda row: (row["complexity"], ["T1", "T0-I", "T0-J", "T2", "T3"].index(row["value"]))
    else:
        priority = lambda row: ["W0", "W2", "W1", "W4", "W3"].index(row["value"])
    return {"chosen": min(eligible, key=priority)["value"], "best_score_candidate": rows[best]["value"],
            "best_score": rows[best]["score"], "standard_error": standard_error,
            "eligible": [r["value"] for r in eligible], "candidates": rows,
            "bootstrap": {"draws": 2000, "seed": 0, "unit": "day_within_fold", "fold_weights": "equal", "seed_weights": "equal"}}


def member_records(run, task, stage):
    folder = Path(run)/"models"/task["task_id"]/stage
    meta = verify_partition(folder)
    record = json.loads((folder/meta["attempt"]/"members.json").read_text())
    if record["task"] != task:
        raise ValueError("selection model task identity mismatch")
    for name, item in record["members"].items():
        if digest(folder/name/"complete.json") != item["manifest_sha256"]:
            raise ValueError("selection model member fingerprint differs")
        verify_partition(folder/name)
    return record


def final_round_mapping(tasks, records, family, symbol, config, mode):
    candidates = [t for t in tasks if t["family"] == family and t["symbol"] == symbol and t["config"] == config
                  and t["mode"] == mode and t["pack"] == "P2" and t["window"] == "W0"]
    fallback = False
    if not candidates:
        fallback = True
        candidates = [t for t in tasks if t["family"] == family and t["symbol"] == symbol and t["config"] == "A"
                      and t["mode"] == mode and t["pack"] == "P2" and t["window"] == "W0"]
    if len(candidates) != (3 if family == "ridge" else 9):
        raise ValueError("incomplete registered source for final iteration mapping")
    members = [records[t["task_id"]]["members"] for t in candidates]
    choices = {}
    for name in members[0]:
        choices[name] = {}
        branches = set().union(*(m[name]["selection"] for m in members))
        for branch in sorted(branches):
            source = [m[name]["selection"][branch] for m in members if branch in m[name]["selection"]]
            if family == "ridge":
                identities = [item["identity"] for item in source]
                counts = Counter(fingerprint(identity) for identity in identities)
                tied = [identity for identity in identities if counts[fingerprint(identity)] == max(counts.values())]
                # Strength depends on final n; keep ties explicit for final-row resolution.
                unique = {fingerprint(identity): identity for identity in tied}
                choices[name][branch] = {"identity_candidates": list(unique.values()), "actual_fits": 1}
            elif family in NEURAL:
                choices[name][branch] = {"epochs": min(50, math.ceil(np.median([item["epochs"] for item in source]))), "actual_fits": 1}
            else:
                rounds = [item["rounds"] for item in source if item["rounds"] is not None]
                choices[name][branch] = ({"rounds": 400 if family in ("extra_trees", "random_forest") else min(2000, math.ceil(np.median(rounds))), "actual_fits": 1}
                                        if rounds else source[0])
    return {"selected": choices, "fallback_same_family_target_A": fallback,
            "source_task_ids": [t["task_id"] for t in candidates]}


def final_calibration_mapping(run, tasks, mapping, seed, mode):
    if mode == "T4":
        return None
    sources = [task for task in tasks if task["task_id"] in mapping["source_task_ids"] and task["seed"] == seed]
    source = max(sources, key=lambda task: task["fold"])
    path = Path(run)/"metrics"/source["task_id"]/"calibration"
    meta = verify_partition(path)
    if meta["identity"]["task_id"] != source["task_id"] or meta["identity"]["population"] != "all_inner_ready_predictions":
        raise ValueError("final calibration source is not a frozen inner-prediction population")
    if max(meta["identity"]["dates"]) > "2024-12-31":
        raise ValueError("final calibration cannot use historical-review predictions")
    edges = np.asarray(meta["edges"])
    if edges.shape != (6, 9) or not np.isfinite(edges).all() or (np.diff(edges, axis=1) < 0).any():
        raise ValueError("invalid frozen calibration boundaries")
    return {"source_task_id": source["task_id"], "manifest_sha256": digest(path/"complete.json"),
            "edges": meta["edges"], "rule": "latest_development_fold_same_seed_from_frozen_round_mapping_sources",
            "interpretation": "Diagnostic bins inherited from the registered development route; final labels never determine bin boundaries."}


def select_development(run):
    run = Path(run)
    tasks = registrations()
    observations, inner = {}, {}
    for task in tasks:
        path = run/"metrics"/task["task_id"]/"outer_eval"
        meta = verify_partition(path)
        if meta["identity"]["task_id"] != task["task_id"]:
            raise ValueError("metric task mismatch")
        observations[task["task_id"]] = {
            "days": json.loads((path/meta["attempt"]/"days.json").read_text()),
            "scale": meta["identity"]["evaluation_scale"],
            "model": member_records(run, task, "outer_refit")}
        inner[task["task_id"]] = member_records(run, task, "inner_fit")
    selections, final = {}, []
    for symbol in ("IM", "ETF"):
        for family in FAMILIES:
            decisions = {}
            for axis, queue in (("config", "A"), ("pack", "B"), ("mode", "C"), ("window", "D")):
                subset = [t for t in tasks if t["symbol"] == symbol and t["family"] == family and queue in t["queues"]
                          and t["mode"] != "T4"]
                # W0 belongs to A/C rather than D in the deduplicated registration.
                if axis == "window":
                    subset += [t for t in tasks if t["symbol"] == symbol and t["family"] == family
                               and t["pack"] == "P2" and t["config"] == "A" and t["mode"] == "T1" and t["window"] == "W0"]
                candidates = []
                for value in sorted({t[axis] for t in subset}):
                    selected = [t for t in subset if t[axis] == value]
                    if len(selected) != 9:
                        raise ValueError("selection axis must contain exactly three folds by three seeds")
                    folds, complexity, rounds = [], [], []
                    for fold in (1, 2, 3):
                        fold_tasks = sorted([t for t in selected if t["fold"] == fold], key=lambda t: t["seed"])
                        obs = [observations[t["task_id"]] for t in fold_tasks]
                        if any(o["scale"] != obs[0]["scale"] for o in obs):
                            raise ValueError("seed evaluation scales differ")
                        folds.append({"scale": obs[0]["scale"], "seed_days": [o["days"] for o in obs]})
                        for o in obs:
                            complexity.append(sum(sum(m["complexity"].values()) for m in o["model"]["members"].values()))
                            rounds.append(sum((b.get("rounds") or b.get("epochs") or 0) for m in o["model"]["members"].values() for b in m["selection"].values()))
                    candidates.append({"value": value, "folds": folds, "complexity": float(np.mean(complexity)),
                                       "rounds": float(np.mean(rounds)), "input_dim": selected[0]["input_dim"]})
                decisions[axis] = choose_axis(candidates, axis)
            selections[f"{symbol}/{family}"] = decisions
            for purpose in ("mean", "quantile"):
                settings = {key: value["chosen"] for key, value in decisions.items()} if purpose == "mean" else {"config": "A", "pack": "P2", "mode": "T4", "window": "W0"}
                mapping = final_round_mapping(tasks, inner, family, symbol, settings["config"], settings["mode"])
                for seed in (0, 1, 2):
                    task = {"symbol": symbol, "family": family, **settings, "seed": seed, "fold": "final",
                            "lag_ms": 1000 if settings["pack"] == "P4" else None,
                            "sequence": family in ("tcn", "gru", "lstm", "transformer")}
                    task.update(task_id=task_id(task), input_dim=dimensions(symbol, settings["pack"]), purpose=purpose)
                    final.append({"task": task, "round_mapping": mapping,
                                  "calibration_mapping": final_calibration_mapping(run, tasks, mapping, seed, settings["mode"])})
        mapping = final_round_mapping(tasks, inner, "ridge", symbol, "A", "T1")
        task = {"symbol": symbol, "family": "ridge", "pack": "P2", "mode": "T1", "window": "W0", "config": "A",
                "seed": 0, "fold": "final", "lag_ms": None, "sequence": False}
        task.update(task_id=task_id(task), input_dim=dimensions(symbol, "P2"), purpose="reference")
        final.append({"task": task, "round_mapping": mapping,
                      "calibration_mapping": final_calibration_mapping(run, tasks, mapping, 0, "T1")})
    if len(final) != 134 or len({r["task"]["task_id"] for r in final}) != 134:
        raise ValueError("final registered group count mismatch")
    result = {"development_groups": len(tasks), "selection": selections, "final_groups": final,
              "metric_manifests": {t["task_id"]: digest(run/"metrics"/t["task_id"]/"outer_eval/complete.json") for t in tasks},
              "final_periods_used_for_selection": False}
    json_new(run/"selection.json", result)
    return result
