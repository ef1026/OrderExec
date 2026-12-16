"""Six-horizon fit orchestration with explicit inner-selection/refit dependencies."""
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from .plan6_registry import NEURAL, dimensions, task_identity
from .plan6_population import prepare_training, StreamingValidation
from .plan6_fit_neural import fit_neural
from .plan6_trees import fit_branch, FORESTS
from .plan6_model_io import predict_transformed
from .plan6_storage import PartitionWriter, verify_partition, json_new, digest
from ..method.extra_trees.plan6_quantiles import LeafDistribution
from ..method.ridge.plan6_model import fit_branch as fit_ridge, resolve_alpha


def fit_tree_models(task, prepared, validation, selected=None, smoke=False):
    family, mode = task["family"], task["mode"]
    x, y, w = (prepared.arrays[k] for k in ("x", "y", "weight"))
    if validation is not None:
        batches = list(validation.batches(65536))
        vx, vy = (np.concatenate([b[key] for b in batches]) for key in ("x", "y"))
        vw = np.ones(len(vx))
    else:
        vx = vy = vw = None
    if y.shape[1] == 1:
        y = y[:, 0]
        if vy is not None:
            vy = vy[:, 0]
    models, histories, choices = {}, {}, {}
    early = selected is None
    cap = 20 if smoke else 400 if family in FORESTS else 2000

    def fit(name, objective, tx=x, ty=y, tw=w, ex=vx, ey=vy, ew=vw, **kwargs):
        rounds = cap if early or family in FORESTS else selected[name]["rounds"]
        if not early and (rounds is None or rounds < 1):
            raise ValueError(f"refit branch {name} lacks an inner-selected round count")
        model, info = fit_branch(family, task["config"], task["seed"], objective, tx, ty, tw,
            (ex, ey, ew) if early else None, rounds=rounds, early_stopping=early, **kwargs)
        models[name], histories[name] = model, info
        choices[name] = {"rounds": int(info["best_rounds"]), "actual_fits": 1}
        return model

    if mode == "T3":
        classes = np.sign(y).astype(int)+1
        present = np.unique(classes)
        models["present_classes"] = present
        vclasses = np.sign(vy).astype(int)+1 if early else None
        if len(present) > 1:
            if early:
                known = np.isin(vclasses, present)
                if not known.any():
                    raise ValueError("no known validation class for direction early stopping")
                fit("classifier", "classification", ty=np.searchsorted(present, classes),
                    ex=vx[known], ey=np.searchsorted(present, vclasses[known]), ew=vw[known], classes=len(present))
                histories["classifier"]["validation_unseen_class_count"] = int((~known).sum())
                histories["classifier"]["early_stop_note"] = "Unseen-class logloss is a constant; known-class loss has the same minimizing iteration."
            else:
                fit("classifier", "classification", ty=np.searchsorted(present, classes), classes=len(present))
        else:
            choices["classifier"] = {"rounds": None, "actual_fits": 0, "constant_class": int(present[0])}
        for name, category in (("up", 2), ("down", 0)):
            tr = classes == category
            if tr.any():
                va = vclasses == category if early else None
                if early and not va.any():
                    raise ValueError(f"no validation population for {name} early stopping")
                fit(name, "regression", tx=x[tr], ty=abs(y[tr]), tw=w[tr]/w[tr].mean(),
                    ex=vx[va] if early else None, ey=abs(vy[va]) if early else None, ew=vw[va] if early else None)
            else:
                choices[name] = {"rounds": None, "actual_fits": 0, "constant_amplitude": 0.}
    elif mode == "T4" and family in FORESTS:
        model = fit("regression", "regression")
        models["leaf_distribution"] = LeafDistribution.fit(model, x, y, w)
        histories["leaf_distribution"] = models["leaf_distribution"].audit
    elif mode == "T4":
        for quantile in (.1, .5, .9):
            fit(str(quantile), "quantile", quantile=quantile)
    else:
        fit("regression", {"T0-J": "joint", "T2": "masked"}.get(mode, "regression"))
    return models, histories, choices


def fit_member(context, task, stage, horizon, training_dates, validation_dates, evaluation_std, selected=None):
    """A member is one horizon or one shared network/tree; selected never uses outer labels."""
    if stage not in ("inner_fit", "outer_refit", "final_fit"):
        raise ValueError(stage)
    early = stage == "inner_fit"
    if early != (selected is None) or (not early and validation_dates):
        raise ValueError("refit cannot early-stop or receive evaluation dates")
    name = "joint" if horizon is None else f"h{horizon}"
    folder = Path(context["output_run"])/"models"/task["task_id"]/stage/name
    identity = {"task": task_identity(task), "stage": stage, "horizon_index": horizon,
                "schema_hash": context["schema_hash"], "code_hash": context["code_hash"],
                "environment_hash": context["environment_hash"], "data_hash": context["data_hash"],
                "training_dates": training_dates, "validation_dates": validation_dates,
                "selected": selected, "device": context["device"], "smoke": context["smoke"]}
    if (folder/"complete.json").exists():
        return verify_partition(folder, identity)
    started = time.monotonic()
    with PartitionWriter(folder, identity) as writer:
        p = prepare_training(context["cache_run"], context["schema_hash"], task["symbol"], training_dates,
            task["family"], task["pack"], task["mode"], task["window"], horizon=horizon,
            lag_ms=task["lag_ms"] or 1000, smoke=context["smoke"])
        validation = StreamingValidation(context["root"], context["cache_run"], context["schema_hash"], validation_dates, p) if early else None
        json_new(writer.path/"preprocessing.json", p.record())
        family, mode = task["family"], task["mode"]
        present = None
        if family in NEURAL:
            o = 6 if horizon is None else 5 if mode == "T3" else 3 if mode == "T4" else 1
            population = p.population()
            if mode == "T3":
                present = population.objective(mode).present.numpy().tolist()
            models, history = fit_neural(family, task["config"], task["seed"], mode, population, validation,
                dimensions(task["symbol"], task["pack"]), 12 if task["symbol"] == "IM" else 28, o,
                device=context["device"], epochs=(2 if context["smoke"] else 50) if early else selected["network"]["epochs"],
                early_stopping=early, microbatch_size=context.get("microbatch_size"))
            choices = {"network": {"epochs": history["best_epoch"], "actual_fits": 1}}
            checkpoint = {"state_dict": {k: v.detach().cpu() for k, v in models.state_dict().items()},
                          "family": family, "d": dimensions(task["symbol"], task["pack"]),
                          "c": 12 if task["symbol"] == "IM" else 28, "o": o, "config": task["config"]}
            torch.save(checkpoint, writer.path/"model.pt")
            complexity = {"parameter_count": history["parameter_count"], "tree_nodes": 0}
        elif family == "ridge":
            ridge_choice = None if early else selected["ridge"].get("identity")
            if not early and ridge_choice is None:
                ridge_choice = max(selected["ridge"]["identity_candidates"], key=lambda item: resolve_alpha(item, len(p.arrays["x"])))
            model, history = fit_ridge(p.arrays["x"], p.arrays["y"], p.arrays["weight"], validation,
                target_std=p.target_scaler.std[0], evaluation_std=evaluation_std[horizon],
                selection=ridge_choice)
            models = {"regression": model}
            choices = {"ridge": {"identity": history["selection"], "actual_fits": len(history["candidate_history"]) if early else 1}}
            joblib.dump(models, writer.path/"models.joblib", compress=3)
            complexity = {"parameter_count": int(model.coef_.size+np.asarray(model.intercept_).size), "tree_nodes": 0}
        else:
            models, history, choices = fit_tree_models(task, p, validation, selected, context["smoke"])
            joblib.dump(models, writer.path/"models.joblib", compress=3)
            nodes = 0
            for model in models.values():
                if hasattr(model, "estimators_"):
                    nodes += sum(tree.tree_.node_count for tree in model.estimators_)
                elif family == "lightgbm" and hasattr(model, "booster_"):
                    nodes += sum(2*t["num_leaves"]-1 for t in model.booster_.dump_model()["tree_info"])
                elif family == "catboost" and hasattr(model, "get_tree_leaf_counts"):
                    nodes += int((2*model.get_tree_leaf_counts()-1).sum())
                elif family == "xgboost" and hasattr(model, "get_booster"):
                    nodes += len(model.get_booster().trees_to_dataframe())
            complexity = {"parameter_count": 0, "tree_nodes": nodes}
        fields = (["mean_ticks", "probabilities", "amplitude_ticks"] if mode == "T3" else
                  ["raw_quantile_ticks", "quantile_ticks"] if mode == "T4" else ["mean_ticks"])
        contract = {"family": family, "mode": mode, "present_classes": present,
                    "output_fields": {key: {"units": "probability" if key == "probabilities" else "ticks",
                        "dtype": "float32" if key == "probabilities" and family in NEURAL else "float64"} for key in fields},
                    "horizon_index": horizon,
                    "schema_hash": context["schema_hash"], "complexity": complexity}
        json_new(writer.path/"model_contract.json", contract)
        json_new(writer.path/"selection.json", choices)
        json_new(writer.path/"parameters_history.json", history)
        # Full checkpoint comparison uses transformed training probes only; no future fields enter inference.
        x = p.arrays["x"][:128]
        seq = None if p.arrays["sequence"] is None else p.arrays["sequence"][:128]
        outputs = predict_transformed(models, family, mode, x, seq, p.target_scaler, present, context["device"])
        writer.npz("reload_probe.npz", {"x": x, **({"sequence": seq} if seq is not None else {}), **outputs})
        if family in NEURAL:
            loaded = torch.load(writer.path/"model.pt", map_location="cpu", weights_only=True)
            from .plan6_neural import build
            restored = build(loaded["family"], loaded["d"], loaded["c"], loaded["o"], loaded["config"]).to(context["device"])
            restored.load_state_dict(loaded["state_dict"])
        else:
            restored = joblib.load(writer.path/"models.joblib")
        checked = predict_transformed(restored, family, mode, x, seq, p.target_scaler, present, context["device"])
        for key, value in outputs.items():
            if not np.isfinite(value).all():
                raise ValueError("nonfinite fitted output")
            np.testing.assert_array_equal(value, checked[key])
        return writer.commit({"selection": choices, "complexity": complexity, "fit_rows": len(p.arrays["x"]),
                              "seconds": time.monotonic()-started, "reload_exact": True})


def fit_group(context, task, stage, training_dates, validation_dates, evaluation_std, selections=None):
    horizons = [None] if task["mode"] in ("T0-J", "T2") else list(range(6))
    group = Path(context["output_run"])/"models"/task["task_id"]/stage
    members = {}
    for h in horizons:
        name = "joint" if h is None else f"h{h}"
        meta = fit_member(context, task, stage, h, training_dates, validation_dates, evaluation_std,
                          None if selections is None else selections[name])
        members[name] = {"manifest_sha256": digest(group/name/"complete.json"), "selection": meta["selection"],
                         "complexity": meta["complexity"]}
    identity = {"task": task_identity(task), "stage": stage, "code_hash": context["code_hash"],
                "environment_hash": context["environment_hash"], "data_hash": context["data_hash"],
                "schema_hash": context["schema_hash"], "members": {k: v["manifest_sha256"] for k, v in members.items()},
                "training_dates": training_dates, "validation_dates": validation_dates, "smoke": context["smoke"]}
    if (group/"complete.json").exists():
        verify_partition(group, identity)
    else:
        with PartitionWriter(group, identity) as writer:
            json_new(writer.path/"members.json", {"task": task, "members": members,
                     "evaluation_std": np.asarray(evaluation_std).tolist()})
            writer.commit({"model_members": len(members), "actual_fit_count": sum(
                item["actual_fits"] for member in members.values() for item in member["selection"].values())})
    return {name: member["selection"] for name, member in members.items()}
