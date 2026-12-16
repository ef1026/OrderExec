"""Independent prediction and fixed Oracle execution experiments from plan/plan1.md."""
import argparse
import os
from pathlib import Path
import resource
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[name] = "1"


def worker(root, run_id, task_path):
    from common.artifacts import read_json, write_json
    task = read_json(task_path)
    kind, device = task.pop("kind"), task.pop("device", "cpu")
    started = time.monotonic()
    if kind == "dataset_day":
        from common.dataset import day_dataset
        result = day_dataset(root, run_id, **task)
    elif kind == "oracle_day":
        from method.oracle_executor.experiment import run_day
        result = run_day(root, run_id, **task)
    elif kind == "prepare_input":
        from common.preprocessing import prepare_input
        result = prepare_input(root, run_id, **task)
    elif kind == "train_model":
        from common.training import train_model
        result = train_model(root, run_id, device=device, **task)
    elif kind == "evaluate_model":
        from common.prediction_evaluation import evaluate_model
        result = evaluate_model(root, run_id, **task)
    else:
        raise ValueError(kind)
    write_json(Path(task_path).with_suffix(".result.json"), {"task": task, "kind": kind, "result": result,
               "elapsed_seconds": time.monotonic()-started, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "freeze-alignment", "reuse-alignment", "verify", "smoke", "worker",
                        "build-prediction-data", "train-predictors", "evaluate-prediction", "freeze-models",
                        "run-oracle", "freeze-execution", "report"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--methods", nargs="+", choices=["ridge", "mlp"], default=["ridge", "mlp"])
    parser.add_argument("--split", choices=["model_validation", "execution_validation", "final_evaluation"])
    parser.add_argument("--fills", nargs="+", choices=["queue", "cross"], default=["queue", "cross"])
    parser.add_argument("--task", type=Path)
    parser.add_argument("--source-run-id")
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        parser.error("run-id must contain only letters, digits, underscore or hyphen")
    if args.source_run_id and not args.source_run_id.replace("_", "").replace("-", "").isalnum():
        parser.error("source-run-id must contain only letters, digits, underscore or hyphen")
    root = Path(__file__).resolve().parents[2]
    from common.resources import run_jobs
    scheduler = lambda tasks: run_jobs(root, args.run_id, tasks)
    if args.command in ("preflight", "freeze-alignment"):
        from common.p0 import preflight, freeze_alignment
        {"preflight": preflight, "freeze-alignment": freeze_alignment}[args.command](root, args.run_id)
    elif args.command == "reuse-alignment":
        if not args.source_run_id:
            parser.error("reuse-alignment requires --source-run-id")
        from common.recovery import reuse_alignment
        reuse_alignment(root, args.run_id, args.source_run_id)
    elif args.command == "worker":
        if args.task is None:
            parser.error("worker requires --task")
        worker(root, args.run_id, args.task)
    elif args.command == "verify":
        from common.validation import verify
        verify(root, args.run_id)
    elif args.command == "smoke":
        from common.validation import smoke
        smoke(root, args.run_id, lambda rid, tasks: run_jobs(root, rid, tasks))
    else:
        from common.validation import formal_guard
        formal_guard(root, args.run_id)
        if args.command == "build-prediction-data":
            from common.dataset import build_data
            build_data(root, args.run_id, scheduler)
        elif args.command == "train-predictors":
            from common.training import train_predictors
            train_predictors(root, args.run_id, args.methods, scheduler)
        elif args.command == "evaluate-prediction":
            if args.split not in ("model_validation", "final_evaluation"):
                parser.error("prediction evaluation needs model_validation or final_evaluation")
            from common.prediction_evaluation import evaluate_prediction
            evaluate_prediction(root, args.run_id, args.split, scheduler)
        elif args.command == "freeze-models":
            from common.training import freeze_models
            freeze_models(root, args.run_id)
        elif args.command == "run-oracle":
            if args.split not in ("execution_validation", "final_evaluation"):
                parser.error("Oracle needs execution_validation or final_evaluation")
            from method.oracle_executor.experiment import run_experiment
            run_experiment(root, args.run_id, args.split, args.fills, scheduler)
        elif args.command == "freeze-execution":
            from method.oracle_executor.experiment import freeze_execution
            freeze_execution(root, args.run_id)
        elif args.command == "report":
            from common.reporting import report
            report(root, args.run_id)


if __name__ == "__main__":
    main()
