"""Two engineering dates only; historical reference comparison without new fits."""
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[1]
SOURCE = RUN.parents[3]
sys.path.insert(0, str(SOURCE))
from development.predict.common.plan6_legacy import reference_inventory, evaluate_references
from development.predict.common.plan6_population import evaluation_scale
from development.predict.common.plan6_storage import digest, fingerprint, json_new


def main():
    import torch
    torch.set_num_threads(2)
    output=RUN/"audit/memory_legacy_01"
    output.mkdir(exist_ok=False)
    (output/"predictions").mkdir()
    (output/"models").mkdir()
    (output/"scales").mkdir()
    manifest={str(p.relative_to(SOURCE)):digest(p) for p in (SOURCE/"development/predict").rglob("*.py") if "runs" not in p.parts}
    assert all(digest(SOURCE/name)==sha for name,sha in manifest.items())
    old=RUN/"audit/pipeline_probe_01"
    context={**json.loads((old/"context.json").read_text()), "output_run":str(output), "code_hash":fingerprint(manifest), "smoke":True, "prediction_storage":"memory"}
    tasks=[]
    for name, families in (("pipeline_probe_01", ("mlp", "ridge")), ("calibration_pipeline_01", ("catboost", "mlp"))):
        source=RUN/"audit"/name
        chosen=[t for t in json.loads((source/"registry.json").read_text()) if t["family"] in families]
        tasks.extend(chosen)
        for task in chosen:
            (output/"predictions"/task["task_id"]).symlink_to(RUN/"audit/memory_predictions_01/predictions"/task["task_id"], target_is_directory=True)
            (output/"models"/task["task_id"]).symlink_to(source/"models"/task["task_id"], target_is_directory=True)
    assert len(tasks)==4
    dates=["2022-07-22", "2022-07-25"]
    for symbol in ("IM", "ETF"):
        scale=evaluation_scale(context["cache_run"], context["schema_hash"], symbol, dates)
        json_new(output/"scales"/f"{symbol}_final_fit.json", {"scale":scale.record(), "dates":dates, "engineering_only":True})
    compatibility=RUN/"audit/references_isolated_01/complete.json"
    inventory=reference_inventory(context["root"], compatibility)
    json_new(output/"context.json", context)
    json_new(output/"registry.json", tasks)
    json_new(output/"inventory.json", inventory)
    json_new(output/"purpose.json", {"new_training":0, "final_period_labels_read":False, "formal_coverage_credit":False,
        "dates":dates, "source_snapshot":str(SOURCE), "new_model_predictions_are_read_only_references":True})
    result=evaluate_references(context, tasks, {s:{"engineering_evaluation":dates} for s in ("IM", "ETF")}, inventory)
    assert result["historical_models"]==8 and result["comparisons"]==16
    assert reference_inventory(context["root"], compatibility)==inventory
    receipt={"passed":True,"historical_models":8,"new_model_groups":4,"comparisons":16,"days_per_symbol":2,
        "new_training":0,"source_artifacts_unchanged":True,"comparison_manifest_sha256":digest(output/"metrics/legacy_comparison/complete.json")}
    json_new(output/"complete.json",receipt)
    print(json.dumps(receipt),flush=True)


if __name__ == "__main__":
    main()
