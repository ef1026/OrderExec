"""Engineering validation of timing paths, without fitting or historical labels."""
import json
from pathlib import Path
import sys

RUN=Path(__file__).resolve().parents[1]
SOURCE=RUN/"audit/unit_07/source"
sys.path.insert(0,str(SOURCE))
from development.predict.common.plan6_latency import measure_task
from development.predict.common.plan6_storage import digest,fingerprint,json_new,verify_partition
from development.predict.common.plan6_registry import NEURAL


def main():
    output=RUN/"audit/latency_pipeline_01"
    output.mkdir(exist_ok=False)
    (output/"models").mkdir()
    manifest=json.loads((RUN/"audit/unit_07/code_manifest.json").read_text())
    assert all(digest(SOURCE/name)==sha for name,sha in manifest.items())
    context={**json.loads((RUN/"audit/pipeline_probe_01/context.json").read_text()),"output_run":str(output),"code_hash":fingerprint(manifest),"smoke":True}
    tasks=[]
    source_hashes={}
    for name,families in (("pipeline_probe_01",("mlp","gru","extra_trees")),("calibration_pipeline_01",("catboost",))):
        source=RUN/"audit"/name
        chosen=[t for t in json.loads((source/"registry.json").read_text()) if t["family"] in families]
        for task in chosen:
            (output/"models"/task["task_id"]).symlink_to(source/"models"/task["task_id"],target_is_directory=True)
            source_hashes[task["task_id"]]=digest(source/"models"/task["task_id"]/"outer_refit/complete.json")
        tasks.extend(chosen)
    assert len(tasks)==4
    json_new(output/"context.json",context)
    json_new(output/"registry.json",tasks)
    json_new(output/"purpose.json",{"new_training":0,"formal_coverage_credit":False,"labels_read":False,"day":"2022-07-22","source_snapshot":str(SOURCE)})
    results=[]
    for task in tasks:
        result=measure_task(context,task,"outer_refit","2022-07-22","cuda:0" if task["family"] in NEURAL else "cpu")
        assert digest(output/"models"/task["task_id"]/"outer_refit/complete.json")==source_hashes[task["task_id"]]
        item={"task_id":task["task_id"],"family":task["family"],"measurements":result["measurements"],"all_repeat_predictions_exact":result["all_repeat_predictions_exact"]}
        results.append(item)
        print(json.dumps(item),flush=True)
    json_new(output/"complete.json",{"passed":len(results)==4,"results":results,"new_training":0,"source_model_manifests_unchanged":True})


if __name__=="__main__":
    main()
