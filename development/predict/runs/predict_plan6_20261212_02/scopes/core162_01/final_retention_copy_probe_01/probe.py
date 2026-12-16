from pathlib import Path
import sys,shutil,time
root=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent;run=root/"development/predict/runs/predict_plan6_20261212_02";scope=run/"scopes/core162_01"
sys.path[:0]=[str(scope/"post_delivery_tools_02/source"),str(run/"retention/source")]
from plan6_retention import read,new_json,sha,fingerprint
from run_with_retention import initialize
import plan6_final_retention as retention
runner,strict,context=initialize(run)
probe=scope/"final_retention_copy_probe_01";ledger=probe/"retention";ledger.mkdir(parents=True,exist_ok=False)
try:
 sources=[];members={};tasks=[]
 for family,weight in (("mlp","model.pt"),("lightgbm","models.joblib")):
  found=None
  for task in read(scope/"registry.json"):
   if task["family"]!=family or (run/"completed"/(task["task_id"]+".json")).exists():continue
   for marker in (run/"models"/task["task_id"]).glob("*/*/complete.json"):
    meta=read(marker)
    if weight in meta["files"] and (marker.parent/meta["attempt"]/weight).exists():
     found=marker.parent;break
   if found is not None:break
  if found is None:raise ValueError("No live immutable member for "+family)
  original=strict(found);key="copy_probe_"+family;target=probe/"models"/key/"final_fit/h0"
  target.mkdir(parents=True);shutil.copy2(found/"complete.json",target/"complete.json")
  shutil.copytree(found/original["attempt"],target/original["attempt"])
  strict(target);strict(found)
  source={"path":str(found),"manifest_sha256":sha(found/"complete.json"),"weight":weight,
          "weight_sha256":sha(found/original["attempt"]/weight),"source_task":task}
  sources.append(source)
  members[str(target.relative_to(probe/"models"))]={"manifest_sha256":sha(target/"complete.json"),"attempt":original["attempt"],"removed":{weight:original["files"][weight]}}
  tasks.append({"task_id":key,"fold":"final","copy_probe_only":True})
 new_json(probe/"source_copies.json",{"sources":sources,"new_training_performed":False,"formal_final_tasks_created":False})
 record={"protocol":retention.PROTOCOL,"source_sha256":sha(retention.__file__),"tasks":tasks,"members":members,
         "protected_sha256":{str(probe/"source_copies.json"):sha(probe/"source_copies.json")},"probe_only":True}
 new_json(ledger/"authorization.json",{"record":record,"record_sha256":fingerprint(record)})
 result=retention.retire(probe,ledger,retention.validate_record(ledger),strict)
 assert result["final_groups"]==2 and not result["checkpoint_loadable"]
 for relative in members:
  path=probe/"models"/relative
  retention.final_partition(probe,path,strict,record)
  try:strict(path)
  except FileNotFoundError:pass
  else:raise AssertionError("Strict checkpoint load incorrectly accepted missing weight")
 assert retention.retire(probe,ledger,record,strict)==result
 for source in sources:
  path=Path(source["path"]);m=strict(path)
  assert sha(path/"complete.json")==source["manifest_sha256"]
  assert sha(path/m["attempt"]/source["weight"])==source["weight_sha256"]
 new_json(probe/"complete.json",{"passed":True,"actual_copied_members":2,"formats":["model.pt","models.joblib"],
     "formal_tasks_trained_or_deleted":0,"source_models_unchanged":True,"strict_missing_checkpoint_rejected":True,
     "metadata_and_repeat_verified":True,"tools_manifest_sha256":sha(scope/"post_delivery_tools_02/source_manifest.json"),
     "copy_retirement_sha256":sha(ledger/"complete.json"),"production_final_retirement_enabled":False})
 print(read(probe/"complete.json"),flush=True)
except Exception as error:
 new_json(probe/f"failure_{time.time_ns()}.json",{"error":repr(error),"formal_models_not_deleted":True});raise

