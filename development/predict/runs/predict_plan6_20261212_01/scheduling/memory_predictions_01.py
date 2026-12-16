import json,sys,resource,time,shutil
from pathlib import Path
import numpy as np
import torch
RUN=Path(__file__).resolve().parents[1];ROOT=RUN.parents[3];sys.path.insert(0,str(ROOT))
from development.predict.common.plan6_predict import evaluate_group,output_hashes
from development.predict.common.plan6_storage import verify_partition,digest,json_new,fingerprint
from development.predict.common.plan6_registry import NEURAL
from development.predict.common.plan6_neural import seed_everything
out=RUN/'audit/memory_predictions_01';out.mkdir(exist_ok=False);(out/'models').mkdir()
code={str(p.relative_to(ROOT)):digest(p) for pattern in ['common/plan6_*.py','method/*/plan6_*.py'] for p in (ROOT/'development/predict').glob(pattern)}
json_new(out/'code_manifest.json',code)
for name in code:
 target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
results=[]
for source_name in ['pipeline_probe_01','calibration_pipeline_01']:
 source=RUN/'audit'/source_name
 tasks=json.loads((source/'registry.json').read_text())
 context={**json.loads((source/'context.json').read_text()),'output_run':str(out),'prediction_storage':'memory','code_hash':fingerprint(code)}
 for task in tasks:
  (out/'models'/task['task_id']).symlink_to(source/'models'/task['task_id'],target_is_directory=True)
  context['device']='cuda:0' if task['family'] in NEURAL else 'cpu'
  seed_everything(task['seed']);torch.set_num_threads(2);torch.cuda.reset_peak_memory_stats()
  baseline=verify_partition(source/'metrics'/task['task_id']/'engineering_evaluation')
  dates=baseline['identity']['dates'];scale=baseline['identity']['evaluation_scale']
  result=evaluate_group(context,task,'outer_refit','engineering_evaluation',dates,scale)
  for day in dates:
   a=source/'predictions'/task['task_id']/'engineering_evaluation'/task['symbol']/day
   b=out/'predictions'/task['task_id']/'engineering_evaluation'/task['symbol']/day
   am,bm=verify_partition(a),verify_partition(b)
   assert 'outputs.npz' not in bm['files']
   with np.load(a/am['attempt']/'outputs.npz',allow_pickle=False) as arrays:
    assert output_hashes({k:arrays[k] for k in arrays.files})==bm['output_hashes']
   old=json.loads((a/am['attempt']/'statistics.json').read_text());new=json.loads((b/bm['attempt']/'statistics.json').read_text())
   old.pop('calibration',None)
   assert old==new
  r={'task_id':task['task_id'],'family':task['family'],'symbol':task['symbol'],'mode':task['mode'],'prediction_hashes_exact':True,'daily_statistics_exact':True,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()}
  results.append(r);print(json.dumps(r),flush=True)
record={'passed':len(results)==14,'cases':results,'prediction_npz_count':len(list((out/'predictions').rglob('*.npz'))),'stored_prediction_statistics_bytes':sum(p.stat().st_size for p in (out/'predictions').rglob('*') if p.is_file()),'formal_coverage_credit':False}
assert record['prediction_npz_count']==0
json_new(out/'complete.json',record)
