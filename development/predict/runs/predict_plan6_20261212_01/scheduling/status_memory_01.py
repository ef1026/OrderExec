import json,time
from pathlib import Path
from datetime import datetime,timezone
run=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_02'
tasks={t['task_id']:t for t in json.loads((run/'registry.json').read_text())}
files=sorted((run/'scheduling').glob('resources_*.jsonl'))
r=json.loads(files[-1].read_text().strip().splitlines()[-1])
obs=r['observations']
status={'observed_at_utc':datetime.now(timezone.utc).isoformat(),'run':str(run),'scheduler':json.loads((run/'scheduling/scheduler.lock').read_text()),'resource_sample_time_ns':r['time_ns'],
 'completed':len(list((run/'completed').glob('*.json'))),'expected':len(tasks),'pending':r['pending'],'failures':r['failures'],
 'active':[{'task_id':k,**{f:tasks[k][f] for f in ('family','symbol','mode','fold','pack','config')},'gpu_index':r['physical_gpu_assignment'][k],**obs['workers'][k]} for k in r['active']],
 'worker_rss_sum_gib':obs['worker_rss_sum_bytes']/1024**3,'ram_reserved_gib':r['ram_reserved_bytes']/1024**3,'data1_free_gib':r['data1_free_bytes']/1024**3,
 'prediction_storage':json.loads((run/'context.json').read_text())['prediction_storage'],'gpus':obs.get('gpus',[])}
print(json.dumps(status,indent=2))
