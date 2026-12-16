import json,os,sys
from pathlib import Path
RUN=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_02'
sys.path.insert(0,str(RUN/'source'))
import numpy as np
from development.predict.common.plan6_model_io import FrozenGroup
from development.predict.common.plan6_data import load_day
from development.predict.common.plan6_predict import output_hashes
from development.predict.common.plan6_storage import digest,json_new
context=json.loads((RUN/'context.json').read_text())
task=next(t for t in json.loads((RUN/'registry.json').read_text()) if t['task_id']=='27d2a8851734bc9f47b84e67')
folder=RUN/'models'/task['task_id']/'inner_fit'
group=FrozenGroup(folder,'cpu')
data=load_day(context['cache_run'],context['schema_hash'],'IM',context['calendars']['IM'][0],task['pack'],1000)
inputs={k:data[k][:1024] for k in ('x','observed')}
original=sorted(os.sched_getaffinity(0))
a=group.predict(inputs,context['schema_hash'])
limited=set(original[:4])
for thread in Path('/proc/self/task').iterdir():
 try:os.sched_setaffinity(int(thread.name),limited)
 except ProcessLookupError:pass
b=group.predict(inputs,context['schema_hash'])
for k in a:np.testing.assert_array_equal(a[k],b[k])
record={'passed':True,'task_id':task['task_id'],'rows':1024,'model_manifest_sha256':digest(folder/'complete.json'),
 'prediction_hash_before':output_hashes(a),'prediction_hash_after':output_hashes(b),'initial_cpu_count':len(original),'limited_cpu_count':4,
 'new_fits':0,'labels_read':False,'all_worker_threads_affinity_only':True}
json_new(RUN/'audit/affinity_equivalence_01.json',record)
print(json.dumps(record))
