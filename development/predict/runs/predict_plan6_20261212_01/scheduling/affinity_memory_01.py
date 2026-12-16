"""Bound CPU execution of owned formal workers without editing frozen science code."""
import json,os,sys,time
from pathlib import Path
run=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_02'
scheduler=json.loads((run/'scheduling/scheduler.lock').read_text())['pid']

def command(pid):
 try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
 except FileNotFoundError:return []

def is_owned(pid,action):
 cmd=command(pid)
 return b'development.predict.run_plan6' in cmd and action.encode() in cmd and str(run).encode() in cmd

assert is_owned(scheduler,'schedule')
original=sorted(os.sched_getaffinity(scheduler))
assert len(original)>=24
pool=original[:24]
slots=[set(pool[k:k+4]) for k in range(0,24,4)]
path=run/'scheduling/affinity_01.jsonl'
stream=path.open('x')
def record(value):
 stream.write(json.dumps({'time_ns':time.time_ns(),**value})+'\n');stream.flush()
record({'action':'begin','scheduler_pid':scheduler,'original_allowed_cpus':original,'worker_cpu_limit':4,
 'worker_slots':[sorted(s) for s in slots],'reason':'Bound CatBoost default prediction thread pools; registered model parameters unchanged',
 'code_path':str(Path(__file__).resolve())})
# New workers inherit a bounded pool even before their first controller sample.
for thread in (Path('/proc')/str(scheduler)/'task').iterdir():
 os.sched_setaffinity(int(thread.name),set(pool))
assigned={}
while is_owned(scheduler,'schedule'):
 children=(Path('/proc')/str(scheduler)/'task'/str(scheduler)/'children').read_text().split()
 live={int(pid) for pid in children if is_owned(int(pid),'worker')}
 for pid in list(assigned):
  if pid not in live:
   record({'action':'release','pid':pid,'slot':assigned.pop(pid)})
 for pid in sorted(live):
  if pid not in assigned:
   free=[i for i in range(len(slots)) if i not in assigned.values()]
   if not free:raise RuntimeError('Worker concurrency exceeds frozen six-slot affinity budget')
   assigned[pid]=free[0]
   record({'action':'assign','pid':pid,'slot':free[0],'cpus':sorted(slots[free[0]]),'previous_allowed_cpus':sorted(os.sched_getaffinity(pid))})
  changed=0
  try:
   for thread in (Path('/proc')/str(pid)/'task').iterdir():
    try:
     tid=int(thread.name)
     if os.sched_getaffinity(tid)!=slots[assigned[pid]]:
      os.sched_setaffinity(tid,slots[assigned[pid]]);changed+=1
    except ProcessLookupError:pass
  except FileNotFoundError:continue
  if changed:record({'action':'apply','pid':pid,'thread_count_changed':changed})
 time.sleep(1)
record({'action':'scheduler_exited'});stream.close()
