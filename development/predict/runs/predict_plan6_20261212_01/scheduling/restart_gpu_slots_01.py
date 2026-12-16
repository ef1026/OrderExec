"""One recorded scheduler restart; frozen worker science and committed files stay intact."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent;RUN=ROOT/'development/predict/runs/predict_plan6_20261212_02'
ENG=RUN.parent/'predict_plan6_20261212_01';POLICY=RUN/'scheduling/runtime_policy_01.json'
sys.path.insert(0,str(ROOT))
from development.predict.run_plan6 import verify_static,verify_code,host_memory,gpu_available,validate_completed
from development.predict.common.plan6_storage import digest,json_new
GIB=1024**3

def process(pid):
 try:
  p=Path('/proc')/str(pid)
  if p.stat().st_uid!=os.getuid():raise RuntimeError('Process belongs to another user')
  a=(p/'stat').read_text().rsplit(')',1)[1].split()
  return {'state':a[0],'start_ticks':int(a[19]),'cmdline':(p/'cmdline').read_bytes().split(b'\0')}
 except (FileNotFoundError,ProcessLookupError):return None

def signal_owned(pid,sig,needle):
 p=process(pid)
 if p is None:return
 if needle.encode() not in p['cmdline']:raise RuntimeError('Owned-process identity changed')
 os.kill(pid,sig)

verify_static(RUN);context=json.loads((RUN/'context.json').read_text());assert verify_code(RUN)==context['code_hash']
proof=json.loads((RUN/'audit/runtime_slots_tests_01.json').read_text())
assert proof['passed'] and proof['scheduler_source_sha256']==digest(ROOT/'development/predict/run_plan6.py')
policy=json.loads(POLICY.read_text());assert policy['base_admission_sha256']==digest(RUN/'scheduling/admission.json')
assert all(digest(x['path'])==x['sha256'] for x in policy['evidence'])
assert all(gpu_available(g,16*GIB) for g in (6,2))
total,available=host_memory();assert available-128*GIB>=.2*total
import shutil
assert shutil.disk_usage(RUN).free>=58*GIB
owner=json.loads((RUN/'scheduling/scheduler.lock').read_text());old=process(owner['pid'])
assert old and b'schedule' in old['cmdline'] and str(RUN).encode() in old['cmdline']
tasks={t['task_id']:t for t in json.loads((RUN/'registry.json').read_text())}
completed_before=list((RUN/'completed').glob('*.json'));assert len(completed_before)<4299
assert all(validate_completed(RUN,context,tasks[p.stem]) for p in completed_before)
operation=RUN/'scheduling/restart_gpu_slots_01';operation.mkdir(exist_ok=False)
manifest_paths=[p for kind in ('models','predictions','metrics','completed') for p in (RUN/kind).rglob('complete.json')]
manifest_paths+=completed_before
saved={str(p.relative_to(RUN)):digest(p) for p in manifest_paths}
json_new(operation/'committed_before.json',saved)
json_new(operation/'intent.json',{'old_scheduler':owner,'old_scheduler_start_ticks':old['start_ticks'],
 'runtime_policy_sha256':digest(POLICY),'reason':'Use two GPU task slots per physical card after measured reproducibility; RAM stays at 128 GiB.',
 'scientific_code_hash':context['code_hash'],'committed_manifests_captured':len(saved),
 'completed_groups_before':len(list((RUN/'completed').glob('*.json'))),'interrupted_uncommitted_members_will_restart':True})
print('Preflight passed; preserving committed results and restarting owned workers',flush=True)
stopped=False
try:
 signal_owned(owner['pid'],signal.SIGSTOP,'development.predict.run_plan6');stopped=True
 time.sleep(.5)
 workers=[]
 for pid in (Path('/proc')/str(owner['pid'])/'task'/str(owner['pid'])/'children').read_text().split():
  pid=int(pid);p=process(pid)
  if p and b'worker' in p['cmdline'] and str(RUN).encode() in p['cmdline']:
   task=p['cmdline'][p['cmdline'].index(b'--task')+1].decode()
   workers.append({'pid':pid,'task_id':task,'start_ticks':p['start_ticks']})
 assert 0<len(workers)<=6
 interrupted=[]
 for kind in ('models','predictions','metrics'):
  for p in (RUN/kind).rglob('writer.json'):
   r=json.loads(p.read_text())
   if r['pid'] in {w['pid'] for w in workers}:interrupted.append({'path':str(p),'owner':r})
 json_new(operation/'interrupted_workers.json',{'workers':workers,'uncommitted_partitions':interrupted})
 # These helpers only observe the old scheduler; they have no fitting children.
 old_cont=json.loads((RUN/'scheduling/continuation_01/identity.json').read_text())['pid']
 signal_owned(old_cont,signal.SIGTERM,str(ENG/'scheduling/continue_formal_01.py'))
 signal_owned(4005599,signal.SIGTERM,str(ENG/'scheduling/affinity_memory_01.py'))
 for w in workers:signal_owned(w['pid'],signal.SIGTERM,'development.predict.run_plan6')
 limit=time.monotonic()+30
 while any((p:=process(w['pid'])) and p['state']!='Z' for w in workers):
  if time.monotonic()>limit:
   for w in workers:
    p=process(w['pid'])
    if p and p['state']!='Z':signal_owned(w['pid'],signal.SIGKILL,'development.predict.run_plan6')
   break
  time.sleep(.2)
 signal_owned(owner['pid'],signal.SIGKILL,'development.predict.run_plan6');stopped=False
 limit=time.monotonic()+30
 while any(process(w['pid']) is not None for w in workers) or process(owner['pid']) is not None:
  if time.monotonic()>limit:raise RuntimeError('Old process identities remain; do not resume writer locks yet')
  time.sleep(.2)
 assert all(digest(RUN/name)==value for name,value in saved.items())
 # Task receipts use ordinary JSON writes; preserve a newly interrupted receipt
 # outside completed/ so the frozen worker can recreate it from verified stages.
 for path in (RUN/'completed').glob('*.json'):
  try:json.loads(path.read_text())
  except json.JSONDecodeError:
   assert path.stem in {w['task_id'] for w in workers} and path not in completed_before
   target=operation/'interrupted_receipts';target.mkdir(exist_ok=True)
   path.rename(target/path.name)
 verify_static(RUN);assert verify_code(RUN)==context['code_hash']
 env={**os.environ,'PYTHONPATH':str(ROOT),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
 with (RUN/'logs/runtime_scheduler_01.txt').open('x') as log:
  scheduler=subprocess.Popen([sys.executable,'-u','-m','development.predict.run_plan6','schedule','--run',str(RUN),'--runtime-policy',str(POLICY)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 limit=time.monotonic()+60
 while True:
  if scheduler.poll() is not None:raise RuntimeError('New scheduler exited; inspect runtime_scheduler_01.txt')
  try:new_owner=json.loads((RUN/'scheduling/scheduler.lock').read_text())
  except (FileNotFoundError,json.JSONDecodeError):new_owner={}
  if new_owner.get('pid')==scheduler.pid:break
  if time.monotonic()>limit:raise RuntimeError('New scheduler lock not yet observed; inspect live PID before any retry')
  time.sleep(1)
 with (RUN/'logs/continuation_02.txt').open('x') as log:
  continuation=subprocess.Popen([sys.executable,'-u',str(ENG/'scheduling/continue_formal_02.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt={'passed':True,'new_scheduler_pid':scheduler.pid,'new_continuation_pid':continuation.pid,
  'interrupted_workers':workers,'committed_manifests_preserved':len(saved),'scientific_code_hash_unchanged':True,
  'runtime_policy_sha256':digest(POLICY),'completed_groups_after':len(list((RUN/'completed').glob('*.json'))),'all_experiments_complete':False}
 json_new(operation/'complete.json',receipt);print(json.dumps(receipt),flush=True)
except BaseException as error:
 json_new(operation/f'failure_{time.time_ns()}.json',{'exception':repr(error),'old_scheduler_stopped':stopped})
 if stopped and process(owner['pid']) is not None:signal_owned(owner['pid'],signal.SIGCONT,'development.predict.run_plan6')
 raise
