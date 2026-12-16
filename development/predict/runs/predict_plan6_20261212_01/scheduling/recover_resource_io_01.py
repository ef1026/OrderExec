"""Recover a terminated runtime scheduler without modifying frozen experiments."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent
RUN = ROOT/'development/predict/runs/predict_plan6_20261212_02'
ENG = RUN.parent/'predict_plan6_20261212_01'
sys.path.insert(0,str(ROOT))
from development.predict.run_plan6 import verify_static,verify_code,validate_completed,host_memory,gpu_available
from development.predict.common.plan6_storage import digest,json_new,verify_partition


def process(pid):
    try:
        p=Path('/proc')/str(pid)
        return {'cmdline':(p/'cmdline').read_bytes().split(b'\0'),
                'start_ticks':int((p/'stat').read_text().rsplit(')',1)[1].split()[19])}
    except (FileNotFoundError,ProcessLookupError):
        return None


verify_static(RUN)
context=json.loads((RUN/'context.json').read_text())
assert verify_code(RUN)==context['code_hash']
proof=RUN/'audit/resource_io_fix_01/complete.json'
evidence=json.loads(proof.read_text())
assert evidence['passed'] and evidence['resource_observer_sha256']==digest(ROOT/'development/predict/common/plan6_resources.py')
assert evidence['scheduler_source_sha256']==digest(ROOT/'development/predict/run_plan6.py')
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:owner=process(int(p.name))
    except PermissionError:continue
    if owner and str(RUN).encode() in owner['cmdline'] and b'development.predict.run_plan6' in owner['cmdline']:
        raise RuntimeError('An existing scheduler or worker still owns this run')
assert process(139775) is None and process(139851) is None
assert not (RUN/'scheduling/scheduler.lock').exists()
total,available=host_memory()
assert available-128*1024**3>=.2*total
assert shutil.disk_usage(RUN).free>=58*1024**3
assert all(gpu_available(g,16*1024**3) for g in (6,2))
tasks={t['task_id']:t for t in json.loads((RUN/'registry.json').read_text())}
receipts=list((RUN/'completed').glob('*.json'))
assert all(validate_completed(RUN,context,tasks[p.stem]) for p in receipts)
operation=RUN/'scheduling/recovery_resource_io_01'
operation.mkdir(exist_ok=False)
committed={}
for kind in ('models','predictions','metrics'):
    for p in (RUN/kind).rglob('complete.json'):
        verify_partition(p.parent)
        committed[str(p.relative_to(RUN))]=digest(p)
committed.update({str(p.relative_to(RUN)):digest(p) for p in receipts})
json_new(operation/'committed_before.json',committed)
last=json.loads(sorted((RUN/'scheduling').glob('resources_*.jsonl'))[-1].read_text().splitlines()[-1])
workers={key:{'task_id':key,'pid':obs['pid'],'start_ticks':obs['start_ticks'],
              'completed_before_recovery':(RUN/'completed'/f'{key}.json').exists()}
         for key,obs in last['observations']['workers'].items()}
retired=[]
for kind in ('models','predictions','metrics'):
    for path in (RUN/kind).rglob('writer.json'):
        owner=json.loads(path.read_text())
        assert process(owner['pid']) is None, 'Do not retire a writer whose PID is still present'
        key=path.relative_to(RUN).parts[1]
        workers.setdefault(key,{'task_id':key,'pid':owner['pid'],'start_ticks':None,
                                'completed_before_recovery':(RUN/'completed'/f'{key}.json').exists()})
        target=path.with_name(f'abandoned_writer_{time.time_ns()}.json')
        old_hash=digest(path);path.rename(target);assert digest(target)==old_hash
        retired.append({'original_path':str(path),'retained_path':str(target),'sha256':old_hash,'owner':owner})
json_new(operation/'interrupted_workers.json',{'reason':'unhandled optional IO telemetry PermissionError',
    'termination_origin':'old scheduler finally block','workers':list(workers.values()),'retired_writers':retired})
json_new(operation/'intent.json',{'completed_groups_before':len(receipts),'committed_manifests_captured':len(committed),
    'frozen_code_hash':context['code_hash'],'old_scheduler_log_sha256':digest(RUN/'logs/runtime_scheduler_01.txt'),
    'old_continuation_log_sha256':digest(RUN/'logs/continuation_02.txt'),'proof_sha256':digest(proof),
    'scientific_settings_changed':False,'resource_budgets_changed':False})
policy=json.loads((RUN/'scheduling/runtime_policy_01.json').read_text())
policy['evidence'].append({'path':str(proof),'sha256':digest(proof)})
policy_path=RUN/'scheduling/runtime_policy_02.json'
json_new(policy_path,policy)
env={**os.environ,'PYTHONPATH':str(ROOT),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
     'OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
with (RUN/'logs/runtime_scheduler_02.txt').open('x') as log:
    scheduler=subprocess.Popen([sys.executable,'-u','-m','development.predict.run_plan6','schedule',
        '--run',str(RUN),'--runtime-policy',str(policy_path)],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
deadline=time.monotonic()+30
while not (RUN/'scheduling/scheduler.lock').exists():
    assert scheduler.poll() is None,'Recovered scheduler exited before acquiring its lock'
    if time.monotonic()>deadline:raise RuntimeError('Scheduler lock not yet observed; inspect the existing PID before retrying')
    time.sleep(.2)
assert json.loads((RUN/'scheduling/scheduler.lock').read_text())['pid']==scheduler.pid
controller=ENG/'scheduling/continue_formal_03.py'
check=subprocess.run([sys.executable,str(controller),'--check-only'],cwd=ROOT,env=env,text=True,capture_output=True)
with (operation/'continuation_check.txt').open('x') as f:f.write(check.stdout+check.stderr)
assert check.returncode==0
with (RUN/'logs/continuation_03.txt').open('x') as log:
    continuation=subprocess.Popen([sys.executable,'-u',str(controller)],cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
assert all(digest(RUN/name)==value for name,value in committed.items())
assert verify_code(RUN)==context['code_hash']
json_new(operation/'complete.json',{'passed':True,'scheduler_pid':scheduler.pid,'continuation_pid':continuation.pid,
    'completed_groups_preserved':len(receipts),'committed_manifests_preserved':len(committed),
    'retired_dead_writer_locks':len(retired),'resource_policy_sha256':digest(policy_path),
    'controller_sha256':digest(controller),'recovery_script_sha256':digest(__file__),
    'resource_observer_sha256':digest(ROOT/'development/predict/common/plan6_resources.py'),
    'frozen_code_hash':context['code_hash'],'all_experiments_complete':False})
print(json.dumps({'scheduler_pid':scheduler.pid,'continuation_pid':continuation.pid,
                  'preserved_completed_groups':len(receipts),'preserved_committed_manifests':len(committed),
                  'retired_writers':len(retired)},indent=2),flush=True)
