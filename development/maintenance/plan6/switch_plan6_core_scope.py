"""Freeze the user's 162-task scope and stop only superseded active work."""
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from plan6_retention import new_json, read, sha

ROOT = next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent
RUN = ROOT/'development/predict/runs/predict_plan6_20261212_02'


def identity(pid):
    try:
        p=Path('/proc')/str(pid)
        stat=(p/'stat').read_text().rsplit(')',1)[1].split()
        return {'pid':pid,'start_ticks':int(stat[19]),'state':stat[0],
                'command':(p/'cmdline').read_bytes().decode().split('\0')[:-1]}
    except (FileNotFoundError,ProcessLookupError):
        return None


def main():
    tasks=read(RUN/'registry.json')
    extras={'lightgbm':{('T0-I','W0'),('T3','W0'),('T4','W0'),('T1','W1'),('T1','W3')},
            'catboost':{('T0-I','W0'),('T0-J','W0'),('T2','W0')},
            'mlp':{('T0-I','W0'),('T0-J','W0'),('T2','W0'),('T3','W0'),('T4','W0'),('T1','W1'),('T1','W3')}}
    core=[t for t in tasks if t['pack']=='P2' and t['config']=='A' and t['seed']==0
          and (t['mode'],t['window']) in {('T1','W0')}|extras.get(t['family'],set())]
    assert len(core)==162 and len({t['task_id'] for t in core})==162
    keys={t['task_id'] for t in core}
    folder=RUN/'scopes/core162_01'
    folder.mkdir(parents=True,exist_ok=False)
    shutil.copy2(ROOT/'plan/plan6.md',folder/'plan6_before_scope_change.md')
    new_json(folder/'registry.json',core)
    new_json(folder/'excluded_registry.json',[dict(t,scope_status='not_requested_after_user_scope_change') for t in tasks if t['task_id'] not in keys])
    parent,controller=identity(744913),identity(2829602)
    assert parent and parent['start_ticks']==447109603 and 'schedule' in parent['command']
    assert controller and controller['start_ticks']==448472948
    assert not Path('/proc/2829602/task/2829602/children').read_text().strip()
    new_json(folder/'transition.intent.json',{'reason':'User confirmed 162 core groups and increased concurrency',
        'parent':parent,'controller':controller,'original_registry_sha256':sha(RUN/'registry.json'),
        'scope_registry_sha256':sha(folder/'registry.json'),'old_plan_sha256':sha(folder/'plan6_before_scope_change.md'),
        'original_scope_not_completed':True,'time_ns':time.time_ns()})
    frozen=[]
    try:
        for p in (controller,parent):
            os.kill(p['pid'],signal.SIGSTOP);frozen.append(p['pid'])
        time.sleep(.2)
        workers=[]
        for child in Path('/proc/744913/task/744913/children').read_text().split():
            p=identity(int(child))
            if not p or p['state']=='Z':continue
            args=p['command']
            if '--task' not in args:
                raise ValueError('Unexpected scheduler child; no termination authorized')
            task=args[args.index('--task')+1]
            assert str(RUN) in args and task not in keys, 'Core worker must finish rather than be discarded'
            os.kill(p['pid'],signal.SIGSTOP);frozen.append(p['pid'])
            workers.append({**p,'task_id':task})
        committed={str(p.relative_to(RUN)):sha(p) for kind in ('models','predictions','metrics')
                   for p in (RUN/kind).rglob('complete.json')}
        committed.update({str(p.relative_to(RUN)):sha(p) for p in (RUN/'completed').glob('*.json')})
        new_json(folder/'committed_before.json',committed)
        new_json(folder/'superseded_workers.json',{'workers':workers,'reason':'All active tasks are outside the newly authorized core scope'})
        # No active core worker is killed. Only the superseded tasks and their
        # old queue/controller are stopped; all attempts and commits are retained.
        for pid in [p['pid'] for p in workers]+[parent['pid'],controller['pid']]:
            os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
            frozen.remove(pid)
        deadline=time.monotonic()+30
        while any((p:=identity(pid)) and p['state']!='Z' for pid in [p['pid'] for p in workers]+[parent['pid'],controller['pid']]):
            if time.monotonic()>deadline:raise RuntimeError('Superseded processes have not exited; inspect before continuing')
            time.sleep(.2)
        retired=[]
        stopped={p['pid'] for p in workers}
        for kind in ('models','predictions','metrics'):
            for path in (RUN/kind).rglob('writer.json'):
                owner=read(path)
                if owner['pid'] not in stopped:continue
                target=path.with_name(f'abandoned_writer_scope_{time.time_ns()}.json')
                digest=sha(path);path.rename(target)
                retired.append({'old':str(path),'new':str(target),'sha256':digest,'owner':owner})
        lock=RUN/'scheduling/scheduler.lock'
        assert read(lock)['pid']==parent['pid']
        lock.rename(folder/'superseded_scheduler.lock.json')
        assert all(sha(RUN/name)==value for name,value in committed.items())
        new_json(folder/'transition.complete.json',{'passed':True,'core_groups':162,'superseded_registry_groups':len(tasks)-162,
            'stopped_noncore_workers':workers,'core_workers_interrupted':0,'committed_manifests_preserved':len(committed),
            'retired_dead_writer_records':retired,'original_scientific_source_changed':False,
            'new_core_scheduler_started':False,'all_experiments_complete':False,'time_ns':time.time_ns()})
        print({'core_groups':162,'stopped_noncore_workers':len(workers),'committed_preserved':len(committed)},flush=True)
    except Exception as error:
        for pid in frozen:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
        new_json(folder/f'transition.failure_{time.time_ns()}.json',{'exception':repr(error)})
        raise


if __name__=='__main__':main()
