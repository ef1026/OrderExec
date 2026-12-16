"""One global, locked CPU task budget; no nested worker pools."""
import fcntl
import os
import shutil
import subprocess
import sys
import time
import json
from common.artifacts import read_json
from common.resources import snapshot, TIERS
from .core import ROOT, out, atomic_json


def run_jobs(run,jobs):
    folder=out(run)/'scheduling'; folder.mkdir(parents=True,exist_ok=True)
    # Serializes coordinators across run IDs and stages. All spawned work is counted here.
    lockpath=out(run).parent/'global_cpu_budget.lock'
    with lockpath.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        statepath=folder/'budget.json'
        state=read_json(statepath) if statepath.exists() else {'tier':1,'tier_completed':0,'completed':0,'last_change':time.time()}
        # Never start a second cohort while interrupted coordinator children remain alive.
        for pid in state.get('active_pids',[]):
            if os.path.exists(f'/proc/{pid}'):
                raise RuntimeError(f'previous worker {pid} still active; wait for its committed result')
        pending=list(jobs); active={}; failures=[]
        try:
            while pending or active:
                snap=snapshot(); reason='steady'
                for pid,(process,job,log) in list(active.items()):
                    status=process.poll()
                    if status is not None:
                        log.close(); del active[pid]
                        with (folder/'task_history.jsonl').open('a') as f:
                            f.write(json.dumps({'task':job,'exit_code':status,'finished':time.time()})+'\n')
                        if status: failures.append(job)
                        else: state['tier_completed']+=1; state['completed']+=1
                if failures: raise RuntimeError(f'worker failures: {failures}; logs retained in {folder}')
                disk=shutil.disk_usage(ROOT).free
                healthy=snap['cpu_percent']<=90 and snap['memory_available']>8*2**30 and disk>4*2**30
                if not healthy:
                    state.update(tier=TIERS[max(0,TIERS.index(state['tier'])-1)],last_change=time.time(),tier_completed=0)
                    reason='resource_backoff'
                elif state['tier_completed']>=state['tier'] and time.time()-state['last_change']>=10 and state['tier']<32:
                    state.update(tier=TIERS[TIERS.index(state['tier'])+1],last_change=time.time(),tier_completed=0)
                    reason='stable_tier_probe'
                memory=snap['memory_available']
                while healthy and pending and len(active)<state['tier'] and memory>8*2**30:
                    job=pending.pop(0); name=str(time.time_ns()); taskpath=folder/f'{name}.json'
                    atomic_json(taskpath,job); log=(folder/f'{name}.log').open('w')
                    env={**os.environ,**{k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS','NUMEXPR_NUM_THREADS')}}
                    process=subprocess.Popen([sys.executable,str(ROOT/'development/predict/run_execution.py'),'worker','--run-id',run,'--task',str(taskpath)],
                                             cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    active[process.pid]=(process,job,log); memory-=4*2**30
                peaks={}
                for pid in active:
                    p=ROOT.__class__(f'/proc/{pid}/status')
                    if p.exists():
                        peaks[str(pid)]={line.split(':')[0]:line.split(':')[1].strip() for line in p.read_text().splitlines() if line.startswith(('VmRSS:','VmHWM:'))}
                state['active_pids']=list(active)
                atomic_json(statepath,state)
                with (folder/'resource_history.jsonl').open('a') as f:
                    f.write(json.dumps({**snap,'disk_free_bytes':disk,'tier':state['tier'],'active':len(active),'pending':len(pending),
                                       'peaks':peaks,'participating_gpu':[],'reason':reason})+'\n')
                if active or pending: time.sleep(2)
        finally:
            # Only this coordinator's workers are affected on failure; partial files have no completion marker.
            for process,_,log in active.values():
                process.terminate(); process.wait(); log.close()
            state['active_pids']=[]; atomic_json(statepath,state)
    return {'tasks':len(jobs),'completed':state['completed'],'tier':state['tier']}
