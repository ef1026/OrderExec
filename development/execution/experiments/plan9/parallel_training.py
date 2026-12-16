"""Plan9 resource-only scheduler revision. Reuse original fold inputs, workers and receipts."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS',
            'NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
from datetime import datetime,timezone
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from . import training as T
from .training import F,FOLDS,SYMBOLS,tasks,prepare,sha,freeze,NEURAL


def cards():
    def query(kind,fields):
        text=subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,
                                      '--format=csv,noheader,nounits'],text=True)
        return [line.split(', ') for line in text.splitlines() if line.strip()]
    occupied=set()
    project=set()
    own=Counter()
    for uid,pid in query('compute-apps','gpu_uuid,pid'):
        try:
            if os.getpgid(int(pid))==os.getpgrp():
                own[uid]+=1
                project.add(uid)
                continue
            args=(Path('/proc')/pid/'cmdline').read_bytes()
            if b'development.predict.' in args or b'development.execution.' in args:
                project.add(uid)
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            pass
        occupied.add(uid)
    status={}
    for i,uid,free,total,use in query('gpu','index,uuid,memory.free,memory.total,utilization.gpu'):
        status[int(i)]=dict(uuid=uid,free=int(free),total=int(total),util=int(use),
                            busy=uid in occupied,project=uid in project,own=own[uid])
    return status


def available_card(status,running,now):
    current=Counter(a['card'] for a in running if a['card'] is not None)
    used=set(current)|{i for i,g in status.items() if g['project']}
    if len(used)>3:
        return None
    for i in current:
        g=status[i]
        if g['busy']:
            continue
        missing=max(0,current[i]-g['own'])
        if g['free']<(missing+1)*8192+.2*g['total']:
            continue
        newest=max(a['start'] for a in running if a['card']==i)
        if now-newest<12:
            return None
        if current[i]<6 and (current[i]<2 or g['util']<85):
            return i
    if len(used)>=3:
        return None
    idle=[i for i,g in status.items() if i not in used and not g['busy'] and g['util']<=5
          and g['total']-g['free']<=1024 and g['free']>=.2*g['total']+8192]
    return min(idle,key=lambda i:(-status[i]['free'],i),default=None)


def fit(root,job,shared,uid,slot,path,cores):
    # Each dispatcher thread gives the unchanged forecast worker its own four-CPU slot.
    block=slot//24
    os.sched_setaffinity(0,cores[block*96:(block+1)*96])
    return F.dispatch(root,job,shared,uid,slot%24,path)


def build_population(root,manifest,fold,sym,folder):
    d=manifest['folds'][sym][fold]
    r=prepare(sym,d['train'],d['valid'],folder)
    info=F.read(folder/'prepared.json')
    for part in ('train','valid'):
        for row in info[part]['days']:
            if manifest['data'][f"data/{sym}/{row['day']}.parquet"]!=row['sha256']:
                raise ValueError('market data changed during preparation')
    ref=root/f'populations/{sym}/{fold}.json'
    if not ref.exists():
        F.write(ref,info)
    if F.read(ref)!=info:
        raise ValueError('training population drift')
    print('prepared',sym,fold,r,flush=True)


def run(root,manifest,tmp):
    cores=sorted(os.sched_getaffinity(0))
    slots=min(48,len(cores)//96*24)
    if slots<24:
        raise ValueError('need at least 96 allowed CPUs')
    pending={}
    ready=set()
    paths=set()
    complete=set()
    for fold in FOLDS:
        for sym in SYMBOLS:
            for j in tasks(sym,fold):
                path=f"models/{sym}/{fold}/{j['source']}"
                paths.add(path)
                if (root/path/'complete.json').is_file():
                    m=F.verify(root,path)
                    if m['inputs']['manifest']!=sha(root/'manifest.json') or m['result']['task']!=j:
                        raise ValueError('previous predictor mismatch')
                    complete.add(path)
                else:
                    pending[path]=j
    print('verified',len(complete),'pending',len(pending),flush=True)
    batches=list(FOLDS)
    preparing={}
    active={}
    groups=set()
    start=time.monotonic()
    last_log=-60
    host_cap=256
    depth=2
    cpu_cap=8
    log=root/'scheduling'/f'parallel_{time.time_ns()}.jsonl'
    with log.open('x') as events, ProcessPoolExecutor(2,mp_context=mp.get_context('spawn')) as builder, \
            ThreadPoolExecutor(slots) as pool:
        while batches:
            for fut in list(preparing):
                if fut.done():
                    fut.result()
                    ready.add(preparing.pop(fut))
            for fut in list(active):
                if fut.done():
                    fut.result()
                    complete.add(active.pop(fut)['path'])
            for fold in batches[:]:
                if not all(p in complete for p in paths if p.split('/')[2]==fold):
                    continue
                for sym in SYMBOLS:
                    freeze(root,sym,fold)
                if fold in groups:
                    shutil.rmtree(tmp/fold)
                    groups.remove(fold)
                batches.remove(fold)
                print('frozen',fold,flush=True)
            if not batches:
                break
            now=time.monotonic()
            stats=F.preflight()
            free=stats['MemAvailable']/F.GIB
            host=stats['MemTotal']/F.GIB
            disk=shutil.disk_usage(root).free/F.GIB
            shm=shutil.disk_usage(tmp).free/F.GIB
            old=T.other_workers()
            if now-start>60 and free>host*.20+384 and os.getloadavg()[0]<len(cores)*.75:
                host_cap,depth,cpu_cap=384,3,32
            elif free<host*.25 or os.getloadavg()[0]>len(cores)*.9:
                host_cap,depth,cpu_cap=256,2,8
            elif now-start>30:
                cpu_cap=max(cpu_cap,16)
            budget=min(host_cap,free-host*.20)-20*old-32*len(groups)-sum(a['ram'] for a in active.values())
            if disk>=23+4*old and shm>=40 and budget>=32:
                for fold in batches:
                    if len(groups)>=depth or budget<32 or shm<40:
                        break
                    if fold in groups:
                        continue
                    groups.add(fold)
                    budget-=32
                    shm-=32
                    for sym in SYMBOLS:
                        if any(j['fold']==fold and j['symbol']==sym for j in pending.values()):
                            preparing[builder.submit(build_population,root,manifest,fold,sym,tmp/fold/sym)]=(fold,sym)
            gpu=cards()
            used_slots={a['slot'] for a in active.values()}
            cpu=sum(a['card'] is None for a in active.values())
            dispatch=[]
            def priority(path):
                j=pending[path]
                neural=j['family'] in NEURAL
                heavy=(j['symbol'],j['route']) in (('ETF','P1'),('IM','P4'))
                return (not neural,not heavy,j['fold'],j['source'])
            for path in sorted(pending,key=priority):
                j=pending[path]
                if (j['fold'],j['symbol']) not in ready:
                    continue
                if len(active)>=slots or disk<23+4*old+len(active):
                    break
                neural=j['family'] in NEURAL
                ram=20 if j['family'] in ('transformer','gru','lstm') else (14 if j['symbol']=='IM' else 8)
                if ram>budget:
                    continue
                if neural:
                    card=available_card(gpu,list(active.values()),now)
                    if card is None:
                        continue
                else:
                    # Leave space for the first GPU wave while tree learners are running.
                    gpu_count=len(active)-cpu
                    if (cpu+old>=cpu_cap or (gpu_count<6 and budget-ram<20*(6-gpu_count)
                           and any(r['family'] in NEURAL and r['fold'] in groups for r in pending.values()))):
                        continue
                    card=None
                    cpu+=1
                slot=min(set(range(slots))-used_slots)
                used_slots.add(slot)
                uid=gpu[card]['uuid'] if card is not None else None
                fut=pool.submit(fit,root,j,tmp/j['fold']/j['symbol'],uid,slot,path,cores)
                rec=dict(path=path,card=card,slot=slot,ram=ram,start=now)
                active[fut]=rec
                dispatch.append(rec)
                pending.pop(path)
                budget-=ram
            if dispatch or now-last_log>=60:
                events.write(json.dumps(dict(time=time.time(),submitted=dispatch,active=len(active),cpu=cpu,
                    reserved_gib=host_cap-budget,cap_gib=host_cap,available_gib=free,shm_free=shm,disk=disk,
                    gpu=gpu,complete=len(complete),folds=sorted(groups)))+'\n')
                events.flush()
                last_log=now
            if not active and not preparing and not pending:
                raise RuntimeError('incomplete scheduling identity')
            if active or preparing:
                wait([*active,*preparing],timeout=6,return_when=FIRST_COMPLETED)
            else:
                time.sleep(10)
    assert paths==complete and len(paths)==256
    receipts={f'{s}/{f}':sha(root/f'selections/{s}/{f}/complete.json') for f in FOLDS for s in SYMBOLS}
    F.write(root/'freeze.json',dict(manifest=sha(root/'manifest.json'),folds=receipts,tasks=len(paths),
            scheduling=sha(root/'scheduling/parallel.json'),time=datetime.now(timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    args=parser.parse_args()
    if Path.cwd()!=Path(__file__).resolve().parents[4] or not re.fullmatch(r'predict_plan9_\d{8}_\d{2}',args.run_id):
        raise ValueError('bad prediction run')
    root=F.BASE/'runs'/args.run_id
    with (root/'scheduler.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'freeze.json').exists():
            raise ValueError('already frozen')
        previous=F.read(root/'schedule.json')
        smoke=root.parent/previous['smoke']
        F.verify(smoke,'audit/forecast')
        manifest=F.check(root,False)
        if (previous['scheduler']!=sha(Path(T.__file__)) or previous['signals']!=sha(Path(T.__file__).with_name('signals.py'))
                or previous['proof']!=sha(smoke/'audit/forecast/complete.json')
                or F.read(smoke/'manifest.json')['sources']!=manifest['sources']):
            raise ValueError('original model or trial changed')
        revision=dict(previous=sha(root/'schedule.json'),scheduler=sha(Path(__file__)),gpu_limit=3,
                      max_cpu=32,memory_gib=[256,384],slot_cap=6,maximum_folds=3)
        ref=root/'scheduling/parallel.json'
        if not ref.exists():
            source=root/'scheduling/parallel_training.py'
            if not source.exists():
                shutil.copyfile(__file__,source)
            F.write(ref,revision)
        if F.read(ref)!=revision or sha(root/'scheduling/parallel_training.py')!=revision['scheduler']:
            raise ValueError('scheduler revision changed')
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix=root.name+'_parallel_') as tmp:
            run(root,manifest,Path(tmp))


if __name__=='__main__':
    main()
