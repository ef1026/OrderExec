"""Resume-safe full prediction matrix. One private tmpfs population per fold and symbol."""
from . import forecast as F
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from .signals import freeze
from .registry import FOLDS, SYMBOLS, sha
from development.predict.run_plan9 import tasks,prepare

NEURAL = {'transformer','gru','lstm','mlp'}
CARDS = (2,6)


def gpu_status():
    def query(what,cols):
        data = subprocess.check_output(['nvidia-smi',f'--query-{what}={cols}','--format=csv,noheader,nounits'],text=True)
        return [line.split(', ') for line in data.splitlines() if line.strip()]
    running = Counter(row[0] for row in query('compute-apps','gpu_uuid,pid'))
    return {int(i):(running[uid],int(free),int(total)) for i,uid,free,total in
            query('gpu','index,uuid,memory.free,memory.total') if int(i) in CARDS}


def other_workers():
    return sum('development.predict.run_plan6 worker ' in line
               for line in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','args='],text=True).splitlines())


def run_queue(root,shared,fold,jobs):
    log = root/'scheduling'
    log.mkdir(exist_ok=True)
    pending,active = list(jobs),{}
    reserved_shared = 32
    limit = 4
    done = 0
    with ThreadPoolExecutor(max_workers=24) as pool, (log/f'{fold}_{time.time_ns()}.jsonl').open('x') as events:
        while pending or active:
            if pending:
                stats = F.preflight()
                other = other_workers()
                room = min(224-reserved_shared-other*20,
                           (stats['MemAvailable']-.2*stats['MemTotal'])/F.GIB)
                room -= sum(m[0] for m in active.values())
                status = gpu_status()
                slots = {g:max(0,min(4-max(n,sum(a[1]==g for a in active.values())),
                                      int((free-total*.2)//8192))) for g,(n,free,total) in status.items()}
                # Count reservations from not-yet-visible workers conservatively too.
                for g in CARDS:
                    slots[g] = max(0,slots[g]-sum(a[1]==g and time.monotonic()-a[3]<15 for a in active.values()))
                available = sorted(set(range(24))-{a[2] for a in active.values()})
                for j in pending[:]:
                    if len(active)>=limit or not available:
                        break
                    neural = j['family'] in NEURAL
                    ram = 20 if j['family'] in ('transformer','gru','lstm') else (14 if j['symbol']=='IM' else 8)
                    if room<ram:
                        continue
                    if F.shutil.disk_usage(root).free/F.GIB < 10+other*4+len(active)+1+12:
                        break
                    if not neural and sum(a[1] is None for a in active.values())+other>=16:
                        continue
                    card = max(slots,key=slots.get) if neural else None
                    if neural and not slots[card]:
                        continue
                    if neural:
                        slots[card]-=1
                    slot=available.pop(0)
                    sym = j['symbol']
                    path = f"models/{sym}/{fold}/{j['source']}"
                    fut = pool.submit(F.dispatch,root,j,shared[sym],card,slot,path)
                    active[fut]=(ram,card,slot,time.monotonic())
                    pending.remove(j)
                    room-=ram
                    events.write(json.dumps(dict(time=time.time(),path=path,card=card,slot=slot,ram=ram,
                               running=len(active),old_workers=other,available_gib=room))+'\n')
                    events.flush()
            if not active:
                if pending:
                    time.sleep(30)
                continue
            finished,_ = wait(active,timeout=20,return_when=FIRST_COMPLETED)
            for fut in finished:
                active.pop(fut)
                fut.result()
                done+=1
            if done>=4:
                limit=16 if done>=8 else 8


def full(root,smoke):
    proof=F.verify(smoke,'audit/forecast')
    if proof['inputs']['fits']!=sha(smoke/'fit_smoke.json') or not F.read(smoke/'manifest.json')['smoke']:
        raise ValueError('wrong probe')
    manifest=F.check(root,False)
    if F.read(smoke/'manifest.json')['sources']!=manifest['sources']:
        raise ValueError('smoke and formal prediction source mismatch')
    lock = dict(smoke=smoke.name,proof=sha(smoke/'audit/forecast/complete.json'),
                scheduler=sha(Path(__file__)),signals=sha(Path(__file__).with_name('signals.py')),
                cards=list(CARDS),gpu_slots=4,ram_gib=224,minimum_free_gib=10,
                max_cpu_tasks=16,torch_threads=1,lightgbm_thread_limit=1)
    if not (root/'schedule.json').exists():
        F.write(root/'schedule.json',lock)
        for name in ('training.py','signals.py'):
            shutil.copyfile(Path(__file__).with_name(name),root/'source'/Path(__file__).relative_to(Path.cwd()).with_name(name))
    if F.read(root/'schedule.json')!=lock:
        raise ValueError('scheduler changed')
    for fold in FOLDS:
        pending = []
        for sym in SYMBOLS:
            for j in tasks(sym,fold):
                path=f"models/{sym}/{fold}/{j['source']}"
                if (root/path/'complete.json').is_file():
                    if F.verify(root,path)['inputs']['manifest']!=sha(root/'manifest.json'):
                        raise ValueError('unexpected previous receipt')
                else:
                    pending.append(j)
        if pending:
            if any(sha(Path(p))!=s for p,s in manifest['sources'].items()):
                raise ValueError('source changed during run')
            if shutil.disk_usage('/dev/shm').free<40*F.GIB:
                raise RuntimeError('insufficient ephemeral shared memory')
            F.preflight()
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix=f'{root.name}_{fold}_') as tmp:
                shared = {sym:Path(tmp)/sym for sym in SYMBOLS}
                for sym in SYMBOLS:
                    if not any(j['symbol']==sym for j in pending):
                        continue
                    d = manifest['folds'][sym][fold]
                    r = prepare(sym,d['train'],d['valid'],shared[sym])
                    print('prepared',sym,fold,r,flush=True)
                    info=F.read(shared[sym]/'prepared.json')
                    for part in ('train','valid'):
                        for row in info[part]['days']:
                            if manifest['data'][f"data/{sym}/{row['day']}.parquet"]!=row['sha256']:
                                raise ValueError('market data changed during preparation')
                    ref = root/f'populations/{sym}/{fold}.json'
                    if not ref.exists():
                        F.write(ref,info)
                    if F.read(ref)!=info:
                        raise ValueError('training population drift')
                run_queue(root,shared,fold,pending)
        for sym in SYMBOLS:
            freeze(root,sym,fold)
        print('frozen',fold,flush=True)
    receipts = {f'{s}/{f}':sha(root/f'selections/{s}/{f}/complete.json') for f in FOLDS for s in SYMBOLS}
    F.write(root/'freeze.json',dict(manifest=sha(root/'manifest.json'),folds=receipts,tasks=len(manifest['tasks']),
            time=datetime.now(timezone.utc).isoformat()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run_id')
    p.add_argument('--smoke',required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if (not re.fullmatch(r'predict_plan9_\d{8}_\d{2}',a.run_id)
            or not re.fullmatch(r'predict_plan9_\d{8}_\d{2}_smoke',a.smoke)
            or Path.cwd()!=Path(__file__).resolve().parents[4]):
        raise ValueError('project root or run identity')
    root=F.BASE/'runs'/a.run_id
    if not a.resume:
        root.mkdir()
    with (root/'scheduler.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'freeze.json').exists():
            raise ValueError('already frozen')
        full(root,F.BASE/'runs'/a.smoke)


if __name__=='__main__':
    main()
