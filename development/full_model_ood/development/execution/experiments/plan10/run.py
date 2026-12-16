"""CPU-only, bounded replay and CSCV evaluation. Only the coordinator commits outputs."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_THREAD_LIMIT',
            'POLARS_MAX_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')

from collections import deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import gc
from pathlib import Path
import re
import sys
import time
import weakref

import numpy as np
import pandas as pd
from . import replay,capacity,selection,statistics
from .contract import (SIZES,COUNTS,V,H,read,require,sha,digest,audit,fingerprints,
                       artifacts,specs,verify)
from ...common.partitions import publish,write

HERE=Path(__file__).parent
GIB=capacity.GIB


@contextmanager
def claim(root):
    require(not root.is_symlink() and root.resolve()==root.absolute(),root)
    root.mkdir(exist_ok=True)
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def code():
    return {p.name:sha(p) for p in HERE.glob('*.py') if p.name!='report.py'}


def freeze(root,smoke):
    for sym in COUNTS:
        proof=read(smoke/(sym+'.json'))
        require(proof['verified']==sha(smoke/'verified.json') and proof['replay']==sha(HERE/'replay.py')
                and proof['count']==8*(COUNTS[sym][0]+1),sym)
    capacity_proof=read(smoke/'capacity.json')
    require(capacity_proof['serial_equal'] and capacity_proof['source']==sha(HERE/'capacity.py'),'capacity proof')
    passed=read(smoke/'tests.json')
    require(passed['code']==code() and passed['success'],'tests')
    data=audit()
    require(data==read(smoke/'verified.json'),'smoke provenance changed')
    contract=dict(run=root.name,code=code(),trial={p.name:sha(p) for p in smoke.glob('*.json')},
                  **data,resources=dict(start=48,cap=capacity_proof['chosen'],max_workers=96,gpu=0,
                                        ram_gib=256,queue_max=2*GIB,writer=1,prefetch=1))
    artifacts.persistent(root/'manifest.json',contract)
    require(read(root/'manifest.json')==contract,'lock readback')
    return contract


class Group:
    def __init__(self,root,manifest,split,sym):
        self.key=(split,sym)
        self.name=f'analysis/{split}/{sym}'
        self.inputs=dict(manifest=sha(root/'manifest.json'),split=split,symbol=sym)
        self.pool=manifest['pools'][sym]
        self.index=manifest['index'][split][sym]
        self.edges=np.r_[0,np.cumsum(self.index['counts'])]
        self.ids=digest([s['strategy_id'] for s in specs(self.pool)])
        self.days={}
        self.scores={}
        self.stage='new'
        self.audit=None

    def resume(self,root):
        if (root/self.name/'complete.json').exists():
            self.audit=verify(root,self.name,self.inputs)['result']
            self.stage='committed'
            return True
        return False

    def allocate(self):
        shape=(1+COUNTS[self.key[1]][2],2,int(self.edges[-1]))
        self.x=np.empty(shape,np.float64)
        self.u=np.empty(shape,np.int32)
        self.stage='replay'

    def accept(self,i,result):
        x,u,info=result
        a,b=self.edges[i:i+2]
        require(i not in self.days and info['ids']==self.ids and x.dtype==np.float64 and u.dtype==np.int32
                and x.shape==u.shape==self.x[:,:,a:b].shape,(self.key,i))
        self.x[:,:,a:b]=x
        self.u[:,:,a:b]=u
        self.days[i]=info

    def begin_scores(self):
        require(sorted(self.days)==list(range(len(self.index['days']))),'missing day')
        self.audit=statistics.reconcile(self.key[0],self.pool,self.index['counts'],self.x,self.u)
        self.bench=statistics.reference(self.x,self.u,self.index)
        self.offsets=np.r_[1,1+np.cumsum([len(g['specs']) for g in self.pool['groups']])]
        self.stage='score'

    def task(self,kind,i):
        if kind=='day':
            day=self.index['days'][i]
            return replay.day_job,self.key[1],day,self.index['receipts'][day],self.pool
        a,b=self.offsets[i:i+2]
        return statistics.score,self.pool['groups'][i],self.x[a:b].copy(),self.u[a:b].copy(),self.index,self.bench

    def produce(self,folder):
        frames=[]
        summaries=[]
        packed={}
        for n in SIZES:
            gains,fail=map(np.stack,zip(*(self.scores[i][n] for i in range(len(self.pool['groups'])))))
            packed[f'gain_{n}']=gains
            packed[f'fail_{n}']=fail
            wins,totals=selection.analyze(self.pool['groups'],gains,fail,n)
            frames.append(wins)
            summaries.append(totals)
        np.savez_compressed(folder/'scores.npz',**packed)
        with np.load(folder/'scores.npz',allow_pickle=False) as f:
            require(all(np.array_equal(f[k],a) for k,a in packed.items()),'scores readback')
        for tables,name in [(frames,'winners'),(summaries,'summary')]:
            df=pd.concat(tables,ignore_index=True)
            path=folder/(name+'.parquet')
            df.to_parquet(path,engine='pyarrow',compression='zstd',index=False)
            pd.testing.assert_frame_equal(df,pd.read_parquet(path))
        timings=[self.days[i] for i in sorted(self.days)]
        return dict(**self.audit,days=len(timings),daily_fingerprint=digest([[d['key'],d['signals']] for d in timings]),
                    replay_cpu_s=sum(d['replay_seconds'] for d in timings),
                    prediction_cpu_s=sum(d['seconds'] for d in timings),
                    worker_max_kib=max(d['rss_kib'] for d in timings),arrays=2,bytes=self.x.nbytes+self.u.nbytes)

    def finish(self,root):
        free=capacity.resources(root)['free']
        started=time.monotonic()
        publish(root,self.name,self.inputs,self.produce)
        require(self.resume(root),'commit lost')
        refs=[weakref.ref(self.x),weakref.ref(self.u)]
        del self.x,self.u,self.bench,self.scores,self.days
        gc.collect()
        require(all(r() is None for r in refs),'live consumer')
        capacity.log(root,stage='release',group=self.name,bytes=self.audit['bytes'],free_before=free,
                     free_after=capacity.resources(root)['free'],commit_s=time.monotonic()-started)
        print('committed and released',self.name,self.audit,flush=True)


def unique_tasks(jobs):
    q=deque(jobs)
    require(len(q)==len(set(q)),'duplicate task admission')
    return q


def jobs_for(groups):
    # Each worker owns one active date from inference through both simulations, no date spool.
    return unique_tasks(('day',g,i) for split in (V,H) for i in range(60 if split==V else 219)
                        for g in groups if g.key[0]==split and g.stage!='committed')


def schedule(root,manifest,groups):
    q=jobs_for(groups)
    if not q:
        return
    cap=manifest['resources']['cap']
    level=48
    ctx=capacity.context()
    started=last=time.monotonic()
    active={}
    seen=set()
    total=orders=0
    first=capacity.resources(root)
    with ProcessPoolExecutor(cap,mp_context=ctx,initializer=replay.init,initargs=(ctx.Semaphore(2),)) as pool:
        while q or active:
            snap=capacity.resources(root)
            now=time.monotonic()
            if now-started>15 and level<cap and capacity.room(snap,256,3*GIB*(cap-level)):
                level+=16
            if not capacity.room(snap,256):
                level=max(1,level-16)
            elif level<48:
                level=min(level+16,48)
            # Reserve only unmaterialized process peaks. No preloaded daily queues.
            resident=max(0,snap['pss']-first['pss'])
            while q and len(active)<level:
                reserve=max(0,3*GIB*(len(active)+1)-resident)
                if not capacity.room(snap,256,reserve):
                    break
                item=q.popleft()
                kind,g,i=item
                require(item not in seen,'duplicate admission')
                seen.add(item)
                if g.stage=='new':
                    g.allocate()
                active[pool.submit(*g.task(kind,i))]=item
            if now-last>=20 or not total and last==started:
                # Worst in-flight job (9 seeds, 2 fills, 20,148 parents plus indices and baseline) < 8 MiB.
                latency=capacity.log(root,stage='active',running=len(active),cap=level,pending=len(q),
                         complete=total,orders=orders,orders_s=orders/max(.001,now-started),
                         queue_upper_bytes=len(active)*8*2**20,**snap)
                print(time.strftime('%T'),'running',len(active),level,'finished',total,'orders',orders,
                      'pss GiB',round(snap['pss']/GIB,1),'write ms',round(latency*1000,2),flush=True)
                last=now
            if not active:
                time.sleep(3)
                continue
            ready=wait(active,timeout=4,return_when=FIRST_COMPLETED).done
            for f in ready:
                kind,g,i=active.pop(f)
                if kind=='day':
                    g.accept(i,f.result())
                    total+=1
                    orders+=g.days[i]['orders']
                    capacity.log(root,stage='date_complete',group=g.name,position=i,**g.days[i])
                    if len(g.days)==len(g.index['days']):
                        g.begin_scores()
                        print('reconciled',g.name,g.audit,flush=True)
                        q.extendleft(('score',g,j) for j in range(len(g.pool['groups'])))
                else:
                    g.scores[i]=f.result()
                    if len(g.scores)==len(g.pool['groups']):
                        g.finish(root)
            ready.clear()


def main(run_id):
    require(Path.cwd()==Path(__file__).resolve().parents[4] and re.fullmatch('execution_plan10_[0-9]{8}_[0-9]{2}',run_id),run_id)
    root=artifacts.RUNS/run_id
    smoke=artifacts.RUNS/(run_id+'_smoke')
    with claim(root):
        if (root/'complete.json').exists():
            for rel,h in read(root/'complete.json')['partitions'].items():
                require(sha(root/rel/'complete.json')==h,rel)
                verify(root,rel)
            return
        manifest=freeze(root,smoke)
        before=capacity.resources(root)
        groups=[Group(root,manifest,t,s) for t in (V,H) for s in COUNTS]
        for g in groups:
            g.resume(root)
        schedule(root,manifest,groups)
        totals={t:sum(g.audit['orders'] for g in groups if g.key[0]==t) for t in (V,H)}
        require(totals=={V:18900480,H:68934400} and all(g.stage=='committed' for g in groups),'coverage')
        require(manifest['sources']==fingerprints() and manifest['code']==code(),'inputs changed')
        after=capacity.resources(root)
        if not (root/'released.json').exists():
            write(root/'released.json',dict(orders=totals,temporary_files=0,live_arrays=0,
                arrays=sum(g.audit['arrays'] for g in groups),bytes=sum(g.audit['bytes'] for g in groups),
                free_before=before['free'],free_after=after['free']))
        write(root/'complete.json',dict(run_id=run_id,manifest=sha(root/'manifest.json'),
              partitions={g.name:sha(root/g.name/'complete.json') for g in groups},
              released=sha(root/'released.json'),totals=totals))
        print('DONE',totals,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
