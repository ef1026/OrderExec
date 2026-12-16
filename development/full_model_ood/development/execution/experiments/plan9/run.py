"""Plan9 full execution pipeline. Forecast training is a separately frozen input."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_THREAD_LIMIT',
            'POLARS_MAX_THREADS','NUMEXPR_NUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
import argparse
from collections import Counter
import fcntl
from pathlib import Path
import re
import shutil
import tempfile
import time
from . import analysis,workers,artifacts,compact
from .artifacts import RUNS,PREDICT,batch_groups,persistent
from .registry import FOLDS,SYMBOLS,WINDOWS,SPLITS,sha,digest
from .dispatch import Queue,projected,GIB,capacity
from ...common.partitions import write,publish,verify
from ...common.plan8_registry import read

FIT,VALID,TEST=SPLITS


def reserve(budget,split):
    remaining=budget['statistics']
    if split==FIT:
        remaining+=budget['fits']+budget['shared']
    # Summary publication releases this split's temporary inputs before the next one.
    periods=(TEST,) if split==TEST else (VALID,TEST)
    remaining+=sum(n for k,n in budget['overhead'].items() if split!=TEST or k.endswith(TEST))
    remaining+=max(sum(n for k,n in budget['replay'].items() if k.endswith(t)) for t in periods)
    return int(remaining*budget['io_margin'])


def await_predict(pr):
    """Only wait on an active forecast scheduler. Never treat a stale lock as progress."""
    with (pr/'scheduler.lock').open('rb') as f:
        while not (pr/'freeze.json').is_file():
            try:
                fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(120)
                continue
            if not (pr/'freeze.json').is_file():
                raise RuntimeError('prediction scheduler exited before freezing the full matrix')


def prepare(q,pr,manifest,split,sym,room):
    lookup={day:f for f in FOLDS for day in manifest['folds'][sym][f]['output']}
    days=manifest['dates'][split][sym]
    if split==TEST and not (q.root/'review.lock.json').exists():
        raise ValueError('review not locked')
    jobs=[(q.root,pr,q.ram,split,sym,d,lookup[d]) for d in days]
    q.submit('OOF' if split==FIT else 'inference_'+split,workers.populate,jobs,4,32,room)
    keys={}
    for day in days:
        key=f'parents/{sym}/{day}'
        info=verify(q.root,key)
        if info['result']['fold']!=lookup[day] or info['result']['split']!=split:
            raise ValueError('wrong inference snapshot')
        keys[day]=sha(q.root/key/'complete.json')
    persistent(q.root/'audit'/split/f'{sym}.json',keys)
    return keys


def fit_window(q,reg,manifest,sym,w,keys,room):
    days=tuple(manifest['dates'][FIT][sym][-WINDOWS[w]:])
    fits=[f for f in reg['fits'].values() if f['window']==w and f['symbol']==sym]
    refs={d:keys[d] for d in days}
    tables={}
    for method in (['maker_taker','discrete_dp'] if sym=='IM' else ['maker_taker']):
        tables[method]=workers.combine_shared(q.root,q.ram,method,sym,days)
    for privileged in (False,True):
        subset=[f for f in fits if (f['source']=='oracle')==privileged]
        sources=sorted({s['source'] for s in subset})
        q.submit('scales',workers.prepare_baseline,
                 [(q.root,q.ram,sym,days,s) for s in sources],7,8,room)
        jobs=[]
        for spec in sorted(subset,key=lambda s:(s['source'],s['method_id'],s['variant'])):
            method=spec['method_id']
            shared,h=(None,None) if method.startswith('PPO') else tables['maker_taker' if method=='E7' else 'discrete_dp']
            contract=dict(spec=spec,registry=reg['contract'],dates=digest(refs),shared=h)
            if not shared:
                contract['baseline']=sha(q.ram/'baselines'/sym/days[0]/spec['source'])
            jobs.append((q.root,q.ram,days,spec,contract,shared))
        q.submit('fit_'+w,workers.fit_one,jobs,4 if w in ('D1','D2') else 6,64,room)
    for p,_ in tables.values():
        shutil.rmtree(p)
    shutil.rmtree(q.ram/'baselines'/sym/days[0])
    print('fitted',sym,w,len(fits),flush=True)


def train(q,pr,reg,manifest,room,rolling=False):
    root=q.root
    if rolling:
        from .overlap import fit_available
        fit_available(q,pr,reg,manifest,room,fit_window)
    elif not (root/'freeze.json').exists():
        keys={}
        for sym in SYMBOLS:
            keys[sym]=prepare(q,pr,manifest,FIT,sym,room)
            for method in (['maker_taker','discrete_dp'] if sym=='IM' else ['maker_taker']):
                jobs=[(root,q.ram,sym,d,method) for d in keys[sym]]
                q.submit('collect',workers.collect,jobs,2,24,room)
        for w in ('D1','D6','D2','D3','D4','D5'):
            for sym in SYMBOLS:
                fit_window(q,reg,manifest,sym,w,keys[sym],room)
    receipts={}
    windows={}
    for sym in SYMBOLS:
        hashes={d:sha(root/f'parents/{sym}/{d}/complete.json') for d in manifest['dates'][FIT][sym]}
        for w,length in WINDOWS.items():
            windows[sym,w]=digest(dict(list(hashes.items())[-length:]))
    for fid,f in reg['fits'].items():
        path=f['folder']
        meta=verify(root,path)
        if (meta['inputs']['spec']!=f or meta['inputs']['registry']!=reg['contract'] or
                meta['result']['fit_id']!=fid or meta['inputs']['dates']!=windows[f['symbol'],f['window']]):
            raise ValueError('invalid fit or training window')
        receipts[fid]=sha(root/path/'complete.json')
    if len(receipts)!=9954:
        raise ValueError('fit matrix incomplete')
    persistent(root/'freeze.json',dict(fits=receipts,manifest=sha(root/'manifest.json'),
                                      registry=sha(root/'registry.json'),prediction=sha(pr/'freeze.json')))


def split_run(q,pr,reg,manifest,split,room):
    root=q.root
    lock=read(root/'review.lock.json') if split==TEST else None
    if lock and (lock['freeze']!=sha(root/'freeze.json') or
                 lock['validation']!=sha(root/'analysis'/VALID/'complete.json') or
                 lock['inventory']!=sha(root/'audit'/VALID/'receipts.json') or
                 lock['review_ids']!=verify(root,'analysis/'+VALID)['result']['review_ids']):
        raise ValueError('model or selection lock changed')
    ids=set(lock['review_ids']) if lock else None
    expected=Counter()
    inventory={}
    phase=f'analysis/{split}'
    analyzed=(root/phase/'complete.json').exists()
    for sym in SYMBOLS:
        groups=batch_groups([s for s in reg['strategies'] if s['symbol']==sym and
                             (ids is None or s['strategy_id'] in ids)])
        days=manifest['dates'][split][sym]
        if not analyzed:
            prepare(q,pr,manifest,split,sym,room)
            for oracle in (False,True):
                jobs=((root,q.ram,split,sym,d,b,specs) for d in days for b,specs in groups.items()
                      if b.startswith('oracle_')==oracle)
                q.submit(split,workers.replay,jobs,2,48,room)
        for day in days:
            n=verify(root,f'parents/{sym}/{day}')['result']['parents']
            for batch,specs in groups.items():
                rel=f'daily/{split}/{sym}/{day}/{batch}'
                meta=verify(root,rel)
                if (meta['inputs']['freeze']!=sha(root/'freeze.json') or
                        meta['inputs']['strategies']!=digest(specs) or
                        meta['result']['rows']!=2*len(specs)*n):
                    raise ValueError('invalid economic replay')
                expected[sym]+=meta['result']['rows']
                inventory[rel]=sha(root/rel/'complete.json')
    inv=root/'audit'/split/'receipts.json'
    persistent(inv,inventory)
    meta=publish(root,phase,dict(inventory=sha(inv),freeze=sha(root/'freeze.json')),
                 lambda folder:analysis.analyze(root,split,folder))
    if meta['result']['rows']!=sum(expected.values()):
        raise ValueError('statistics and replay population differ')
    if split==VALID:
        persistent(root/'review.lock.json',dict(review_ids=meta['result']['review_ids'],
                   freeze=sha(root/'freeze.json'),validation=sha(root/phase/'complete.json'),
                   inventory=sha(inv)))
    compact.release(root,split,inventory)
    return sum(expected.values())


def deliver(root,totals):
    path='report_revisions/v001'
    deps={f'analysis/{s}':sha(root/'analysis'/s/'complete.json') for s in (VALID,TEST)}
    meta=publish(root,path,dict(upstream=deps,lock=sha(root/'review.lock.json')),
                 lambda folder:analysis.report(root,folder))
    for name in [r['path'] for r in meta['result']['figures']]+['report9.md']:
        src=root/path/name
        dst=Path('development/report')/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            with src.open('rb') as a,dst.open('xb') as b:
                shutil.copyfileobj(a,b)
        if sha(dst)!=sha(src):
            raise ValueError(f'report path conflict: {dst}')
    persistent(root/'complete.json',dict(run_id=root.name,totals=totals,freeze=sha(root/'freeze.json'),
               review=sha(root/'review.lock.json'),report=sha(root/path/'complete.json')))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--predict',required=True)
    parser.add_argument('--smoke',required=True)
    parser.add_argument('--workers',type=int,choices=(4,8,16,24,32,48,64),default=64)
    parser.add_argument('--writers',type=int,choices=(1,2),default=1)
    parser.add_argument('--batch',type=int,choices=(32,64,128),default=128)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--wait-for-predict',action='store_true')
    parser.add_argument('--rolling',action='store_true')
    parser.add_argument('--preparation')
    args=parser.parse_args()
    if Path.cwd()!=Path(__file__).resolve().parents[4]:
        raise ValueError('run from the project root')
    for name,pattern,suffix in [(args.run_id,'execution',''),(args.smoke,'execution','_smoke'),
                                (args.predict,'predict','')]:
        if not re.fullmatch(pattern+r'_plan9_\d{8}_\d{2}'+suffix,name):
            raise ValueError('invalid identity')
    root,smoke,pr=RUNS/args.run_id,RUNS/args.smoke,PREDICT/args.predict
    if args.wait_for_predict:
        await_predict(pr)
    if not args.rolling and not (pr/'freeze.json').exists():
        raise ValueError('formal predictors not yet frozen')
    while True:
        state=capacity(RUNS,'/dev/shm')
        if state['free']>(11+state['prior_workers']*4)*GIB:
            break
        time.sleep(120)
    if not args.resume:
        if args.rolling and (root/'early/manifest.json').exists():
            if (root/'manifest.json').exists():
                raise ValueError('existing execution run requires resume')
        else:
            root.mkdir()
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'complete.json').exists():
            raise ValueError('already complete')
        if args.preparation:
            if not args.rolling or not re.fullmatch(r'execution_plan9_\d{8}_\d{2}',args.preparation):
                raise ValueError('invalid upstream preparation identity')
            src=RUNS/args.preparation
            persistent(root/'references/preparation.json',dict(run=src.name,
                early=sha(src/'early/complete.json'),market=sha(src/'market/complete.json')))
        manifest,reg=artifacts.setup(root,pr,smoke,args.batch,args.rolling)
        b=projected(smoke,reg)
        persistent(root/'audit/capacity.json',b)
        totals={}
        for split in SPLITS:
            if split==TEST:
                b=projected(smoke,reg,set(read(root/'review.lock.json')['review_ids']))
                persistent(root/'audit/review_capacity.json',b)
            room=reserve(b,split)
            print('phase',split,'reserved GiB',round(room/GIB,2),flush=True)
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix=root.name+'_') as tmp:
                q=Queue(root,Path(tmp),args.workers,args.writers)
                if split==FIT:
                    train(q,pr,reg,manifest,room,args.rolling)
                    totals[split]=len(reg['fits'])
                else:
                    totals[split]=split_run(q,pr,reg,manifest,split,room)
        deliver(root,totals)


if __name__=='__main__':
    main()
