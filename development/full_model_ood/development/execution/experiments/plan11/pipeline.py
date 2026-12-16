"""Run one commodity at a time after both prediction matrices have been frozen."""
from ..plan9 import run as R, workers as W, analysis, compact
from ..plan9.run import (FIT,VALID,TEST,persistent,read,write,verify,digest,sha,publish,
                         Queue,GIB,batch_groups,Path,tempfile,shutil,os,fcntl)
from .register import register
from .dispatch import StageQueue
from .market import configure,WINDOWS,FOLDS,PRODUCTS
from .predict import run_path
import sys
import time

if 'ORDEREXEC_SHFE' in os.environ:
    configure(os.environ['ORDEREXEC_SHFE'])


def populate(root,pr,ram,split,sym,day,fold):
    if os.environ['ORDEREXEC_SHFE']!='AU' or day!='2022-08-02':
        return W.populate(root,pr,ram,split,sym,day,fold)
    public,cases=W.parents(sym,day)
    assert split==FIT and not cases and len(public['skipped'])==36
    pred=W.model(pr,sym,fold)
    data,audit=W.predict.predict_day(pred,day)
    scores=W.predict.score_day(pred,day,data)
    assert audit['ready']==0 and sum(scores['valid'])==0
    rel=f'parents/{sym}/{day}'
    def produce(folder):
        write(folder/'parents.json',public)
        write(folder/'oof.json',audit)
        write(folder/'scores.json',scores)
        return dict(parents=0,signals=digest(audit),scores=digest(scores),day=day,
                    symbol=sym,split=split,fold=fold,reason='crossed_book')
    inp=dict(forecast=pred.identity,day=day,symbol=sym,split=split,manifest=sha(root/'manifest.json'))
    with W.gate:
        return rel,publish(root,rel,inp,produce)


class CommodityQueue(StageQueue):
    def submit(self,phase,fn,jobs,worker_gib,ceiling,reserve):
        if fn is W.populate:
            fn,ceiling=populate,24
        super().submit(phase,fn,jobs,worker_gib,ceiling,reserve)


def train(q,pr,reg,m,room):
    root=q.root
    sy='IM'
    days=m['dates'][FIT][sy]
    if not (root/'freeze.json').exists():
        from .early import reuse
        class Attach:
            root,ram=q.root,q.ram
            def submit(self,phase,fn,jobs,*args):
                q.submit(phase,fn,reuse(q.root,pr,q.ram,jobs),*args)
        keys=R.prepare(Attach(),pr,m,FIT,sy,room)
        used={d for d in days if verify(root,f'parents/IM/{d}')['result']['parents']}
        assert set(days)-used==({'2022-08-02'} if m['product']=='AU' else set())
        for method in ('maker_taker','discrete_dp'):
            jobs=[(root,q.ram,sy,d,method) for d in days if d in used]
            q.submit('collect',W.collect,jobs,2,24,room)
        for w in ('D1','D6','D2','D3','D4','D5'):
            dates=tuple(days[-WINDOWS[w]:])
            eligible=tuple(d for d in dates if d in used)
            persistent(root/f'audit/windows/{w}.json',dict(calendar=list(dates),eligible=list(eligible),
                       receipts=digest({d:keys[d] for d in dates})))
            fit_window(q,reg,w,keys,dates,eligible,room)
    hashes={d:sha(root/f'parents/IM/{d}/complete.json') for d in days}
    windows={w:digest(dict(list(hashes.items())[-n:])) for w,n in WINDOWS.items()}
    receipts={}
    for fid,s in reg['fits'].items():
        path=s['folder']
        meta=verify(root,path)
        assert meta['inputs']['spec']==s and meta['inputs']['registry']==reg['contract']
        assert meta['result']['fit_id']==fid and meta['inputs']['dates']==windows[s['window']]
        receipts[fid]=sha(root/path/'complete.json')
    assert len(receipts)==4914
    persistent(root/'freeze.json',dict(fits=receipts,manifest=sha(root/'manifest.json'),
                                      registry=sha(root/'registry.json'),prediction=sha(pr/'freeze.json')))


def fit_window(q,reg,w,keys,dates,days,room):
    sym="IM"
    fits=[f for f in reg['fits'].values() if f['window']==w and f['symbol']==sym]
    refs={d:keys[d] for d in dates}
    tables={}
    for method in (['maker_taker','discrete_dp'] if sym=='IM' else ['maker_taker']):
        tables[method]=W.combine_shared(q.root,q.ram,method,sym,days)
    for privileged in (False,True):
        subset=[f for f in fits if (f['source']=='oracle')==privileged]
        sources=sorted({s['source'] for s in subset})
        q.submit('scales',W.prepare_baseline,
                 [(q.root,q.ram,sym,days,s) for s in sources],7,8,room)
        jobs=[]
        for spec in sorted(subset,key=lambda s:(s['source'],s['method_id'],s['variant'])):
            method=spec['method_id']
            shared,h=(None,None) if method.startswith('PPO') else tables['maker_taker' if method=='E7' else 'discrete_dp']
            contract=dict(spec=spec,registry=reg['contract'],dates=digest(refs),shared=h)
            if not shared:
                contract['baseline']=sha(q.ram/'baselines'/sym/days[0]/spec['source'])
            jobs.append((q.root,q.ram,days,spec,contract,shared))
        q.submit('fit_'+w,W.fit_one,jobs,4 if w in ('D1','D2') else 6,64,room)
    for p,_ in tables.values():
        shutil.rmtree(p)
    shutil.rmtree(q.ram/'baselines'/sym/days[0])
    print('fitted',sym,w,len(fits),flush=True)


def split_run(q,pr,reg,manifest,split,room):
    root=q.root
    lock=read(root/'review.lock.json') if split==TEST else None
    if lock and (lock['freeze']!=sha(root/'freeze.json') or
                 lock['validation']!=sha(root/'analysis'/VALID/'complete.json') or
                 lock['inventory']!=sha(root/'audit'/VALID/'receipts.json') or
                 lock['review_ids']!=verify(root,'analysis/'+VALID)['result']['review_ids']):
        raise ValueError('model or selection lock changed')
    ids=set(lock['review_ids']) if lock else None
    expected=R.Counter()
    inventory={}
    phase=f'analysis/{split}'
    analyzed=(root/phase/'complete.json').exists()
    for sym in ('IM',):
        groups=batch_groups([s for s in reg['strategies'] if s['symbol']==sym and
                             (ids is None or s['strategy_id'] in ids)])
        days=manifest['dates'][split][sym]
        if not analyzed:
            R.prepare(q,pr,manifest,split,sym,room)
            for oracle in (False,True):
                jobs=((root,q.ram,split,sym,d,b,specs) for d in days for b,specs in groups.items()
                      if b.startswith('oracle_')==oracle)
                q.submit(split,W.replay,jobs,2,48,room)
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
    from .pbo import compute
    compute(root,split,reg,ids)
    compact.release(root,split,inventory)
    return sum(expected.values())


def release(root,pr,reg):
    """Delete only inventoried, disposable payloads after both consumers reconcile."""
    for split in (VALID,TEST):
        verify(root,'analysis/'+split)
        assert verify(root,'pbo/'+split)['result']['groups']==133
        assert read(root/f'audit/{split}/released.json')['inventory']==sha(root/f'audit/{split}/receipts.json')
    record=root/'audit/disposable.json'
    if not record.exists():
        entries={}
        def inventory(base,rel,names):
            meta=verify(base,rel)
            for key,attrs in meta['files'].items():
                if Path(key).name in names:
                    entries[str(base/rel/key)]=[attrs['sha256'],attrs['bytes']]
        for job in read(pr/'manifest.json')['tasks']:
            inventory(pr,'models/IM/'+job['fold']+'/'+job['source'],{'model.pt','models.joblib'})
        for fit in reg['fits'].values():
            inventory(root,fit['folder'],{'checkpoint.pt','routes.npz','values.json','samples.parquet'})
        for receipt in (root/'fit/shared').glob('*/IM/*/complete.json'):
            inventory(root,str(receipt.parent.relative_to(root)),
                      {'trajectories.parquet','transitions.parquet','counterfactuals.parquet','replays.parquet'})
        write(record,entries)
    entries=read(record)
    for key,(fingerprint,size) in entries.items():
        path=Path(key)
        if not any(path.resolve().is_relative_to(d.resolve()) for d in (pr/'models',root/'fit')):
            raise ValueError(key)
        if path.exists():
            if path.is_symlink() or path.stat().st_size!=size or sha(path)!=fingerprint:
                raise ValueError(key)
            path.unlink()
    persistent(root/'audit/released.json',dict(inventory=sha(record),files=len(entries),
                                             bytes=sum(v[1] for v in entries.values())))
    persistent(root/'complete.json',dict(release=sha(root/'audit/released.json'),
               phases={rel:sha(root/rel/'complete.json') for split in (VALID,TEST)
                       for rel in ('analysis/'+split,'pbo/'+split)}))


def run(product,name):
    pr=run_path(product,name)
    root=register(product,name)
    m=read(root/'manifest.json')
    reg=read(root/'registry.json')
    pred=read(pr/'freeze.json')
    assert pred['manifest']==m['prediction'] and pred['product']==product
    folds={}
    for f in FOLDS:
        rel=f'selections/IM/{f}'
        assert pred['selections'][f]==sha(pr/rel/'complete.json')
        sel=verify(pr,rel)['result']
        folds[f]=dict(m['folds']['IM'][f],tolerance_ns=sel['tolerance_ns'])
    persistent(root/'references/predict.json',dict(folds={'IM':folds},freeze=sha(pr/'freeze.json')))
    persistent(root/'references/runner.json',{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'audit/disposable.json').exists():
            return release(root,pr,reg)
        for stage in (FIT,VALID,TEST):
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix=root.name+'_') as ram:
                q=CommodityQueue(root,Path(ram),max_workers=96)
                if stage==FIT:
                    train(q,pr,reg,m,36*GIB)
                    from .early import cleanup
                    cleanup(root,pr)
                else:
                    split_run(q,pr,reg,m,stage,28*GIB)
            print(product,stage,'verified',flush=True)
        release(root,pr,reg)


if __name__=='__main__':
    if len(sys.argv)==3:
        run(*sys.argv[1:])
    else:
        import subprocess
        name=sys.argv[1]
        while not all((run_path(x,name)/'freeze.json').exists() for x in PRODUCTS):
            with (R.PREDICT/'plan11.lock').open('r') as gate:
                try:
                    fcntl.flock(gate,fcntl.LOCK_SH|fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(60)
                    continue
                if not all((run_path(x,name)/'freeze.json').exists() for x in PRODUCTS):
                    raise RuntimeError('prediction scheduler exited without freezing')
        for x in PRODUCTS:
            subprocess.run([sys.executable,'-Bu','-m',__spec__.name,x,name],check=True)
