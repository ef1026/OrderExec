"""Server admission trial for the shared, multiprocessing execution pipeline."""
from .run import RUNS,PREDICT,Queue,workers,sha,digest,read,write,verify,artifacts,FIT,SYMBOLS,GIB
from pathlib import Path
from hashlib import sha256
import argparse
import tempfile
import re
from collections import defaultdict
from . import storage


def trial(q,pr):
    root,ram=q.root,q.ram
    cal=artifacts.calendar()
    dates=cal['dates'][FIT]
    if not read(pr/'manifest.json')['smoke']:
        raise ValueError('probe needs smoke predictors')
    verify(pr,'audit/forecast')
    reg=artifacts.registry(digest(cal))
    subset=[s for s in reg['strategies'] if s['window'] in (None,'D1')
            and s['source'] in ('P0','P6_s0','none','zero','oracle','blind') and s['policy_seed'] in (None,0)]
    fit_ids={s['fit_id'] for s in subset if s['fit_id']}
    fits={k:v for k,v in reg['fits'].items() if k in fit_ids}
    write(root/'registry.json',dict(strategies=subset,fits=fits))
    write(root/'manifest.json',dict(smoke=True,sources=artifacts.files(),predict=pr.name,
          train={s:dates[s][:2] for s in SYMBOLS},probe={s:dates[s][2:4] for s in SYMBOLS}))
    write(root/'references/predict.json',dict(folds={s:{'F1':dict(output=dates[s][:4],tolerance_ns=read(
          pr/f'selections/{s}/F1/selection.json')['tolerance_ns'])} for s in SYMBOLS}))
    q.submit('smoke_OOF',workers.populate,
             [(root,pr,ram,FIT,s,d,'F1') for s in SYMBOLS for d in dates[s][:4]],4,8,GIB)
    from .overlap import verify_day
    from development.predict.common.plan9_data import fingerprint
    for s in SYMBOLS:
        sel=read(pr/f'selections/{s}/F1/selection.json')
        identity=fingerprint({k:v for k,v in sel.items() if k!='freeze_time'})
        for day in dates[s][:4]:
            verify_day(root,f'parents/{s}/{day}',identity,day,s,'F1',sha(root/'manifest.json'))
    print('OOF and execution inputs ready',flush=True)
    totals={}
    for s in SYMBOLS:
        train=tuple(dates[s][:2])
        names=['maker_taker']+(['discrete_dp'] if s=='IM' else [])
        q.submit('smoke_exploration',workers.collect,[(root,ram,s,d,m) for m in names for d in train],2,4,GIB)
        shared={m:workers.combine_shared(root,ram,m,s,train)[0] for m in names}
        for sources in (['P0','P6_s0','blind'],['oracle']):
            q.submit('smoke_scales',workers.prepare_baseline,[(root,ram,s,train,p) for p in sources],3,4,GIB)
            jobs=[]
            for f in fits.values():
                if f['symbol']==s and f['source'] in sources:
                    m=f['method_id']
                    folder=None if m.startswith('PPO') else shared['maker_taker' if m=='E7' else 'discrete_dp']
                    jobs.append((root,ram,train,f,dict(spec=f,smoke=True),folder,True))
            q.submit('smoke_fit',workers.fit_one,jobs,3,16,GIB)
        print(s,'fitted',flush=True)
    if list((root/'fit').rglob('beta_*.npz')):
        raise ValueError('unexpected raw samples in summary run')
    write(root/'freeze.json',dict(fits={k:sha(root/v['folder']/'complete.json') for k,v in fits.items()}))
    economic={}
    for s in SYMBOLS:
        specs=[i for i in subset if i['symbol']==s]
        totals[s]={}
        for n in (32,64,128):
            groups=defaultdict(list)
            for i in specs:
                groups[i['source']=='oracle'].append(i)
            split='probe_'+str(n)
            size=compact_size=0
            records=0
            for oracle,rows in groups.items():
                jobs=[(root,ram,split,s,d,('oracle_' if oracle else 'ordinary_')+str(j),rows[j:j+n],True)
                      for d in dates[s][2:4] for j in range(0,len(rows),n)]
                q.submit(split,workers.replay,jobs,2,8,GIB)
                for _,_,_,_,day,batch,part,_ in jobs:
                    path=f'daily/{split}/{s}/{day}/{batch}'
                    receipt=verify(root,path)
                    compact_size+=receipt['result']['compact']['bytes']
                    size+=sum(x['bytes'] for x in receipt['files'].values())
                    parents=read(root/'parents'/s/day/'parents.json')['parents']
                    restored=storage.restore(root/path,receipt['result'],parents,root.name,split,
                                             storage.KEYS+storage.FIELDS+storage.DIAGNOSTIC_COLS)
                    if len(restored)!=len(parents)*2*len(part):
                        raise ValueError('lost evaluation rows')
                    for i,item in enumerate(part):
                        key=(s,day,item['strategy_id'])
                        x=restored.slice(i*len(parents)*2,len(parents)*2).drop(['split'])
                        h=sha256(repr(x.to_pylist()).encode()).hexdigest()
                        if economic.setdefault(key,h)!=h:
                            raise ValueError(f'batch-dependent evaluation: {key}')
                    records+=len(restored)
            totals[s][str(n)]=dict(bytes=size,compact_bytes=compact_size,rows=records,strategies=len(specs),days=2)
            print(s,n,totals[s][str(n)],flush=True)
    write(root/'complete.json',dict(smoke=True,fits=len(fits),results=totals,
          economic=digest(sorted(economic.items())),freeze=sha(root/'freeze.json'),
          manifest=sha(root/'manifest.json'),registry=sha(root/'registry.json')))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('predict')
    args=parser.parse_args()
    if (Path.cwd()!=Path(__file__).resolve().parents[4] or not re.fullmatch(r'execution_plan9_\d{8}_\d{2}_smoke',args.run_id)
            or not re.fullmatch(r'predict_plan9_\d{8}_\d{2}_smoke',args.predict)):
        raise ValueError('invalid probe path')
    root=RUNS/args.run_id
    root.mkdir()
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix=args.run_id) as d:
        trial(Queue(root,Path(d),16,1),PREDICT/args.predict)


if __name__=='__main__':
    main()
