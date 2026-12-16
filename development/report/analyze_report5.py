"""Plan5 paired uncertainty and contrasts; never selects on evaluation results."""
import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'development/predict')]
import numpy as np
import pandas as pd
from development.execution.sweep_run import read,check_lock,guard
from development.execution.local_analysis import load_parents
from development.execution.experiment import dump,sha,verify_partition
from method.model_executor.statistics import bootstrap_distribution

FIELDS=['mean_is_bps','p95_is_bps','cvar95_is_bps','completion','unfilled']


def boot(cost,completed,unfilled,days,repeats=2000):
    first=bootstrap_distribution(cost,completed,days,repeats)
    unique,di=np.unique(days,return_inverse=True)
    draws=np.random.default_rng(0).integers(0,len(unique),(repeats,len(unique)))
    sums=np.bincount(di,weights=unfilled,minlength=len(unique))
    return np.column_stack([first,sums[draws].sum(axis=1)])


def verify_boot():
    c=np.array([1.,2.,2.,5.,-1.,4.]);done=np.array([1,1,0,1,0,1]);left=np.array([0,0,2,0,5,0])
    days=np.array(['a','a','b','b','c','c']);draws=np.random.default_rng(0).integers(0,3,(37,3));expected=[]
    for draw in draws:
        ix=np.concatenate([np.flatnonzero(days==('a','b','c')[d]) for d in draw]);x=c[ix];q=np.quantile(x,.95)
        expected.append([x.mean(),q,x[x>=q].mean(),done[ix].mean(),left[ix].sum()])
    np.testing.assert_allclose(boot(c,done,left,days,37),expected,atol=1e-12,rtol=0)


def bootstrap_task(args):
    run,split,symbol,names=args;out=ROOT/'development/execution/runs'/run;m=read(out/'manifest.json')
    check_lock(out,m);target=out/'uncertainty'/split/symbol;target.mkdir(parents=True,exist_ok=True)
    pending=[]
    for name in names:
        marker=target/f'{name}.json'
        if marker.exists():
            r=read(marker);assert r['selection_lock']==sha(out/'selection.lock.json')
            assert r['script']==sha(Path(__file__)) and r['sha256']==sha(target/f'{name}.npz')
        else:pending.append(name)
    if not pending:return len(names)
    cols=['parent','strategy','fill','day','is_bps','completed','unfilled','behavior_sha256']
    frame=load_parents(out,m,split,symbol,pending,cols)
    for name in pending:
        p=frame[(frame.strategy==name)&(frame['fill']=='queue')].sort_values('parent')
        c=frame[(frame.strategy==name)&(frame['fill']=='cross')].sort_values('parent')
        for col in cols:
            if col!='fill':np.testing.assert_array_equal(p[col].to_numpy(),c[col].to_numpy())
        values=boot(p.is_bps.to_numpy(),p.completed.to_numpy(),p.unfilled.to_numpy(),p.day.to_numpy())
        path=target/f'{name}.npz';np.savez_compressed(path,distribution=values)
        dump(target/f'{name}.json',dict(selection_lock=sha(out/'selection.lock.json'),script=sha(Path(__file__)),
             sha256=sha(path),parents=len(p),dates=sorted(p.day.unique()),
             cross='Independent replays verified identical per parent; same paired bootstrap applies'))
    return len(names)


def entities(m,selection,summary):
    regs=[r for r in m['registry'] if r['strategy'] in selection['ci_strategies']]
    items={}
    for r in regs:
        eid=r['strategy'] if r['kind']=='twap' else f"{r['unit']}_g{r['grid_i']}_b{r['grid_j']}"
        if eid not in items:items[eid]={'id':eid,'members':[],**{k:r.get(k) for k in
            ('symbol','scheme','unit','kind','group','method','gamma','xi_scale','grid_i','grid_j','old_parameter')}}
        items[eid]['members'].append(r['strategy'])
    for r in items.values():
        assert len(r['members'])==(3 if r['method']=='mlp' else 1)
        p=summary[summary.strategy.isin(r['members'])]
        assert len(p)==len(r['members'])
        r['point']={k:float(p[k].mean()) for k in FIELDS}
    return items


def compare_entities(out,m,split,selection,summary):
    es=entities(m,selection,summary);distributions={}
    for name,r in es.items():
        arrays=[]
        for member in r['members']:
            with np.load(out/'uncertainty'/split/r['symbol']/f'{member}.npz') as z:arrays.append(z['distribution'])
        distributions[name]=np.mean(arrays,axis=0)
    bykey={(r['symbol'],r['scheme'],r['kind'],r['group'],r['method'],r['gamma'],r['xi_scale']):name for name,r in es.items()}
    selected={}
    for c in selection['candidates']:
        if c['selected']:
            selected[c['unit']]=f"{c['unit']}_g{c['selected']['grid_i']}_b{c['selected']['grid_j']}"
    pairs=set()
    for name,r in es.items():
        if r['kind']=='twap':continue
        base=f"{r['symbol']}_{r['scheme']}_twap";pairs.add((name,base,'vs_twap'))
        oracle=bykey.get((r['symbol'],r['scheme'],'oracle',None,'oracle',r['gamma'],r['xi_scale']))
        if r['kind']=='model' and oracle:pairs.add((name,oracle,'same_parameter_oracle'))
        if r['scheme']=='B':
            a=bykey.get((r['symbol'],'A',r['kind'],r['group'],r['method'],r['gamma'],r['xi_scale']))
            if a:pairs.add((name,a,'same_parameter_B_minus_A'))
    for c in selection['candidates']:
        lp=c.get('legacy_selected')
        if lp:
            ln=f"{c['unit']}_g{lp['grid_i']}_b{lp['grid_j']}"
            old=[eid for eid,e in es.items() if e['unit']==c['unit'] and e['old_parameter']]
            assert len(old)==1;pairs.add((ln,old[0],'legacy_minus_old'))
            if c['unit'] in selected:pairs.add((selected[c['unit']],ln,'robust_minus_legacy'))
    for unit,name in selected.items():
        r=es[name]
        olds=[eid for eid,e in es.items() if e['unit']==unit and e['old_parameter']]
        assert len(olds)==1;pairs.add((name,olds[0],'selected_minus_old'))
        if r['kind']=='model':
            oracle_unit=f"{r['symbol']}_{r['scheme']}_None_oracle"
            if oracle_unit in selected:pairs.add((name,selected[oracle_unit],'separately_selected_oracle'))
        if r['scheme']=='B':
            other=unit.replace(f"{r['symbol']}_B_",f"{r['symbol']}_A_",1)
            if other in selected:pairs.add((name,selected[other],'selected_B_minus_A'))
    rows=[]
    for a,b,kind in sorted(pairs):
        r=es[a];point=es[a]['point'];ref=es[b]['point'];delta=distributions[a]-distributions[b]
        lo,hi=np.quantile(delta,[.025,.975],axis=0)
        row=dict(split=split,fill='queue',comparison=kind,entity=a,reference=b,
                 **{k:r[k] for k in ('symbol','scheme','group','method','gamma','xi_scale')})
        for i,k in enumerate(FIELDS):row.update({k+'_delta':point[k]-ref[k],k+'_ci_low':float(lo[i]),k+'_ci_high':float(hi[i])})
        rows.append(row)
    dump(out/'uncertainty'/f'{split}_entities.json',es)
    return rows


def all_point_contrasts(summary):
    rows=[]
    for (split,fill),frame in summary.groupby(['split','fill']):
        lookup={}
        for _,r in frame.iterrows():
            key=(r.symbol,r.scheme,r.kind,str(r['group']),r['method'],str(r.seed),r.gamma,r.xi_scale)
            lookup[key]=r
        for _,r in frame[frame.kind!='twap'].iterrows():
            references=[]
            if r.kind=='model':
                op=frame[(frame.symbol==r.symbol)&(frame.scheme==r.scheme)&(frame.kind=='oracle')&
                         (frame.gamma==r.gamma)&(frame.xi_scale==r.xi_scale)]
                assert len(op)==1;references.append(('same_parameter_oracle',op.iloc[0]))
                old=frame[(frame.unit==r.unit)&(frame.seed==r.seed)&frame.old_parameter]
                assert len(old)==1;references.append(('minus_old',old.iloc[0]))
            if r.scheme=='B':
                a=frame[(frame.symbol==r.symbol)&(frame.scheme=='A')&(frame.kind==r.kind)&
                    (frame['method']==r['method'])&(frame.gamma==r.gamma)&(frame.xi_scale==r.xi_scale)]
                if r.kind=='model':a=a[(a['group']==r['group'])&(a.seed==r.seed)]
                assert len(a)==1;references.append(('same_parameter_B_minus_A',a.iloc[0]))
            for kind,b in references:
                row=dict(split=split,fill=fill,strategy=r.strategy,reference=b.strategy,comparison=kind)
                row.update({k+'_delta':float(r[k]-b[k]) for k in FIELDS});rows.append(row)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--workers',type=int,default=24);args=p.parse_args()
    out=ROOT/'development/execution/runs'/args.run_id;m=guard(out);check_lock(out,m)
    assert (out/'replay_complete.json').exists();verify_boot()
    selection=read(out/'selection.json')
    dump(out/'statistics_definition.json',dict(script_sha256=sha(Path(__file__)),selection_lock=sha(out/'selection.lock.json'),
        bootstrap_source=sha(ROOT/'development/predict/method/model_executor/statistics.py'),
        repeats=2000,seed=0,fields=FIELDS,test='expanded resample including unfilled passed',
        sign='strategy minus reference',primary='queue',cross='same distribution after exact independent parent equality'))
    jobs=[]
    for split in ('validation','evaluation'):
        for symbol in ('ETF',):
            names=[r['strategy'] for r in m['registry'] if r['symbol']==symbol and r['strategy'] in selection['ci_strategies']]
            jobs.extend((args.run_id,split,symbol,names[i:i+12]) for i in range(0,len(names),12))
    with ProcessPoolExecutor(max_workers=min(32,args.workers),mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,n in enumerate(pool.map(bootstrap_task,jobs),1):
            if i%10==0 or i==len(jobs):print(f'bootstrap {i}/{len(jobs)}',flush=True)
    summaries=[];comparisons=[]
    for split in ('validation','evaluation'):
        s=pd.read_csv(out/'analysis'/split/'summary.csv');summaries.append(s)
        comparisons+=compare_entities(out,m,split,selection,s[s['fill']=='queue'])
    full=pd.concat(summaries,ignore_index=True);assert len(full)==16208
    full.to_csv(out/'analysis/summary.csv',index=False)
    pd.concat([pd.read_csv(out/'analysis'/s/'grid.csv') for s in ('validation','evaluation')]).to_csv(out/'analysis/grid.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'analysis/comparisons.csv',index=False)
    all_point_contrasts(full).to_csv(out/'analysis/all_point_contrasts.csv',index=False)
    guard(out);check_lock(out,m)
    dump(out/'analysis/complete.json',dict(identity=m['identity'],statistics_definition=sha(out/'statistics_definition.json'),
         combinations=16208,ci_strategies=len(selection['ci_strategies']),
         files={p.name:sha(p) for p in (out/'analysis').glob('*.csv')}))
    print('P5 paired statistics complete.',flush=True)


if __name__=='__main__':main()
