"""Bounded-memory plan4 point statistics and development-only deterministic selection."""
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from development.execution.sweep_run import ROOT, GRID, COUNTERS, read, uid
from development.execution.experiment import dump, sha, verify_partition

EPS=1e-10
MEANS=['fill_rate','sweep_share','is_net_bps','spread_bps','markout5_bps','children','cancels','finish_seconds','participation']
COLUMNS=['strategy','parent','day','side','fill','is_bps','completed','unfilled','behavior_sha256','signal_updates','model_updates',*MEANS,*COUNTERS]
COLUMNS=list(dict.fromkeys(COLUMNS))


def stats(p):
    c=p.is_bps.to_numpy();q=np.quantile(c,.95)
    r=dict(parents=len(p),mean_is_bps=float(c.mean()),p95_is_bps=float(q),cvar95_is_bps=float(c[c>=q].mean()),
           completion=float(p.completed.mean()),incomplete=int((~p.completed.astype(bool)).sum()),
           unfilled=int(p.unfilled.sum()),signal_coverage=float(p.signal_updates.sum()/max(1,p.updates.sum())))
    r.update({k:float(p[k].mean()) for k in MEANS})
    r.update({k:float(p[k].sum()) for k in COUNTERS})
    r.update({k+'_valid':int(p[k].notna().sum()) for k in MEANS})
    return r


def paired_points(row,base):
    gates=dict(mean=row['mean_is_bps']<base['mean_is_bps']-EPS,
               tail=row['cvar95_is_bps']<=base['cvar95_is_bps']+EPS,
               completion=row['incomplete']<=base['incomplete'],quantity=row['unfilled']<=base['unfilled'])
    return dict(saving_bps=base['mean_is_bps']-row['mean_is_bps'],
        cvar_saving_bps=base['cvar95_is_bps']-row['cvar95_is_bps'],
        completion_delta_pp=100*(row['completion']-base['completion']),
        unfilled_reduction=base['unfilled']-row['unfilled'],passes=bool(all(gates.values())),
        **{'gate_'+k:bool(v) for k,v in gates.items()})


def load_parents(out,m,split,symbol,names,columns=COLUMNS):
    frames=[]
    for j in m['jobs'][split]:
        if j[2]!=symbol:continue
        path=out/'daily'/split/symbol/j[3]/'parents.parquet'
        frames.append(pq.read_table(path,columns=columns,filters=[('strategy','in',names)]).to_pandas())
    return pd.concat(frames,ignore_index=True)


def summary_task(args):
    run,split,names=args;out=ROOT/'development/execution/runs'/run;m=read(out/'manifest.json')
    regs=[r for r in m['registry'] if r['strategy'] in names];symbol=regs[0]['symbol']
    key=hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest()[:16]
    dest=out/'analysis'/split/'chunks'/key
    if verify_partition(dest,m['identity']):return str(dest)
    dest.mkdir(parents=True,exist_ok=True)
    data=load_parents(out,m,split,symbol,names)
    common=None;rows=[];slices=[];daily=[]
    for reg in regs:
        for fill in ('queue','cross'):
            p=data[(data.strategy==reg['strategy'])&(data['fill']==fill)].sort_values('parent')
            assert not p.parent.duplicated().any()
            if common is None:common=p.parent.to_numpy()
            np.testing.assert_array_equal(common,p.parent.to_numpy())
            r={**reg,'split':split,'fill':fill,**stats(p)}
            r['behavior_sequence_sha256']=hashlib.sha256('\n'.join(p.behavior_sha256).encode()).hexdigest()
            rows.append(r)
            for day,d in p.groupby('day'):
                daily.append(dict(strategy=reg['strategy'],split=split,fill=fill,day=day,**stats(d)))
            for side,d in p.groupby('side'):
                slices.append(dict(strategy=reg['strategy'],split=split,fill=fill,slice='side',value=side,**stats(d)))
            for month,d in p.groupby(p.day.str[:7]):
                slices.append(dict(strategy=reg['strategy'],split=split,fill=fill,slice='month',value=month,**stats(d)))
    for name,records in [('summary.csv',rows),('slices.csv',slices),('daily.csv.gz',daily)]:
        pd.DataFrame(records).to_csv(dest/name,index=False)
    dump(dest/'complete.json',dict(identity=m['identity'],files={p.name:sha(p) for p in dest.iterdir() if p.name!='complete.json'},
         strategies=names,parents=len(common)))
    return str(dest)


def aggregate_split(out,m,split,workers):
    target=out/'analysis'/split;target.mkdir(parents=True,exist_ok=True)
    if verify_partition(target,m['identity']):return
    for j in m['jobs'][split]:assert verify_partition(out/'daily'/split/j[2]/j[3],m['identity'])
    jobs=[]
    for symbol in ('IM','ETF'):
        regs=[r for r in m['registry'] if r['symbol']==symbol]
        jobs.append((m['run_id'],split,[r['strategy'] for r in regs if r['kind']=='twap']))
        for unit in sorted({r['unit'] for r in regs if r['kind']!='twap'}):
            for i in range(7):
                jobs.append((m['run_id'],split,[r['strategy'] for r in regs if r['unit']==unit and r['grid_i']==i]))
    with ProcessPoolExecutor(max_workers=min(8,workers),mp_context=multiprocessing.get_context('spawn')) as pool:
        chunks=[]
        for n,chunk in enumerate(pool.map(summary_task,jobs),1):
            chunks.append(Path(chunk))
            if n%20==0 or n==len(jobs):print(f'{split} summary {n}/{len(jobs)}',flush=True)
    frame=pd.concat([pd.read_csv(c/'summary.csv') for c in chunks],ignore_index=True)
    assert len(frame)==3536 and not frame.duplicated(['strategy','fill']).any()
    extras=[]
    for _,r in frame.iterrows():
        b=frame[(frame.symbol==r.symbol)&(frame.scheme==r.scheme)&(frame.kind=='twap')&(frame['fill']==r['fill'])]
        assert len(b)==1;extras.append(paired_points(r,b.iloc[0]))
    frame=pd.concat([frame,pd.DataFrame(extras)],axis=1)
    frame.to_csv(target/'summary.csv',index=False)
    slices=pd.concat([pd.read_csv(c/'slices.csv') for c in chunks],ignore_index=True)
    slices.to_csv(target/'slices.csv.gz',index=False)
    # Append chunks without retaining all daily rows in memory.
    import gzip
    with gzip.open(target/'daily.csv.gz','wt') as f:
        for i,c in enumerate(chunks):
            pd.read_csv(c/'daily.csv.gz').to_csv(f,index=False,header=i==0)
    grid=grid_points(frame);grid.to_csv(target/'grid.csv',index=False)
    dump(target/'complete.json',dict(identity=m['identity'],combinations=len(frame),
         files={n:sha(target/n) for n in ('summary.csv','slices.csv.gz','daily.csv.gz','grid.csv')}))


def grid_points(summary):
    rows=[]
    for keys,p in summary[summary.kind!='twap'].groupby(['split','fill','unit','gamma','xi_scale']):
        split,fill,unit,g,b=keys;first=p.iloc[0];expected=3 if first['method']=='mlp' else 1
        assert len(p)==expected and p.seed.nunique(dropna=False)==expected
        r={k:first[k] for k in ('symbol','scheme','kind','group','method','unit','grid_i','grid_j')}
        r.update(split=split,fill=fill,gamma=g,xi_scale=b,seeds=expected,passed_seeds=int(p.passes.sum()),passes=bool(p.passes.all()))
        for k in ('mean_is_bps','p95_is_bps','cvar95_is_bps','completion','incomplete','unfilled','saving_bps',
                  'cvar_saving_bps','completion_delta_pp','unfilled_reduction','sweep_share','signal_coverage',
                  'updates','optimized','target_changed','upper_clipped','lower_clipped','lead_fraction_sum','lag_fraction_sum'):
            r[k]=float(p[k].mean());r[k+'_std']=float(p[k].std(ddof=1)) if expected==3 else 0.
        for k in ('mean','tail','completion','quantity'):r['gate_'+k]=bool(p['gate_'+k].all())
        rows.append(r)
    return pd.DataFrame(rows)


def neighbors(i,j):
    return [(a,b) for a,b in [(i,j),(i-1,j),(i+1,j),(i,j-1),(i,j+1)] if 0<=a<7 and 0<=b<7]


def choose_unit(frame):
    f=frame.copy();assert len(f)==49 and not f.duplicated(['grid_i','grid_j']).any()
    assert set(zip(f.grid_i,f.grid_j))=={(i,j) for i in range(7) for j in range(7)}
    f=f.set_index(['grid_i','grid_j']).sort_index();records=[]
    for (i,j),r in f.iterrows():
        n=neighbors(int(i),int(j));p=f.loc[n];npass=int(p.passes.sum())
        records.append(dict(grid_i=int(i),grid_j=int(j),neighbors=len(n),neighbor_passed=npass,
            neighbor_pass_fraction=npass/len(n),neighbor_min=float(p.saving_bps.min()),
            neighbor_max=float(p.saving_bps.max()),neighbor_mean=float(p.saving_bps.mean()),
            neighbor_range=float(p.saving_bps.max()-p.saving_bps.min()),
            boundary=len(n)!=5,robust=len(n)==5 and npass==5))
    f=f.reset_index().merge(pd.DataFrame(records),on=['grid_i','grid_j'],validate='one_to_one')
    pool=f[f.robust];mode='complete_neighborhood'
    if pool.empty:pool=f[f.passes];mode='isolated_or_boundary'
    if pool.empty:return f,None,'none'
    pool=pool[pool.saving_bps>=pool.saving_bps.max()-EPS]
    pool=pool[pool.neighbor_min>=pool.neighbor_min.max()-EPS]
    pool=pool[pool.gamma==pool.gamma.max()]
    dist=abs(np.log2(pool.xi_scale));pool=pool[dist==dist.min()]
    winner=pool.sort_values('xi_scale').iloc[0]
    return f,(int(winner.grid_i),int(winner.grid_j)),mode


def select_and_lock(out,m):
    from development.execution.sweep_run import check_lock
    if (out/'selection.lock.json').exists():check_lock(out,m);return
    dev=out/'analysis/validation';assert verify_partition(dev,m['identity'])
    grid=pd.read_csv(dev/'grid.csv');grid=grid[grid['fill']=='queue']
    assert grid.split.eq('validation').all()
    candidates=[];allrows=[];ci=set()
    regs=m['registry']
    for unit,p in grid.groupby('unit',sort=True):
        details,winner,mode=choose_unit(p);allrows.append(details)
        rr=[r for r in regs if r['unit']==unit];old=[r for r in rr if r['old_parameter']]
        ci.update(r['strategy'] for r in old)
        first=rr[0]
        record=dict(unit=unit,**{k:first[k] for k in ('symbol','scheme','group','method','kind')},
                    selection_mode=mode,eligible=int(p.passes.sum()),robust=int(details.robust.sum()),selected=None,
                    failures={k:int((~p['gate_'+k]).sum()) for k in ('mean','tail','completion','quantity')})
        if winner is not None:
            i,j=winner;chosen=[r for r in rr if (r['grid_i'],r['grid_j'])==(i,j)]
            record['selected']=dict(gamma=GRID[i],xi_scale=GRID[j],grid_i=i,grid_j=j,strategies=[r['strategy'] for r in chosen])
            ng=set(neighbors(i,j))
            ci.update(r['strategy'] for r in rr if (r['grid_i'],r['grid_j']) in ng)
        candidates.append(record)
    assert len(candidates)==20
    # Freeze required same-grid Oracle and opposite-scheme controls; no evaluation inputs.
    for r in list(regs):
        if r['strategy'] not in ci:continue
        for other in regs:
            if other['kind']=='twap' or other['symbol']!=r['symbol']:continue
            samegrid=(other['grid_i'],other['grid_j'])==(r['grid_i'],r['grid_j'])
            if samegrid and ((other['kind']=='oracle' and other['scheme']==r['scheme']) or
                (other['kind']==r['kind'] and other['group']==r['group'] and other['method']==r['method'] and other['seed']==r['seed'])):
                ci.add(other['strategy'])
    ci.update(r['strategy'] for r in regs if r['kind']=='twap')
    pd.concat(allrows,ignore_index=True).to_csv(out/'selection_grid.csv',index=False)
    selection=dict(identity=m['identity'],development_only=True,primary_fill='queue',candidates=candidates,
        ci_strategies=sorted(ci),rules='plan4 section 6; robust pool, saving, worst neighbor, larger gamma, b closest to 1, smaller b')
    dump(out/'selection.json',selection)
    inputs={str(p.relative_to(out)):sha(p) for p in [dev/'complete.json',dev/'summary.csv',dev/'grid.csv',out/'selection_grid.csv']}
    from datetime import datetime,timezone
    dump(out/'selection.lock.json',dict(identity=m['identity'],selection_sha256=sha(out/'selection.json'),inputs=inputs,
         created_utc=datetime.now(timezone.utc).isoformat()))
