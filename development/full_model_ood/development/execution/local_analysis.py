"""Bounded-memory plan5 point statistics and development-only deterministic selection."""
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from development.execution.local_run import ROOT, GAMMA, B_VALUES, ANCHOR_G, ANCHOR_B, SOURCE, COUNTERS, read, uid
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
    frames=[];regs=[r for r in m['registry'] if r['strategy'] in names]
    fresh=[r['strategy'] for r in regs if r['provenance']=='new']
    mapping={r['source_strategy']:r['strategy'] for r in regs if r['provenance']=='referenced'}
    for j in m['jobs'][split]:
        if j[2]!=symbol:continue
        if fresh:
            path=out/'daily'/split/symbol/j[3]/'parents.parquet'
            frames.append(pq.read_table(path,columns=columns,filters=[('strategy','in',fresh)]).to_pandas())
        if mapping:
            ref=read(out/'references'/split/symbol/f'{j[3]}.json');folder=ROOT/ref['source']
            assert sha(folder/'complete.json')==ref['source_complete_sha256']
            frame=pq.read_table(folder/'parents.parquet',columns=columns,filters=[('strategy','in',list(mapping))]).to_pandas()
            frame['strategy']=frame.strategy.map(mapping);frames.append(frame)
    assert frames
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
    for symbol in ('ETF',):
        regs=[r for r in m['registry'] if r['symbol']==symbol]
        jobs.append((m['run_id'],split,[r['strategy'] for r in regs if r['kind']=='twap']))
        for unit in sorted({r['unit'] for r in regs if r['kind']!='twap'}):
            for i in range(15):
                jobs.append((m['run_id'],split,[r['strategy'] for r in regs if r['unit']==unit and r['grid_i']==i]))
    with ProcessPoolExecutor(max_workers=min(8,workers),mp_context=multiprocessing.get_context('spawn')) as pool:
        chunks=[]
        for n,chunk in enumerate(pool.map(summary_task,jobs),1):
            chunks.append(Path(chunk))
            if n%20==0 or n==len(jobs):print(f'{split} summary {n}/{len(jobs)}',flush=True)
    frame=pd.concat([pd.read_csv(c/'summary.csv') for c in chunks],ignore_index=True)
    assert len(frame)==8104 and not frame.duplicated(['strategy','fill']).any()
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


def neighborhood(i,j,dual=True):
    fine={(a,b) for a,b in ((i,j),(i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=a<15 and 0<=b<15}
    complete=len(fine)==5;n=set(fine)
    if dual:
        for axis,anchors,values,index,other in [(0,ANCHOR_G,GAMMA,i,j),(1,ANCHOR_B,B_VALUES,j,i)]:
            lower=[v for v in anchors if v<values[index]];upper=[v for v in anchors if v>values[index]]
            if not lower or not upper:complete=False
            for v in ([max(lower)] if lower else [])+([min(upper)] if upper else []):
                k=values.index(v);n.add((k,other) if axis==0 else (other,k))
    return sorted(n),complete


def choose_unit(frame,legacy=False):
    f=frame.copy();assert len(f)==225 and not f.duplicated(['grid_i','grid_j']).any()
    assert set(zip(f.grid_i,f.grid_j))=={(i,j) for i in range(15) for j in range(15)}
    f=f.set_index(['grid_i','grid_j']).sort_index();records=[]
    for (i,j),r in f.iterrows():
        n,complete=neighborhood(int(i),int(j),dual=not legacy);q=f.loc[n];passed=int(q.passes.sum())
        records.append(dict(grid_i=int(i),grid_j=int(j),neighbors=len(n),neighbor_passed=passed,
            neighbor_pass_fraction=passed/len(n),neighbor_min=float(q.saving_bps.min()),
            neighbor_max=float(q.saving_bps.max()),neighbor_mean=float(q.saving_bps.mean()),
            neighbor_range=float(q.saving_bps.max()-q.saving_bps.min()),
            boundary=not complete,robust=complete and passed==len(n),neighbor_indices=json.dumps(n)))
    f=f.reset_index().merge(pd.DataFrame(records),on=['grid_i','grid_j'],validate='one_to_one')
    pool=f[f.robust];mode='complete_neighborhood'
    if legacy and pool.empty:pool=f[f.passes];mode='isolated_or_boundary'
    if pool.empty:return f,None,'none'
    fields=[('saving_bps',True),('neighbor_min',True)] if legacy else [('neighbor_min',True),('neighbor_mean',True),('neighbor_range',False),('saving_bps',True)]
    for k,maximize in fields:
        best=pool[k].max() if maximize else pool[k].min()
        pool=pool[pool[k]>=best-EPS] if maximize else pool[pool[k]<=best+EPS]
    pool=pool[pool.gamma==pool.gamma.max()]
    dist=abs(np.log2(pool.xi_scale)) if legacy else abs(pool.xi_scale-1)
    pool=pool[dist==dist.min()];winner=pool.sort_values('xi_scale').iloc[0]
    return f,(int(winner.grid_i),int(winner.grid_j)),mode


def select_and_lock(out,m):
    from development.execution.sweep_run import check_lock
    if (out/'selection.lock.json').exists():check_lock(out,m);return
    dev=out/'analysis/validation';assert verify_partition(dev,m['identity'])
    grid=pd.read_csv(dev/'grid.csv');grid=grid[grid['fill']=='queue'];assert grid.split.eq('validation').all()
    candidates=[];allrows=[];ci=set();regs=m['registry']
    for unit,p in grid.groupby('unit',sort=True):
        details,winner,mode=choose_unit(p);legacy_details,legacy,_=choose_unit(p,legacy=True)
        allrows.append(details);rr=[r for r in regs if r['unit']==unit];first=rr[0]
        ci.update(r['strategy'] for r in rr if r['old_parameter'])
        record=dict(unit=unit,**{k:first[k] for k in ('symbol','scheme','group','method','kind')},
            selection_mode=mode,eligible=int(p.passes.sum()),robust=int(details.robust.sum()),selected=None,legacy_selected=None,
            failures={k:int((~p['gate_'+k]).sum()) for k in ('mean','tail','completion','quantity')})
        for key,point,islegacy in [('selected',winner,False),('legacy_selected',legacy,True)]:
            if point is None:continue
            i,j=point;chosen=[r for r in rr if (r['grid_i'],r['grid_j'])==(i,j)]
            record[key]=dict(gamma=GAMMA[i],xi_scale=B_VALUES[j],grid_i=i,grid_j=j,strategies=[r['strategy'] for r in chosen])
            ng=set(neighborhood(i,j,dual=not islegacy)[0]);ci.update(r['strategy'] for r in rr if (r['grid_i'],r['grid_j']) in ng)
        candidates.append(record)
    assert len(candidates)==10
    for r in list(regs):
        if r['strategy'] not in ci or r['kind']=='twap':continue
        for other in regs:
            if other['kind']=='twap':continue
            same=(other['grid_i'],other['grid_j'])==(r['grid_i'],r['grid_j'])
            if same and ((other['kind']=='oracle' and other['scheme']==r['scheme']) or
                (other['kind']==r['kind'] and other['group']==r['group'] and other['method']==r['method'] and other['seed']==r['seed'])):
                ci.add(other['strategy'])
    ci.update(r['strategy'] for r in regs if r['kind']=='twap')
    pd.concat(allrows,ignore_index=True).to_csv(out/'selection_grid.csv',index=False)
    dump(out/'selection.json',dict(identity=m['identity'],development_only=True,primary_fill='queue',candidates=candidates,
        ci_strategies=sorted(ci),rules='plan5 dual neighborhood, worst/mean/spread/center; legacy comparator uses plan4 fine neighborhood'))
    inputs={str(p.relative_to(out)):sha(p) for p in [dev/'complete.json',dev/'summary.csv',dev/'grid.csv',out/'selection_grid.csv']}
    from datetime import datetime,timezone
    dump(out/'selection.lock.json',dict(identity=m['identity'],selection_sha256=sha(out/'selection.json'),inputs=inputs,
         created_utc=datetime.now(timezone.utc).isoformat()))
