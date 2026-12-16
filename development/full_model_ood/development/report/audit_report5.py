"""Independent trace, quantity, prediction and selection audit for plan5."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'development/predict')]
import numpy as np
import pandas as pd
from development.execution.sweep_run import read,guard,check_lock,PRIOR,ORACLE
from development.execution.local_analysis import choose_unit
from development.execution.local_run import SOURCE, semantic
from development.execution.experiment import dump,sha,verify_partition
from development.predict.common.market import HORIZONS,NS,read_day


def audit_day(job):
    run,split,symbol,day=job;out=ROOT/'development/execution/runs'/run;m=read(out/'manifest.json')
    dest=out/'audit'/split/symbol/f'{day}.json'
    if dest.exists():
        r=read(dest);assert r['identity']==m['identity'] and r['script']==sha(Path(__file__))
        return r
    folder=out/'daily'/split/symbol/day;record=verify_partition(folder,m['identity']);assert record
    cols=['parent','strategy','fill','filled','unfilled','quantity','completed','is_bps','behavior_sha256']
    frame=pd.read_parquet(folder/'parents.parquet',columns=cols)
    ref=read(out/'references'/split/symbol/f'{day}.json');oldfolder=ROOT/ref['source']
    assert sha(oldfolder/'complete.json')==ref['source_complete_sha256']
    for n,h in ref['files'].items():assert sha(oldfolder/n)==h
    source_m=read(ROOT/SOURCE/'manifest.json');oldregs={r['strategy']:r for r in source_m['registry']}
    mapping={r['source_strategy']:r['strategy'] for r in m['registry'] if r['provenance']=='referenced'}
    assert len(mapping)==110
    for r in m['registry']:
        if r['provenance']=='referenced':assert semantic(r)==semantic(oldregs[r['source_strategy']])
    reused=pd.read_parquet(oldfolder/'parents.parquet',columns=cols,filters=[('strategy','in',list(mapping))])
    reused['strategy']=reused.strategy.map(mapping)
    assert len(reused)==record['parents']*110*2 and not reused.duplicated(['parent','strategy','fill']).any()
    assert set(frame.parent)==set(reused.parent)
    combined=pd.concat([frame,reused],ignore_index=True)
    assert len(combined)==record['parents']*4052*2
    assert (combined.filled+combined.unfilled==combined.quantity).all()
    assert combined.completed.eq(combined.unfilled.eq(0)).all()
    ca=combined[combined['fill']=='queue'].sort_values(['strategy','parent']).reset_index(drop=True)
    cb=combined[combined['fill']=='cross'].sort_values(['strategy','parent']).reset_index(drop=True)
    for col in cols:
        if col!='fill':np.testing.assert_array_equal(ca[col],cb[col])
    assert len(frame)==record['rows'] and not frame.duplicated(['parent','strategy','fill']).any()
    assert (frame.filled+frame.unfilled==frame.quantity).all()
    assert frame.completed.eq(frame.unfilled.eq(0)).all()
    a=frame[frame['fill']=='queue'].sort_values(['strategy','parent']).reset_index(drop=True)
    b=frame[frame['fill']=='cross'].sort_values(['strategy','parent']).reset_index(drop=True)
    for col in cols:
        if col!='fill':np.testing.assert_array_equal(a[col],b[col])
    frame=frame.set_index(['parent','strategy','fill'])
    cache=ROOT/PRIOR/'cache'/symbol/day;ref=read(out/'cache_references'/symbol/f'{day}.json')
    assert sha(cache/'complete.json')==ref['source_complete_sha256']
    for n,h in ref['files'].items():assert sha(cache/n)==h
    with np.load(cache/'index.npz') as z:index={k:z[k] for k in z.files}
    ts=index['timestamp_ns'];pos=np.cumsum(index['ready'])-1;predictions={}
    for r in m['models']:
        if r['symbol']==symbol:
            with np.load(cache/f"{r['model_id']}.npz") as z:predictions[r['model_id']]=z['prediction_ticks']
    raw,_=read_day(ROOT/'data'/symbol/f'{day}.parquet',symbol)
    np.testing.assert_array_equal(ts,np.concatenate([s.ts for s in raw]))
    bid=np.concatenate([s.bid[:,0] for s in raw]);ask=np.concatenate([s.ask[:,0] for s in raw])
    regs={r['strategy']:r for r in m['registry']};counts=Counter();reasons=Counter()
    with gzip.open(folder/'traces.jsonl.gz','rt') as f:
        for tr in map(json.loads,f):
            counts['traces']+=1;spec=regs[tr['strategy']];o=tr['order'];q=o['quantity'];lot=o['lot']
            side=1 if o['side']=='BUY' else -1;nominal=o['deadline']-spec['duration']*NS
            fills=tr['fills'];children=tr['children']
            behavior={'fills':fills,'children':[{k:v for k,v in c.items() if k!='reason'} for c in children]}
            h=hashlib.sha256(json.dumps(behavior,sort_keys=True).encode()).hexdigest()
            row=frame.loc[(tr['parent'],tr['strategy'],tr['fill'])]
            assert h==tr['behavior_sha256']==row.behavior_sha256
            assert sum(f[1] for f in fills)==row.filled
            assert all(o['start']<=f[0]<=o['deadline'] and f[1]>0 and f[1]%lot==0 for f in fills)
            assert all(c['tif']=='IOC' and c['quantity']%lot==0 and c['quantity']<=o['max_child'] for c in children)
            previous=-1
            for d in tr['decisions']:
                counts['decisions']+=1;reason=d['signal_reason'];reasons[reason]+=1
                assert d['ts']<o['deadline']-spec['tail']*NS
                slot=(d['ts']-nominal)//(spec['interval']*NS)
                assert slot==d['slot'] and slot>previous;previous=slot
                scheduled=min(q,math.ceil(q*(slot+1)/((spec['duration']//spec['interval'])*lot))*lot)
                assert scheduled==d['scheduled']
                assert sum(f[1] for f in fills if f[0]<=d['ts'])==d['filled']
                assert 0<=d['target']<=q and d['target']%lot==0
                if reason=='model':
                    i=int(np.searchsorted(ts,d['ts']));assert ts[i]==d['ts'] and index['ready'][i]
                    h=spec['interval'];assert d['ts']+h*NS<=o['deadline']
                    pred=predictions[spec['model_id']][pos[i],HORIZONS[symbol].index(h)]
                    assert pred*side==d['signed_signal']==d['raw_prediction']*side
                    cost=side*((ask[i] if side>0 else bid[i])-(bid[i]+ask[i])/2)/o['tick']
                    assert abs(cost-d['current_cost'])<1e-9
                    counts['model_signal_checks']+=1
                if reason in ('model','oracle'):
                    counts['integer_optimality_checks']+=1
                    c=d['current_cost'];a=d['signed_signal'];g=spec['gamma'];b=spec['xi_scale']
                    assert d['future_cost']==b*(c+a)
                    target=d['target'];filled=d['filled'];assert filled<=target<=q
                    z=scheduled+q*(b*(c+a)-c)/(2*g)
                    assert z==d['continuous_target']
                    def obj(v):return g*((v-scheduled)/q)**2-(b*(c+a)-c)*v/q
                    for v in (target-lot,target+lot,filled,q):
                        if filled<=v<=q:assert obj(target)<=obj(v)+1e-10
                else:assert d['target']==scheduled
    assert counts['traces']==record['trace_count']
    result=dict(identity=m['identity'],script=sha(Path(__file__)),split=split,symbol=symbol,day=day,
        counts=dict(counts),reasons=dict(reasons),rows=record['rows'],referenced_rows=len(reused),skipped=len(record['skipped_windows']),
        references=record['reference_rows'],old_trace_checks=record['trace_reference_checks'],
        parent_file_sha256=record['files']['parents.parquet'],passed=True)
    dump(dest,result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--workers',type=int,default=24);args=p.parse_args()
    out=ROOT/'development/execution/runs'/args.run_id;m=guard(out);check_lock(out,m)
    assert (out/'analysis/complete.json').exists()
    jobs=[j for js in m['jobs'].values() for j in js];counts=Counter();reasons=Counter();refs=Counter()
    with ProcessPoolExecutor(max_workers=min(32,args.workers),mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,r in enumerate(pool.map(audit_day,jobs),1):
            counts.update(r['counts']);reasons.update(r['reasons']);refs.update(r['references'])
            counts.update(partitions=1,simulations=r['rows'],referenced_rows=r['referenced_rows'],skipped_arrival_windows=r['skipped'],old_trace_checks=r['old_trace_checks'])
            if i%50==0 or i==len(jobs):print(f'Audit {i}/{len(jobs)}',flush=True)
    replay=read(out/'replay_complete.json')
    assert counts['partitions']==345 and counts['simulations']==replay['independent_simulations']
    assert counts['referenced_rows']==replay['referenced_parent_rows']
    selection=read(out/'selection.json');grid=pd.read_csv(out/'analysis/validation/grid.csv')
    for c in selection['candidates']:
        frame=grid[(grid.unit==c['unit'])&(grid['fill']=='queue')]
        details,winner,mode=choose_unit(frame)
        expected=None if c['selected'] is None else (c['selected']['grid_i'],c['selected']['grid_j'])
        assert winner==expected and mode==c['selection_mode']
        _,legacy,_=choose_unit(frame,legacy=True)
        exp=c['legacy_selected'];assert legacy==(None if exp is None else (exp['grid_i'],exp['grid_j']))
    summary=pd.read_csv(out/'analysis/summary.csv');assert len(summary)==16208
    assert not summary.duplicated(['split','fill','strategy']).any()
    for src in (PRIOR,ORACLE):
        old=read(ROOT/src/'manifest.json')
        for n,h in old['sources'].items():assert sha(ROOT/src/'source'/n)==h,n
    for n,h in m['sources'].items():assert sha(out/'source'/n)==h,n
    guard(out);check_lock(out,m)
    dump(out/'independent_audit.json',dict(identity=m['identity'],counts=dict(counts),decision_reasons=dict(reasons),
        reproduced_reference_rows=dict(refs),selection_recomputed=True,all_checks_passed=True,training_runs=0,
        audit_script_sha256=sha(Path(__file__)),selection_lock_sha256=sha(out/'selection.lock.json'),
        protected=m['protected']))
    print(json.dumps(dict(counts)),flush=True)


if __name__=='__main__':main()
