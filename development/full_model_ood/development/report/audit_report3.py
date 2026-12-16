"""Independent plan3 replay/cache/trace audit, without running the optimizer."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key] = '1'
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'development/predict')]
import numpy as np
import pandas as pd
from development.execution.experiment import dump,sha,verify_partition
from development.predict.common.market import read_day,HORIZONS,NS


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);args=parser.parse_args()
    out=ROOT/'development/execution/runs'/args.run_id
    manifest=json.loads((out/'manifest.json').read_text())
    assert (out/'replay_complete.json').exists() and (out/'analysis/complete.json').exists()
    counts=Counter(); reasons=Counter(); missing=[]; coverage=[]
    regs={r['strategy']:r for r in manifest['registry']}
    for split,jobs in manifest['jobs'].items():
        for _,_,symbol,day in jobs:
            folder=out/'daily'/split/symbol/day
            record=verify_partition(folder,manifest['identity']);assert record
            counts['partitions']+=1;counts['simulations']+=record['rows']
            counts['skipped_arrival_windows']+=len(record['skipped_windows'])
            counts['control_rows_reproduced']+=record['source_control_rows_verified']
            frame=pd.read_parquet(folder/'parents.parquet').set_index(['parent','strategy','fill']).sort_index()
            assert len(frame)==record['rows'] and frame.index.is_unique
            for _,block in frame.reset_index().groupby('strategy'):
                a=block[block['fill']=='queue'].set_index('parent').sort_index()
                b=block[block['fill']=='cross'].set_index('parent').sort_index()
                assert a.index.equals(b.index)
                for key in ('behavior_sha256','is_bps','completed','unfilled','signal_updates'):
                    np.testing.assert_array_equal(a[key],b[key])
            for r in frame.reset_index().itertuples():
                assert r.filled+r.unfilled==r.quantity and 0<=r.filled<=r.quantity
                assert bool(r.completed)==(r.unfilled==0)
                if not r.completed:missing.append(dict(split=split,symbol=symbol,day=day,parent=r.parent,
                                    strategy=r.strategy,fill=r.fill,unfilled=r.unfilled,is_bps=r.is_bps))
            cache=out/'cache'/symbol/day
            evidence=verify_partition(cache,manifest['identity']);assert evidence
            coverage.append(dict(split=split,symbol=symbol,day=day,rows=evidence['rows'],ready=evidence['ready'],
                                 **{g+'_'+k:v for g,d in evidence['feature_comparison'].items() for k,v in d.items()}))
            with np.load(cache/'index.npz') as f:index={k:f[k] for k in f.files}
            ts=index['timestamp_ns'];positions=np.cumsum(index['ready'])-1
            predictions={}
            for m in manifest['models']:
                if m['symbol']==symbol:
                    with np.load(cache/f"{m['model_id']}.npz") as f:predictions[m['model_id']]=f['prediction_ticks']
            raw,_=read_day(ROOT/'data'/symbol/f'{day}.parquet',symbol)
            rawts=np.concatenate([s.ts for s in raw]);np.testing.assert_array_equal(ts,rawts)
            bid=np.concatenate([s.bid[:,0] for s in raw]);ask=np.concatenate([s.ask[:,0] for s in raw])
            with gzip.open(folder/'traces.jsonl.gz','rt') as f:
                for trace in map(json.loads,f):
                    counts['traces']+=1
                    spec=regs[trace['strategy']]; order=trace['order'];q=order['quantity'];lot=order['lot']
                    side=1 if order['side']=='BUY' else -1
                    nominal=order['deadline']-spec['duration']*NS
                    fills=trace['fills'];children=trace['children']
                    behavior={'fills':fills,'children':[{k:v for k,v in c.items() if k!='reason'} for c in children]}
                    digest=hashlib.sha256(json.dumps(behavior,sort_keys=True).encode()).hexdigest()
                    row=frame.loc[(trace['parent'],trace['strategy'],trace['fill'])]
                    assert digest==trace['behavior_sha256']==row.behavior_sha256
                    assert sum(f[1] for f in fills)==row.filled
                    assert all(order['start']<=f[0]<=order['deadline'] and f[1]%lot==0 for f in fills)
                    assert all(c['tif']=='IOC' and c['quantity']%lot==0 and c['quantity']<=order['max_child'] for c in children)
                    previous=-1
                    for d in trace['decisions']:
                        counts['decisions']+=1;reason=d['signal_reason'];reasons[reason]+=1
                        assert d['ts']<order['deadline']-spec['tail']*NS
                        slot=(d['ts']-nominal)//(spec['interval']*NS)
                        assert slot==d['slot'] and slot>previous;previous=slot
                        scheduled=min(q,math.ceil(q*(slot+1)/((spec['duration']//spec['interval'])*lot))*lot)
                        assert scheduled==d['scheduled']
                        assert sum(f[1] for f in fills if f[0]<=d['ts'])==d['filled']
                        assert 0<=d['target']<=q and d['target']%lot==0
                        if reason=='model':
                            counts['model_signal_checks']+=1
                            i=int(np.searchsorted(ts,d['ts']));assert ts[i]==d['ts'] and index['ready'][i]
                            h=spec['interval'];assert d['ts']+h*NS<=order['deadline']
                            pred=predictions[spec['model_id']][positions[i],HORIZONS[symbol].index(h)]
                            assert side*pred==d['signed_signal']
                            c=side*((ask[i] if side>0 else bid[i])-(bid[i]+ask[i])/2)/order['tick']
                            assert abs(c-d['current_cost'])<1e-9
                        if reason in ('model','oracle'):
                            counts['integer_optimality_checks']+=1
                            c=d['current_cost'];a=d['signed_signal'];b=spec['xi_scale'];gamma=spec['gamma']
                            assert d['future_cost']==b*(c+a)
                            target=d['target'];filled=d['filled'];assert target>=filled
                            def objective(v):
                                x=(v-filled)/q
                                return c*x+gamma*((filled+v-filled-scheduled)/q)**2+b*(c+a)*(1-filled/q-x)
                            value=objective(target)
                            # Convex objective: both adjacent feasible lattice values certify global minimum.
                            for candidate in (target-lot,target+lot,filled,q):
                                if filled<=candidate<=q:
                                    assert value<=objective(candidate)+1e-10
                        else:
                            assert d['target']==scheduled
    for category in ('sources','data','model_files','protected'):
        for name,checksum in manifest[category].items():assert sha(ROOT/name)==checksum,name
    for name,checksum in manifest['sources'].items():assert sha(out/'source'/name)==checksum,name
    old=ROOT/manifest['oracle_source'];oldmanifest=json.loads((old/'manifest.json').read_text())
    for name,checksum in oldmanifest['sources'].items():assert sha(old/'source'/name)==checksum,name
    summary=pd.read_csv(out/'analysis/summary.csv');assert len(summary)==160
    for split in ('validation','evaluation'):
        original=pd.read_csv(out/'metrics'/split/'summary.csv').set_index(['strategy','fill'])
        new=summary[summary.split==split].set_index(['strategy','fill']).sort_index()
        for column in ('mean_is_bps','p95_is_bps','cvar95_is_bps','completion','saving_bps','signal_coverage'):
            np.testing.assert_allclose(new[column],original.loc[new.index,column],rtol=0,atol=1e-10)
    pd.DataFrame(missing).to_csv(out/'incomplete_parents.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'feature_coverage.csv',index=False)
    dump(out/'independent_audit.json',{'identity':manifest['identity'],'counts':dict(counts),
         'decision_reasons':dict(reasons),'all_checks_passed':True,'protected':manifest['protected'],
         'source_model_and_data_hashes_verified':True,'prior_frozen_source_verified':True,
         'audit_script_sha256':sha(Path(__file__)),
         'files':{name:sha(out/name) for name in ('incomplete_parents.csv','feature_coverage.csv')}})
    print(json.dumps(dict(counts)),flush=True)


if __name__=='__main__':main()
