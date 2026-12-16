"""Causal inference and independent registered-strategy replay."""
from collections import Counter
from dataclasses import asdict
from datetime import date
import hashlib
import json
import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common.artifacts import read_json, sha
from common.features import kernel, feature_matrix, GROUPS
from common.market import read_day, causal_state, HORIZONS, NS
from common.training import Predictor
from method.oracle_executor.experiment import A, E, CONFIG, KEYS
from .core import ROOT, out, identity, completed, commit, atomic_json, digest


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    pq.write_table(pa.Table.from_pylist(rows),temp,compression='zstd',compression_level=6)
    os.replace(temp,path)


def npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    os.replace(temp,path)


def prepare_day(run,symbol,day,split):
    ident=identity(run)
    folder=out(run)/'cache/model'/symbol/day
    oracle=out(run)/'cache/oracle'/symbol/day
    if completed(folder,ident) and completed(oracle,ident):
        return {'reused':True,'symbol':symbol,'day':day}
    source=read_json(out(run)/'source_manifest.json')
    models=[r for r in source['models'] if r['symbol']==symbol]
    raw,count=read_day(ROOT/'data'/symbol/f'{day}.parquet',symbol)
    prepared=[kernel(s) for s in raw]
    ts=np.concatenate([s.ts for s in raw]); session=np.concatenate([np.full(len(s.ts),s.session_id,np.int8) for s in raw])
    contract=np.concatenate([s.contract.astype(str) for s in raw])
    assert len(ts)==len(np.unique(ts)) and np.all(np.diff(ts)>0)
    ready=np.concatenate([k['valid'] for k in prepared])
    reasons=[]
    for s,k in zip(raw,prepared):
        state=causal_state(s,5 if symbol=='ETF' else 1)
        reasons.append(np.where(~state['valid'],1,np.where(~state['history_ready'],2,np.where(~k['valid'],3,0))).astype(np.int8))
    reasons=np.concatenate(reasons)
    npz(folder/'index.npz',timestamp_ns=ts,session_id=session,contract=contract,feature_ready=ready,invalid_reason=reasons)
    # No label computation occurs until every ordinary-model cache is committed.
    by_input={}
    for record in models:
        predictor=Predictor(ROOT/record['path']); m=predictor.metadata
        key=(m['group'],m['decay'])
        if key not in by_input:
            matrices=[]
            for s,k in zip(raw,prepared):
                x,valid,columns=feature_matrix(s,m['group'],m['decay'],k)
                np.testing.assert_array_equal(valid,k['valid'])
                assert columns==m['columns']
                matrices.append(x[valid])
            by_input[key]=np.concatenate(matrices)
        x=by_input[key]
        predictions=np.concatenate([predictor.predict(x[i:i+8192]) for i in range(0,len(x),8192)]) if len(x) else np.empty((0,6))
        assert predictions.shape==(int(ready.sum()),6) and np.isfinite(predictions).all()
        npz(folder/f"{record['model_id']}.npz",prediction_ticks=predictions)
    commit(folder,ident,{'symbol':symbol,'day':day,'rows':len(ts),'ready_rows':int(ready.sum()),
                        'data_sha256':sha(ROOT/'data'/symbol/f'{day}.parquet'),'count':count,
                        'reason_codes':{'0':'ready','1':'invalid_current_book','2':'insufficient_contiguous_history','3':'invalid_adjacent_ofi'},
                        'source_models':{r['model_id']:r['complete_sha256'] for r in models},'horizons_seconds':list(HORIZONS[symbol])})
    from common.labels import forward_labels
    labels=[forward_labels(s,source['alignment_policy']['tolerance_ns'][symbol]) for s in raw]
    npz(oracle/'labels.npz',timestamp_ns=ts,feature_ready=ready,
        target_ticks=np.concatenate([l['target_ticks'] for l in labels]),
        valid_mask=np.concatenate([l['valid_mask'] for l in labels]),
        matched_time_ns=np.concatenate([l['matched_time_ns'] for l in labels]))
    oldready=np.concatenate([causal_state(s)['history_ready'] for s in raw])
    allvalid=np.concatenate([l['valid_mask'].all(axis=1) for l in labels])
    commit(oracle,ident,{'ready_without_all_future_labels':int((ready&~allvalid).sum()),
                       'old_oracle_ready':int(oldready.sum()),'new_oracle_ready':int(ready.sum()),
                       'old_ready_new_not_ready':int((oldready&~ready).sum())})
    return {'symbol':symbol,'day':day,'ready':int(ready.sum()),'rows':len(ts)}


class ModelProvider:
    """Exact timestamps, past-only readiness, finite six-vector; no Oracle fields."""
    def __init__(self,index,predictions):
        self.ts=index['timestamp_ns']; self.ready=index['feature_ready']; self.reason=index['invalid_reason']
        self.predictions=predictions
        assert len(self.ts)==len(np.unique(self.ts)) and np.all(np.diff(self.ts)>0)
        if predictions.shape!=(int(self.ready.sum()),6) or not np.isfinite(predictions).all():
            raise ValueError('missing, malformed or non-finite ready predictions')
        self.positions=np.cumsum(self.ready)-1

    def get(self,ts):
        j=int(np.searchsorted(self.ts,ts))
        if j==len(self.ts) or self.ts[j]!=ts:
            raise ValueError(f'simulator timestamp absent from raw index: {ts}')
        if not self.ready[j]:
            return False,None,int(self.reason[j])
        return True,self.predictions[self.positions[j]],0


class OracleProvider:
    def __init__(self,arrays):
        self.arrays=arrays
    def get(self,ts):
        a=self.arrays; j=int(np.searchsorted(a['timestamp_ns'],ts))
        if j==len(a['timestamp_ns']) or a['timestamp_ns'][j]!=ts:
            raise ValueError('oracle timestamp absent from raw index')
        return bool(a['feature_ready'][j]),a['target_ticks'][j],a['valid_mask'][j],a['matched_time_ns'][j]


class ModelExecutor(A.BestLimit):
    def __init__(self,symbol,mode,provider=None):
        super().__init__(interval=15.,ttl=15.,urgent=.2)
        self.symbol,self.mode,self.provider=symbol,mode,provider
        self.spec=mode; self.hs=np.asarray(HORIZONS[symbol],np.int64)
        self.reset(None)

    def reset(self,order):
        self.last_cross=None; self.logs=[]

    def decide(self,state):
        child=super().decide(state)
        if self.mode=='off':
            return child
        t,o=state.tick,state.order
        row={'timestamp_ns':t.ts,'remaining_seconds':(o.deadline-t.ts)/NS,
             'feature_ready':False,'eligible':False,'missing_reason':None,'score':None,'spread_ticks':None,
             'available_horizons':[],'signal_ticks':None,'cooldown_ready':None,
             'default_tif':None if child is None else child.tif,
             'default_quantity':0 if child is None else child.quantity,
             'default_limit':None if child is None else child.limit,'reason':'base_rule'}
        if child is not None and child.tif=='GTC' and child.quantity>0:
            row['eligible']=True
            record=self.provider.get(t.ts)
            row['feature_ready']=bool(record[0])
            if record[0]:
                y=record[1]; mask=self.hs*NS<=o.deadline-t.ts
                row['signal_ticks']=[float(v) if np.isfinite(v) else None for v in y]
                if self.mode=='oracle_feature_ready':
                    mask &= record[2] & (record[3]<=o.deadline)
                    row['label_valid']=record[2].tolist(); row['matched_time_ns']=record[3].tolist()
                row['available_horizons']=self.hs[mask].tolist()
                if mask.any():
                    score=float(np.mean(o.sign*y[mask])); spread=(t.asks[0][0]-t.bids[0][0])/o.tick
                    cooldown=self.last_cross is None or t.ts-self.last_cross>=3*NS
                    row.update(score=score,spread_ticks=spread,cooldown_ready=cooldown,reason='passive_signal')
                    if score>0 and score>=spread/2 and spread<=CONFIG['spread_cap_ticks'][self.symbol]+1e-9 and cooldown:
                        price,size=state.opposite[0]; q=min(child.quantity,size)//o.lot*o.lot
                        if q:
                            child=A.Child(int(q),price,'IOC','forecast_ioc'); self.last_cross=t.ts; row['reason']='forecast_ioc'
                else:
                    row['reason']='no_available_horizon'
            else:
                row['reason']='feature_not_ready'
                row['missing_reason']=int(record[2]) if self.mode!='oracle_feature_ready' else -1
        row.update(actual_tif=None if child is None else child.tif,actual_quantity=0 if child is None else child.quantity,
                   actual_limit=None if child is None else child.limit)
        self.logs.append(row)
        return child


def replay_day(run,symbol,day,split,fill):
    ident=identity(run); base=out(run)
    regs=[r for r in read_json(base/'registry.json') if r['symbol']==symbol]
    dest=base/'replay'/split/symbol/fill
    if all(completed(dest/r['strategy_id']/day,ident) for r in regs):
        return {'reused':True,'symbol':symbol,'day':day,'fill':fill}
    cache=base/'cache/model'/symbol/day; oraclecache=base/'cache/oracle'/symbol/day
    assert completed(cache,ident) and completed(oraclecache,ident)
    with np.load(cache/'index.npz') as f: index={k:f[k] for k in f.files}
    with np.load(oraclecache/'labels.npz') as f: oracle=OracleProvider({k:f[k] for k in f.files})
    providers={}
    for r in regs:
        mid=r['model_id']
        if mid is not None and mid not in providers:
            with np.load(cache/f'{mid}.npz') as f: providers[mid]=ModelProvider(index,f['prediction_ticks'])
    inst=E.INSTRUMENTS[symbol]; contract,sessions=E.load_day(symbol,date.fromisoformat(day))
    parents=[]; skipped=0; midnight=int(np.datetime64(day,'ns').astype(np.int64))
    for sec,order,window,after in E.build(symbol,sessions,date.fromisoformat(day),2.,5.,5.,inst.quantity):
        if order is None: skipped+=1; continue
        key={'symbol':symbol,'contract':contract,'day':day,'nominal_start_ns':midnight+sec*NS,
             'actual_start_ns':order.start,'deadline_ns':order.deadline,'side':order.side,'quantity':order.quantity,'fill_mode':fill}
        parents.append((key,order,window,after))
    assert len(parents)>0
    # Each fill owns its parent partition; no two workers write the same path.
    parentpath=base/'parents'/split/symbol/fill/f'{day}.json'
    atomic_json(parentpath,{'parents':[k for k,*_ in parents],'skipped_windows':skipped,'identity':ident})
    canonical_evidence={}; outcomes={}; sim=E.Sim(latency_ms=500,cancel_ms=500,fill=fill)
    for reg in regs:
        strategy=reg['strategy_id']; folder=dest/strategy/day
        if completed(folder,ident):
            evidence=read_json(folder/'complete.json'); outcomes[strategy]=evidence
            if reg['model_id'] is not None and not reg['is_alias']: canonical_evidence[reg['model_id']]=(folder,evidence)
            continue
        if reg['method']=='twap': algo=A.Twap(**CONFIG['twap'])
        else: algo=ModelExecutor(symbol,reg['method'],oracle if reg['method']=='oracle_feature_ready' else providers.get(reg['model_id']))
        algo.spec=strategy
        rows=[]; logs=[]; traces=[]; traced=set(); coverage=Counter(); action_hash=hashlib.sha256()
        for parent_id,(key,order,window,after) in enumerate(parents):
            fills,children=E.simulate(order,window,algo,sim)
            metric=E.measure(order,inst,window,after,fills,children)
            childrows=[{slot:getattr(c,slot) for slot in c.__slots__} for c in children]
            action_hash.update(json.dumps([key,fills,childrows],sort_keys=True,allow_nan=False).encode())
            rows.append({**key,**metric,'unfilled':order.quantity-metric['filled']})
            for row in getattr(algo,'logs',[]):
                logs.append({'parent_id':parent_id,**row})
                coverage['decisions']+=1; coverage['eligible']+=row['eligible']; coverage['feature_ready']+=row['feature_ready']
                coverage[row['reason']]+=1
            coverage['forecast_filled_quantity']+=metric['forecast_share']*order.quantity
            if order.side not in traced:
                traced.add(order.side)
                traces.append({**key,'order':asdict(order),'sim':asdict(sim),'source_path':f'data/{symbol}/{day}.parquet',
                    'source_sha256':read_json(cache/'complete.json')['data_sha256'],'fills':fills,'children':childrows,'metrics':metric})
        rowhash=digest(rows); loghash=digest(logs); actionhash=action_hash.hexdigest()
        evidence={'parents':len(rows),'actual_independent_simulations':len(rows),'actions_sha256':actionhash,
                  'metrics_sha256':rowhash,'decisions_sha256':loghash,'coverage':dict(coverage),
                  'parent_manifest_sha256':sha(parentpath),'registered_strategy':reg}
        parquet(folder/'parents.parquet',rows)
        # Alias simulation above is mandatory. Content-addressed log sharing occurs only AFTER exact evidence comparison.
        if reg['is_alias']:
            cf,ce=canonical_evidence[reg['model_id']]
            for name in ('actions_sha256','metrics_sha256','decisions_sha256'):
                assert evidence[name]==ce[name],f'alias replay mismatch {strategy}: {name}'
            atomic_json(folder/'evidence_reference.json',{'path':str(cf.relative_to(base)),'verified_independent_replay':True,
                                                       'decisions_sha256':loghash,'actions_sha256':actionhash})
        else:
            if logs: parquet(folder/'decisions.parquet',logs)
            atomic_json(folder/'traces.json',traces)
        commit(folder,ident,evidence)
        outcomes[strategy]=evidence
        if reg['model_id'] is not None and not reg['is_alias']: canonical_evidence[reg['model_id']]=(folder,evidence)
    assert len(outcomes)==len(regs)
    atomic_json(base/'replay'/split/'day_manifests'/symbol/fill/f'{day}.json',{
        'identity':ident,'symbol':symbol,'day':day,'fill':fill,'parents':len(parents),'strategies':len(regs),
        'actual_independent_simulations':len(parents)*len(regs),'aliases_verified':sum(r['is_alias'] for r in regs),
        'strategy_complete_sha256':{r['strategy_id']:sha(dest/r['strategy_id']/day/'complete.json') for r in regs}})
    return {'symbol':symbol,'day':day,'fill':fill,'parents':len(parents),'strategies':len(regs)}
