"""Source prediction reproduction, strict pairing and independent trace audit."""
from datetime import date
from pathlib import Path
import subprocess
import sys
import json
import numpy as np
import pyarrow.parquet as pq
from common.artifacts import read_json, sha
from common.features import feature_matrix,kernel
from common.market import read_day,HORIZONS
from common.training import Predictor
from method.oracle_executor.experiment import A,E,KEYS,CONFIG
from .core import ROOT,out,guard,atomic_json,dates,completed,digest
from .pipeline import ModelProvider,OracleProvider,ModelExecutor


def verify(run):
    guard(run)
    folder=out(run)
    result=subprocess.run([sys.executable,'-m','unittest','discover','-s','development/predict/tests','-v'],cwd=ROOT,
                          text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (folder/'unit_tests.log').write_text(result.stdout)
    if result.returncode: raise RuntimeError(f'unit tests failed: {folder}/unit_tests.log')
    records=[]; raw_days={}; feature_cache={}
    for rec in read_json(folder/'source_manifest.json')['models']:
        model=ROOT/rec['path'];p=Predictor(model);m=p.metadata;sym=m['symbol']
        saved=sorted((model/'predictions/model_validation').glob('20??-??-??.parquet'))[0]
        day=saved.stem
        if (sym,day) not in raw_days:
            raw_days[sym,day]=read_day(ROOT/'data'/sym/f'{day}.parquet',sym)[0]
        key=(sym,day,m['group'],m['decay'])
        if key not in feature_cache:
            xs=[];ts=[];valid=[]
            for s in raw_days[sym,day]:
                x,v,c=feature_matrix(s,m['group'],m['decay']);assert c==m['columns']
                xs.append(x);ts.append(s.ts);valid.append(v)
            feature_cache[key]=(np.concatenate(xs),np.concatenate(ts),np.concatenate(valid))
        x,ts,ready=feature_cache[key]
        table=pq.read_table(saved); savedts=table['timestamp_ns'].to_numpy();pos=np.searchsorted(ts,savedts)
        np.testing.assert_array_equal(ts[pos],savedts);assert ready[pos].all()
        expected=np.column_stack([table[f'prediction_ticks_{h}'].to_numpy() for h in HORIZONS[sym]])
        actual=p.predict(x[pos])
        tolerance=1e-10 if m['method']=='ridge' else 1e-5
        np.testing.assert_allclose(actual,expected,rtol=0,atol=tolerance)
        # Batch-size differences may only be float32 rounding; quantify, do not loosen after seeing errors.
        batched=np.concatenate([p.predict(x[pos[i:i+8192]]) for i in range(0,len(pos),8192)])
        np.testing.assert_allclose(batched,expected,rtol=0,atol=tolerance)
        records.append({'symbol':sym,'model_id':rec['model_id'],'source_prediction':str(saved.relative_to(ROOT)),
                        'source_sha256':sha(saved),'rows':len(pos),'atol_ticks':tolerance,
                        'max_absolute_error_ticks':float(np.max(abs(actual-expected))),
                        'batched_max_absolute_error_ticks':float(np.max(abs(batched-expected)))})
    atomic_json(folder/'source_prediction_reproduction.json',records)
    atomic_json(folder/'verification_complete.json',{'tests':'passed','models_reproduced':len(records),'identity':guard(run),
                                                  'unit_log_sha256':sha(folder/'unit_tests.log')})
    return {'models_reproduced':len(records),'tests':'passed'}


def strict_keys(rows):
    keys=[tuple(r[k] for k in KEYS) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('duplicate parent key')
    return keys


def check_pairing(reference,rows):
    if strict_keys(reference)!=strict_keys(rows):raise ValueError('missing/reordered parent keys; inner joins forbidden')


def audit_split(run,split,trace_audit=True):
    ident=guard(run,split=='final_evaluation');base=out(run);regs=read_json(base/'registry.json')
    manifest=[]; trace_records=[]
    for symbol,ds in dates(run,split).items():
        sr=[r for r in regs if r['symbol']==symbol]
        for fill in ('queue','cross'):
            for day in ds:
                root=base/'replay'/split/symbol/fill
                ref=None;canonical={}
                marker=base/'replay'/split/'day_manifests'/symbol/fill/f'{day}.json'
                record=read_json(marker)
                assert record['strategies']==len(sr)
                for reg in sr:
                    f=root/reg['strategy_id']/day
                    assert completed(f,ident)
                    assert sha(f/'complete.json')==record['strategy_complete_sha256'][reg['strategy_id']]
                    rows=pq.read_table(f/'parents.parquet').to_pylist()
                    if ref is None:ref=rows;strict_keys(ref)
                    else:check_pairing(ref,rows)
                    evidence=read_json(f/'complete.json')
                    assert evidence['actual_independent_simulations']==len(rows)
                    if reg['is_alias']:
                        ce=canonical[reg['model_id']]
                        for name in ('actions_sha256','metrics_sha256','decisions_sha256'):
                            assert evidence[name]==ce[name]
                    elif reg['model_id']:canonical[reg['model_id']]=evidence
                manifest.append({'symbol':symbol,'day':day,'fill':fill,'parents':len(ref),'strategies':len(sr),
                                 'marker_sha256':sha(marker),'aliases_verified':record['aliases_verified']})
            if trace_audit:
                trace_records+=audit_traces(run,split,symbol,fill,ds[0])
    atomic_json(base/f'{split}_complete.json',{'identity':ident,'partitions':manifest,
        'strategy_fill_combinations':sum(len([r for r in regs if r['symbol']==s])*2 for s in HORIZONS),
        'independent_parent_simulations':sum(r['parents']*r['strategies'] for r in manifest),
        'strict_pairing':'passed','alias_independent_replays':'passed'})
    atomic_json(base/f'{split}_trace_audit.json',trace_records)
    return {'split':split,'daily_partitions':len(manifest),'trace_audits':len(trace_records)}


def audit_traces(run,split,symbol,fill,day):
    base=out(run);cache=base/'cache/model'/symbol/day
    with np.load(cache/'index.npz') as f:index={k:f[k] for k in f.files}
    with np.load(base/'cache/oracle'/symbol/day/'labels.npz') as f:op=OracleProvider({k:f[k] for k in f.files})
    _,sessions=E.load_day(symbol,date.fromisoformat(day)); inst=E.INSTRUMENTS[symbol]
    parents={o.side:(o,w,a) for _,o,w,a in reversed(list(E.build(symbol,sessions,date.fromisoformat(day),2.,5.,5.,inst.quantity))) if o is not None}
    records=[];providers={}
    for r in read_json(base/'registry.json'):
        if r['symbol']!=symbol:continue
        folder=base/'replay'/split/symbol/fill/r['strategy_id']/day
        tracesfolder=base/read_json(folder/'evidence_reference.json')['path'] if r['is_alias'] else folder
        for trace in read_json(tracesfolder/'traces.json'):
            assert sha(ROOT/trace['source_path'])==trace['source_sha256']
            o,w,a=parents[trace['side']]
            if r['method']=='twap':algo=A.Twap(**CONFIG['twap'])
            elif r['method']=='off':algo=A.BestLimit()
            elif r['method']=='oracle_feature_ready':algo=ModelExecutor(symbol,r['method'],op)
            else:
                if r['model_id'] not in providers:
                    with np.load(cache/f"{r['model_id']}.npz") as f:providers[r['model_id']]=ModelProvider(index,f['prediction_ticks'])
                algo=ModelExecutor(symbol,r['method'],providers[r['model_id']])
            fills,children=E.simulate(o,w,algo,E.Sim(fill=fill))
            normalized=json.loads(json.dumps(fills))
            assert normalized==trace['fills']
            assert [{k:getattr(c,k) for k in c.__slots__} for c in children]==trace['children']
            assert E.measure(o,inst,w,a,fills,children)==trace['metrics']
            records.append({'symbol':symbol,'split':split,'fill':fill,'day':day,'strategy':r['strategy_id'],'side':o.side,'passed':True})
    return records
