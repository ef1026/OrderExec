"""Plan5 incremental local-grid replay; old simulation and prediction semantics unchanged."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, datetime, timezone

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[key] = '1'
ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "development").parent
sys.path[:0] = [str(ROOT), str(ROOT/'development/predict')]
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import evaluate as E
from development.execution.experiment import dump, sha, verify_partition, behavior_hash
from development.execution.method.signal_twap.executor import SignalTWAP, ScheduledIOC
from development.execution.signals import OracleSignals
from development.predict.method.signal_twap.provider import ModelSignals

from development.execution.sweep_run import RecordedSignal, providers, project_like, check_lock, guard, read, uid, COUNTERS, PRIOR
GAMMA=[4,4.5,5,5.5,6,7,8,9,10,11,12,13,14,15,16]
B_VALUES=[1.5,1.7,1.9,2,2.2,2.4,2.5,2.7,2.9,3,3.2,3.4,3.6,3.8,4]
ANCHOR_G=[4,6,8,12,16]
ANCHOR_B=[1.5,2,2.5,3,4]
SOURCE='development/execution/runs/joint_signal_sweep_20261206_01'
BATCH=32


def semantic(r):
    return tuple(r.get(k) for k in ('scheme','kind','model_id','gamma','xi_scale'))


def registry():
    old=read(ROOT/PRIOR/'manifest.json')['registry']
    previous=read(ROOT/SOURCE/'manifest.json')
    lookup={semantic(r):r['strategy'] for r in previous['registry'] if r['symbol']=='ETF'}
    choices={r['unit']:r['selected'] for r in read(ROOT/SOURCE/'selection.json')['candidates']}
    rows=[]
    for r in old:
        if r['symbol']!='ETF':continue
        if r['kind']=='twap':
            rows.append({**r,'unit':None,'old_parameter':True,'old_strategy':r['strategy'],
                         'source_strategy':lookup[semantic(r)],'provenance':'referenced'})
            continue
        unit=uid(r);choice=choices[unit];assert choice
        for i,g in enumerate(GAMMA):
            for j,b in enumerate(B_VALUES):
                z={**r,'gamma':g,'xi_scale':b,'ratio':b/g,'grid_i':i,'grid_j':j,'unit':unit,
                   'strategy':f"{r['strategy']}_local_g{i}_b{j}",
                   'old_parameter':g==choice['gamma'] and b==choice['xi_scale'],
                   'old_strategy':r['strategy']}
                z['source_strategy']=lookup.get(semantic(z));z['provenance']='referenced' if z['source_strategy'] else 'new'
                rows.append(z)
    assert len(rows)==4052 and len({r['strategy'] for r in rows})==4052
    assert sum(r['provenance']=='referenced' for r in rows)==110
    return rows


def freeze(run):
    previous=read(ROOT/SOURCE/'manifest.json');original=read(ROOT/PRIOR/'manifest.json')
    for n,h in previous['cache_dependency_hashes'].items():assert sha(ROOT/n)==h,n
    for key in ('data','model_files'):
        for n,h in previous[key].items():assert sha(ROOT/n)==h,n
    assert read(ROOT/SOURCE/'complete.json')['status']=='complete'
    dependencies=list(previous['sources'])
    dependencies += ['plan/plan5.md','development/execution/local_run.py','development/execution/local_analysis.py',
                     'development/execution/tests/test_local.py']
    sources={n:sha(ROOT/n) for n in sorted(set(dependencies))}
    protected={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'development/report').glob('report*.md')}
    for n in ('manifest.json','registry.json','complete.json','replay_complete.json','selection.json','selection.lock.json','independent_audit.json'):
        protected[f'{SOURCE}/{n}']=sha(ROOT/SOURCE/n)
    models=[r for r in previous['models'] if r['symbol']=='ETF']
    jobs={s:[[run,*j[1:]] for j in js if j[2]=='ETF'] for s,js in previous['jobs'].items()}
    # Pick the first development day with recorded signal/data exceptions, before reading new results.
    import gzip as gz
    abnormal=None
    for j in jobs['validation']:
        with gz.open(ROOT/SOURCE/'daily'/j[1]/j[2]/j[3]/'traces.jsonl.gz','rt') as f:
            if any(d['signal_reason'] not in ('model','oracle','twap') for tr in map(json.loads,f) for d in tr['decisions']):
                abnormal=j;break
    assert abnormal is not None
    samples=[]
    for j in (jobs['validation'][0],jobs['validation'][-1],abnormal):
        if j not in samples:samples.append(j)
    # Small full-grid capacity test, distinct from overlap-only reproduction.
    smoke=[jobs['validation'][0],jobs['validation'][-1]]
    payload=dict(sources=sources,data={n:h for n,h in previous['data'].items() if n.startswith('data/ETF/')},
        model_files=previous['model_files'],protected=protected,models=models,jobs=jobs,registry=registry(),
        alignment=previous['alignment'],config={**previous['config'],'gamma':GAMMA,'xi_scale':B_VALUES,
          'selection':'plan5 dual-neighborhood','batch_size':BATCH},sample_jobs=samples,smoke_jobs=smoke,
        cache_dependency_hashes=previous['cache_dependency_hashes'],source_run=SOURCE)
    identity=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    out=ROOT/'development/execution/runs'/run
    if (out/'manifest.json').exists():
        m=read(out/'manifest.json');assert m['identity']==identity,'use new run id after semantic changes';return out,m
    assert not out.exists();out.mkdir(parents=True)
    for n in sources:
        dst=out/'source'/n;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,dst)
    m={**payload,'identity':identity,'run_id':run,'created_utc':datetime.now(timezone.utc).isoformat(),
       'training_runs':0,'model_count':8,'python':sys.version,
       'packages':{n:importlib.metadata.version(n) for n in ('numpy','pandas','polars','pyarrow','scikit-learn','torch')}}
    dump(out/'manifest.json',m);dump(out/'registry.json',m['registry'])
    dump(out/'p0.json',dict(identity=identity,strategies=4052,models=8,training_runs=0,source_run=SOURCE,
         free_bytes=shutil.disk_usage(out).free,sample_dates=[j[3] for j in samples]))
    return out,m


def reference_data(split,symbol,day):
    m=read(ROOT/SOURCE/'manifest.json');folder=ROOT/SOURCE/'daily'/split/symbol/day
    marker=verify_partition(folder,m['identity']);assert marker
    frame=pd.read_parquet(folder/'parents.parquet')
    mapping={semantic(r):r['strategy'] for r in m['registry'] if r['symbol']==symbol}
    with gzip.open(folder/'traces.jsonl.gz','rt') as f:
        traces={(r['parent'],r['strategy'],r['fill']):r for r in map(json.loads,f)}
    return [(SOURCE,frame,mapping,traces,marker)]

def run_day(job):
    run,split,symbol,day=job[:4];sample=len(job)>4;out=ROOT/'development/execution/runs'/run;m=read(out/'manifest.json')
    if split=='evaluation':check_lock(out,m)
    folder=out/('samples' if sample else 'daily')/split/symbol/day
    prior=verify_partition(folder,m['identity'])
    if prior:return {**prior,'resumed':True}
    started=time.monotonic();folder.mkdir(parents=True,exist_ok=True)
    assert sha(ROOT/f'data/{symbol}/{day}.parquet')==m['data'][f'data/{symbol}/{day}.parquet']
    ps=providers(out,m,symbol,day)
    oracle=OracleSignals.from_day(ROOT,symbol,day,m['alignment']['tolerance_ns'][symbol])
    contract,sessions=E.load_day(symbol,date.fromisoformat(day));inst=E.INSTRUMENTS[symbol]
    parents=[];skipped=[];seen=set()
    for sec,o,w,a in E.build(symbol,sessions,date.fromisoformat(day),m['config']['symbols'][symbol]['duration']/60,
                            m['config']['stride_minutes'],m['config']['skip_open_minutes'],inst.quantity):
        if o is None:skipped.append(sec);continue
        parent=f'{symbol}_{day}_{sec}_{o.side}';trace=o.side not in seen;seen.add(o.side)
        parents.append((parent,sec,o,w,a,trace))
    assert len({p[0] for p in parents})==len(parents)>0
    refs=reference_data(split,symbol,day)
    for _,f,_,_,marker in refs:
        assert set(f.parent)=={p[0] for p in parents}
        assert marker['skipped_windows']==skipped
    specs=[r for r in m['registry'] if (r['provenance']=='referenced')==sample]
    source_marker=refs[0][4]
    dump(out/'references'/split/symbol/f'{day}.json',dict(source=f'{SOURCE}/daily/{split}/{symbol}/{day}',
         source_complete_sha256=sha(ROOT/SOURCE/'daily'/split/symbol/day/'complete.json'),
         files=source_marker['files'],parents=len(parents),
         mappings=[dict(strategy=r['strategy'],source_strategy=r['source_strategy'],filter=dict(strategy=r['source_strategy']),
                        rows=len(parents)*2) for r in m['registry'] if r['provenance']=='referenced']))
    writer=None;total=0;trace_count=0;verified={SOURCE:0};trace_verified=0
    tmp=folder/'parents.parquet.tmp';ttmp=folder/'traces.jsonl.gz.tmp'
    with gzip.open(ttmp,'wt',compresslevel=6) as tf:
        for start in range(0,len(specs),BATCH):
            rows=[]
            for spec in specs[start:start+BATCH]:
                common={k:spec[k] for k in ('duration','interval','tail')}
                algo=ScheduledIOC(**common) if spec['kind']=='twap' else RecordedSignal(**common,
                    gamma=spec['gamma'],xi_scale=spec['xi_scale'],
                    provider=ps[spec['model_id']] if spec['kind']=='model' else oracle)
                sr=[];trs=[]
                for parent,sec,o,w,a,trace in parents:
                    hashes=[]
                    for fill in m['config']['fills']:
                        algo.trace=trace
                        fills,children=E.simulate(o,w,algo,E.Sim(m['config']['latency_ms'],m['config']['cancel_ms'],fill))
                        assert all(c.tif=='IOC' for c in children)
                        assert sum(f[1] for f in fills)<=o.quantity
                        assert all(o.start<=f[0]<=o.deadline and f[1]>0 and f[1]%o.lot==0 for f in fills)
                        metric=E.measure(o,inst,w,a,fills,children);bh=behavior_hash(fills,children);hashes.append(bh)
                        row=dict(strategy=spec['strategy'],day=day,parent=parent,side=o.side,contract=contract,fill=fill,
                            nominal_start_seconds=sec,actual_start_ns=o.start,deadline_ns=o.deadline,**metric,
                            unfilled=o.quantity-metric['filled'],behavior_sha256=bh,
                            **{k:algo.counts[k] for k in COUNTERS},
                            signal_updates=algo.counts['model']+algo.counts['oracle'],model_updates=algo.counts['model'])
                        assert np.isfinite(row['is_bps']);sr.append(row)
                        if trace:
                            tr=dict(parent=parent,strategy=spec['strategy'],fill=fill,order=asdict(o),
                                decisions=algo.logs,fills=fills,children=[{k:getattr(c,k) for k in c.__slots__} for c in children],
                                behavior_sha256=bh)
                            tr=json.loads(json.dumps(tr));trs.append(tr)
                            tf.write(json.dumps(tr)+'\n');trace_count+=1
                    assert len(set(hashes))==1
                f=pd.DataFrame(sr).set_index(['parent','fill']).sort_index()
                assert len(f)==len(parents)*2 and f.index.is_unique
                numeric=[k for k in f.select_dtypes(include=['number','bool']).columns]
                assert (f.groupby(level='parent')[numeric].nunique(dropna=False)<=1).all().all()
                key=(spec['scheme'],spec['kind'],spec.get('model_id'),spec.get('gamma'),spec.get('xi_scale'))
                for src,old,mapping,oldtr,_ in refs:
                    oldname=mapping.get(key)
                    if oldname is None:continue
                    expected=old[old.strategy==oldname].set_index(['parent','fill']).sort_index()
                    assert f.index.equals(expected.index)
                    for k in ('behavior_sha256','is_bps','is_ticks','is_net_bps','completed','fill_rate','unfilled',
                              'sweep_share','children','updates','signal_updates'):
                        np.testing.assert_array_equal(f[k].to_numpy(),expected[k].to_numpy(),err_msg=f'{src} {k}')
                    verified[src]+=len(f)
                    for tr in trs:
                        previous=oldtr[(tr['parent'],oldname,tr['fill'])]
                        adapted={**tr,'strategy':oldname}
                        assert project_like(adapted,previous)==previous
                        trace_verified+=1
                rows.extend(sr)
            frame=pd.DataFrame(rows)
            # Stable schema across first TWAP and model-containing batches.
            for k in COUNTERS:frame[k]=frame[k].astype(float if k.endswith('_sum') else 'int64')
            table=pa.Table.from_pandas(frame,preserve_index=False)
            if writer is None:writer=pq.ParquetWriter(tmp,table.schema,compression='zstd',compression_level=6)
            writer.write_table(table.cast(writer.schema));total+=len(frame)
    writer.close();os.replace(tmp,folder/'parents.parquet');os.replace(ttmp,folder/'traces.jsonl.gz')
    assert total==len(parents)*len(specs)*2
    record=dict(identity=m['identity'],split=split,symbol=symbol,day=day,parents=len(parents),rows=total,
        strategies=len(specs),skipped_windows=skipped,seconds=time.monotonic()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        reference_rows=verified,trace_reference_checks=trace_verified,trace_count=trace_count,
        independent_fill_modes_equal=True,files={n:sha(folder/n) for n in ('parents.parquet','traces.jsonl.gz')})
    dump(folder/'complete.json',record);return record

def stage(out,m,jobs,workers,label):
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(run_day,j):j for j in jobs}
        for future in as_completed(futures):
            try:r=future.result()
            except BaseException:
                dump(out/f'failure_{time.time_ns()}.json',dict(job=futures[future],traceback=traceback.format_exc()));raise
            results.append(r)
            dump(out/'progress.json',dict(stage=label,done=len(results),total=len(jobs),last=futures[future],last_seconds=r['seconds']))
            if len(results)%10==0 or len(results)==len(jobs):
                print(f'{label}: {len(results)}/{len(jobs)}; {r["symbol"]} {r["day"]}; {r["seconds"]:.1f}s',flush=True)
    return results


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--workers',type=int,default=32)
    p.add_argument('--smoke-only',action='store_true');args=p.parse_args()
    assert args.run_id.replace('_','').isalnum()
    out,m=freeze(args.run_id);workers=min(32,max(1,args.workers))
    if not (out/'p1.json').exists():
        r=subprocess.run([sys.executable,'-m','unittest','discover','-s','development/execution/tests','-v'],cwd=ROOT,capture_output=True,text=True)
        (out/'tests.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stdout+r.stderr
        from development.execution.model_run import reproduce
        reproduce(out,m)
        dump(out/'p1.json',dict(identity=m['identity'],tests='passed',models_reproduced=8))
        print('P0/P1 passed: 4052 strategies; 8 frozen ETF models reproduced.',flush=True)
    if not (out/'p2.json').exists():
        samples=stage(out,m,[j+['sample'] for j in m['sample_jobs']],min(3,workers),'overlap_reproduction')
        assert all(r['reference_rows'][SOURCE]==r['rows'] for r in samples)
        results=stage(out,m,m['smoke_jobs'],min(2,workers),'full_grid_smoke')
        size=sum(sum((out/'daily'/r['split']/r['symbol']/r['day']/n).stat().st_size for n in r['files']) for r in results)
        estimate=size/len(results)*345*2
        free=shutil.disk_usage(out).free
        assert free>=estimate*1.2,dict(free=free,required=estimate*1.2)
        dump(out/'p2.json',dict(identity=m['identity'],sample_results=samples,results=results,
             estimated_bytes=estimate,free_bytes=free,workers=workers,batch_size=BATCH))
        print(f'P2 passed: estimate {estimate/2**30:.2f} GiB; free {free/2**30:.2f} GiB.',flush=True)
    if args.smoke_only:return
    from development.execution.local_analysis import aggregate_split,select_and_lock
    stage(out,m,m['jobs']['validation'],workers,'validation');aggregate_split(out,m,'validation',workers)
    select_and_lock(out,m);check_lock(out,m);print('P3 complete: choices and CI objects locked.',flush=True)
    stage(out,m,m['jobs']['evaluation'],workers,'evaluation');aggregate_split(out,m,'evaluation',workers)
    guard(out);check_lock(out,m)
    records=[verify_partition(out/'daily'/s/j[2]/j[3],m['identity']) for s,js in m['jobs'].items() for j in js]
    assert len(records)==345 and all(records)
    actual=sum(r['rows'] for r in records);reference=sum(r['parents']*110*2 for r in records)
    dump(out/'replay_complete.json',dict(identity=m['identity'],partitions=345,combinations=16208,
        independent_simulations=actual,referenced_parent_rows=reference,logical_parent_rows=actual+reference,
        sample_replays=sum(r['rows'] for r in read(out/'p2.json')['sample_results']),training_runs=0,models=8,
        selection_lock_sha256=sha(out/'selection.lock.json'),old_results_unchanged=True))
    print('P4 complete; statistics, independent audit and report pending.',flush=True)

if __name__=='__main__':main()
