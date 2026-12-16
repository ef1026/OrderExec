"""Plan4 independent full-grid replay; old simulation and prediction semantics unchanged."""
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

GRID = [.25, .5, 1., 2., 4., 8., 16.]
PRIOR = 'development/execution/runs/model_signal_twap_20261206_01'
ORACLE = 'development/execution/runs/oracle_twap_20261205_02'
BATCH = 32
COUNTERS = ['updates','oracle','model','history_not_ready','invalid_label','matched_after_deadline',
            'beyond_deadline','invalid_current_book','invalid_adjacent_ofi','invalid_book',
            'optimized','target_changed','upper_clipped','lower_clipped','lead_fraction_sum','lag_fraction_sum']


def read(path):
    return json.loads(Path(path).read_text())


def uid(r):
    return '_'.join(str(r[k]) for k in ('symbol','scheme','group','method'))


def registry(old):
    rows = []
    for r in old:
        if r['kind'] == 'twap':
            rows.append({**r, 'old_strategy':r['strategy'], 'old_parameter':True, 'unit':None})
            continue
        for i,g in enumerate(GRID):
            for j,b in enumerate(GRID):
                rows.append({**r, 'strategy':f"{r['strategy']}_g{i}_b{j}",
                    'gamma':g, 'xi_scale':b, 'ratio':b/g, 'grid_i':i, 'grid_j':j,
                    'old_strategy':r['strategy'], 'old_parameter':g==r['gamma'] and b==r['xi_scale'], 'unit':uid(r)})
    assert len(rows)==1768 and len({r['strategy'] for r in rows})==1768
    assert [sum(r['kind']==k for r in rows) for k in ('model','oracle','twap')]==[1568,196,4]
    return rows


class RecordedSignal(SignalTWAP):
    """Instrumentation only: call unchanged optimizer, then record its inputs/output."""
    def choose_target(self, state, scheduled, now):
        target, detail = super().choose_target(state, scheduled, now)
        o = state.order
        if detail['signal_reason'] in ('oracle','model','zero'):
            z = scheduled+o.quantity*(detail['future_cost']-detail['current_cost'])/(2*self.gamma)
            feasible = max(state.filled, scheduled)
            self.counts['optimized'] += 1
            self.counts['target_changed'] += target != feasible
            self.counts['upper_clipped'] += z > o.quantity
            self.counts['lower_clipped'] += z < state.filled
            self.counts['lead_fraction_sum'] += max(0,target-scheduled)/o.quantity
            self.counts['lag_fraction_sum'] += max(0,scheduled-target)/o.quantity
            if self.trace:
                detail.update(continuous_target=z, feasible_twap=feasible,
                              f=state.filled/o.quantity, s=scheduled/o.quantity,
                              raw_prediction=detail['signed_signal']*o.sign,
                              remaining=o.quantity-state.filled, remaining_seconds=(o.deadline-now)/E.SEC)
        return target, detail


def guard(out):
    m = read(out/'manifest.json')
    for key in ('sources','data','model_files','protected'):
        for name,h in m[key].items():
            assert sha(ROOT/name)==h, name
    return m


def freeze(run):
    old = read(ROOT/PRIOR/'manifest.json')
    for key in ('data','model_files'):
        for name,h in old[key].items(): assert sha(ROOT/name)==h, name
    # The cache's actual dependency code must be byte-identical to plan3.
    dependencies = ['evaluate.py','algos.py','development/execution/method/signal_twap/executor.py',
                    'development/execution/signals.py']
    dependencies += [n for n in old['sources'] if n.startswith('development/predict/') and n.endswith('.py')]
    for n in dependencies: assert sha(ROOT/n)==old['sources'][n], n
    files = [ROOT/n for n in dependencies]
    files += [ROOT/'plan/plan4.md', ROOT/'development/execution/experiment.py',
              ROOT/'development/execution/model_run.py', *sorted((ROOT/'development/execution').glob('sweep*.py')),
              *sorted((ROOT/'development/execution/tests').glob('*.py'))]
    sources = {str(p.relative_to(ROOT)):sha(p) for p in files}
    protected_paths = [ROOT/'development/report'/f'report{i}.md' for i in (1,2,3)]
    for src in (PRIOR,ORACLE):
        protected_paths += [p for p in (ROOT/src).glob('*.json')]
        protected_paths += list((ROOT/src/'analysis').glob('*.csv'))
    protected = {str(p.relative_to(ROOT)):sha(p) for p in protected_paths}
    config = {**old['config'], 'gamma':GRID, 'xi_scale':GRID, 'selection':'plan4 section 6',
              'batch_size':BATCH, 'bootstrap_seed':0, 'bootstrap_repeats':2000, 'cost_epsilon':1e-10}
    jobs = {s:[[run,s,j[2],j[3]] for j in js] for s,js in old['jobs'].items()}
    regs=registry(old['registry'])
    payload=dict(sources=sources,data=old['data'],model_files=old['model_files'],protected=protected,
                 config=config,registry=regs,models=old['models'],jobs=jobs,alignment=old['alignment'])
    identity=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    out=ROOT/'development/execution/runs'/run
    if (out/'manifest.json').exists():
        m=read(out/'manifest.json');assert m['identity']==identity,'new run ID required'
        return out,m
    assert not out.exists()
    out.mkdir(parents=True)
    for n in sources:
        dest=out/'source'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,dest)
    m={**payload,'identity':identity,'run_id':run,'created_utc':datetime.now(timezone.utc).isoformat(),
       'prior':PRIOR,'oracle_source':ORACLE,'cache_dependency_hashes':{n:sha(ROOT/n) for n in dependencies},
       'training_runs':0,'model_count':16,'python':sys.version,
       'packages':{n:importlib.metadata.version(n) for n in ('numpy','pandas','polars','pyarrow','scikit-learn','torch')},
       'smoke_jobs':[[run,*j[1:]] for j in old['smoke_jobs']]}
    dump(out/'manifest.json',m);dump(out/'registry.json',regs)
    dump(out/'p0.json',dict(identity=identity,strategies=1768,models=16,training_runs=0))
    return out,m


def providers(out,m,symbol,day):
    old=read(ROOT/PRIOR/'manifest.json'); folder=ROOT/PRIOR/'cache'/symbol/day
    evidence=verify_partition(folder,old['identity']);assert evidence
    assert evidence['data_sha256']==m['data'][f'data/{symbol}/{day}.parquet']
    with np.load(folder/'index.npz') as z: index={k:z[k] for k in z.files}
    assert len(index['timestamp_ns'])==evidence['rows']
    assert int(index['ready'].sum())==evidence['ready']
    assert np.all(np.diff(index['timestamp_ns'])>0)
    result={}
    for r in m['models']:
        if r['symbol']!=symbol:continue
        assert evidence['model_hashes'][r['model_id']]==r['complete_sha256']
        with np.load(folder/f"{r['model_id']}.npz") as z:
            result[r['model_id']]=ModelSignals(index,z['prediction_ticks'],symbol)
    dump(out/'cache_references'/symbol/f'{day}.json',dict(source=str(folder.relative_to(ROOT)),
         source_complete_sha256=sha(folder/'complete.json'),files=evidence['files'],
         data_sha256=evidence['data_sha256'],models=evidence['model_hashes']))
    return result


def reference_data(split,symbol,day):
    refs=[]
    for src in (PRIOR,ORACLE):
        m=read(ROOT/src/'manifest.json');folder=ROOT/src/'daily'/split/symbol/day
        evidence=verify_partition(folder,m['identity']);assert evidence
        frame=pd.read_parquet(folder/'parents.parquet')
        with gzip.open(folder/'traces.jsonl.gz','rt') as f:
            traces={(r['parent'],r['strategy'],r['fill']):r for r in map(json.loads,f)}
        mapping={}
        for r in m['registry']:
            if r['symbol']==symbol:
                key=(r['scheme'],r['kind'],r.get('model_id'),r.get('gamma'),r.get('xi_scale'))
                mapping[key]=r['strategy']
        refs.append((src,frame,mapping,traces,evidence))
    return refs


def project_like(new,old):
    if isinstance(old,dict):return {k:project_like(new[k],v) for k,v in old.items()}
    if isinstance(old,list):
        assert len(new)==len(old)
        return [project_like(a,b) for a,b in zip(new,old)]
    return new


def check_lock(out,m):
    lock=read(out/'selection.lock.json')
    assert lock['identity']==m['identity']
    assert lock['selection_sha256']==sha(out/'selection.json')
    for name,h in lock['inputs'].items():assert sha(out/name)==h,name
    return lock


def run_day(job):
    run,split,symbol,day=job;out=ROOT/'development/execution/runs'/run;m=read(out/'manifest.json')
    if split=='evaluation':check_lock(out,m)
    folder=out/'daily'/split/symbol/day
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
    specs=[r for r in m['registry'] if r['symbol']==symbol]
    writer=None;total=0;trace_count=0;verified={PRIOR:0,ORACLE:0};trace_verified=0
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
    assert total==len(parents)*884*2
    record=dict(identity=m['identity'],split=split,symbol=symbol,day=day,parents=len(parents),rows=total,
        strategies=884,skipped_windows=skipped,seconds=time.monotonic()-started,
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
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True)
    p.add_argument('--workers',type=int,default=24);p.add_argument('--smoke-only',action='store_true')
    args=p.parse_args();assert args.run_id.replace('_','').isalnum()
    out,m=freeze(args.run_id);workers=min(32,max(1,args.workers))
    if not (out/'p1.json').exists():
        r=subprocess.run([sys.executable,'-m','unittest','discover','-s','development/execution/tests','-v'],cwd=ROOT,capture_output=True,text=True)
        (out/'tests.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stdout+r.stderr
        from development.execution.model_run import reproduce
        reproduce(out,m)
        dump(out/'p1.json',dict(identity=m['identity'],tests='passed',models_reproduced=16))
        print('P0/P1 passed: full grid, tests and 16 frozen models.',flush=True)
    if not (out/'p2.json').exists():
        results=stage(out,m,m['smoke_jobs'],min(4,workers),'smoke')
        total_bytes=sum(sum((out/'daily'/r['split']/r['symbol']/r['day']/n).stat().st_size for n in r['files']) for r in results)
        estimated=total_bytes/len(results)*690*1.5  # parent/trace outputs plus statistics and temporary overhead
        free=shutil.disk_usage(out).free
        assert free>=estimated*1.2,dict(free=free,required=estimated*1.2)
        dump(out/'p2.json',dict(identity=m['identity'],results=results,estimated_bytes=estimated,
             free_bytes=free,required_margin=1.2,workers=workers,batch_size=BATCH))
        print(f'P2 passed: estimate {estimated/2**30:.2f} GiB, free {free/2**30:.2f} GiB',flush=True)
    if args.smoke_only:return
    from development.execution.sweep_analysis import aggregate_split, select_and_lock
    stage(out,m,m['jobs']['validation'],workers,'validation')
    aggregate_split(out,m,'validation',workers)
    select_and_lock(out,m)
    print('P3 complete: development choices locked.',flush=True)
    check_lock(out,m)
    stage(out,m,m['jobs']['evaluation'],workers,'evaluation')
    aggregate_split(out,m,'evaluation',workers)
    check_lock(out,m);guard(out)
    records=[verify_partition(out/'daily'/s/j[2]/j[3],m['identity']) for s,js in m['jobs'].items() for j in js]
    assert len(records)==690 and all(records)
    rows=sum(r['rows'] for r in records);assert rows==112176064
    dump(out/'replay_complete.json',dict(identity=m['identity'],partitions=690,combinations=7072,
         independent_simulations=rows,training_runs=0,models=16,
         selection_lock_sha256=sha(out/'selection.lock.json'),old_results_unchanged=True))
    print('P4 complete: all independent replays; P5 statistics/report pending.',flush=True)


if __name__=='__main__':main()
