"""Run plan8 from the project root. New IDs are exclusive; resume rechecks inputs."""
import os
import sys

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','ARROW_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
import fcntl
import importlib.metadata
import json
import multiprocessing as mp
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time

import pyarrow as pa
import evaluate as E
from development.execution.common.admission import capacity, resources, GIB
from development.execution.common.forecasts import dates, load_model
from development.execution.common.partitions import write, verify
from development.execution.common.plan8_registry import (
    BASE, FOUR, FIVE, METHODS, SETTINGS, SHARED, SPLITS, SYMBOLS, digest, read, registry, sha)
from development.execution.common.stages import (
    context, commit, parent_day, fit_cache, shared, fit_one, partitions, daily, receipt)

PLAN = BASE/'experiments/plan8'
PREDICT = Path('development/predict')
RUNS = BASE/'runs'
SERVER = Path(__file__).resolve().parents[4]
PYTHON = os.environ.get('ORDEREXEC_PYTHON', sys.executable)
FIT, VALIDATION, REVIEW = SPLITS
BATCHES = ('batch_0001','batch_0002')


def threads():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def files():
    paths = [Path('plan/plan8.md'), Path('evaluate.py'),Path('algos.py'),BASE/'signals.py',BASE/'experiment.py',
             PREDICT/'method/mlp/model.py',PREDICT/'method/ridge/model.py',
             PREDICT/'configs/first_round_training.json',
             Path('development/maintenance/reconstruct_legacy_prediction.py'),
             Path('development/maintenance/plan6_retention.py')]
    paths += [PREDICT/'common'/(x+'.py') for x in (
        'market','features','labels','training','artifacts','dataset','preprocessing','metrics')]
    for folder in [PLAN,BASE/'common',BASE/'tests']+[BASE/m for m in METHODS]:
        paths.extend(p for p in folder.rglob('*') if p.suffix in ('.py','.json','.md')
                     and p.is_file() and not p.is_symlink())
    return {str(p):sha(p) for p in sorted(set(paths))}


def descriptor(path,source,purpose):
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),base='project',
                source=source,purpose=purpose,kind='referenced')


def setup(root,smoke,parent,repair=None):
    sources = files()
    date_table,data = dates()
    if smoke:
        date_table = {FIT:{s:date_table[FIT][s][:2] for s in SYMBOLS}}
    config = dict(read(PLAN/'config.json'),clock_seconds=SETTINGS,instruments={
        s:{k:getattr(E.INSTRUMENTS[s],k) for k in ('quantity','lot','max_child','tick','fee_bps','multiplier')}
        for s in SYMBOLS})
    contract = digest([sources,config,data,date_table,smoke])
    r = registry(contract)
    config['strategies'] = r['strategies']
    meta = dict(run_id=root.name,smoke=smoke,host=socket.gethostname(),started=datetime.now().astimezone().isoformat(),
                command=[sys.executable,'-B','-m','development.execution.experiments.plan8.run',*sys.argv[1:]],
                dates=date_table,data=data,sources=sources,contract=contract,smoke_parent=parent,
                registry_sha256=digest(r),config_sha256=digest(config),scope='P0-P2' if smoke else 'P0-P5')
    if repair:
        prior = RUNS/repair
        meta['repair'] = dict(parent=prior.name,manifest=sha(prior/'manifest.json'),reuse=[],
                              reason='Reconstruct retired H1 2025 validation tables and verify the original SHA-256.')
    refs = []
    for f in (FOUR/'manifest.json',FIVE/'manifest.json',SHARED/'models_frozen.json',SHARED/'alignment_policy.json'):
        refs.append(descriptor(f,f.parent.name,'input manifest'))
    for m in r['predictors'].values():
        p = Path(m['path'])
        for f in sorted({'complete.json','calibration_edges.json',*read(p/'complete.json')['files_sha256']}):
            refs.append(descriptor(p/f,SHARED.name,'frozen predictor'))
    for f,h in data.items():
        ref = descriptor(Path(f),'raw','market')
        assert ref['sha256']==h
        refs.append(ref)
    root.mkdir(exist_ok=False)
    for p,h in sources.items():
        copy = root/'source'/p
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,copy)
        assert sha(copy)==h
    write(root/'environment.json',dict(python=sys.version,executable=sys.executable,device='cpu',threads=1,
        deterministic=True,versions={pkg:importlib.metadata.version(pkg) for pkg in
        ('torch','numpy','scikit-learn','joblib','pyarrow','pandas','polars','matplotlib')}))
    write(root/'registry.json',r)
    write(root/'references/files.json',refs)
    write(root/'config_snapshot.json',config)
    write(root/'schemas/contract.json',dict(version=1,format='parquet+json+npz',time='int64 ns',
        units=dict(IM='contracts',ETF='shares',is_bps='bp',signals='ticks',read_ns='ns',decision_ns='ns'),
        keys=['run_id','split','strategy_id','symbol','day','contract','nominal_ns','start_ns','deadline_ns',
              'side','quantity','fill'],fills=['queue','cross'],splits=list(SPLITS),
        null_reasons=dict(seed='not applicable',finish_seconds='incomplete',maker_markout5_bps='no measurable maker fill',
                          avg_price='no fills',market_vwap='missing volume or turnover',other='no valid observation')))
    meta['files'] = {f:sha(root/f) for f in ('registry.json','config_snapshot.json','environment.json',
                                                'references/files.json','schemas/contract.json')}
    meta['identity'] = digest(meta)
    write(root/'manifest.json',meta)


def verify_inputs(root):
    meta,r = context(root)
    assert meta['run_id']==root.name and meta['identity']==digest({k:v for k,v in meta.items() if k!='identity'})
    assert files()==meta['sources'] and registry(meta['contract'])==r
    assert all(sha(root/'source'/p)==h for p,h in meta['sources'].items())
    assert all(sha(root/f)==h for f,h in meta['files'].items())
    for f in read(root/'references/files.json'):
        assert sha(Path(f['path']))==f['sha256'], f['path']
    return meta,r


def immutable(root,file,value):
    if (root/file).exists():
        if read(root/file)!=value:
            raise ValueError(f'lock mismatch: {file}')
    else:
        write(root/file,value)


def p0(root):
    meta,r = verify_inputs(root)

    def audit(folder):
        from development.execution.common.prediction_check import check
        predictors = {k:load_model(v) for k,v in r['predictors'].items()}
        write(folder/'models.json',{k:p.metadata for k,p in predictors.items()})
        write(folder/'inference.json',check(r['predictors'],predictors,folder))
        from development.execution.signal_twap.executor import discrete_target
        vals = {str(v):discrete_target(5,1,1,2,v,16,1,.5) for v in (-3.21,-3.2,-3.19,3.19,3.2,3.21)}
        write(folder/'rounding.json',vals)
        return dict(models=len(predictors),strategies=len(r['strategies']),fits=len(r['fits']),
                    data=len(meta['data']),resources=resources(root),price_training=0)

    commit(root,'audit/P0',[],audit)
    totals = {}
    for split in meta['dates']:
        totals[split] = {}
        for sym in SYMBOLS:
            count,skipped = 0,0
            for d in meta['dates'][split][sym]:
                result = parent_day(root,sym,d)
                old = FOUR/'daily'/('evaluation' if split==REVIEW else 'validation')/sym/d/'complete.json'
                assert read(old)['parents']==result['rows']
                count += result['rows']
                skipped += result['skipped']
            totals[split][sym] = dict(parents=count,skipped=skipped)
    immutable(root,'audit/parent_counts.json',totals)
    print('P0',totals,flush=True)

    def tests(folder):
        paths = sorted((BASE/'tests').glob('test*.py'))
        for method in METHODS[2:]:
            paths.extend(sorted((BASE/method/'tests').glob('test*.py')))
        cmd = [sys.executable,'-B','-m','unittest',*map(str,paths)]
        with (folder/'tests.log').open('w') as f:
            status = subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
        if status:
            raise ValueError('contract tests failed')
        return dict(command=cmd,status=status)
    commit(root,'audit/P1',['audit/P0'],tests)
    print('P1 tests passed',flush=True)


def dispatch(root,phase,jobs,projected,worker_ram=6*GIB):
    """A single non-nested pool. Admit one, two, then four after successful completions."""
    pending, running = list(reversed(jobs)),set()
    started = done = 0
    log = root/'scheduling'/f'{phase}_{time.time_ns()}.jsonl'
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=threads) as pool:
        while pending or running:
            limit = 1 if done<1 else 2 if done<3 else 4
            if pending:
                allowed = capacity(root,projected(),limit,worker_ram,phase)
                while pending and len(running)<allowed:
                    fn,*args = pending.pop()
                    running.add(pool.submit(fn,root,*args))
                    started += 1
                    with log.open('a') as f:
                        f.write(json.dumps(dict(time_ns=time.time_ns(),version=1,job=fn.__name__,args=args,
                                                concurrent=len(running),started=started))+'\n')
            if not running:
                if pending:
                    time.sleep(60)
                continue
            finished,running = wait(running,timeout=60,return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
                done += 1
                if done==1 or done%10==0 or done==len(jobs):
                    print(phase,done,'/',len(jobs),flush=True)


def anchors(root, names):
    locked = {}
    for name in names:
        meta = verify(root,name)
        if meta['inputs']['identity']!=context(root)[0]['identity']:
            raise ValueError(f'foreign identity {name}')
        locked[name] = receipt(root,name)
    return locked


def shared_jobs():
    return [(shared,'IM','discrete_dp'),(shared,'IM','maker_taker'),(shared,'ETF','maker_taker')]


def frozen(root):
    meta,r = verify_inputs(root)
    names = ['audit/P0','audit/P1']
    for dates_ in meta['dates'].values():
        names += [f'parents/{s}/{d}' for s in SYMBOLS for d in dates_[s]]
    for s in SYMBOLS:
        names += [f'cache/{kind}/{s}/{d}' for d in meta['dates'][FIT][s] for kind in ('model','oracle')]
    names += [f'fit/shared/{m}/{s}' for _,s,m in shared_jobs()]
    names += [x['folder'] for x in r['fits'].values()]
    for key,spec in r['fits'].items():
        folder = root/spec['folder']
        params = read(folder/'parameters.json')
        assert all(params[k]==v for k,v in spec.items())
        assert read(folder/'sample_manifest.json')['dates']==meta['dates'][FIT][spec['symbol']]
        if spec['method_id']=='E8':
            assert read(folder/'training.json')['epochs_completed']==(1 if meta['smoke'] else 10)
    return dict(manifest=sha(root/'manifest.json'),registry=sha(root/'registry.json'),
                parent_counts=sha(root/'audit/parent_counts.json'),partitions=anchors(root,names),fits=len(r['fits']))


def fit_all(root,projected):
    meta,r = context(root)
    prefix = 'P2' if meta['smoke'] else 'P3'
    if not (root/'freeze.json').exists():
        days = meta['dates'][FIT]
        dispatch(root,prefix+'_predict',[(fit_cache,s,d) for s in SYMBOLS for d in days[s]],projected)
        dispatch(root,prefix+'_shared',shared_jobs(),projected)
        dispatch(root,prefix+'_train',[(fit_one,key) for key in r['fits']],projected)
    immutable(root,'freeze.json',frozen(root))
    print(prefix,'weights locked',flush=True)


def daily_checks(root,split):
    manifest,_ = context(root)
    names = []
    nrows,nstrat,compared = 0,0,0
    for name,specs in partitions(root,split):
        sym,d = name.split('/')[2:4]
        info = verify(root,name)
        assert info['inputs']['identity']==manifest['identity']
        assert info['inputs']['strategies']==[s['strategy_id'] for s in specs]
        assert info['inputs']['freeze']==sha(root/'freeze.json')
        assert info['inputs']['fills']==['queue','cross']
        count = len(read(root/f'parents/{sym}/{d}/parents.json')['parents'])
        assert info['result']['rows']==count*2*len(specs)==info['files']['parents.parquet']['rows']
        assert info['files']['diagnostics.parquet']['rows']==info['result']['rows']
        assert info['result']['traces']==4*len(specs)
        ref = sum(v['rows'] for v in info['result']['reference'].values())
        assert ref==count*2*sum(s['method_id']=='E0' or s['historical'] for s in specs)
        compared += ref
        names.append(name)
        nrows += info['result']['rows']
        nstrat += 2*len(specs)
    days = len(manifest['dates'][split]['IM'])
    assert nstrat==days*390 and len(names)==days*4
    return names,dict(rows=nrows,strategy_days=nstrat,overlap=compared,combinations=390)


def review_lock(root):
    names,counts = daily_checks(root,VALIDATION)
    return dict(freeze=sha(root/'freeze.json'),validation=anchors(root,names+['analysis/'+VALIDATION]),
                qualification=sha(root/'analysis'/VALIDATION/'qualification.csv'),
                comparison_rules=sha(PLAN/'analysis.py'),counts=counts)


def run_split(root,split,projected):
    from . import analysis
    from development.execution.common.diagnostics import aggregate
    meta,_ = context(root)
    if split==REVIEW:
        if read(root/'freeze.json')!=frozen(root) or read(root/'review.lock.json')!=review_lock(root):
            raise ValueError('review inputs changed')
    phase = {FIT:'P2',VALIDATION:'P4',REVIEW:'P5'}[split]
    dates_ = meta['dates'][split]
    jobs = [(daily,split,s,d) for s in SYMBOLS for d in dates_[s]]
    dispatch(root,phase+'_replay',jobs,projected)
    names,counts = daily_checks(root,split)
    paths = [root/n for n in names]
    if not meta['smoke']:
        def stats(folder):
            import pandas as pd
            result = analysis.analyze(root,split,folder,paths)
            assert result['rows']==counts['rows']
            result['diagnostics'] = aggregate(root,split,folder,paths)
            coverage = pd.DataFrame([row for path in paths for row in
                                     read(path/'complete.json')['result']['e0_coverage']])
            group = coverage.groupby(['symbol','source','historical','horizon_seconds']).sum()
            group['availability_rate'] = group.valid/group.eligible
            group['zero_rate'] = group.zeros/group.valid
            group.to_csv(folder/'e0_coverage.csv')
            return result
        while not capacity(root,projected(),1,40*GIB,phase+'_analysis'):
            time.sleep(60)
        commit(root,'analysis/'+split,names,stats,comparison_rules=sha(PLAN/'analysis.py'))
        if split==VALIDATION:
            immutable(root,'review.lock.json',review_lock(root))
    immutable(root,f'audit/{phase}_replay.json',counts)
    print(phase,counts,flush=True)
    return counts


def projection(root):
    """Scale smoke evidence by real day/epoch counts, not by the number of methods."""
    from collections import Counter
    sizes,seconds = Counter(),Counter()
    peak = qp = largest = 0
    counts = {}
    paths = list(read(root/'freeze.json')['partitions'])+[name for name,_ in partitions(root,FIT)]
    for name in paths:
        rec = verify(root,name)
        result = rec['result']
        category = name.split('/')[0]
        factor = {'parents':345/2,'cache':345/2,'smoke':279/2,'fit':66/2}.get(category,1)
        if name.startswith('fit/shared/'):
            category = 'samples'
            if 'maker_taker' in name:
                counts[name]=result['mean_replays']
        if name.startswith('fit/signal_rl'):
            category = 'ppo'
            factor *= 10
        seconds[category] += result['seconds']*factor
        peak = max(peak,result['peak_rss_kib']*1024)
        qp += result.get('qp_solves',0)
        largest = max(largest,sum(x['bytes'] for x in rec['files'].values()))
        for filename,detail in rec['files'].items():
            group,scale = category,factor
            if filename.endswith('.gz'):
                group = 'traces'
            if filename.endswith(('.pt','.npz')) and category in ('ppo','fit'):
                group,scale = 'weights_and_checkpoints',1
            sizes[group] += int(detail['bytes']*scale)
    sizes.update(dict(analysis_and_delivery=3*GIB,temporary=max(2*GIB,largest*4),
                      retries=max(2*GIB,largest*4),metadata=GIB))
    return dict(bytes_by_category=dict(sizes),projected_bytes=int(sum(sizes.values())*1.25),
                safety_factor=1.25,worker_seconds_by_category=dict(seconds),peak_process_bytes=peak,
                e7_mean_replays=counts,etf_qp_solves=qp,ppo_seconds_per_epoch=seconds['ppo']/360,
                serial_hours=sum(seconds.values())/3600,parallel_ideal_hours=sum(seconds.values())/14400)


def smoke_proof(smoke_root):
    m = read(smoke_root/'manifest.json')
    if not m['smoke'] or read(smoke_root/'freeze.json')!=frozen(smoke_root):
        raise ValueError('smoke lock mismatch')
    names,counts = daily_checks(smoke_root,FIT)
    expected = dict(smoke=True,freeze=sha(smoke_root/'freeze.json'),partitions=anchors(smoke_root,names),
                    counts=counts,projection_sha256=sha(smoke_root/'audit/capacity.json'))
    if read(smoke_root/'complete.json')!=expected:
        raise ValueError('smoke incomplete')
    return dict(id=smoke_root.name,sha256=sha(smoke_root/'complete.json'))


def deliver(root):
    from .analysis import report
    if read(root/'freeze.json')!=frozen(root) or read(root/'review.lock.json')!=review_lock(root):
        raise ValueError('invalid review lock')
    names,review = daily_checks(root,REVIEW)
    val = read(root/'review.lock.json')['counts']
    totals = {k:v+val[k] for k,v in review.items()}
    assert totals['combinations']==780 and totals['strategy_days']==108810
    counts = read(root/'audit/parent_counts.json')
    assert totals['rows']==2*sum(n*counts[split][s]['parents'] for s,n in zip(SYMBOLS,(97,98))
                                  for split in (VALIDATION,REVIEW))
    evidence = anchors(root,names+['analysis/'+REVIEW])
    immutable(root,'audit/P5.json',dict(totals=totals,review=evidence))
    def render(folder):
        output = report(root,folder)
        for split in (VALIDATION,REVIEW):
            dest = folder/'analysis'/split
            dest.mkdir(parents=True)
            for p in (root/'analysis'/split).glob('*.csv'):
                shutil.copyfile(p,dest/p.name)
        return output
    revision = 'report_revisions/v001'
    data = commit(root,revision,['analysis/'+s for s in (VALIDATION,REVIEW)],render,
                  review_lock=sha(root/'review.lock.json'),audit=sha(root/'audit/P5.json'))
    report_dir = Path('development/report')
    for rel in [f['path'] for f in data['figures']]+['report8.md']:
        src,dest = root/revision/rel,report_dir/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if sha(src)!=sha(dest):
                raise FileExistsError(f'preserved existing report {dest}')
        else:
            with src.open('rb') as source, dest.open('xb') as target:
                shutil.copyfileobj(source,target)
            assert sha(src)==sha(dest)
    refs = {str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in
            (root/revision).rglob('*') if p.is_file()}
    immutable(root,'delivery_manifest.json',dict(run_id=root.name,revision=revision,base='run',
                                                  files=refs,report=data,totals=totals))
    immutable(root,'complete.json',dict(delivery=sha(root/'delivery_manifest.json'),
                                        audit=sha(root/'audit/P5.json'),review_lock=sha(root/'review.lock.json'),
                                        freeze=sha(root/'freeze.json'),totals=totals))


def budget(root,smoke):
    if smoke is None:
        return lambda: 3*GIB
    total = read(smoke/'audit/capacity.json')['projected_bytes']
    last = [0.,total]
    def remaining():
        if time.monotonic()-last[0]>60:
            used = int(subprocess.check_output(['du','-sk',str(root)]).split()[0])*1024
            last[:] = [time.monotonic(),max(4*GIB,total-used)]
        return last[1]
    return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','formal'])
    parser.add_argument('run_id')
    parser.add_argument('--smoke')
    parser.add_argument('--repair-of')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    is_smoke = args.mode=='smoke'
    if args.repair_of and not re.fullmatch(r'execution_plan8_\d{8}_\d{2}',args.repair_of):
        parser.error('invalid repair parent')
    suffix = '_smoke' if is_smoke else ''
    if not re.fullmatch(r'execution_plan8_\d{8}_\d{2}'+suffix,args.run_id):
        parser.error('invalid plan8 run id')
    if not args.resume and args.run_id.split('_')[2]!=datetime.now().strftime('%Y%m%d'):
        parser.error('use launch date')
    if is_smoke==bool(args.smoke) or (args.smoke and not re.fullmatch(r'execution_plan8_\d{8}_\d{2}_smoke',args.smoke)):
        parser.error('formal runs require explicit smoke id')
    if Path.cwd()!=SERVER or sys.executable!=PYTHON or not __debug__:
        parser.error('run from the project root with the selected Python interpreter and assertions enabled')
    root = RUNS/args.run_id
    smoke = RUNS/args.smoke if args.smoke else None
    threads()
    parent = smoke_proof(smoke) if smoke else None
    if not args.resume:
        sample = resources(RUNS)
        if sample['plan6'].get('unknown') or sample['disk']-sample['plan6']['disk']<11*GIB:
            raise RuntimeError('insufficient space or unverified schedule for preregistration')
        setup(root,is_smoke,parent,args.repair_of)
    (root/'scheduling').mkdir(exist_ok=True)
    with (root/'scheduling'/f'controller_{time.time_ns()}.log').open('x') as log:
        if not sys.stdout.isatty():
            os.dup2(log.fileno(),1)
            os.dup2(log.fileno(),2)
    with (root/'scheduling/controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if read(root/'manifest.json')['smoke_parent']!=parent:
            raise ValueError('smoke parent changed')
        write(root/'scheduling'/f'controller_{time.time_ns()}.json',
              dict(pid=os.getpid(),host=socket.gethostname(),args=sys.argv,version=1,started_ns=time.time_ns()))
        projected = budget(root,smoke)
        p0(root)
        fit_all(root,projected)
        if is_smoke:
            counts = run_split(root,FIT,projected)
            names,_ = daily_checks(root,FIT)
            immutable(root,'audit/capacity.json',projection(root))
            immutable(root,'complete.json',dict(smoke=True,freeze=sha(root/'freeze.json'),
                partitions=anchors(root,names),counts=counts,projection_sha256=sha(root/'audit/capacity.json')))
            smoke_proof(root)
        else:
            if not (root/'review.lock.json').exists():
                run_split(root,VALIDATION,projected)
            run_split(root,REVIEW,projected)
            deliver(root)
        print('verified',root.name,sha(root/'complete.json'),flush=True)


if __name__=='__main__':
    main()

