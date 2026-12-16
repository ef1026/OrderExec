"""Server-side fold scheduler. All shared populations reside in private tmpfs directories."""
import os
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'POLARS_MAX_THREADS','ARROW_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1')

import argparse
import fcntl
import json
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from .registry import calendar, FOLDS, SYMBOLS, digest, sha
from ...common.partitions import publish, verify, write
from ...common.plan8_registry import read

BASE = Path('development/predict')
MODULE = 'development.execution.experiments.plan9.forecast'
PRIOR = BASE/'runs/predict_plan6_20261212_02/scopes/core162_01/selection.json'
GIB = 2**30


def source_files():
    files = [Path('plan/plan9.md'), Path('plan/plan9_run.md'), Path(__file__).relative_to(Path.cwd())]
    files += [Path('development/execution')/s for s in
              ('experiments/plan9/registry.py','common/partitions.py','common/plan8_registry.py')]
    for path in (BASE/'common',BASE/'method'):
        files.extend(path.rglob('*.py'))
    files.append(BASE/'run_plan9.py')
    return sorted(set(files))


def check(root, smoke):
    from development.predict.run_plan9 import tasks
    cal = calendar()
    if digest(cal)!='f076b667eea4e4266ffbe58493077bc0d5d6fb659e15b6ee3fc4c36c78f07eb2':
        raise ValueError('unexpected data or split fingerprint')
    sources = {str(p):sha(p) for p in source_files()}
    refs = {str(p):sha(p) for p in (PRIOR,Path('development/report/stage6_delivery_01/results/model_parameters.jsonl'))}
    if list(refs.values())!=['322f1266da6ed2a10f0952a24514deff0c1bbec1ef9769e062cdb0751f83ce4a',
                             'd1fe0bd02e80ce7672d6c2bd6919b8034dab93640d2e2846f3ac3eb5b7b4f82e']:
        raise ValueError('Plan6 reference changed')
    jobs = [t for fold in FOLDS for sym in SYMBOLS for t in tasks(sym,fold)]
    if len({(j['symbol'],j['fold'],j['source']) for j in jobs})!=len(jobs) or len(jobs)!=256:
        raise ValueError('prediction matrix')
    manifest = dict(cal,run_id=root.name,smoke=smoke,sources=sources,references=refs,tasks=jobs,
                    python=sys.executable,storage='memory',p5='mean of seed MSE, candidate order for ties')
    if (root/'manifest.json').exists():
        if read(root/'manifest.json')!=manifest or any(sha(root/'source'/p)!=s for p,s in sources.items()):
            raise ValueError('frozen prediction contract changed')
    else:
        for p in sources:
            target = root/'source'/p
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,target)
        write(root/'manifest.json',manifest)
    return manifest


def run_worker(root, job, shared, device, rel):
    import torch
    from development.predict.run_plan9 import train
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    ctx = read(shared/'prepared.json')
    tr,va = ([x['day'] for x in ctx[k]['days']] for k in ('train','valid'))
    def fit(folder):
        result = train(job,tr,va,folder,device=device,smoke=ctx['smoke'],shared=shared)
        import numpy as np
        if result['information_cutoff_ns']>=int(np.datetime64(read(root/'manifest.json')['folds'][
                job['symbol']][job['fold']]['information_before'],'ns').astype(np.int64)):
            raise ValueError('information cutoff overlaps forecast')
        return dict(task=job,elapsed_s=time.monotonic()-started,peak_rss_kib=resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss,gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
            mse=result['mse_ticks'],validation=result['validation_keys'])
    publish(root,rel,dict(task=job,manifest=sha(root/'manifest.json'),population=sha(shared/'prepared.json')),fit)


def dispatch(root,job,shared,gpu,slot,rel):
    log = root/'logs'/f'{rel.replace("/","_")}_{time.time_ns()}.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu))
    # A parallel floating-point reduction can change early stopping for constant leaves.
    env['OMP_THREAD_LIMIT'] = '1' if job['family']=='lightgbm' else '4'
    cores = sorted(os.sched_getaffinity(0))[-96:]
    start = 4*slot
    if start+4>len(cores):
        raise RuntimeError('insufficient CPU affinity')
    cmd = ['taskset','-c',','.join(map(str,cores[start:start+4])),sys.executable,'-B','-m',MODULE,root.name,
           '--worker',json.dumps(job),str(shared),'cpu' if gpu is None else 'cuda',rel]
    with log.open('x') as f:
        r = subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f'{log}: {log.read_text()[-1800:]}')
    receipt = verify(root,rel)
    print('committed',rel,'seconds',round(receipt['result']['elapsed_s'],2),flush=True)
    return read(root/rel/'fit.json')


def preflight():
    stats = {s[0].rstrip(':'):int(s[1])*1024 for s in (l.split() for l in Path('/proc/meminfo').read_text().splitlines())}
    if stats['MemAvailable']<stats['MemTotal']*.20+8*GIB or shutil.disk_usage('.').free<12*GIB:
        raise RuntimeError('insufficient host reserves')
    if shutil.disk_usage('/dev/shm').free<4*GIB:
        raise RuntimeError('insufficient tmpfs')
    return stats


def smoke(root,manifest):
    from development.predict.run_plan9 import prepare,tasks
    results = {}
    for sym in SYMBOLS:
        split = manifest['folds'][sym]['F1']
        preflight()
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix=f'{root.name}_') as temp:
            shared = Path(temp)
            info = prepare(sym,split['train'][-2:],split['valid'][:1],shared,smoke=True)
            print('prepared',sym,info,flush=True)
            jobs = tasks(sym,'F1')
            refs = {}
            for j in jobs:
                if j['seed'] in (None,0):
                    gpu = 2 if j['family'] in ('transformer','lstm','gru','mlp') else None
                    refs[j['source']] = dispatch(root,j,shared,gpu,0,f"reference/{sym}/{j['source']}")
            def lane(idx, gpu, group):
                for j in group:
                    preflight()
                    s = j['source']
                    out = dispatch(root,j,shared,gpu,idx,f'models/{sym}/F1/{s}')
                    if s in refs:
                        for h,m in out['members'].items():
                            old = refs[s]['members'][h]
                            if any(m[k]!=old[k] for k in ('state_sha256','validation_sha256','selection')):
                                raise ValueError(f'serial-parallel mismatch {sym} {s} {h}')
            cpu = [j for j in jobs if j['family'] in ('ridge','lightgbm','xgboost')]
            gpu = [j for j in jobs if j not in cpu]
            with ThreadPoolExecutor(8) as pool:
                pending = [pool.submit(lane,i,None,cpu[i::4]) for i in range(4)]
                pending += [pool.submit(lane,4+i,(2,6)[i%2],gpu[i::4]) for i in range(4)]
                for item in as_completed(pending):
                    item.result()
            results[sym] = dict(prepared=info,parallel=len(jobs),serial=len(refs))
    write(root/'fit_smoke.json',results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--worker',nargs=4)
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    if not re.fullmatch(r'predict_plan9_\d{8}_\d{2}(_smoke)?',a.run_id) or Path.cwd()!=Path(__file__).resolve().parents[4]:
        raise ValueError('project root or run id')
    root=BASE/'runs'/a.run_id
    if a.worker:
        job,shared,device,rel=a.worker
        return run_worker(root,json.loads(job),Path(shared),device,rel)
    root.mkdir(exist_ok=a.resume)
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=check(root,a.run_id.endswith('_smoke'))
        if manifest['smoke']:
            smoke(root,manifest)
        else:
            raise RuntimeError('formal scheduling requires a verified smoke receipt')


if __name__=='__main__':
    main()
