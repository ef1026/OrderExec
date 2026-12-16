"""Plan9 execution contracts. Prediction and execution runs are isolated and pinned."""
import importlib.metadata
from pathlib import Path
import sys
import socket
import shutil
from datetime import datetime
from .registry import calendar,registry,SYMBOLS,FOLDS,WINDOWS,PPO,METHODS,sha,digest
from ...common.plan8_registry import read, SETTINGS, BASE
from ...common.partitions import write, verify

RUNS=BASE/'runs'
PREDICT=Path('development/predict/runs')


def files():
    fileset = {Path(x) for x in ('plan/plan9.md','plan/plan9_run.md','plan/plan8.md','evaluate.py','algos.py')}
    fileset.update((BASE/'signals.py',BASE/'experiment.py',BASE/'experiments/plan8/analysis.py'))
    for folder in ('common','tests','experiments/plan9',*METHODS,*PPO):
        fileset.update(p for p in (BASE/folder).rglob('*')
                       if p.suffix in ('.py','.json','.md') and p.is_file() and not p.is_symlink())
    return {str(p):sha(p) for p in sorted(fileset)}


def prediction_ref(pr,c):
    lock=read(pr/'freeze.json')
    manifest=read(pr/'manifest.json')
    if (manifest['smoke'] or lock['manifest']!=sha(pr/'manifest.json') or
            manifest['run_id']!=pr.name or any(manifest[k]!=v for k,v in c.items())):
        raise ValueError('incorrect or unfrozen prediction history')
    for f,h in manifest['sources'].items():
        if sha(pr/'source'/f)!=h or (f.startswith('development/predict/') and sha(Path(f))!=h):
            raise ValueError(f'predictor code changed: {f}')
    folds={}
    total=0
    for sym in SYMBOLS:
        folds[sym]={}
        for f in FOLDS:
            d=c['folds'][sym][f]
            key=f'selections/{sym}/{f}'
            if sha(pr/key/'complete.json')!=lock['folds'][f'{sym}/{f}']:
                raise ValueError('selection hash changed')
            verify(pr,key)
            selection=read(pr/key/'selection.json')
            if (selection['train_days']!=d['train'] or selection['valid_days']!=d['valid']
                    or selection['smoke'] or selection['symbol']!=sym or selection['fold']!=f):
                raise ValueError('wrong fold or training dates')
            models={}
            for t in manifest['tasks']:
                if t['symbol']!=sym or t['fold']!=f:
                    continue
                name=t['source']
                path=f'models/{sym}/{f}/{name}'
                record=verify(pr,path)
                if (record['inputs']['manifest']!=lock['manifest'] or record['result']['task']!=t or
                        sha(pr/path/'fit.json')!=selection['model_sha256'][name]):
                    raise ValueError('unexpected fit receipt')
                models[name]=dict(mse_ticks=record['result']['mse'],sha256=sha(pr/path/'complete.json'))
                total+=1
            folds[sym][f]=dict(models=models,selection=selection,output=d['output'],train_end=d['train'][-1],
                              validation_end=d['valid'][-1],information_cutoff_ns=selection['information_cutoff_ns'],
                              tolerance_ns=selection['tolerance_ns'])
    if total!=256 or total!=lock['tasks']:
        raise ValueError('missing base forecasters')
    return dict(run_id=pr.name,manifest_sha256=lock['manifest'],folds=folds,freeze=sha(pr/'freeze.json'))


def persistent(path,value):
    if path.exists():
        if read(path)!=value:
            raise ValueError(f'contract changed: {path}')
    else:
        write(path,value)


def setup(root,pr,smoke,batch,rolling=False):
    import evaluate as E
    from ...common import ppo9
    c=calendar()
    if rolling:
        upstream=read(pr/'manifest.json')
        if (upstream['smoke'] or upstream['run_id']!=pr.name or any(upstream[k]!=v for k,v in c.items())
                or len(upstream['tasks'])!=256):
            raise ValueError('wrong rolling forecast source')
        refs=dict(run_id=pr.name,manifest_sha256=sha(pr/'manifest.json'),selection='per-fold')
    else:
        refs=prediction_ref(pr,c)
    if (root/'references/preparation.json').exists():
        refs['preparation']=sha(root/'references/preparation.json')
    sources=files()
    config=dict(retention='summary',horizons={'IM':[1,2,4,8,16,32],'ETF':[3,6,12,24,48,96]},execution=SETTINGS,
                baseline='E0',windows=WINDOWS,fit_fill='queue',replay_fills=['queue','cross'],
                batch=batch,epochs=10,ppo={},bootstrap=dict(seed=0,reps=2000,unit='day'),
                instruments={s:{k:getattr(E.INSTRUMENTS[s],k) for k in
                ('quantity','lot','max_child','tick','fee_bps','multiplier')} for s in SYMBOLS})
    for sym in SYMBOLS:
        config['ppo'][sym]={str(i):ppo9.contract(i,sym) for i in range(13)
                            if i not in ((6,7) if sym=='IM' else (2,))}
        config['ppo'][sym]['matched']=ppo9.contract(0,sym,True)
    proof=read(smoke/'complete.json')
    trial=read(smoke/'manifest.json')
    if (not trial['smoke'] or not proof.get('economic') or proof.get('fits')!=116 or
            trial['sources']!=sources or any(proof[k]!=sha(smoke/f'{k}.json')
            for k in ('freeze','manifest','registry'))):
        raise ValueError('invalid smoke')
    for k,f in read(smoke/'registry.json')['fits'].items():
        receipt=verify(smoke,f['folder'])
        if receipt['result']['fit_id']!=k:
            raise ValueError('invalid probe model')
    for sym in SYMBOLS:
        trials=proof['results'][sym]
        if (set(trials)!={'32','64','128'} or len({x['rows'] for x in trials.values()})!=1
                or not all(0<x['compact_bytes']<x['bytes'] for x in trials.values())):
            raise ValueError(f'incomplete smoke: {sym}')
    env=dict(executable=sys.executable,python=sys.version,threads=1,versions={name:importlib.metadata.version(name)
             for name in ('numpy','torch','polars','pyarrow','scikit-learn','pandas','matplotlib','joblib')})
    contract=digest([c,refs,sources,config,env])
    r=registry(contract,batch)
    if (root/'manifest.json').exists():
        manifest=read(root/'manifest.json')
        if (manifest['contract']!=contract or manifest['run_id']!=root.name or
                manifest['smoke_run']!=smoke.name or manifest['smoke_sha256']!=sha(smoke/'complete.json')):
            raise ValueError('changed execution inputs')
    else:
        manifest=dict(c,contract=contract,sources=sources,retention='summary',config_sha256=digest(config),registry_sha256=digest(r),
                      run_id=root.name,smoke=False,smoke_run=smoke.name,smoke_sha256=sha(smoke/'complete.json'),
                      machine=socket.gethostname(),time=datetime.now().astimezone().isoformat(),
                      predict=pr.name,command=sys.argv)
        for k in sources:
            target=root/'source'/k
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(k,target)
        write(root/'manifest.json',manifest)
    if any(sha(root/'source'/p)!=h for p,h in sources.items()):
        raise ValueError('source snapshot corrupt')
    for name,value in [('registry',r),('config_snapshot',config),('environment',env),('references/forecast_contract' if rolling else 'references/predict',refs)]:
        persistent(root/f'{name}.json',value)
    return manifest,r


def batch_groups(specs):
    groups={}
    for s in specs:
        groups.setdefault(s['batch'],[]).append(s)
    for batch,group in groups.items():
        if any((s['source']=='oracle')!=batch.startswith('oracle_') for s in group):
            raise ValueError('mixed information regimes')
    return groups

