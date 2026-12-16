"""Pipeline completed prediction folds into execution, without crossing time or review boundaries."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import os
from pathlib import Path
import shutil
import time

from . import artifacts, workers
from .registry import FOLDS,WINDOWS,SYMBOLS,SPLITS,sha
from .artifacts import persistent
from .signals import freeze
from ...common.plan8_registry import read
from ...common.partitions import verify,publish
from development.predict.common.plan9_data import fingerprint

FIT=SPLITS[0]
TRAIN=FOLDS[:-1]


def dependencies(manifest,symbol,window):
    days=manifest['dates'][FIT][symbol][-WINDOWS[window]:]
    required=set(days)
    folds={f for f in TRAIN if required.intersection(manifest['folds'][symbol][f]['output'])}
    combined=sorted(d for f in folds for d in manifest['folds'][symbol][f]['output'])
    if not days or days!=combined or len(days)!=WINDOWS[window]:
        raise ValueError('window does not match exact OOF suffix')
    return folds


def accept(root,pr,manifest,sym,fold):
    if fold not in TRAIN:
        raise ValueError('training accepts OOF folds only')
    rel=f'selections/{sym}/{fold}'
    receipt=pr/rel/'complete.json'
    if not receipt.exists():
        tasks=[t for t in read(pr/'manifest.json')['tasks'] if t['symbol']==sym and t['fold']==fold]
        paths=[pr/f"models/{sym}/{fold}"/t['source']/'complete.json' for t in tasks]
        if (len(paths)!=(19 if sym=='IM' else 13) or
                any(not p.exists() or time.time()-p.stat().st_mtime<30 for p in paths)):
            return None
        # A complete instrument need not wait for the opposite instrument.
        try:
            freeze(pr,sym,fold)
        except BlockingIOError:
            return None
    proof=verify(pr,rel)
    sel=read(pr/rel/'selection.json')
    d=manifest['folds'][sym][fold]
    if (sel['smoke'] or sel['symbol']!=sym or sel['fold']!=fold or
            sel['train_days']!=d['train'] or sel['valid_days']!=d['valid']
            or set(d['output'])-set(manifest['dates'][FIT][sym]) or
            len(sel['model_sha256'])!=(19 if sym=='IM' else 13)):
        raise ValueError('unexpected OOF selection')
    upstream=sha(pr/'manifest.json')
    for name,h in sel['model_sha256'].items():
        path=f'models/{sym}/{fold}/{name}'
        if (verify(pr,path)['inputs']['manifest']!=upstream or sha(pr/path/'fit.json')!=h
                or sha(pr/path/'complete.json')!=proof['inputs']['upstream'][path]):
            raise ValueError('unverified model in OOF block')
    item=dict(output=d['output'],tolerance_ns=sel['tolerance_ns'],receipt=sha(receipt),
              forecast=fingerprint({k:v for k,v in sel.items() if k!='freeze_time'}))
    persistent(root/'references/accepted'/sym/(fold+'.json'),item)
    return item


def stage_root(root):
    ref=root/'references/preparation.json'
    if not ref.exists():
        return root
    info=read(ref)
    path=artifacts.RUNS/info['run']
    if (path.parent!=artifacts.RUNS or path.is_symlink() or
            any(sha(path/k/'complete.json')!=info[k] for k in ('early','market'))):
        raise ValueError('changed staging run')
    return path


def staging(root,pr,fold):
    root=stage_root(root)
    stage=root/('early' if fold in ('F1','F2') else 'market')
    if not (stage/'manifest.json').is_file():
        return None
    manifest=read(stage/'manifest.json')
    if (manifest['upstream']!=sha(pr/'manifest.json') or manifest['predict']!=pr.name
            or manifest['run_id']!=root.name):
        raise ValueError('wrong staged prediction run')
    # These inputs were generated with the previously verified preparation code.
    previous=artifacts.RUNS/'execution_plan9_20261213_05_smoke'
    if manifest['sources']!=read(previous/'manifest.json')['sources']:
        raise ValueError('unknown preparation source')
    for key,h in manifest['sources'].items():
        if (key.startswith('development/execution/experiments/plan9/') and
                Path(key).name in ('dispatch.py','workers.py','artifacts.py','run.py','parallel_probe.py','README.md')):
            continue
        if key.endswith('.py') and '/tests/' not in key and sha(Path(key))!=h:
            raise ValueError(f'changed input dependency: {key}')
    ram=Path(manifest['ram'])
    if not ram.exists():
        return None
    if (ram.resolve()!=ram or ram.parent!=Path('/dev/shm') or not ram.name.startswith(root.name+'_')
            or ram.stat().st_uid!=os.getuid() or ram.stat().st_mode & 0o077):
        raise ValueError('unsafe input location')
    if stage.name=='early':
        index=read(stage/'ready.json')
        info=read(stage/'complete.json')
        if (index['manifest']!=sha(stage/'manifest.json') or info['ready']!=sha(stage/'ready.json')):
            raise ValueError('damaged early evidence')
        return stage,ram,index['days'],info['shared']
    index=read(stage/(fold+'.json'))
    if index['manifest']!=sha(stage/'manifest.json'):
        raise ValueError('damaged market evidence')
    return stage,ram,None,index['records']


def import_partition(stage,root,rel,proof,inputs):
    def copy(folder):
        for key in proof['files']:
            dst=folder/key
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(stage/rel/key,dst)
        return proof['result']
    result=publish(root,rel,inputs,copy)
    if result['files']!=proof['files'] or result['result']!=proof['result']:
        raise ValueError('staged receipt changed')


def verify_day(root,rel,forecast,day,sym,fold,mh):
    # workers.populate pins the selected model in inputs and records the fold in result.
    proof=verify(root,rel,dict(forecast=forecast,day=day,symbol=sym,split=FIT,manifest=mh))
    expected=dict(day=day,symbol=sym,fold=fold,split=FIT)
    if any(proof['result'][k]!=v for k,v in expected.items()):
        raise ValueError('incorrect daily OOF identity')
    return proof


def prepare_fold(q,pr,manifest,sym,fold,item,room):
    root,ram=q.root,q.ram
    stage_info=staging(root,pr,fold)
    jobs=[]
    mh=sha(root/'manifest.json')
    if stage_info:
        stage,cache,early,records=stage_info
        if early and read(stage/'manifest.json')['folds'][sym+'/'+fold]!=item['receipt']:
            raise ValueError('OOF reference changed')
    for day in item['output']:
        rel=f'parents/{sym}/{day}'
        if stage_info:
            proof=verify(stage,rel)
            rec=early[sym+'/'+day] if early else proof['result']
            if sha(stage/rel/'complete.json')!=(rec['receipt'] if early else records[rel]):
                raise ValueError('wrong parent receipt')
            if early:
                if (proof['inputs']['forecast']!=item['forecast'] or proof['result']['fold']!=fold
                        or proof['inputs']['split']!=FIT or proof['inputs']['day']!=day
                        or proof['inputs']['symbol']!=sym or proof['inputs']['manifest']!=sha(stage/'manifest.json')):
                    raise ValueError('wrong signal block')
            elif proof['inputs']['market']!=manifest['data'][f'data/{sym}/{day}.parquet']:
                raise ValueError('unexpected market dependency')
            for k in (['cases','ordinary','e0'] if early else ['cases','e0']):
                src,dst=cache/sym/day/k,ram/sym/day/k
                dst.parent.mkdir(parents=True,exist_ok=True)
                if src.is_symlink() or sha(src)!=rec['files'][k]:
                    raise ValueError('incorrect transient input')
                os.link(src,dst)
            if early:
                import_partition(stage,root,rel,proof,dict(proof['inputs'],manifest=mh))
                continue
        jobs.append((root,pr,ram,FIT,sym,day,fold,stage if stage_info else None))
    q.submit('OOF_'+sym+'_'+fold,workers.populate,jobs,4,32,room)
    keys={}
    for day in item['output']:
        rel=f'parents/{sym}/{day}'
        verify_day(root,rel,item['forecast'],day,sym,fold,mh)
        keys[day]=sha(root/rel/'complete.json')
    for method in (['discrete_dp','maker_taker'] if sym=='IM' else ['maker_taker']):
        if stage_info:
            for day,h in keys.items():
                rel=f'fit/shared/{method}/{sym}/{day}'
                parent=f'parents/{sym}/{day}'
                proof=verify(stage,rel)
                if (sha(stage/rel/'complete.json')!=records[rel] or
                        sha(root/parent/'parents.json')!=sha(stage/parent/'parents.json')):
                    raise ValueError('exploration parent mismatch')
                import_partition(stage,root,rel,proof,dict(upstream={parent:h}))
        else:
            q.submit('collect',workers.collect,[(root,ram,sym,d,method) for d in keys],2,16,room)
    persistent(root/'audit/ready'/sym/(fold+'.json'),keys)
    print('OOF accepted',sym,fold,len(keys),'staged',bool(stage_info),flush=True)
    return keys


def fit_available(q,pr,reg,manifest,room,fit_window):
    """One pool prepares the next fold while another processes the first ready suffix."""
    root=q.root
    upstream=read(root/'references/forecast_contract.json')
    if (upstream['manifest_sha256']!=sha(pr/'manifest.json') or
            ('preparation' in upstream and upstream['preparation']!=sha(root/'references/preparation.json'))):
        raise ValueError('prediction manifest changed')
    if (root/'freeze.json').exists():
        if read(root/'freeze.json')['prediction']!=sha(pr/'freeze.json'):
            raise ValueError('upstream lock changed')
        return
    keys={s:{} for s in SYMBOLS}
    ready={s:set() for s in SYMBOLS}
    required={(s,w):dependencies(manifest,s,w) for w in ['D1','D6','D2','D3','D4','D5'] for s in SYMBOLS}
    pending=[(s,f) for f in reversed(TRAIN) for s in SYMBOLS]
    loading=training=None
    with ThreadPoolExecutor(2) as pool:
        while pending or loading or training or required:
            if loading and loading.done():
                days=loading.result()
                keys[ls].update(days)
                ready[ls].add(lf)
                loading=None
            if training and training.done():
                training.result()
                training=None
            if not loading:
                for sym,fold in pending[:]:
                    folder=stage_root(root)/('early' if fold in ('F1','F2') else 'market')
                    evidence='complete.json' if folder.name=='early' else fold+'.json'
                    if (folder/'manifest.json').exists() and not (folder/evidence).exists():
                        with (folder/'scheduler.lock').open('rb') as f:
                            try:
                                fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                            except BlockingIOError:
                                continue
                        if not (folder/evidence).exists():
                            raise RuntimeError(f'preparation stopped before {evidence}')
                    item=accept(root,pr,manifest,sym,fold)
                    if item is None:
                        continue
                    ls,lf=sym,fold
                    pending.remove((sym,fold))
                    print('preparing OOF',sym,fold,len(item['output']),flush=True)
                    loading=pool.submit(prepare_fold,q,pr,manifest,sym,fold,item,room)
                    break
            if not training:
                for (sym,w),needed in list(required.items()):
                    if not needed.issubset(ready[sym]):
                        continue
                    required.pop((sym,w))
                    print('training ready',sym,w,sorted(needed),flush=True)
                    training=pool.submit(fit_window,q,reg,manifest,sym,w,dict(keys[sym]),room)
                    break
            running=[f for f in (loading,training) if f]
            if running:
                wait(running,timeout=20,return_when=FIRST_COMPLETED)
            elif pending:
                time.sleep(20)
            elif required:
                raise ValueError('unreachable execution window')
    for sym in SYMBOLS:
        if sorted(keys[sym])!=manifest['dates'][FIT][sym]:
            raise ValueError('incomplete OOF coverage')
        persistent(root/'audit'/FIT/(sym+'.json'),keys[sym])
    # Evaluation cannot start until every fold and the EVAL snapshot have passed final verification.
    from .run import await_predict
    await_predict(pr)
    cal={k:manifest[k] for k in ('dates','folds','data','windows')}
    refs=artifacts.prediction_ref(pr,cal)
    locked=read(pr/'freeze.json')['folds']
    for sym in SYMBOLS:
        for fold in TRAIN:
            item=read(root/'references/accepted'/sym/(fold+'.json'))
            if locked[sym+'/'+fold]!=item['receipt']:
                raise ValueError('selection changed since early training')
    persistent(root/'references/predict.json',refs)

