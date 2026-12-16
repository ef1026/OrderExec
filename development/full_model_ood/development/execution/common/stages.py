"""Partition producers for plan8. Fit and inference never share label tables."""
from functools import lru_cache
from pathlib import Path
import resource
import time
import numpy as np

from .forecasts import inputs, load_model, ordinary, oracle, parents, Provider
from .partitions import publish, verify, write
from .plan8_registry import read, sha, digest, module, SPLITS, SYMBOLS
from .replay import replay


def receipt(root, name):
    return sha(root/name/'complete.json')


def timed(producer):
    def run(folder):
        start = time.monotonic()
        result = producer(folder)
        return dict(result,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return run


@lru_cache(maxsize=2)
def context(root):
    return read(root/'manifest.json'),read(root/'registry.json')


def commit(root,name,parents,producer,**fields):
    manifest,_ = context(root)
    deps = {n:receipt(root,n) for n in parents}
    meta = publish(root,name,dict(identity=manifest['identity'],upstream=deps,**fields),timed(producer))
    return meta['result']


def parent_day(root,sym,day):
    manifest,_ = context(root)
    path = Path('data')/sym/f'{day}.parquet'
    assert sha(path)==manifest['data'][str(path)]
    def produce(folder):
        public,cases = parents(sym,day)
        write(folder/'parents.json',public)
        return dict(rows=len(cases),skipped=len(public['skipped']),key_sha256=digest(public))
    return commit(root,f'parents/{sym}/{day}',[],produce,data=manifest['data'][str(path)])


@lru_cache(maxsize=2)
def models_for(root,sym):
    _,r = context(root)
    return {k:load_model(m) for k,m in r['predictors'].items() if m['symbol']==sym}


def get_cases(root,sym,day):
    manifest,_ = context(root)
    src = Path('data')/sym/f'{day}.parquet'
    if sha(src)!=manifest['data'][str(src)]:
        raise ValueError(f'raw data changed {src}')
    public,cases = parents(sym,day)
    if public!=read(root/f'parents/{sym}/{day}/parents.json'):
        raise ValueError('parent mismatch')
    return public,cases


def cache_day(root,sym,day,cases,audit=False):
    _,r = context(root)
    a,b = [f'cache/{kind}/{sym}/{day}' for kind in ('model','oracle')]
    @lru_cache(maxsize=1)
    def data():
        return inputs(sym,day,cases)

    def model(folder):
        raw,ix,idx = data()
        arrays,checks = ordinary(sym,raw,ix,idx,r['predictors'],models_for(root,sym),audit)
        np.savez_compressed(folder/'predictions.npz',**arrays)
        return dict(rows=len(ix),ready=int(arrays['raw'].sum()),checks=checks,
                    key_sha256=digest(idx['ts'].tolist()),unit='ticks')

    def labels(folder):
        raw,ix,idx = data()
        with np.load(root/a/'predictions.npz') as ordinary_data:
            arrays = oracle(sym,raw,ix,idx,ordinary_data['raw'])
        np.savez_compressed(folder/'labels.npz',**arrays)
        return dict(rows=len(ix),valid=arrays['raw_valid_mask'].sum(axis=0).tolist(),
                    key_sha256=digest(idx['ts'].tolist()),unit='ticks')
    result = commit(root,a,[f'parents/{sym}/{day}'],model,audit=audit)
    commit(root,b,[a],labels)
    data.cache_clear()
    return result


def cache(root,sym,day,oracle_only):
    kind,name = ('oracle','labels') if oracle_only else ('model','predictions')
    path = f'cache/{kind}/{sym}/{day}'
    meta = verify(root,path)
    with np.load(root/path/(name+'.npz')) as f:
        data = dict(f)
    assert meta['result']['key_sha256']==digest(data['ts'].tolist())
    assert len(set(data['contract']))==1 and len(data['session'])==len(data['ts'])
    return data


def fit_cache(root,sym,day):
    manifest,_ = context(root)
    assert day in manifest['dates'][SPLITS[0]][sym]
    _,cases = get_cases(root,sym,day)
    return cache_day(root,sym,day,cases,day==manifest['dates'][SPLITS[0]][sym][0])


@lru_cache(maxsize=1)
def fit_cases(root,sym):
    manifest,_ = context(root)
    return [c for day in manifest['dates'][SPLITS[0]][sym] for c in get_cases(root,sym,day)[1]]


def shared(root,sym,method):
    days = context(root)[0]['dates'][SPLITS[0]][sym]
    def produce(folder):
        cases = fit_cases(root,sym)
        write(folder/'sample_manifest.json',dict(dates=days,parents=[c[0] for c in cases]))
        return module(method,'fit').collect(cases,folder)
    return commit(root,f'fit/shared/{method}/{sym}',[f'parents/{sym}/{d}' for d in days],produce)


def fit_one(root,fit_id):
    manifest,r = context(root)
    spec = r['fits'][fit_id]
    sym,source,method = spec['symbol'],spec['source'],spec['method']
    days = manifest['dates'][SPLITS[0]][sym]
    kind = 'oracle' if source=='oracle' else 'model'
    deps = [f'cache/{kind}/{sym}/{d}' for d in days]+[f'parents/{sym}/{d}' for d in days]
    shared_name = 'maker_taker' if method=='maker_taker' else 'discrete_dp'
    sample = f'fit/shared/{shared_name}/{sym}'
    if method!='signal_rl':
        deps.append(sample)

    def produce(folder):
        p = Provider(sym,source)
        keys = []
        for day in days:
            p.extend(cache(root,sym,day,source=='oracle'))
            keys.extend(row['parent_id'] for row in read(root/f'parents/{sym}/{day}/parents.json')['parents'])
        epochs = 1 if manifest['smoke'] else 10
        write(folder/'parameters.json',dict(spec,config_sha256=sha(root/'config_snapshot.json'),
                                             epochs=epochs if method=='signal_rl' else None))
        write(folder/'sample_manifest.json',dict(dates=days,parents=keys,fill='queue',source=source))
        api = module(method,'fit')
        if method=='signal_rl':
            result = api.fit(fit_cases(root,sym),p,folder,spec['policy_seed'],epochs=epochs)
        else:
            verify(root,sample)
            result = api.fit(root/sample,p,folder)
        api.load(folder)
        for name in ('training','preprocessing','reload'):
            read(folder/f'{name}.json')
        assert result.get('parents',len(keys))==len(keys)
        return dict(rows=len(keys),fit_id=fit_id,training=result)
    return commit(root,spec['folder'],deps,produce,fit_id=fit_id)


@lru_cache(maxsize=60)
def artifact(root,fit_id):
    spec = context(root)[1]['fits'][fit_id]
    path = root/spec['folder']
    verify(root,spec['folder'])
    assert read(path/'parameters.json')['fit_id']==fit_id
    return module(spec['method'],'fit').load(path)


def partitions(root,split):
    manifest,r = context(root)
    prefix = 'smoke' if manifest['smoke'] else 'daily'
    for sym in SYMBOLS:
        for day in manifest['dates'][split][sym]:
            for batch in ('batch_0001','batch_0002'):
                specs = [s for s in r['strategies'] if s['symbol']==sym and s['batch']==batch]
                yield f'{prefix}/{split}/{sym}/{day}/{batch}',specs


def daily(root,split,sym,day):
    manifest,r = context(root)
    if split==SPLITS[0] and not manifest['smoke']:
        raise ValueError('fit cannot enter formal daily results')
    if day not in manifest['dates'][split][sym]:
        raise ValueError('out of split')
    public,cases = get_cases(root,sym,day)
    if split!=SPLITS[0]:
        cache_day(root,sym,day,cases)
    results = []
    for batch,kind in [('batch_0001','model'),('batch_0002','oracle')]:
        specs = [s for s in r['strategies'] if s['symbol']==sym and s['batch']==batch]
        assert all((s['source']=='oracle')==(kind=='oracle') for s in specs)
        ids = sorted({s['fit_id'] for s in specs if s['fit_id']})
        prefix = 'smoke' if manifest['smoke'] else 'daily'
        name = f'{prefix}/{split}/{sym}/{day}/{batch}'
        deps = [f'parents/{sym}/{day}',f'cache/{kind}/{sym}/{day}']+[r['fits'][i]['folder'] for i in ids]
        def produce(folder):
            values = cache(root,sym,day,kind=='oracle')
            assert set(values['contract'])=={p['contract'] for p in public['parents']}
            artifacts = {k:artifact(root,k) for k in ids}
            return replay(root,folder,split,sym,day,specs,artifacts,public,cases,values)
        info = commit(root,name,deps,produce,strategies=[s['strategy_id'] for s in specs],
                      fills=['queue','cross'],freeze=sha(root/'freeze.json'))
        assert info['rows']==len(cases)*2*len(specs)
        results.append(info['rows'])
    return sum(results)

