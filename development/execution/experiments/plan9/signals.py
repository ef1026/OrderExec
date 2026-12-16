"""Convert a single day's all-ready forecasts to decision-time views, without looking ahead."""
import numpy as np
from pathlib import Path
from development.predict import run_plan9 as predict
from development.predict.common.market import read_day, NS
from development.execution.common.plan8_registry import read, sha, digest
from development.execution.common.forecasts import Provider, parents
from development.execution.common.partitions import publish, verify
from .registry import SOURCES


def freeze(root,sym,fold):
    models = {}
    for t in predict.tasks(sym,fold):
        key = t['source']
        rel = f'models/{sym}/{fold}/{key}'
        meta = verify(root,rel)
        if meta['inputs']['manifest']!=sha(root/'manifest.json') or meta['result']['task']!=t:
            raise ValueError('candidate provenance mismatch')
        models[key] = root/rel
    deps = {str(p.relative_to(root)):sha(p/'complete.json') for p in models.values()}
    path = f'selections/{sym}/{fold}'
    def produce(folder):
        record = predict.freeze(sym,fold,models,folder)
        return {k:record[k] for k in ('p5','p6','valid','information_cutoff_ns','tolerance_ns')}
    return publish(root,path,dict(upstream=deps),produce)


def load(root,sym,fold,device='cpu'):
    rel = f'selections/{sym}/{fold}'
    verify(root,rel)
    paths = {t['source']:root/'models'/sym/fold/t['source'] for t in predict.tasks(sym,fold)}
    return predict.load(paths,root/rel,device)


def decision_view(data,cases):
    """All policies use one readiness mask. No future-label-validity restriction."""
    ts = np.array(sorted({t.ts for _,_,w,_ in cases for t in w}),dtype=np.int64)
    idx = np.searchsorted(data['ts'],ts)
    if not np.array_equal(data['ts'][idx],ts):
        raise ValueError('forecast grid missing execution timestamps')
    raw = data['raw']
    ready = raw[idx]
    pos = (np.cumsum(raw)[idx]-1)[ready]
    if set(data['ticks'])!=set(SOURCES[:-1]) or not np.array_equal(data['raw_reason']==0,raw):
        raise ValueError('inconsistent membership or readiness')
    result = dict(ts=ts,raw=ready,raw_reason=data['raw_reason'][idx])
    for source,x in data['ticks'].items():
        if x.shape!=(int(raw.sum()),6) or not np.isfinite(x).all():
            raise ValueError('missing ready signals')
        result[source] = x[pos]
    return result


def oracle_view(sym,day,ts,ready,tolerance):
    """Only for separate diagnostic processes, with the same fold-local tolerance."""
    from development.predict.common.labels import forward_labels
    sessions,_ = read_day(Path('data')/sym/f'{day}.parquet',sym)
    all_ts = np.concatenate([s.ts for s in sessions])
    ix = np.searchsorted(all_ts,ts)
    np.testing.assert_array_equal(all_ts[ix],ts)
    labels = [forward_labels(s,tolerance,int(np.datetime64(day,'ns').astype(np.int64))+86400*NS-1)
              for s in sessions]
    out = dict(ts=ts,raw=ready)
    for key in ('target_ticks','valid_mask','matched_time_ns'):
        out['raw_'+key] = np.concatenate([x[key] for x in labels])[ix]
    return out


def provider(sym,source,views,zero=False):
    p = Provider(sym,source,zero=zero)
    for v in views:
        oracle = 'raw_valid_mask' in v
        if oracle!=(source=='oracle'):
            raise ValueError('privileged view mismatch')
        if oracle:
            p.extend(v)
        elif source!='none':
            a = {k:v[k] for k in ('ts','raw','raw_reason')}
            if source not in ('blind','zero'):
                a[p.key] = v[source]
            p.extend(a)
    return p


def audit_smoke(root):
    """End-to-end OOF assembly on a real training day, outside the smoke fit."""
    receipt = read(root/'fit_smoke.json')
    context = read(root/'manifest.json')
    if not context['smoke']:
        raise ValueError('probe cannot operate on formal results')
    def produce(folder):
        checks = {}
        for sym in ('IM','ETF'):
            if receipt[sym]['parallel']!=len(predict.tasks(sym,'F1')):
                raise ValueError('incomplete parallel fit')
            day = context['folds'][sym]['F1']['output'][0]
            freeze(root,sym,'F1')
            model = load(root,sym,'F1')
            data,audit = predict.predict_day(model,day)
            _,again = predict.predict_day(load(root,sym,'F1'),day)
            if audit!=again:
                raise ValueError('non-repeatable forecast')
            public,cases = parents(sym,day)
            view = decision_view(data,cases)
            privileged = oracle_view(sym,day,view['ts'],view['raw'],model.tolerance_ns)
            n = 0
            for s in (*SOURCES,'blind','zero'):
                v = privileged if s=='oracle' else view
                a,b = (provider(sym,s,[v],z) for z in (False,True))
                for _,o,w,_ in cases:
                    for t in w[::10]:
                        x,mask,_ = a.vector(t.ts,o.deadline)
                        y,m,_ = b.vector(t.ts,o.deadline)
                        if mask!=m or any(y) or any(valid and t.ts+h*NS>o.deadline
                                                    for h,valid in zip(a.h,mask)):
                            raise ValueError('deadline or zero mismatch')
                        n+=1
            checks[sym] = dict(parents=len(public['parents']),vectors=n,audit=audit,
                               selection=model.selection['p5'],scores=predict.score_day(model,day,data))
        return checks
    return publish(root,'audit/forecast',dict(fits=sha(root/'fit_smoke.json'),
                   source=sha(Path(__file__))),produce)

