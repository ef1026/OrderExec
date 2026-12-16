"""In-memory economic replay with the original predictor, algorithms and simulator."""
import os
import resource
from functools import lru_cache
from time import monotonic

import numpy as np
import evaluate as E
from ..plan9 import workers as W, signals, execution, analysis as A
from ...common import replay as legacy
from ...common.forecasts import parents
from .contract import OLD,PRED,require,read,sha,digest,verify,specs


def init(gate):
    global reader
    reader=gate
    W.init(None)


def prepare(sym,day,receipt):
    start=monotonic()
    rel=f'parents/{sym}/{day}'
    require(sha(OLD/rel/'complete.json')==receipt,rel)
    meta=verify(OLD,rel)
    pred=W.model(PRED,sym,'EVAL')
    require(pred.identity==meta['inputs']['forecast'],rel)
    with reader:
        public,cases=parents(sym,day)
    require(public==read(OLD/rel/'parents.json') and
            len(cases)==len({p['parent_id'] for p in public['parents']})==meta['result']['parents'],rel)
    for p,(pid,o,w,_) in zip(public['parents'],cases,strict=True):
        require((pid,o.symbol,o.side,o.quantity,o.start,o.deadline)==
                tuple(p[k] for k in ('parent_id','symbol','side','quantity','start_ns','deadline_ns'))
                and p['day']==day and p['contract'] and w[0].ts==o.start, pid)
    data,audit=W.predict.predict_day(pred,day)
    require(audit==read(OLD/rel/'oof.json') and digest(audit)==meta['result']['signals'], 'prediction '+rel)
    view=signals.decision_view(data,cases)
    return cases,view,dict(key=digest(public['parents']),signals=digest(audit),seconds=monotonic()-start)


@lru_cache(maxsize=1800)
def artifact(fid):
    return W.artifact(OLD,fid)


def simulate(cases,view,rows,check=False):
    cost=np.empty((len(rows),2,len(cases)),np.float64)
    left=np.empty(cost.shape,np.int32)
    providers={}
    for j,s in enumerate(rows):
        key=s['source']
        if key not in providers:
            providers[key]=legacy.Timed(signals.provider(s['symbol'],key,[view]))
        a=artifact(s['fit_id']) if s['fit_id'] else None
        algo=execution.algo_for(s,providers[key],a)
        for k,fill in enumerate(A.FILLS):
            sim=E.Sim(fill=fill)
            for i,case in enumerate(cases):
                pid,o,w,after=case
                fills,children=E.simulate(o,w,algo,sim)
                m=E.measure(o,E.INSTRUMENTS[o.symbol],w,after,fills,children)
                cost[j,k,i]=m['is_bps']
                left[j,k,i]=o.quantity-m['filled']
                if check:
                    ref=legacy.replay_case(algo,case,s['method_id'],fill)[0]
                    require((cost[j,k,i],left[j,k,i])==(ref['is_bps'],ref['unfilled']),pid)
        if not A.route(s):
            require(np.array_equal(cost[j,0],cost[j,1]) and np.array_equal(left[j,0],left[j,1]),s['strategy_id'])
    require(np.isfinite(cost).all() and left.min()>=0 and left.max()<=cases[0][1].quantity,'economic bounds')
    return cost,left


def usage():
    return dict(pid=os.getpid(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def day_job(sym,day,receipt,pool):
    cases,view,info=prepare(sym,day,receipt)
    rows=specs(pool)
    start=monotonic()
    x,u=simulate(cases,view,rows)
    info.update(usage(),replay_seconds=monotonic()-start,orders=x.size,ids=digest([s['strategy_id'] for s in rows]))
    return x,u,info
