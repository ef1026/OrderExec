"""Fit and replay existing execution algorithms and the Plan9 PPO policies."""
from collections import Counter
import json
from time import perf_counter
from ...common import ppo9
from ...common.partitions import write
from ...common.plan8_registry import build_algo, module, digest,read
from ...common.replay import Timed, instrument, replay_case, encode
from .signals import provider
from .storage import FILLS, fields, store


def fit(spec,folder,cases,p,baseline=None,shared=None,smoke=False,writer=None):
    method = spec['method_id']
    if spec['source']!=p.source or (p.zero and not p.blind):
        raise ValueError('unmatched signal source')
    is_ppo = method.startswith('PPO-')
    epochs = 1 if smoke else 10
    api = ppo9 if is_ppo else module(spec['method'],'fit')
    cfg = dict(spec)
    if is_ppo:
        i = int(method[-2:])
        matched=spec['variant']=='matched'
        cfg.update(epochs=epochs,training=ppo9.contract(i,spec['symbol'],matched))
    write(folder/'parameters.json',cfg)
    write(folder/'sample_manifest.json',dict(parent_sha256=digest([c[0] for c in cases]),count=len(cases),
                                               fill='queue',source=p.source,window=spec['window']))
    if is_ppo:
        api.fit(i,cases,p,folder,spec['policy_seed'],epochs,matched=matched,baseline=baseline,writer=writer,
                retain_samples=False)
    else:
        api.fit(shared,p,folder)
    api.load(folder)
    for name in ('training','preprocessing','reload'):
        read(folder/f'{name}.json')
    return dict(fit_id=spec['fit_id'],parents=len(cases),weight_check='reloaded')


def load(folder,spec):
    cfg=read(folder/'parameters.json')
    if not all(cfg[k]==v for k,v in spec.items()):
        raise ValueError('wrong execution fit identity')
    return (ppo9 if spec['method_id'].startswith('PPO-') else module(spec['method'],'fit')).load(folder)


def algo_for(spec,p,artifact):
    if spec['method_id'].startswith('PPO-'):
        algo=ppo9.build(p,artifact,trace=True)
    else:
        algo=build_algo(spec,p,artifact,trace=True)
    return instrument(algo,p,spec['method_id'] in ('E7','PPO-08'))


def special(method,o,diag,detail):
    slots = detail['windows']
    children = detail['children']
    fills = detail['fills']
    routed = method in ('E7','PPO-08','PPO-12')
    wait = longest = streak = attempted = got = blocked = 0
    for i,r in enumerate(slots):
        if not r['remaining']:
            continue
        delay = r['ts']
        is_wait = r.get('route')=='WAIT' if routed else r['target']<=r['filled']
        wait+=int(is_wait)
        streak = streak+1 if is_wait else 0
        longest=max(longest,streak)
        if routed and r['target']>r['filled']:
            blocked+=int(any(c['sent']<delay<c['end'] for c in children))
        if method=='PPO-02' and r.get('q')==1:
            attempted+=1
            end=slots[i+1]['ts'] if i+1<len(slots) else o.deadline
            got+=int(any(c['filled'] and delay<=c['sent']<end and c['reason']!='deadline_sweep'
                         for c in children))
    goals={r['goal_end']:r['goal'] for r in slots if 'goal_end' in r}
    delta=(2 if o.symbol=='IM' else 6)*10**9
    reached=sum(sum(f[1] for f in fills if f[0]<=o.deadline-(16-k)*delta)>=q for k,q in goals.items())
    positive=[r['q'] for r in slots if r.get('q',0)>0 and 'trade_probability' in r]
    diag.update(wait=wait,blocked=blocked,switches=sum(int(r.get('switched',0)) for r in slots),
                duplicate_targets=sum(r.get('duplicate_targets',0) for r in slots),
                trade_probability_sum=sum(r.get('trade_probability',0.) for r in slots),
                positive_actions=len(positive),positive_qty=sum(positive),max_wait_streak=longest,
                attempts=attempted,attempt_fills=got,goals=len(goals),goals_reached=reached,
                **dict(zip(('route_TAKE','route_MAKE','route_WAIT'),diag['routes'])))
    if method in ('PPO-03','PPO-04'):
        diag['optimized']=sum(('trade_probability' if method=='PPO-03' else 'parameters') in r for r in slots)


def replay(folder,public,cases,view,specs,artifact):
    started = perf_counter()
    keys=[p['parent_id'] for p in public]
    if not keys or keys!=[c[0] for c in cases] or len(set(keys))!=len(keys):
        raise ValueError('missing or duplicate parent before replay')
    traces,rows=[],[]
    providers = {}
    timing=Counter()
    for s in specs:
        source,zero=s['source'],s['signal_mode']=='zero'
        if (source,zero) not in providers:
            providers[source,zero]=Timed(provider(s['symbol'],source,[view],zero))
        p=providers[source,zero]
        algo=algo_for(s,p,artifact(s) if s['fit_id'] else None)
        pair=[]
        for fill in FILLS:
            sampled=set()
            outcomes=[]
            for case in cases:
                pid,o,_,_=case
                row,diag,example=replay_case(algo,case,s['method_id'],fill,trace=True)
                special(s['method_id'],o,diag,example)
                outcomes.append(fields(row,diag))
                for k in ('read_ns','decision_ns','solve_ns'):
                    timing[k]+=sum(diag[k])
                    timing[k+'_count']+=len(diag[k])
                if o.side not in sampled:
                    sampled.add(o.side)
                    traces.append(json.dumps(dict(strategy_id=s['strategy_id'],parent_id=pid,fill=fill,**example),
                                             default=encode,allow_nan=False,separators=(',',':')))
            pair.append(outcomes)
        rows.append(pair)
    result=store(folder,public,specs,rows,traces)
    return dict(result,timing=timing,elapsed_s=perf_counter()-started)

