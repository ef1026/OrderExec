"""Plan8 economic replay, independent simulation for each fill convention."""
from functools import wraps
from time import perf_counter_ns
import gzip
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import evaluate as E
from development.execution.experiment import behavior_hash
from .plan8_registry import build_algo, digest
from .forecasts import Provider

FILLS = ('queue','cross')
KEY = ('symbol','contract','day','nominal_ns','start_ns','deadline_ns','side','quantity','parent_id')
VALID = ('model','oracle','zero')


def check_keys(parents, specs, rows):
    def key(row):
        return tuple(row[k] for k in KEY)
    expected = {(s['strategy_id'], fill, key(p)) for s in specs for fill in FILLS for p in parents}
    if len(expected)!=len(parents)*len(specs)*2:
        raise ValueError('duplicate registry or parent')
    seen = {}
    for r in rows:
        k = r['strategy_id'],r['fill'],key(r)
        if k in seen:
            raise ValueError(f'duplicate result {k}')
        seen[k] = r
    if expected!=seen.keys():
        raise ValueError(f'missing {len(expected-seen.keys())}, extra {len(seen.keys()-expected)}')
    for s in specs:
        if s['method_id']=='E7':
            continue
        for p in parents:
            a,b = (seen[s['strategy_id'],f,key(p)] for f in FILLS)
            assert all(a[k]==b[k] for k in ('behavior_hash','target_hash','is_bps','completed','unfilled'))
    return digest(sorted(expected))


class Timed:
    def __init__(self, provider):
        self.provider = provider
        self.blind = provider.blind
        self.source = provider.source
        self.elapsed = 0

    def get(self,*args):
        start = perf_counter_ns()
        value = self.provider.get(*args)
        self.elapsed = perf_counter_ns()-start
        return value

    def vector(self,*args):
        start = perf_counter_ns()
        value = self.provider.vector(*args)
        self.elapsed = perf_counter_ns()-start
        return value


def instrument(algo, provider, route):
    name = 'choose_route' if route else 'choose_target'
    original = getattr(algo,name)

    @wraps(original)
    def timed(*args):
        provider.elapsed = 0
        start = perf_counter_ns()
        action,detail = original(*args)
        elapsed = perf_counter_ns()-start
        detail.update(decision_ns=elapsed, read_ns=provider.elapsed)
        detail.setdefault('solve_ns',elapsed-provider.elapsed)
        return action,detail
    setattr(algo, name, timed)
    return algo


def diagnostics(logs, counts, order, method, children=()):
    optimized = changes = covered = 0
    read, decision, solve = [],[],[]
    available, zeros = [0]*6, [0]*6
    residual = 0.
    eligible = fallback = 0
    updates = []
    for i,d in enumerate(logs):
        d['remaining'] = order.quantity-d['filled']
        d['feasible'] = max(d['scheduled'],d['filled'])
        d.setdefault('action_reason',d.get('fallback') or d.get('route') or d['signal_reason'])
        d.setdefault('continuous_target',None)
        if method=='E1':
            valid = d['signal_reason'] in VALID
            d['signals'] = (0.,d['signed_signal'],0.,0.,0.,0.)
            d['mask'] = (False,valid,False,False,False,False)
            if valid:
                d['continuous_target'] = d['scheduled']+order.quantity*(d['future_cost']-d['current_cost'])/(2*d['gamma'])
        d.setdefault('mask',())
        d.setdefault('signals',())
        if method=='E7' and not d.get('route'):
            continue
        if not d['remaining']:
            continue
        eligible += 1
        if d.get('fallback') or (method!='E0' and d['signal_reason']!='forced' and not any(d['mask'])):
            fallback += 1
        if method in ('E3','E4'):
            # Attribute actual IOC fills to the originating decision, even across a slot boundary.
            end = logs[i+1]['ts'] if i+1<len(logs) else order.deadline
            qty = sum(c.filled for c in children if d['ts']<=c.sent<end and c.reason!='deadline_sweep')
            updates.append(dict(slot=d['slot'],remaining=d['remaining'],action=d['action'],
                                fallback=bool(d.get('fallback')),filled=qty,advantage=d['wait_advantage'],
                                reason=d.get('fallback'), support=d.get('support'), costs=d.get('costs'),
                                next_best_gap=d.get('next_best_gap')))
        if d.get('read_ns'):
            read.append(d['read_ns'])
        if 'decision_ns' in d:
            decision.append(d['decision_ns'])
            solve.append(d['solve_ns'])
        residual = max(residual,abs(d.get('residual') or 0.))
        for j,valid in enumerate(d['mask']):
            if valid:
                available[j] += 1
                zeros[j] += int(d['signals'][j]==0)
        if any(d['mask']) and d['remaining']>0:
            covered += 1
            if not d.get('fallback'):
                optimized += 1
                changes += int(d['target']!=d['feasible'])
    return dict(eligible=eligible,optimized=optimized,changed=changes,covered=covered,available=available,
                fallback=fallback,im_updates=updates,masked_actions=counts['masked_actions'],
                feasible_actions=counts['feasible_actions'],
                zero_values=zeros,read_ns=read,decision_ns=decision,solve_ns=solve,residual=float(residual),
                enumerated=sum(bool(x.get('enumerated')) for x in logs),
                unsupported=sum(x.get('fallback')=='unsupported' for x in logs),
                iterations=sum(x.get('iterations') or 0 for x in logs),
                actions=[counts[f'action_{i}'] for i in range(7)],
                routes=[counts['route_'+i] for i in ('TAKE','MAKE','WAIT')],
                scored=counts['scored'],out_of_range=counts['out_of_range'])


def replay_case(algo, case, method, fill, trace=False):
    _,o,w,after = case
    fills,children = E.simulate(o,w,algo,E.Sim(fill=fill))
    measures = E.measure(o,E.INSTRUMENTS[o.symbol],w,after,fills,children)
    maker = [f for f in fills if f[3]=='maker']
    markout = E.measure(o,E.INSTRUMENTS[o.symbol],w,after,maker,[])['markout5_bps'] if maker else None
    slots = algo.logs
    orders = [{k:getattr(c,k) for k in c.__slots__} for c in children]
    sends = [(c.sent,c.quantity,c.limit,c.tif,c.cancel) for c in children]
    assert all(0<c.quantity<=o.max_child and c.quantity%o.lot==0 for c in children)
    assert 0<=measures['filled']<=o.quantity and np.isfinite(measures['is_bps'])
    diag = diagnostics(slots,algo.counts,o,method,children)
    row = dict(**measures, unfilled=o.quantity-measures['filled'],maker_markout5_bps=markout,
               cancel_qty=sum(c.remaining for c in children if c.status=='CANCELED'),
               order_hash=digest(sends),fill_hash=digest(fills),behavior_hash=behavior_hash(fills,children),
               target_hash=digest([(d['ts'],d['target']) for d in slots]),
               pre_tail_remaining=o.quantity-sum(q for t,q,*_ in fills if t<algo.urgent_start(o)))
    return row,diag,dict(windows=slots,children=orders,fills=fills) if trace else None


def encode(x):
    if isinstance(x,(np.ndarray,np.generic)):
        return x.tolist()
    raise TypeError(type(x))


def write_table(path, rows):
    # Explicit types for columns that may be all-null within one batch.
    cols = {}
    floats = {'maker_markout5_bps','maker_share','avg_price','market_vwap','vs_vwap_bps',
              'markout5_bps','spread_bps','participation','finish_seconds'}
    for k in rows[0]:
        dtype = pa.float64() if k in floats else pa.list_(pa.int64()) if k in (
            'read_ns','decision_ns','solve_ns','actions','routes','available','zero_values') else None
        if k == 'im_updates':
            # Position in each support/cost vector is the attempted lot count.
            dtype = pa.list_(pa.struct(dict(slot=pa.int8(), remaining=pa.int8(), action=pa.int8(),
                       filled=pa.int8(), fallback=pa.bool_(), advantage=pa.float64(), reason=pa.string(),
                       support=pa.list_(pa.int32()), costs=pa.list_(pa.float64()), next_best_gap=pa.float64())))
        cols[k] = pa.array([x[k] for x in rows],type=dtype)
    table = pa.table(cols)
    pq.write_table(table,path,compression='zstd',compression_level=4)
    assert pq.ParquetFile(path).metadata.num_rows==len(rows)
    return {f.name:str(f.type) for f in table.schema}


def e0_coverage(sym, cases, providers):
    # Reconstruct identical reference slots independently in each information domain.
    base = build_algo(dict(symbol=sym,method_id='E0'))
    slots = []
    for _,order,w,_ in cases:
        E.simulate(order,w,base,E.Sim(fill='queue'))
        slots.extend((d['ts'],order.deadline) for d in base.logs if d['filled']<order.quantity)
    results = []
    for (source,legacy,mode),p in providers.items():
        if mode!='normal' or source=='none':
            continue
        valid,zeros = [0]*6,[0]*6
        for ts,deadline in slots:
            values,mask,_ = p.vector(ts,deadline)
            for i,ok in enumerate(mask):
                if ok:
                    valid[i] += 1
                    zeros[i] += int(values[i]==0)
        for i,h in enumerate(p.h):
            results.append(dict(symbol=sym,source=source,historical=legacy,horizon_seconds=h,
                                eligible=len(slots),valid=valid[i],zeros=zeros[i]))
    return results


def replay(root, folder, split, sym, day, specs, artifacts, public, cases, cache):
    from .history import compare
    providers,rows,diagnostic = {},[],[]
    examples = 0
    with gzip.open(folder/'traces.jsonl.gz','wt',compresslevel=3) as stream:
        for s in specs:
            source = s['source']
            key = source,s['historical'],s['signal_mode']
            if key not in providers:
                p = Provider(sym,source,s['historical'],s['signal_mode']=='zero')
                if source!='none':
                    p.extend(cache)
                providers[key] = p
            prov = Timed(providers[key])
            algo = instrument(build_algo(s,prov,artifacts.get(s['fit_id'])),prov,s['method_id']=='E7')
            for fill in FILLS:
                sampled = set()
                for parent,case in zip(public['parents'],cases,strict=True):
                    assert parent['parent_id']==case[0]
                    keys = dict(run_id=root.name,split=split,strategy_id=s['strategy_id'],fill=fill,**parent)
                    sample = parent['side'] not in sampled
                    row,diag,detail = replay_case(algo,case,s['method_id'],fill,sample)
                    rows.append({**keys,**row})
                    diagnostic.append({**keys,**diag})
                    if sample:
                        sampled.add(parent['side'])
                        examples += 1
                        stream.write(json.dumps(dict(**keys,**detail,source=source,mode=s['signal_mode']),
                                                default=encode,allow_nan=False,separators=(',',':'))+'\n')
                assert sampled=={'BUY','SELL'}
    assert examples==len(specs)*4
    keys = check_keys(public['parents'],specs,rows)
    reference = compare(sym,day,specs,rows)
    schema = write_table(folder/'parents.parquet',rows)
    diag_schema = write_table(folder/'diagnostics.parquet',diagnostic)
    with gzip.open(folder/'traces.jsonl.gz','rt') as stream:
        assert sum(bool(json.loads(line)['parent_id']) for line in stream)==examples
    return dict(rows=len(rows),traces=examples,key_sha256=keys,reference=reference,
                e0_coverage=e0_coverage(sym,cases,providers),
                schemas=dict(parents=schema,diagnostics=diag_schema),schema_version=1,
                decisions=sum(len(x['decision_ns']) for x in diagnostic),
                qp_solves=sum(x['optimized'] for x in diagnostic if '_E5_' in x['strategy_id']))

