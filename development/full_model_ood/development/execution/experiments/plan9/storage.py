"""Compact replay partitions. One public parent table per day and two independently simulated fills."""
from collections import defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from development.execution.common.plan8_registry import digest,read
from .analysis import DIAGNOSTIC_COLS, PARENT_COLS, KEYS, PUBLIC, HASHES, route

FILLS = ('queue','cross')
FIELDS = [k for k in PARENT_COLS if k not in KEYS]+[
    'target_hash','is_ticks','is_cash','avg_price','markout5_bps','children','cancels','spread_bps']
INTS = {'unfilled','filled','cancel_qty','children','cancels'} | (set(DIAGNOSTIC_COLS)-{'trade_probability_sum'})


def fields(row,diag):
    return tuple(row[k] for k in FIELDS)+tuple(diag[k] for k in DIAGNOSTIC_COLS)


def _table(rows):
    columns = {}
    for k,values in zip(FIELDS+DIAGNOSTIC_COLS,zip(*rows,strict=True),strict=True):
        if k in (*HASHES,'target_hash'):
            columns[k] = pa.array([bytes.fromhex(x) for x in values],type=pa.binary(32))
        else:
            t = pa.bool_() if k=='completed' else pa.int64() if k in INTS else pa.float64()
            columns[k] = pa.array(values,type=t)
    return pa.table(columns)


def store(folder, public, specs, rows, traces):
    """One queue/cross pair per strategy. Only identical pairs can reference the same rows."""
    n = len(public)
    if not n or len(rows)!=len(specs) or len({s['strategy_id'] for s in specs})!=len(specs):
        raise ValueError('bad strategy count or empty parent list')
    unique,offsets,index = [],[],{}
    for s,(a,b) in zip(specs,rows,strict=True):
        if len(a)!=n or len(b)!=n:
            raise ValueError('missing parent')
        if not route(s) and a!=b:
            raise ValueError(f"pure IOC differs across fills: {s['strategy_id']}")
        for part in (a,b):
            key = tuple(part)
            if key not in index:
                index[key] = len(unique)
                unique.extend(part)
            offsets.append(index[key])
    table = _table(unique)
    pq.write_table(table,folder/'outcomes.parquet',compression='zstd',compression_level=7)
    if not pq.read_table(folder/'outcomes.parquet',use_threads=False).equals(table):
        raise ValueError('non-lossless partition')
    # One representative per direction, strategy and fill. Zstd handles repeated book paths.
    if len(traces)!=len(specs)*2*len(set(p['side'] for p in public)):
        raise ValueError('representative coverage mismatch')
    encoded = ('\n'.join(traces)+'\n').encode()
    payload = pa.Codec('zstd',compression_level=7).compress(encoded)
    (folder/'traces.jsonl.zst').write_bytes(payload.to_pybytes())
    if pa.decompress(payload,len(encoded),codec='zstd').to_pybytes()!=encoded:
        raise ValueError('invalid replay traces')
    ids = [s['strategy_id'] for s in specs]
    return dict(strategies=ids,offsets=offsets,parents_sha256=digest(public),rows=n*len(offsets),
                stored_rows=len(unique),trace_bytes=len(encoded),trace_count=len(traces))


def restore(folder,meta,public,root_name,split,columns):
    n = len(public)
    ids = meta['strategies']
    if (meta['parents_sha256']!=digest(public) or meta['rows']!=len(ids)*2*n or
            len(meta['offsets'])!=len(ids)*2):
        raise ValueError('public and result keys disagree')
    idx = (np.asarray(meta['offsets'],dtype=np.int64)[:,None]+np.arange(n)).ravel()
    numeric = [k for k in columns if k not in KEYS]
    values = pq.read_table(folder/'outcomes.parquet',columns=numeric,use_threads=False).take(idx)
    parents = pa.Table.from_pylist(public).take(np.tile(np.arange(n),len(ids)*2))
    repeated = {'strategy_id':np.repeat(np.arange(len(ids)),2*n),
                'fill':np.tile(np.repeat([0,1],n),len(ids))}
    out = {}
    for k in columns:
        if k in PUBLIC:
            out[k]=parents[k]
        elif k in repeated:
            out[k]=pa.array(ids if k=='strategy_id' else FILLS).take(repeated[k])
        elif k in ('run_id','split'):
            out[k]=pa.repeat(root_name if k=='run_id' else split,len(idx))
        else:
            out[k]=values[k]
    return pa.table(out)


def iter_tables(root,split,symbol,table='parents',columns=None,strategy_ids=None):
    if table not in ('parents','diagnostics'):
        raise ValueError(table)
    if columns is None:
        columns=KEYS+(FIELDS if table=='parents' else DIAGNOSTIC_COLS)
    registry=read(root/'registry.json')
    ids=set(read(root/'review.lock.json')['review_ids']) if split=='historical_test' else None
    batches=defaultdict(list)
    for s in registry['strategies']:
        if s['symbol']==symbol and (ids is None or s['strategy_id'] in ids):
            batches[s['batch']].append(s['strategy_id'])
    days=read(root/'manifest.json')['dates'][split][symbol]
    public={d:read(root/'parents'/symbol/d/'parents.json')['parents'] for d in days}
    for batch,expected in sorted(batches.items()):
        if strategy_ids is not None and set(expected).isdisjoint(strategy_ids):
            continue
        for d in days:
            folder=root/'daily'/split/symbol/d/batch
            meta=read(folder/'complete.json')['result']
            if sorted(meta['strategies'])!=sorted(expected):
                raise ValueError('missing strategy results')
            result=restore(folder,meta,public[d],root.name,split,columns)
            if strategy_ids is not None:
                mask=np.repeat([k in strategy_ids for k in meta['strategies']],2*len(public[d]))
                result=result.filter(mask)
            yield result
