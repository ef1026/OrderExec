"""Transient per-parent inputs for exact paired statistics. Only summaries are archived."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import os
import tempfile

import numpy as np
import pyarrow as pa

from . import analysis as A
from .registry import digest, sha
from ...common.plan8_registry import read


def identity(parents,sids):
    return digest([parents.select(A.PUBLIC).to_pylist(),sids])


def encode(table,public,specs,run_id,split):
    parents=pa.Table.from_pylist(public)
    by_id={s['strategy_id']:s for s in specs}
    sids=sorted(by_id)
    t=A.align(table,parents,sids,run_id,split)
    mask=np.array([not A.route(by_id[s]) for s in sids])
    x,u,stats=A.reduce_day(t,mask,public[0]['day'])
    names=list(stats)
    stream=BytesIO()
    np.savez_compressed(stream,is_bps=x,unfilled=u,names=np.array(names),totals=np.stack([stats[k] for k in names]))
    data=stream.getvalue()
    info=dict(sha256=sha256(data).hexdigest(),bytes=len(data),keys=identity(parents,sids))
    # Check all values and types before discarding the rich in-memory outcomes.
    a,b,check=decode(data,info,parents,sids)
    if not (np.array_equal(a,x) and np.array_equal(b,u) and
            all(np.array_equal(check[k],stats[k]) for k in names)):
        raise ValueError('lossy compact replay')
    return data,info


def decode(data,info,parents,sids):
    if (sha256(data).hexdigest()!=info['sha256'] or len(data)!=info['bytes']
            or info['keys']!=identity(parents,sids)):
        raise ValueError('damaged or mismatched compact replay')
    with np.load(BytesIO(data),allow_pickle=False) as f:
        x,u=f['is_bps'],f['unfilled']
        totals=dict(zip(f['names'].tolist(),f['totals'],strict=True))
    shape=(len(sids),2,len(parents))
    if (x.shape!=shape or u.shape!=shape or x.dtype!=np.float64 or u.dtype!=np.int32
            or any(v.shape!=shape[:2] for v in totals.values())):
        raise ValueError('unexpected compact dimensions')
    return x,u,totals


def scratch(root,rel):
    return root/'scratch'/(rel+'.npz')


def save(root,rel,data,info):
    dst=scratch(root,rel)
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=dst.parent) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name,dst)
    if dst.is_symlink() or sha(dst)!=info['sha256']:
        raise ValueError(f'conflicting replay recovery input: {rel}')


def batches(root,split,symbol,public,by_batch):
    for batch,ids in sorted(by_batch.items()):
        sids=sorted(ids)
        shape=(len(sids),2)
        n=sum(map(len,public.values()))
        cost=np.empty((*shape,n),dtype=np.float64)
        left=np.empty((*shape,n),dtype=np.int32)
        totals=defaultdict(lambda:np.zeros(shape))
        cursor=0
        for day,parents in public.items():
            rel=f'daily/{split}/{symbol}/{day}/{batch}'
            info=read(root/rel/'complete.json')['result']['compact']
            x,u,stats=decode(scratch(root,rel).read_bytes(),info,parents,sids)
            end=cursor+len(parents)
            cost[:,:,cursor:end],left[:,:,cursor:end]=x,u
            A.merge_stats(totals,stats)
            cursor=end
        yield sids,cost,left,totals


def release(root,split,receipts):
    """Only verified temporary files from this run and finalized split are disposable."""
    from ...common.partitions import verify
    from .artifacts import persistent
    analysis=verify(root,f'analysis/{split}')
    inventory=root/'audit'/split/'receipts.json'
    if analysis['inputs']['inventory']!=sha(inventory) or read(inventory)!=receipts:
        raise ValueError('cannot release unverified replay')
    for rel,h in receipts.items():
        if not rel.startswith(f'daily/{split}/') or '..' in rel.split('/'):
            raise ValueError('unexpected replay partition')
        path=scratch(root,rel)
        if not path.exists():
            continue
        receipt=root/rel/'complete.json'
        if (not path.resolve().is_relative_to((root/'scratch').resolve()) or path.is_symlink()
                or sha(receipt)!=h or sha(path)!=read(receipt)['result']['compact']['sha256']):
            raise ValueError('unexpected scratch contents')
        path.unlink()
    persistent(root/'audit'/split/'released.json',dict(partitions=len(receipts),inventory=sha(inventory)))
