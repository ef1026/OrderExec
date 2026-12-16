"""Use the same full-precision parent arrays for Plan9 and Plan10."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from ..plan10 import statistics,selection
from ..plan10.contract import SIZES,specs
from ..plan9 import analysis as A
from ...tests.check_plan10 import verify_group
from ..plan9.dispatch import capacity,allowed,GIB
from ...common.partitions import verify,publish,read,sha
import time


def compute(root,split,reg,review):
    path='pbo/'+split
    ref=root/'references/pbo.json'
    inputs=dict(selection=sha(ref),summary=sha(root/'analysis'/split/'complete.json'),
                lock=sha(root/'review.lock.json'))
    if (root/path/'complete.json').exists():
        return verify(root,path,inputs)
    frozen=read(ref)
    pool=frozen['pool']
    ids={s['strategy_id']:i for i,s in enumerate(specs(pool))}
    eligible={s['strategy_id']:s for s in reg['strategies'] if review is None or s['strategy_id'] in review}
    assert len(ids)==818 and ids.keys()<=eligible.keys()
    days=read(root/'manifest.json')['dates'][split]['IM']
    public=A.public_days(root,'IM',days)
    counts=list(map(len,public.values()))
    idx=dict(days=days,counts=counts,splits=frozen['splits'][split])
    x=np.empty((len(ids),2,sum(counts)),np.float64)
    u=np.empty_like(x,dtype=np.int32)
    seen=set()
    for sids,cost,left,_ in A.replay_batches(root,split,'IM',public,eligible):
        for j,sid in enumerate(sids):
            if sid in ids:
                assert sid not in seen
                seen.add(sid)
                x[ids[sid]],u[ids[sid]]=cost[j],left[j]
    assert seen==set(ids)
    statistics.OLD=root
    audit=statistics.reconcile(split,pool,counts,x,u)
    bench=statistics.reference(x,u,idx)
    groups=pool['groups']
    def produce(folder):
        while True:
            snap=capacity(root,'/dev/shm')
            slots=allowed(snap,snap['project_bytes'],2*GIB,64,2*GIB)
            if slots: break
            time.sleep(30)
        results=[]
        with ProcessPoolExecutor(slots,mp_context=mp.get_context('spawn')) as executor:
            for start in range(0,len(groups),slots):
                batch=[]
                for group in groups[start:start+slots]:
                    ii=[ids[s['strategy_id']] for s in group['specs']]
                    batch.append(executor.submit(statistics.score,group,x[ii],u[ii],idx,bench))
                results.extend(f.result() for f in batch)
        frames=[]
        summaries=[]
        packed={}
        for n in SIZES:
            gains,fail=map(np.stack,zip(*(r[n] for r in results)))
            packed[f'gain_{n}']=gains
            packed[f'fail_{n}']=fail
            wins,totals=selection.analyze(groups,gains,fail,n)
            frames.append(wins)
            summaries.append(totals)
        np.savez_compressed(folder/'scores.npz',**packed)
        with np.load(folder/'scores.npz',allow_pickle=False) as data:
            assert all(np.array_equal(data[k],a) for k,a in packed.items())
        for tables,name in [(frames,'winners'),(summaries,'summary')]:
            df=pd.concat(tables,ignore_index=True)
            dest=folder/(name+'.parquet')
            df.to_parquet(dest,compression='zstd',index=False)
            pd.testing.assert_frame_equal(df,pd.read_parquet(dest))
        summaries,winners=verify_group(folder,groups,idx)
        assert summaries==324 and winners>=27*4*(252+20+924)
        return dict(audit,days=len(days),groups=len(groups),workers=slots,
                    checked_summaries=summaries,checked_winners=winners)
    publish(root,path,inputs,produce)
    return verify(root,path,inputs)
