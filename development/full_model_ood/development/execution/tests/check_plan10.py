from pathlib import Path
import sys
import hashlib
import json
from itertools import combinations
import numpy as np
import pandas as pd

def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def check_days(records,rel,pool,index,obs):
    rows=sorted((r for r in records if r.get('group')==rel and r['stage']=='date_complete'),
                key=lambda r:r['position'])
    assert [r['position'] for r in rows]==list(range(len(index['days'])))
    ids=[pool['baseline']['strategy_id']]+[s['strategy_id'] for g in pool['groups'] for s in g['specs']]
    assert {r['ids'] for r in rows}=={digest(ids)}
    assert [r['orders'] for r in rows]==[n*2*len(ids) for n in index['counts']]
    assert digest([[r['key'],r['signals']] for r in rows])==obs['daily_fingerprint']
    released=[r for r in records if r.get('group')==rel and r['stage']=='release']
    assert len(released)==1 and released[0]['bytes']==obs['bytes']


def check_rates(df,reported,n,k):
    valid=df[df.winner>=0]
    z=valid['weight'].sum()
    assert abs(z-reported.eligible)<1e-9 and n==reported.candidates and k==reported.splits
    assert abs((1-z/k)-reported.fallback)<1e-12
    r=valid['rank'].values
    avg={'strict':2*r>n+1,'median':2*r==n+1,'inclusive':2*r>=n+1,
         'selected':valid.selected,'evaluated':valid.evaluated,'not_better':valid.evaluated<=0,
         'passed':valid.fail==0}
    for i,name in enumerate(('mean_is','cvar95','completion','unfilled')):
        avg[name]=valid.fail.astype(int).values & (1<<i) != 0
    for name,values in avg.items():
        if z:
            assert abs(np.average(values,weights=valid.weight)-getattr(reported,name))<1e-12,name
        else:
            assert pd.isna(getattr(reported,name)),name


def check_scope(data,summary,lookup,score,fail):
    """Independently derive all first places and re-rank on held-out columns."""
    v=score[lookup]
    n,k=v.shape
    quality=summary.mode=='quality'
    allowed=fail[lookup]==0 if quality else np.ones_like(v,bool)
    best=np.where(allowed,v,-np.inf).max(axis=0)
    # Avoid subtraction near an ulp at the boundary.
    tied=((best[None,:]-v)<=1e-10)&allowed
    top_count=tied.sum(axis=0)
    x=data.split_id.to_numpy(dtype=int)
    y=data.winner.to_numpy(dtype=int)
    assert np.array_equal(np.bincount(x,minlength=k),np.maximum(1,top_count))
    assert not data.duplicated(['winner','split_id']).any()
    assert np.allclose(data.weight,1/np.maximum(1,top_count[x]),atol=1e-14,rtol=0)
    fallback=y==-1
    assert np.array_equal(fallback,top_count[x]==0)
    assert data.loc[fallback,['rank','logit','omega','fail']].isnull().all().all()
    assert (data.loc[fallback,['selected','evaluated']]==0).all().all()
    x=x[~fallback]
    y=y[~fallback]
    row=data.loc[~fallback]
    assert tied[np.searchsorted(lookup,y),x].all() and np.isin(y,lookup).all()
    opp=k-1-x
    assert np.array_equal(row.selected.values,score[y,x])
    assert np.array_equal(row.evaluated.values,score[y,opp])
    assert np.array_equal(row.fail.values,fail[y,opp])
    # Descending, nonchaining tie rule with first member as group anchor.
    sorted_values=-np.sort(-v[:,opp],axis=0)
    target=score[y,opp]
    first=np.zeros(len(x),int)
    last=np.zeros(len(x),int)
    anchor=np.full(len(x),np.inf)
    begins=np.zeros(len(x),int)
    for i,value in enumerate(sorted_values,1):
        new=anchor-value>1e-10
        anchor[new]=value[new]
        begins[new]=i
        matched=(anchor-target<=1e-10)&(target<=anchor)
        first[matched]=begins[matched]
        last[matched]=i
    r=(first+last)*.5
    assert np.all(first>0) and np.array_equal(r,row['rank'].values)
    assert np.allclose(row.omega,1-r/(n+1),rtol=0,atol=1e-14)
    assert np.allclose(row.logit,np.log(row.omega/(1-row.omega)),rtol=0,atol=1e-12)
    check_rates(data,summary,n,k)


def verify_group(folder,groups,index):
    w=pd.read_parquet(folder/'winners.parquet')
    summary=pd.read_parquet(folder/'summary.parquet')
    scope={('joint','all'):np.arange(len(groups))}
    for axis in ['execution','prediction']:
        for name in set(g[axis] for g in groups):
            scope[axis,name]=np.array([i for i,g in enumerate(groups) if g[axis]==name])
    keys=['blocks','axis','fixed','mode']
    frames=w.groupby(keys)
    assert len(frames)==len(summary)==len(scope)*3*4 and not summary.duplicated(keys).any()
    with np.load(folder/'scores.npz',allow_pickle=False) as stored:
        for n,k in [(6,20),(10,252),(12,924)]:
            part=index['splits'][str(n)]
            days=index['days']
            choices=np.array(list(combinations(range(n),n//2)))
            assert np.array_equal(choices,part['select']) and len(choices)==k
            assert (np.bincount(choices.flatten())==k//2).all()
            assert all(set(a.tolist()).isdisjoint(b.tolist()) for a,b in zip(choices,choices[::-1]))
            bounds=np.floor(np.arange(n+1)*len(days)/n).astype(int)
            assert np.array_equal(bounds,part['edges'])
            assert [[days[l],days[h-1]] for l,h in zip(bounds,bounds[1:])]==part['ranges']
            gain,fail=stored[f'gain_{n}'],stored[f'fail_{n}']
            assert gain.dtype==np.float64 and gain.shape==(len(groups),2,k) and np.isfinite(gain).all()
            assert fail.shape==(len(groups),k) and fail.dtype==np.uint8 and fail.max()<=15
            conservative=np.minimum(gain[:,0],gain[:,1])
            assert np.all(conservative[fail==0]>1e-10)
            for row in summary.loc[summary.blocks==n].itertuples(index=False):
                key=(row.blocks,row.axis,row.fixed,row.mode)
                scores=dict(conservative=conservative,queue=gain[:,0],cross=gain[:,1],quality=conservative)
                check_scope(frames.get_group(key),row,scope[row.axis,row.fixed],scores[row.mode],fail)
    return len(summary),len(w)


def verify_all(root):
    assert not root.is_symlink()
    m=read(root/'manifest.json')
    final=read(root/'complete.json')
    assert final['manifest']==sha(root/'manifest.json') and final['released']==sha(root/'released.json')
    assert final['run_id']==root.name==m['run']
    assert all(sha(Path(f))==v for f,v in m['sources'].items())
    assert all(sha(Path('development/execution/experiments/plan10')/f)==v for f,v in m['code'].items())
    assert all(sha(root.with_name(root.name+'_smoke')/f)==v for f,v in m['trial'].items())
    records=[json.loads(line) for line in (root/'resources.jsonl').read_text().splitlines()]
    active=[r for r in records if r['stage']=='active']
    assert all(r['running']<=r['cap']<=m['resources']['cap'] and
               r['queue_upper_bytes']<=m['resources']['queue_max'] for r in active)
    assert sum(r['stage']=='date_complete' for r in records)==558
    assert sum(r['stage']=='release' for r in records)==4
    used=set()
    counts={}
    summary_total=winner_total=0
    for split,idx in m['index'].items():
        counts[split]=0
        for sym,index in idx.items():
            pool=m['pools'][sym]
            folder=root/'analysis'/split/sym
            rel=str(folder.relative_to(root))
            assert sha(folder/'complete.json')==final['partitions'][rel]
            meta=read(folder/'complete.json')
            assert meta['inputs']==dict(manifest=final['manifest'],symbol=sym,split=split)
            assert set(meta['files'])=={'winners.parquet','summary.parquet','scores.npz'}
            for name,rec in meta['files'].items():
                assert sha(folder/name)==rec['sha256']
            groups=pool['groups']
            assert len(groups)==(147 if sym=='ETF' else 133)
            identities=[s['strategy_id'] for g in groups for s in g['specs']]
            assert len(set(identities))==len(identities)==(893 if sym=='ETF' else 817)
            assert set(identities)<=set(read(Path('development/execution/runs/execution_plan9_20261213_02/review.lock.json'))['review_ids'])
            obs=meta['result']
            check_days(records,rel,pool,index,obs)
            assert obs['orders']==2*(len(identities)+1)*sum(index['counts'])==obs['bytes']//12
            assert obs['matched']==2*(len(identities)+1) and obs['days']==len(index['days'])
            assert all(v<=(0 if k in ('incomplete','unfilled','parents','tail_n','completion_rate') else 1e-10)
                       for k,v in obs['max_abs_error'].items())
            counts[split]+=obs['orders']
            a,b=verify_group(folder,groups,index)
            summary_total+=a
            winner_total+=b
            used.add(rel)
            print('verified',split,sym,a,b,flush=True)
    assert used==set(final['partitions']) and counts==final['totals']==dict(execution_validation=18900480,historical_test=68934400)
    log=read(root/'released.json')
    assert log['bytes']==12*sum(counts.values()) and log['orders']==counts and log['arrays']==8
    assert log['live_arrays']==log['temporary_files']==0
    assert not any((root/x).exists() for x in ['daily','scratch','cache','parents','models'])
    return dict(summary_rows=summary_total,winner_rows=winner_total,orders=sum(counts.values()))


if __name__=='__main__':
    print(verify_all(Path(sys.argv[1])))

