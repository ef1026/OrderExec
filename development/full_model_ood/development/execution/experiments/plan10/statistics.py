"""Exact, parent-weighted split statistics and independent checks against Plan9."""
from collections import defaultdict
import numpy as np
import pandas as pd
from .contract import A, OLD, SIZES, require, specs

TOL=A.TOL
REASONS=('mean_is','cvar95','completion','unfilled')


def reconcile(split,pool,counts,x,u):
    reference=pd.read_parquet(OLD/'analysis'/split/'qualification.parquet').set_index(['strategy_id','fill'],verify_integrity=True)
    days=np.repeat(np.arange(len(counts)),counts)
    maxima=defaultdict(float)
    rows=specs(pool)
    require(x.shape==u.shape==(len(rows),2,len(days)) and
            x.dtype==np.float64 and u.dtype==np.int32,'dimension/dtype')
    for f,fill in enumerate(A.FILLS):
        for i,s in enumerate(rows):
            key=(s['strategy_id'],fill)
            ref=reference.loc[key]
            values=A.summarize(x[i,f],u[i,f],days,counts)
            for k,v in values.items():
                diff=abs(float(v)-float(ref[k]))
                require(diff<=(0 if k in ('parents','unfilled','tail_n','incomplete','completion_rate') else TOL),
                        (key,k,v,ref[k]))
                maxima[k]=max(maxima[k],diff)
            if i==0:
                baseline=values
            A.qualify(values,baseline)
            require(values['passed']==ref.passed and (values['failures'] if i else 'baseline')==ref.failures,key)
    return dict(max_abs_error=dict(maxima),identities=len(rows),matched=len(rows)*2,orders=x.size)


def tail(x):
    p=np.quantile(x,.95,axis=-1,method='linear')
    m=x>=p[...,None]
    return np.sum(x,where=m,axis=-1)/m.sum(axis=-1)


def subset(x,u,counts,cut):
    # Each selection and its complement occur exactly once. No average of block quantiles.
    edges=np.r_[0,np.cumsum(counts)][cut['edges']]
    sel=np.asarray(cut['select'])
    starts=edges[:-1]
    n=np.diff(edges)[sel].sum(axis=1)
    def pooled(a):
        return np.add.reduceat(a,starts,axis=-1)[...,sel].sum(axis=-1)
    cost=pooled(x)/n
    left=pooled(u)
    missed=pooled(u!=0)
    cvar=np.empty_like(cost)
    for j,chosen in enumerate(sel):
        part=np.concatenate([x[...,edges[k]:edges[k+1]] for k in chosen],axis=-1)
        cvar[...,j]=tail(part)
        if j in (0,len(sel)//2,len(sel)-1):
            bounds=np.isin(np.repeat(np.arange(len(starts)),np.diff(edges)),chosen)
            raw=x[...,bounds]
            ordered=np.sort(raw,axis=-1)
            pos=.95*(raw.shape[-1]-1)
            lo=int(pos)
            threshold=ordered[...,lo]+(pos-lo)*(ordered[...,int(np.ceil(pos))]-ordered[...,lo])
            # Use the actual NumPy interpolant for ties within one ulp.
            q=np.quantile(raw,.95,axis=-1)
            mask=ordered>=q[...,None]
            require(np.max(np.abs(q-threshold))<=TOL and np.max(np.abs(raw.mean(-1)-cost[...,j]))<=TOL and
                    np.max(np.abs(ordered.sum(axis=-1,where=mask)/mask.sum(-1)-cvar[...,j]))<=TOL and
                    np.array_equal(u[...,bounds].sum(-1),left[...,j]) and
                    np.array_equal(np.count_nonzero(u[...,bounds],axis=-1),missed[...,j]), 'direct check')
    return cost,cvar,missed,left


def aggregate(xs,us,counts,cut):
    # Both fills of an IOC are simulated and checked before computing duplicate statistics once.
    if np.array_equal(xs[:,0],xs[:,1]) and np.array_equal(us[:,0],us[:,1]):
        one=subset(xs[:,:1],us[:,:1],counts,cut)
        return tuple(np.repeat(a,2,axis=1) for a in one)
    return subset(xs,us,counts,cut)


def reference(x,u,index):
    return {n:aggregate(x[:1],u[:1],index['counts'],index['splits'][str(n)]) for n in SIZES}


def score(group,x,u,index,bench):
    seeds=defaultdict(list)
    for i,s in enumerate(group['specs']):
        seeds[s['predictor_seed']].append(i)
    result={}
    for n in SIZES:
        mean,cv,missed,left=aggregate(x,u,index['counts'],index['splits'][str(n)])
        b,t,m,l=bench[n]
        gain=b-mean
        flags=(gain<=TOL,cv>t+TOL,missed>m,left>l)
        fail=sum((1<<i)*np.any(f,axis=(0,1)).astype(np.uint8) for i,f in enumerate(flags))
        by_seed=[gain[idx].mean(axis=0) for idx in seeds.values()]
        result[n]=(np.mean(by_seed,axis=0),fail)
    return result
