"""CSCV rankings. Only selection-side values affect the identity and weight of each winner."""
import math
import numpy as np
import pandas as pd
from .statistics import TOL,REASONS
from .contract import require

MODES=('conservative','queue','cross','quality')


def rank(scores):
    order=np.argsort(-scores,kind='stable')
    ranks=np.empty(len(order))
    first=0
    while first<len(order):
        last=first+1
        while last<len(order) and scores[order[first]]-scores[order[last]]<=TOL:
            last+=1
        ranks[order[first:last]]=(first+1+last)/2
        first=last
    return ranks


def winners(scores,eligible):
    if not np.any(eligible):
        return []
    return np.flatnonzero(eligible & (scores[eligible].max()-scores<=TOL))


def evaluate(scores,fail,mode):
    # Columns are directed combinations in lexicographic order. Reversal is the complement.
    n,k=scores.shape
    require(n>1 and k%2==0 and fail.shape==(n,k) and np.isfinite(scores).all(),'score shape')
    output=[]
    for j in range(k):
        other=k-1-j
        a,b=scores[:,j],scores[:,other]
        choice=winners(a,fail[:,j]==0 if mode=='quality' else np.ones(n,bool))
        if not len(choice):
            output.append((j,-1,1.,0.,0.,None,None,None,None))
            continue
        ranks=rank(b)
        for i in choice:
            r=ranks[i]
            omega=(n+1-r)/(n+1)
            output.append((j,int(i),1./len(choice),a[i],b[i],r,omega,math.log((n+1-r)/r),fail[i,other]))
    return pd.DataFrame(output,columns=['split_id','winner','weight','selected','evaluated','rank','omega','logit','fail'])


def summarize(frame,n,k):
    valid=frame[frame.winner>=0]
    count=valid.split_id.nunique()
    weights=valid.weight.to_numpy()
    require(np.allclose(frame.groupby('split_id').weight.sum().values,1,atol=1e-13,rtol=0)
            and frame.split_id.nunique()==k and abs(weights.sum()-count)<1e-8,'split weights')
    def avg(values):
        return math.fsum(weights*np.asarray(values,dtype=float))/count if count else None
    r=valid['rank']
    bits=valid.fail.astype(int)
    return dict(candidates=n,splits=k,eligible=count,fallback=1-count/k,
                strict=avg(r>(n+1)/2),median=avg(r==(n+1)/2),inclusive=avg(r>=(n+1)/2),
                selected=avg(valid.selected),evaluated=avg(valid.evaluated),not_better=avg(valid.evaluated<=0),
                passed=avg(bits==0),**{reason:avg((bits & (1<<i))>0) for i,reason in enumerate(REASONS)})


def scopes(groups):
    yield 'joint','all',list(range(len(groups)))
    for axis in ('execution','prediction'):
        for key in dict.fromkeys(g[axis] for g in groups):
            yield axis,key,[i for i,g in enumerate(groups) if g[axis]==key]


def analyze(groups,gains,fail,blocks):
    rows=[]
    results=[]
    for axis,key,ids in scopes(groups):
        pair=gains[ids]
        guard=fail[ids]
        for mode in MODES:
            basis=pair[:,0] if mode=='queue' else pair[:,1] if mode=='cross' else pair.min(axis=1)
            out=evaluate(basis,guard,mode)
            tag=dict(blocks=blocks,axis=axis,fixed=key,mode=mode)
            rows.append({**tag,**summarize(out,len(ids),basis.shape[1])})
            out['winner']=np.array(ids+[-1])[out['winner'].to_numpy()]
            results.append(out.assign(**tag))
    return pd.concat(results,ignore_index=True),pd.DataFrame(rows)
