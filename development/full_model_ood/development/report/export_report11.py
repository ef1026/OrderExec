"""Export only checked, aggregate results for the AU and AG publication."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from development.execution.common.partitions import read,sha,verify,write
from development.execution.experiments.plan11.market import PRODUCTS, FOLDS, WINDOWS, calendar
from development.execution.experiments.plan11.predict import run_path
from development.execution.experiments.plan9 import analysis as A
from development.execution.experiments.plan9.artifacts import batch_groups
from development.execution.experiments.plan9.artifacts import persistent
from development.execution.experiments.plan9.registry import digest, SOURCES
from development.execution.experiments.plan10.contract import candidates, pr, name
from development.execution.tests.check_plan10 import verify_group
from development.execution.experiments.plan8.analysis import bootstrap_days

VALID,TEST=A.VALIDATION,A.REVIEW
SPLITS=('execution_fit',VALID,TEST)
KEY=['method_id','variant','source_kind','window']
TOL=1e-10


def sealed_model(base,rel,expected,released):
    path=base/rel
    assert sha(path/'complete.json')==expected
    rec=read(path/'complete.json')
    assert rec['run_id']==base.name and rec['relative']==rel and rec['input_sha256']==digest(rec['inputs'])
    for k,a in rec['files'].items():
        f=path/k
        if str(f) in released:
            assert released[str(f)]==[a['sha256'],a['bytes']] and not f.exists()
        else:
            assert f.stat().st_size==a['bytes'] and sha(f)==a['sha256']
    return rec


def predictions(pr_root,m,released):
    fz=read(pr_root/'freeze.json')
    assert fz['manifest']==sha(pr_root/'manifest.json')==m['prediction']
    manifest=read(pr_root/'manifest.json')
    assert not manifest['smoke'] and manifest['product']==m['product']
    assert all(sha(Path(k))==v for k,v in manifest['sources'].items())
    devices=Counter()
    results=[]
    for fold in FOLDS:
        dates=m['folds']['IM'][fold]
        rel=f'selections/IM/{fold}'
        assert sha(pr_root/rel/'complete.json')==fz['selections'][fold]
        sel=verify(pr_root,rel)
        choice=read(pr_root/rel/'selection.json')
        assert not choice['smoke'] and choice['valid_days']==dates['valid'] and choice['train_days']==dates['train']
        assert choice['information_cutoff_ns']<int(np.datetime64(dates['information_before'],'ns').astype(np.int64))
        assert choice['train_end_ns']<int(np.datetime64(dates['valid'][0],'ns').astype(np.int64))
        deps=sel['inputs']['upstream']
        assert len(deps)==19
        for path,h in deps.items():
            rec=sealed_model(pr_root,path,h,released)
            fit=read(pr_root/path/'fit.json')
            assert rec['inputs']['manifest']==fz['manifest'] and fit['reload_exact'] and not fit['smoke']
            assert fit['train_days']==dates['train'] and fit['valid_days']==dates['valid']
            assert fit['task']['fold']==fold and choice['model_sha256'][fit['task']['source']]==sha(pr_root/path/'fit.json')
            devices[fit['device']]+=1
        results.append(dict(fold=fold,train=len(dates['train']),valid=len(dates['valid']),
                   output=len(dates['output']),p5=choice['p5'],p6=choice['p6'],fingerprint=fz['selections'][fold]))
    assert sum(devices.values())==152
    return results,dict(devices)


def audit_days(root,m,split):
    days=m['dates'][split]['IM']
    folds={d:f for f,k in m['folds']['IM'].items() for d in k['output']}
    keys=read(root/'audit'/split/'IM.json')
    assert sorted(keys)==days
    out=[]
    sse={k:np.zeros(6) for k in SOURCES[:-1]}
    valid=np.zeros(6,dtype=np.int64)
    for day in days:
        path=f'parents/IM/{day}'
        rec=verify(root,path)
        assert sha(root/path/'complete.json')==keys[day]
        assert rec['result']['fold']==folds[day] and rec['result']['split']==split
        public=read(root/path/'parents.json')
        cases=public['parents']
        audit=read(root/path/'oof.json')
        scores=read(root/path/'scores.json')
        assert audit['fold']==scores['fold']==folds[day] and scores['day']==audit['day']==day
        assert rec['result']['signals']==digest(audit) and rec['result']['scores']==digest(scores)
        assert set(scores['errors'])==set(sse)==set(audit['prediction_sha256'])
        assert len(cases)==rec['result']['parents']==72-2*len(public['skipped'])
        assert all(o['contract'].startswith(m['product']) and o['quantity']==5 for o in cases)
        assert Counter(c['side'] for c in cases)==Counter(BUY=len(cases)//2,SELL=len(cases)//2)
        valid+=np.array(scores['valid'])
        for k in sse:
            sse[k]+=np.asarray(scores['errors'][k]['sse_ticks2'])
        out.append(dict(day=day,fold=folds[day],parents=len(cases),ready=audit['ready'],rows=audit['rows'],
                        skipped_slots=len(public['skipped']),contract=cases[0]['contract'] if cases else None))
    assert [d['day'] for d in out if not d['parents']]==(['2022-08-02'] if split==SPLITS[0] and m['product']=='AU' else [])
    errors=[]
    assert (valid>0).all()
    for i,label in enumerate(pr['IM']):
        members=[sse[k] for k in sse if k.split('_')[0]==f'P{i}']
        assert len(members)==(1 if not i else 3)
        rmse=np.sqrt(np.mean(members,axis=0)/valid)
        for h,n,err,base in zip((1,2,4,8,16,32),valid,rmse,np.sqrt(sse['P0']/valid)):
            errors.append(dict(prediction=label,horizon=h,observations=n,rmse=err,
                               reduction=1-err/base if base else None))
    return pd.DataFrame(out),pd.DataFrame(errors)


def fits_and_lock(root,pr_root,reg,m,released):
    fz=read(root/'freeze.json')
    assert fz['prediction']==sha(pr_root/'freeze.json')
    assert fz['manifest']==sha(root/'manifest.json') and fz['registry']==sha(root/'registry.json')
    assert len(fz['fits'])==len(reg['fits'])==4914
    refs={}
    for w,n in WINDOWS.items():
        ds=m['dates'][SPLITS[0]]['IM'][-n:]
        proof=read(root/f'audit/windows/{w}.json')
        assert ds==proof['calendar'] and proof['eligible']==[d for d in ds if not (m['product']=='AU' and d=='2022-08-02')]
        refs[w]=digest({d:sha(root/f'parents/IM/{d}/complete.json') for d in ds})
        assert refs[w]==proof['receipts']
    for fid,s in reg['fits'].items():
        rec=sealed_model(root,s['folder'],fz['fits'][fid],released)
        assert rec['result']['fit_id']==fid and rec['inputs']['spec']==s
        assert rec['inputs']['dates']==refs[s['window']] and rec['inputs']['registry']==reg['contract']
    lock=read(root/'review.lock.json')
    assert lock['freeze']==sha(root/'freeze.json') and lock['validation']==sha(root/f'analysis/{VALID}/complete.json')
    assert lock['inventory']==sha(root/f'audit/{VALID}/receipts.json')
    selection=pd.read_csv(root/f'analysis/{VALID}/selection.csv')
    assert len(selection)==630 and A.review_ids(reg['strategies'],selection)==lock['review_ids']
    return selection,lock


def check_replay(root,split,strategies,daily):
    expected=batch_groups(strategies)
    inventory=read(root/f'audit/{split}/receipts.json')
    assert len(inventory)==len(expected)*len(daily)
    n=0
    for row in daily.itertuples():
        for batch,part in expected.items():
            rel=f'daily/{split}/IM/{row.day}/{batch}'
            assert inventory[rel]==sha(root/rel/'complete.json')
            rec=verify(root,rel)
            assert rec['inputs']['strategies']==digest(part) and rec['inputs']['freeze']==sha(root/'freeze.json')
            if split==TEST: assert rec['inputs']['review']==sha(root/'review.lock.json')
            assert rec['result']['rows']==2*len(part)*row.parents
            assert not (root/'scratch'/(rel+'.npz')).exists()
            n+=rec['result']['rows']
    assert n==int(daily.parents.sum())*len(strategies)*2==verify(root,f'analysis/{split}')['result']['rows']
    with np.load(root/f'analysis/{split}/bootstrap_IM.npz') as draws:
        assert list(draws['days'])==list(daily.day) and int(draws['seed'])==0
        assert np.array_equal(draws['counts'],bootstrap_days(len(daily))) and draws['counts'].shape==(2000,len(daily))
    return n


def measures(folder,split,strategies,count,selection):
    q=pd.read_parquet(folder/'qualification.parquet')
    assert set(q.strategy_id)=={s['strategy_id'] for s in strategies}
    assert len(q)==len(strategies)*2 and not q.duplicated(['strategy_id','fill']).any()
    assert set(q['fill'])=={'queue','cross'} and set(q.parents)=={count}
    assert np.allclose(q.completion_rate,1-q.incomplete/count,atol=1e-14,rtol=0)
    for fill,v in q.groupby('fill'):
        b=v[v.method_id=='E0'].iloc[0]
        assert np.max(np.abs(v.saving_bps-(b.mean_is_bps-v.mean_is_bps)))<=TOL
        assert np.array_equal(v.passed,(v.saving_bps>TOL)&(v.cvar95_bps<=b.cvar95_bps+TOL)&
                              (v.incomplete<=b.incomplete)&(v.unfilled<=b.unfilled))
    if split==VALID:
        computed=A.select_windows(q)
        pd.testing.assert_frame_equal(selection,computed,check_dtype=False,atol=TOL,rtol=0)
    summary=pd.read_parquet(folder/'seed_summary.parquet')
    q=q.copy()
    q['window']=q.window.fillna('fixed')
    summary['window']=summary.window.fillna('fixed')
    keys=[*KEY,'signal_mode','fill']
    metric=['parents','mean_is_bps','p50_bps','p95_bps','cvar95_bps','completion_rate','incomplete',
            'unfilled','finish_seconds','maker_share','sweep_share','saving_bps','cvar95_saving_bps','completion_gain','unfilled_reduction']
    grouped=q.groupby(keys,dropna=False)
    absolute=grouped[metric].mean()
    absolute['pass_fill']=grouped.passed.all()
    absolute['passed_all']=q.groupby(keys[:-1],dropna=False).passed.all().reindex(absolute.index.droplevel(-1)).to_numpy()
    absolute['stable']=grouped.stable.all() if split==TEST else None
    absolute['failures']=grouped.failures.agg(lambda s:','.join(sorted({v for t in s.dropna() for v in t.split(',') if v})))
    summary_e0=summary[summary.comparison=='e0'].set_index(keys)
    assert len(absolute)==len(summary_e0)
    out=absolute.join(summary_e0[['n','saving_bps_low','saving_bps_high','saving_bps']],rsuffix='_paired',validate='one_to_one')
    assert np.max(np.abs(out.saving_bps-out.saving_bps_paired))<=TOL and out.n.sum()==len(q)
    out=out.reset_index()
    chosen=set(selection[selection.selected][KEY].itertuples(index=False,name=None))
    out['selected']=[t in chosen and mode=='normal' for t,mode in zip(out[KEY].itertuples(index=False,name=None),out.signal_mode)]
    out['execution']=[name(k,v) for k,v in zip(out.method_id,out.variant)]
    out['prediction']=out.source_kind.map({**{f'P{i}':v for i,v in enumerate(pr['IM'])},'none':'无预测','blind':'无预测重训','oracle':'理想信息','zero':'预测置零'})
    assert not out.prediction.isna().any()
    main=out[(out.signal_mode=='normal')&out.source_kind.isin(A.ORDINARY)]
    assert len(main[main.window.isin(['fixed','D6'])])==266
    if split==VALID:assert len(main)==2*(28+630)
    comparisons=summary[~summary.comparison.isin(['absolute','e0'])][keys+['comparison','n','saving_bps','saving_bps_low','saving_bps_high']]
    return out,comparisons


def export(product,run,out):
    r=Path('development/execution/runs')/f'execution_{run}_summary_{product}'
    p=run_path(product,run)
    m=read(r/'manifest.json')
    assert all(sha(Path(k))==v for k,v in m['sources'].items())
    assert all(m[k]==v for k,v in calendar(product,True).items())
    final=read(r/'complete.json')
    assert all(sha(r/k/'complete.json')==v for k,v in final['phases'].items())
    assert final['release']==sha(r/'audit/released.json')
    assert read(r/'audit/released.json')['inventory']==sha(r/'audit/disposable.json')
    released=read(r/'audit/disposable.json')
    assert all(not Path(path).exists() for path in released)
    reg=read(r/'registry.json')
    folds,devices=predictions(p,m,released)
    selection,lock=fits_and_lock(r,p,reg,m,released)
    ref=read(r/'references/pbo.json')
    assert ref['pool']==candidates(reg,set(lock['review_ids']),'IM')
    groups=ref['pool']['groups']
    record=dict(product=product,execution=r.name,prediction=p.name,folds=folds,devices=devices,
                complete=sha(r/'complete.json'),lock=sha(r/'review.lock.json'),splits={})
    out.mkdir(parents=True,exist_ok=True)
    persistent(out/'pool.json',[dict(execution=g['execution'],prediction=g['prediction'],window=g['window'],
                     specs=[{k:g['specs'][0][k] for k in ('method_id','variant','parameters')}]) for g in groups])
    selection.to_csv(out/'selection.csv',index=False)
    for split in SPLITS:
        d=out/split
        d.mkdir(exist_ok=True)
        daily,accuracy=audit_days(r,m,split)
        daily.to_csv(d/'days.csv',index=False)
        accuracy.to_csv(d/'accuracy.csv',index=False)
        metrics=record['splits'][split]=dict(days=len(daily),parents=int(daily.parents.sum()),skipped=int(daily.skipped_slots.sum()))
        if split==SPLITS[0]:continue
        strategies=[s for s in reg['strategies'] if split==VALID or s['strategy_id'] in set(lock['review_ids'])]
        metrics['strategies']=len(strategies)
        metrics['rows']=check_replay(r,split,strategies,daily)
        agg,contrasts=measures(r/'analysis'/split,split,strategies,metrics['parents'],selection)
        agg.to_csv(d/'metrics.csv',index=False)
        contrasts.to_csv(d/'contrasts.csv',index=False)
        result=verify(r,f'pbo/{split}')['result']
        assert result['groups']==133 and result['matched']==1636 and result['orders']==1636*metrics['parents']
        path=r/'pbo'/split
        metrics['checked']=verify_group(path,groups,dict(days=list(daily.day),splits=ref['splits'][split]))
        pd.read_parquet(path/'summary.parquet').to_csv(d/'summary.csv',index=False)
        pd.read_parquet(path/'winners.parquet',filters=[('axis','=','joint'),('blocks','=',10)]).to_csv(d/'joint.csv',index=False)
        persistent(d/'blocks.json',ref['splits'][split])
        print(product,split,metrics,flush=True)
    persistent(out/'audit.json',record)


if __name__=='__main__':
    run=sys.argv[1]
    for product in sys.argv[2:] or PRODUCTS:
        export(product,run,Path('development/report')/run/product)
