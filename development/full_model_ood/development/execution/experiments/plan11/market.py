"""One commodity per process. IM is the unchanged futures method key only."""
import os
from pathlib import Path
from dataclasses import replace
import json
import hashlib

PRODUCTS = {'AU':(0.02,1000),'AG':(1.,15)}
BOUNDS = ('2020-05-12','2021-04-01','2021-07-01','2021-10-01','2022-01-01',
          '2022-04-01','2022-07-01','2022-10-01','2023-01-01','2023-04-01','2023-07-01','2024-05-01')
SIZES = (218,60,64,61,58,59,65,60,59,59,202)
FOLDS = tuple(f'F{i}' for i in range(1,8))+('EVAL',)
WINDOWS = dict(D1=59,D2=119,D3=184,D4=243,D5=301,D6=426)
SESSIONS = (('09:30','10:15'),('10:30','11:30'),('13:30','15:00'))
GIB = 2**30


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def calendar(product,verify=False):
    rows=json.loads(Path('data/shfe.json').read_text())['products'][product]
    dates=sorted(rows)
    parts=[[d for d in dates if lo<=d<hi] for lo,hi in zip(BOUNDS,BOUNDS[1:])]
    if tuple(map(len,parts))!=SIZES or sum(parts,[])!=dates or rows[dates[0]].get('reason')!='no_previous_contract':
        raise ValueError('unexpected commodity calendar')
    if verify:
        for d in dates[1:]:
            r=rows[d]
            if not r['contract'].startswith(product) or sha(Path('data')/product/(d+'.parquet'))!=r['sha256']:
                raise ValueError((product,d))
    folds={}
    for i,f in enumerate(FOLDS):
        folds[f]=dict(train=sum(parts[:i+1],[]),valid=parts[i+1],output=parts[i+2] if i<7 else parts[9]+parts[10],
                      information_before=BOUNDS[i+2])
    fit=sum(parts[2:9],[])
    assert sum([folds[f]['output'] for f in FOLDS[:-1]],[])==fit and len(set(fit))==426
    return dict(product=product,template='IM',instrument=list(PRODUCTS[product]),folds={'IM':folds},
                dates={k:{'IM':v} for k,v in zip(('initial_train','initial_validation','execution_fit',
                       'execution_validation','historical_test'),(parts[0],parts[1],fit,parts[9],parts[10]))},
                windows=WINDOWS,data=sha('data/shfe.json'))


def configure(product):
    import evaluate
    from development.predict.common import market,plan6_features
    if os.environ.setdefault('ORDEREXEC_SHFE',product)!=product:
        raise RuntimeError('wrong commodity worker')
    tick,mult=PRODUCTS[product]
    market.TICK['IM']=tick
    plan6_features.MULTIPLIER['IM']=mult
    evaluate.INSTRUMENTS['IM']=replace(evaluate.INSTRUMENTS['IM'],tick=tick,multiplier=mult,
                                      sessions=SESSIONS,fee_bps=0.)
