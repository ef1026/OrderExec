"""Two strictly separated, in-sample execution days for end-to-end smoke and byte estimates."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_THREAD_LIMIT',
            'POLARS_MAX_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import argparse
import re
import shutil
import time
from . import signals,execution,storage
from .registry import calendar,registry,sha,digest,SYMBOLS
from ...common.partitions import write,publish,verify
from ...common.plan8_registry import read,module
from ...common.forecasts import parents
from ...common import ppo9
from development.predict import run_plan9 as forecast


def run(root,pr,sym,reg,dates,device):
    model=signals.load(pr,sym,'F1',device)
    def view(day,cases):
        data,audit=forecast.predict_day(model,day)
        write(root/'references'/sym/f'{day}.json',audit)
        return signals.decision_view(data,cases)
    days=dates['execution_fit'][sym][:2]
    print(sym,days,flush=True)
    _,train=parents(sym,days[0])
    public,cases=parents(sym,days[1])
    write(root/'parents'/sym/days[1]/'parents.json',public)
    first=view(days[0],train)
    second=view(days[1],cases)
    if first['ts'][-1]>=second['ts'][0]:
        raise ValueError('smoke overlap')
    methods=['maker_taker']+(['discrete_dp'] if sym=='IM' else [])
    for m in methods:
        key=f'fit/shared/{m}/{sym}'
        publish(root,key,dict(day=days[0]),lambda folder:module(m,'fit').collect(train,folder))
    p=signals.provider(sym,'P6_s0',[first])
    base=ppo9.prepare(train,p)
    strategy=[r for r in reg['strategies'] if r['symbol']==sym and r['window'] in (None,'D1')
              and r['source'] in ('P6_s0','none','zero') and r['policy_seed'] in (0,None)]
    selected = {r['fit_id'] for r in strategy if r['fit_id']}
    fits = {k:v for k,v in reg['fits'].items() if k in selected}
    artifacts = {}
    for key,item in fits.items():
        sample='maker_taker' if item['method_id']=='E7' else 'discrete_dp'
        def fit(folder):
            return execution.fit(item,folder,train,p,base,root/f'fit/shared/{sample}/{sym}',True)
        publish(root,item['folder'],dict(spec=item,smoke=True),fit)
        artifacts[key]=execution.load(root/item['folder'],item)
    print(sym,'fit',len(fits),'strategies',len(strategy),flush=True)
    def replay(folder):
        return execution.replay(folder,public['parents'],cases,second,strategy,lambda s:artifacts[s['fit_id']])
    rel=f'daily/smoke/{sym}/{days[1]}/batch_0001'
    t=time.monotonic()
    meta=publish(root,rel,dict(day=days[1],models=digest(sorted(artifacts))),replay)
    verify(root,rel)
    result=meta['result']
    array=storage.restore(root/rel,result,public['parents'],root.name,'smoke',
                          storage.KEYS+storage.FIELDS+storage.DIAGNOSTIC_COLS)
    if array.num_rows!=len(strategy)*len(cases)*2 or not array['is_bps'].null_count==0:
        raise ValueError('incomplete or null evaluations')
    return dict(strategies=len(strategy),fits=len(fits),rows=array.num_rows,seconds=time.monotonic()-t,
                bytes={k:v['bytes'] for k,v in meta['files'].items()})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run_id')
    ap.add_argument('predict_id')
    ap.add_argument('--device',default='cpu')
    a=ap.parse_args()
    for kind,rid in [('execution',a.run_id),('predict',a.predict_id)]:
        if not re.fullmatch(kind+r'_plan9_\d{8}_\d{2}_smoke',rid):
            raise ValueError('require a separate smoke run')
    if Path.cwd()!=Path(__file__).resolve().parents[4] or shutil.disk_usage('.').free<12*2**30:
        raise ValueError('smoke location or capacity')
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path('development/execution/runs')/a.run_id
    pr=Path('development/predict/runs')/a.predict_id
    verify(pr,'audit/forecast')
    c=calendar()
    if digest(c)!=digest({k:read(pr/'manifest.json')[k] for k in c}):
        raise ValueError('market data mismatch')
    reg=registry(digest(c))
    root.mkdir()
    inputs = dict(smoke=True,predict=a.predict_id,calendar=digest(c),registry=digest(reg),
                  source={str(f):sha(f) for f in Path('development/execution').rglob('*.py')
                          if 'runs' not in f.parts and not f.is_symlink()})
    write(root/'manifest.json',inputs)
    checks={}
    for sym in SYMBOLS:
        checks[sym]=run(root,pr,sym,reg,c['dates'],a.device)
        print(sym,checks[sym],flush=True)
    write(root/'complete.json',checks)


if __name__=='__main__':
    main()
