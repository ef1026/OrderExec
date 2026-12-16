#!/usr/bin/env python
"""Execute plan2 with frozen models; this entry point has no training command."""
import argparse
import json
import os
from pathlib import Path
import shutil
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from method.model_executor.core import ROOT,SOURCE,out,preflight,guard,dates,atomic_json
from common.artifacts import read_json,sha
from method.model_executor.scheduler import run_jobs
from method.model_executor.pipeline import prepare_day,replay_day
from method.model_executor.verification import verify,audit_split


def tasks(run,split,kind,fills=('queue','cross')):
    return [{'kind':kind,'symbol':s,'day':day,'split':split,**({'fill':fill} if fill else {})}
            for s,ds in dates(run,split).items() for day in ds for fill in (fills if kind=='replay' else (None,))]


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('command',choices=['preflight','verify','smoke','prepare','run','freeze','summarize','verify-delivery','worker'])
    p.add_argument('--run-id',required=True);p.add_argument('--source-run-id',default=SOURCE)
    p.add_argument('--split',choices=['execution_validation','final_evaluation','smoke']);p.add_argument('--fills',nargs='+',default=['queue','cross'],choices=['queue','cross'])
    p.add_argument('--task');p.add_argument('--resume',action='store_true')
    a=p.parse_args();run=a.run_id;base=out(run)
    if a.command=='preflight':result=preflight(run,a.source_run_id)
    elif a.command=='verify':result=verify(run)
    elif a.command=='worker':
        job=read_json(a.task);guard(run,job.get('split')=='final_evaluation')
        if job['kind']=='prepare':result=prepare_day(run,**{k:job[k] for k in ('symbol','day','split')})
        elif job['kind']=='replay':result=replay_day(run,**{k:job[k] for k in ('symbol','day','split','fill')})
        elif job['kind']=='statistics':
            from method.model_executor.statistics import summarize_part
            result=summarize_part(run,**{k:job[k] for k in ('symbol','split','fill')})
        else:raise ValueError(job)
    elif a.command=='smoke':
        guard(run);assert (base/'verification_complete.json').exists()
        smoke=run+'_smoke';sb=out(smoke)
        if not sb.exists():
            sb.mkdir(parents=True)
            for name in ('source_manifest.json','registry.json','data_manifest.json','code_manifest.json','config_snapshot.json','environment.json','verification_complete.json'):
                shutil.copy2(base/name,sb/name)
        guard(smoke)
        run_jobs(smoke,tasks(smoke,'smoke','prepare'))
        run_jobs(smoke,tasks(smoke,'smoke','replay'))
        result=audit_split(smoke,'smoke')
        atomic_json(base/'smoke_complete.json',{'identity':guard(run),'smoke_run':smoke,**result})
    elif a.command in ('prepare','run'):
        guard(run,a.split=='final_evaluation');assert a.split in ('execution_validation','final_evaluation')
        assert (base/'verification_complete.json').exists() and (base/'smoke_complete.json').exists()
        if a.command=='prepare':result=run_jobs(run,tasks(run,a.split,'prepare'))
        else:
            run_jobs(run,tasks(run,a.split,'prepare'))
            run_jobs(run,tasks(run,a.split,'replay',a.fills))
            result=audit_split(run,a.split)
    elif a.command=='freeze':
        ident=guard(run)
        assert (base/'execution_validation_complete.json').exists()
        path=base/'execution_frozen.json'
        if path.exists():raise FileExistsError(path)
        names=['source_manifest.json','registry.json','config_snapshot.json','data_manifest.json','code_manifest.json',
               'verification_complete.json','smoke_complete.json','execution_validation_complete.json','source_prediction_reproduction.json']
        atomic_json(path,{'identity':ident,'files':{n:sha(base/n) for n in names}})
        result={'frozen':True}
    elif a.command=='summarize':
        guard(run,True)
        jobs=[{'kind':'statistics','split':split,'symbol':sym,'fill':fill} for split in ('execution_validation','final_evaluation')
              for sym in ('IM','ETF') for fill in ('queue','cross')]
        for split in ('execution_validation','final_evaluation'):assert (base/f'{split}_complete.json').exists()
        run_jobs(run,jobs)
        from method.model_executor.reporting import report
        result=report(run)
    else:
        from method.model_executor.reporting import delivery
        result=delivery(run)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
