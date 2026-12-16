"""Compare frozen two-day neural probes beside the live core GPU workers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time


def initialize_worker(gpu):
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    slot=(multiprocessing.current_process()._identity[-1]-1)%2
    cores=set(range((160 if gpu==2 else 168)+4*slot,(160 if gpu==2 else 168)+4*slot+4))
    for thread in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(thread.name),cores)
        except ProcessLookupError:pass


def work(task):
    from development.predict.common.plan6_smoke import run_task
    return run_task(task)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root,run,source,output=(p.resolve() for p in (args.root,args.run,args.source,args.output))
    sys.path.insert(0,str(run/'source'))
    from development.predict.common.plan6_registry import NEURAL
    from development.predict.common.plan6_storage import digest,json_new,verify_partition
    import torch
    from development.predict.run_plan6 import verify_code
    code_hash=json.loads((run/'context.json').read_text())['code_hash']
    if verify_code(run)!=code_hash:raise ValueError('Formal frozen scientific source changed')
    tasks=[t for t in json.loads((source/'registry.json').read_text()) if t['mode']=='T1' and t['family'] in NEURAL]
    assert len(tasks)==12
    tasks=[{**t,'code_hash':code_hash,'output':str(output/'reference')} for t in tasks]
    output.mkdir(parents=True,exist_ok=False)
    context=multiprocessing.get_context('spawn')
    samples=[]
    try:
        # Establish sequential references with the CURRENT frozen scientific
        # source; do not reuse the old smoke code identity after later fixes.
        with ProcessPoolExecutor(1,mp_context=context,initializer=initialize_worker,initargs=(2,)) as reference:
            for task in tasks:
                reference.submit(work,task).result()
                print(json.dumps({'sequential_reference':task['family'],'symbol':task['symbol']}),flush=True)
        with ProcessPoolExecutor(2,mp_context=context,initializer=initialize_worker,initargs=(2,)) as gpu2, ProcessPoolExecutor(2,mp_context=context,initializer=initialize_worker,initargs=(6,)) as gpu6:
            pending={}
            for i,t in enumerate(tasks):
                physical=2 if i%2==0 else 6
                task={**t,'output':str(output/f'gpu{physical}')}
                pending[(gpu2 if physical==2 else gpu6).submit(work,task)]=(task,physical)
            while pending:
                done,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
                latest=sorted((run/'scheduling').glob('resources_*.jsonl'))[-1]
                for line in reversed(latest.read_text().splitlines()):
                    try:record=json.loads(line);break
                    except json.JSONDecodeError:continue
                samples.append({'time_ns':time.time_ns(),'formal_gpu_assignments':record['physical_gpu_assignment'],
                                'formal_worker_rss_bytes':record['observations']['worker_rss_sum_bytes'],
                                'engineering_processes':{'2':list(gpu2._processes),'6':list(gpu6._processes)}})
                for future in done:
                    task,physical=pending.pop(future);future.result()
                    print(json.dumps({'finished':task['family'],'symbol':task['symbol'],'physical_gpu':physical}),flush=True)
        comparisons=[]
        for i,t in enumerate(tasks):
            physical=2 if i%2==0 else 6
            before=Path(t['output'])/t['symbol']/t['family']/'T1'
            after=output/f'gpu{physical}'/t['symbol']/t['family']/'T1'
            a,b=verify_partition(before),verify_partition(after)
            assert a['identity']==b['identity']
            left=torch.load(before/a['attempt']/'model.pt',weights_only=True,map_location='cpu')['state_dict']
            right=torch.load(after/b['attempt']/'model.pt',weights_only=True,map_location='cpu')['state_dict']
            assert set(left)==set(right)
            for name in left:torch.testing.assert_close(left[name],right[name],rtol=0,atol=0)
            comparisons.append({'family':t['family'],'symbol':t['symbol'],'physical_gpu':physical,'all_state_tensors_exact':True})
        json_new(output/'observations.json',samples)
        json_new(output/'complete.json',{'passed':True,'comparisons':comparisons,'engineering_workers_per_gpu':2,
            'alongside_live_core_workers':True,'observations_sha256':digest(output/'observations.json'),
            'source_receipt_sha256':digest(source/'complete.json'),'probe_source_sha256':digest(__file__),
            'frozen_code_hash':code_hash,'fresh_sequential_references':True,
            'formal_training_settings_changed':False,'used_for_model_selection':False})
        print(json.dumps({'passed':True,'exact_neural_comparisons':len(comparisons)}),flush=True)
    except Exception as error:
        json_new(output/f'failure_{time.time_ns()}.json',{'exception':repr(error)})
        raise


if __name__=='__main__':main()
