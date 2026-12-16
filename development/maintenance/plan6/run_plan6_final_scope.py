"""Explicit core-scope adapter; frozen fitting and evaluation functions are unchanged."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--core-scope',type=Path)
    parser.add_argument('--action',choices=('prepare','probe','schedule','worker','compare','references','latency'),required=True)
    parser.add_argument('--task')
    args=parser.parse_args()
    run,scope=args.run.resolve(),args.scope.resolve()
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize,load_file
    from plan6_retention import read,sha,new_json
    old,strict,context=initialize(run)
    old.verify_environment(run/'environment.json')
    for name,expected in read(scope/'source_manifest.json').items():
        if sha(scope/'source'/name)!=expected:raise ValueError('Final operational source changed')
    load_file('development.predict.common.plan6_core_selection',scope/'source/plan6_core_selection.py')
    core=load_file('development.predict.common.plan6_core_final',scope/'source/plan6_core_final.py')
    import development.predict.common.plan6_final as frozen
    import development.predict.run_plan6 as scientific_runner
    # Only registry admission changes. Frozen work_final continues to use the
    # original fit_group/evaluate_group, dates, numerical precision and receipts.
    frozen.final_entries=core.final_entries
    evidence=scope/'consumers';evidence.mkdir(exist_ok=True)
    new_json(evidence/f'{time.time_ns()}_{os.getpid()}.json',{'action':args.action,'task':args.task,
        'scope_source_sha256':sha(scope/'source_manifest.json'),'scientific_code_hash':context['code_hash'],
        'registry_validation_adapter':str(scope/'source/plan6_core_final.py'),
        'fit_and_evaluation_source_unchanged':True})
    if args.action=='worker':
        sys.argv=[sys.argv[0],'worker','--run',str(run),'--phase','final','--task',args.task]
        scientific_runner.main()
    elif args.action=='schedule':
        runner=load_file('development.predict.core_final_runner',scope/'source/run_plan6.py')
        runner.verify_partition=old.verify_partition;runner.resource_observations=old.resource_observations
        runner.schedule(run,phase='final',core_scope=scope)
    elif args.action=='probe':
        draft=read(run/'selection.json')
        entry=next(e for e in draft['final_groups'] if e['task']['task_id']==args.task)
        result=frozen.combination_probe(context,entry['task'])
        path=run/'audit/final_combo_probe_01/results'/f'{args.task}.json'
        if path.exists():
            if read(path)!=result:raise ValueError('Probe result changed')
        else:new_json(path,result)
    elif args.action in ('compare','references','latency'):
        comparison=load_file('development.predict.common.plan6_core_comparison',scope/'source/plan6_core_comparison.py')
        if args.action=='compare':comparison.analyze_final(run)
        elif args.action=='latency':comparison.benchmark_final(run)
        else:
            from development.predict.common.plan6_legacy import analyze_references
            analyze_references(run)
    else:
        if args.core_scope is None:raise ValueError('Core selection scope is required')
        selector=load_file('core_final_selection_verifier',scope/'source/select_plan6_core.py')
        from development.predict.common import plan6_core_selection
        selector.select(run,args.core_scope.resolve(),old,context,plan6_core_selection)
        draft=core.build_draft(run,args.core_scope.resolve(),old,context)
        output=run/'audit/final_combo_probe_01';(output/'results').mkdir(parents=True,exist_ok=True)
        identity={'selection_draft_sha256':sha(run/'selection.json'),'code_hash':context['code_hash'],
                  'smoke':True,'scope':'final14','dates':{s:context['calendars'][s][:2] for s in ('IM','ETF')}}
        if (output/'identity.json').exists():
            if read(output/'identity.json')!=identity:raise ValueError('Final probe identity changed')
        else:new_json(output/'identity.json',identity)
        from development.predict.common.plan6_registry import NEURAL
        admission=read(run/'scheduling/admission.json')
        for entry in draft['final_groups']:
            task=entry['task'];gpu=task['family'] in NEURAL
            total,available=old.host_memory()
            if available-64*1024**3<.2*total:raise RuntimeError('Insufficient RAM for final interface probe')
            if gpu and not old.gpu_available(admission['gpu_index'],admission['gpu_reservation_bytes']):
                raise RuntimeError('Insufficient GPU headroom for final interface probe')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(admission['gpu_index']) if gpu else '',
                 'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}
            with (output/f"probe_{task['task_id']}_{time.time_ns()}.log").open('x') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--action','probe','--run',str(run),
                                '--scope',str(scope),'--task',task['task_id']],env=env,cwd=run/'source',
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        results=[read(output/'results'/f"{e['task']['task_id']}.json") for e in draft['final_groups']]
        for result in results:
            path=output/'models'/result['task_id']/'inner_fit'
            if sha(path/'complete.json')!=result['manifest_sha256']:raise ValueError('Final interface model changed')
            strict(path)
        verification={'passed':len(results)==14,'results':results,'failures':[],
                      'selection_unchanged_by_probe_metrics':True,'scope':'final14'}
        if (output/'complete.json').exists():
            if read(output/'complete.json')!=verification:raise ValueError('Final interface verification changed')
        else:new_json(output/'complete.json',verification)
        lock={**draft,'interface_probe_sha256':sha(output/'complete.json')}
        if (run/'selection.lock.json').exists():
            if read(run/'selection.lock.json')!=lock:raise ValueError('Final selection lock changed')
        else:new_json(run/'selection.lock.json',lock)
        core.prepare_final(context)
        registry=[entry['task'] for entry in core.final_entries(run)]
        stage={'scope':'final14','selection_lock_sha256':sha(run/'selection.lock.json')}
        for name,value in (('registry.json',registry),('stage.json',stage)):
            if (scope/name).exists():
                if read(scope/name)!=value:raise ValueError('Final scheduling registry changed')
            else:new_json(scope/name,value)
        print(json.dumps({'passed':True,'final_groups':14,'historical_data_used_for_selection':False}),flush=True)


if __name__=='__main__':main()
