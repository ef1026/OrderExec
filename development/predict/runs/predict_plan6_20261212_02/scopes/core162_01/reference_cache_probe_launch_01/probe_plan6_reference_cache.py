"""Compare bounded reuse with fresh loading on development-date fixtures only."""
import argparse
import gc
import os
from pathlib import Path
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','tools','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run,tools,output=(getattr(args,n).resolve() for n in ('run','tools','output'))
    sys.path.insert(0,str(tools/'source'))
    from run_plan6_reference_cache import CachedGroups,memory_status
    from plan6_retention import read,sha,new_json
    admission=read(run/'scheduling/admission.json');gpu=admission['gpu_index']
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize
    runner,strict,context=initialize(run)
    resource=read_latest(run)
    if sum(index==gpu for index in resource['physical_gpu_assignment'].values())>=4:
        raise RuntimeError('No verified GPU concurrency slot available for the replay probe')
    total,available=runner.host_memory()
    if available-32*1024**3<.2*total or not runner.gpu_available(gpu,8*1024**3):
        raise MemoryError('Replay probe lacks host/GPU headroom')
    from development.predict.common import plan6_model_io,plan6_legacy
    from development.predict.common.plan6_predict import materialize_outputs,output_hashes
    from development.predict.common.plan6_neural import seed_everything
    from development.predict.common.plan6_registry import NEURAL
    engineering=Path(context['cache_run']);fixture=engineering/'audit/memory_predictions_01'
    cases=read(fixture/'complete.json')['cases'];assert len(cases)==14
    allowed={str(fixture/'models'/c['task_id']/'outer_refit'):sha(fixture/'models'/c['task_id']/'outer_refit/complete.json') for c in cases}
    original=plan6_model_io.FrozenGroup;cache=CachedGroups(original,allowed);checks=[]
    output.mkdir(parents=True,exist_ok=False)
    try:
        for case in cases:
            folder=fixture/'models'/case['task_id']/'outer_refit';meta=strict(folder)
            task=read(folder/meta['attempt']/'members.json')['task']
            dates=sorted(p.name for p in (fixture/'predictions'/case['task_id']/'engineering_evaluation'/case['symbol']).iterdir() if (p/'complete.json').exists())
            assert len(dates)==2 and max(dates)<='2024-12-31'
            device='cuda:0' if task['family'] in NEURAL else 'cpu'
            probe_context={**context,'smoke':True,'device':device}
            for day in dates+list(reversed(dates)):
                seed_everything(task['seed']);group=original(folder,device)
                _,raw,_=materialize_outputs(probe_context,task,day,group);expected=output_hashes(raw)
                del raw,group;gc.collect()
                seed_everything(task['seed']);group=cache(folder,device)
                _,raw,_=materialize_outputs(probe_context,task,day,group);actual=output_hashes(raw)
                assert actual==expected,(task['task_id'],day)
                del raw,group
            checks.append({**{k:case[k] for k in ('task_id','family','symbol','mode')},'days':dates,'calls':4,'hashes_exact':True})
            print({'verified_groups':len(checks),'expected':14},flush=True)
        group_counts={'constructor_calls':cache.loads,'cache_hits':cache.hits,'evictions':cache.evictions};cache.clear()
        assert group_counts['constructor_calls']==14 and group_counts['cache_hits']==42
        source=engineering/'audit/memory_legacy_01';tasks=read(source/'registry.json');inventory=read(source/'inventory.json')
        periods={}
        for symbol in ('IM','ETF'):
            task=next(t for t in tasks if t['symbol']==symbol)
            splits={p.name:sorted(d.name for d in (p/symbol).iterdir() if (d/'complete.json').exists())
                    for p in (source/'predictions'/task['task_id']).iterdir()}
            assert all(len(ds)==2 and max(ds)<='2024-12-31' for ds in splits.values())
            periods[symbol]=splits
        comparisons=[]
        for name in ('fresh','cached'):
            target=output/name;target.mkdir()
            for part in ('models','predictions','scales'):(target/part).symlink_to(source/part,target_is_directory=True)
            probe_context={**context,'output_run':str(target),'smoke':True}
            mapping={}
            for task in tasks:
                pdir=next((source/'predictions'/task['task_id']).glob('*/*/*/complete.json'))
                stage=read(pdir)['identity']['stage'];folder=target/'models'/task['task_id']/stage
                mapping[str(folder)]=sha(folder/'complete.json')
            calls=[]
            def fresh(folder,device='cpu',identity=None):
                calls.append(str(folder));return original(folder,device,identity)
            reuse=CachedGroups(original,mapping)
            plan6_model_io.FrozenGroup=fresh if name=='fresh' else reuse
            started=time.monotonic()
            result=plan6_legacy.evaluate_references(probe_context,tasks,periods,inventory)
            meta=strict(target/'metrics/legacy_comparison');base=target/'metrics/legacy_comparison'/meta['attempt']
            values={key:read(base/(key+'.json')) for key in ('comparisons','summaries','interpretation')}
            comparisons.append({'kind':name,'values':values,'loads':len(calls) if name=='fresh' else reuse.loads,
                'hits':reuse.hits,'elapsed_seconds':time.monotonic()-started,'comparisons':result['comparisons']})
            plan6_model_io.FrozenGroup=original;reuse.clear()
        assert comparisons[0]['values']==comparisons[1]['values']
        assert comparisons[0]['loads']==8 and comparisons[1]['loads']==4 and comparisons[1]['hits']==4
        for folder,expected in allowed.items():
            assert sha(Path(folder)/'complete.json')==expected
            group=original(folder);del group
        new_json(output/'complete.json',{'passed':True,'source_manifest_sha256':sha(tools/'source_manifest.json'),
            'probe_source_sha256':sha(__file__),'scientific_code_hash':context['code_hash'],'new_training':0,
            'historical_review_dates_read':False,'model_groups':14,'prediction_checks':checks,'group_cache_counts':group_counts,
            'common_sample_pipeline':[ {k:v for k,v in r.items() if k!='values'} for r in comparisons],
            'common_sample_comparisons_and_summaries_exact':True,'original_models_reverified':True,
            'peak_rss_bytes':memory_status()['VmHWM'],'formal_coverage_credit':0})
        print({'passed':True,'model_groups':14,'raw_prediction_checks':56,'common_comparisons':16},flush=True)
    except Exception as error:
        new_json(output/f'failure_{time.time_ns()}.json',{'error':repr(error),'verified_groups':len(checks),'formal_models_not_changed':True});raise
    finally:
        plan6_model_io.FrozenGroup=original;cache.clear()


def read_latest(run):
    import json
    path=sorted((run/'scheduling').glob('resources_*.jsonl'))[-1]
    for line in reversed(path.read_text().splitlines()):
        try:return json.loads(line)
        except json.JSONDecodeError:pass
    raise ValueError('No resource observation available')


if __name__=='__main__':main()
