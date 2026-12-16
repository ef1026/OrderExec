"""Eight prespecified historical comparisons for the four selected configurations."""
import json
from pathlib import Path

from .plan6_core_final import final_entries
from .plan6_core_selection import candidate_key
from .plan6_comparison import read_metrics,compare_family,comparison_rows,require_paired
from .plan6_metrics import bootstrap_indices,holm
from .plan6_storage import PartitionWriter,digest,fingerprint,json_new,verify_partition


def analyze_final(run):
    from ..run_plan6 import validate_completed,verify_static,verify_code,verify_environment
    run=Path(run);verify_static(run);verify_environment(run/'environment.json')
    context=json.loads((run/'context.json').read_text())
    if verify_code(run)!=context['code_hash']:raise ValueError('Frozen comparison source changed')
    tasks=[e['task'] for e in final_entries(run)]
    if len(tasks)!=14 or not all(validate_completed(run,context,t) for t in tasks):
        raise ValueError('Comparisons require all fourteen verified final tasks')
    sources={t['task_id']:digest(run/'completed'/f"{t['task_id']}.json") for t in tasks}
    identity={'selection_lock_sha256':digest(run/'selection.lock.json'),'code_hash':context['code_hash'],
              'completed_receipts':sources,'bootstrap_draws':2000,'seed':0,'block':5,
              'scope':'final14','primary_test_family_size':8,'operational_source_sha256':digest(__file__)}
    folder=run/'metrics/core_final_comparison'
    if (folder/'complete.json').exists():return verify_partition(folder,identity)
    with PartitionWriter(folder,identity) as writer:
        tests,all_rows,all_scores,summaries=[],[],[],[]
        for symbol in ('IM','ETF'):
            reference=next(t for t in tasks if t['symbol']==symbol and t['purpose']=='reference')
            routes=sorted({candidate_key(t) for t in tasks if t['symbol']==symbol and t['purpose']=='mean'})
            if len(routes)!=2:raise ValueError('Expected two distinct selected configurations per symbol')
            for split in ('historical_2025','historical_2026'):
                baseline,base_meta,baseline_hash=read_metrics(run,reference,split)
                scale=base_meta['evaluation_scale'];indices=bootstrap_indices(len(baseline));blocks=bootstrap_indices(len(baseline),block=5)
                sample_id=fingerprint({'symbol':symbol,'split':split,
                    'days':[{k:d[k] for k in ('day','key_hash','count','ready_count')} for d in baseline]})
                writer.npz(f'resamples_{symbol}_{split}.npz',{'daily':indices,'block_5':blocks})
                for route in routes:
                    chosen=sorted([t for t in tasks if candidate_key(t)==route and t['purpose']=='mean'],key=lambda t:t['seed'])
                    if [t['seed'] for t in chosen]!=[0,1,2]:raise ValueError('Incomplete configuration seeds')
                    data=[read_metrics(run,t,split) for t in chosen]
                    if any(meta['evaluation_scale']!=scale for _,meta,_ in data):raise ValueError('Evaluation scales differ')
                    result=compare_family([d for d,_,_ in data],baseline,scale,indices,blocks)
                    label={'symbol':symbol,'split':split,'family':route[1],'mode':route[2],'window':route[3],
                           'configuration_id':'/'.join(route),'sample_set_id':sample_id}
                    result.update(**label,model_metric_sha256={t['task_id']:item[2] for t,item in zip(chosen,data)},
                                  baseline_metric_sha256=baseline_hash,evaluation_scale=scale)
                    name=f'{symbol}_{split}_{route[1]}_{route[2]}_{route[3]}.json';json_new(writer.path/name,result)
                    primary=result['baselines']['P2_ridge']['family_daily']
                    tests.append({**label,'result_file':name,'p_raw':primary['one_sided_centered_p'],
                                  'improvement_S':primary['improvement_S']})
                    rows,scores=comparison_rows(symbol,split,route[1],chosen,reference,sample_id,result)
                    all_rows.extend({**r,**label} for r in rows);all_scores.extend({**r,**label} for r in scores)
                for task in (t for t in tasks if t['symbol']==symbol):
                    days,meta,source=read_metrics(run,task,split)
                    if meta['evaluation_scale']!=scale:raise ValueError('Ancillary scales differ')
                    require_paired(days,baseline)
                    summaries.append({'task':task,'split':split,'metric_sha256':source,'summary':meta['summary'],
                                      'sample_set_id':sample_id})
        adjusted=holm([t['p_raw'] for t in tests],family_size=8)
        adjusted['reject_005']=[bool(value) for value in adjusted['reject_005']]
        for test,p,reject in zip(tests,adjusted['adjusted_p'],adjusted['reject_005'],strict=True):
            test.update(p_holm=p,reject_005=reject)
        json_new(writer.path/'primary_tests_8.json',{'tests':tests,'holm':adjusted,
            'intervals_are_pointwise_not_simultaneous':True,'historically_exposed_periods':True,
            'zero_comparisons_secondary':True,'selection_based_only_on_development':True})
        json_new(writer.path/'horizon_comparisons.json',all_rows)
        json_new(writer.path/'score_comparisons.json',all_scores)
        json_new(writer.path/'all_final_summaries.json',summaries)
        return writer.commit({'primary_tests':len(tests),'horizon_rows':len(all_rows),'score_rows':len(all_scores),
                              'final_tasks':14,'delivery_complete':False})


def benchmark_final(run):
    """Keep the frozen measurement implementation, validate this scope's 14 models."""
    import os
    from .plan6_latency import measure_task,WARMUP,REPETITIONS,BATCHES
    from .plan6_registry import NEURAL
    from ..run_plan6 import validate_completed,host_memory,gpu_available
    run=Path(run);context=json.loads((run/'context.json').read_text());admission=json.loads((run/'scheduling/admission.json').read_text())
    tasks=[e['task'] for e in final_entries(run)]
    if not all(validate_completed(run,context,t) for t in tasks):raise ValueError('Incomplete final task before latency audit')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(admission['gpu_index']),CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    manifests={}
    for task in tasks:
        total,available=host_memory();gpu=task['family'] in NEURAL
        if available-32*1024**3<.2*total:raise RuntimeError('Insufficient RAM for latency probe')
        if gpu and not gpu_available(admission['gpu_index'],admission['gpu_reservation_bytes']):raise RuntimeError('Insufficient GPU headroom')
        measure_task(context,task,'final_fit',context['calendars'][task['symbol']][0],'cuda:0' if gpu else 'cpu')
        manifests[task['task_id']]=digest(run/'audit/latency'/task['task_id']/'complete.json')
    result={'passed':len(manifests)==14,'scope':'final14','models':manifests,
            'selection_lock_sha256':digest(run/'selection.lock.json'),'formal_labels_read_by_benchmark':False,
            'warmup':WARMUP,'repetitions':REPETITIONS,'batches':list(BATCHES),'measurement_implementation_unchanged':True}
    path=run/'audit/core_latency_complete.json'
    if path.exists():
        if json.loads(path.read_text())!=result:raise ValueError('Latency receipt changed')
    else:json_new(path,result)
    return result
