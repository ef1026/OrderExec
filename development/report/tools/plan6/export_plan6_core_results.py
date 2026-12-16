"""Export the complete Section 22 study without changing selection or statistics."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys


def study_registry(original,core,selection):
    by_id={t['task_id']:t for t in original}
    supplemental=selection['supplemental_registry']
    tasks=core+supplemental
    if (len(core)!=162 or len(supplemental)!=24 or len({t['task_id'] for t in tasks})!=186
            or any(by_id.get(t['task_id'])!=t for t in tasks)):
        raise ValueError('Study must contain 162 core and 24 unchanged supplemental identities')
    return tasks


def write_csv(path,rows):
    if not rows:raise ValueError('Empty comparison table')
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def neural_design(task,contract,history):
    """Resolve effective groups from the frozen factory; no fit or inference."""
    import torch
    import inspect
    from development.predict.common.plan6_storage import digest
    from development.predict.common.plan6_neural import build,optimizer
    horizon=contract['horizon_index']
    outputs=6 if horizon is None else 5 if task['mode']=='T3' else 3 if task['mode']=='T4' else 1
    model=build(task['family'],task['input_dim'],12 if task['symbol']=='IM' else 28,outputs,task['config'])
    opt,names=optimizer(model,task['config'])
    if repr(model)!=history['architecture'] or names!=history['decay_groups']:
        raise ValueError('Frozen architecture or decay membership differs from the trained record')
    if sum(p.numel() for p in model.parameters())!=history['parameter_count']:
        raise ValueError('Resolved architecture parameter count differs')
    by_id={id(p):name for name,p in model.named_parameters()}
    groups=[{**{k:list(v) if isinstance(v,tuple) else v for k,v in group.items() if k!='params'},
             'parameter_names':[by_id[id(p)] for p in group['params']]} for group in opt.param_groups]
    layers=[];dropouts={};definition_paths={Path(inspect.getsourcefile(optimizer))}
    for name,module in model.named_modules():
        layers.append({'name':name or '<root>','class':type(module).__name__,'settings':module.extra_repr()})
        for cls in type(module).__mro__:
            if cls.__module__.startswith('development.predict.'):
                definition_paths.add(Path(inspect.getsourcefile(cls)))
        if isinstance(module,torch.nn.modules.dropout._DropoutNd):dropouts[name]={'p':module.p,'kind':'dropout_module'}
        elif isinstance(module,(torch.nn.RNNBase,torch.nn.MultiheadAttention)):
            dropouts[name]={'p':float(module.dropout),'kind':'internal_dropout'}
    return {'layers':layers,'dropout_settings':dropouts,'no_dropout_present':not dropouts,
            'effective_optimizer_parameter_groups':groups,
            'functional_operations_and_inheritance_sources':{
                str(path):{'sha256':digest(path),'source':path.read_text()} for path in sorted(definition_paths)},
            'saved_optimizer_defaults_are_not_effective_group_overrides':True,
            'source':'frozen model/optimizer factory, verified against saved architecture, parameter count and named groups',
            'new_training_or_inference':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run,scope,output=(p.resolve() for p in (args.run,args.scope,args.output))
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize,load_file
    from plan6_retention import read,sha,new_json
    runner,strict,context=initialize(run);runner.verify_environment(run/'environment.json')
    final_scope=scope/'final14_01'
    for name,expected in read(final_scope/'source_manifest.json').items():
        if sha(final_scope/'source'/name)!=expected:raise ValueError('Scoped final source changed')
    cs=load_file('development.predict.common.plan6_core_selection',final_scope/'source/plan6_core_selection.py')
    cf=load_file('development.predict.common.plan6_core_final',final_scope/'source/plan6_core_final.py')
    final=[entry['task'] for entry in cf.final_entries(run)]
    original=read(run/'registry.json');core=read(scope/'registry.json');selection=read(scope/'selection.json')
    if core!=cs.core_registry(original):raise ValueError('Core registry differs from approved scope')
    development=study_registry(original,core,selection)
    completed=read(final_scope/'computational_phases_complete.json')
    if not completed['passed'] or completed['development_groups']!=186 or completed['final_groups']!=14:
        raise ValueError('Historical computation phases are not complete')
    lock=read(run/'selection.lock.json')
    receipts={}
    for task in development+final:
        key=task['task_id']
        if not runner.validate_completed(run,context,task):raise ValueError('Incomplete task: '+key)
        receipts[key]=sha(run/'completed'/f'{key}.json')
        if task['fold']!='final' and receipts[key]!=lock['completed_receipts'][key]:
            raise ValueError('Development completion changed after selection')
    if len(final)!=14 or len(receipts)!=200:raise ValueError('Expected 200 distinct study groups')
    for key,path in (('final_comparison_sha256','metrics/core_final_comparison/complete.json'),
                     ('legacy_comparison_sha256','metrics/legacy_comparison/complete.json'),
                     ('latency_sha256','audit/core_latency_complete.json')):
        if sha(run/path)!=completed[key]:raise ValueError('Downstream evidence changed')
    from development.predict.common.plan6_comparison import read_metrics,require_paired
    from development.predict.common.plan6_registry import NEURAL
    from development.predict.common.plan6_storage import fingerprint
    # Existing report-only helpers are reused with explicit scoped identities.
    root=Path(context['root']);sys.path.insert(0,str(root))
    from development.report.export_plan6_final_inventory import model_members
    from development.report.export_plan6_diagnostics import monthly_diagnostics,paired_daily_diagnostics
    from development.report.export_plan6_acceptance import evaluate_family,route_evidence
    helper_paths=[root/'development/report'/n for n in ('export_plan6_final_inventory.py','export_plan6_diagnostics.py',
                  'export_plan6_acceptance.py','export_plan6_figures.py')]
    output.mkdir(parents=True,exist_ok=False)
    new_json(output/'selection.json',selection);new_json(output/'selection.lock.json',lock)
    core_ids={t['task_id'] for t in core};supp_ids={t['task_id'] for t in development}-core_ids
    with (output/'original_scope_ledger.jsonl').open('x') as stream:
        for task in original:
            key=task['task_id'];path=run/'completed'/f'{key}.json'
            status='core162' if key in core_ids else 'supplemental24' if key in supp_ids else 'not_requested_after_scope_change'
            stream.write(json.dumps({'task':task,'current_scope_status':status,
                'existing_receipt_sha256':sha(path) if path.exists() else None,
                'verified_for_current_study':key in receipts})+'\n')
    sources,fit_counts,artifact_index,contracts={},Counter(),{},Counter()
    with (output/'model_parameters.jsonl').open('x') as stream:
        for task in development+final:
            for stage in (('final_fit',) if task['fold']=='final' else ('inner_fit','outer_refit')):
                for row in model_members(run,task,stage):
                    member=run/'models'/task['task_id']/stage/row['member'];meta=read(member/'complete.json')
                    folder=member/meta['attempt']
                    row['parameters_and_full_training_curves']=read(folder/'parameters_history.json')
                    row['preprocessing_and_input_columns']=read(folder/'preprocessing.json')
                    if task['family'] in NEURAL:
                        row['resolved_neural_design']=neural_design(task,row['model_contract'],row['parameters_and_full_training_curves'])
                    row.pop('parameters');row.pop('curve_policy')
                    row['storage_state']='evaluated_weights_retired' if (run/'retention/tasks'/task['task_id']/'complete.json').exists() else 'retained'
                    for name,item in row['artifacts'].items():
                        item['retained']=Path(item['path']).is_file();artifact_index[item['path']]=item
                        if not item['retained'] and (name not in ('model.pt','models.joblib') or row['storage_state']!='evaluated_weights_retired'):
                            raise ValueError('Unexplained missing model artifact')
                    if not row['reload_exact']:raise ValueError('Model did not pass reload check')
                    fit_counts['final' if task['fold']=='final' else 'development']+=row['actual_fit_count']
                    contracts[stage]+=1;stream.write(json.dumps(row,allow_nan=False)+'\n')
    new_json(output/'artifact_index.json',artifact_index)
    development_rows=[]
    for task in development:
        days,meta,source=read_metrics(run,task,'outer_eval')
        sources[task['task_id']+'/outer_eval']=source
        development_rows.append({'task':task,'summary':meta['summary'],'metric_sha256':source,
            'evaluation_days':len(days),'evaluation_scale':meta['evaluation_scale'],
            'sample_set_id':fingerprint([(d['day'],d['key_hash'],d['count']) for d in days]),
            'causal_ready_count':sum(d['ready_count'] for d in days),'evaluation_kind':'quantile_only' if task['mode']=='T4' else 'mean'})
    new_json(output/'development_results.json',development_rows)
    development_csv=[]
    for row in development_rows:
        task,summary=row['task'],row['summary'];mean=summary.get('mean',{})
        development_csv.append({**{k:task[k] for k in ('task_id','symbol','family','mode','window','fold','seed')},
            'evaluation_kind':row['evaluation_kind'],'S':mean.get('S'),'zero_S':summary['zero']['S'],
            **{f'mse_h{i}':mean.get('mse',[None]*6)[i] for i in range(6)},'metric_sha256':row['metric_sha256']})
    write_csv(output/'development_results.csv',development_csv)
    comparison_folder=run/'metrics/core_final_comparison';comparison=runner.verify_partition(comparison_folder)
    if comparison['primary_tests']!=8 or comparison['horizon_rows']!=288 or comparison['score_rows']!=48:
        raise ValueError('Scoped comparison coverage differs')
    tests=read(comparison_folder/comparison['attempt']/'primary_tests_8.json')
    new_json(output/'primary_tests_8.json',tests)
    results=[read(comparison_folder/comparison['attempt']/t['result_file']) for t in tests['tests']]
    new_json(output/'final_comparisons.json',results)
    for name in ('horizon_comparisons','score_comparisons','all_final_summaries'):
        rows=read(comparison_folder/comparison['attempt']/(name+'.json'));new_json(output/(name+'.json'),rows)
        if name!='all_final_summaries':write_csv(output/(name+'.csv'),rows)
    entries=cf.final_entries(run);acceptance=[]
    for entry in (e for e in entries if e['task']['purpose']=='mean' and e['task']['seed']==0):
        task=entry['task'];key=cs.candidate_key(task)
        route,identity=route_evidence(run,development,entry)
        identity['interpretation']='The 2/3-fold criterion uses all three seeds of the exact selected P2/A/mode/window configuration; it does not trigger reselection.'
        periods={r['split']:r for r in results if cs.candidate_key(r)==key}
        primary={t['split']:t for t in tests['tests'] if cs.candidate_key(t)==key}
        acceptance.append({**evaluate_family(task['symbol'],task['family'],periods,primary,route),**identity,
                           'mode':task['mode'],'window':task['window'],'configuration_id':'/'.join(key)})
    if len(acceptance)!=4:raise ValueError('Expected four candidate acceptance records')
    new_json(output/'acceptance.json',acceptance)
    audited={(r['symbol'],r['day']):r for r in map(json.loads,(run/'data_days.jsonl').read_text().splitlines())}
    monthly,coverage=[],[]
    with (output/'paired_daily.jsonl').open('x') as stream:
        for task in final:
            reference=next(t for t in final if t['symbol']==task['symbol'] and t['purpose']=='reference')
            for split in ('historical_2025','historical_2026'):
                days,meta,source=read_metrics(run,task,split);baseline,bmeta,bhash=read_metrics(run,reference,split)
                require_paired(days,baseline)
                if meta['evaluation_scale']!=bmeta['evaluation_scale']:raise ValueError('Diagnostic scales differ')
                scale=meta['evaluation_scale'];sources[task['task_id']+'/'+split]=source
                label={**{k:task[k] for k in ('task_id','symbol','family','mode','window','seed','purpose')},'split':split}
                monthly.extend({**label,**m} for m in monthly_diagnostics(days,scale))
                ready=sum(d['ready_count'] for d in days)
                total=sum(sum(s['rows'] for s in audited[(task['symbol'],d['day'])]['sessions']) for d in days)
                if not 0<ready<=total:raise ValueError('Invalid causal coverage denominator')
                coverage.append({**label,'session_snapshot_denominator':total,'causal_ready_count':ready,
                    'causal_ready_fraction':ready/total,'valid_label_count':[sum(d['count'][h] for d in days) for h in range(6)],
                    'complete_label_count':sum(d['complete_count'] for d in days),
                    'sample_set_id':fingerprint([(d['day'],d['key_hash'],d['count']) for d in days])})
                for day in paired_daily_diagnostics(days,baseline,scale):
                    stream.write(json.dumps({**label,**day,'baseline_metric_sha256':bhash},allow_nan=False)+'\n')
    new_json(output/'monthly.json',monthly);new_json(output/'coverage.json',coverage)
    latency=read(run/'audit/core_latency_complete.json');timings=[]
    if not latency['passed'] or set(latency['models'])!={t['task_id'] for t in final}:raise ValueError('Incomplete latency coverage')
    for task in final:
        folder=run/'audit/latency'/task['task_id']
        if sha(folder/'complete.json')!=latency['models'][task['task_id']]:raise ValueError('Latency source changed')
        meta=runner.verify_partition(folder);timings.append(read(folder/meta['attempt']/'timings.json'))
    new_json(output/'latency.json',timings)
    legacy=run/'metrics/legacy_comparison';meta=runner.verify_partition(legacy)
    for name in ('comparisons','summaries','interpretation'):
        new_json(output/('legacy_'+name+'.json'),read(legacy/meta['attempt']/(name+'.json')))
    failures=[]
    for kind in ('models','metrics','predictions'):
        for pattern in ('failure.json','abandoned_writer_*.json'):
            for path in sorted((run/kind).rglob(pattern)):
                failures.append({'path':str(path),'sha256':sha(path),'record':read(path)})
    new_json(output/'failed_and_interrupted_attempts.json',failures)
    resources=[]
    for path in sorted((run/'scheduling').glob('resources_*.jsonl')):
        peak_rss=peak_active=records=0;minimum_free=None
        for line in path.read_text().splitlines():
            row=json.loads(line);records+=1
            peak_rss=max(peak_rss,row.get('observations',{}).get('worker_rss_sum_bytes',0))
            peak_active=max(peak_active,len(row['active']))
            minimum_free=row['data1_free_bytes'] if minimum_free is None else min(minimum_free,row['data1_free_bytes'])
        resources.append({'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size,'observations':records,
                          'observed_peak_worker_rss_bytes':peak_rss,'observed_peak_active_tasks':peak_active,
                          'minimum_observed_data1_free_bytes':minimum_free,'is_capacity_upper_bound':False})
    new_json(output/'resource_history.json',resources)
    new_json(output/'reproducibility.json',{'context':context,'environment':read(run/'environment.json'),
        'scientific_code_manifest':read(run/'code_manifest.json'),'scientific_source_root':str(run/'source'),
        'core_scope_source_manifest':read(scope/'source_manifest.json'),
        'final_scope_source_manifest':read(final_scope/'source_manifest.json'),
        'retention_policy':read(run/'retention/policy.json'),'selection_requires_original_core_receipts':True,
        'original_registry_sha256':sha(run/'registry.json'),'current_plan_sha256':sha(root/'plan/plan6.md'),
        'frozen_plan_sha256':sha(run/'plan6_snapshot.md'),'seed_alone_does_not_guarantee_cross_environment_bitwise_reproduction':True})
    new_json(output/'complete.json',{'passed':True,'core_groups':162,'supplemental_groups':24,'final_groups':14,
        'original_registry_groups':len(original),'not_requested_original_groups':len(original)-186,
        'fit_counts':dict(fit_counts),'model_members_by_stage':dict(contracts),'all_completed_receipts':receipts,
        'source_metric_manifests':sources,'final_comparison_sha256':sha(comparison_folder/'complete.json'),
        'selection_lock_sha256':sha(run/'selection.lock.json'),'source_sha256':sha(__file__),
        'report_helper_sha256':{str(p):sha(p) for p in helper_paths},'all_experiments_complete':False,
        'files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in output.iterdir() if p.is_file()}})
    print(json.dumps({'passed':True,'development_groups':186,'final_groups':14,'report_pending':True}),flush=True)


if __name__=='__main__':main()
