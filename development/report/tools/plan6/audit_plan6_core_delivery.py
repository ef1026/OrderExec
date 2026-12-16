"""Audit scoped report contents against frozen scientific artifacts; no new fitting."""
import argparse
import json
from pathlib import Path
import sys


def expected_figure_counts(development,final):
    return {'core_scores':2,'quantile':6,'mse':4,'rmse':4,'mae':4,'pearson_ic':4,
            'mse_improvement_percent':8,'monthly':8,'coverage':4,'latency':2,
            'probability':sum('probability' in r['summary'] for r in development+final)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','scope','input','report','figures','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run,scope,folder,report,figures,output=(getattr(args,n).resolve() for n in ('run','scope','input','report','figures','output'))
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize,load_file
    from plan6_retention import read,sha,new_json
    runner,strict,context=initialize(run);runner.verify_environment(run/'environment.json')
    root=Path(context['root']);sys.path.insert(0,str(root))
    from development.report.render_plan6_core_report import verify_export,report_text
    from development.report.audit_report6 import verify_sources,verify_csv
    from development.report.export_plan6_final_inventory import model_members
    from development.report.export_plan6_core_results import neural_design
    from development.predict.common.plan6_registry import NEURAL
    from development.report.export_plan6_diagnostics import monthly_diagnostics,paired_daily_diagnostics
    from development.report.export_plan6_acceptance import evaluate_family,route_evidence
    from development.predict.common.plan6_comparison import read_metrics,require_paired
    from development.predict.common.plan6_storage import fingerprint
    from collections import Counter
    receipt=verify_export(folder)
    source=scope/'final14_01/source'
    for name,expected in read(scope/'final14_01/source_manifest.json').items():
        if sha(source/name)!=expected:raise ValueError('Scoped source changed')
    cs=load_file('development.predict.common.plan6_core_selection',source/'plan6_core_selection.py')
    cf=load_file('development.predict.common.plan6_core_final',source/'plan6_core_final.py')
    selection=read(scope/'selection.json');original=read(run/'registry.json')
    development=cs.core_registry(original)+selection['supplemental_registry'];final=[e['task'] for e in cf.final_entries(run)]
    tasks=development+final
    if len(tasks)!=200 or set(receipt['all_completed_receipts'])!={t['task_id'] for t in tasks}:raise ValueError('Receipt coverage differs')
    for task in tasks:
        if not runner.validate_completed(run,context,task):raise ValueError('Task no longer verifies')
        if sha(run/'completed'/f"{task['task_id']}.json")!=receipt['all_completed_receipts'][task['task_id']]:raise ValueError('Task receipt changed')
    if read(folder/'selection.json')!=selection or read(folder/'selection.lock.json')!=read(run/'selection.lock.json'):
        raise ValueError('Report selection differs from frozen selection')
    for key,expected in receipt['source_metric_manifests'].items():
        if sha(run/'metrics'/key/'complete.json')!=expected:raise ValueError('Metric source changed')
    comparison=run/'metrics/core_final_comparison';meta=runner.verify_partition(comparison)
    if sha(comparison/'complete.json')!=receipt['final_comparison_sha256']:raise ValueError('Comparison source changed')
    csv_counts={}
    for name in ('horizon_comparisons','score_comparisons','all_final_summaries','primary_tests_8'):
        expected=read(comparison/meta['attempt']/(name+'.json'))
        if read(folder/(name+'.json'))!=expected:raise ValueError('Exported comparisons differ')
        if name in ('horizon_comparisons','score_comparisons'):csv_counts[name]=verify_csv(folder/(name+'.csv'),expected)
    members={}
    with (folder/'model_parameters.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);key=(row['task']['task_id'],row['stage'],row['member'])
            if key in members:raise ValueError('Duplicate exported member')
            members[key]=row
    seen=set();actual_fits=Counter()
    for task in tasks:
        for stage in (('final_fit',) if task['fold']=='final' else ('inner_fit','outer_refit')):
            for expected in model_members(run,task,stage):
                key=(task['task_id'],stage,expected['member']);row=members[key];seen.add(key)
                for field in ('task','stage','member','manifest_sha256','selection','complexity','model_contract','fit_rows','reload_exact','actual_fit_count'):
                    if row[field]!=expected[field]:raise ValueError('Model inventory metadata differs: '+field)
                path=run/'models'/task['task_id']/stage/expected['member'];m=read(path/'complete.json');path=path/m['attempt']
                if (row['parameters_and_full_training_curves']!=read(path/'parameters_history.json')
                        or row['preprocessing_and_input_columns']!=read(path/'preprocessing.json')):
                    raise ValueError('Incomplete parameters, curves or input preprocessing')
                if task['family'] in NEURAL and row['resolved_neural_design']!=neural_design(task,row['model_contract'],row['parameters_and_full_training_curves']):
                    raise ValueError('Effective optimizer groups or layer settings differ')
                actual_fits['final' if task['fold']=='final' else 'development']+=row['actual_fit_count']
    if seen!=set(members) or dict(actual_fits)!=receipt['fit_counts']:raise ValueError('Member or actual-fit coverage differs')
    development_rows=read(folder/'development_results.json');final_rows=read(folder/'all_final_summaries.json')
    if len(development_rows)!=186 or {r['task']['task_id'] for r in development_rows}!={t['task_id'] for t in development}:
        raise ValueError('Development result coverage differs')
    for row in development_rows:
        meta=runner.verify_partition(run/'metrics'/row['task']['task_id']/'outer_eval')
        if meta['summary']!=row['summary']:raise ValueError('Development summary differs')
    if len(final_rows)!=28 or len(read(folder/'coverage.json'))!=28 or len(read(folder/'latency.json'))!=14:
        raise ValueError('Final summary, coverage or latency count differs')
    monthly,coverage=[],[]
    audited={(r['symbol'],r['day']):r for r in map(json.loads,(run/'data_days.jsonl').read_text().splitlines())}
    with (folder/'paired_daily.jsonl').open() as stream:
        for task in final:
            reference=next(t for t in final if t['symbol']==task['symbol'] and t['purpose']=='reference')
            for split in ('historical_2025','historical_2026'):
                days,meta,_=read_metrics(run,task,split);baseline,bmeta,bhash=read_metrics(run,reference,split)
                require_paired(days,baseline)
                if meta['evaluation_scale']!=bmeta['evaluation_scale']:raise ValueError('Diagnostic scale mismatch')
                scale=meta['evaluation_scale'];label={**{k:task[k] for k in ('task_id','symbol','family','mode','window','seed','purpose')},'split':split}
                monthly.extend({**label,**m} for m in monthly_diagnostics(days,scale))
                ready=sum(d['ready_count'] for d in days)
                total=sum(sum(s['rows'] for s in audited[(task['symbol'],d['day'])]['sessions']) for d in days)
                coverage.append({**label,'session_snapshot_denominator':total,'causal_ready_count':ready,
                    'causal_ready_fraction':ready/total,'valid_label_count':[sum(d['count'][h] for d in days) for h in range(6)],
                    'complete_label_count':sum(d['complete_count'] for d in days),
                    'sample_set_id':fingerprint([(d['day'],d['key_hash'],d['count']) for d in days])})
                for day in paired_daily_diagnostics(days,baseline,scale):
                    if json.loads(next(stream))!={**label,**day,'baseline_metric_sha256':bhash}:
                        raise ValueError('Daily paired values or coverage differ')
        if next(stream,None) is not None:raise ValueError('Unexpected extra paired daily rows')
    if monthly!=read(folder/'monthly.json') or coverage!=read(folder/'coverage.json'):
        raise ValueError('Monthly or coverage values differ from source statistics')
    timings=[]
    for task in final:
        path=run/'audit/latency'/task['task_id'];meta=runner.verify_partition(path)
        timings.append(read(path/meta['attempt']/'timings.json'))
    if timings!=read(folder/'latency.json'):raise ValueError('Latency measurements differ from source')
    legacy=run/'metrics/legacy_comparison';meta=runner.verify_partition(legacy)
    references=read(run/'references/inventory.json')['references']
    expected_comparisons=2*sum(t['symbol']==r['symbol'] for t in final for r in references)
    if meta['historical_models']!=len(references) or meta['comparisons']!=expected_comparisons:
        raise ValueError('Legacy comparison coverage differs from the frozen reference inventory')
    for name in ('comparisons','summaries','interpretation'):
        if read(folder/('legacy_'+name+'.json'))!=read(legacy/meta['attempt']/(name+'.json')):
            raise ValueError('Legacy comparison values differ')
    results=read(folder/'final_comparisons.json');tests=read(folder/'primary_tests_8.json')['tests'];acceptance=[]
    for entry in (e for e in cf.final_entries(run) if e['task']['purpose']=='mean' and e['task']['seed']==0):
        task=entry['task'];key=cs.candidate_key(task);route,details=route_evidence(run,development,entry)
        details['interpretation']='The 2/3-fold criterion uses all three seeds of the exact selected P2/A/mode/window configuration; it does not trigger reselection.'
        periods={r['split']:r for r in results if cs.candidate_key(r)==key}
        primary={t['split']:t for t in tests if cs.candidate_key(t)==key}
        acceptance.append({**evaluate_family(task['symbol'],task['family'],periods,primary,route),**details,
            'mode':task['mode'],'window':task['window'],'configuration_id':'/'.join(key)})
    if acceptance!=read(folder/'acceptance.json'):raise ValueError('Acceptance rules differ from frozen outcomes')
    figure_receipt=read(figures/'complete.json')
    if (not figure_receipt['passed'] or figure_receipt['report_sha256']!=sha(report)
            or figure_receipt['export_complete_sha256']!=sha(folder/'complete.json')):
        raise ValueError('Rendered report source differs')
    counts=Counter(row['kind'] for row in figure_receipt['figures'])
    if dict(counts)!=expected_figure_counts(development_rows,final_rows):raise ValueError('Missing or extra result figures')
    for item in figure_receipt['figures']:
        path=Path(item['path'])
        if sha(path)!=item['sha256'] or not path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Figure changed or is not PNG')
    expected_text=report_text(run,folder,read(folder/'final_comparisons.json'),selection,
                              read(folder/'acceptance.json'),figure_receipt['figures'],report)
    if report.read_text()!=expected_text:raise ValueError('Reading report differs from audited result tables')
    protected=verify_sources(run)
    output.mkdir(parents=True,exist_ok=False)
    new_json(output/'complete.json',{'passed':True,'scope':'core162','development_groups':186,'final_groups':14,
        'primary_tests':8,'csv_counts':csv_counts,'model_members':len(members),'actual_fits':dict(actual_fits),
        'figure_counts':dict(counts),'report_sha256':sha(report),'result_export_sha256':sha(folder/'complete.json'),
        'figure_receipt_sha256':sha(figures/'complete.json'),'protected_sources':protected,
        'source_sha256':sha(__file__),'server_delivery_verified':True,'local_sync_and_visual_review_pending':True,
        'final_weights_still_required_until_delivery_finishes':True,'all_experiments_complete':False})
    print(json.dumps({'passed':True,'server_delivery_verified':True,'local_sync_and_visual_review_pending':True}),flush=True)


if __name__=='__main__':main()
