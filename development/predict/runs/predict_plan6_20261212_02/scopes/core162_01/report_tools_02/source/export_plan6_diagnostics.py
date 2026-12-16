"""Report-only monthly, coverage and calibration diagnostics from frozen statistics."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def summarize_period(days, scale):
    from development.predict.common.plan6_metrics import (aggregate_mean, aggregate_probability,
                                                          aggregate_quantile, divide, nullable)
    if not days or [d['day'] for d in days] != sorted({d['day'] for d in days}):
        raise ValueError('Diagnostic dates must be nonempty, unique and ordered')
    ready = sum(d['ready_count'] for d in days)
    count = np.asarray([d['count'] for d in days], dtype=np.int64).sum(0)
    result = {'dates': [d['day'] for d in days], 'causal_ready_count': ready,
              'valid_label_count': count.tolist(),
              'valid_label_fraction_of_ready': nullable(divide(count, ready)),
              'complete_label_count': sum(d['complete_count'] for d in days),
              'zero': aggregate_mean([d['zero'] for d in days], scale)}
    for field in ('mean', 'complete_mean'):
        if field in days[0]:
            result[field] = aggregate_mean([d[field] for d in days], scale)
    if 'probability' in days[0]:
        result['probability'] = [aggregate_probability([d['probability'][h] for d in days]) for h in range(6)]
    if 'quantile' in days[0]:
        result['quantile'] = aggregate_quantile([
            {key: [h[key] for h in d['quantile']] for key in d['quantile'][0]} for d in days], scale)
    if 'calibration' in days[0]:
        calibration = []
        for h in range(6):
            totals = {key: np.asarray([d['calibration'][h][key] for d in days]).sum(0)
                      for key in ('count', 'sum_prediction', 'sum_target')}
            calibration.append({**{k: v.tolist() for k,v in totals.items()},
                'mean_prediction_ticks': nullable(divide(totals['sum_prediction'], totals['count'])),
                'mean_target_ticks': nullable(divide(totals['sum_target'], totals['count']))})
        result['mean_calibration'] = calibration
    return result


def monthly_diagnostics(days, scale):
    months = sorted({d['day'][:7] for d in days})
    return [{'month': month, **summarize_period([d for d in days if d['day'].startswith(month)], scale)}
            for month in months]


def paired_daily_diagnostics(model_days, ridge_days, scale):
    from development.predict.common.plan6_comparison import require_paired
    from development.predict.common.plan6_metrics import aggregate_mean, comparison_statistics, nullable
    require_paired(model_days, ridge_days)
    rows = []
    for model, ridge in zip(model_days, ridge_days, strict=True):
        mean = aggregate_mean([model['mean']], scale)
        zero = aggregate_mean([model['zero']], scale)
        row = {'day': model['day'], 'key_hash': model['key_hash'], 'count': model['count'],
               'mean': mean, 'zero': zero,
               'ex_post_label_change_intensity_S_zero': zero['S'], 'baselines': {}}
        for name, field in (('P2_ridge', 'mean'), ('zero', 'zero')):
            b = aggregate_mean([ridge[field]], scale)
            comparison = comparison_statistics(np.asarray(model['mean']['sse']), np.asarray(ridge[field]['sse']),
                                               np.asarray(model['count']), np.asarray(scale))
            row['baselines'][name] = {'metrics': b, **{k: nullable(v) for k,v in comparison.items()}}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    sys.path.insert(0, str(run/'source'))
    from development.predict.run_plan6 import verify_static, verify_code, validate_completed
    from development.predict.common.plan6_registry import verify_registry
    from development.predict.common.plan6_final import final_entries, PERIODS
    from development.predict.common.plan6_comparison import read_metrics, require_paired
    from development.predict.common.plan6_storage import digest, fingerprint
    verify_static(run)
    context = json.loads((run/'context.json').read_text())
    if verify_code(run) != context['code_hash']:
        raise ValueError('Frozen source changed')
    development = json.loads((run/'registry.json').read_text())
    verify_registry(development)
    # Do not open final metrics until every registered development receipt exists.
    if not all((run/'completed'/f"{t['task_id']}.json").exists() for t in development):
        raise ValueError('Final diagnostics require all 4299 development receipts')
    if not all(validate_completed(run, context, t) for t in development):
        raise ValueError('Development evidence failed integrity verification')
    entries = final_entries(run)
    if not all(validate_completed(run, context, e['task']) for e in entries):
        raise ValueError('Final diagnostics require all 134 verified final tasks')
    audit = {(d['symbol'], d['day']): d for d in
             (json.loads(line) for line in (run/'data_days.jsonl').read_text().splitlines())}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    def write_value(stream, value, indent=None):
        text = json.dumps(value, indent=indent, allow_nan=False)+'\n'
        if shutil.disk_usage(output).free-len(text.encode('utf-8')) < 10*1024**3:
            raise OSError('Diagnostic output would cross the 10 GiB free-space floor')
        stream.write(text)
        stream.flush()
    def save(name, value):
        with (output/name).open('x') as stream:
            write_value(stream, value, indent=2)
    sources, monthly, coverage, calibration_edges = {}, [], [], {}
    with (output/'paired_daily.jsonl').open('x') as daily_stream:
        for symbol in ('IM', 'ETF'):
            reference = next(e['task'] for e in entries if e['task']['symbol']==symbol and e['task']['purpose']=='reference')
            for split in PERIODS:
                ridge, baseline_meta, baseline_hash = read_metrics(run, reference, split)
                scale = baseline_meta['evaluation_scale']
                for entry in entries:
                    task = entry['task']
                    if task['symbol'] != symbol:
                        continue
                    days, meta, source = read_metrics(run, task, split)
                    if meta['evaluation_scale'] != scale:
                        raise ValueError('Diagnostic evaluation scales differ')
                    require_paired([{**d, 'mean': d.get('mean', d['zero'])} for d in days], ridge)
                    identity = {'symbol':symbol,'split':split,'family':task['family'],'purpose':task['purpose'],
                                'task_id':task['task_id'],'seed':task['seed']}
                    sources[f"{task['task_id']}/{split}"] = source
                    if entry['calibration_mapping'] is not None:
                        calibration_edges[task['task_id']] = entry['calibration_mapping']
                    by_month = monthly_diagnostics(days, scale)
                    monthly.extend([{**identity, **m} for m in by_month])
                    session_rows = sum(sum(s['rows'] for s in audit[(symbol,d['day'])]['sessions']) for d in days)
                    ready = sum(d['ready_count'] for d in days)
                    if not 0 < ready <= session_rows:
                        raise ValueError('Diagnostic causal-ready coverage exceeds eligible session rows')
                    coverage.append({**identity,'session_snapshot_denominator':session_rows,'causal_ready_count':ready,
                        'causal_ready_fraction':ready/session_rows,'valid_label_count':np.asarray([d['count'] for d in days]).sum(0).tolist(),
                        'complete_label_count':sum(d['complete_count'] for d in days),
                        'sample_set_id':fingerprint([(d['day'],d['key_hash'],d['count']) for d in days])})
                    if 'mean' in days[0]:
                        for day in paired_daily_diagnostics(days,ridge,scale):
                            write_value(daily_stream, {**identity,**day,'baseline_metric_sha256':baseline_hash})
    save('monthly.json',monthly)
    save('coverage.json',coverage)
    save('calibration_boundaries.json',calibration_edges)
    save('interpretation.json',{
        'selection_or_training_changed':False,'monthly_results_used_for_selection':False,
        'ex_post_label_change_intensity':'Zero-change baseline daily S; a descriptive proxy for future label-change magnitude, never an input, regime threshold, or trading rule.',
        'volatility_bins_or_new_hypothesis_tests':False,
        'causal_coverage_denominator':'All retained snapshots in the audited continuous-trading sessions, before feature readiness.',
        'label_coverage_denominator':'Causal-ready prediction rows; complete-label and per-horizon validity are separate.',
        'calibration_edges':'Inherited from frozen development calibration mapping; no final-period bin fitting.',
        'aggregation':'Pool sufficient statistics within each month per seed, then report seeds separately; no averaging seed predictions.'})
    save('complete.json',{'source_metric_manifests':sources,'selection_lock_sha256':digest(run/'selection.lock.json'),
        'exporter_sha256':digest(__file__),'frozen_code_hash':context['code_hash'],'final_tasks':len(entries),
        'monthly_rows':len(monthly),'coverage_rows':len(coverage),'delivery_complete':False,
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in output.iterdir() if p.is_file()}})


if __name__ == '__main__':
    main()
