"""Deliver a fixed, verified core snapshot without waiting for remaining training."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def csv_write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summaries(rows, folds):
    groups = defaultdict(list)
    for row in rows:
        if row['fold'] in folds:
            groups[(row['symbol'], row['family'], row['mode'], row['window'])].append(row)
    result = []
    for key, values in groups.items():
        if sorted(r['fold'] for r in values) != list(folds):
            continue
        mean = lambda field: float(np.mean([v[field] for v in values]))
        result.append(dict(zip(('symbol', 'family', 'mode', 'window'), key)) | {
            'folds': ','.join(map(str, folds)), 'fold_count': len(folds),
            'S': mean('S'), 'fold_sample_sd_S': float(np.std([v['S'] for v in values], ddof=1)),
            'ridge_S': mean('ridge_S'), 'zero_S': mean('zero_S'),
            'S_improvement_vs_ridge_pct': 100*(1-mean('S')/mean('ridge_S')),
            'S_improvement_vs_zero_pct': 100*(1-mean('S')/mean('zero_S')),
            'folds_better_than_ridge': sum(v['S'] < v['ridge_S'] for v in values),
            'folds_better_than_zero': sum(v['S'] < v['zero_S'] for v in values)})
    return sorted(result, key=lambda r: (r['symbol'], r['S'], r['family'], r['mode'], r['window']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'scope', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run, scope, output = (getattr(args, n).resolve() for n in ('run', 'scope', 'output'))
    sys.path.insert(0, str(run/'retention/source'))
    from run_with_retention import initialize
    from plan6_retention import read, sha, new_json
    runner, strict, context = initialize(run)
    runner.verify_environment(run/'environment.json')
    root = Path(context['root'])
    sys.path.insert(0, str(root))
    from development.predict.common.plan6_comparison import read_metrics, require_paired
    from development.predict.common.plan6_metrics import aggregate_mean, aggregate_quantile
    from development.predict.common.plan6_registry import NEURAL
    from development.report.export_plan6_core_results import neural_design
    from development.report.export_plan6_final_inventory import model_members
    from development.report.audit_report6 import verify_sources, verify_csv
    from development.maintenance.audit_plan6_memory_results import audit_tasks
    core = read(scope/'registry.json')
    original = {t['task_id']: t for t in read(run/'registry.json')}
    assert len(core) == 162 and all(original[t['task_id']] == t for t in core)
    captured = {t['task_id']: sha(run/'completed'/f"{t['task_id']}.json") for t in core
                if (run/'completed'/f"{t['task_id']}.json").exists()}
    tasks = [t for t in core if t['task_id'] in captured]
    missing = [t for t in core if t['task_id'] not in captured]
    output.mkdir(parents=True, exist_ok=False)
    snapshot = {'captured_utc': datetime.now(timezone.utc).isoformat(), 'completed': len(tasks),
                'core_total': 162, 'missing': missing, 'completed_receipts': captured,
                'supplemental24_in_delivery': False, 'final14_in_delivery': False,
                'historical_2025_2026_in_delivery': False, 'all_experiments_complete': False,
                'scope_registry_sha256': sha(scope/'registry.json')}
    new_json(output/'snapshot.json', snapshot)
    print(json.dumps({'event': 'snapshot_fixed', 'completed': len(tasks), 'missing': len(missing)}), flush=True)
    data = {}
    for i, task in enumerate(tasks):
        assert runner.validate_completed(run, context, task), task['task_id']
        assert sha(run/'completed'/f"{task['task_id']}.json") == captured[task['task_id']]
        days, meta, source = read_metrics(run, task, 'outer_eval')
        for field in ('zero', 'mean'):
            if field in meta['summary']:
                actual = aggregate_mean([d[field] for d in days], meta['evaluation_scale'])
                for metric in ('count', 'mse', 'rmse', 'mae', 'S', 'pearson_ic'):
                    np.testing.assert_allclose(np.asarray(actual[metric], float),
                        np.asarray(meta['summary'][field][metric], float), rtol=1e-12, atol=1e-14, equal_nan=True)
        if task['mode'] == 'T4':
            actual = aggregate_quantile([{key: [h[key] for h in d['quantile']]
                for key in d['quantile'][0]} for d in days], meta['evaluation_scale'])
            assert actual == meta['summary']['quantile']
        data[task['task_id']] = (days, meta, source)
        if (i+1) % 20 == 0:
            print(json.dumps({'event': 'verified', 'tasks': i+1}), flush=True)
    scores, horizons, quantiles, coverage, raw = [], [], [], [], []
    with (output/'daily_statistics.jsonl').open('x') as daily:
        for task in tasks:
            days, meta, source = data[task['task_id']]
            ref = next(t for t in tasks if t['family'] == 'ridge' and t['symbol'] == task['symbol'] and t['fold'] == task['fold'])
            baseline, bm, bh = data[ref['task_id']]
            proxy = [{**d, 'mean': d['zero']} for d in days] if task['mode'] == 'T4' else days
            require_paired(proxy, baseline)
            assert meta['evaluation_scale'] == bm['evaluation_scale']
            label = {k: task[k] for k in ('task_id', 'symbol', 'family', 'mode', 'window', 'fold', 'seed')}
            raw.append({'task': task, 'summary': meta['summary'], 'evaluation_scale': meta['evaluation_scale'],
                        'metric_sha256': source, 'baseline_metric_sha256': bh})
            coverage.append({**label, 'first_day': days[0]['day'], 'last_day': days[-1]['day'],
                             'days': len(days), 'ready_count': sum(d['ready_count'] for d in days),
                             'count_per_horizon': meta['summary']['zero']['count']})
            for day in days:
                daily.write(json.dumps({'task_id': task['task_id'], **day}, allow_nan=False)+'\n')
            if task['mode'] == 'T4':
                quantiles.append({**label, **meta['summary']['quantile']})
                continue
            m, b, z = meta['summary']['mean'], bm['summary']['mean'], meta['summary']['zero']
            scores.append({**label, 'S': m['S'], 'ridge_S': b['S'], 'zero_S': z['S'],
                           'S_improvement_vs_ridge_pct': 100*(1-m['S']/b['S']),
                           'S_improvement_vs_zero_pct': 100*(1-m['S']/z['S'])})
            for h, seconds in enumerate([1, 2, 4, 8, 16, 32] if task['symbol'] == 'IM' else [3, 6, 12, 24, 48, 96]):
                row = {**label, 'horizon_seconds': seconds, 'count': m['count'][h], 'pearson_ic': m['pearson_ic'][h]}
                for name, values in (('model', m), ('ridge', b), ('zero', z)):
                    for metric in ('mse', 'rmse', 'mae'):
                        row[name+'_'+metric] = values[metric][h]
                for name, values in (('ridge', b), ('zero', z)):
                    row['delta_mse_vs_'+name] = m['mse'][h]-values['mse'][h]
                    row['mse_improvement_vs_'+name+'_pct'] = 100*(1-m['mse'][h]/values['mse'][h])
                horizons.append(row)
    tables = {'fold_scores': scores, 'horizon_errors': horizons,
              'complete_three_fold': summaries(scores, (1, 2, 3)),
              'common_fold_1_2': summaries(scores, (1, 2))}
    for name, rows in tables.items():
        new_json(output/(name+'.json'), rows)
        csv_write(output/(name+'.csv'), rows)
        verify_csv(output/(name+'.csv'), rows)
    new_json(output/'raw_results.json', raw)
    new_json(output/'quantile_results.json', quantiles)
    new_json(output/'coverage.json', coverage)
    members = 0
    with (output/'model_parameters.jsonl').open('x') as stream:
        for task in tasks:
            for stage in ('inner_fit', 'outer_refit'):
                for row in model_members(run, task, stage):
                    member = run/'models'/task['task_id']/stage/row['member']
                    folder = member/read(member/'complete.json')['attempt']
                    row['parameters_and_full_training_curves'] = read(folder/'parameters_history.json')
                    row['preprocessing_and_input_columns'] = read(folder/'preprocessing.json')
                    if task['family'] in NEURAL:
                        row['resolved_neural_design'] = neural_design(task, row['model_contract'], row['parameters_and_full_training_curves'])
                    row.pop('parameters'); row.pop('curve_policy')
                    row['storage_state_at_export'] = 'evaluated_weights_retired' if (run/'retention/tasks'/task['task_id']/'complete.json').exists() else 'retained'
                    for item in row['artifacts'].values():
                        item['retained_at_export'] = Path(item['path']).is_file()
                    assert row['reload_exact']
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                    members += 1
    print(json.dumps({'event': 'parameters_exported', 'members': members}), flush=True)
    new_json(output/'memory_audit.json', audit_tasks(run, tasks, runner.verify_partition))
    failures = [{'path': str(p), 'sha256': sha(p), 'record': read(p)} for kind in ('models', 'metrics', 'predictions')
                for pattern in ('failure.json', 'abandoned_writer_*.json') for p in sorted((run/kind).rglob(pattern))]
    new_json(output/'failed_and_interrupted_attempts.json', failures)
    new_json(output/'provenance.json', {'context': context, 'environment': read(run/'environment.json'),
        'code_manifest': read(run/'code_manifest.json'), 'retention_policy': read(run/'retention/policy.json'),
        'raw_and_legacy_protection': verify_sources(run), 'exporter_sha256': sha(__file__)})
    shutil.copyfile(root/'plan/plan6.md', output/'plan6_at_delivery.md')
    new_json(output/'export_complete.json', {'passed': True, 'snapshot_sha256': sha(output/'snapshot.json'),
        'verified_tasks': len(tasks), 'model_members': members, 'day_statistics_recomputed': True,
        'exact_paired_populations': True, 'csv_roundtrip_verified': True,
        'all_experiments_complete': False, 'files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
                                                   for p in output.iterdir() if p.is_file()}})
    print(json.dumps({'event': 'stage_export_complete', 'tasks': len(tasks), 'members': members}), flush=True)


if __name__ == '__main__':
    main()
