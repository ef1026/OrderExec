"""Observed result-only sizes and explicit extrapolations, never capacity bounds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import time

from plan6_retention import new_json, read, sha


def retained_bytes(folder, exclude_weights=False):
    total = 0
    manifests = list(folder.rglob('complete.json'))
    for path in manifests:
        meta = read(path)
        total += path.stat().st_size
        for name, spec in meta['files'].items():
            if exclude_weights and name in ('model.pt', 'models.joblib'):
                continue
            artifact = path.parent/meta['attempt']/name
            if artifact.stat().st_size != spec['bytes']:
                raise ValueError(f'Changed committed artifact: {artifact}')
            total += spec['bytes']
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    sys.path.insert(0, str(run/'source'))
    from development.predict.common.plan6_registry import FOLDS, verify_registry
    registry = read(run/'registry.json')
    verify_registry(registry)
    context = read(run/'context.json')
    observations, by_mode = [], defaultdict(list)
    for task in registry:
        receipt = run/'completed'/f"{task['task_id']}.json"
        if not receipt.exists():
            continue
        days = {stage: sum(start <= d <= end for d in context['calendars'][task['symbol']])
                for stage, (start, end) in FOLDS[task['fold']].items()
                if stage in ('inner_valid', 'outer_eval')}
        row = {'task_id': task['task_id'], 'family': task['family'], 'mode': task['mode'],
               'symbol': task['symbol'], 'receipt_sha256': sha(receipt), 'days': days,
               'model_metadata_bytes': retained_bytes(run/'models'/task['task_id'], True),
               'prediction_statistics_bytes': retained_bytes(run/'predictions'/task['task_id']),
               'metric_bytes': retained_bytes(run/'metrics'/task['task_id'])}
        row['result_bytes_per_outer_day'] = (row['prediction_statistics_bytes']+row['metric_bytes'])/days['outer_eval']
        observations.append(row)
        by_mode[task['mode']].append(row)
    if not observations:
        raise ValueError('No completed production tasks to measure')
    forecasts, missing = [], set()
    for task in registry:
        candidates = by_mode.get(task['mode'], [])
        fallback = not candidates
        if fallback:
            candidates = observations
            missing.add(task['mode'])
        start, end = FOLDS[task['fold']]['outer_eval']
        days = sum(start <= d <= end for d in context['calendars'][task['symbol']])
        values = [r['result_bytes_per_outer_day']*days+r['model_metadata_bytes'] for r in candidates]
        forecasts.append({'task_id': task['task_id'], 'outer_days': days,
            'observed_mode_available': not fallback,
            'mean_scenario_bytes': sum(values)/len(values) if not fallback else max(values),
            'observed_max_scenario_bytes': max(values)})
    max_day = max(r['result_bytes_per_outer_day'] for r in observations)
    max_metadata = max(r['model_metadata_bytes'] for r in observations)
    # No final labels or data are opened; 462 days is the registered historical
    # calendar budget, applied to every final group as an observation-based scenario.
    value = {'time_ns': time.time_ns(), 'code_sha256': sha(__file__), 'observed_completed_groups': len(observations),
        'registry_groups': len(registry), 'observed_modes': sorted(by_mode), 'unobserved_modes': sorted(missing),
        'observed_mode_groups': {k: len(v) for k,v in by_mode.items()},
        'observed_committed_result_bytes': sum(r['model_metadata_bytes']+r['prediction_statistics_bytes']+r['metric_bytes'] for r in observations),
        'development_outer_group_days': sum(r['outer_days'] for r in forecasts),
        'development_mean_scenario_bytes': sum(r['mean_scenario_bytes'] for r in forecasts),
        'development_observed_max_scenario_bytes': sum(r['observed_max_scenario_bytes'] for r in forecasts),
        'final_result_observed_max_scenario_bytes': 134*(462*max_day+max_metadata),
        'data1_free_bytes': shutil.disk_usage(run).free, 'disk_free_floor_bytes': 10*1024**3,
        'observations': observations, 'forecasts': forecasts,
        'assumptions': [
            'Only completed task manifests are measured; failed/active attempts are additional.',
            'Model weights excluded; all committed preprocessing/history/probes/manifests included.',
            'Metrics and prediction statistics measured together per outer-evaluation day, including their stored duplication.',
            'Mean and maximum extrapolate observed candidates of the same training mode; unobserved modes use the global observed maximum.',
            'These scenarios are not proven upper bounds: later folds, configurations, features, histories and T4 outputs can be larger.',
            'Final weights required for downstream checks, shared/final caches, reports, logs, retention ledgers, temporary writes and filesystem allocation overhead are additional.',
            'No scientific configuration, sample population, evaluation result or experiment matrix is changed.'
        ], 'all_experiments_complete': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    new_json(args.output, value)
    print(json.dumps({k:v for k,v in value.items() if k not in ('observations', 'forecasts')}, indent=2))


if __name__ == '__main__':
    main()
