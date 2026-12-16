"""Read-only, timestamped development inventory for plan6 section 17.

Uses the run's frozen verifier. Partial snapshots never imply final delivery.
No model loading, fitting, inference or final-period label access is performed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def live_workers(run):
    records = sorted((run/'scheduling').glob('resources_*.jsonl'))
    if not records:
        return {}, None
    lines = records[-1].read_text().splitlines()
    # The scheduler can be appending its last line while we take a snapshot.
    for line in reversed(lines):
        try:
            sample = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    else:
        return {}, None
    live = {}
    for identity, value in sample['observations']['workers'].items():
        pid = value['pid']
        try:
            proc = Path('/proc')/str(pid)
            cmd = (proc/'cmdline').read_bytes().split(b'\0')
            start_ticks = int((proc/'stat').read_text().rsplit(')', 1)[1].split()[19])
            if (str(run).encode() in cmd and b'worker' in cmd and
                    b'development.predict.run_plan6' in cmd and start_ticks == value.get('start_ticks')):
                live[identity] = pid
        except (FileNotFoundError, ProcessLookupError):
            continue
    return live, sample['time_ns']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    sys.path.insert(0, str(run/'source'))
    from development.predict.run_plan6 import verify_static, verify_code, validate_completed
    from development.predict.common.plan6_registry import verify_registry
    from development.predict.common.plan6_storage import digest, json_new, verify_partition
    verify_static(run)
    context, tasks = read(run/'context.json'), read(run/'registry.json')
    verify_registry(tasks)
    if verify_code(run) != context['code_hash']:
        raise ValueError('Frozen source fingerprint changed')
    captured_receipts = {p.stem: digest(p) for p in (run/'completed').glob('*.json')}
    active, sampled_at = live_workers(run)
    interruptions = {}
    for path in sorted((run/'scheduling').glob('restart_*/interrupted_workers.json')):
        source_hash = digest(path)
        for worker in read(path)['workers']:
            interruptions.setdefault(worker['task_id'], []).append({
                'path':str(path),'sha256':source_hash,'interrupted_pid':worker['pid']})
    runtime_interruptions, recoveries = {}, []
    for path in sorted((run/'scheduling').glob('recovery_*/interrupted_workers.json')):
        source_hash, recovery = digest(path), read(path)
        recoveries.append({'path':str(path),'sha256':source_hash,'reason':recovery['reason']})
        for worker in recovery['workers']:
            if not worker.get('completed_before_recovery',False):
                runtime_interruptions.setdefault(worker['task_id'],[]).append({
                    'path':str(path),'sha256':source_hash,'interrupted_pid':worker['pid'],
                    'reason':recovery['reason']})
    output.mkdir(parents=True, exist_ok=False)
    counts, fit_counts, model_members = Counter(), Counter(), 0
    verified_receipts = {}
    failures, abandoned = [], []
    with (output/'candidate_ledger.jsonl').open('x') as ledger, (output/'fit_inventory.jsonl').open('x') as fits:
        for task in tasks:
            key = task['task_id']
            task_models = run/'models'/key
            failed = []
            failure_paths = [p for kind in ('models', 'metrics', 'predictions')
                             for p in (run/kind/key).rglob('failure.json')]
            for path in sorted(failure_paths):
                item = {'task_id': key, 'path': str(path), 'sha256': digest(path), **read(path)}
                failed.append(item)
                failures.append(item)
            old_writers = [p for kind in ('models', 'metrics', 'predictions')
                           for p in (run/kind/key).rglob('abandoned_writer_*.json')]
            abandoned.extend({'task_id':key,'path':str(p),'sha256':digest(p),'owner':read(p)} for p in sorted(old_writers))
            verified = key in captured_receipts
            if verified:
                if not validate_completed(run, context, task):
                    raise ValueError('Captured completed receipt disappeared')
                if digest(run/'completed'/f'{key}.json') != captured_receipts[key]:
                    raise ValueError('Captured completed receipt changed')
                verified_receipts[key] = captured_receipts[key]
                state = 'verified_completed'
            elif key in active:
                state = 'live_worker_observed'
            elif failed:
                state = 'failed_attempt_requires_review'
            elif task_models.exists():
                state = 'started_no_live_worker_observed'
            else:
                state = 'pending'
            row = {**task, 'snapshot_state': state, 'observed_pid': active.get(key),
                   'completed_receipt_sha256': captured_receipts.get(key), 'failed_attempts': len(failed),
                   'abandoned_writer_records':len(old_writers),'operator_interruptions':interruptions.get(key,[]),
                   'runtime_interruptions':runtime_interruptions.get(key,[])}
            counts[state] += 1
            if verified:
                metric = verify_partition(run/'metrics'/key/'outer_eval')
                row['outer_evaluation_days'] = len(metric['identity']['dates'])
                row['outer_evaluation_summary'] = metric['summary']
                row['metric_manifest_sha256'] = digest(run/'metrics'/key/'outer_eval/complete.json')
            ledger.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            for stage in ('inner_fit', 'outer_refit'):
                members = ['joint'] if task['mode'] in ('T0-J', 'T2') else [f'h{h}' for h in range(6)]
                for name in members:
                    folder = task_models/stage/name
                    if not (folder/'complete.json').exists():
                        continue
                    meta = verify_partition(folder)
                    artifact = folder/meta['attempt']
                    actual = sum(v['actual_fits'] for v in meta['selection'].values())
                    fit_counts[stage] += actual
                    model_members += 1
                    item = {'task_id': key, 'family': task['family'], 'symbol': task['symbol'],
                            'stage': stage, 'member': name, 'manifest_sha256': digest(folder/'complete.json'),
                            'actual_fit_count': actual, 'fit_rows': meta['fit_rows'], 'seconds': meta['seconds'],
                            'reload_exact': meta['reload_exact'], 'selection': meta['selection'],
                            'complexity': meta['complexity'],
                            'artifacts': {n: {'path': str(artifact/n), **v,
                                'storage_state': 'present' if (artifact/n).is_file() else 'retired_after_evaluation',
                                'retained_bytes': v['bytes'] if (artifact/n).is_file() else 0}
                                for n, v in meta['files'].items()}}
                    fits.write(json.dumps(item, ensure_ascii=False, allow_nan=False)+'\n')
    json_new(output/'failed_attempts.json', failures)
    json_new(output/'abandoned_writers.json', abandoned)
    json_new(output/'scheduler_finishes.json', [
        {'path': str(p), 'sha256': digest(p), 'record': read(p)}
        for p in sorted((run/'scheduling').glob('finished_*.json'))])
    receipt = {'run': str(run), 'snapshot_time_ns': time.time_ns(), 'worker_sample_time_ns': sampled_at,
               'exporter_sha256': digest(__file__), 'frozen_code_hash': context['code_hash'],
               'plan_sha256': digest(run/'plan6_snapshot.md'), 'development_registry_groups': len(tasks),
               'retention_policy_sha256': digest(run/'retention/policy.json') if (run/'retention/policy.json').exists() else None,
               'logical_queue_references': sum(len(t['queues']) for t in tasks),
               'states': dict(counts), 'completed_receipts_verified': verified_receipts,
               'completed_model_members_observed': model_members, 'actual_completed_fits_by_stage': dict(fit_counts),
               'failed_attempts_observed': len(failures), 'development_coverage_complete': len(verified_receipts)==4299,
               'abandoned_writers_observed':len(abandoned),
               'operator_interrupted_groups_observed':len(interruptions),
               'runtime_interrupted_groups_observed':len(runtime_interruptions),
               'runtime_recovery_operations':recoveries,
               'all_experiments_complete': False, 'final_period_labels_read': False,
               'interpretation': 'Concurrent snapshot: new commits after receipt capture remain for the next snapshot; only captured task receipts count toward completed coverage.',
               'files': {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in output.iterdir() if p.is_file()}}
    json_new(output/'complete.json', receipt)
    print(json.dumps({k: receipt[k] for k in ('development_registry_groups', 'states', 'completed_model_members_observed', 'actual_completed_fits_by_stage', 'failed_attempts_observed', 'all_experiments_complete')}, indent=2))


if __name__ == '__main__':
    main()
