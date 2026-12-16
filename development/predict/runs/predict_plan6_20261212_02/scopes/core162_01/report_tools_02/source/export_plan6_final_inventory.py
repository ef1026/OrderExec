"""Export every final model's parameters and artifact index for plan6 section 17."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys


def read(path):
    return json.loads(Path(path).read_text())


def parameters_without_curves(value):
    """Only omit training curves; their full source stays indexed with its hash."""
    if isinstance(value, dict):
        return {k: parameters_without_curves(v) for k, v in value.items() if k != 'history'}
    if isinstance(value, list):
        return [parameters_without_curves(v) for v in value]
    return value


def model_members(run, task, stage):
    from development.predict.common.plan6_selection import member_records
    group = member_records(run, task, stage)
    result = []
    for name, record in group['members'].items():
        folder = run/'models'/task['task_id']/stage/name
        meta = read(folder/'complete.json')
        artifact = folder/meta['attempt']
        contract = read(artifact/'model_contract.json')
        if contract['schema_hash'] != meta['identity']['schema_hash']:
            raise ValueError('Model contract and member input schemas differ')
        result.append({'task': task, 'stage': stage, 'member': name,
            'manifest_sha256': record['manifest_sha256'],
            'actual_fit_count': sum(s['actual_fits'] for s in meta['selection'].values()),
            'fit_rows': meta['fit_rows'], 'seconds': meta['seconds'], 'reload_exact': meta['reload_exact'],
            'selection': meta['selection'], 'complexity': meta['complexity'], 'model_contract': contract,
            'parameters': parameters_without_curves(read(artifact/'parameters_history.json')),
            'curve_policy': 'Only history fields omitted here; complete curves remain in the indexed parameters_history.json artifact.',
            'artifacts': {n: {'path': str(artifact/n), **spec} for n, spec in meta['files'].items()}})
    return result


def verified_tasks(run):
    sys.path.insert(0, str(run/'source'))
    from development.predict.run_plan6 import verify_static, verify_code, validate_completed
    from development.predict.common.plan6_final import final_entries
    from development.predict.common.plan6_registry import verify_registry
    verify_static(run)
    context, development = read(run/'context.json'), read(run/'registry.json')
    verify_registry(development)
    if verify_code(run) != context['code_hash']:
        raise ValueError('Frozen scientific code changed')
    if not all((run/'completed'/f"{t['task_id']}.json").exists() for t in development):
        raise ValueError('Final model inventory requires all 4299 development receipts')
    if not all(validate_completed(run, context, t) for t in development):
        raise ValueError('Development receipts failed verification')
    tasks = [e['task'] for e in final_entries(run)]
    if not all(validate_completed(run, context, t) for t in tasks):
        raise ValueError('Final model inventory requires all 134 verified final tasks')
    return context, tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    context, tasks = verified_tasks(run)
    from development.predict.common.plan6_storage import digest, json_new
    output.mkdir(parents=True, exist_ok=False)
    fits, complexities, members, artifacts = Counter(), Counter(), 0, {}
    failed, abandoned = [], []
    with (output/'final_model_inventory.jsonl').open('x') as stream:
        for task in tasks:
            for row in model_members(run, task, 'final_fit'):
                text = json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n'
                if shutil.disk_usage(output).free-len(text.encode('utf-8')) < 10*1024**3:
                    raise OSError('Inventory output would cross the 10 GiB floor')
                stream.write(text)
                members += 1
                fits[task['purpose']] += row['actual_fit_count']
                complexities.update(row['complexity'])
                for artifact in row['artifacts'].values():
                    artifacts[artifact['path']] = {k: artifact[k] for k in ('bytes', 'sha256')}
            for kind in ('models', 'metrics', 'predictions'):
                folder = run/kind/task['task_id']
                failed.extend({'task_id': task['task_id'], 'path': str(p), 'sha256': digest(p), 'record': read(p)}
                              for p in sorted(folder.rglob('failure.json')))
                abandoned.extend({'task_id': task['task_id'], 'path': str(p), 'sha256': digest(p), 'record': read(p)}
                                 for p in sorted(folder.rglob('abandoned_writer_*.json')))
    json_new(output/'failed_attempts.json', failed)
    json_new(output/'abandoned_writers.json', abandoned)
    json_new(output/'artifact_index.json', artifacts)
    json_new(output/'complete.json', {'final_tasks': len(tasks), 'model_members': members,
        'actual_completed_fits_by_purpose': dict(fits), 'summed_complexity_across_all_members': dict(complexities),
        'unique_artifact_count': len(artifacts), 'unique_artifact_bytes': sum(a['bytes'] for a in artifacts.values()),
        'failed_attempts': len(failed), 'abandoned_writers': len(abandoned),
        'frozen_code_hash': context['code_hash'], 'selection_lock_sha256': digest(run/'selection.lock.json'),
        'completed_receipts': {t['task_id']: digest(run/'completed'/f"{t['task_id']}.json") for t in tasks},
        'exporter_sha256': digest(__file__), 'all_experiments_complete': False,
        'files': {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in output.iterdir() if p.is_file()}})


if __name__ == '__main__':
    main()
