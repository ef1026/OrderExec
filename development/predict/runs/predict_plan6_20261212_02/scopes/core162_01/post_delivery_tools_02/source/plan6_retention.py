"""Explicit metadata-only verification and audited candidate weight retirement.

Original partition manifests and task receipts are never modified. The original
model loader keeps strict verification and cannot load a retired checkpoint.
"""
import hashlib
import fcntl
import importlib
import json
import os
from pathlib import Path
import time

PROTOCOL = 'plan6_evaluated_weights_v1'
WEIGHTS = frozenset(('model.pt', 'models.joblib'))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def new_json(path, value):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic publication, without replacing evidence.
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def checked_file(path, spec):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
        raise ValueError(f'Retention integrity failure: {path}')


def policy(run):
    folder = Path(run)/'retention'
    value = read(folder/'policy.json')
    if (value['protocol'] != PROTOCOL or value['allowed_weight_names'] != sorted(WEIGHTS)
            or value['allowed_stages'] != ['inner_fit', 'outer_refit']):
        raise ValueError('Unknown retention protocol or release scope')
    for name, expected in value['source_sha256'].items():
        if sha(Path(run)/name) != expected:
            raise ValueError(f'Retention policy source changed: {name}')
    return value


def release_record(run, task_id):
    run = Path(run)
    folder = run/'retention/tasks'/task_id
    auth = folder/'authorization.json'
    if not auth.exists():
        return None
    policy(run)
    envelope = read(auth)
    record = envelope['record']
    if fingerprint(record) != envelope['record_sha256']:
        raise ValueError('Retirement authorization changed')
    if (record['protocol'] != PROTOCOL or record['task_id'] != task_id
            or record['policy_sha256'] != sha(run/'retention/policy.json')
            or record['task_receipt_sha256'] != sha(run/'completed'/f'{task_id}.json')
            or record['strict_validation_passed'] is not True):
        raise ValueError('Retirement identity or task completion changed')
    if read(run/'completed'/f'{task_id}.json')['task']['fold'] == 'final':
        raise ValueError('Final weights remain protected until downstream dependencies finish')
    if (folder/'complete.json').exists():
        completed = read(folder/'complete.json')
        total = sum(s['bytes'] for m in record['members'].values() for s in m['removed'].values())
        if (completed['protocol'] != PROTOCOL or completed['task_id'] != task_id
                or completed['authorization_sha256'] != sha(auth)
                or completed['released_logical_bytes'] != total
                or completed['checkpoint_loadable'] is not False
                or completed['retained_evaluation_evidence_verified'] is not True):
            raise ValueError('Retirement completion evidence changed')
    return record


def evaluated_partition(run, folder, strict, identity=None):
    """Verify retained evidence; this does NOT certify checkpoint loadability."""
    original_run, folder = Path(run).absolute(), Path(folder).absolute()
    run = original_run.resolve()
    try:
        folder = run/folder.relative_to(original_run)
    except ValueError:
        pass
    try:
        parts = folder.relative_to(run/'models').parts
    except ValueError:
        return strict(folder, identity)
    if len(parts) != 3 or parts[1] not in ('inner_fit', 'outer_refit'):
        return strict(folder, identity)
    task_id = parts[0]
    record = release_record(run, task_id)
    if record is None:
        return strict(folder, identity)
    relative = str(folder.relative_to(run))
    spec = record['members'].get(relative)
    if spec is None or sha(folder/'complete.json') != spec['manifest_sha256']:
        raise ValueError('Retired member manifest changed or absent from authorization')
    meta = read(folder/'complete.json')
    if identity is not None and meta['identity'] != identity:
        raise ValueError('Retired member identity mismatch')
    if (Path(meta['attempt']).name != meta['attempt']
            or set(spec['removed']) != set(meta['files']).intersection(WEIGHTS)
            or not spec['removed'] or meta['attempt'] != spec['attempt']):
        raise ValueError('Invalid retired weight inventory')
    for name, file_spec in meta['files'].items():
        if Path(name).name != name:
            raise ValueError('Invalid artifact filename')
        target = folder/meta['attempt']/name
        if name in spec['removed']:
            if spec['removed'][name] != file_spec:
                raise ValueError('Retired weight fingerprint changed')
            if not target.exists():
                continue
        checked_file(target, file_spec)
    return meta


def task_is_active(run, task_id):
    """Reject an active worker even after its completion receipt is committed."""
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = path.read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # Other users cannot be our registered single-writer workers.
            if path.parent.stat().st_uid == os.geteuid():
                raise
            continue
        if (b'worker' in args and b'--task' in args and task_id.encode() in args
                and str(Path(run).resolve()).encode() in args):
            return True
    return False


def retire_development_task(run, task, strict_validate, strict_partition):
    """A single locked operation; any failure leaves its immutable evidence."""
    run = Path(run).resolve()
    if Path(task['task_id']).name != task['task_id']:
        raise ValueError('Invalid task identity')
    folder = run/'retention/tasks'/task['task_id']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'operation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return _retire_development_task(run, task, strict_validate, strict_partition)
        except Exception as error:
            new_json(folder/f'failure_{time.time_ns()}.json', {
                'task_id': task['task_id'], 'exception': repr(error), 'time_ns': time.time_ns()})
            raise


def _retire_development_task(run, task, strict_validate, strict_partition):
    run = Path(run).resolve()
    task_id = task['task_id']
    policy(run)
    if task['fold'] == 'final':
        raise ValueError('Final candidate has outstanding downstream dependencies')
    if task_is_active(run, task_id):
        return {'task_id': task_id, 'status': 'active_worker_deferred'}
    receipt = run/'completed'/f'{task_id}.json'
    if not receipt.exists():
        return {'task_id': task_id, 'status': 'incomplete_deferred'}
    if read(receipt)['task'] != task:
        raise ValueError('Task identity differs from receipt')
    folder = run/'retention/tasks'/task_id
    context = read(run/'context.json')
    record = release_record(run, task_id)
    if record is None:
        if not strict_validate(run, context, task):
            raise ValueError('Strict validation did not confirm task completion')
        members = {}
        for stage in ('inner_fit', 'outer_refit'):
            group = run/'models'/task_id/stage
            meta = strict_partition(group)
            for name in read(group/meta['attempt']/'members.json')['members']:
                if Path(name).name != name:
                    raise ValueError('Invalid member directory')
                p = group/name
                if (p/'writer.json').exists():
                    raise ValueError('Member still has a writer lock')
                member = strict_partition(p)
                weights = {n: s for n, s in member['files'].items() if n in WEIGHTS}
                if len(weights) != 1 or not member.get('reload_exact'):
                    raise ValueError('Missing validated original checkpoint')
                members[str(p.relative_to(run))] = {'manifest_sha256': sha(p/'complete.json'),
                    'attempt': member['attempt'], 'removed': weights}
        folder.mkdir(parents=True, exist_ok=True)
        record = {'protocol': PROTOCOL, 'task_id': task_id, 'task': task,
            'created_ns': time.time_ns(), 'strict_validation_passed': True,
            'policy_sha256': sha(run/'retention/policy.json'),
            'task_receipt_sha256': sha(receipt), 'members': members,
            'scientific_code_hash': context['code_hash'],
            'reproduction': 'Use frozen source, task identity, per-member preprocessing/selection/history, environment and data manifests; retrain into a new run and compare saved reload probes and daily statistics. A seed alone does not guarantee cross-device bitwise identity.'}
        new_json(folder/'authorization.json', {'record': record, 'record_sha256': fingerprint(record)})
    # Recheck before each mutation; interrupted deletion is resumed using this
    # immutable authorization, without rewriting the original completion record.
    if task_is_active(run, task_id):
        raise RuntimeError('Worker became active before retirement')
    for relative, spec in record['members'].items():
        p = run/relative
        evaluated_partition(run, p, strict_partition)
        for name, file_spec in spec['removed'].items():
            target = p/spec['attempt']/name
            if target.exists():
                checked_file(target, file_spec)
                new_json(folder/f'delete_intent_{time.time_ns()}.json', {
                    'path': str(target.relative_to(run)), **file_spec,
                    'authorization_sha256': sha(folder/'authorization.json')})
                target.unlink()
                new_json(folder/f'deleted_{time.time_ns()}.json', {
                    'path': str(target.relative_to(run)), **file_spec})
        evaluated_partition(run, p, strict_partition)
    total = sum(s['bytes'] for m in record['members'].values() for s in m['removed'].values())
    if not (folder/'complete.json').exists():
        new_json(folder/'complete.json', {'protocol': PROTOCOL, 'task_id': task_id,
            'authorization_sha256': sha(folder/'authorization.json'), 'completed_ns': time.time_ns(),
            'released_logical_bytes': total, 'checkpoint_loadable': False,
            'retained_evaluation_evidence_verified': True})
    return {'task_id': task_id, 'status': 'weights_released', 'released_logical_bytes': total}


def install_metadata_verifier(run, runner=None):
    """Opt-in consumer adapter; preserve strict training and model-load paths."""
    prefix = 'development.predict.common.'
    modules = {name: importlib.import_module(prefix+name) for name in (
        'plan6_storage', 'plan6_model_io', 'plan6_train', 'plan6_predict',
        'plan6_selection', 'plan6_final', 'plan6_legacy', 'plan6_latency', 'plan6_comparison')}
    frozen_runner = importlib.import_module('development.predict.run_plan6')
    storage = modules['plan6_storage']
    strict = getattr(storage, 'strict_partition_verifier', storage.verify_partition)
    storage.strict_partition_verifier = strict
    verify = lambda folder, identity=None: evaluated_partition(run, folder, strict, identity)
    # Existing scientific modules retain their original strict aliases. Report
    # imports and the explicitly listed metadata consumers opt into retirement.
    storage.verify_partition = verify
    for module in (frozen_runner, modules['plan6_selection'], modules['plan6_final'], runner):
        if module is not None:
            module.verify_partition = verify
    def loadable(folder, identity=None):
        folder = Path(folder)
        try:
            key = folder.absolute().relative_to(Path(run).resolve()/'models').parts[0]
        except (ValueError, IndexError):
            return strict(folder, identity)
        if release_record(run, key) is not None:
            raise RuntimeError('Candidate weights were retired; reproduce the selected configuration into a new run before loading')
        return strict(folder, identity)
    modules['plan6_model_io'].verify_partition = loadable
    return strict
