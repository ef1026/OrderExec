"""Replace only the waiting continuation controller; leave training untouched."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from plan6_retention import new_json, read, sha


def process(pid):
    p = Path('/proc')/str(pid)
    try:
        return {'pid': pid, 'start_ticks': int((p/'stat').read_text().rsplit(')', 1)[1].split()[19]),
                'command': (p/'cmdline').read_bytes().decode().split('\0')[:-1],
                'children': (p/'task'/str(pid)/'children').read_text().split()}
    except (FileNotFoundError, ProcessLookupError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--old-controller', type=int, required=True)
    parser.add_argument('--recover-failed-activation', type=Path)
    args = parser.parse_args()
    run, probe = args.run.resolve(), args.probe.resolve()
    root = run.parents[3]
    evidence = read(probe/'complete.json')
    if not (evidence['passed'] and evidence['full_development_inventory_verified']
            and evidence['artifact_storage_states_verified'] and len(evidence['families']) == 11):
        raise ValueError('Required real-task compatibility checks have not passed')
    sources = [root/'development/maintenance'/name for name in
               ('plan6_retention.py', 'run_with_retention.py', 'continue_formal_04.py')]
    sources += [root/'development/predict/run_plan6.py', root/'development/predict/common/plan6_resources.py']
    for source in sources:
        tested = probe/'copy/retention/source'/source.name
        if source.name != 'continue_formal_04.py' and sha(source) != sha(tested):
            raise ValueError(f'Operational source differs from tested copy: {source}')
    old = process(args.old_controller)
    owner = read(run/'scheduling/scheduler.lock')
    scheduler = process(owner['pid'])
    if args.recover_failed_activation:
        failed = args.recover_failed_activation.resolve()
        previous = read(failed/'activation.intent.json')
        if (old and old['command']) or (failed/'activation.complete.json').exists() or (failed/'tasks').exists():
            raise ValueError('Failed activation is not a pre-retirement, exited-controller state')
        if (not list(failed.glob('activation.failure_*.json'))
                or previous['old_controller']['pid'] != args.old_controller
                or previous['policy_sha256'] != sha(failed/'policy.json')
                or not scheduler or scheduler['start_ticks'] != previous['scheduler']['start_ticks']):
            raise ValueError('Failed activation evidence differs')
        for name, expected in previous['completed_receipts'].items():
            if sha(run/'completed'/name) != expected:
                raise ValueError('Completed receipt changed since failed activation')
        old = previous['old_controller']
    if (not old or old['children'] or not any(x.endswith('/continue_formal_03.py') for x in old['command'])
            or not scheduler or 'schedule' not in scheduler['command'] or str(run) not in scheduler['command']):
        raise ValueError('Expected waiting controller and active scheduler were not found')
    wait_identity = read(run/'scheduling/continuation_03/identity.json')
    if (wait_identity['pid'] != args.old_controller or wait_identity['development_scheduler_pid'] != owner['pid']
            or wait_identity['development_scheduler_start_ticks'] != scheduler['start_ticks']):
        raise ValueError('Controller no longer belongs to this development scheduler')
    folder = run/'retention'
    folder.mkdir(exist_ok=False)
    try:
        operational = folder/'source'
        operational.mkdir()
        for source in sources:
            shutil.copy2(source, operational/source.name)
        new_json(folder/'policy.json', {
            'protocol': 'plan6_evaluated_weights_v1', 'allowed_weight_names': ['model.pt', 'models.joblib'],
            'allowed_stages': ['inner_fit', 'outer_refit'],
            'source_sha256': {str(p.relative_to(run)): sha(p) for p in operational.iterdir()},
            'probe': str(probe/'complete.json'), 'probe_sha256': sha(probe/'complete.json'),
            'plan6_sha256_at_activation': sha(root/'plan/plan6.md'),
            'scientific_code_hash': read(run/'context.json')['code_hash'],
            'scope': 'Completed, exited development candidates only. Final weights remain protected.',
            'recovery_entrypoint': str(operational/'run_with_retention.py'),
            'running_scheduler': scheduler,
            'scheduler_compatibility': 'Existing parent verified pending tasks at startup; its dispatch/finish loop does not reload completed candidate weights. New schedulers and downstream consumers must use the retention entrypoint.'})
        env = {**os.environ, 'PYTHONPATH': str(run/'source'), 'OMP_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '6'}
        with (folder/'controller_check.log').open('x') as log:
            subprocess.run([sys.executable, str(operational/'continue_formal_04.py'), '--check-only'],
                           env=env, cwd=run/'source', check=True, stdout=log, stderr=subprocess.STDOUT)
        with (folder/'pre_activation_verification.log').open('x') as log:
            subprocess.run([sys.executable, str(operational/'run_with_retention.py'), '--run', str(run), '--action', 'verify'],
                           env=env, cwd=run/'source', check=True, stdout=log, stderr=subprocess.STDOUT)
        # Recheck the actual process identity immediately before signalling it.
        current_old = process(args.old_controller)
        old_matches = ((not current_old or not current_old['command']) if args.recover_failed_activation else current_old == old)
        if not old_matches or process(owner['pid'])['start_ticks'] != scheduler['start_ticks']:
            raise ValueError('Controller/scheduler changed during activation checks')
        receipts = {p.name: sha(p) for p in (run/'completed').glob('*.json')}
        new_json(folder/'activation.intent.json', {
            'old_controller': old, 'scheduler': scheduler, 'completed_receipts': receipts,
            'policy_sha256': sha(folder/'policy.json'), 'time_ns': time.time_ns(),
            'previous_failed_activation': None if not args.recover_failed_activation else str(failed),
            'training_workers_interrupted': False})
        if not args.recover_failed_activation:
            os.kill(args.old_controller, signal.SIGTERM)
        for _ in range(100):
            current = process(args.old_controller)
            if current is None or not current['command']:
                break
            time.sleep(.1)
        else:
            raise RuntimeError('Old continuation did not exit; no replacement started')
        logfile = 'continuation_04_recovery_01.txt' if args.recover_failed_activation else 'continuation_04.txt'
        with (run/'logs'/logfile).open('x') as log:
            new = subprocess.Popen([sys.executable, '-u', str(operational/'continue_formal_04.py')],
                                   env=env, cwd=run/'source', stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        for _ in range(200):
            identity = run/'scheduling/continuation_04/identity.json'
            if new.poll() is not None:
                raise RuntimeError(f'New continuation exited: {new.returncode}')
            if identity.exists() and read(identity)['pid'] == new.pid:
                break
            time.sleep(.1)
        else:
            raise RuntimeError('New continuation did not confirm its identity')
        for name, expected in receipts.items():
            if sha(run/'completed'/name) != expected:
                raise ValueError('Completed training receipt changed during controller switch')
        if process(owner['pid'])['start_ticks'] != scheduler['start_ticks']:
            raise ValueError('Training scheduler changed during switch')
        new_json(folder/'activation.complete.json', {
            'production_retirement_enabled': True, 'policy_sha256': sha(folder/'policy.json'),
            'old_controller_pid': args.old_controller, 'new_controller': process(new.pid),
            'development_scheduler_pid': owner['pid'], 'completed_receipts_preserved': len(receipts),
            'training_workers_interrupted': False, 'time_ns': time.time_ns(),
            'all_experiments_complete': False})
        print({'activated': True, 'new_controller_pid': new.pid, 'receipts_preserved': len(receipts)})
    except Exception as error:
        new_json(folder/f'activation.failure_{time.time_ns()}.json', {'exception': repr(error)})
        raise


if __name__ == '__main__':
    main()
