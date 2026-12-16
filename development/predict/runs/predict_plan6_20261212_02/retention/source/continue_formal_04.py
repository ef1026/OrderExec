"""Continue the existing formal run only after each registered phase succeeds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

RUN = next(p for p in Path(__file__).resolve().parents if p.name == 'development').parent / 'development/predict/runs/predict_plan6_20261212_02'
sys.path.insert(0, str(RUN/'source'))
from development.predict.run_plan6 import verify_static, verify_code, host_memory, gpu_available
from development.predict.common.plan6_storage import digest, json_new
from plan6_retention import policy as retention_policy
ROOT = RUN.parents[3]
POLICY = RUN/'scheduling/runtime_policy_02.json'
ENTRY = RUN/'retention/source/run_with_retention.py'
GIB = 1024**3


def process_identity(pid):
    try:
        p = Path('/proc')/str(pid)
        return {'start_ticks': int((p/'stat').read_text().rsplit(')', 1)[1].split()[19]),
                'cmdline': (p/'cmdline').read_bytes().split(b'\0')}
    except (FileNotFoundError, ProcessLookupError):
        return None


def passed_schedule(record, phase, count):
    return (record.get('passed') is True and record.get('phase') == phase
            and record.get('completed') == record.get('expected') == count and record.get('failures') == [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    retention_policy(RUN)
    verify_static(RUN)
    context = json.loads((RUN/'context.json').read_text())
    assert verify_code(RUN) == context['code_hash']
    policy_hash = digest(POLICY)
    scheduler_hash = digest(ROOT/'development/predict/run_plan6.py')
    observer_hash = digest(ROOT/'development/predict/common/plan6_resources.py')
    owner = json.loads((RUN/'scheduling/scheduler.lock').read_text())
    initial = process_identity(owner['pid'])
    assert initial and b'schedule' in initial['cmdline'] and str(RUN).encode() in initial['cmdline']
    tasks = json.loads((RUN/'registry.json').read_text())
    assert len(tasks) == 4299
    folder = RUN/'scheduling/continuation_04'
    if folder.exists():
        raise FileExistsError('Continuation attempt already exists; use an audited new attempt')
    if args.check_only:
        print(json.dumps({'passed': True, 'scheduler_pid': owner['pid'], 'scheduler_live_verified': True,
            'completed_now': len(list((RUN/'completed').glob('*.json'))), 'required_development': 4299,
            'actions_after_success': ['prepare-final', 'schedule --phase final', 'compare-final', 'compare-references', 'benchmark-final'],
            'commands_started': 0, 'report_and_delivery_still_required': True}))
        return
    folder.mkdir(exist_ok=False)
    journal = (folder/'events.jsonl').open('x')
    def emit(event, **fields):
        value = {'time_ns': time.time_ns(), 'event': event, **fields}
        journal.write(json.dumps(value)+'\n'); journal.flush()
        print(json.dumps(value), flush=True)
    json_new(folder/'identity.json', {'pid': os.getpid(), 'controller_sha256': digest(__file__),
        'code_hash': context['code_hash'], 'retention_policy_sha256': digest(RUN/'retention/policy.json'), 'runtime_policy_sha256': policy_hash, 'operational_scheduler_sha256': scheduler_hash, 'operational_observer_sha256': observer_hash, 'development_scheduler_pid': owner['pid'],
        'development_scheduler_start_ticks': initial['start_ticks'], 'scientific_settings_changed': False})
    emit('waiting_development', expected=4299)
    last_count = None
    last_retirement = 0.
    while process_identity(owner['pid']) == initial:
        count = sum((RUN/'completed'/f"{t['task_id']}.json").exists() for t in tasks)
        if count != last_count:
            emit('development_progress', completed=count, expected=4299)
            last_count = count
        if (RUN/'retention/activation.complete.json').exists() and time.monotonic()-last_retirement >= 300:
            retention_policy(RUN)
            retirement_env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                              'OPENBLAS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': ''}
            with (folder/f'retirement_{time.time_ns()}.log').open('x') as log:
                retired = subprocess.run(['taskset', '-c', '32-35', sys.executable, str(ENTRY),
                    '--run', str(RUN), '--action', 'retire-completed'], env=retirement_env,
                    cwd=RUN/'source', stdout=log, stderr=subprocess.STDOUT)
            if retired.returncode:
                raise RuntimeError('Candidate retirement failed; preserved evidence requires review')
            emit('completed_development_weights_retired')
            last_retirement = time.monotonic()
        time.sleep(30)
    receipt = RUN/'scheduling'/f"finished_{owner['started_ns']}.json"
    if not receipt.exists() or not passed_schedule(json.loads(receipt.read_text()), 'development', 4299):
        emit('stopped_for_development_review', receipt=str(receipt))
        raise RuntimeError('Development did not finish successfully; no downstream phase launched')
    emit('development_scheduler_passed', receipt_sha256=digest(receipt))
    admission = json.loads((RUN/'scheduling/admission.json').read_text())
    pool = sorted(os.sched_getaffinity(0))[:32]
    assert len(pool) == 32
    for thread in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(thread.name), set(pool))
        except ProcessLookupError:pass
    slots = [set(pool[i:i+4]) for i in range(0,32,4)]
    env = {**os.environ, 'PYTHONPATH': str(RUN/'source'), 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
           'OPENBLAS_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': str(admission['gpu_index']), 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
    for stage, extra in [('prepare-final', []), ('schedule', ['--phase', 'final']),
                         ('compare-final', []), ('compare-references', []), ('benchmark-final', [])]:
        # Preparation retains room for the final shared cache before it begins.
        reserve_disk = 32*GIB if stage == 'prepare-final' else 2*GIB
        reserve_ram = 64*GIB if stage == 'prepare-final' else 32*GIB
        announced = False
        while True:
            total, available = host_memory()
            needs_gpu = stage in ('prepare-final', 'compare-references', 'benchmark-final')
            ready = (shutil.disk_usage(RUN).free >= 10*GIB+reserve_disk and available-reserve_ram >= .2*total
                     and (not needs_gpu or gpu_available(admission['gpu_index'], admission['gpu_reservation_bytes'])))
            if ready:break
            if not announced:
                emit('waiting_resources', stage=stage, disk_required_bytes=10*GIB+reserve_disk, ram_reservation_bytes=reserve_ram)
                announced = True
            time.sleep(30)
        verify_static(RUN)
        assert verify_code(RUN) == context['code_hash']
        retention_policy(RUN)
        command = [sys.executable, '-u', str(ENTRY), '--action', stage, '--run', str(RUN), *extra]
        stage_env, stage_cwd = env, RUN/'source'
        if stage == 'schedule':
            assert digest(POLICY) == policy_hash and digest(ROOT/'development/predict/run_plan6.py') == scheduler_hash
            assert digest(ROOT/'development/predict/common/plan6_resources.py') == observer_hash
            command += ['--runtime-policy', str(POLICY)]
            stage_env, stage_cwd = {**env, 'PYTHONPATH': str(ROOT)}, ROOT
        assignments = {}
        with (folder/f'{stage}.log').open('x') as log:
            process = subprocess.Popen(command, cwd=stage_cwd, env=stage_env, stdout=log, stderr=subprocess.STDOUT)
            emit('stage_started', stage=stage, pid=process.pid, command=command)
            while process.poll() is None:
                try:
                    children = (Path('/proc')/str(process.pid)/'task'/str(process.pid)/'children').read_text().split()
                except FileNotFoundError:
                    children = []
                live = {int(pid) for pid in children if stage != 'schedule' and (p := process_identity(int(pid))) and sys.executable.encode() in p['cmdline']}
                assignments = {pid: slot for pid,slot in assignments.items() if pid in live}
                for pid in live:
                    if pid not in assignments:
                        unused = [i for i in range(8) if i not in assignments.values()]
                        assignments[pid] = unused[0] if unused else pid % 8
                        emit('child_cpu_assignment', stage=stage, pid=pid, cpus=sorted(slots[assignments[pid]]))
                    try:
                        for thread in (Path('/proc')/str(pid)/'task').iterdir():
                            try:os.sched_setaffinity(int(thread.name), slots[assignments[pid]])
                            except ProcessLookupError:pass
                    except FileNotFoundError:pass
                time.sleep(1)
        emit('stage_exited', stage=stage, returncode=process.returncode)
        if process.returncode:
            raise RuntimeError(f'{stage} failed; later phases were not launched')
        if stage == 'schedule':
            receipts = [json.loads(p.read_text()) for p in (RUN/'scheduling').glob('finished_*.json')]
            if not any(passed_schedule(r, 'final', 134) for r in receipts):
                raise RuntimeError('Final scheduler returned without a complete successful receipt')
    json_new(folder/'phases_complete.json', {'computational_phases_finished': True,
        'all_experiments_complete': False, 'report_and_delivery_audit_required': True})
    emit('computational_phases_finished_report_pending')
    journal.close()


if __name__ == '__main__':
    main()
