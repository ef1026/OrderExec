"""Exercise retention on hard-linked copies; original task paths stay intact."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from plan6_retention import new_json, read, retire_development_task, sha
from run_with_retention import initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = run.parents[3]
    clone = output/'copy'
    clone.mkdir()
    try:
        for name in (*read(run/'freeze.complete.json')['files'], 'freeze.complete.json'):
            destination = clone/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(run/name, destination)
        (clone/'source').symlink_to(run/'source', target_is_directory=True)
        operational = clone/'retention/source'
        operational.mkdir(parents=True)
        sources = [root/'development/maintenance'/name for name in
                   ('plan6_retention.py', 'run_with_retention.py')]
        sources += [root/'development/predict/run_plan6.py', root/'development/predict/common/plan6_resources.py']
        for source in sources:
            shutil.copy2(source, operational/source.name)
        new_json(clone/'retention/policy.json', {
            'protocol': 'plan6_evaluated_weights_v1', 'allowed_weight_names': ['model.pt', 'models.joblib'],
            'allowed_stages': ['inner_fit', 'outer_refit'],
            'source_sha256': {str(p.relative_to(clone)): sha(p) for p in operational.iterdir()},
            'probe_only': True, 'original_run': str(run)})
        tasks = {}
        for receipt in sorted((run/'completed').glob('*.json')):
            task = read(receipt)['task']
            tasks.setdefault(task['family'], task)
        (clone/'completed').mkdir()
        original_hashes = {}
        for task in tasks.values():
            key = task['task_id']
            os.link(run/'completed'/f'{key}.json', clone/'completed'/f'{key}.json')
            for kind in ('models', 'metrics', 'predictions'):
                shutil.copytree(run/kind/key, clone/kind/key, copy_function=os.link)
            for p in (run/'models'/key).rglob('*'):
                if p.is_file():
                    original_hashes[str(p)] = sha(p)
        runner, strict, context = initialize(clone)
        training = importlib.import_module('development.predict.common.plan6_train')
        prediction = importlib.import_module('development.predict.common.plan6_predict')
        selection = importlib.import_module('development.predict.common.plan6_selection')
        model_io = importlib.import_module('development.predict.common.plan6_model_io')
        assert training.verify_partition is strict and prediction.verify_partition is strict
        sys.path.insert(0, str(root/'development/report'))
        from export_plan6_final_inventory import model_members
        original_selection = {}
        for task in tasks.values():
            assert runner.validate_completed(clone, context, task)
            for stage in ('inner_fit', 'outer_refit'):
                original_selection[(task['task_id'], stage)] = selection.member_records(clone, task, stage)
            member = next((clone/'models'/task['task_id']/'outer_refit').glob('*/complete.json')).parent
            model_io.FrozenModel(member, device='cpu')
        results = []
        for task in tasks.values():
            results.append(retire_development_task(clone, task, runner.validate_completed, strict))
            assert runner.validate_completed(clone, context, task)
            for stage in ('inner_fit', 'outer_refit'):
                assert selection.member_records(clone, task, stage) == original_selection[(task['task_id'], stage)]
                assert model_members(clone, task, stage)
            member = next((clone/'models'/task['task_id']/'outer_refit').glob('*/complete.json')).parent
            try:
                model_io.FrozenModel(member, device='cpu')
            except RuntimeError as error:
                assert 'retired' in str(error)
            else:
                raise AssertionError('Retired candidate was reported loadable')
        # Fresh process proves restart/CLI compatibility, rather than relying on
        # modified module state in this probe process.
        command = [sys.executable, str(operational/'run_with_retention.py'), '--run', str(clone), '--action', 'verify']
        with (output/'fresh_process_verify.log').open('x') as log:
            subprocess.run(command, cwd=run/'source', check=True, stdout=log, stderr=subprocess.STDOUT)
        command = [sys.executable, str(operational/'run_with_retention.py'), '--run', str(clone),
                   '--action', 'report', '--report', 'export_plan6_inventory.py', '--output', str(output/'inventory')]
        with (output/'report.log').open('x') as log:
            subprocess.run(command, cwd=run/'source', check=True, stdout=log, stderr=subprocess.STDOUT)
        inventory = read(output/'inventory/complete.json')
        assert inventory['states']['verified_completed'] == len(tasks)
        fits = [json.loads(line) for line in (output/'inventory/fit_inventory.jsonl').read_text().splitlines()]
        assert all(artifact['storage_state'] == 'retired_after_evaluation' and artifact['retained_bytes'] == 0
                   for row in fits for name, artifact in row['artifacts'].items() if name in ('model.pt', 'models.joblib'))
        command = [sys.executable, str(operational/'run_with_retention.py'), '--run', str(clone),
                   '--action', 'retire-completed']
        result = subprocess.run(command, cwd=run/'source', capture_output=True, text=True)
        (output/'unactivated_retirement_rejected.log').write_text(result.stdout+result.stderr)
        assert result.returncode != 0 and 'activation.complete.json' in result.stderr
        for name, expected in original_hashes.items():
            assert sha(name) == expected
        new_json(output/'complete.json', {
            'passed': True, 'probe_only': True, 'families': sorted(tasks), 'tasks': len(tasks),
            'strict_training_aliases_preserved': True, 'retired_model_load_rejected': True,
            'selection_records_unchanged': True, 'report_member_metadata_readable': True,
            'fresh_process_restart_verified': True, 'original_files_sha256': original_hashes,
            'full_development_inventory_verified': True, 'artifact_storage_states_verified': True,
            'unactivated_production_retirement_rejected': True,
            'results': results, 'probe_source_sha256': sha(__file__), 'time_ns': time.time_ns(),
            'production_weights_released': False, 'all_experiments_complete': False})
        print(json.dumps({'passed': True, 'families': sorted(tasks), 'tasks': len(tasks)}))
    except Exception as error:
        new_json(output/f'failure_{time.time_ns()}.json', {'exception': repr(error)})
        raise


if __name__ == '__main__':
    main()
