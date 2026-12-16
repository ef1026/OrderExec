"""Opt-in operational entry point; scientific workers still use frozen source."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import time

from plan6_retention import (install_metadata_verifier, new_json, policy, read,
                             release_record, retire_development_task, sha)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def initialize(run):
    policy(run)
    sys.path.insert(0, str(run/'source'))
    frozen = importlib.import_module('development.predict.run_plan6')
    frozen.verify_static(run)
    context = read(run/'context.json')
    if frozen.verify_code(run) != context['code_hash']:
        raise ValueError('Frozen scientific code changed')
    operational = run/'retention/source'
    runner = load_file('development.predict.retention_operational_runner', operational/'run_plan6.py')
    observer = load_file('plan6_retention_observer', operational/'plan6_resources.py')
    runner.resource_observations = observer.resource_observations
    strict = install_metadata_verifier(run, runner)
    return runner, strict, context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--action', required=True, choices=(
        'schedule', 'prepare-final', 'compare-final', 'compare-references',
        'benchmark-final', 'verify', 'retire-completed', 'report'))
    parser.add_argument('--report', choices=(
        'export_plan6_inventory.py', 'export_plan6_final_inventory.py',
        'export_plan6_diagnostics.py', 'export_plan6_acceptance.py',
        'export_plan6_figures.py', 'render_report6.py', 'audit_report6.py'))
    args, rest = parser.parse_known_args()
    run = args.run.resolve()
    runner, strict, context = initialize(run)
    evidence = run/'retention/consumers'
    evidence.mkdir(exist_ok=True)
    import os
    new_json(evidence/f'{time.time_ns()}_{os.getpid()}.json', {
        'pid': os.getpid(), 'action': args.action, 'arguments': rest, 'report': args.report,
        'policy_sha256': sha(run/'retention/policy.json'), 'entrypoint_sha256': sha(__file__),
        'scientific_code_hash': context['code_hash'], 'loadable_models_required_for_inference': True})
    if args.action in ('verify', 'retire-completed'):
        if rest:
            raise ValueError('Unexpected verification/retirement arguments')
        if args.action == 'retire-completed':
            activation = read(run/'retention/activation.complete.json')
            if (activation.get('production_retirement_enabled') is not True
                    or activation['policy_sha256'] != sha(run/'retention/policy.json')):
                raise ValueError('Compatible continuation/recovery consumers are not activated')
        tasks = read(run/'registry.json')
        results = []
        for task in tasks:
            if not (run/'completed'/f"{task['task_id']}.json").exists():
                continue
            if args.action == 'retire-completed':
                if (run/'retention/tasks'/task['task_id']/'complete.json').exists():
                    release_record(run, task['task_id'])
                    continue  # Full retained-file checks run in verify/report audits.
                # For a new authorization, no removed weights exist; the
                # opt-in verifier delegates every member to strict validation.
                result = retire_development_task(run, task, runner.validate_completed, strict)
            else:
                result = {'task_id': task['task_id'],
                          'verified': runner.validate_completed(run, context, task)}
            results.append(result)
            print(json.dumps(result), flush=True)
        new_json(evidence/f'{args.action}_{time.time_ns()}.json', {
            'results': results, 'registered_development_groups': len(tasks),
            'all_experiments_complete': False})
    elif args.action == 'report':
        if args.report is None:
            raise ValueError('A registered report script is required')
        reports = Path(context['root'])/'development/report'
        sys.path.insert(0, str(reports))
        sys.argv = [str(reports/args.report), '--run', str(run), *rest]
        runpy.run_path(str(reports/args.report), run_name='__main__')
    else:
        sys.argv = [str(run/'retention/source/run_plan6.py'), args.action, '--run', str(run), *rest]
        runner.main()


if __name__ == '__main__':
    main()
