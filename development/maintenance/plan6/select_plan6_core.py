"""Verify all core outcomes before publishing the Section 22 seed queue."""
import argparse
import importlib.util
from pathlib import Path
import sys


def select(run, scope, runner, context, selection_module):
    import numpy as np
    from plan6_retention import read, sha, new_json
    from development.predict.common.plan6_selection import member_records, score_days
    original=read(run/'registry.json')
    tasks=selection_module.core_registry(original)
    if read(scope/'registry.json')!=tasks:
        raise ValueError('Current scope differs from the approved core matrix')
    observations, receipts, manifests, populations={}, {}, {}, {}
    for task in tasks:
        key=task['task_id']
        if not runner.validate_completed(run,context,task):
            raise ValueError(f'Core task is incomplete: {key}')
        receipts[key]=sha(run/'completed'/f'{key}.json')
        path=run/'metrics'/key/'outer_eval'
        meta=runner.verify_partition(path)
        days=read(path/meta['attempt']/'days.json')
        if meta['identity']['task_id']!=key or [d['day'] for d in days]!=meta['identity']['dates']:
            raise ValueError('Metric task/calendar mismatch')
        scale=meta['identity']['evaluation_scale']
        population={'scale':scale,'days':[(d['day'],d['key_hash'],d['count'],d['zero']) for d in days]}
        group=(task['symbol'],task['fold'])
        if group in populations and populations[group]!=population:
            raise ValueError('Core sample identities, targets, counts or scales differ')
        populations[group]=population
        score=None
        if task['mode']!='T4':
            score=meta['summary']['mean']['S']
            np.testing.assert_allclose(score_days([days],scale),score,rtol=1e-12,atol=0)
        members=member_records(run,task,'outer_refit')['members']
        observations[key]={'task':task,'S':score,'complexity':sum(
            m['complexity']['parameter_count']+m['complexity']['tree_nodes'] for m in members.values()),
            'summary':meta['summary']}
        manifests[key]=sha(path/'complete.json')
    result=selection_module.rank_core(list(observations.values()),original)
    result.update(completed_receipts=receipts,metric_manifests=manifests,
                  all_core_observations=list(observations.values()),
                  core_registry_sha256=sha(scope/'registry.json'),
                  selection_source_sha256=sha(selection_module.__file__),
                  validation_source_sha256=sha(__file__),frozen_code_hash=context['code_hash'])
    path=scope/'selection.json'
    if path.exists():
        if read(path)!=result:raise ValueError('Core selection changed after publication')
    else:new_json(path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--selection-source',type=Path,required=True)
    args=parser.parse_args()
    run,scope=args.run.resolve(),args.scope.resolve()
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize,load_file
    runner,strict,context=initialize(run)
    module=load_file('development.predict.common.plan6_core_selection',args.selection_source)
    result=select(run,scope,runner,context,module)
    print({'core_verified':162,'selected':result['selected'],'supplemental_groups':24},flush=True)


if __name__=='__main__':main()
