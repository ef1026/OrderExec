"""Evaluate the existing plan6 section 13.4 rules without fitting or selection."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from development.report.export_plan6_figures import read, verified_inputs


def evaluate_family(symbol, family, periods, tests, route):
    """Keep historical improvement, horizon protection and interfaces separate."""
    keys = ('historical_2025', 'historical_2026')
    if set(periods) != set(keys) or set(tests) != set(keys):
        raise ValueError('Both registered historical periods are required')
    if [r['fold'] for r in route] != [1, 2, 3]:
        raise ValueError('All three registered development folds are required')
    history = {}
    for split in keys:
        result, test = periods[split], tests[split]
        if (result['symbol'], result['family'], result['split']) != (symbol, family, split):
            raise ValueError('Historical comparison identity differs')
        if (test['symbol'], test['family'], test['split']) != (symbol, family, split):
            raise ValueError('Primary test identity differs')
        ridge = result['baselines']['P2_ridge']
        delta = ridge['family_daily']['intervals']['delta_S']['observed']
        model_mse = np.asarray(result['seed_metrics']['mse']['mean'], float)
        baseline_mse = np.asarray(ridge['metrics']['mse'], float)
        # Both symbols' preregistered key horizons occupy indices 1 and 2.
        finite = np.isfinite(model_mse[[1, 2]]) & np.isfinite(baseline_mse[[1, 2]])
        guard = bool(finite.all() and (model_mse[[1, 2]] <= 1.01*baseline_mse[[1, 2]]).all())
        per_seed = []
        for seed, metric in enumerate(result['per_seed_metrics']):
            mse = np.asarray(metric['mse'], float)
            per_seed.append({'seed': seed, 'S_model': metric['S'], 'S_ridge': ridge['metrics']['S'],
                'improves_S': metric['S'] is not None and metric['S'] < ridge['metrics']['S'],
                'key_horizon_guard': bool(np.isfinite(mse[[1, 2]]).all() and finite.all()
                                         and (mse[[1, 2]] <= 1.01*baseline_mse[[1, 2]]).all())})
        if len(per_seed) != 3:
            raise ValueError('All three final seeds are required')
        zero_delta = result['baselines']['zero']['family_daily']['intervals']['delta_S']['observed']
        history[split] = {'delta_S_vs_ridge': delta, 'improves_S_vs_ridge': delta is not None and delta < 0,
            'holm_p': test['p_holm'], 'holm_reject_005': test['reject_005'],
            'delta_S_vs_zero': zero_delta, 'improves_S_vs_zero': zero_delta is not None and zero_delta < 0,
            'key_horizon_seconds': [2, 4] if symbol == 'IM' else [6, 12],
            'model_key_horizon_mse': [result['seed_metrics']['mse']['mean'][h] for h in (1, 2)],
            'ridge_key_horizon_mse': [ridge['metrics']['mse'][h] for h in (1, 2)],
            'key_horizon_guard_family_mean': guard,
            'key_horizon_guard_aggregation': 'Mean of seed MSE; per-seed checks reported separately, not substituted as an additional selection rule.',
            'per_seed': per_seed, 'all_seeds_improve_S': all(s['improves_S'] for s in per_seed),
            'block_5_delta_S_interval': ridge['family_block_5']['intervals']['delta_S']}
    improving_folds = sum(r['model_S'] is not None and r['ridge_S'] is not None and r['model_S'] < r['ridge_S'] for r in route)
    historical = improving_folds >= 2 and all(r['improves_S_vs_ridge'] and r['holm_reject_005'] for r in history.values())
    return {'symbol': symbol, 'family': family, 'historical_periods': history,
        'development_route': route, 'development_improving_folds': improving_folds,
        'historical_improvement_candidate': historical,
        'key_horizon_guard_both_periods': all(r['key_horizon_guard_family_mean'] for r in history.values()),
        'beats_zero_S_both_periods': all(r['improves_S_vs_zero'] for r in history.values()),
        'all_seeds_improve_S_both_periods': all(r['all_seeds_improve_S'] for r in history.values()),
        'technical_completion_or_interface_acceptance': 'Separate audit required; this record does not certify either.',
        'predictive_upgrade_declared': False}


def route_evidence(run, registry, entry):
    from development.predict.common.plan6_comparison import read_metrics, require_paired
    from development.predict.common.plan6_selection import score_days
    task = entry['task']
    sources = [t for t in registry if t['task_id'] in entry['round_mapping']['source_task_ids']]
    if len(sources) != 9 or {t['seed'] for t in sources} != {0, 1, 2}:
        raise ValueError('Selected training route lacks three folds and three seeds')
    route = []
    for fold in (1, 2, 3):
        chosen = sorted((t for t in sources if t['fold'] == fold), key=lambda t: t['seed'])
        if [t['seed'] for t in chosen] != [0, 1, 2]:
            raise ValueError('Selected route fold has missing or duplicated seeds')
        references = [t for t in registry if all(t[k] == v for k,v in {
            'symbol': task['symbol'], 'family': 'ridge', 'fold': fold, 'seed': 0,
            'pack': 'P2', 'mode': 'T1', 'config': 'A', 'window': 'W0'}.items())]
        if len(references) != 1:
            raise ValueError('Development P2 Ridge reference is ambiguous')
        reference = references[0]
        baseline, meta, baseline_hash = read_metrics(run, reference, 'outer_eval')
        data = [read_metrics(run, t, 'outer_eval') for t in chosen]
        for days, candidate_meta, _ in data:
            require_paired(days, baseline)
            if candidate_meta['evaluation_scale'] != meta['evaluation_scale']:
                raise ValueError('Route and reference evaluation scales differ')
        route.append({'fold': fold, 'model_S': score_days([d for d,_,_ in data], meta['evaluation_scale']),
            'ridge_S': score_days([baseline], meta['evaluation_scale']),
            'model_metric_sha256': {t['task_id']: d[2] for t,d in zip(chosen, data, strict=True)},
            'ridge_task_id': reference['task_id'], 'ridge_metric_sha256': baseline_hash,
            'settings': {k: chosen[0][k] for k in ('family','symbol','pack','mode','config','window')}})
    settings = ('family','symbol','pack','mode','config','window','lag_ms')
    direct = [t for t in registry if all(t[k] == task[k] for k in settings)]
    complete_direct = {(t['fold'],t['seed']) for t in direct} == {(f,s) for f in (1,2,3) for s in (0,1,2)} and len(direct)==9
    return route, {'final_combination_directly_registered_in_all_development_folds': complete_direct,
        'direct_combination_task_ids': [t['task_id'] for t in direct],
        'route_equals_final_combination': all(all(t[k] == task[k] for k in settings) for t in sources),
        'round_mapping_fallback_same_family_target_A': entry['round_mapping']['fallback_same_family_target_A'],
        'interpretation': 'The 2/3-fold criterion uses the registered P2/W0 training route underlying the fixed round mapping. It does not establish direct three-fold evidence for a different assembled final combination.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    contexts, _, comparison_hash = verified_inputs(run)
    from development.predict.common.plan6_storage import digest, json_new, verify_partition
    from development.predict.common.plan6_registry import FAMILIES
    from development.predict.common.plan6_final import final_entries
    folder = run/'metrics/final_comparison'
    meta = verify_partition(folder)
    tests = read(folder/meta['attempt']/'primary_tests_44.json')['tests']
    registry, entries = read(run/'registry.json'), final_entries(run)
    results = []
    for symbol in ('IM','ETF'):
        for family in FAMILIES:
            entry = next(e for e in entries if e['task']['symbol']==symbol and e['task']['family']==family
                         and e['task']['purpose']=='mean' and e['task']['seed']==0)
            route, identity = route_evidence(run, registry, entry)
            periods = {split: next(r for r in rows if r['family']==family)
                       for (s,split),rows in contexts.items() if s==symbol}
            primary = {t['split']: t for t in tests if t['symbol']==symbol and t['family']==family}
            results.append({**evaluate_family(symbol,family,periods,primary,route), **identity})
    if len(results)!=22:
        raise ValueError('All family/symbol acceptance records are required')
    if shutil.disk_usage(output.parent).free < 10*1024**3 + 16*1024**2:
        raise OSError('Acceptance output lacks space above the 10 GiB floor')
    output.mkdir(parents=True, exist_ok=False)
    json_new(output/'acceptance.json', results)
    json_new(output/'complete.json', {'records':len(results),'comparison_manifest_sha256':comparison_hash,
        'selection_lock_sha256':digest(run/'selection.lock.json'),'exporter_sha256':digest(__file__),
        'new_hypothesis_tests':0,'new_selection':False,'new_fits':0,'all_experiments_complete':False,
        'files':{'acceptance.json':{'bytes':(output/'acceptance.json').stat().st_size,'sha256':digest(output/'acceptance.json')}}})


if __name__ == '__main__':
    main()
