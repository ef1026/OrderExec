"""Section 22: complete-core selection and the fixed supplemental seed registry."""
from collections import defaultdict
import math

import numpy as np


EXTRA_ROUTES = {
    'lightgbm': {('T0-I','W0'),('T3','W0'),('T4','W0'),('T1','W1'),('T1','W3')},
    'catboost': {('T0-I','W0'),('T0-J','W0'),('T2','W0')},
    'mlp': {('T0-I','W0'),('T0-J','W0'),('T2','W0'),('T3','W0'),('T4','W0'),('T1','W1'),('T1','W3')},
}


def core_registry(original):
    result = [t for t in original if t['pack']=='P2' and t['config']=='A' and t['seed']==0
              and (t['mode'],t['window']) in {('T1','W0')} | EXTRA_ROUTES.get(t['family'],set())]
    if len(result)!=162 or len({t['task_id'] for t in result})!=162:
        raise ValueError('Expected exactly the approved 162 core identities')
    return result


def candidate_key(task):
    return (task['symbol'], task['family'], task['mode'], task['window'])


def rank_core(records, original):
    expected = {t['task_id']: t for t in core_registry(original)}
    if (len(records)!=162 or {r['task']['task_id'] for r in records} != set(expected)
            or any(expected.get(r['task']['task_id']) != r['task'] for r in records)):
        raise ValueError('Selection requires all 162 unchanged core tasks, without duplicates')
    groups = defaultdict(list)
    for record in records:
        task = record['task']
        groups[candidate_key(task)].append(record)
        if task['mode'] != 'T4' and (record['S'] is None or not math.isfinite(record['S'])):
            raise ValueError('A nonfinite mean score prevents selection; investigate without dropping the task')
    ranking, quantile, reference = [], [], []
    for key, rows in sorted(groups.items()):
        if len(rows)!=3 or {r['task']['fold'] for r in rows}!={1,2,3}:
            raise ValueError('Every configuration requires all three time folds')
        rows.sort(key=lambda r:r['task']['fold'])
        item = {'symbol':key[0], 'family':key[1], 'mode':key[2], 'window':key[3],
                'pack':'P2', 'config':'A', 'source_task_ids':[r['task']['task_id'] for r in rows],
                'outer_member_complexity_sum':sum(r['complexity'] for r in rows)}
        if key[2]=='T4':
            quantile.append(item)
            continue
        scores=[r['S'] for r in rows]
        item.update(fold_S=scores, mean_S=float(np.mean(scores)), fold_S_sample_std=float(np.std(scores,ddof=1)))
        (reference if key[1]=='ridge' else ranking).append(item)
    selected=[]
    for symbol in ('IM','ETF'):
        candidates=[r for r in ranking if r['symbol']==symbol]
        if len(candidates)!=24:
            raise ValueError('Expected 24 non-Ridge mean configurations per symbol')
        candidates.sort(key=lambda r:(r['mean_S'],r['fold_S_sample_std'],r['outer_member_complexity_sum'],
                                      r['family'],r['mode'],r['window']))
        for position,row in enumerate(candidates,1):row['rank_within_symbol']=position
        selected.extend(candidates[:2])
    selected_keys={candidate_key(row) for row in selected}
    supplemental=[t for t in original if candidate_key(t) in selected_keys and t['pack']=='P2'
                  and t['config']=='A' and t['seed'] in (1,2)]
    if len(supplemental)!=24 or len({t['task_id'] for t in supplemental})!=24:
        raise ValueError('Supplemental registry must contain exactly 24 original seed identities')
    return {'ranking':sorted(ranking,key=lambda r:(r['symbol'],r['rank_within_symbol'])),
            'selected':selected,'quantile_routes':quantile,'ridge_references':reference,
            'supplemental_registry':supplemental,'core_development_groups':162,'supplemental_groups':24,
            'final_training_groups':14,'historical_periods_used_for_selection':False,
            'selection_rule':'equal mean of three outer-fold S; exact ties: sample std(ddof=1), summed outer member parameter_count+tree_nodes, family/mode/window lexical order',
            'same_family_distinct_configurations_allowed':True,'selection_repeated_after_seed_review':False}
