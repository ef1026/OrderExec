"""Section 22 final registry: four fixed configurations, three seeds, two Ridges."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .plan6_core_selection import candidate_key, core_registry
from .plan6_registry import NEURAL, SEQUENCE, dimensions, task_id
from .plan6_selection import member_records, final_calibration_mapping
from .plan6_storage import digest, fingerprint, json_new, verify_partition


def selected_round_mapping(tasks, records, route):
    """Use the selected window's nine records, never substitute W0 records."""
    family=route['family']
    selected=[t for t in tasks if candidate_key(t)==candidate_key(route)
              and t['pack']=='P2' and t['config']=='A']
    expected={(fold,seed) for fold in (1,2,3) for seed in ((0,) if family=='ridge' else (0,1,2))}
    if len(selected)!=len(expected) or {(t['fold'],t['seed']) for t in selected}!=expected:
        raise ValueError('Incomplete selected-route fold/seed coverage')
    members=[records[t['task_id']]['members'] for t in selected]
    if any(set(m)!=set(members[0]) for m in members):raise ValueError('Round mapping member mismatch')
    choices={}
    for name in members[0]:
        choices[name]={}
        if any(set(m[name]['selection'])!=set(members[0][name]['selection']) for m in members):
            raise ValueError('Round mapping branch mismatch')
        for branch in sorted(members[0][name]['selection']):
            source=[m[name]['selection'][branch] for m in members]
            if family=='ridge':
                identities=[item['identity'] for item in source]
                counts=Counter(fingerprint(value) for value in identities)
                tied={fingerprint(value):value for value in identities if counts[fingerprint(value)]==max(counts.values())}
                choice={'identity_candidates':list(tied.values()),'actual_fits':1}
            elif family in NEURAL:
                choice={'epochs':min(50,math.ceil(np.median([item['epochs'] for item in source]))),'actual_fits':1}
            else:
                rounds=[item['rounds'] for item in source if item['rounds'] is not None]
                choice=({'rounds':400 if family in ('extra_trees','random_forest') else min(2000,math.ceil(np.median(rounds))),
                         'actual_fits':1} if rounds else source[0])
            choices[name][branch]=choice
    return {'selected':choices,'fallback_same_family_target_A':False,
            'source_task_ids':[t['task_id'] for t in selected],
            'source_window':route['window'],'rule':'original branch median rule on all selected-route folds and seeds'}


def final_task(route,seed):
    task={key:route[key] for key in ('symbol','family','mode','window')}
    task.update(pack='P2',config='A',seed=seed,fold='final',lag_ms=None,sequence=task['family'] in SEQUENCE)
    task.update(task_id=task_id(task),input_dim=dimensions(task['symbol'],'P2'),
                purpose='reference' if task['family']=='ridge' else 'mean')
    return task


def build_draft(run,scope,runner,context):
    run,scope=Path(run),Path(scope)
    original=json.loads((run/'registry.json').read_text())
    selection=json.loads((scope/'selection.json').read_text())
    tasks=core_registry(original)+selection['supplemental_registry']
    if len(tasks)!=186 or len({t['task_id'] for t in tasks})!=186:
        raise ValueError('Final freezing requires 186 distinct development identities')
    inner,manifests,receipts,populations={},{},{},{}
    for task in tasks:
        key=task['task_id']
        if not runner.validate_completed(run,context,task):raise ValueError('Incomplete development task: '+key)
        path=run/'metrics'/key/'outer_eval';meta=runner.verify_partition(path)
        days=json.loads((path/meta['attempt']/'days.json').read_text())
        population={'scale':meta['identity']['evaluation_scale'],
                    'days':[(d['day'],d['key_hash'],d['count'],d['zero']) for d in days]}
        group=(task['symbol'],task['fold'])
        if group in populations and populations[group]!=population:
            raise ValueError('Supplemental seed evaluation population changed')
        populations[group]=population
        inner[key]=member_records(run,task,'inner_fit')
        manifests[key]=digest(path/'complete.json');receipts[key]=digest(run/'completed'/f'{key}.json')
    for key,expected in selection['completed_receipts'].items():
        if receipts[key]!=expected:raise ValueError('Core receipt changed after candidate selection')
    final=[]
    for route in selection['selected']+selection['ridge_references']:
        mapping=selected_round_mapping(tasks,inner,route)
        for seed in ((0,) if route['family']=='ridge' else (0,1,2)):
            final.append({'task':final_task(route,seed),'round_mapping':mapping,
                          'calibration_mapping':final_calibration_mapping(run,tasks,mapping,seed,route['mode'])})
    if len(final)!=14 or len({e['task']['task_id'] for e in final})!=14:raise ValueError('Expected 14 distinct final tasks')
    result={'scope':'core162','development_groups':186,'core_development_groups':162,'supplemental_groups':24,
            'core_selection_path':str(scope/'selection.json'),'core_selection_sha256':digest(scope/'selection.json'),
            'final_groups':final,'metric_manifests':manifests,'completed_receipts':receipts,
            'final_periods_used_for_selection':False,'selection_repeated_after_seed_review':False,
            'round_mapping_source_sha256':digest(__file__),'frozen_code_hash':context['code_hash']}
    path=run/'selection.json'
    if path.exists():
        if json.loads(path.read_text())!=result:raise ValueError('Final draft changed')
    else:json_new(path,result)
    return result


def final_entries(run):
    run=Path(run)
    lock=json.loads((run/'selection.lock.json').read_text())
    if (lock.get('scope')!='core162' or lock['development_groups']!=186 or lock['core_development_groups']!=162
            or lock['supplemental_groups']!=24 or lock['final_periods_used_for_selection']
            or lock['selection_repeated_after_seed_review'] or len(lock['metric_manifests'])!=186):
        raise ValueError('Invalid scoped final selection lock')
    path=Path(lock['core_selection_path'])
    if digest(path)!=lock['core_selection_sha256']:raise ValueError('Core selection changed')
    selection=json.loads(path.read_text())
    expected=[final_task(route,seed) for route in selection['selected']+selection['ridge_references']
              for seed in ((0,) if route['family']=='ridge' else (0,1,2))]
    entries=lock['final_groups']
    if len(expected)!=14 or [e['task'] for e in entries]!=expected or len({t['task_id'] for t in expected})!=14:
        raise ValueError('Final registry differs from the four selected configurations and two Ridges')
    draft=json.loads((run/'selection.json').read_text())
    if {k:v for k,v in lock.items() if k!='interface_probe_sha256'}!=draft:
        raise ValueError('Final lock differs from its frozen draft')
    probe=run/'audit/final_combo_probe_01/complete.json'
    if digest(probe)!=lock['interface_probe_sha256']:raise ValueError('Final probe evidence changed')
    record=json.loads(probe.read_text())
    if (not record['passed'] or record['failures'] or len(record['results'])!=14
            or {r['task_id'] for r in record['results']}!={t['task_id'] for t in expected}):
        raise ValueError('Incomplete final interface checks')
    return entries


def prepare_final(context):
    """Called only after all development metrics and the selection lock exist."""
    from .plan6_population import evaluation_scale
    from .plan6_final import PERIODS
    run, cache, root = (Path(context[key]) for key in ("output_run", "cache_run", "root"))
    final_entries(run)
    lock = json.loads((run/"selection.lock.json").read_text())
    if len(lock["metric_manifests"]) != 186:
        raise ValueError("incomplete development evidence")
    for task, expected in lock["metric_manifests"].items():
        path = run/"metrics"/task/"outer_eval"
        if digest(path/"complete.json") != expected:
            raise ValueError("development evidence changed after selection")
        verify_partition(path)
    contract = json.loads((cache/"schemas"/f"{context['schema_hash']}.json").read_text())
    for name, expected in contract["code"].items():
        if digest(root/name) != expected:
            raise ValueError("original cache-builder source changed")
    receipt_path = run/"audit/cache_final_01.json"
    if not receipt_path.exists():
        admission = json.loads((run/"scheduling/admission.json").read_text())
        if shutil.disk_usage(cache).free < 10*1024**3+admission["final_cache_reservation_bytes"]:
            raise OSError("final cache preparation lacks its reserved space above the 10 GiB floor")
        # Execute the verified original cache builder at its original canonical
        # path so its schema identity remains identical to the development cache.
        subprocess.run([sys.executable, "-m", "development.predict.common.plan6_data", "--root", str(root),
            "--run", str(cache), "--audit", str(cache/"audit/data_01"), "--start", "2025-01-01", "--end", "2026-11-30",
            "--workers", "2", "--receipt", str(receipt_path)], cwd=root,
            env={**os.environ, "PYTHONPATH": str(root)}, check=True)
    receipt = json.loads(receipt_path.read_text())
    if receipt["schema_hash"] != context["schema_hash"]:
        raise ValueError("final cache schema differs from frozen models")
    audited = [json.loads(line) for line in (cache/"audit/data_01/days.jsonl").read_text().splitlines()]
    expected_days = {(row["symbol"], row["day"]) for row in audited if "2025-01-01" <= row["day"] <= "2026-11-30"}
    actual_days = [(row["symbol"], row["day"]) for row in receipt["partitions"]]
    if set(actual_days) != expected_days or len(actual_days) != len(expected_days):
        raise ValueError("historical cache date coverage is incomplete or duplicated")
    for symbol in ("IM", "ETF"):
        dates = context["calendars"][symbol]
        if max(dates) > "2024-12-31":
            raise ValueError("final training calendar includes review-period data")
        path = run/"scales"/f"{symbol}_final_fit.json"
        record = {"dates": dates, "scale": evaluation_scale(cache, context["schema_hash"], symbol, dates).record()}
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError("final evaluation scale changed")
        else:
            json_new(path, record)
    ready = {"selection_lock_sha256": digest(run/"selection.lock.json"), "cache_receipt_sha256": digest(receipt_path),
             "expected_final_groups": 14, "scope": "core162", "periods": {k: list(v) for k, v in PERIODS.items()},
             "evaluation_scale_sha256": {symbol: digest(run/"scales"/f"{symbol}_final_fit.json") for symbol in ("IM", "ETF")}}
    path = run/"audit/final_ready.json"
    if path.exists():
        if json.loads(path.read_text()) != ready:
            raise ValueError("final preparation changed")
    else:
        json_new(path, ready)
    return ready


