"""Verified progress for the user-approved core scope; no early winner selection."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run,scope,output=(p.resolve() for p in (args.run,args.scope,args.output))
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize
    from plan6_retention import read,sha,new_json
    runner,strict,context=initialize(run)
    from export_plan6_inventory import live_workers
    tasks=read(scope/'registry.json')
    original={t['task_id']:t for t in read(run/'registry.json')}
    assert len(tasks)==162 and len({t['task_id'] for t in tasks})==162
    assert all(original[t['task_id']]==t for t in tasks)
    active,sample_time=live_workers(run)
    captured={t['task_id']:sha(run/'completed'/f"{t['task_id']}.json") for t in tasks
              if (run/'completed'/f"{t['task_id']}.json").exists()}
    rows=[]
    for task in tasks:
        key=task['task_id']
        state='live_worker_observed' if key in active else 'pending'
        row={**task,'snapshot_state':state,'observed_pid':active.get(key),
             'evaluation_kind':'quantile_only' if task['mode']=='T4' else 'mean',
             'completed_receipt_sha256':captured.get(key)}
        if key in captured:
            assert runner.validate_completed(run,context,task)
            assert sha(run/'completed'/f'{key}.json')==captured[key]
            meta=runner.verify_partition(run/'metrics'/key/'outer_eval')
            row.update(snapshot_state='verified_completed',summary=meta['summary'],
                       metric_manifest_sha256=sha(run/'metrics'/key/'outer_eval/complete.json'),
                       evaluation_days=len(meta['identity']['dates']),
                       candidate_weights_retired=(run/'retention/tasks'/key/'complete.json').exists())
        rows.append(row)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'core_ledger.jsonl').open('x') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    columns=['task_id','family','symbol','mode','window','fold','seed','snapshot_state','evaluation_kind',
             'S','zero_S',*[f'mse_h{i}' for i in range(6)],'candidate_weights_retired']
    with (output/'core_progress.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            item={k:row.get(k) for k in columns}
            if row.get('summary') and row['evaluation_kind']=='mean':
                mean=row['summary']['mean'];item['S']=mean['S'];item['zero_S']=row['summary']['zero']['S']
                item.update({f'mse_h{i}':v for i,v in enumerate(mean['mse'])})
            writer.writerow(item)
    states=dict(Counter(row['snapshot_state'] for row in rows))
    new_json(output/'complete.json',{'passed':True,'scope':'core162','core_registry_groups':162,
        'original_registry_groups':len(original),'original_noncore_groups_not_requested':len(original)-162,
        'states':states,'completed_receipts_verified':captured,'scope_registry_sha256':sha(scope/'registry.json'),
        'retention_policy_sha256':sha(run/'retention/policy.json'),'frozen_code_hash':context['code_hash'],
        'core_development_complete':len(captured)==162,'candidate_selection_performed':False,
        'additional_seed_groups_planned':24,'final_training_groups_planned':14,
        'worker_sample_time_ns':sample_time,'snapshot_time_ns':time.time_ns(),'exporter_sha256':sha(__file__),
        'all_experiments_complete':False,
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in output.iterdir() if p.is_file()}})
    print(json.dumps({'scope':'core162','states':states,'all_experiments_complete':False}),flush=True)


if __name__=='__main__':main()
