"""Verify that every delivered prediction partition contains statistics only."""
import argparse
from pathlib import Path
import sys

import numpy as np

from plan6_retention import new_json,read,sha


def check_memory_partition(folder,meta):
    if (meta['prediction_storage']!='memory' or meta['identity']['prediction_storage']!='memory'
            or set(meta['files'])!={'statistics.json'}):
        raise ValueError('Prediction partition is not statistics-only memory mode')
    if list(folder.rglob('outputs.npz')):raise ValueError('Per-row predictions were saved in an attempt')
    outputs=meta['output_hashes']
    if not outputs:raise ValueError('Missing prediction output fingerprints')
    size=0
    for value in outputs.values():
        shape=value['shape'];digest=value['sha256']
        if (not shape or shape[0]!=meta['ready_count'] or any(type(n)!=int or n<1 for n in shape)
                or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('Invalid prediction shape or fingerprint')
        size+=int(np.prod(shape))*np.dtype(value['dtype']).itemsize
    if size!=meta['raw_output_bytes']:raise ValueError('Prediction byte accounting differs')
    return size,meta['files']['statistics.json']['bytes']


def audit_tasks(run,tasks,verify):
    partitions=avoided=statistics=largest=0;manifests={}
    for task in tasks:
        key=task['task_id'];receipt=read(run/'completed'/f'{key}.json')
        splits=receipt['final_metric_sha256'] if task['fold']=='final' else {'outer_eval':receipt['artifacts']['metrics']}
        for split,expected in splits.items():
            metric=run/'metrics'/key/split
            if sha(metric/'complete.json')!=expected:raise ValueError('Metric receipt changed')
            meta=verify(metric)
            for day,digest in meta['identity']['prediction_manifests'].items():
                folder=run/'predictions'/key/split/task['symbol']/day
                if sha(folder/'complete.json')!=digest:raise ValueError('Prediction receipt changed')
                raw,stored=check_memory_partition(folder,verify(folder))
                partitions+=1;avoided+=raw;statistics+=stored;largest=max(largest,raw)
            manifests[f'{key}/{split}']=expected
    return {'passed':True,'tasks':len(tasks),'metric_partitions':len(manifests),'prediction_days':partitions,
        'raw_output_bytes_not_persisted':avoided,'maximum_one_day_raw_output_bytes':largest,
        'statistics_logical_bytes':statistics,'prediction_storage':'memory','per_row_predictions_saved':False,
        'source_metric_manifests':manifests,'does_not_bound_training_RAM_or_framework_VRAM':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','scope','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run,scope,output=(getattr(args,n).resolve() for n in ('run','scope','output'))
    sys.path.insert(0,str(run/'retention/source'))
    from run_with_retention import initialize
    runner,strict,context=initialize(run)
    if context['prediction_storage']!='memory':raise ValueError('Run is not in memory mode')
    exported=read(scope/'results_01/complete.json')
    if not exported['passed'] or len(exported['all_completed_receipts'])!=200:raise ValueError('Complete delivery required')
    tasks=[]
    for key,expected in exported['all_completed_receipts'].items():
        path=run/'completed'/f'{key}.json'
        if sha(path)!=expected:raise ValueError('Exported task receipt changed')
        tasks.append(read(path)['task'])
    result=audit_tasks(run,tasks,runner.verify_partition)
    if result['metric_partitions']!=214:raise ValueError('Expected 186 development and 28 historical metric partitions')
    output.mkdir(parents=True,exist_ok=False)
    new_json(output/'complete.json',{**result,'source_sha256':sha(__file__),
        'result_export_sha256':sha(scope/'results_01/complete.json')})
    print({k:v for k,v in result.items() if k!='source_metric_manifests'},flush=True)


if __name__=='__main__':main()
