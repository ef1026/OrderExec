"""Recreate historical tables into a NEW directory using frozen source models."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from plan6_retention import new_json, read, sha


def reconstruct(root, model, split, day, output):
    from common.training import Predictor
    from common.dataset import load_arrays
    from common.preprocessing import CHUNK
    predictor = Predictor(model)
    m = predictor.metadata
    x,y,manifest = load_arrays(root,m['run_id'],m['symbol'],split,m['group'],m['decay'])
    item = next(d for d in manifest['days'] if d['day'] == day)
    lo,hi = item['start'],item['stop']
    pred = np.concatenate([predictor.predict(x[start:min(start+CHUNK,hi)]) for start in range(lo,hi,CHUNK)])
    dataset = root/'development/predict/runs/shared'/m['run_id']/'datasets'/m['symbol']/split
    with np.load(dataset/'days'/f'{day}.npz',allow_pickle=False) as raw:
        rows = {'symbol':[m['symbol']]*(hi-lo),'day':[day]*(hi-lo),'contract':raw['contract'],
                'session_id':raw['session_id'],'timestamp_ns':raw['timestamp_ns']}
        for j,h in enumerate(m['horizons_seconds']):
            rows[f'target_ticks_{h}'] = y[lo:hi,j]
            rows[f'prediction_ticks_{h}'] = pred[:,j]
            rows[f'target_time_ns_{h}'] = raw['timestamp_ns']+h*1_000_000_000
            rows[f'matched_time_ns_{h}'] = raw['matched_time_ns'][:,j]
            rows[f'alignment_delay_ns_{h}'] = raw['matched_time_ns'][:,j]-rows[f'target_time_ns_{h}']
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:
        pq.write_table(pa.table(rows),stream,compression='zstd')
    expected = next(d for d in read(model/'predictions'/split/'complete.json')['predictions'] if d['day']==day)
    actual = sha(output)
    if actual != expected['sha256']:
        raise ValueError(f'Reconstructed bytes differ; original and new file preserved: {output}')
    return {'model':str(model),'split':split,'day':day,'rows':hi-lo,'sha256':actual,
            'exact_original_parquet_bytes':True,'chunk_rows':CHUNK,'bytes':output.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--split',choices=('model_validation','final_evaluation'))
    parser.add_argument('--day')
    parser.add_argument('--probe-all-models',action='store_true')
    args=parser.parse_args()
    root,output=args.root.resolve(),args.output.resolve()
    sys.path.insert(0,str(root/'development/predict'))
    output.mkdir(parents=True,exist_ok=False)
    if args.probe_all_models:
        if args.model or args.split or args.day:
            raise ValueError('Probe mode does not take a specific model/day')
        models=[root/m['path'] for m in read(root/'development/predict/runs/shared/decoupled_20261205_03/models_frozen.json')['models']]
        cases=[]
        for model in models:
            for split in ('model_validation','final_evaluation'):
                days=sorted(d['day'] for d in read(model/'predictions'/split/'complete.json')['predictions'])
                # The first date remains protected for existing reproduction readers.
                cases.append((model,split,days[1]))
    else:
        if not(args.model and args.split and args.day):
            raise ValueError('Specify model, split and day, or probe-all-models')
        model=(root/args.model).resolve()
        model.relative_to(root/'development/predict/runs')
        cases=[(model,args.split,args.day)]
    records=[]
    try:
        for index,(model,split,day) in enumerate(cases):
            target=output/f'{index:03d}_{split}_{day}.parquet'
            record=reconstruct(root,model,split,day,target)
            new_json(output/f'{index:03d}.json',record)
            if args.probe_all_models:
                target.unlink()  # Only our verified duplicate; original stays intact.
            records.append(record)
            print(json.dumps({'verified_cases':len(records),'expected_cases':len(cases)}),flush=True)
        new_json(output/'complete.json',{'passed':True,'cases':records,'exact_original_bytes':True,
            'original_files_changed':False,'probe_duplicates_removed':args.probe_all_models,
            'source_sha256':sha(__file__),'pyarrow_version':pa.__version__,'numpy_version':np.__version__,
            'python_executable':sys.executable,'time_ns':time.time_ns()})
    except Exception as error:
        new_json(output/f'failure_{time.time_ns()}.json',{'exception':repr(error),'verified_cases':len(records),
                                                      'original_files_changed':False})
        raise


if __name__=='__main__':
    main()
