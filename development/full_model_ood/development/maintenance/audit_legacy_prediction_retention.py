"""Read-only prerequisite for retiring historical per-row prediction tables."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from plan6_retention import new_json, read, sha


def array_hash(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        h.update(str(array.dtype).encode()); h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def same(actual, expected):
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError('Null statistic differs')
    elif isinstance(actual, (int, np.integer)):
        if actual != expected:
            raise ValueError('Count differs')
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root/'development/predict'))
    from common.metrics import day_statistics, calibration_statistics
    shared = root/'development/predict/runs/shared/decoupled_20261205_03'
    frozen = read(shared/'models_frozen.json')
    assert len(frozen['models']) == 96
    protected = {str(shared/'models_frozen.json'): sha(shared/'models_frozen.json')}
    datasets, contracts, split_records = {}, {}, []
    rows, candidate_bytes, kept_bytes, files = 0, 0, 0, 0
    try:
        with (output/'tables.jsonl').open('x') as journal:
            for model_index, record in enumerate(frozen['models']):
                model = root/record['path']
                assert sha(model/'complete.json') == record['complete_sha256']
                assert sha(model/'calibration_edges.json') == record['calibration_edges_sha256']
                for name, expected in read(model/'complete.json')['files_sha256'].items():
                    assert sha(model/name) == expected
                    protected[str(model/name)] = expected
                protected[str(model/'complete.json')] = record['complete_sha256']
                protected[str(model/'calibration_edges.json')] = record['calibration_edges_sha256']
                metadata = read(model/'parameters.json')
                symbol, horizons = metadata['symbol'], metadata['horizons_seconds']
                edges = {h: np.r_[-np.inf, e, np.inf] for h,e in
                         ((int(k),v) for k,v in read(model/'calibration_edges.json')['interior_edges'].items())}
                for marker in sorted((model/'predictions').glob('*/complete.json')):
                    folder, manifest = marker.parent, read(marker)
                    split = manifest['split']
                    assert manifest['model_complete_sha256'] == record['complete_sha256']
                    assert sha(folder/'metrics.json') == manifest['metrics_sha256']
                    dataset = shared/'datasets'/symbol/split
                    assert sha(dataset/'manifest.json') == manifest['data_manifest_sha256']
                    key = (symbol, split)
                    if key not in datasets:
                        dm = read(dataset/'manifest.json')
                        arrays = {}
                        for name in ('y', 'timestamp_ns', 'session_id', 'matched_time_ns'):
                            path = dataset/f'{name}.npy'
                            assert sha(path) == dm['files_sha256'][path.name]
                            protected[str(path)] = dm['files_sha256'][path.name]
                            arrays[name] = np.load(path, mmap_mode='r')
                        datasets[key] = (arrays, {d['day']:d for d in dm['days']})
                        protected[str(dataset/'manifest.json')] = manifest['data_manifest_sha256']
                    arrays, offsets = datasets[key]
                    daily = {(d['day'],d['horizon']):d for d in pq.read_table(folder/'daily_metrics.parquet').to_pylist()}
                    expected_days = {d['day'] for d in manifest['predictions']}
                    assert set(daily) == {(day,h) for day in expected_days for h in horizons}
                    cal = {h: np.zeros((len(edges[h])-1,3)) for h in horizons}
                    first = min(expected_days)
                    for item in manifest['predictions']:
                        path = folder/f"{item['day']}.parquet"
                        assert sha(path) == item['sha256']
                        table = pq.read_table(path, use_threads=False)
                        assert table.num_rows == item['rows']
                        offset = offsets[item['day']]; lo, hi = offset['start'], offset['stop']
                        assert hi-lo == item['rows']
                        for name in ('timestamp_ns', 'session_id'):
                            np.testing.assert_array_equal(table[name].to_numpy(), arrays[name][lo:hi])
                        contract_key = (*key,item['day'])
                        if contract_key not in contracts:
                            with np.load(dataset/'days'/f"{item['day']}.npz", allow_pickle=False) as day:
                                contracts[contract_key] = day['contract']
                        contract = contracts[contract_key]
                        np.testing.assert_array_equal(table['contract'].to_numpy(), contract)
                        assert set(table['symbol'].to_pylist()) == {symbol}
                        assert set(table['day'].to_pylist()) == {item['day']}
                        predictions = []
                        for j,h in enumerate(horizons):
                            y, pred = table[f'target_ticks_{h}'].to_numpy(), table[f'prediction_ticks_{h}'].to_numpy()
                            np.testing.assert_array_equal(y, arrays['y'][lo:hi,j])
                            target_time = arrays['timestamp_ns'][lo:hi]+h*1_000_000_000
                            np.testing.assert_array_equal(table[f'target_time_ns_{h}'].to_numpy(), target_time)
                            np.testing.assert_array_equal(table[f'matched_time_ns_{h}'].to_numpy(), arrays['matched_time_ns'][lo:hi,j])
                            np.testing.assert_array_equal(table[f'alignment_delay_ns_{h}'].to_numpy(), arrays['matched_time_ns'][lo:hi,j]-target_time)
                            for name, value in day_statistics(y,pred).items():
                                same(value, daily[item['day'],h][name])
                            cal[h] += calibration_statistics(y,pred,edges[h])
                            predictions.append(pred)
                        keep = item['day'] == first
                        size = path.stat().st_size
                        kept_bytes += size if keep else 0
                        candidate_bytes += 0 if keep else size
                        journal.write(json.dumps({'path':str(path), 'sha256':item['sha256'], 'bytes':size,
                            'rows':item['rows'], 'keep_reproduction_sample':keep,
                            'prediction_array_sha256':array_hash(np.column_stack(predictions)),
                            'sample_key_sha256':array_hash(arrays['timestamp_ns'][lo:hi], arrays['session_id'][lo:hi], contract),
                            'target_array_sha256':array_hash(arrays['y'][lo:hi]),
                            'dataset_manifest_sha256':manifest['data_manifest_sha256'],
                            'daily_statistics_verified':True})+'\n')
                        files += 1; rows += item['rows']
                    for item in read(folder/'calibration.json'):
                        n,p,y = cal[item['horizon']][item['bin']]
                        same(int(n),item['count'])
                        for name,value in (('mean_prediction',p/n if n else None),('mean_target',y/n if n else None),('bias',(p-y)/n if n else None)):
                            same(value,item[name])
                    for name in ('complete.json','daily_metrics.parquet','metrics.json','calibration.json'):
                        protected[str(folder/name)] = sha(folder/name)
                    split_records.append({'model':str(model),'split':split,'days':len(expected_days),'rows':manifest['rows']})
                    journal.flush()
                print(json.dumps({'models_verified':model_index+1,'tables_verified':files,'candidate_GiB':candidate_bytes/2**30}),flush=True)
        for name, expected in protected.items():
            assert sha(name) == expected
        new_json(output/'complete.json', {'passed':True,'read_only':True,'models':96,'tables_verified':files,
            'rows_verified':rows,'candidate_logical_bytes':candidate_bytes,'kept_sample_bytes':kept_bytes,
            'tables_sha256':sha(output/'tables.jsonl'),'protected_sha256':protected,'splits':split_records,
            'statistics_tolerance':{'rtol':1e-10,'atol':1e-10,'counts_and_keys':'exact'},
            'source_sha256':sha(__file__),'source_models_frozen_sha256':sha(shared/'models_frozen.json'),
            'dependency_review_and_reconstruction_probe_required_before_deletion':True,'files_deleted':0})
    except Exception as error:
        new_json(output/f'failure_{time.time_ns()}.json',{'exception':repr(error),'files_deleted':0,'tables_verified':files})
        raise


if __name__ == '__main__':
    main()
