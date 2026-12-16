"""Plan3: freeze existing models, validate, and independently replay 40 strategies."""
import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'):
    os.environ[key] = '1'
ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "development").parent
sys.path[:0] = [str(ROOT), str(ROOT/'development/predict')]
from development.execution.experiment import dump, sha, run_day, verify_partition, aggregate

SOURCE = 'development/execution/runs/oracle_twap_20261205_02'
MODEL_SOURCE = 'development/predict/runs/shared/decoupled_20261205_03'


def freeze(run):
    old = json.loads((ROOT/SOURCE/'manifest.json').read_text())
    config = dict(old['config'])
    config.update(gamma=[4.], xi_scale=None, model_inference=True, training=False,
                  selection='None: user-confirmed frozen Oracle candidates; no model-based selection',
                  tolerances={'ridge': 1e-10, 'mlp': 1e-5})
    models = []
    frozen = json.loads((ROOT/MODEL_SOURCE/'models_frozen.json').read_text())
    model_hashes = {}
    for r in frozen['models']:
        folder = ROOT/r['path']
        if not any(f'/{g}_lambda_0.0/' in r['path'] for g in ('E3', 'E5')):
            continue
        assert sha(folder/'complete.json') == r['complete_sha256']
        m = json.loads((folder/'complete.json').read_text())
        for name, checksum in {**m['files_sha256'], 'complete.json': r['complete_sha256']}.items():
            assert sha(folder/name) == checksum, folder/name
            model_hashes[str((folder/name).relative_to(ROOT))] = checksum
        models.append({**r, **{k: m[k] for k in ('symbol', 'group', 'method', 'seed')},
                       'model_id': f"{m['symbol']}_{m['group']}_{m['method']}_s{m['seed']}",
                       'registered_lambda': .6, 'canonical_lambda': 0.})
    assert len(models) == 16 and sum(m['method'] == 'ridge' for m in models) == 4
    selected = json.loads((ROOT/SOURCE/'selected.json').read_text())['candidates']
    registry = []
    for symbol, settings in config['symbols'].items():
        for scheme in ('A', 'B'):
            chosen = next(r for r in selected if r['symbol'] == symbol and r['scheme'] == scheme)
            assert chosen['gamma'] == 4 and chosen['xi_scale'] == (2 if (symbol, scheme) == ('ETF', 'A') else 1)
            base = dict(symbol=symbol, scheme=scheme, duration=settings['duration'], tail=settings['tail'],
                        interval=settings[scheme], gamma=4., xi_scale=float(chosen['xi_scale']), ratio=chosen['xi_scale']/4,
                        model_id=None, group=None, method=None, seed=None, registered_lambda=None)
            registry.append({**base, 'strategy': f'{symbol}_{scheme}_twap', 'kind': 'twap',
                             'gamma': None, 'xi_scale': None, 'ratio': None, 'method': 'twap'})
            registry.append({**base, 'strategy': chosen['strategy'], 'kind': 'oracle', 'method': 'oracle'})
            for m in models:
                if m['symbol'] == symbol:
                    registry.append({**base, 'strategy': f"{symbol}_{scheme}_{m['group']}_{m['method']}_s{m['seed']}",
                        'kind': 'model', **{k: m[k] for k in ('model_id', 'group', 'method', 'seed', 'registered_lambda')}})
    assert len(registry) == len({r['strategy'] for r in registry}) == 40
    sources = [ROOT/'algos.py', ROOT/'evaluate.py', ROOT/'plan/plan3.md', ROOT/config['alignment_policy'],
               ROOT/MODEL_SOURCE/'models_frozen.json', ROOT/SOURCE/'manifest.json', ROOT/SOURCE/'selected.json']
    for relative in ('development/execution', 'development/predict'):
        sources += [p for p in (ROOT/relative).rglob('*.py') if 'runs' not in p.relative_to(ROOT/relative).parts]
    # Keep one path per source, preferring the historical import path for snapshots.
    sources = {p.resolve(): p for p in sorted(sources, key=lambda p: -len(p.parts))}.values()
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(sources))}
    for name, checksum in old['data'].items():
        assert sha(ROOT/name) == checksum, name
    jobs = {split: [[run, split, j[2], j[3]] for j in js] for split, js in old['jobs'].items()}
    protected = {str(p.relative_to(ROOT)): sha(p) for p in [ROOT/'development/report/report1.md', ROOT/'development/report/report2.md']}
    payload = {'sources': hashes, 'data': old['data'], 'model_files': model_hashes, 'config': config, 'registry': registry}
    identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    out = ROOT/'development/execution/runs'/run
    if (out/'manifest.json').exists():
        manifest = json.loads((out/'manifest.json').read_text())
        assert manifest['identity'] == identity, 'fingerprint changed: new run ID required'
        return out, manifest
    assert not out.exists()
    out.mkdir(parents=True)
    for name in hashes:
        dest = out/'source'/name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dest)
    manifest = {**payload, 'identity': identity, 'run_id': run, 'models': models, 'jobs': jobs,
                'oracle_source': SOURCE, 'alignment': old['alignment'], 'protected': protected,
                'created_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
                'packages': {n: importlib.metadata.version(n) for n in ('numpy','pandas','polars','pyarrow','scikit-learn','torch')},
                'training_runs': 0, 'model_count': 16,
                'smoke_jobs': [js[i] for split, js in jobs.items() if split == 'validation'
                               for i in (0, len(js)//2-1, len(js)//2, len(js)-1)]}
    dump(out/'manifest.json', manifest); dump(out/'registry.json', registry)
    dump(out/'p0.json', {'identity': identity, 'models_verified': 16, 'strategies': 40,
                        'data_files': len(old['data']), 'protected': protected})
    return out, manifest


def reproduce(out, manifest):
    import numpy as np
    import pyarrow.parquet as pq
    from development.predict.common.market import read_day, HORIZONS
    from development.predict.common.training import Predictor
    from development.predict.common.features import feature_matrix
    from development.predict.method.signal_twap.provider import inputs
    records = []; raw_cache = {}; feature_cache = {}
    for r in manifest['models']:
        folder = ROOT/r['path']; predictor = Predictor(folder)
        saved = sorted((folder/'predictions/model_validation').glob('*.parquet'))[0]
        key = (r['symbol'], saved.stem)
        if key not in raw_cache:
            raw_cache[key] = read_day(ROOT/'data'/r['symbol']/f'{saved.stem}.parquet', r['symbol'])[0]
            feature_cache[key] = inputs(raw_cache[key])
        ts, ready, _, matrices, columns = feature_cache[key]
        table = pq.read_table(saved); wanted = table['timestamp_ns'].to_numpy(); pos = np.searchsorted(ts, wanted)
        np.testing.assert_array_equal(ts[pos], wanted); assert ready[pos].all()
        group = r['group']; assert columns[group] == predictor.metadata['columns']
        old = np.concatenate([feature_matrix(s, group, 0.)[0] for s in raw_cache[key]])
        np.testing.assert_allclose(matrices[group][pos], old[pos], rtol=0, atol=1e-10)
        np.testing.assert_allclose(predictor.qt.transform(matrices[group][pos]), predictor.qt.transform(old[pos]), rtol=0, atol=1e-10)
        expected = np.column_stack([table[f'prediction_ticks_{h}'].to_numpy() for h in HORIZONS[r['symbol']]])
        actual = np.concatenate([predictor.predict(matrices[group][pos[i:i+8192]]) for i in range(0, len(pos), 8192)])
        tolerance = manifest['config']['tolerances'][r['method']]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
        records.append({'model_id': r['model_id'], 'rows': len(pos), 'atol': tolerance,
                        'max_error': float(np.max(abs(actual-expected))), 'saved_prediction': str(saved.relative_to(ROOT)),
                        'saved_sha256': sha(saved)})
    dump(out/'source_prediction_reproduction.json', records)


def stage(out, manifest, split, workers):
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(run_day, job): job for job in manifest['jobs'][split]}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
            except BaseException:
                dump(out/f'failure_{time.time_ns()}.json', {'job': futures[future], 'traceback': traceback.format_exc()})
                raise
            dump(out/'progress.json', {'stage': split, 'done': count, 'total': len(futures),
                 'last': futures[future], 'seconds': time.monotonic()-started})
            if count % 10 == 0 or count == len(futures):
                print(f'{split} {count}/{len(futures)} {result["seconds"]:.1f}s/day', flush=True)
    aggregate(manifest['run_id'], split)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run-id', required=True)
    p.add_argument('--workers', type=int, default=24); p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args(); assert args.run_id.replace('_','').isalnum()
    out, manifest = freeze(args.run_id)
    if not (out/'p2.json').exists():
        test = subprocess.run([sys.executable,'-m','unittest','discover','-s','development/execution/tests','-v'],
                              cwd=ROOT, capture_output=True, text=True)
        (out/'tests.log').write_text(test.stdout+test.stderr)
        assert test.returncode == 0, test.stdout+test.stderr
        reproduce(out, manifest)
        print('P0/P1 passed: 16 frozen models reproduced, unit tests passed', flush=True)
        smoke = [run_day(job) for job in manifest['smoke_jobs']]
        dump(out/'p2.json', {'identity': manifest['identity'], 'smoke': smoke})
        print('P2 passed: four real-data days and original controls reproduced', flush=True)
    if args.smoke_only:
        return
    for split in ('validation', 'evaluation'):
        stage(out, manifest, split, min(max(1,args.workers),32))
    records = [verify_partition(out/'daily'/split/j[2]/j[3], manifest['identity'])
               for split, jobs in manifest['jobs'].items() for j in jobs]
    assert len(records) == 690 and all(records)
    for group in ('sources', 'data', 'model_files', 'protected'):
        for name, checksum in manifest[group].items():
            assert sha(ROOT/name) == checksum, name
    dump(out/'replay_complete.json', {'identity': manifest['identity'], 'partitions': len(records),
         'independent_simulations': sum(r['rows'] for r in records), 'combinations': 160,
         'source_control_rows_verified': sum(r['source_control_rows_verified'] for r in records),
         'training_runs': 0, 'frozen_models': 16, 'source_and_data_unchanged': True})
    print('REPLAY COMPLETE: statistics and report audit still required', flush=True)


if __name__ == '__main__':
    main()
