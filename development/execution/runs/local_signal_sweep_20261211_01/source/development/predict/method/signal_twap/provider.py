"""Past-only level-one features and frozen-model signals for plan3."""
import json
import os
from pathlib import Path

import numpy as np

from development.execution.experiment import dump, sha, verify_partition
from development.execution.signals import level_one
from development.predict.common.features import kernel, feature_matrix
from development.predict.common.market import read_day, causal_state, HORIZONS, NS
from development.predict.common.training import Predictor


def npz(path, **arrays):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def inputs(raw):
    sessions = [level_one(s) for s in raw]
    prepared = [kernel(s) for s in sessions]
    ts = np.concatenate([s.ts for s in sessions])
    assert len(ts) == len(np.unique(ts)) and np.all(np.diff(ts) > 0)
    ready = np.concatenate([k['valid'] for k in prepared])
    reasons = np.concatenate([np.where(~causal_state(s, 1)['valid'], 1,
                  np.where(~causal_state(s, 1)['history_ready'], 2,
                           np.where(~k['valid'], 3, 0))) for s, k in zip(sessions, prepared)])
    matrices, columns = {}, {}
    for group in ('E3', 'E5'):
        parts = [feature_matrix(s, group, 0., k) for s, k in zip(sessions, prepared)]
        valid = np.concatenate([p[1] for p in parts])
        np.testing.assert_array_equal(valid, ready)
        matrices[group] = np.concatenate([p[0] for p in parts])
        columns[group] = parts[0][2]
    return ts, ready, reasons, matrices, columns


class ModelSignals:
    def __init__(self, index, predictions, symbol):
        self.ts, self.ready, self.reasons = (index[k] for k in ('timestamp_ns', 'ready', 'reasons'))
        self.predictions = predictions
        assert predictions.shape == (int(self.ready.sum()), 6) and np.isfinite(predictions).all()
        self.positions = np.cumsum(self.ready)-1
        self.horizon_index = {h: j for j, h in enumerate(HORIZONS[symbol])}

    def get(self, ts, horizon, deadline):
        if ts+horizon*NS > deadline:
            return 0., 'beyond_deadline', -1
        i = int(np.searchsorted(self.ts, ts))
        if i == len(self.ts) or self.ts[i] != ts:
            raise KeyError(f'missing exact model timestamp {ts}')
        if not self.ready[i]:
            reason = {1: 'invalid_current_book', 2: 'history_not_ready', 3: 'invalid_adjacent_ofi'}
            return 0., reason[int(self.reasons[i])], -1
        return float(self.predictions[self.positions[i], self.horizon_index[horizon]]), 'model', -1


def prepare(root, out, manifest, symbol, day):
    folder = out/'cache'/symbol/day
    specs = [r for r in manifest['models'] if r['symbol'] == symbol]
    evidence = verify_partition(folder, manifest['identity'])
    if not evidence:
        folder.mkdir(parents=True, exist_ok=True)
        raw, counts = read_day(root/'data'/symbol/f'{day}.parquet', symbol)
        ts, ready, reasons, matrices, columns = inputs(raw)
        npz(folder/'index.npz', timestamp_ns=ts, ready=ready, reasons=reasons,
            session_id=np.concatenate([np.full(len(s.ts), s.session_id, np.int8) for s in raw]),
            contract=np.concatenate([s.contract.astype(str) for s in raw]))
        # Compare the original deep-gated pipeline on common valid samples.
        comparison = {}
        for group in ('E3', 'E5'):
            old = [feature_matrix(s, group, 0.) for s in raw]
            ox = np.concatenate([p[0] for p in old]); ov = np.concatenate([p[1] for p in old])
            common = ready & ov
            np.testing.assert_allclose(matrices[group][common], ox[common], rtol=0, atol=1e-10)
            comparison[group] = {'common': int(common.sum()), 'new_ready': int((ready & ~ov).sum()),
                                 'lost_ready': int((ov & ~ready).sum()),
                                 'max_feature_error': float(np.max(abs(matrices[group][common]-ox[common]))) if common.any() else 0.}
        for spec in specs:
            predictor = Predictor(root/spec['path']); meta = predictor.metadata
            assert meta['columns'] == columns[spec['group']]
            assert meta['horizons_seconds'] == list(HORIZONS[symbol])
            x = matrices[spec['group']][ready]
            predictions = np.concatenate([predictor.predict(x[i:i+8192]) for i in range(0, len(x), 8192)]) if len(x) else np.empty((0, 6))
            assert predictions.shape == (len(x), 6) and np.isfinite(predictions).all()
            npz(folder/f"{spec['model_id']}.npz", prediction_ticks=predictions)
        dump(folder/'complete.json', {'identity': manifest['identity'], 'rows': len(ts),
             'ready': int(ready.sum()), 'raw_counts': counts, 'feature_comparison': comparison,
             'data_sha256': sha(root/'data'/symbol/f'{day}.parquet'),
             'model_hashes': {r['model_id']: r['complete_sha256'] for r in specs},
             'files': {p.name: sha(p) for p in folder.glob('*.npz')}})
    with np.load(folder/'index.npz') as data:
        index = {k: data[k] for k in data.files}
    providers = {}
    for spec in specs:
        with np.load(folder/f"{spec['model_id']}.npz") as data:
            providers[spec['model_id']] = ModelSignals(index, data['prediction_ticks'], symbol)
    return providers
