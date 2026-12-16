"""Exact, deadline-gated plan8 inputs. Ordinary cache production never opens labels."""
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path
import numpy as np
import evaluate as E
from development.execution.signals import level_one
from development.predict.common.features import kernel, feature_matrix, feature_columns, column_weights
from development.predict.common.market import read_day, HORIZONS, NS, causal_state
from development.predict.common.training import Predictor
from .plan8_registry import SETTINGS, SHARED, FOUR, SPLITS, SYMBOLS, read, sha


def dates():
    data = read(FOUR/'manifest.json')['data']
    assert len(data) == 690
    days = {k:{} for k in SPLITS}
    for sym in SYMBOLS:
        ds = sorted(Path(k).stem for k in data if k.startswith(f'data/{sym}/'))
        for split, lo, hi, n in zip(SPLITS, ['2025-07','2025-10','2026-01'],
                                    ['2025-10','2026-01','2026-12'], [66,60,219]):
            chosen = [d for d in ds if lo<=d<hi]
            assert len(set(chosen)) == len(chosen) == n
            days[split][sym] = chosen
    return days, data


def parents(sym, day):
    d = date.fromisoformat(day)
    contract, sessions = E.load_day(sym, d)
    duration = SETTINGS[sym]['duration']
    cases, rows, skipped = [], [], []
    for sec,o,w,a in E.build(sym, sessions, d, duration/60, 5, 5, E.INSTRUMENTS[sym].quantity):
        if o is None:
            ticks = next(s for s,grid in zip(sessions,E.grid(E.INSTRUMENTS[sym],duration/60,5,5)) if sec in grid)
            t0 = ((d-date(1970,1,1)).days*86400+sec)*NS
            t = next((t for t in ticks if t0<=t.ts<=t0+duration*NS), None)
            reason = 'empty' if not t else 'late' if t.ts-t0>E.INSTRUMENTS[sym].max_gap*NS else 'invalid_mid'
            skipped.append(dict(nominal_ns=t0,reason=reason))
            continue
        pid = f'{sym}_{day}_{sec}_{o.side}'
        rows.append(dict(symbol=sym,contract=contract,day=day,parent_id=pid,side=o.side,
                         quantity=o.quantity,nominal_ns=o.deadline-duration*NS,
                         start_ns=o.start,deadline_ns=o.deadline))
        cases.append((pid,o,w,a))
    assert len(set(r['parent_id'] for r in rows)) == len(rows)
    return dict(parents=rows, skipped=skipped), cases


def load_model(record):
    if str(Path('development/predict').resolve()) not in sys.path:
        sys.path.append(str(Path('development/predict').resolve()))
    path = Path(record['path'])
    assert sha(path/'complete.json') == record['complete_sha256']
    assert sha(path/'calibration_edges.json') == record['calibration_edges_sha256']
    predictor = Predictor(path)
    m = predictor.metadata
    assert m['symbol']==record['symbol'] and m['group']==record['group'] and m['decay']==record['decay']
    assert ('ridge' if m['method']=='ridge' else 'mlp_s'+str(m['seed'])) == record['source']
    assert m['horizons_seconds']==list(HORIZONS[m['symbol']]) and m['output_dim']==6
    assert m['columns']==feature_columns(m['group']) and len(m['columns'])==m['input_dim']
    np.testing.assert_allclose(predictor.weights, column_weights(m['group'],m['decay']), atol=1e-15,rtol=0)
    assert predictor.qt.n_features_in_==m['input_dim'] and (predictor.scale>0).all()
    return predictor


def inputs(sym, day, cases):
    raw,_ = read_day(Path('data')/sym/f'{day}.parquet',sym)
    ts = np.concatenate([s.ts for s in raw])
    assert (np.diff(ts)>0).all()
    window_ts = sorted({t.ts for _,_,w,_ in cases for t in w})
    ix = np.searchsorted(ts, window_ts)
    np.testing.assert_array_equal(ts[ix],window_ts)
    return raw,ix,dict(ts=ts[ix],session=np.concatenate([np.full(len(s.ts),s.session_id,np.int8)
                       for s in raw])[ix],contract=np.concatenate([s.contract.astype(str) for s in raw])[ix])


def ordinary(sym, raw, ix, index, records, predictors, audit=False):
    arrays, checks = dict(index), {}
    for gate, sessions in [('raw',raw),('level_one',list(map(level_one,raw)))]:
        kernels = [kernel(s) for s in sessions]
        ready = np.concatenate([k['valid'] for k in kernels])
        arrays[gate] = ready[ix]
        errors = []
        for s,k in zip(sessions,kernels):
            c = causal_state(s,1 if gate=='level_one' or sym=='IM' else 5)
            errors.append(np.where(k['valid'],0,np.where(~c['valid'],1,np.where(~c['history_ready'],2,3))))
        arrays[gate+'_reason'] = np.concatenate(errors)[ix].astype(np.int8)
        features = {}
        for key,r in records.items():
            if r['symbol']!=sym or r['gate']!=gate:
                continue
            predictor = predictors[key]
            g,decay = r['group'],r['decay']
            if (g,decay) not in features:
                parts = [feature_matrix(s,g,decay,k) for s,k in zip(sessions,kernels)]
                assert all(cols==predictor.metadata['columns'] for _,_,cols in parts)
                np.testing.assert_array_equal(np.concatenate([v for _,v,_ in parts]),ready)
                features[g,decay] = np.concatenate([x for x,_,_ in parts])[ready]
            x = features[g,decay]
            values = np.concatenate([predictor.predict(x[j:j+8192]) for j in range(0,len(x),8192)]) if len(x) else np.empty((0,6))
            assert values.shape==(int(ready.sum()),6) and np.isfinite(values).all()
            pos = np.cumsum(ready)[ix]-1
            arrays[key] = values[pos[ready[ix]]]
            if audit:
                sample = np.linspace(0,len(x)-1,16,dtype=int)
                reload = load_model(r)
                diff = np.abs(values[sample]-np.vstack([reload.predict(x[j:j+1]) for j in sample]))
                assert diff.max() <= (1e-10 if r['source']=='ridge' else 1e-5)
                checks[key] = dict(rows=len(x),max_error_ticks=float(diff.max()),per_horizon=diff.max(axis=0).tolist(),
                                   metadata=reload.metadata)
    return arrays,checks


def oracle(sym, raw, ix, index, ready):
    from development.predict.common.labels import forward_labels
    tol = read(SHARED/'alignment_policy.json')['tolerance_ns'][sym]
    out = dict(index,raw=ready)
    for gate,sessions in [('raw',raw),('level_one',list(map(level_one,raw)))]:
        labels = [forward_labels(s,tol) for s in sessions]
        for key in ('target_ticks','valid_mask','matched_time_ns'):
            out[gate+'_'+key] = np.concatenate([x[key] for x in labels])[ix]
        if gate=='level_one':
            out[gate] = np.concatenate([causal_state(s,1)['history_ready'] for s in sessions])[ix]
    return out


class Provider:
    """One symbol, gate and source. Only the current masked vector reaches policies."""
    def __init__(self, sym, source, historical=False, zero=False):
        self.sym, self.source = sym,source
        self.blind = source=='blind'
        self.zero = zero or source in ('zero','blind')
        self.gate = 'level_one' if historical else 'raw'
        group = 'E3' if historical else 'E5' if sym=='IM' else 'E6'
        self.key = f'{sym}_{group}_{source}'
        self.h = tuple(HORIZONS[sym])
        self.__rows = {}

    def extend(self, data):
        ts, ready = data['ts'], data[self.gate]
        assert len(ts)==len(ready) and np.all(np.diff(ts)>0)
        is_oracle = self.source=='oracle'
        if is_oracle:
            values,ok,tau = (data[self.gate+'_'+k] for k in ('target_ticks','valid_mask','matched_time_ns'))
            assert values.shape==ok.shape==tau.shape==(len(ts),6) and np.isfinite(values[ok]).all()
            reasons = np.where(ready,0,2)
        else:
            reasons = data[self.gate+'_reason']
            assert np.array_equal(ready,reasons==0)
            if self.source not in ('zero','blind'):
                values = data[self.key]
                if values.shape!=(int(ready.sum()),6) or not np.isfinite(values).all():
                    raise ValueError('incomplete ready predictions')
        start = len(self.__rows)
        j = 0
        for i,t in enumerate(ts.tolist()):
            v = (0.,)*6
            if ready[i]:
                if not self.zero:
                    v = tuple(values[i if is_oracle else j].tolist())
                j += 1
            self.__rows[t] = (int(reasons[i]), v, tuple(ok[i].tolist()) if is_oracle else None,
                              tuple(tau[i].tolist()) if is_oracle else None)
        if len(self.__rows)!=start+len(ts):
            raise ValueError('duplicate timestamp')

    def get(self,ts,horizon,deadline):
        if ts+horizon*NS>deadline:
            return 0.,'beyond_deadline',-1
        err,v,ok,tau = self.__rows[ts]
        if err:
            return 0.,('','invalid_current_book','history_not_ready','invalid_adjacent_ofi')[err],-1
        i = self.h.index(horizon)
        if ok is not None:
            if not ok[i]:
                return 0.,'invalid_label',tau[i]
            if tau[i]>deadline:
                return 0.,'matched_after_deadline',tau[i]
            assert tau[i]>=ts+horizon*NS
            return v[i],'zero' if self.zero else 'oracle',tau[i]
        return v[i],'zero' if self.zero else 'model',-1

    def vector(self,ts,deadline):
        err,v,ok,tau = self.__rows[ts]
        if err:
            return (0.,)*6,(False,)*6,'history_not_ready'
        mask = tuple(ts+h*NS<=deadline and (ok is None or (ok[i] and ts+h*NS<=tau[i]<=deadline))
                     for i,h in enumerate(self.h))
        reason = 'zero' if self.zero else 'oracle' if ok is not None else 'model'
        return tuple(x if b else 0. for x,b in zip(v,mask)),mask,reason if any(mask) else 'no_signal'

