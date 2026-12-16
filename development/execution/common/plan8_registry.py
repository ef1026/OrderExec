"""Plan 8 frozen identities. Paths are relative to the project root."""
from importlib import import_module
from pathlib import Path
import hashlib
import json

BASE = Path('development/execution')
SHARED = Path('development/predict/runs/shared/decoupled_20261205_03')
FOUR = BASE/'runs/joint_signal_sweep_20261206_01'
FIVE = BASE/'runs/local_signal_sweep_20261211_01'
METHODS = ('twap','signal_twap','alpha_ac','optimal_stopping','discrete_dp',
           'forecast_mpc','rollout','maker_taker','signal_rl')
SYMBOLS = ('IM','ETF')
SOURCES = ('ridge','mlp_s0','mlp_s1','mlp_s2','oracle')
SPLITS = ('execution_fit','execution_validation','historical_review')
SETTINGS = dict(IM=dict(duration=32, interval=2, tail=4), ETF=dict(duration=96, interval=6, tail=12))
PREFIX = {('IM','E5'): 'bad2dc63cf57 46b48f7d464e 648c12e16038 ca29631c9897',
          ('ETF','E6'): '8787ab2aefb8 a38a52ed6e88 9f17c265d763 50578ac62d39',
          ('IM','E3'): '9cd4ae297bad 46e63207163b a8f9156e37f9 c471b41da73b',
          ('ETF','E3'): '6e3dc9822418 a1c99ff07625 00b68d2c7da2 c61bef22b42f'}


def read(path):
    return json.loads(path.read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def models():
    path = SHARED/'models_frozen.json'
    assert sha(path) == '5fc931f8a26dd564595e1a6d4935e5e0d834f89d6de2bf017de3ef51805430ea'
    frozen = read(path)['models']
    code = {x:sha(Path('development/predict/common')/x) for x in
            ('features.py','market.py','training.py','preprocessing.py')}
    out = {}
    for (sym, group), hashes in PREFIX.items():
        for source, prefix in zip(SOURCES, hashes.split()):
            r, = [m for m in frozen if m['complete_sha256'].startswith(prefix)]
            decay = .6 if group == 'E6' and source.startswith('mlp') else 0.
            meta = dict(r, symbol=sym, group=group, source=source, decay=decay,
                        registered_decay=.6 if group == 'E3' else decay, code=code,
                        gate='level_one' if group == 'E3' else 'raw')
            out[f'{sym}_{group}_{source}'] = dict(meta, predictor_id=digest(meta))
    assert len(out) == 16
    return out


def registry(contract):
    entities, specs, fits = models(), [], {}
    for sym in SYMBOLS:
        im = sym == 'IM'

        def add(i, source='none', mode='normal', variant='main', params=(), seed=None):
            history = variant in ('round4','round5')
            group = ('E3' if history else ('E5' if im else 'E6')) if source != 'none' else None
            key = f'{sym}_{group}_{source}'
            model = entities.get(key, {})
            policy = f'_s{seed}' if seed is not None else ''
            sid = f'{sym}_B_E{i}_{variant}_{source}{policy}'
            batch = 1 + int(source == 'oracle')
            row = dict(method_id=f'E{i}', method=METHODS[i], symbol=sym, scheme='B',
                       parameters=dict(zip(('gamma','xi_scale'),params)), input_group=group,
                       decay=model.get('decay'), registered_decay=model.get('registered_decay'),
                       source=source, source_kind=source.split('_')[0], policy_seed=seed,
                       predictor_id=model.get('predictor_id'), predictor_seed=int(source[-1])
                       if source.startswith('mlp') else None, variant=variant, historical=history)
            fit_id = None
            if i in (3,4,7,8) and source != 'none':
                fit_id = sid+'_'+digest([row, contract])[:16]
                fits[fit_id] = dict(row, fit_id=fit_id, folder=f'fit/{METHODS[i]}/{sym}/{fit_id}')
            specs.append(dict(row, fit_id=fit_id, training_fingerprint=fit_id or 'no_fit',
                              signal_mode=mode, strategy_id=sid+'_'+mode, batch=f'batch_{batch:04}'))

        add(0)
        for source in SOURCES+('zero',):
            mode = 'zero' if source == 'zero' else 'normal'
            for g,b in ([(16,1),(8,1)] if im else [(4,2),(5,2.7),(5.5,2.7)]):
                add(1, source, mode, f'g{g}_b{b}', (g,b))
            add(2, source, mode)
            add(6, source, mode)
            if not im:
                for variant in ('full','short'):
                    add(5, source, mode, variant)
        for source in SOURCES:
            oracle = source == 'oracle'
            pair = ((8,2) if oracle else (16 if source == 'ridge' else 8,1)) if im else (
                    (8,4) if oracle else (4,2))
            add(1, source, variant='round4', params=pair)
            if not im:
                add(1, source, variant='round5', params=(7,3.6) if oracle else (
                    5 if source == 'ridge' else 5.5,2.7))
        for i in ([3,4,7,8] if im else [7,8]):
            for seed in (range(3) if i == 8 else [None]):
                for source in SOURCES:
                    for mode in ('normal','zero'):
                        add(i, source, mode, seed=seed)
                add(i, 'blind', 'blind', seed=seed)
        add(7, variant='make')
        assert sum(r['symbol']==sym for r in specs) == (97 if im else 98)
    assert len(set(s['strategy_id'] for s in specs)) == 195 and len(fits) == 60
    assert set(s['fit_id'] for s in specs) == set(fits)|{None}
    return dict(strategies=specs, fits=fits, predictors=entities, contract=contract)


def module(method, name):
    return import_module(f'development.execution.{method}.{name}')


def build_algo(spec, provider=None, frozen_artifact=None, trace=True):
    from development.execution.signal_twap.executor import ScheduledIOC, SignalTWAP
    kw = dict(SETTINGS[spec['symbol']], trace=trace)
    i = int(spec['method_id'][1:])
    if i == 0:
        return ScheduledIOC(**kw)
    if i == 1:
        return SignalTWAP(**kw, provider=provider, **spec['parameters'])
    cls = module(spec['method'], 'executor').Executor
    if i in (2,5,6):
        return cls(**kw, provider=provider, variant='short' if spec['variant']=='short' else 'full')
    artifact = 'make' if spec['variant']=='make' else frozen_artifact
    return cls(**kw, provider=provider, artifact=artifact)

