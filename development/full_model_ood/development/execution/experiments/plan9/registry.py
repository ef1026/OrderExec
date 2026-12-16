"""Experiment identities and immutable exchange-day calendar for Plan9."""
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from development.execution.common.plan8_registry import METHODS, SYMBOLS, digest, sha

PPO = ('signal_rl', 'ppo_residual', 'ppo_stopping', 'ppo_factorized', 'ppo_adaptive_twap',
       'ppo_expert_selection', 'ppo_mpc', 'ppo_continuous', 'ppo_maker_taker', 'ppo_recurrent',
       'ppo_constrained', 'ppo_cvar', 'ppo_hierarchical')
BOUNDS = ('2022-07-22','2023-10-01','2024-01-01','2024-04-01','2024-07-01',
          '2024-10-01','2025-01-01','2025-04-01','2025-07-01','2025-10-01','2026-01-01','2026-12-01')
SIZES = (292,60,58,59,64,61,57,60,66,60,219)
WINDOWS = dict(D1=66,D2=126,D3=183,D4=244,D5=308,D6=425)
SPLITS = ('execution_fit','execution_validation','historical_test')
FOLDS = tuple(f'F{i}' for i in range(1,8))+('EVAL',)
SOURCES = ('P0',)+tuple(f'P{p}_s{s}' for p in range(1,7) for s in range(3))+('oracle',)


def calendar(data=Path('data')):
    dates = {s:{} for s in ('initial_train','initial_validation',*SPLITS)}
    fold_dates, hashes = {}, {}
    for symbol in SYMBOLS:
        paths = sorted(p for p in (data/symbol).glob('*.parquet') if BOUNDS[0]<=p.stem<BOUNDS[-1])
        days = [date.fromisoformat(p.stem).isoformat() for p in paths]
        parts = [[d for d in days if a<=d<b] for a,b in zip(BOUNDS,BOUNDS[1:])]
        if tuple(map(len,parts))!=SIZES or len(set(days))!=1056:
            raise ValueError(f'{symbol} unexpected quarter counts: {list(map(len,parts))}')
        for key,ds in zip(dates,[parts[0],parts[1],sum(parts[2:9],[]),parts[9],parts[10]],strict=True):
            dates[key][symbol] = ds
        fold_dates[symbol] = {}
        for i,fold in enumerate(FOLDS):
            out = parts[i+2] if i<7 else parts[9]+parts[10]
            fold_dates[symbol][fold] = dict(train=sum(parts[:i+1],[]),valid=parts[i+1],output=out,
                                             information_before=BOUNDS[i+2])
        if sum([fold_dates[symbol][f]['output'] for f in FOLDS[:-1]],[])!=dates['execution_fit'][symbol]:
            raise ValueError('OOF coverage')
        hashes.update({p.as_posix():sha(p) for p in paths})
    if any(d['IM']!=d['ETF'] for d in dates.values()):
        raise ValueError('exchange calendars differ')
    return dict(dates=dates,folds=fold_dates,data=hashes,windows=WINDOWS)


def registry(contract, batch_size=64):
    """Fixed-rule Zero is shared only for the common readiness mask, verified at inference."""
    if batch_size<1:
        raise ValueError('empty batch')
    strategies, fits = [], {}
    for symbol in SYMBOLS:
        im = symbol=='IM'
        def add(method_id, source='none', variant='main', params=None, window=None, seed=None):
            ppo = method_id.startswith('PPO-')
            method = PPO[int(method_id[4:])] if ppo else METHODS[int(method_id[1:])]
            kind = source.split('_')[0]
            spec = dict(symbol=symbol,scheme='B',method_id=method_id,method=method,variant=variant,
                        source=source,source_kind=kind,predictor_seed=int(source[-1]) if '_s' in source else None,
                        policy_seed=seed,window=window,parameters=params or {},historical=False)
            name = '_'.join(str(x) for x in (symbol,method_id,variant,source,window,
                                            f's{seed}' if ppo else None) if x is not None)
            fid = None
            if window:
                fid = f'{name}_{digest([spec,contract])[:16]}'
                if fid in fits:
                    raise ValueError(f'duplicate fit {fid}')
                fits[fid] = dict(spec, fit_id=fid,folder=f'fit/{method}/{symbol}/{fid}')
            modes = [source] if source in ('blind','zero') else ['normal','zero'] if window else ['normal']
            for mode in modes:
                strategies.append(dict(spec,fit_id=fid,strategy_id=f'{name}_{mode}',signal_mode=mode))

        add('E0')
        add('E7',variant='make')
        for source in (*SOURCES,'zero'):
            for gamma,b in ([(16,1),(8,1)] if im else [(4,2),(5,2.7),(5.5,2.7)]):
                add('E1',source,f'g{gamma}_b{b}',dict(gamma=gamma,xi_scale=b))
            add('E2',source)
            add('E6',source)
            if not im:
                for v in ('full','short'):
                    add('E5',source,v)
        for w in WINDOWS:
            for source in (*SOURCES,'blind'):
                for m in (['E3','E4','E7'] if im else ['E7']):
                    add(m,source,window=w)
                for i in range(13):
                    if i in ((6,7) if im else (2,)):
                        continue
                    for seed in range(3):
                        add(f'PPO-{i:02}',source,window=w,seed=seed)
                        if i==0:
                            add('PPO-00',source,'matched',window=w,seed=seed)
    groups = defaultdict(list)
    for spec in strategies:
        groups[spec['symbol'],spec['source']=='oracle'].append(spec)
    for (_,oracle), rows in groups.items():
        rows.sort(key=lambda r:(r['method_id'],r['variant'],r['source_kind'],r['window'] or '',r['strategy_id']))
        for j,r in enumerate(rows):
            r['batch'] = ('oracle_' if oracle else 'ordinary_')+f'{j//batch_size:04d}'
    if len(set(s['strategy_id'] for s in strategies))!=19669 or len(fits)!=9954:
        raise ValueError('unexpected or duplicate identities')
    if Counter(f['window'] for f in fits.values())!=dict.fromkeys(WINDOWS,1659):
        raise ValueError('missing fit window')
    if {s['fit_id'] for s in strategies}!={None,*fits}:
        raise ValueError('dangling fit')
    return dict(contract=contract,strategies=strategies,fits=fits,batch_size=batch_size)

