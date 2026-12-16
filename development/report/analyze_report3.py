"""Paired plan3 statistics from immutable, independently replayed parent results."""
import argparse
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'development/predict')]
import numpy as np
import pandas as pd
from development.execution.experiment import dump, sha, verify_partition
from method.model_executor.statistics import bootstrap_distribution

FIELDS = ['mean_is_bps','p95_is_bps','cvar95_is_bps','completion']


def stats(part):
    cost = part.is_bps.to_numpy(); threshold = np.quantile(cost,.95)
    return dict(parents=len(part), mean_is_bps=float(cost.mean()), p95_is_bps=float(threshold),
                cvar95_is_bps=float(cost[cost>=threshold].mean()), completion=float(part.completed.mean()),
                incomplete=int((~part.completed.astype(bool)).sum()), unfilled=float(part.unfilled.sum()),
                fill_rate=float(part.fill_rate.mean()), sweep_share=float(part.sweep_share.mean()),
                signal_coverage=float(part.signal_updates.sum()/max(1,part.updates.sum())),
                updates=int(part.updates.sum()), signal_updates=int(part.signal_updates.sum()),
                **{k:int(part[k].sum()) for k in ('history_not_ready','invalid_label','matched_after_deadline',
                   'beyond_deadline','invalid_current_book','invalid_adjacent_ofi','model_updates')})


def difference(a, b, boot_a, boot_b):
    result = {}
    for j, name in enumerate(FIELDS):
        result[name+'_delta'] = a[name]-b[name]
        lo, hi = np.quantile(boot_a[:,j]-boot_b[:,j],[.025,.975])
        result[name+'_ci_low'], result[name+'_ci_high'] = float(lo), float(hi)
    return result


def part_task(args):
    run, split, symbol, fill = args
    out = ROOT/'development/execution/runs'/run
    manifest = json.loads((out/'manifest.json').read_text())
    frames = []
    for job in manifest['jobs'][split]:
        if job[2] != symbol: continue
        folder = out/'daily'/split/symbol/job[3]
        assert verify_partition(folder,manifest['identity'])
        frame = pd.read_parquet(folder/'parents.parquet')
        frames.append(frame[frame['fill']==fill])
    data = pd.concat(frames,ignore_index=True)
    regs = [r for r in manifest['registry'] if r['symbol']==symbol]
    arrays, summaries, boots, daily, slices = {}, {}, {}, [], []
    common = None
    for r in regs:
        name = r['strategy']; p = data[data.strategy==name].set_index('parent').sort_index()
        assert p.index.is_unique
        if common is None: common = p.index
        assert common.equals(p.index), name
        arrays[name] = p
        summaries[name] = {**r,'split':split,'fill':fill,**stats(p)}
        boots[name] = bootstrap_distribution(p.is_bps.to_numpy(),p.completed.to_numpy(),p.day.to_numpy())
        for day, d in p.groupby('day'):
            daily.append({**r,'split':split,'fill':fill,'day':day,**stats(d)})
        for side, d in p.groupby('side'):
            slices.append({**r,'split':split,'fill':fill,'slice':'side','value':side,**stats(d)})
        for month, d in p.groupby(p.day.str[:7]):
            slices.append({**r,'split':split,'fill':fill,'slice':'month','value':month,**stats(d)})
    pairs = []
    for r in regs:
        name = r['strategy']; scheme = r['scheme']; row = summaries[name]
        base = next(x['strategy'] for x in regs if x['scheme']==scheme and x['kind']=='twap')
        oracle = next(x['strategy'] for x in regs if x['scheme']==scheme and x['kind']=='oracle')
        row['saving_bps'] = summaries[base]['mean_is_bps']-row['mean_is_bps']
        row['cvar_saving_bps'] = summaries[base]['cvar95_is_bps']-row['cvar95_is_bps']
        row['completion_delta_pp'] = 100*(row['completion']-summaries[base]['completion'])
        row['passes'] = bool(row['saving_bps']>0 and row['cvar_saving_bps']>=-1e-12 and row['completion_delta_pp']>=-1e-10)
        saving_boot = boots[base][:,0]-boots[name][:,0]
        row['saving_ci_low'],row['saving_ci_high'] = [float(v) for v in np.quantile(saving_boot,[.025,.975])]
        denominator = summaries[base]['mean_is_bps']-summaries[oracle]['mean_is_bps']
        oracle_low = np.quantile(boots[base][:,0]-boots[oracle][:,0],.025)
        row['oracle_saving_bps'] = denominator
        row['retention'] = row['saving_bps']/denominator if denominator>0 and oracle_low>0 else None
        for reference in (base,oracle):
            pairs.append({**r,'split':split,'fill':fill,'reference':reference,
                          **difference(row,summaries[reference],boots[name],boots[reference])})
    seeds, seed_pairs, ab = [], [], []
    for scheme in ('A','B'):
        base = next(x['strategy'] for x in regs if x['scheme']==scheme and x['kind']=='twap')
        oracle = next(x['strategy'] for x in regs if x['scheme']==scheme and x['kind']=='oracle')
        for group in ('E3','E5'):
            names = [r['strategy'] for r in regs if r['scheme']==scheme and r['group']==group and r['method']=='mlp']
            assert len(names)==3
            row = dict(symbol=symbol,scheme=scheme,group=group,method='mlp',split=split,fill=fill,seeds=3,
                       passed_seeds=sum(summaries[n]['passes'] for n in names))
            for field in (*FIELDS,'saving_bps','cvar_saving_bps','completion_delta_pp','sweep_share','signal_coverage','incomplete','retention'):
                values = [summaries[n][field] for n in names]
                row[field] = float(np.mean(values)) if all(v is not None for v in values) else None
                row[field+'_std'] = float(np.std(values,ddof=1)) if all(v is not None for v in values) else None
            mean_boot = np.mean([boots[n] for n in names],axis=0)
            row['saving_ci_low'], row['saving_ci_high'] = [float(v) for v in np.quantile(boots[base][:,0]-mean_boot[:,0],[.025,.975])]
            seeds.append(row)
            for ref in (base,oracle):
                seed_pairs.append({**{k:row[k] for k in ('symbol','scheme','group','method','split','fill')},
                                   'reference':ref,**difference(row,summaries[ref],mean_boot,boots[ref])})
    for group in ('E3','E5'):
        for method in ('ridge','mlp'):
            for seed in ((0,) if method=='ridge' else (0,1,2)):
                a = f'{symbol}_A_{group}_{method}_s{seed}'; b = f'{symbol}_B_{group}_{method}_s{seed}'
                ab.append(dict(symbol=symbol,group=group,method=method,seed=seed,split=split,fill=fill,
                               **difference(summaries[b],summaries[a],boots[b],boots[a])))
            if method=='mlp':
                aa = [f'{symbol}_A_{group}_mlp_s{s}' for s in (0,1,2)]
                bb = [f'{symbol}_B_{group}_mlp_s{s}' for s in (0,1,2)]
                a = {k:float(np.mean([summaries[n][k] for n in aa])) for k in FIELDS}
                b = {k:float(np.mean([summaries[n][k] for n in bb])) for k in FIELDS}
                ab.append(dict(symbol=symbol,group=group,method=method,seed='mean',split=split,fill=fill,
                    **difference(b,a,np.mean([boots[n] for n in bb],axis=0),np.mean([boots[n] for n in aa],axis=0))))
    target = out/'analysis'/split/symbol/fill; target.mkdir(parents=True,exist_ok=True)
    for name, rows in [('summary',list(summaries.values())),('comparisons',pairs),('seed_summary',seeds),
                       ('seed_comparisons',seed_pairs),('ab_comparisons',ab),('daily',daily),('slices',slices)]:
        pd.DataFrame(rows).to_csv(target/f'{name}.csv',index=False)
    dump(target/'complete.json',{'identity':manifest['identity'],'parents':len(common),'strategies':20,
         'repeats':2000,'seed':0,'files':{p.name:sha(p) for p in target.glob('*.csv')}})
    return str(target)


def verify_bootstrap():
    cost=np.array([1.,2.,2.,5.,-1.,4.]); complete=np.array([1,1,0,1,0,1])
    days=np.array(['a','a','b','b','c','c']); reps=37
    got=bootstrap_distribution(cost,complete,days,reps)
    draws=np.random.default_rng(0).integers(0,3,(reps,3)); expected=[]
    for draw in draws:
        ix=np.concatenate([np.flatnonzero(days==('a','b','c')[d]) for d in draw])
        x=cost[ix]; q=np.quantile(x,.95)
        expected.append([x.mean(),q,x[x>=q].mean(),complete[ix].mean()])
    np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    out=ROOT/'development/execution/runs'/args.run_id
    assert (out/'replay_complete.json').exists()
    verify_bootstrap()
    dump(out/'statistics_definition.json',{'script_sha256':sha(Path(__file__)),
         'bootstrap_implementation_sha256':sha(ROOT/'development/predict/method/model_executor/statistics.py'),
         'expanded_sample_bootstrap_test':'passed','repeats':2000,'seed':0,
         'comparison_sign':'strategy minus reference; AB is B minus A',
         'tail':'cost >= numpy linear empirical P95; all ties retained'})
    jobs=[(args.run_id,split,symbol,fill) for split in ('validation','evaluation')
          for symbol in ('IM','ETF') for fill in ('queue','cross')]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(part_task,jobs): print('Statistics complete',result,flush=True)
    target=out/'analysis'
    for name in ('summary','comparisons','seed_summary','seed_comparisons','ab_comparisons','daily','slices'):
        frames=[pd.read_csv(target/split/symbol/fill/f'{name}.csv') for _,split,symbol,fill in jobs]
        pd.concat(frames,ignore_index=True).to_csv(target/f'{name}.csv',index=False)
    assert len(pd.read_csv(target/'summary.csv'))==160
    dump(target/'complete.json',{'jobs':8,'combinations':160,'files':{p.name:sha(p) for p in target.glob('*.csv')}})


if __name__=='__main__':main()
