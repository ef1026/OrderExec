"""Strict paired, day-cluster statistics; aliases are not additional evidence."""
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from common.artifacts import read_json,sha
from method.oracle_executor.report import algorithm_summary,write_csv
from .core import out,guard,dates,atomic_json,completed,commit
from .pipeline import parquet
from .verification import check_pairing

REPEATS=2000


def bootstrap_distribution(cost,complete,days,repeats=REPEATS):
    """Exactly reproduce expanded day resamples, including NumPy linear P95 and tied CVaR."""
    cost=np.asarray(cost,float);complete=np.asarray(complete,float)
    unique,di=np.unique(days,return_inverse=True);nd=len(unique)
    if nd<2:return None
    rng=np.random.default_rng(0)
    draws=rng.integers(0,nd,size=(repeats,nd))
    counts=np.bincount(di,minlength=nd)
    sums=np.bincount(di,weights=cost,minlength=nd)
    completed_sums=np.bincount(di,weights=complete,minlength=nd)
    total=counts[draws].sum(axis=1)
    means=sums[draws].sum(axis=1)/total
    completes=completed_sums[draws].sum(axis=1)/total
    order=np.argsort(cost,kind='stable');x=cost[order];sorted_days=di[order]
    p95=np.empty(repeats);cvar=np.empty(repeats)
    for i,draw in enumerate(draws):
        dayweight=np.bincount(draw,minlength=nd)
        weight=dayweight[sorted_days];cumulative=np.cumsum(weight)
        q=(total[i]-1)*.95;lo=int(np.floor(q));hi=int(np.ceil(q))
        left=np.searchsorted(cumulative,lo,side='right');right=np.searchsorted(cumulative,hi,side='right')
        threshold=x[left]+(x[right]-x[left])*(q-lo)
        start=np.searchsorted(x,threshold,side='left')
        p95[i]=threshold
        cvar[i]=np.sum(x[start:]*weight[start:])/weight[start:].sum()
    return np.column_stack([means,p95,cvar,completes])


def comparison(cost,other,days,boot,otherboot):
    d=cost-other
    _,di=np.unique(days,return_inverse=True)
    daymeans=np.bincount(di,weights=d)/np.bincount(di)
    result={'delta_is_bps':float(d.mean()),'day_equal_delta_bps':float(daymeans.mean()),
            'win_rate':float((d<-1e-9).mean()),'tie_rate':float((abs(d)<=1e-9).mean()),'loss_rate':float((d>1e-9).mean())}
    names=['mean_is','p95','cvar95','completed']
    if boot is not None and otherboot is not None:
        intervals=np.quantile(boot-otherboot,[.025,.975],axis=0)
        for j,name in enumerate(names):result.update({f'{name}_ci95_low':float(intervals[0,j]),f'{name}_ci95_high':float(intervals[1,j])})
    return result


def summarize_part(run,split,symbol,fill):
    base=out(run);ident=guard(run,True);folder=base/'metrics'/split/symbol/fill
    if completed(folder,ident):return {'reused':True,'split':split,'symbol':symbol,'fill':fill}
    regs=[r for r in read_json(base/'registry.json') if r['symbol']==symbol]
    ds=dates(run,split)[symbol]
    replay=base/'replay'/split/symbol/fill
    def load(strategy):
        return [r for day in ds for r in pq.read_table(replay/strategy/day/'parents.parquet').to_pylist()]
    reference=load('twap'); day_values=np.asarray([r['day'] for r in reference]);side_values=np.asarray([r['side'] for r in reference])
    months=np.asarray([d[:7] for d in day_values]);n=len(reference)
    selections=[('all','all',np.ones(n,bool)),('side','BUY',side_values=='BUY'),('side','SELL',side_values=='SELL')]
    selections += [('month',month,months==month) for month in sorted(set(months))]
    unique=[r for r in regs if not r['is_alias']]
    unique.sort(key=lambda r:({'twap':0,'off':1,'oracle_feature_ready':2,'ridge':3,'mlp':4}[r['method']],r['strategy_id']))
    arrays={};boots={};summaries={};daily=[];cover=[];pairs=[];summary_rows=[];comparison_rows=[]
    for reg in unique:
        strategy=reg['strategy_id'];rows=reference if strategy=='twap' else load(strategy)
        check_pairing(reference,rows)
        costs=np.asarray([r['is_bps'] for r in rows]);complete=np.asarray([r['completed'] for r in rows],float)
        arrays[strategy]=(costs,complete)
        boots[strategy]={};summaries[strategy]={}
        for kind,value,mask in selections:
            if not mask.any():continue
            selected=[row for row,keep in zip(rows,mask) if keep]
            stats=algorithm_summary(selected);summaries[strategy][kind,value]=stats
            boots[strategy][kind,value]=bootstrap_distribution(costs[mask],complete[mask],day_values[mask])
        for day in ds:
            selection=[r for r in rows if r['day']==day]
            daily.append({'strategy_id':strategy,'day':day,**algorithm_summary(selection)})
        cov=defaultdict(float)
        for day in ds:
            evidence=read_json(replay/strategy/day/'complete.json')
            for key,val in evidence['coverage'].items():cov[key]+=val
        cover.append({'strategy_id':strategy,**cov})
    for reg in regs:
        strategy=reg['strategy_id'];canonical=reg['model_id'] or strategy
        costs,complete=arrays[canonical]
        key={'split':split,'symbol':symbol,'fill':fill,'strategy_id':strategy,'method':reg['method'],'input_group':reg['group'],
             'lambda':reg['decay'],'canonical_lambda':reg['canonical_decay'],'seed':reg['seed'],'is_alias':reg['is_alias']}
        controls=['twap','off','oracle_feature_ready'] if reg['model_id'] else {'twap':[],'off':['twap'],'oracle_feature_ready':['twap','off']}[strategy]
        if reg['method']=='mlp':controls.append(f"ridge_{reg['group']}_l{reg['canonical_decay']:.1f}_s0")
        for kind,value,mask in selections:
            if not mask.any():continue
            skey={**key,'slice':kind,'value':value};stats=summaries[canonical][kind,value]
            summary_rows.append({**skey,**stats})
            for control in controls:
                bc=arrays[control][0]
                bstats=summaries[control][kind,value]
                row={**skey,'reference':control,**comparison(costs[mask],bc[mask],day_values[mask],boots[canonical][kind,value],boots[control][kind,value]),
                     'delta_p95_bps':stats['is_p95_bps']-bstats['is_p95_bps'],
                     'delta_cvar95_bps':stats['is_cvar95_bps']-bstats['is_cvar95_bps'],
                     'delta_completed':stats['completed']-bstats['completed']}
                comparison_rows.append(row)
        if reg['model_id']:
            np.testing.assert_allclose(costs-arrays['twap'][0],(costs-arrays['off'][0])+(arrays['off'][0]-arrays['twap'][0]),rtol=0,atol=1e-10)
            # Compact full paired differences retain the exact shared parent index; all registered identities included.
            pairrows=[{'parent_index':i,'model_minus_off':float(costs[i]-arrays['off'][0][i]),
                       'model_minus_twap':float(costs[i]-arrays['twap'][0][i]),
                       'model_minus_oracle':float(costs[i]-arrays['oracle_feature_ready'][0][i])} for i in range(n)]
            parquet(folder/'paired'/f'{strategy}.parquet',pairrows)
    parquet(folder/'paired_parent_index.parquet',[{k:r[k] for k in ('symbol','contract','day','nominal_start_ns','actual_start_ns','deadline_ns','side','quantity','fill_mode')} for r in reference])
    seed_rows=[];seed_comparisons=[]
    for group in sorted({r['group'] for r in regs if r['model_id']}):
        for decay in (0.,.2,.4,.6,.8):
            sr=[r for r in regs if r['method']=='mlp' and r['group']==group and r['decay']==decay];assert len(sr)==3
            mids=[r['model_id'] for r in sr]
            for kind,value,mask in selections:
                if not mask.any():continue
                key={'split':split,'symbol':symbol,'fill':fill,'input_group':group,'lambda':decay,'slice':kind,'value':value,'seeds':3}
                records=[summaries[mid][kind,value] for mid in mids];row=dict(key)
                for name in records[0]:
                    values=[r[name] for r in records if r[name] is not None]
                    if values:row[name+'_mean']=float(np.mean(values));row[name+'_std']=float(np.std(values,ddof=1))
                seed_rows.append(row)
                # Mean of each seed's bootstrap tail metrics; never CVaR of averaged-parent costs.
                boot=None if boots[mids[0]][kind,value] is None else np.mean([boots[mid][kind,value] for mid in mids],axis=0)
                avgcost=np.mean([arrays[mid][0] for mid in mids],axis=0)
                for control in ('twap','off','oracle_feature_ready',f"ridge_{group}_l{sr[0]['canonical_decay']:.1f}_s0"):
                    base_stats=summaries[control][kind,value]
                    seed_comparisons.append({**key,'reference':control,
                        **comparison(avgcost[mask],arrays[control][0][mask],day_values[mask],boot,boots[control][kind,value]),
                        'delta_p95_bps':row['is_p95_bps_mean']-base_stats['is_p95_bps'],
                        'delta_cvar95_bps':row['is_cvar95_bps_mean']-base_stats['is_cvar95_bps'],
                        'delta_completed':row['completed_mean']-base_stats['completed']})
    # Statistics may share verified alias evidence; actual replay above remains independent.
    canonical_daily=defaultdict(list)
    for row in daily:canonical_daily[row['strategy_id']].append(row)
    canonical_cover={row['strategy_id']:row for row in cover}
    daily=[];cover=[]
    for reg in regs:
        source=reg['model_id'] or reg['strategy_id']
        daily.extend([{**row,'strategy_id':reg['strategy_id'],'is_alias':reg['is_alias']} for row in canonical_daily[source]])
        row={**canonical_cover[source],'strategy_id':reg['strategy_id'],'is_alias':reg['is_alias']}
        eligible=row.get('eligible',0);decisions=row.get('decisions',0)
        row['feature_ready_per_eligible']=row.get('feature_ready',0)/eligible if eligible else None
        row['ioc_per_eligible']=row.get('forecast_ioc',0)/eligible if eligible else None
        row['ioc_per_decision']=row.get('forecast_ioc',0)/decisions if decisions else None
        row['forecast_filled_share']=row.get('forecast_filled_quantity',0)/sum(r['quantity'] for r in reference)
        cover.append(row)
    folder.mkdir(parents=True,exist_ok=True)
    for name,rows in [('summary',summary_rows),('comparisons',comparison_rows),('seed_summary',seed_rows),('seed_comparisons',seed_comparisons),('daily',daily),('signal_coverage',cover)]:
        write_csv(folder/f'{name}.csv',rows)
    coverage=[]
    for day in ds:
        m=read_json(base/'cache/model'/symbol/day/'complete.json');o=read_json(base/'cache/oracle'/symbol/day/'complete.json')
        coverage.append({'day':day,'raw_rows':m['rows'],'causal_ready_rows':m['ready_rows'],**{k:o[k] for k in ('ready_without_all_future_labels','old_oracle_ready','new_oracle_ready','old_ready_new_not_ready')}})
    write_csv(folder/'feature_coverage.csv',coverage)
    atomic_json(folder/'paired_manifest.json',{'parents':n,'strategies':len(regs),'alias_count':sum(r['is_alias'] for r in regs),
        'strict_pairing':True,'bootstrap_repeats':REPEATS,'bootstrap_seed':0,'tail_definition':'cost >= linear empirical P95',
        'paired_files':{p.name:sha(p) for p in (folder/'paired').glob('*.parquet')}})
    commit(folder,ident,{'parents':n,'registered_strategies':len(regs)})
    return {'split':split,'symbol':symbol,'fill':fill,'parents':n,'registered_strategies':len(regs)}
