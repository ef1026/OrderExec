"""Frozen Plan9 inputs and deterministic Plan10 selection universe."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import importlib.metadata
import sys
import pandas as pd

from ..plan9 import registry as R, artifacts, analysis as A
from ...common.plan8_registry import read, digest, sha
from ...common.partitions import verify

OLD = artifacts.RUNS/'execution_plan9_20261213_02'
PRED = artifacts.PREDICT/'predict_plan9_20261213_01'
V,H = A.VALIDATION,A.REVIEW
SIZES = (10,6,12)
COUNTS = {'ETF': (147,49,893,20148), 'IM': (133,28,817,20116)}
CSV = Path('development/report/report9_data')/f'report9_combinations_{OLD.name}.csv'
METHODS = {'E0':'普通 TWAP','E2':'带价格预测的 Almgren–Chriss','E3':'最优停止',
           'E4':'离散动态规划','E6':'首步枚举与后续模拟','E7':'挂单与吃单成本回归'}
pr={'IM':['岭回归','Transformer','GRU 循环网络','多层感知机','LightGBM 方向与幅度','分期限选模','三模型等权集成'],
'ETF':['岭回归','LightGBM 方向与幅度','LightGBM 直接回归','LightGBM 时间衰减回归','XGBoost 回归','分期限选模','三模型等权集成']}
ppo=['直接定量 · 终局奖励','调整 TWAP 补单量','等待或交易一手','先择时再定量','动态选择 TWAP 参数','选择执行规则','修正模型预测控制','连续交易比例','挂单、吃单或等待','循环网络定量','完成约束','尾部风险控制','分层目标与下单']
def name(k,v):
    if k=='E1':return '自适应 TWAP（'+v[1:].replace('_b','，')+'）'
    if k=='E5':return '模型预测控制 · '+('全期限' if v=='full' else '仅 6 秒')
    if k.startswith('PPO'):return 'PPO · '+('直接定量 · 分段奖励' if v=='matched' else ppo[int(k[-2:])])
    return METHODS[k]

def require(ok, message):
    if not ok:
        raise ValueError(message)


def cuts(days, n):
    edges = [k*len(days)//n for k in range(n+1)]
    blocks = [days[a:b] for a,b in zip(edges,edges[1:])]
    choices = list(map(list,combinations(range(n), n//2)))
    require(sum(blocks,[]) == days and len(set(days))==len(days) and min(map(len,blocks)), 'bad dates')
    require(all(set(a).isdisjoint(b) and len(a+b)==n for a,b in zip(choices,reversed(choices))), 'complements')
    require(all(2*sum(i in row for row in choices)==len(choices) for i in range(n)), 'unbalanced')
    return dict(edges=edges, ranges=[[b[0],b[-1]] for b in blocks], select=choices)


def candidates(reg, review, sym):
    rows = defaultdict(list)
    for s in reg['strategies']:
        if s['symbol']!=sym or s['signal_mode']!='normal' or s['window'] not in (None,'D6'):
            continue
        if s['method_id']!='E0' and s['source_kind'] not in A.ORDINARY:
            continue
        sid = s['strategy_id']
        require(sid in review, sid)
        rows[s['method_id'],s['variant'],s['window'],s['source_kind']].append(s)
    baseline, = rows.pop(('E0','main',None,'none'))
    groups = []
    for (method,variant,window,kind),specs in rows.items():
        seeds = [(s['predictor_seed'],s['policy_seed']) for s in specs]
        expected = [(p,a) for p in ([None] if kind=='P0' else range(3))
                    for a in (range(3) if method.startswith('PPO') else [None])]
        require(len(seeds)==len(expected) and set(seeds)==set(expected), (method,variant,kind))
        groups.append(dict(execution=name(method,variant),prediction=pr[sym][int(kind[1:])],
                           window=window,parameters=specs[0]['parameters'],specs=specs))
    n,f,k,_ = COUNTS[sym]
    require(len(groups)==n and sum(g['window'] is None for g in groups)==f and
            sum(len(g['specs']) for g in groups)==k and
            len({g['execution'] for g in groups})==n//7 and
            len({(g['execution'],g['prediction']) for g in groups})==n, sym)
    return dict(baseline=baseline, groups=groups)


def specs(universe):
    return [universe['baseline']]+[s for g in universe['groups'] for s in g['specs']]


def check_tables(pool, split, sym, table):
    fields = A.IDENTITY+['split','fill','parents','mean_is_bps']
    q = pd.read_parquet(OLD/'analysis'/split/'qualification.parquet',columns=fields)
    q = q[q.symbol==sym].set_index(['strategy_id','fill'], verify_integrity=True)
    c = table[(table['时期']==('执行验证' if split==V else '历史复核')) &
              (table['品种']==('中证1000 ETF' if sym=='ETF' else '中证1000 股指期货')) &
              table['执行训练交易日'].isin(['固定规则','425'])]
    c = c.set_index(['执行方法','预测方法','撮合方式'],verify_integrity=True)
    require(len(c)==2*len(pool['groups']), 'report coverage')
    for fill,label in zip(A.FILLS,['排队撮合','穿价撮合']):
        for s in specs(pool):
            key=s['strategy_id'],fill
            row=q.loc[key]
            for col in A.IDENTITY:
                if col!='strategy_id':
                    require((pd.isna(row[col]) if s[col] is None else row[col]==s[col]),(key,col))
            require(row.split==split and row.parents==(5520 if split==V else COUNTS[sym][-1]), key)
        base=q.loc[(pool['baseline']['strategy_id'],fill),'mean_is_bps']
        for g in pool['groups']:
            ref=c.loc[(g['execution'],g['prediction'],label)]
            costs=[q.loc[(s['strategy_id'],fill),'mean_is_bps'] for s in g['specs']]
            require(ref['种子组合数']==len(costs) and abs(base-sum(costs)/len(costs)-ref['平均节省（bp）'])<5.1e-10,
                    ('rounded report cross-check',sym,split,g['execution'],g['prediction']))


def fingerprints():
    paths=[OLD/f'{n}.json' for n in ['manifest','registry','freeze','review.lock','complete','config_snapshot','environment']]
    paths += [PRED/'manifest.json',PRED/'freeze.json',CSV,Path('plan/plan10.md')]
    for split in (V,H):
        paths += [OLD/'audit'/split/(s+'.json') for s in ('ETF','IM','receipts','released')]
        paths.append(OLD/'analysis'/split/'complete.json')
    return {str(p):sha(p) for p in paths}


def audit():
    m,reg,freeze,lock,done,env = (read(OLD/(x+'.json')) for x in
                                 ['manifest','registry','freeze','review.lock','complete','environment'])
    require(not m['smoke'] and m['predict']==PRED.name and m['run_id']==OLD.name and
            sha(OLD/'freeze.json')==lock['freeze']==done['freeze'] and
            sha(OLD/'review.lock.json')==done['review'] and sha(PRED/'freeze.json')==freeze['prediction'] and
            sha(OLD/'registry.json')==freeze['registry'] and sha(OLD/'manifest.json')==freeze['manifest'] and
            digest(reg)==m['registry_sha256'] and digest(read(OLD/'config_snapshot.json'))==m['config_sha256'] and
            digest(R.registry(m['contract'],reg['batch_size']))==digest(reg), 'source chain')
    require(sys.executable==env['executable'] and sys.version==env['python'] and
            all(importlib.metadata.version(k)==v for k,v in env['versions'].items()), 'environment')
    for f,h in m['sources'].items():
        require(sha(OLD/'source'/f)==h==sha(Path(f)), f)
    cal=R.calendar()
    require(all(m[k]==v for k,v in cal.items()), 'calendar, market or fold changed')
    refs=artifacts.prediction_ref(PRED,cal)
    require(refs==read(OLD/'references/predict.json'), 'prediction reference')
    print('verified calendar, archived sources and prediction snapshots',flush=True)
    ids=set(lock['review_ids'])
    require(len(ids)==len(lock['review_ids'])==7055 and
            sha(OLD/'analysis'/V/'complete.json')==lock['validation'] and
            sha(OLD/'audit'/V/'receipts.json')==lock['inventory'],'review lock')
    pools={sym:candidates(reg,ids,sym) for sym in COUNTS}
    weights={}
    for sym,pool in pools.items():
        window=digest({day:sha(OLD/'parents'/sym/day/'complete.json') for day in m['dates']['execution_fit'][sym]})
        for s in specs(pool):
            fid=s['fit_id']
            if fid:
                spec=reg['fits'][fid]
                path=spec['folder']
                meta=verify(OLD,path)
                weights[fid]=sha(OLD/path/'complete.json')
                require(weights[fid]==freeze['fits'][fid] and meta['inputs']['spec']==spec and
                        meta['inputs']['registry']==reg['contract'] and meta['inputs']['dates']==window and
                        meta['result']['fit_id']==fid,fid)
    table=pd.read_csv(CSV,dtype={'执行训练交易日':str})
    index={}
    for split,n in [(V,9300),(H,33945)]:
        folder=OLD/'audit'/split
        inv=sha(folder/'receipts.json')
        require(read(folder/'released.json')==dict(partitions=n,inventory=inv) and
                len(read(folder/'receipts.json'))==n,'release')
        a=verify(OLD,'analysis/'+split,dict(inventory=inv,freeze=done['freeze']))
        require(a['result']['review_ids']==lock['review_ids'] and a['result']['rows']==done['totals'][split],split)
        require(not any((OLD/'scratch'/'daily'/split).rglob('*.npz')), 'available results require reuse')
        index[split]={}
        for sym,pool in pools.items():
            check_tables(pool,split,sym,table)
            receipts=read(folder/(sym+'.json'))
            days=m['dates'][split][sym]
            require(sorted(receipts)==days,'dates')
            counts=[]
            for day in days:
                path=f'parents/{sym}/{day}'
                rec=verify(OLD,path)
                require(sha(OLD/path/'complete.json')==receipts[day] and rec['inputs']['manifest']==freeze['manifest']
                        and rec['result']['fold']=='EVAL' and rec['result']['split']==split, path)
                counts.append(rec['result']['parents'])
            require(sum(counts)==(5520 if split==V else COUNTS[sym][-1]),'parents')
            index[split][sym]=dict(days=days,counts=counts,receipts=receipts,
                                  splits={str(n):cuts(days,n) for n in SIZES})
    return dict(pools=pools,index=index,weights=weights,sources=fingerprints(),
                rules=dict(benchmark='TWAP',fills=list(A.FILLS),score='min(queue,cross)',tolerance=A.TOL,
                           ties='descending anchored midrank, shared first',tail='linear P95 inclusive',
                           quality=['mean_is','cvar95','completion','unfilled'],denominator='nonfallback'),
                forecasts=read(PRED/'freeze.json')['folds'])
