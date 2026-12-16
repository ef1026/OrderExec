"""Prepare the two report appendices from export_report11 outputs, with no training dependencies."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from . import figures11 as F
from .figures11 import G,V,H,assets,periods,pred
from development.execution.experiments.plan11.market import WINDOWS

tag='plan11_20261214_02'
raw=Path(__file__).parent/tag
out=Path(__file__).parent
fields=['symbol','period','execution','prediction','window','fill']
fills={'queue':'排队撮合','cross':'穿价撮合'}
problems={'mean_is':'平均成本','cvar95':'尾部成本','completion':'完成率','unfilled':'未成交量','baseline':'基线'}
comp={'zero':'同权重预测置零','blind':'无预测重训','d1':'训练最近 59 日','make':'全部挂单','e3':'最优停止',
      'e1_g8_b1':'自适应 TWAP（8，1）','e1_g16_b1':'自适应 TWAP（16，1）','p0':'岭回归',
      'ppo00':'PPO 直接定量 · 终局奖励','ppo00_matched':'PPO 直接定量 · 分段奖励',
      'e2':'带价格预测的 Almgren–Chriss','e6':'首步枚举与后续模拟','e7':'挂单与吃单成本回归','ppo08':'PPO 挂单、吃单或等待'}
split_names=dict(periods,execution_fit='执行训练')
def load():
    audit={s:json.loads((raw/s/'audit.json').read_bytes()) for s in assets}
    groups={s:json.loads((raw/s/'pool.json').read_bytes()) for s in assets}
    assert groups['AU']==groups['AG']
    G.manifest={'pools':{s:dict(groups=g) for s,g in groups.items()}}
    frames={};accuracies={};winners={};layouts={};parts=[];rows=[];comparisons=[];counts=[]
    for sym in assets:
        for t in split_names:
            d=raw/sym/t
            acc=pd.read_csv(d/'accuracy.csv')
            assert len(acc)==42 and set(acc.prediction)==set(pred)
            accuracies[sym,t]=acc.assign(symbol=sym,period=t)
            daily=pd.read_csv(d/'days.csv')
            assert daily.parents.sum()==audit[sym]['splits'][t]['parents']
            counts.append(daily.assign(symbol=sym,period=t))
            if t not in periods:continue
            a=pd.read_csv(d/'metrics.csv',float_precision='round_trip')
            a.loc[(a.method_id=='E7')&(a.variant=='make'),'execution']='全部挂单'
            a['symbol']=sym
            a['period']=t
            frames[sym,t]=a
            keys=['method_id','variant','source_kind','window','signal_mode','fill']
            b=pd.read_csv(d/'contrasts.csv').merge(a[keys+['execution','prediction','symbol','period']],on=keys,
                                                   how='left',validate='many_to_one')
            assert b.execution.notna().all()
            comparisons.append(b)
            part=pd.read_csv(d/'summary.csv',float_precision='round_trip').assign(symbol=sym,period=t)
            assert len(part)==324 and (part.eligible==0).equals(part.strict.isna())
            parts.append(part)
            blocks=json.loads((d/'blocks.json').read_bytes())
            assert blocks==layouts.setdefault(t,blocks)
            w=pd.read_csv(d/'joint.csv',float_precision='round_trip')
            assert w.groupby('mode').split_id.nunique().tolist()==[252]*4
            winners[sym,t]=w[w['mode']=='conservative']
            for r in w.itertuples(index=False):
                g=groups[sym][r.winner] if r.winner>=0 else dict(prediction='不适用',execution='回退普通 TWAP')
                ticks=['']*4 if r.winner<0 else ['未通过' if int(r.fail)&(1<<i) else '通过' for i in range(4)]
                mask=blocks['10']['select'][r.split_id]
                rows.append([assets[sym],periods[t],G.modes[r.mode],r.split_id+1,'、'.join(str(i+1) for i in mask),
                    g['prediction'],g['execution'],r.weight,r.selected,r.evaluated,r.rank,r.omega,r.logit,*ticks])
    joint=pd.DataFrame(rows,columns=['品种','时期','评分方式','切分序号','选优块序','预测方法','执行方法','切分内权重',
        '选优侧节省（bp）','评价侧节省（bp）','评价名次','相对排名','对数几率','成本','CVaR95','完成率','未成交量'])
    metrics=pd.concat(frames.values(),ignore_index=True)
    main=metrics[(metrics.signal_mode=='normal')&metrics.prediction.isin(pred)]
    k=[i for i in fields if i!='period']
    link=main[main.period==H].merge(main[main.period==V],on=k,suffixes=('_h','_v'),validate='one_to_one',how='left')
    assert link.stable_h.eq(link.passed_all_h & link.passed_all_v).all()
    assert link.selected_h.eq(link.selected_v).all() and link.selected_h.sum()==main[main.period==V].selected.sum()
    return dict(audit=audit,groups=groups,frames=frames,acc=accuracies,w=winners,layouts=layouts,table=pd.concat(parts),
                joint=joint,metrics=metrics,main=main,contrasts=pd.concat(comparisons),days=pd.concat(counts),link=link)


def named(a):
    x=a.copy()
    for k,names in [('period',split_names),('symbol',assets),('window',dict(WINDOWS,fixed='固定规则')),
                    ('fill',fills),('axis',G.sides),('mode',G.modes),('comparison',comp)]:
        if k in a:
            assert set(a[k])<=set(names),set(a[k])-set(names)
            x[k]=a[k].map(names)
    if 'fixed' in a:x['fixed']=a.fixed.replace({'all':'全部组合'})
    for c in ['selected','pass_fill','passed_all','stable']:
        if c in a and 'mode' not in a:x[c]=a[c].map({True:'是',False:'否'})
    return x


def tables(d):
    (out/'report11_data').mkdir(exist_ok=True)
    def put(label,df,columns):
        v=named(df)[list(columns)].rename(columns=columns) if columns else df
        path=out/'report11_data'/f'report11_{label}_{tag}.csv'
        v.to_csv(path,encoding='utf-8-sig',index=False)
        assert len(pd.read_csv(path))==len(v)
    pair=dict(period='时期',symbol='品种')
    acc=pd.concat(d['acc'].values())
    put('accuracy',acc.assign(reduction=100*acc.reduction),dict(pair,prediction='预测方法',horizon='期限（秒）',
        observations='有效时点数',rmse='均方根误差（最小变动价位）',reduction='较岭回归误差下降百分比'))
    put('days',d['days'],dict(pair,day='交易日',contract='合约',fold='预测折',parents='父单笔数',
        skipped_slots='跳过的双向下单时点数',rows='行情行数',ready='特征就绪行数'))
    labels=dict(pair,execution='执行方法',prediction='预测方法',window='训练交易日',fill='撮合方式',n='种子组合数')
    a=d['main']
    put('combinations',a.assign(completion_gain=a.completion_gain*100),dict(labels,saving_bps='平均节省（bp）',
        saving_bps_low='下界（bp）',saving_bps_high='上界（bp）',cvar95_saving_bps='尾部成本降幅（bp）',
        completion_gain='完成率增幅（百分点）',unfilled_reduction='未成交量减少（手）',pass_fill='本撮合全部种子合格',
        passed_all='本期全部种子双撮合合格',selected='验证选中',stable='两期稳定'))
    a=d['metrics']
    mode={'normal':'原始输入','zero':'预测置零','blind':'无预测重训','make':'全挂单'}
    a=a.assign(route=a.signal_mode.replace(mode),completion_rate=100*a.completion_rate)
    a.loc[a.source_kind=='oracle','route']='理想信息及其对照'
    put('quality',a,dict(labels,route='信号模式',parents='父单数',mean_is_bps='平均成本（bp）',p50_bps='中位成本（bp）',
        p95_bps='P95（bp）',cvar95_bps='CVaR95（bp）',completion_rate='完成率（%）',incomplete='未完成订单数',
        unfilled='累计未成交量（手）',finish_seconds='完成耗时（秒）',maker_share='挂单成交占比',sweep_share='收尾成交占比'))
    b=d['contrasts']
    b=b[(b.signal_mode=='normal')&b.prediction.isin(pred)]
    put('controls',b,dict(labels,comparison='配对对照',saving_bps='对照减本组合（bp）',saving_bps_low='下界（bp）',saving_bps_high='上界（bp）'))
    a=d['link']
    b=a[a.selected_v].copy()
    b['stable']=b.stable_h
    b['issues']=b.failures_h.fillna('').apply(lambda s:'、'.join(problems[z] for z in s.split(',') if z))
    put('shortlist',b,dict(symbol='品种',execution='执行方法',prediction='预测方法',window='训练交易日',fill='撮合方式',
        saving_bps_v='验证节省（bp）',saving_bps_h='复核节省（bp）',saving_bps_low_h='复核下界（bp）',
        saving_bps_high_h='复核上界（bp）',stable='两期稳定',issues='本撮合至少一个种子失守的条件'))
    put('summary',d['table'],dict(pair,blocks='块数',axis='选优范围',fixed='固定方法',mode='评分方式',
        candidates='候选数',splits='总切分数',eligible='有冠军的切分数',fallback='回退率',
        strict='严格排名退化率',median='恰在中位比例',inclusive='含中位退化率',
        selected='选优侧平均节省（bp）',evaluated='评价侧平均节省（bp）',not_better='未战胜普通 TWAP 比例',
        passed='评价侧质量通过率',mean_is='均值未过比例',cvar95='CVaR95 未过比例',
        completion='完成率未过比例',unfilled='未成交量未过比例'))
    put('joint',d['joint'],None)


def figures(d):
    F.setup(out,tag)
    F.timeline()
    F.timeline(d['layouts'])
    for t in periods:
        F.accuracy(d['acc'],t)
        for s in assets:
            F.matrix(d['frames'][s,t],s,t)
            if t==H:
                for metric in ('cvar95_bps','p95_bps','completion_rate','unfilled'):
                    F.matrix(d['frames'][s,t],s,t,metric)
    F.distribution(d['w'])
    G.scatter(d['w'])
    F.failures(d['table'])
    for quality in (False,True):
        G.heatmap(d['table'],'prediction',None,quality)
        for s in assets:G.heatmap(d['table'],'execution',s,quality)
    for s in assets:G.quality_by_method(d['table'],s)


if __name__=='__main__':
    data=load()
    tables(data)
    figures(data)
