"""Add descriptive metrics/figures to report3; frozen experiment outputs are read-only."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COLORS = ['#3974b5', '#df8533']
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
                    'axes.spines.top':False, 'axes.spines.right':False})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(frame, **keys):
    mask = np.ones(len(frame), bool)
    for key, value in keys.items(): mask &= frame[key].eq(value).to_numpy()
    result = frame.loc[mask]
    assert len(result) == 1, (keys, len(result))
    return result.iloc[0]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);args=parser.parse_args()
    run=args.run_id;out=ROOT/'development/execution/runs'/run;reportdir=ROOT/'development/report'
    target=out/'presentation/other_metrics_20261206';target.mkdir(parents=True,exist_ok=True)
    report=reportdir/'report3.md'
    original=target/'report3_before_supplement.md'
    if not original.exists(): original.write_bytes(report.read_bytes())
    frozen={str(p.relative_to(ROOT)):sha(p) for p in
            [out/'complete.json',out/'report_delivery.json',reportdir/'report1.md',reportdir/'report2.md',
             *sorted((out/'analysis').glob('*.csv'))]}
    data={name:pd.read_csv(out/'analysis'/f'{name}.csv') for name in
          ('summary','comparisons','seed_comparisons','slices')}
    data={k:v[(v.split=='evaluation') & (v['fill']=='queue')].copy() for k,v in data.items()}
    summary=data['summary'];slices=data['slices']
    # Read parent outputs, never simulate or infer. Save the exact aggregation and valid denominators.
    fields=['is_net_bps','spread_bps','markout5_bps','children','cancels','finish_seconds','participation']
    behavior=target/'behavior.csv';sources={}
    if not behavior.exists():
        rows=[]
        for symbol in ('IM','ETF'):
            frames=[]
            for path in sorted((out/'daily/evaluation'/symbol).glob('*/parents.parquet')):
                marker=json.loads((path.parent/'complete.json').read_text())
                assert sha(path)==marker['files']['parents.parquet']
                sources[str(path.relative_to(ROOT))]=sha(path)
                frames.append(pd.read_parquet(path,columns=['strategy','fill','completed',*fields]))
            frame=pd.concat(frames,ignore_index=True);frame=frame[frame['fill']=='queue']
            assert frame.finish_seconds.notna().equals(frame.completed.astype(bool))
            for strategy,block in frame.groupby('strategy'):
                rows.append({'strategy':strategy,'parents':len(block),
                    **{key:float(block[key].mean()) for key in fields},
                    **{key+'_valid_parents':int(block[key].notna().sum()) for key in fields}})
        pd.DataFrame(rows).to_csv(behavior,index=False)
        (target/'behavior_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    behavior_frame=pd.read_csv(behavior)
    assert len(behavior_frame)==40
    summary=summary.merge(behavior_frame,on='strategy',validate='one_to_one',suffixes=('','_behavior'))
    np.testing.assert_array_equal(summary.parents,summary.parents_behavior)
    def base(sym,scheme): return pick(summary,symbol=sym,scheme=scheme,kind='twap')
    def models(sym,scheme,g,m):
        block=summary[(summary.symbol==sym)&(summary.scheme==scheme)&(summary.group==g)&(summary.method==m)]
        assert len(block)==(1 if m=='ridge' else 3)
        return block
    points=[];figures=[]
    def save(fig,name,title):
        fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,0,1,.95))
        filename=f'report3_extra_{name}_{run}.png'
        fig.savefig(reportdir/'figures'/filename,dpi=155);plt.close(fig)
        figures.append(filename);return 'figures/'+filename
    def draw(ax,x,value,color,error=0,digits=3,ci=None):
        ax.bar(x,value,width=.36,color=color)
        below=above=error
        if ci is not None: below=value-ci[0];above=ci[1]-value
        if error or ci is not None:
            ax.errorbar(x,value,yerr=np.array([[max(0,below)],[max(0,above)]]),fmt='none',ecolor='#333',capsize=3)
        label=f'{value:+.{digits}f}'
        ax.annotate(label,(x,value+above if value>=0 else value-below),
                    xytext=(0,4 if value>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
    def decorate(ax,title,label,labels):
        ax.set(title=title,ylabel=label);ax.set_xticks(range(len(labels)),labels)
        ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18);ax.margins(y=.3)
    def legend(ax):
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c,label=f'Scheme {s}') for c,s in zip(COLORS,('A','B'))],fontsize=8,ncol=2)

    # Tail confidence intervals are paired day intervals, not seed dispersion.
    fig,axes=plt.subplots(4,2,figsize=(12,13))
    for i,(metric,g) in enumerate((('p95_is_bps','E3'),('p95_is_bps','E5'),('cvar95_is_bps','E3'),('cvar95_is_bps','E5'))):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,m in enumerate(('ridge','mlp')):
                for offset,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                    b=base(sym,scheme);value=b[metric]-models(sym,scheme,g,m)[metric].mean()
                    comparisons=data['comparisons' if m=='ridge' else 'seed_comparisons']
                    r=pick(comparisons,symbol=sym,scheme=scheme,group=g,method=m,reference=b.strategy)
                    ci=(-r[metric+'_ci_high'],-r[metric+'_ci_low'])
                    draw(ax,k+offset,value,color,ci=ci)
                    points.append(dict(figure='tail_ci',symbol=sym,scheme=scheme,group=g,method=m,metric=metric,value=value,low=ci[0],high=ci[1]))
            decorate(ax,f'{g} | {sym}',('P95' if metric.startswith('p95') else 'CVaR95')+' saving (bp)',['Ridge','MLP seed mean'])
            if i==0:legend(ax)
    for j in range(2):
        for first in (0,2):
            limits=[axes[i,j].get_ylim() for i in (first,first+1)]
            for i in (first,first+1):
                axes[i,j].set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
    tail=save(fig,'tail_ci','P95 and CVaR95 improvements vs matching TWAP\n'
              '2026 historical evaluation; higher is better; error bars = paired day-bootstrap 95% CI')

    categories=[('E3','ridge'),('E3','mlp'),('E5','ridge'),('E5','mlp')]
    labels=['E3\nRidge','E3\nMLP','E5\nRidge','E5\nMLP']
    def metrics_figure(name,metrics,title):
        fig,axes=plt.subplots(len(metrics),2,figsize=(12,3.8*len(metrics)),squeeze=False)
        for i,(field,ylabel,sign,scale,digits) in enumerate(metrics):
            for j,sym in enumerate(('IM','ETF')):
                ax=axes[i,j]
                factor=scale[sym] if isinstance(scale,dict) else scale
                for k,(g,m) in enumerate(categories):
                    for offset,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                        b=base(sym,scheme);rows=models(sym,scheme,g,m)
                        values=sign*(rows[field].to_numpy()-b[field])*factor
                        value=float(values.mean());error=float(values.std(ddof=1)) if len(values)>1 else 0
                        draw(ax,k+offset,value,color,error,digits)
                        points.append(dict(figure=name,symbol=sym,scheme=scheme,group=g,method=m,metric=field,
                                           value=value,seed_sd=error,baseline=b[field],model_mean=rows[field].mean()))
                decorate(ax,sym,ylabel[sym] if isinstance(ylabel,dict) else ylabel,labels)
                if i==0:legend(ax)
        return save(fig,name,title+'\n2026 historical evaluation; MLP error bars = three-seed SD')
    unfinished=metrics_figure('unfinished',[
        ('incomplete','Reduction in unfinished parents',-1,1,2),
        ('unfilled',{'IM':'Reduction in unfilled contracts','ETF':'Reduction in unfilled shares (10,000)'},-1,{'IM':1,'ETF':1/1e4},2)],
        'Unfinished orders and quantity | TWAP minus model; positive = less unfinished')
    pressure=metrics_figure('sweep',[
        ('sweep_share','Reduction in tail-fill share (pp)',-1,100,3)],
        'Closing-stage fills | TWAP minus model; positive = less volume filled during the tail')
    execution=metrics_figure('execution',[
        ('children','Reduction in child orders per parent',-1,1,2),
        ('finish_seconds','Earlier completion (seconds)',-1,1,2)],
        'Order activity and completion timing | positive = fewer orders / earlier completion')
    costs=metrics_figure('cost_components',[
        ('is_net_bps','Net IS saving (bp)',-1,1,4),
        ('spread_bps','Spread cost reduction (bp)',-1,1,4),
        ('markout5_bps','Increase in signed 5s markout (bp)',1,1,4)],
        'Fees, spread and post-fill prices | descriptive metrics, not a causal decomposition')

    fig,axes=plt.subplots(2,2,figsize=(12,8))
    month_rows=[]
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,m in enumerate(('ridge','mlp')):
                for offset,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                    b=base(sym,scheme);values=[]
                    for month in sorted(slices[slices['slice']=='month'].value.unique()):
                        baseline=pick(slices,strategy=b.strategy,slice='month',value=month)
                        rr=slices[(slices.symbol==sym)&(slices.scheme==scheme)&(slices.group==g)&(slices.method==m)&(slices['slice']=='month')&(slices.value==month)]
                        assert len(rr)==(1 if m=='ridge' else 3)
                        saving=baseline.mean_is_bps-rr.mean_is_bps.mean();values.append(saving)
                        month_rows.append(dict(symbol=sym,scheme=scheme,group=g,method=m,month=month,saving_bps=saving))
                    value=sum(v>0 for v in values);draw(ax,k+offset,value,color,digits=0)
                    points.append(dict(figure='positive_months',symbol=sym,scheme=scheme,group=g,method=m,value=value,months=len(values)))
            decorate(ax,f'{g} | {sym}','Months with positive mean saving',['Ridge','MLP seed mean'])
            ax.set_ylim(0,13);ax.set_yticks([0,2,4,6,8,10,11]);ax.axhline(11,color='#aaa',lw=.7,ls='--')
            if i==0:legend(ax)
    months=save(fig,'positive_months','Monthly consistency vs matching TWAP | January-November 2026\n'
                'Count of positive monthly means, not significance; MLP evaluated on the seed mean')

    fig,axes=plt.subplots(2,2,figsize=(12,8))
    direction_rows=[]
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,(m,side) in enumerate((('ridge','BUY'),('ridge','SELL'),('mlp','BUY'),('mlp','SELL'))):
                for offset,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                    b=base(sym,scheme);baseline=pick(slices,strategy=b.strategy,slice='side',value=side)
                    rr=slices[(slices.symbol==sym)&(slices.scheme==scheme)&(slices.group==g)&(slices.method==m)&(slices['slice']=='side')&(slices.value==side)]
                    values=baseline.mean_is_bps-rr.mean_is_bps.to_numpy();value=values.mean()
                    error=values.std(ddof=1) if len(values)>1 else 0
                    draw(ax,k+offset,value,color,error)
                    direction_rows.append(dict(symbol=sym,scheme=scheme,group=g,method=m,side=side,saving_bps=value,seed_sd=error))
            decorate(ax,f'{g} | {sym}','Mean IS saving (bp)',['Ridge\nBUY','Ridge\nSELL','MLP\nBUY','MLP\nSELL'])
            if i==0:legend(ax)
    directions=save(fig,'directions','Buy / sell asymmetry vs matching TWAP\n'
                    '2026 historical evaluation; higher is better; MLP error bars = three-seed SD')
    for name,rows in [('plot_values',points),('monthly_signs',month_rows),('direction_summary',direction_rows)]:
        pd.DataFrame(rows).to_csv(target/f'{name}.csv',index=False)
    link=f'../execution/runs/{run}/presentation/other_metrics_20261206'
    supplement=f'''## 7. 尾部改善是否有统计支持

**IM B 的价值更多体现在尾部，而不是平均成本。** E3 Ridge 的 P95 降低 **0.339 bp**、CVaR95 降低 **0.603 bp**；E3 MLP 三种子均值分别降低 **0.473 bp、0.944 bp**。后者 CVaR95 改善的日级 95% 区间为 **[0.777，1.122] bp**，支持尾部改善；但平均成本仍接近打平，MLP 也有少量未完成父单。

**ETF A 的尾部改善较明确，ETF B 更接近持平。** ETF A E3 Ridge 的 P95 从 **14.535 降至 13.524 bp**，CVaR95 从 **20.006 降至 18.716 bp**；CVaR95 改善区间为 **[1.145，1.444] bp**。ETF B E3 Ridge 的 CVaR95 点估计增加 **0.0178 bp**，但改善区间 **[−0.0600，+0.0239] bp** 跨零，不能据此断言尾部显著恶化。

下面四行分别是 E3／E5 的 P95、E3／E5 的 CVaR95；左列 IM、右列 ETF，蓝色 A、橙色 B。纵轴均为 `TWAP − 模型`，正值更好。**本图误差条是按交易日配对的 95% 区间，不是种子标准差。** MLP 对三个独立种子的指标取均值，共享日期抽样；未校正多重比较。

![P95 与 CVaR95 改善及配对区间]({tail})

## 8. 父单完成率相同，剩余数量也可能不同

ETF A E3 Ridge 的未完成父单从 TWAP 的 **24 个降至 19 个**，累计未成交量从 **586.20 万份降至 480.11 万份**。父单完成情况与剩余数量同时改善。

ETF B E3 Ridge 的未完成父单仍为 **29 个**，累计未成交量却从 **620.71 万份增至 644.43 万份**。因此，不能只看“有多少个父单完成”，还要看失败父单剩了多少量。

IM B 的两个 Ridge 均全部完成；E3 MLP 三个种子的未完成父单数依次为 **1、1、0**。图中 MLP 是三个独立运行的均值，出现小数不代表存在部分父单；误差条为种子标准差。

上行是未完成父单减少数，下行是未成交数量减少值，均按 `TWAP − 模型`，正值表示改善。IM 数量单位为手，ETF 为万份；这是整个评价期的累计值，不是单个父单平均值。期末估值不能算作真实成交。

![未完成父单和未成交数量]({unfinished})

## 9. 收尾阶段是否更拥挤

**ETF A 减少了最后阶段的成交量。** TWAP 收尾成交占比为 **14.09%**，模型家族／输入均值约 **7.91%～8.09%**；ETF B 则从 **14.87%** 小幅升至 **15.25%～15.29%**。

IM A 从 TWAP 的约 **0.012%** 升至 **2.08%～2.34%**；IM B 从约 **0.014%** 升至 **0.38%～0.50%**。下面画相对 TWAP 的减少值，单位百分点，正值表示更少数量在收尾阶段成交；误差条为 MLP 种子标准差。

![收尾成交占比的减少]({pressure})

ETF A 的尾部、未完成量、收尾占比同时改善，与减少收尾压力的解释相符，但尚未单独验证因果关系。收尾占比只统计实际收尾成交，不能代表所有待成交量，因此必须结合上一节的未完成数量看。ETF A 的 ξ＝2 本身也改变了未来成本估值，不能把全部改善归因于预测。

## 10. 月度稳定性与买卖方向

**ETF B 的四个家族／输入组合均在 11 个月中保持正的平均节省。** ETF A 均为 **8／11 个月**，6 月、7 月、10 月为负。IM A 只有 **2～3 个**正收益月，IM B 为 **4～6 个**。

本图统计月度均值的正负，不表示每个月都有统计显著性；MLP 先对该月三个种子的指标取平均，再判断正负，不是对各种子的正收益月数取平均。

![正收益月份数]({months})

**IM B 的买卖两侧会相互抵消，ETF B 比较对称。** E3 Ridge 在 IM B 的买单节省 **+0.0094 bp**、卖单 **−0.0152 bp**；E3 MLP 为 **+0.0212／−0.0241 bp**。ETF B E3 Ridge 则为 **+0.0511／+0.0527 bp**，MLP 为 **+0.0502／+0.0499 bp**（买／卖）。

下图按买卖方向分别与同方向 TWAP 配对，误差条为 MLP 种子标准差，未另外推断方向差异的统计显著性。该分组用于定位问题，不能根据已查看结果直接改成“只做买单”。

![买卖方向的成本改善]({directions})

## 11. 下单次数与完成时间

以 E3 为例，ETF A 每父单平均子单数从 **13.24** 降至 Ridge 的 **12.55**、MLP 的 **12.29**；已完成父单的平均完成时间从 **87.00 秒**提前至约 **84.53～84.87 秒**。ETF B 子单数从 **19.86** 降至约 **18.77～19.15**，平均完成时间仍约 **87 秒**。

IM 的模型通常比 TWAP 提前约 **1～1.7 秒**完成，却没有获得稳定的平均成本改善，说明提前成交本身不是择时成功的证据。

图中上行正值表示子单数更少，下行正值表示完成更早，均按 `TWAP − 模型`。**更少／更早并不自动代表更优。** 完成时间从实际父单起点计算，只统计完整成交父单，两策略的条件样本可能不同；不能用它掩盖未完成父单。误差条为 MLP 种子标准差。本轮全部 IOC，已记录撤单次数为零。

![子单数量与完成时间]({execution})

## 12. 费用、价差与成交后价格变化

加入现有模拟器费率后，主要排名没有改变。ETF B E3 Ridge 的 TWAP 平均净成本为 **2.9502 bp**，模型为 **2.8983 bp**，净节省约 **0.0519 bp**。

同一策略的成交价差成本从 **2.2344 升至 2.2381 bp**，没有节省价差；成交后 5 秒的有符号价格变化从 **−0.1740 改善至 −0.1396 bp**，负向程度减轻。这与收益更多来自成交时机的解释相符，但不是独立的因果证明。

下图三行依次为：净 IS 节省（TWAP−模型）、成交价差成本减少（TWAP−模型）、有符号 5 秒 markout 增加（模型−TWAP）。三者分开计算，**不能相加当作成本分解**。markout 沿用源实现的价格对齐规则，正变化表示按交易方向计算的成交后价格变化更有利。

价差与 markout 仅针对实际可评价的成交：每个父单先按原实现计算，再对有效父单取均值；两策略的成交时点及有效样本可能不同。图中为描述性比较，误差条仅表示 MLP 种子标准差，不提供新的配对显著性结论；净成本使用原模拟费率，未新增真实市场冲击。

![净成本、价差和成交后价格变化]({costs})

另外，模型信号在控制更新中的有效覆盖约为 IM **91.05%～91.17%**、ETF **98.87%～98.88%**。这是信号可用比例，不是预测准确率；不能与 Oracle 额外要求未来标签有效的覆盖率直接等同。

**综合判断：ETF A 更突出的是风险与完成质量，ETF B 更突出的是均值收益的月度稳定性，IM B 值得继续解释尾部改善与买卖方向差异。** MLP 没有全面优于 Ridge：IM B 的 MLP 尾部改善更强，但完成情况略弱；ETF A 的 E3 Ridge 在均值与完成情况上更有竞争力。

补充数据：[成交行为及有效样本数]({link}/behavior.csv) · [图表数值]({link}/plot_values.csv) · [月度正负明细]({link}/monthly_signs.csv) · [方向分组]({link}/direction_summary.csv)。这些分析只读取已完成回测，未改变策略、参数、原始指标或重新回放。

'''
    text=original.read_text();anchor='## 7. 覆盖、验收与使用边界'
    assert text.count(anchor)==1
    text=text.replace(anchor,supplement+'## 13. 覆盖、验收与使用边界')
    report.write_text(text)
    for link in re.findall(r'\]\(([^)]+)\)',text):
        if not link.startswith(('http','#')):assert (report.parent/link).exists(),link
    for name,digest in frozen.items():assert sha(ROOT/name)==digest,name
    delivery={'run_id':run,'report':str(report.relative_to(ROOT)),'report_sha256':sha(report),
              'previous_report_sha256':sha(original),'frozen_artifacts_unchanged':frozen,
              'figures':{n:sha(reportdir/'figures'/n) for n in figures},
              'data':{p.name:sha(p) for p in target.glob('*.csv')},'script_sha256':sha(Path(__file__))}
    (target/'delivery.json').write_text(json.dumps(delivery,indent=2)+'\n')
    print(f'Updated {report}; {len(figures)} supplementary figures; frozen experiment artifacts unchanged.')


if __name__=='__main__':main()
