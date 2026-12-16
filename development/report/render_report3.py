"""Reader report3 and exportable figures, using audited plan3 results only."""
import argparse
import json
from pathlib import Path
import sys
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
COLORS=['#3974b5','#df8533']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                    'axes.spines.top':False,'axes.spines.right':False})


def one(frame, **keys):
    mask=np.ones(len(frame),bool)
    for k,v in keys.items():mask &= frame[k].eq(v).to_numpy()
    result=frame.loc[mask];assert len(result)==1,(keys,len(result))
    return result.iloc[0]


def annotate(ax,x,value,error=0,digits=3):
    ax.annotate(f'{value:+.{digits}f}',(x,value+error if value>=0 else value-error),
                xytext=(0,4 if value>=0 else -12),textcoords='offset points',ha='center',fontsize=8)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);args=p.parse_args()
    run=args.run_id;out=ROOT/'development/execution/runs'/run;folder=ROOT/'development/report'
    audit=json.loads((out/'independent_audit.json').read_text());assert audit['all_checks_passed']
    summary=pd.read_csv(out/'analysis/summary.csv');seeds=pd.read_csv(out/'analysis/seed_summary.csv')
    daily=pd.read_csv(out/'analysis/daily.csv');ab=pd.read_csv(out/'analysis/ab_comparisons.csv')
    figures=[]
    def result(sym,scheme,group,method,split='evaluation'):
        frame=summary if method=='ridge' else seeds
        return one(frame,symbol=sym,scheme=scheme,group=group,method=method,split=split,fill='queue')
    def control(sym,scheme,kind):
        return one(summary,symbol=sym,scheme=scheme,kind=kind,split='evaluation',fill='queue')
    def save(fig,name,title):
        fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,0,1,.94))
        name=f'report3_{name}_{run}.png';fig.savefig(folder/'figures'/name,dpi=155);plt.close(fig)
        figures.append(name);return f'figures/{name}'
    panels={}
    for field,label,name in [('saving_bps','Mean IS saving (bp)','mean'),
                              ('cvar_saving_bps','CVaR95 saving (bp)','tail'),
                              ('completion_delta_pp','Completion change (pp)','completion')]:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for j,sym in enumerate(('IM','ETF')):
            all_values=[]
            for i,g in enumerate(('E3','E5')):
                ax=axes[i,j]
                for offset,scheme,color in zip((-.18,.18),('A','B'),COLORS):
                    vals=[result(sym,scheme,g,m) for m in ('ridge','mlp')]
                    heights=[v[field] for v in vals];errors=[0,vals[1][field+'_std']]
                    ax.bar(np.arange(2)+offset,heights,width=.36,color=color,label=f'Scheme {scheme}',yerr=errors,capsize=3)
                    for k,v in enumerate(heights):
                        annotate(ax,k+offset,v,errors[k],4 if field=='completion_delta_pp' else 3)
                        all_values.extend([v-errors[k],v+errors[k]])
                ax.set(title=f'{g} | {sym}',ylabel=label)
                ax.set_xticks([0,1],['Ridge','MLP']);ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18)
                if i==0:ax.legend(fontsize=8,ncol=2)
            lo=min(0,min(all_values));hi=max(0,max(all_values));pad=max(hi-lo,.001)*.3
            for ax in axes[:,j]:ax.set_ylim(lo-pad,hi+pad)
        panels[name]=save(fig,name,f'Frozen-model execution vs matching TWAP | {label}\n'
                         '2026 historical evaluation; higher is better; MLP error bars = three-seed SD')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,scheme in enumerate(('A','B')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            rows=[control(sym,scheme,'oracle')]+[result(sym,scheme,g,m) for g in ('E3','E5') for m in ('ridge','mlp')]
            heights=[r.saving_bps for r in rows];errors=[0,0,rows[2].saving_bps_std,0,rows[4].saving_bps_std]
            bars=ax.bar(range(5),heights,color=COLORS[i],yerr=errors,capsize=3)
            for k in (2,4):bars[k].set_hatch('//')
            for k,v in enumerate(heights):annotate(ax,k,v,errors[k])
            ax.set_xticks(range(5),['Oracle','E3\nRidge','E3\nMLP','E5\nRidge','E5\nMLP'])
            ax.set(title=f'{sym} / {scheme}',ylabel='Mean IS saving (bp)')
            ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18);ax.margins(y=.25)
    panels['oracle']=save(fig,'oracle','How much of the Oracle saving survives?\n'
                          'Same executor and parameters within each panel; MLP error bars = seed SD')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for k,method in enumerate(('ridge','mlp')):
                r=one(ab,symbol=sym,group=g,method=method,seed='0' if method=='ridge' else 'mean',split='evaluation',fill='queue')
                value=r.mean_is_bps_delta;lo=r.mean_is_bps_ci_low;hi=r.mean_is_bps_ci_high
                ax.bar(k,value,width=.5,color=COLORS[1])
                ax.errorbar(k,value,yerr=np.array([[value-lo],[hi-value]]),fmt='none',ecolor='#333',capsize=3)
                annotate(ax,k,value,value-lo if value<0 else hi-value)
            ax.set_xticks([0,1],['Ridge','MLP seed mean']);ax.set(title=f'{g} | {sym}',ylabel='Actual mean IS: B minus A (bp)')
            ax.axhline(0,color='#777',lw=.7);ax.grid(axis='y',alpha=.18);ax.margins(y=.3)
    panels['ab']=save(fig,'ab','Direct A / B comparison | identical model, paired parents\n'
                      'Negative favors B; error bars = day-cluster bootstrap 95% CI; ETF parameters differ')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,g in enumerate(('E3','E5')):
        for j,sym in enumerate(('IM','ETF')):
            ax=axes[i,j]
            for scheme,color in zip(('A','B'),COLORS):
                base=daily[(daily.symbol==sym)&(daily.scheme==scheme)&(daily.kind=='twap')&(daily.split=='evaluation')&(daily['fill']=='queue')].set_index('day')
                for method,style in [('ridge','-'),('mlp','--')]:
                    d=daily[(daily.symbol==sym)&(daily.scheme==scheme)&(daily.group==g)&(daily.method==method)&(daily.split=='evaluation')&(daily['fill']=='queue')].copy()
                    d['saving']=d.day.map(base.mean_is_bps)-d.mean_is_bps
                    by_seed=[]
                    for seed,part in d.groupby('seed'):
                        months=[]
                        for month,block in part.groupby(part.day.str[:7]):months.append((month,np.average(block.saving,weights=block.parents)))
                        by_seed.append(np.array([v for _,v in months]))
                    values=np.mean(by_seed,axis=0);x=np.arange(len(values))
                    ax.plot(x,values,marker='o',ls=style,ms=3,color=color,label=f'{scheme} {method.upper()}')
                    if method=='mlp':
                        sd=np.std(by_seed,axis=0,ddof=1);ax.fill_between(x,values-sd,values+sd,color=color,alpha=.12)
            ax.set_xticks(x,[m[2:] for m,_ in months],rotation=60,fontsize=7)
            ax.set(title=f'{g} | {sym}',ylabel='Mean saving vs TWAP (bp)')
            ax.axhline(0,color='#777',lw=.7);ax.grid(alpha=.15);ax.legend(fontsize=7,ncol=2)
    panels['monthly']=save(fig,'monthly','Monthly stability | frozen models and execution parameters\n'
                           '2026 historical evaluation; solid = Ridge; dashed = MLP; bands = seed SD')
    descriptions=[];quality=[];history=[]
    for sym in ('IM','ETF'):
        for scheme in ('A','B'):
            for g in ('E3','E5'):
                ridge=result(sym,scheme,g,'ridge');mlp=result(sym,scheme,g,'mlp')
                descriptions.append(f'- **{sym} / {scheme} / {g}**：Ridge 节省 **{ridge.saving_bps:+.4f} bp**，日级 95% 区间 **[{ridge.saving_ci_low:+.4f}, {ridge.saving_ci_high:+.4f}]**；MLP 三种子均值节省 **{mlp.saving_bps:+.4f} bp**，区间 **[{mlp.saving_ci_low:+.4f}, {mlp.saving_ci_high:+.4f}]**。')
                quality.append(f'- **{sym} / {scheme} / {g}**：Ridge 尾部节省 **{ridge.cvar_saving_bps:+.4f} bp**、完成率变化 **{ridge.completion_delta_pp:+.4f} 个百分点**；MLP 分别为 **{mlp.cvar_saving_bps:+.4f} bp**、**{mlp.completion_delta_pp:+.4f} 个百分点**。三项要求通过：Ridge **{int(ridge.passes)}/1**，MLP **{int(mlp.passed_seeds)}/3**。')
    for sym in ('IM','ETF'):
        for scheme in ('A','B'):
            vals=[result(sym,scheme,g,m,'validation').saving_bps for g in ('E3','E5') for m in ('ridge','mlp')]
            history.append(f'- **{sym} / {scheme}**：2025 下半年四个模型家族／输入组合的平均节省范围为 **{min(vals):+.4f}～{max(vals):+.4f} bp**。')
    actual=summary[(summary.split=='evaluation')&(summary['fill']=='queue')&(summary.kind=='model')]
    passed=actual[actual.passes]
    assert len(passed)==8 and set(zip(passed.symbol,passed.scheme))=={('ETF','A')}, 'rewrite narrative for changed results'
    oracle_summary=[]
    for sym in ('IM','ETF'):
        for scheme in ('A','B'):
            vals=[100*result(sym,scheme,g,m).retention for g in ('E3','E5') for m in ('ridge','mlp')]
            oracle_summary.append(f'- **{sym} / {scheme}**：Oracle 节省 **{control(sym,scheme,"oracle").saving_bps:+.4f} bp**；模型家族／输入组合保留率为 **{min(vals):+.2f}%～{max(vals):+.2f}%**。')
    counts=audit['counts']
    base=f'../execution/runs/{run}'
    text=f'''# OrderExec：真实预测接入自适应 TWAP

**ETF A 的 8 个模型策略在评价期都通过了平均成本、尾部和完成率三项点估计要求；IM 尚未获得稳定的平均成本改善。真实预测下 B 的平均实际成本更低，但 ETF B 未同时通过尾部与完成率要求。** Oracle 下 A 的均值优势没有直接延续到真实模型。

本轮复用 **4 个 Ridge＋12 个 MLP**，没有重新训练。16 个模型各自接入 A／B，形成 **32 个模型策略＋4 个 Oracle＋4 个 TWAP**。两个时期、两种撮合口径，共 **160 个策略／撮合／时期组合**。

运行编号 `{run}`；源模型 `decoupled_20261205_03`；源 Oracle `oracle_twap_20261205_02`。主图使用 2026 年 219 个交易日，2025 下半年 126 日用于实现核对和稳定性观察。两期均已查看，属于历史研究评价，不是全新样本外验证。此前结果分别保留在 [report1.md](report1.md)、[report2.md](report2.md)。

## 1. 做了什么

- **IM A／B**：总长 32 秒，每 4／2 秒调整，分别读取 4／2 秒预测；γ＝4、ξ 系数＝1；最后 4 秒收尾。
- **ETF A／B**：总长 96 秒，每 12／6 秒调整，分别读取 12／6 秒预测；γ＝4、ξ 系数分别为 2／1；最后 12 秒收尾。
- **E3，20 维**：当前及过去 5、15、30、60 秒，每块包含价差、买一量、卖一量、一档 OFI。
- **E5，25 维**：每块在 E3 基础上加入一档 Imbalance。两品种均只依赖一档特征和一档有效性检查。

λ 只登记 0.6，一档权重恒为 1，复用已有 λ＝0 等价产物。MLP 三个种子分别执行；图中是三个结果的均值，不是预测集成。参数全部在本轮开始前固定，没有按真实模型结果重新选择。

## 2. 真实预测能不能省成本

**两行对应 E3／E5，左列 IM、右列 ETF；蓝色 A、橙色 B。** 柱高为 `匹配 TWAP IS − 模型 IS`，单位 bp，越高越好。负值表示比 TWAP 更贵；同一品种统一纵轴范围。MLP 误差条为三个种子的标准差，不是置信区间。

![E3／E5 的模型执行成本改善]({panels['mean']})

{chr(10).join(descriptions)}

**IM：A 明显落后于 TWAP，B 接近打平。ETF：A、B 都有均值改善，B 的节省更大。** 区间按交易日配对重采样 2,000 次；MLP 区间对应三个独立运行的指标均值，各种子共享日期抽样。不把种子数当作三倍独立父单样本。

## 3. Oracle 的收益保留了多少

每个面板的执行器、参数和匹配 TWAP 相同，只改变信号来源。普通模型不使用未来标签筛选决策，Oracle 则有额外的未来标签与截止检查，因此覆盖率差异也保留在结果中。

![Oracle 与真实模型的成本节省]({panels['oracle']})

{chr(10).join(oracle_summary)}

保留率为 `(TWAP IS − 模型 IS) / (TWAP IS − Oracle IS)`；本轮四个 Oracle 分母均为正且日级区间下界大于零。负值表示模型没有保留收益、反而落后 TWAP；它不是预测准确率，不截断成零。

**Oracle 的大部分均值收益没有迁移到真实模型。** 这证明理想短期信号的执行收益不能直接当作模型策略的收益。当前结果没有单独隔离预测幅度、方向误差与执行器敏感性的贡献，不能据此断言某一个原因。

## 4. 平均、尾部与完成率

CVaR95 为最差尾部的平均成本，计算沿用 `成本 ≥ 经验 P95`，包含阈值处并列样本。尾部图为 `TWAP CVaR95 − 模型 CVaR95`，越高越好；完成率图为 `模型 − TWAP`，单位百分点，负值表示完成率下降。

![尾部成本改善]({panels['tail']})

![完成率变化]({panels['completion']})

{chr(10).join(quality)}

**ETF A 是本轮唯一全部模型配置同时通过三项点估计要求的组合。** 其中 E3 Ridge 的平均节省约 0.0329 bp，优于该组合其余三个家族／输入均值，但这只是历史描述，不是重新选出的部署模型。ETF B 的尾部差异较小，未通过点估计门槛不等于已证明尾部显著恶化；对应尾部与完成率的独立配对区间见明细。

完成率按是否完整成交计算，未成交量的期末对手价估值不算实际完成。MLP 家族均值通过与否不能替代三个种子各自验收；完整未完成父单清单见下方链接。

## 5. A 和 B，哪套更适合真实模型

这里直接计算同模型的 `B 实际 IS − A 实际 IS`，负值表示 B 更便宜，不是两套不同 TWAP 节省值的简单排名。Ridge 和 MLP 三种子均值的八个比较均为负，日级 95% 配对区间也均低于零；区间没有多重比较校正。

![相同模型的 A／B 实际成本差]({panels['ab']})

**真实预测下 B 的均值更好，综合验收却仍需保留 ETF A。** A／B 同时改变控制频率与预测期限，ETF 的 ξ 系数也不同，因此不能把差异完全归因于调整频率。IM B 比 A 好，也不等于 IM B 已稳定超过自己的 TWAP。

## 6. 月度表现与历史时期

每月使用相同模型和固定参数，按父单数量加权。实线为 Ridge、虚线为 MLP，颜色仍区分 A／B；MLP 阴影为三个种子的标准差。

![固定模型的月度成本节省]({panels['monthly']})

{chr(10).join(history)}

2025 下半年 ETF A／B 的模型策略均通过三项点估计要求；2026 年 ETF B 出现尾部或完成率未通过的情况，不能只选有利时期汇报。月份、买卖方向和各 MLP 种子的完整结果均保留。

## 7. 覆盖、验收与使用边界

{counts['partitions']:,} 个分日任务完成，共 **{counts['simulations']:,} 次独立父单模拟**。16 个源模型预测复现、15 项单元测试及四个真实交易日试运行通过；**{counts['control_rows_reproduced']:,} 条 TWAP／Oracle 父单记录**与旧运行复现一致。queue／cross 分别执行后逐父单行为和指标一致，主图展示 queue。

独立审计核对 **{counts['traces']:,} 条代表轨迹、{counts['model_signal_checks']:,} 次模型信号映射、{counts['integer_optimality_checks']:,} 次整数目标最优性**；源模型、数据和 report1／report2 指纹不变。{counts['skipped_arrival_windows']} 个到达行情不合格窗口按共同父单规则跳过，其余未完成父单均保留。缓存与决策覆盖明细记录了历史不足、异常特征及标签不可用等原因。

- ξ 系数继续乘完整未来成本。**ETF A 的 ξ＝2，零价格变化也不等价 TWAP**，所以其全部收益不能归因于预测方向；本轮未新增 off 消融。
- 模型仅使用过去一档信息；六维输出逆变换为 ticks 后只取对应期限，不插值、不取平均、不重训。临近截止采用原收尾，不能用超出剩余时间的期限做优化。
- 普通阶段和收尾均沿用原 IOC 撮合、500ms 延迟和数量限制。没有新增内生市场冲击，未成交部分按原期末对手价估值。
- 所有区间按交易日配对重采样；均值、P95、CVaR95、完成率分别计算，不用均值区间替代尾部区间。历史多配置结果未校正多重比较。

[全部策略指标]({base}/analysis/summary.csv) · [模型与 TWAP／Oracle 的配对差及区间]({base}/analysis/comparisons.csv) · [MLP 三种子汇总]({base}/analysis/seed_summary.csv) · [三种子均值的配对区间]({base}/analysis/seed_comparisons.csv)。

[A／B 配对比较]({base}/analysis/ab_comparisons.csv) · [月份与买卖方向]({base}/analysis/slices.csv) · [逐日指标]({base}/analysis/daily.csv) · [一档特征覆盖]({base}/feature_coverage.csv) · [未完成父单]({base}/incomplete_parents.csv)。

[运行登记与指纹]({base}/manifest.json) · [模型预测复现]({base}/source_prediction_reproduction.json) · [测试日志]({base}/tests.log) · [独立审计]({base}/independent_audit.json) · [统计定义]({base}/statistics_definition.json)。完整缓存、逐父单结果和代表轨迹保存在原运行环境的 `development/execution/runs/{run}/` 对应运行目录；本地保留汇总与报告，原始运行不覆盖。

下一步优先解释 ETF A 的收益来源，以及 IM 在真实信号下未能超过 TWAP 的原因；ETF B 先核对尾部与未完成父单。本轮不会自动调参、重训或启动消融，也不将当前历史结果视为可直接上线的证明。
'''
    (folder/'report3.md').write_text(text)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'report_delivery.json').write_text(json.dumps({'report':'development/report/report3.md',
        'report_sha256':sha(folder/'report3.md'),'figures':{n:sha(folder/'figures'/n) for n in figures},
        'script_sha256':sha(Path(__file__))},indent=2)+'\n')
    print(folder/'report3.md')


if __name__=='__main__':main()
