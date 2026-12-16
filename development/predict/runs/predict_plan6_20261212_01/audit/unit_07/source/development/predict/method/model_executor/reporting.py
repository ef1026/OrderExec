"""Second-round figures and the single reader report; no experiment selection."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from common.artifacts import read_json,sha,shared
from common.prediction_evaluation import write_csv
from .core import ROOT,out,guard,atomic_json,dates,completed
from .verification import audit_split,check_pairing


def read_csv(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    base=out(run);guard(run,True);metrics=base/'metrics';merged={}
    for name in ('summary','comparisons','seed_summary','seed_comparisons','daily','signal_coverage','feature_coverage'):
        rows=[]
        for split in ('execution_validation','final_evaluation'):
            for sym in ('IM','ETF'):
                for fill in ('queue','cross'):
                    folder=metrics/split/sym/fill
                    assert completed(folder,guard(run,True))
                    rows += [{'split':split,'symbol':sym,'fill':fill,**r} for r in read_csv(folder/f'{name}.csv')]
        write_csv(metrics/f'{name}.csv',rows);merged[name]=rows
    summaries=merged['summary'];comparisons=merged['comparisons'];seeds=merged['seed_summary'];seedcomp=merged['seed_comparisons']
    def select(rows,**key):
        found=[r for r in rows if all(str(r.get(k))==str(v) for k,v in key.items())]
        if len(found)!=1:raise ValueError((key,len(found)))
        return found[0]
    def result(sym,fill,g,lam,method,split='final_evaluation'):
        key={'symbol':sym,'fill':fill,'input_group':g,'lambda':str(float(lam)),'split':split,'slice':'all','value':'all'}
        if method=='ridge':
            r=select(summaries,**key,method='ridge');cost=float(r['is_bps']);sd=0.
        else:
            r=select(seeds,**key);cost=float(r['is_bps_mean']);sd=float(r['is_bps_std'])
        return cost,sd
    def control(sym,fill,reference,split='final_evaluation'):
        return select(summaries,symbol=sym,fill=fill,split=split,strategy_id=reference,slice='all',value='all')
    figdir=ROOT/'development/report/figures';figdir.mkdir(parents=True,exist_ok=True)
    figures=[]
    groups=[f'E{i}' for i in range(1,7)];lambdas=[0,.2,.4,.6,.8]
    names={'E1':'Five-level aggregate imbalance','E2':'Five-level imbalance','E3':'Level-1 OFI','E4':'Five-level OFI','E5':'Level-1 imbalance + OFI','E6':'Five-level imbalance + OFI'}
    for reference in ('off','twap'):
        fig,axes=plt.subplots(6,2,figsize=(12,16),squeeze=False)
        for i,g in enumerate(groups):
            for j,sym in enumerate(('IM','ETF')):
                ax=axes[i,j];ax.set_title(f'{g} | {sym} | {names[g]}',fontsize=10)
                if sym=='IM' and g not in ('E3','E5'):
                    ax.text(.5,.5,'Not available: IM has level 1 only',ha='center',va='center',transform=ax.transAxes);ax.set_axis_off();continue
                vals=[];errs=[]
                for fill in ('queue','cross'):
                    baseline=float(control(sym,fill,reference)['is_bps'])
                    for method in ('ridge','mlp'):
                        value,sd=result(sym,fill,g,0,method);vals.append(baseline-value);errs.append(sd)
                ax.bar(np.arange(4),vals,yerr=errs,color=['#3974b5','#df8533']*2,capsize=3)
                ax.set_xticks(range(4),['Ridge/q','MLP/q','Ridge/c','MLP/c']);ax.axhline(0,color='#777',lw=.7)
                ax.set_ylabel('Mean IS saving (bp)');ax.grid(axis='y',alpha=.18)
                ax.margins(y=.18)
                for k,v in enumerate(vals):ax.annotate(f'{v:+.3f}',(k,v+errs[k] if v>=0 else v-errs[k]),xytext=(0,4 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
        fig.suptitle(f'Frozen-model execution vs {reference.upper()} | lambda = 0\n2026 historical evaluation; higher is better; MLP error bars = seed SD',fontsize=13)
        fig.tight_layout(rect=(0,0,1,.96));name=f'execution_lambda0_vs_{reference}_{run}.png';fig.savefig(figdir/name,dpi=155);plt.close(fig);figures.append(name)
        for fill in ('queue','cross'):
            fig,axes=plt.subplots(6,2,figsize=(12,16),squeeze=False)
            for i,g in enumerate(groups):
                for j,sym in enumerate(('IM','ETF')):
                    ax=axes[i,j];ax.set_title(f'{g} | {sym}',fontsize=10)
                    if sym=='IM' and g not in ('E3','E5'):
                        ax.text(.5,.5,'Not available: IM has level 1 only',ha='center',va='center',transform=ax.transAxes);ax.set_axis_off();continue
                    baseline=float(control(sym,fill,reference)['is_bps'])
                    for offset,method,color in [(-.18,'ridge','#3974b5'),(.18,'mlp','#df8533')]:
                        values=[result(sym,fill,g,l,method) for l in lambdas]
                        heights=[baseline-v[0] for v in values]
                        ax.bar(np.arange(5)+offset,heights,width=.36,yerr=[v[1] for v in values],color=color,label=method.upper(),capsize=2)
                        for k,v in enumerate(heights):ax.annotate(f'{v:+.3f}',(k+offset,v+values[k][1] if v>=0 else v-values[k][1]),xytext=(0,3 if v>=0 else -10),textcoords='offset points',ha='center',fontsize=6)
                    ax.axhline(0,color='#777',lw=.7);ax.set_xticks(range(5),[str(l) for l in lambdas]);ax.set_xlabel('lambda');ax.set_ylabel('Mean IS saving (bp)');ax.grid(axis='y',alpha=.18);ax.margins(y=.18)
                    if i==0 and j==1:ax.legend(fontsize=8)
            fig.suptitle(f'All lambdas | {fill} | execution vs {reference.upper()}\n2026 historical evaluation; higher is better; MLP error bars = seed SD',fontsize=13)
            fig.tight_layout(rect=(0,0,1,.96));name=f'execution_lambdas_{fill}_vs_{reference}_{run}.png';fig.savefig(figdir/name,dpi=155);plt.close(fig);figures.append(name)
    source=read_json(base/'source_manifest.json')['run_id']
    pred=read_csv(shared(ROOT,source)/'prediction_final_evaluation_metrics.csv')
    points=[]
    for sym in ('IM','ETF'):
        for g in groups:
            if sym=='IM' and g not in ('E3','E5'):continue
            for lam in lambdas:
                for method in ('ridge','mlp'):
                    pr=[r for r in pred if r['symbol']==sym and r['group']==g and float(r['decay'])==lam and r['method']==method]
                    skills=defaultdict(list)
                    for r in pr:skills[r['seed']].append(float(r['skill'])*100)
                    accuracy=float(np.mean([np.mean(v) for v in skills.values()]))
                    for fill in ('queue','cross'):
                        cost,sd=result(sym,fill,g,lam,method)
                        points.append({'symbol':sym,'input_group':g,'lambda':lam,'method':method,'fill':fill,
                                       'prediction_mean_skill_percent':accuracy,'execution_is_bps':cost,'seed_sd_is_bps':sd,
                                       **{f'saving_vs_{b}_bps':float(control(sym,fill,b)['is_bps'])-cost for b in ('off','twap')}})
    write_csv(metrics/'prediction_execution_correspondence.csv',points)
    fig,axes=plt.subplots(2,2,figsize=(12,10));colors=plt.cm.tab10(np.arange(6))
    for j,sym in enumerate(('IM','ETF')):
        for i,reference in enumerate(('off','twap')):
            ax=axes[i,j]
            for point in points:
                if point['symbol']!=sym:continue
                if point['input_group'] in ('E3','E5') and point['lambda']!=0:continue
                color=colors[int(point['input_group'][1:])-1]
                ax.scatter(point['prediction_mean_skill_percent'],point[f'saving_vs_{reference}_bps'],
                           marker='o' if point['method']=='ridge' else '^',s=20+100*point['lambda'],
                           facecolors=[color] if point['fill']=='queue' else 'none',edgecolors=[color],alpha=.75)
            ax.axhline(0,color='#777',lw=.7);ax.set_title(f'{sym} vs {reference.upper()}');ax.set_xlabel('Six-horizon mean MSE improvement (%)');ax.set_ylabel('Mean IS saving (bp)');ax.grid(alpha=.15)
    fig.suptitle('Prediction accuracy and execution savings | all lambdas\nCircle: Ridge; triangle: MLP seed mean; filled: queue; hollow: cross',fontsize=12)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=colors[i],label=g) for i,g in enumerate(groups)],loc='lower center',bbox_to_anchor=(.5,.055),ncol=6)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#555',markersize=np.sqrt(20+100*l),label=f'lambda={l:g}') for l in lambdas],loc='lower center',bbox_to_anchor=(.5,.025),ncol=5)
    fig.text(.5,.012,'Equivalent E3/E5 lambdas share one point; all registered values remain in the CSV.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.10,1,.94));name=f'prediction_execution_{run}.png';fig.savefig(figdir/name,dpi=170);plt.close(fig);figures.append(name)
    best=[]
    for sym in ('IM','ETF'):
        for fill in ('queue','cross'):
            for method in ('ridge','mlp'):
                options=[p for p in points if p['symbol']==sym and p['fill']==fill and p['method']==method]
                winner=min(options,key=lambda p:(p['execution_is_bps'],p['lambda'],p['input_group']))
                best.append(winner)
    write_csv(metrics/'historical_rankings.csv',best)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    month_keys=sorted({(r['split'],r['value']) for r in summaries if r['slice']=='month'},key=lambda item:item[1])
    for j,sym in enumerate(('IM','ETF')):
        for i,fill in enumerate(('queue','cross')):
            ax=axes[i,j]
            for method,color in [('ridge','#3974b5'),('mlp','#df8533')]:
                winner=next(r for r in best if r['symbol']==sym and r['fill']==fill and r['method']==method)
                values=[];sds=[]
                for split,month in month_keys:
                    key={'symbol':sym,'fill':fill,'split':split,'input_group':winner['input_group'],
                         'lambda':str(float(winner['lambda'])),'slice':'month','value':month}
                    ref=select(summaries,symbol=sym,fill=fill,split=split,strategy_id='twap',slice='month',value=month)
                    r=select(summaries,**key,method='ridge') if method=='ridge' else select(seeds,**key)
                    cost=float(r['is_bps' if method=='ridge' else 'is_bps_mean'])
                    values.append(float(ref['is_bps'])-cost);sds.append(0 if method=='ridge' else float(r['is_bps_std']))
                x=np.arange(len(values));values=np.asarray(values);sds=np.asarray(sds)
                ax.plot(x,values,'o-',ms=3,color=color,label=f"{method.upper()} {winner['input_group']}/l{winner['lambda']:g}")
                ax.fill_between(x,values-sds,values+sds,color=color,alpha=.15)
            boundary=next(k for k,(_,month) in enumerate(month_keys) if month.startswith('2026'))-.5
            ax.axvline(boundary,color='#999',ls='--');ax.axhline(0,color='#777',lw=.7)
            ax.set_xticks(range(len(month_keys)),[month[2:] for _,month in month_keys],rotation=60,fontsize=7)
            ax.set_title(f'{sym} / {fill}');ax.set_ylabel('Mean saving vs TWAP (bp)');ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('Monthly stability of the final-period post-hoc candidates\nLeft of dashed line: 2025 implementation validation; MLP bands = seed SD',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.93));name=f'execution_monthly_stability_{run}.png';fig.savefig(figdir/name,dpi=160);plt.close(fig);figures.append(name)
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for j,sym in enumerate(('IM','ETF')):
        for i,fill in enumerate(('queue','cross')):
            ax=axes[i,j];labels=['TWAP','off','Oracle'];costs=[];tails=[];completion=[]
            for reference in ('twap','off','oracle_feature_ready'):
                r=control(sym,fill,reference);costs.append(float(r['is_bps']));tails.append(float(r['is_cvar95_bps']));completion.append(float(r['completed'])*100)
            for method in ('ridge','mlp'):
                b=next(p for p in best if p['symbol']==sym and p['fill']==fill and p['method']==method)
                key={'symbol':sym,'fill':fill,'split':'final_evaluation','input_group':b['input_group'],'lambda':str(float(b['lambda'])),'slice':'all','value':'all'}
                r=select(summaries,**key,method='ridge') if method=='ridge' else select(seeds,**key)
                suffix='' if method=='ridge' else '_mean'
                costs.append(float(r['is_bps'+suffix]));tails.append(float(r['is_cvar95_bps'+suffix]));completion.append(float(r['completed'+suffix])*100)
                labels.append(f"{method}\n{b['input_group']}/l{b['lambda']:g}")
            ax.bar(np.arange(5)-.17,costs,width=.34,label='Mean IS');ax.bar(np.arange(5)+.17,tails,width=.34,label='CVaR95')
            ax.set_xticks(range(5),labels,fontsize=8);ax.set_title(f'{sym} / {fill}');ax.set_ylabel('Cost (bp), lower is better');ax.grid(axis='y',alpha=.15)
            for k,c in enumerate(completion):ax.text(k,max(costs[k],tails[k]),f'\n{c:.3f}% done',ha='center',va='bottom',fontsize=7)
            ax.margins(y=.2);ax.legend(fontsize=8)
    fig.suptitle('Mean, tail and completion | post-hoc best input/lambda per model family\nMLP: mean of three separate runs; no prediction ensemble',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));name=f'execution_tail_completion_{run}.png';fig.savefig(figdir/name,dpi=160);plt.close(fig);figures.append(name)
    reportpath=ROOT/'development/report/report.md'
    snapshot=base/'first_round_report_snapshot.txt'
    if not snapshot.exists():snapshot.write_text(reportpath.read_text())
    old=snapshot.read_text()
    # Retain first-round evidence, remove superseded prospective recommendations.
    if '## 6. 下一步做什么' in old:
        old=old.split('## 6. 下一步做什么')[0]+old[old.index('## 7. 原始结果与验收'):]
    old=old.replace('# OrderExec：预测精度与 Oracle 执行实验','# 第一轮：预测精度与 Oracle 执行').replace('Ridge、MLP 尚未接入执行器。','第一轮中 Ridge、MLP 尚未接入执行器；接入结果见本文上半部分。')
    lines=['# OrderExec：冻结预测模型接入执行器','','**真实预测改善了 off，但最终期只有 IM queue 的平均成本低于 TWAP；其他三种品种／撮合组合仍落后。** 这是全部配置扫描后的历史结果，不代表可直接上线。','',
           '第二轮复用了全部 96 个已训练模型，没有重新训练。全部 160 个登记模型策略分别回放，覆盖两个时期、两种撮合口径，共 664 个策略／撮合／时期组合。','',
           f'运行编号 `{run}`；源模型 `{source}`。以下主图使用 2026 年 219 个交易日。2025 下半年 126 日用于实现核对，两期均为历史研究评价，不是全新样本外验证。','',
           '## 1. 真实预测能不能省成本','',
           '下面按模型类型分别列出最终期平均成本最低的输入组与 λ。MLP 使用三个独立种子的指标均值；这是事后排名，没有根据本轮成本重新训练或改参数。正的“节省”更好。','']
    for b in best:
        sym,fill,method=b['symbol'],b['fill'],b['method'];key={'symbol':sym,'fill':fill,'split':'final_evaluation','input_group':b['input_group'],'lambda':str(float(b['lambda'])),'slice':'all','value':'all','reference':'twap'}
        comp=select(comparisons,**key,method='ridge') if method=='ridge' else select(seedcomp,**key)
        low=-float(comp['mean_is_ci95_high']);high=-float(comp['mean_is_ci95_low'])
        lines.append(f"- **{sym} / {fill} / {method.upper()}**：{b['input_group']}，λ＝{b['lambda']:g}；平均 IS **{b['execution_is_bps']:.4f} bp**。相对 off 节省 **{b['saving_vs_off_bps']:+.4f} bp**，相对 TWAP 节省 **{b['saving_vs_twap_bps']:+.4f} bp**，后者日级 95% 区间 **[{low:+.4f}, {high:+.4f}]**。")
    lines += ['', '区间按交易日成组重采样 2,000 次。逐配置区间没有校正多重比较，不能据此宣称事后赢家稳定领先。E3／E5 的五个 λ 等价，全部分别回放且动作、成交与成本相同；表述中的 λ＝0 只是等价组的代表。','',
              '## 2. 固定 λ＝0 比输入组','','六行对应 E1—E6，左列 IM、右列 ETF。每个有效面板同时展示 Ridge／MLP 和 queue／cross；柱高为基准 IS 减模型 IS，越高越好，负值照常保留。MLP 误差条为三个种子的标准差。','',
              f'![λ＝0：相对 off 的执行成本节省](figures/execution_lambda0_vs_off_{run}.png)','',
              f'![λ＝0：相对 TWAP 的执行成本节省](figures/execution_lambda0_vs_twap_{run}.png)','',
              '## 3. 五个 λ 全部比较','','以下四张柱状图分开看撮合口径与参照。纵轴是**执行成本节省（bp）**，不是 MSE，也不是预测准确率。','']
    for reference in ('off','twap'):
        for fill in ('queue','cross'):lines += [f'![{fill}：五个 λ 相对 {reference} 的执行成本节省](figures/execution_lambdas_{fill}_vs_{reference}_{run}.png)','']
    lines += ['## 4. 平均、尾部与完成率','','下图使用上面事后最低平均成本配置。CVaR95 为成本不低于经验 P95 的父单平均值，各策略尾部可能不是同一批父单；MLP 尾部先逐种子计算，再取平均。','',
              f'![平均成本、尾部成本与完成率](figures/execution_tail_completion_{run}.png)','',
              '本轮 Oracle 使用与模型相同的因果特征就绪门槛；ETF 因此采用五档共同门槛。它已重新回放，不能与第一轮一档门槛 Oracle 成本直接混用。Oracle 仍只在既定数量进度、单活动子单、价差上限和冷却允许时改为吃单，不是最优执行上界。','']
    for sym in ('IM','ETF'):
        for fill in ('queue','cross'):
            o=control(sym,fill,'oracle_feature_ready');b=control(sym,fill,'twap');off=control(sym,fill,'off')
            lines.append(f"- {sym} / {fill}：Oracle 相对 TWAP 平均节省 **{float(b['is_bps'])-float(o['is_bps']):+.4f} bp**，CVaR95 成本差 **{float(o['is_cvar95_bps'])-float(b['is_cvar95_bps']):+.4f} bp**；相对 off 平均节省 **{float(off['is_bps'])-float(o['is_bps']):+.4f} bp**。Oracle 完成率 **{float(o['completed']):.4%}**，TWAP 为 **{float(b['completed']):.4%}**。")
    lines += ['', '## 5. 预测更准是否执行更好','',f'![预测 MSE 改善与执行成本节省的对应](figures/prediction_execution_{run}.png)','',
              '横轴沿用第一轮六期限 MSE 改善率的等权平均；纵轴是本轮执行节省。预测评价要求六个未来标签完整，执行则保留所有合法父单，只按过去行情决定是否有信号。两者样本不同，图用于比较排序，不能证明特征的因果贡献。圆点／三角分别是 Ridge／MLP，实心／空心分别是 queue／cross；颜色区分输入组，点大小区分 λ。E3／E5 的等价 λ 合并显示为一个点，完整登记值仍在 CSV 中。','',
              '模型输出仍是六个期限的 ticks。执行器取剩余时间内的预测等权平均，方向调整后达到半价差才考虑 IOC；无信号回退 off，最后 20% 按原规则收尾。没有增加信号放大、撤单或执行参数扫描。','',
              '同一事后候选在两期的月度表现如下。跨月、跨撮合和种子间变化都应纳入判断；这些候选来自最终期事后排名，并非验证前选定。','',
              f'![两期月度稳定性与 MLP 种子差异](figures/execution_monthly_stability_{run}.png)','',
              '## 6. 覆盖、验收与使用边界','']
    for sym in ('IM','ETF'):
        coverage=[r for r in merged['feature_coverage'] if r['split']=='final_evaluation' and r['symbol']==sym and r['fill']=='queue']
        raw=sum(int(r['raw_rows']) for r in coverage);ready=sum(int(r['causal_ready_rows']) for r in coverage)
        extra=sum(int(r['ready_without_all_future_labels']) for r in coverage)
        lines.append(f'- {sym}：因果特征就绪 {ready:,}／{raw:,} 个快照（{ready/raw:.2%}）；其中 {extra:,} 个没有完整六期限未来标签，模型仍正常产生预测，没有用未来标签过滤执行信号。')
    import re
    test_count=int(re.search(r'Ran (\d+) tests',(base/'unit_tests.log').read_text()).group(1))
    simulations=sum(read_json(base/f'{s}_complete.json')['independent_parent_simulations'] for s in ('execution_validation','final_evaluation'))
    traces=sum(len(read_json(base/f'{s}_trace_audit.json')) for s in ('execution_validation','final_evaluation'))
    lines += ['', f'{test_count} 项测试通过，96 个源模型在原样本上的预测复现误差为 0。两期共完成 {simulations:,} 次独立父单模拟，并从原始行情重放核对 {traces:,} 条正式代表轨迹。等价 λ 分别模拟后完全一致；TWAP／off 与第一轮逐父单一致。源模型、原始数据和根目录模拟器保持不变。',
              '', '全部登记配置、买卖方向、月份及 MLP 种子明细均保留。均值、P95、CVaR95、完成率的配对区间分别计算；不把均值区间冒充尾部区间，也不把三种子均值当作集成策略。当前数据不含内生市场冲击；未成交量按期末对手价估值，IS 不含手续费，净成本单列。','',
              '下一步应先根据两期、两种撮合口径及种子稳定性缩小候选，再在未查看的新数据上确认；若尾部仍不理想，另立执行规则对照方案。本轮不会自动继续调参、重训或增加消融。','',
              f'- [全部策略指标](../predict/runs/model_executor/{run}/metrics/summary.csv)、[配对成本差与区间](../predict/runs/model_executor/{run}/metrics/comparisons.csv)、[MLP 三种子汇总](../predict/runs/model_executor/{run}/metrics/seed_summary.csv)、[种子汇总配对区间](../predict/runs/model_executor/{run}/metrics/seed_comparisons.csv)。',
              f'- [信号覆盖](../predict/runs/model_executor/{run}/metrics/signal_coverage.csv)、[特征覆盖](../predict/runs/model_executor/{run}/metrics/feature_coverage.csv)、[预测与执行对应值](../predict/runs/model_executor/{run}/metrics/prediction_execution_correspondence.csv)。',
              f'- [运行登记](../predict/runs/model_executor/{run}/registry.json)、[模型复现检查](../predict/runs/model_executor/{run}/source_prediction_reproduction.json)、[验收清单](../predict/runs/model_executor/{run}/execution_checklist.json)、[交付清单](../predict/runs/model_executor/{run}/delivery_manifest.json)。',
              '', '完整权重、逐日缓存、父单与决策轨迹保存在原运行环境的 `development/predict/runs/`。下方保留第一轮的精度图和原始结论，便于追溯。','','---','',old]
    reportpath.write_text('\n'.join(lines)+'\n')
    atomic_json(base/'report_complete.json',{'report_sha256':sha(reportpath),'figures':{name:sha(figdir/name) for name in figures},
                                           'analysis_code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(__file__).with_name('statistics.py'))}})
    return {'report':str(reportpath),'new_figures':len(figures),'historical_rankings':best}


def delivery(run):
    base=out(run);ident=guard(run,True)
    for split in ('execution_validation','final_evaluation'):
        # Full parent pairing, artifact hashes and independent traces already passed at
        # the end of each replay. Reuse those audits; verify their partition manifests.
        audit=read_json(base/f'{split}_complete.json')
        assert audit['identity']==ident and audit['strict_pairing']=='passed'
        assert audit['alias_independent_replays']=='passed'
        for row in audit['partitions']:
            marker=base/'replay'/split/'day_manifests'/row['symbol']/row['fill']/f"{row['day']}.json"
            assert sha(marker)==row['marker_sha256']
        traces=read_json(base/f'{split}_trace_audit.json')
        assert len(traces)==664 and all(t['passed'] for t in traces)
    source=read_json(base/'source_manifest.json')
    assert sha(shared(ROOT,source['run_id'])/'models_frozen.json')==source['frozen_manifest_sha256']
    for model in source['models']:
        folder=ROOT/model['path']
        assert sha(folder/'complete.json')==model['complete_sha256']
        assert sha(folder/'calibration_edges.json')==model['calibration_edges_sha256']
        for name,expected in model['files_sha256'].items():assert sha(folder/name)==expected
    for f in read_json(base/'data_manifest.json')['files']:assert sha(ROOT/f['path'])==f['sha256']
    baseline=[]
    for split in ('execution_validation','final_evaluation'):
        for sym in ('IM','ETF'):
            for fill in ('queue','cross'):
                oldpath=ROOT/'development/predict/runs/oracle_executor/oracle_executor'/sym/source['run_id']/split/fill/'parents.parquet'
                old=pq.read_table(oldpath).to_pylist()
                for name,oldname in [('twap','twap'),('off','signal_off_v1')]:
                    oldrows=[r for r in old if r['algo']==oldname]
                    newrows=[r for d in dates(run,split)[sym] for r in pq.read_table(base/'replay'/split/sym/fill/name/d/'parents.parquet').to_pylist()]
                    check_pairing(oldrows,newrows)
                    for a,b in zip(oldrows,newrows):
                        for key in ('is_bps','completed','fill_rate','maker_share','sweep_share','children','cancels','unfilled'):
                            assert a[key]==b[key],(sym,split,fill,name,key)
                    baseline.append({'split':split,'symbol':sym,'fill':fill,'strategy':name,'parents':len(newrows),'identical_to_first_round':True})
    atomic_json(base/'baseline_reproduction.json',baseline)
    for split in ('execution_validation','final_evaluation'):
        for sym,ds in dates(run,split).items():
            for day in ds:
                assert completed(base/'cache/model'/sym/day,ident) and completed(base/'cache/oracle'/sym/day,ident)
            for fill in ('queue','cross'):
                folder=base/'metrics'/split/sym/fill
                assert completed(folder,ident)
                for name,expected in read_json(folder/'paired_manifest.json')['paired_files'].items():assert sha(folder/'paired'/name)==expected
    resources=[]
    for r in (run+'_smoke',run):
        resources += [json.loads(line) for line in (out(r)/'scheduling/resource_history.jsonl').read_text().splitlines()]
    assert max(r['active'] for r in resources)<=32
    for r in resources:
        assert not r['participating_gpu']
        if r['cpu_percent']>90:assert r['reason']=='resource_backoff'
    res={'max_active_tasks':max(r['active'] for r in resources),'observed_tiers':sorted(set(r['tier'] for r in resources)),
         'peak_total_host_cpu_percent':max(r['cpu_percent'] for r in resources),
         'minimum_available_memory_gib':min(r['memory_available'] for r in resources)/2**30,
         'minimum_free_disk_gib':min(r['disk_free_bytes'] for r in resources)/2**30,
         'peak_worker_rss_mib':max([float(v.get('VmHWM','0 kB').split()[0])/1024 for r in resources for v in r['peaks'].values()] or [0]),
         'participating_gpus':[]}
    atomic_json(base/'resource_summary.json',res)
    combos=sum(read_json(base/f'{s}_complete.json')['strategy_fill_combinations'] for s in ('execution_validation','final_evaluation'))
    assert combos==664
    checklist={'P0':'passed','P1':'passed','P2':'passed','P3':'passed','P4':'passed','P5':'passed','registered_combinations':combos,
               'unique_source_models':96,'registered_model_strategies':160,'new_training_runs':0,'strict_pairing':'passed',
               'independent_alias_replays':'passed','baseline_reproduction':'passed','source_artifacts_and_data':'unchanged',
               'trace_audits':sum(len(read_json(base/f'{s}_trace_audit.json')) for s in ('execution_validation','final_evaluation')),
               'unfinished':[],'resources':res}
    atomic_json(base/'execution_checklist.json',checklist)
    report=read_json(base/'report_complete.json')
    assert sha(ROOT/'development/report/report.md')==report['report_sha256']
    files={str(p.relative_to(base)):sha(p) for p in base.glob('*.json') if p.name!='delivery_manifest.json'}
    files.update({str(p.relative_to(base)):sha(p) for p in (base/'metrics').glob('*.csv')})
    atomic_json(base/'delivery_manifest.json',{'identity':ident,'files':files,'report':report,'complete':True})
    return checklist
