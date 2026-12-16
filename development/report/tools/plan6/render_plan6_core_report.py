"""Render Section 22 results, all core routes and separate historical evidence."""
import argparse
import json
import os
from pathlib import Path


def read(path):return json.loads(Path(path).read_text())


def label(row):return '/'.join(str(row[k]) for k in ('family','mode','window'))


def verify_export(folder):
    from development.predict.common.plan6_storage import digest
    receipt=read(folder/'complete.json')
    if (not receipt['passed'] or (receipt['core_groups'],receipt['supplemental_groups'],receipt['final_groups'])!=(162,24,14)
            or len(receipt['all_completed_receipts'])!=200 or receipt['not_requested_original_groups']!=4113):
        raise ValueError('Incomplete scoped export')
    for name,spec in receipt['files'].items():
        path=folder/name
        if path.stat().st_size!=spec['bytes'] or digest(path)!=spec['sha256']:raise ValueError('Export file changed: '+name)
    return receipt


def probability_panel(row):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    seconds=[1,2,4,8,16,32] if row['task']['symbol']=='IM' else [3,6,12,24,48,96]
    for h,ax in enumerate(axes.flat):
        for j,bins in enumerate(row['summary']['probability'][h]['reliability_bins']):
            ax.plot(bins['predicted_frequency'],bins['actual_frequency'],'.-',label=('Down','Zero','Up')[j])
        ax.plot([0,1],[0,1],'--',color='grey');ax.set(xlim=(0,1),ylim=(0,1),title=f'{seconds[h]} seconds',
            xlabel='Mean predicted probability',ylabel='Observed frequency');ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle(f"{row['task']['symbol']} / {label(row['task'])} / {row.get('split','development')} / seed {row['task']['seed']}")
    fig.tight_layout(rect=(0,0,1,.95));return fig


def report_text(run,folder,results,selection,acceptance,figures,report):
    from development.report.render_report6 import number,interval,table
    rel=lambda path:os.path.relpath(path,report.parent)
    link=lambda name:f'[{name}]({rel(folder/name)})'
    tests=read(folder/'primary_tests_8.json')['tests']
    positive=sum(t['improvement_S'] is not None and t['improvement_S']>0 for t in tests);significant=sum(t['reject_005'] for t in tests)
    text=['# 第六轮预测研究报告：162 组核心方案','',
        f'运行 `{run.name}`。四个开发入选配置在两段历史复核中形成 8 项主比较：{positive} 项相对 P2 Ridge 的综合误差 S 点估计下降，'
        f'{significant} 项通过预先登记的 Holm 5% 校正。全部 162 组核心结果、24 组补种子结果和 14 组最终训练结果均保留。','',
        'MSE 单位为 ticks²，RMSE/MAE 单位为 ticks，越低越好；改善率为负表示劣于对应基线。'
        '2025/2026 是已知历史的事后复核，不是全新前向测试；预测改善不代表执行收益，也不保证未来不过拟合。','',
        f'逐种子、逐期限 MSE/RMSE/MAE、样本数和两类基线配对区间：{link("horizon_comparisons.csv")}。'
        f'综合 S、差值和改善率：{link("score_comparisons.csv")}。种子标准差与日期置信区间分别报告。','']
    for symbol in ('IM','ETF'):
        for split in ('historical_2025','historical_2026'):
            selected=[r for r in results if r['symbol']==symbol and r['split']==split]
            text += [f'## {symbol} · {split}','']
            rows=[]
            for result in selected:
                test=next(t for t in tests if t['configuration_id']==result['configuration_id'] and t['split']==split)
                for baseline in ('P2_ridge','zero'):
                    b=result['baselines'][baseline];ci=b['family_daily']['intervals']
                    rows.append([label(result),baseline,number(result['seed_metrics']['S']['mean'])+' ± '+number(result['seed_metrics']['S']['sample_std']),
                        number(b['metrics']['S']),interval(ci['delta_S']),interval(ci['S_improvement_percent']),number(test['p_holm']) if baseline=='P2_ridge' else '次级参照'])
            text += [table(['配置','基线','S均值 ± 种子SD','基线S','ΔS [95%区间]','S改善率% [95%区间]','Holm p'],rows),'']
            for item in figures:
                if item.get('symbol')==symbol and item.get('split')==split and item['kind'] in ('mse','mse_improvement_percent'):
                    text += [f"![{symbol} {split} {item['kind']} {item.get('baseline','')}]({rel(Path(item['path']))})",'']
    text += ['## 全部核心配置与开发选择','',
        '选择仅使用截至 2024 年底的三个开发折。每折按时点汇总六期限标准化 MSE，再对三折 S 等权平均；'
        '每品种取两个不同均值配置，精确并列按折间样本标准差、成员复杂度、配置字典序处理。'
        'Ridge 和 T4 不占候选名额；补种子用于稳定性复核，不重新选配置。','',
        table(['品种','配置','折1 S','折2 S','折3 S','三折平均S','折间SD','品种内排名'],
              [[r['symbol'],label(r),*[number(s) for s in r['fold_S']],number(r['mean_S']),number(r['fold_S_sample_std']),r['rank_within_symbol']]
               for r in selection['ranking']]),'',
        f'全部开发逐期限结果及 T4 分位数指标：{link("development_results.json")}；平表：{link("development_results.csv")}。'
        f'原 4,299 身份的当前去向：{link("original_scope_ledger.jsonl")}。其中 186 个为本轮开发身份，4,113 个不在本轮执行范围；历史已产结果未被冒充为本轮成绩。','',
        'ETF 部分神经网络出现极端误差，原结果完整保留。已确认冻结的 IQR 精确零规则会让部分极小正 IQR 特征产生巨大缩放值；'
        '本轮未获准加入 epsilon 或截断。不能将这种数值条件下的失败直接推断为整个模型家族没有预测能力，也不能删除这些结果后宣称稳定。','']
    for item in figures:
        if item['kind']=='core_scores':text += [f"![全部核心均值配置三折S]({rel(Path(item['path']))})",'']
    text += ['## 稳定性、关键期限与允许失败','',
        table(['品种/配置','开发改善折数','历史改善候选','关键期限两期≤1%恶化','两期优于零变化S','全部种子两期优于Ridge'],
              [[a['symbol']+'/'+label(a),str(a['development_improving_folds'])+'/3',a['historical_improvement_candidate'],
                a['key_horizon_guard_both_periods'],a['beats_zero_S_both_periods'],a['all_seeds_improve_S_both_periods']] for a in acceptance]),'',
        '历史改善候选要求精确入选路线至少 2/3 开发折改善，以及两个历史时期均降低 S 且对应 Holm 检验支持。'
        '关键期限另检验 IM 2/4 秒、ETF 6/12 秒的种子平均 MSE，恶化不超过 1%；逐种子结果也保留。'
        '只优于 Ridge 而未优于零变化，不能说优于全部基线。以上判断不会触发追加调参或重新挑选种子。','',
        f'完整判断：{link("acceptance.json")}；月度结果：{link("monthly.json")}；逐日配对：{link("paired_daily.jsonl")}。'
        '日级零预测 S 仅作事后标签变化强度描述，不成为新输入或市场状态分组规则。','',
        '## 特征、参数、样本与解释边界','',
        '全部核心任务使用 P2/A。P2 为 F0/F1/F2/F4：IM 表格 84 维、ETF 表格 124 维；序列网络另使用 IM 61×12、ETF 21×28 历史序列。'
        '本次移除了其他特征包、消融和展平控制，不能从本轮结果量化每个新增特征的独立贡献，也不能把表格/序列差异全部归因于网络结构。'
        '训练方式/窗口比较只覆盖已登记的 LightGBM、CatBoost、普通 MLP 扩展，不外推到未测的高阶交互。','',
        f'完整逐成员参数、逐层网络结构、Dropout、权重衰减分组、优化器、全部训练曲线、实际拟合样本数、输入列、预处理统计和目标尺度：{link("model_parameters.jsonl")}。'
        f'原文件位置、大小、哈希及是否仍留存：{link("artifact_index.json")}。没有用一个 seed 代替完整复现信息。','',
        '神经网络参数另给出 `resolved_neural_design`：逐层设置、Dropout 与实际 optimizer 参数组。'
        '本轮 A 配置普通权重的有效 weight_decay 为 1e-4，bias/LayerNorm 为 0；'
        '原历史记录中的 AdamW defaults.weight_decay=0.01 是被参数组覆盖的默认值，不是实际使用值。'
        '普通 MLP-A 不含 Dropout，明确为 0；其余网络按各层记录展示，不把所有神经网络套成同一个 Dropout。','',
        f'因果可预测覆盖与未来标签有效覆盖分别见 {link("coverage.json")}。训练样本数在逐成员参数中，评价日期与样本身份在开发结果及最终指标中。'
        '未来标签有效性不决定是否生成预测；六标签共同覆盖与逐期限覆盖使用各自统计。','',
        '## 概率、分位数、时延与旧模型','',
        'T3 的 logloss、Brier、混淆矩阵、可靠性分箱和 T4 的 pinball、交叉率、80%覆盖及宽度均保留；'
        'T4 共 12 个开发组单列，不把分位数中位数当条件均值。本轮没有 T4 最终训练。','',
        f'最终全部指标：{link("all_final_summaries.json")}；时延：{link("latency.json")}。'
        '时延分别包含特征生成、缓存特征下的模型路径及两者合计，报告单条/128 条批量、全六期限、设备、线程、warmup 与重复次数。'
        '这是固定查询的热缓存测量，批量耗时不等于在线单条延迟。','',
        f'旧冻结 Ridge/MLP 的共同样本结果：{link("legacy_comparisons.json")}；覆盖：{link("legacy_summaries.json")}。'
        '共同样本参照沿用冻结清单的 8 个模型：IM E5、ETF E6，各一个 Ridge 与三个 MLP 种子，λ=0。'
        '全部 96 个历史模型均受保护，但没有把未登记的旧模型另加入比较。旧模型未重训，原协议、输入、训练目标和样本定义与本轮不同；'
        '2025 上半年曾参与旧模型选择，因此这部分仅为描述性历史比较。','',
        '## 产物、失败记录与交付状态','',
        f'选择锁：{link("selection.lock.json")}；失败及中断账本：{link("failed_and_interrupted_attempts.json")}。'
        '原始行情、旧 96 个冻结模型、原清单及失败证据保护。候选权重按已验证协议释放，训练配置、曲线、预处理和评价充分统计保留；'
        '用户选择需要保存的模型后，应另建复现运行核对原成绩。未保存权重不能被报告成仍可直接加载。','',
        '技术完整性、历史精度改善和未来预测接口上线是不同判断。本报告没有进行执行回测；允许没有可升级模型。'
        '服务器交付审计与本地同步回执另行验证，本报告文字本身不是全部实验完成的证明。','',
        '## 全部图表索引','']
    text += [f"- [{item['kind']} · {item.get('symbol','')} · {item.get('split','')} · {item.get('configuration','')}]({rel(Path(item['path']))})" for item in figures]
    return '\n'.join(text)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','input','report','figures'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();run,folder,report,figure_dir=(p.resolve() for p in (args.run,args.input,args.report,args.figures))
    receipt=verify_export(folder)
    from development.predict.common.plan6_storage import digest,json_new
    from development.report.export_plan6_figures import comparison_figure,quantile_figure,monthly_figure,coverage_figure,latency_figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    if report.exists():raise FileExistsError('Existing report must not be overwritten')
    figure_dir.mkdir(parents=True,exist_ok=False);figures=[]
    def save(fig,kind,**metadata):
        name=f'report6_{kind}_{run.name}_{len(figures):03d}.png';path=figure_dir/name
        fig.savefig(path,dpi=150);plt.close(fig);figures.append({'kind':kind,**metadata,'path':str(path),'sha256':digest(path)})
    results=read(folder/'final_comparisons.json');selection=read(folder/'selection.json');development=read(folder/'development_results.json')
    for symbol in ('IM','ETF'):
        rows=[r for r in selection['ranking'] if r['symbol']==symbol]
        fig,ax=plt.subplots(figsize=(15,7));x=np.arange(len(rows))
        for f in range(3):ax.plot(x,[r['fold_S'][f] for r in rows],'.-',label=f'Fold {f+1}')
        ridge=next(r for r in selection['ridge_references'] if r['symbol']==symbol)
        ax.axhline(ridge['mean_S'],color='black',linestyle='--',label='P2 Ridge: three-fold mean')
        ax.set_xticks(x,[label(r) for r in rows],rotation=65,ha='right');ax.set_yscale('symlog',linthresh=1)
        ax.set_ylabel('Normalized error S (symlog, linear below 1)');ax.set_title(f'{symbol}: all 24 non-Ridge mean configurations, no negative result omitted')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout();save(fig,'core_scores',symbol=symbol)
        for fold in (1,2,3):
            q=[r for r in development if r['task']['symbol']==symbol and r['task']['fold']==fold and r['task']['mode']=='T4']
            save(quantile_figure(q,symbol,f'development_fold{fold}'),'quantile',symbol=symbol,split=f'development_fold{fold}')
        for split in ('historical_2025','historical_2026'):
            rows=[r for r in results if r['symbol']==symbol and r['split']==split]
            display=[{**r,'family':label(r)} for r in rows]
            for field,baseline in [('mse',None),('rmse',None),('mae',None),('pearson_ic',None),
                                   ('mse_improvement_percent','P2_ridge'),('mse_improvement_percent','zero')]:
                fig=comparison_figure(display,field,baseline)
                fig.suptitle(f'{symbol} / {split}: both development-selected configurations; historical review')
                save(fig,field,symbol=symbol,split=split,baseline=baseline)
            coverage=next(r for r in read(folder/'coverage.json') if r['symbol']==symbol and r['split']==split)
            save(coverage_figure(coverage),'coverage',symbol=symbol,split=split)
            monthly=read(folder/'monthly.json');reference=[r for r in monthly if r['symbol']==symbol and r['split']==split and r['purpose']=='reference']
            for result in rows:
                chosen=[r for r in monthly if r['symbol']==symbol and r['split']==split and label(r)==label(result) and r['purpose']=='mean']
                save(monthly_figure([{**r,'family':label(r)} for r in chosen],reference),'monthly',symbol=symbol,split=split,configuration=label(result))
        timings=[{**r,'task':{**r['task'],'family':label(r['task'])}} for r in read(folder/'latency.json') if r['task']['symbol']==symbol]
        save(latency_figure(timings,symbol,'all selected configurations and Ridge'),'latency',symbol=symbol)
    for row in development+read(folder/'all_final_summaries.json'):
        if 'probability' in row['summary']:
            row={**row,'split':row.get('split',f"development_fold{row['task']['fold']}")}
            save(probability_panel(row),'probability',symbol=row['task']['symbol'],split=row['split'],configuration=label(row['task']))
    report.parent.mkdir(parents=True,exist_ok=True)
    with report.open('x') as stream:stream.write(report_text(run,folder,results,selection,read(folder/'acceptance.json'),figures,report))
    json_new(figure_dir/'complete.json',{'passed':True,'figures':figures,'report_path':str(report),'report_sha256':digest(report),
        'export_complete_sha256':digest(folder/'complete.json'),'renderer_sha256':digest(__file__),
        'scope':'core162','all_experiments_complete':False})
    print(json.dumps({'report':str(report),'figures':len(figures),'delivery_audit_pending':True}),flush=True)


if __name__=='__main__':main()
