"""Render the immutable stage export; descriptive development results only."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(rows):
    lines = ['| 配置 | S | 跨折SD | 对Ridge改善% | 对零改善% | 优于Ridge折数 |',
             '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['family']} / {r['mode']} / {r['window']} | {r['S']:.7g} | {r['fold_sample_sd_S']:.5g} | "
                     f"{r['S_improvement_vs_ridge_pct']:.6g} | {r['S_improvement_vs_zero_pct']:.6g} | {r['folds_better_than_ridge']}/{r['fold_count']} |")
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    args = p.parse_args()
    out = args.directory.resolve(); source = out/'results'
    manifest = read(source/'export_complete.json')
    for name, item in manifest['files'].items():
        assert sha(source/name) == item['sha256'] and (source/name).stat().st_size == item['bytes']
    snapshot = read(source/'snapshot.json')
    scores = read(source/'fold_scores.json')
    complete = read(source/'complete_three_fold.json')
    common = read(source/'common_fold_1_2.json')
    horizons = read(source/'horizon_errors.json')
    raw = read(source/'raw_results.json')
    quantiles = read(source/'quantile_results.json')
    memory = read(source/'memory_audit.json')
    coverage = read(source/'coverage.json')
    figures = out/'figures'; figures.mkdir(exist_ok=False)
    lines = ['# Plan6 已完成结果阶段交付', '',
        f"固定快照：**{snapshot['completed']}/162 组核心任务已验证**（UTC {snapshot['captured_utc']}）。包含全部 11 家族及 P2 Ridge 的已完成结果。",
        '', '本次按用户要求立即交付，不等待剩余随机森林。补充 24 组种子、最终 14 组训练和 2025/2026 历史复核均未纳入本报告；不是完整研究验收，也未据此正式冻结候选。后台计算和原后续队列保留。', '',
        '缺失任务：'+ '; '.join(f"{t['symbol']} {t['family']} fold{t['fold']} {t['mode']}/{t['window']}，`{t['task_id']}`" for t in snapshot['missing'])+'.', '',
        '## 先看结果', '']
    for symbol in ('IM', 'ETF'):
        candidates = [r for r in complete if r['symbol'] == symbol and r['family'] != 'ridge']
        best = candidates[0]
        lines.append(f"- **{symbol}**：已完成三折配置中最低 S 为 **{best['family']} / {best['mode']} / {best['window']}**，S={best['S']:.7g}，相对 P2 Ridge 改善 **{best['S_improvement_vs_ridge_pct']:.4f}%**、相对零预测改善 **{best['S_improvement_vs_zero_pct']:.4f}%**；{best['folds_better_than_ridge']}/3 折优于 Ridge。这里只是开发结果排序，不代表已通过种子稳定性或独立历史复核。")
    lines += ['', 'S 为六期限 `MSE / evaluation_scale²` 的等权均值，尺度来自冻结训练协议；越低越好。跨折表对三个折的 S 等权平均，再计算相对该表基线平均 S 的改善率。跨折 SD 是三个时间折的样本标准差，**不是种子标准差或置信区间**。MSE 单位 ticks²，RMSE/MAE 单位 ticks。', '',
        '未对开发期多配置排名宣称统计显著性；没有把开发挑选结果当作未见数据验证，也不能据此保证没有过拟合。预登记的最终八项 Holm 检验尚未交付。', '',
        '## 完整三折比较', '',
        '全部完成的均值配置都在下表，负结果和极端值没有裁剪。ETF Random Forest 只有两折，排除在三折表之外；T4 分位数单列。', '']
    for symbol in ('IM', 'ETF'):
        rows = [r for r in complete if r['symbol'] == symbol]
        lines += [f'### {symbol}', '', table(rows), '']
        fig, ax = plt.subplots(figsize=(11, max(7, len(rows)*.3)))
        for y, r in enumerate(rows):
            values = [s['S'] for s in scores if all(s[k] == r[k] for k in ('symbol', 'family', 'mode', 'window'))]
            ax.scatter(values, [y]*len(values), color='#7186a6', s=16, alpha=.65)
            ax.scatter([r['S']], [y], color='#0c7469', marker='D', s=25)
        ax.set_yticks(range(len(rows)), [f"{r['family']} {r['mode']} {r['window']}" for r in rows])
        ax.set_xscale('log'); ax.invert_yaxis()
        ax.axvline(rows[0]['zero_S'], color='#cc7b2e', linestyle='--', label='Zero: mean fold S')
        ax.axvline(rows[0]['ridge_S'], color='#9158ad', linestyle=':', label='Ridge: mean fold S')
        ax.set_xlabel('S (log scale, lower is better); dots: folds, diamonds: mean')
        ax.set_title(f'{symbol}: all complete 3-fold mean configurations, seed 0')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.09), ncol=2); ax.grid(axis='x', alpha=.2)
        fig.tight_layout(); fig.savefig(figures/f'{symbol}_all_scores.png', dpi=160); plt.close(fig)
        lines += [f'![{symbol} 全部三折配置](figures/{symbol}_all_scores.png)', '']
    lines += ['## 随机森林的同覆盖比较', '', '以下统一使用第一、二折，所有均值配置都按同一覆盖范围计算；不能用这里的 S 与上方三折 S 直接排名。完整表：[共同两折 CSV](results/common_fold_1_2.csv)。', '', table([r for r in common if r['symbol'] == 'ETF']), '',
        '## 每个期限的误差', '',
        '[逐折逐期限 MSE/RMSE/MAE、样本量、IC、对两个基线的差值和改善率](results/horizon_errors.csv)；[逐折 S](results/fold_scores.csv)。CSV 保留原始精度，不因报告小数位而改变排序。', '',
        '以下仅用各品种完整三折表中最低 S 配置作阅读示例，三折分别展示；全部配置见 CSV。', '']
    for symbol in ('IM', 'ETF'):
        best = next(r for r in complete if r['symbol'] == symbol and r['family'] != 'ridge')
        selected = [r for r in horizons if all(r[k] == best[k] for k in ('symbol', 'family', 'mode', 'window'))]
        lines += [f"### {symbol} {best['family']}/{best['mode']}/{best['window']}", '',
            '| 折/期限秒 | 模型 MSE | Ridge MSE | 零 MSE | 模型 RMSE | Ridge RMSE | 零 RMSE | 模型 MAE | Ridge MAE | 零 MAE |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in selected:
            lines.append('| '+f"{r['fold']}/{r['horizon_seconds']}"+' | '+' | '.join(f"{r[n+'_'+m]:.7g}" for m in ('mse','rmse','mae') for n in ('model','ridge','zero'))+' |')
        lines.append('')
    lines += ['## T4 分位数与 T3 方向概率', '',
        'T4 不参与均值排名。以下为原始 pinball 的统一尺度分数与重排后 80% 区间覆盖率/宽度；覆盖率和宽度是六期限的等权摘要，完整六期限数组及重排后 pinball 在 [分位数结果](results/quantile_results.json)。覆盖率接近 80% 本身不能替代区间宽度和损失评价。', '',
        '| 品种/模型/折 | 标准化原始 pinball | 标准化重排 pinball | 平均覆盖率 | 平均宽度ticks | 平均交叉率 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in quantiles:
        lines.append(f"| {r['symbol']}/{r['family']}/{r['fold']} | {r['normalized_raw_pinball']:.7g} | {r['normalized_ordered_pinball']:.7g} | {np.mean(r['coverage_80']):.5g} | {np.mean(r['mean_width_ticks']):.7g} | {np.mean(r['crossing_rate']):.5g} |")
    lines += ['', 'T3 重构均值已进入均值表；各期限 logloss、Brier、混淆矩阵和可靠性分箱保留于 [全部原始结果](results/raw_results.json) 的 `summary.probability`，未用事后方向阈值重算。', '',
        '## 异常、负结果与解释范围', '',
        'ETF 部分神经网络出现极端误差。冻结的预处理只保护精确等于零的 IQR；极小正 IQR 仍会放大输入，现有预处理审计发现这类尺度问题。本次未擅自加 epsilon 或截断，也没有删掉异常日期/折或用其他种子替换成绩。表中极端值是真实保存结果，不能据此推断整个神经网络家族没有预测能力。需要单独登记数值稳定性修正实验才能判断修正后的效果。', '',
        '序列模型额外接收历史序列，输入信息量与纯表格模型不完全相同；当前缩减方案未做展平控制，不能把差异全部归因于模型结构。当前只有 P2，不能声称证明某个新增特征的独立增量。', '',
        '所有任务 seed=0，未完成多种子稳定性判断。三折的改善方向比单折更有参考价值，但同一开发集多次模型比较仍存在选择偏差。2025/2026 原本也是已知历史的事后复核，不应称为真实前瞻实盘。', '',
        '[失败与中断尝试记录](results/failed_and_interrupted_attempts.json) 与原结果一并保留；工程失败和模型误差大是不同状态。', '',
        '## 输入、训练方式和全部参数', '',
        '本次固定 P2=F0+F1+F2+F4：IM 84 维、ETF 124 维。F0 为盘口价差/挂量/失衡/OFI；F1 为历史价格变化、路径波动、路径效率、归一化 OFI、失衡变化、报价更新频率；F2 为成交量额、VWAP 偏离、成交量/盘口深度、缺失标记；F4 为盘中周期与行情间隔。没有加入 F3/F5、绝对日期、未来信息或额外数据源。', '',
        'TCN/GRU/LSTM/Transformer 另收 IM 61×12、ETF 21×28 因果历史序列，编码后拼接当前 P2。完整列顺序、实际变换器参数见下方参数文件；公式见 [计划快照第4—5节](results/plan6_at_delivery.md)。', '',
        'T1：六期限独立，逐期限有效标签；T0-I：六标签完整样本、独立模型；T0-J：完整样本共享六输出；T2：缺失标签多任务；T3：方向概率与条件幅度重构均值；T4：0.1/0.5/0.9 分位数。W0：全部允许历史等权；W1：最近126交易日；W3：全部历史、半衰期63交易日。具体适用配置与参数固定在计划第22节。', '',
        '[参数阅读版](parameters.md) 按配置展示实际结构、Dropout、有效优化器组与输入列；[完整成员参数 JSONL](results/model_parameters.jsonl) 含每折、每期限、inner_fit/outer_refit 的完整训练曲线、最佳轮数、采样/目标尺度、预处理数组和来源哈希，没有省略 history。', '',
        '普通 MLP-A 没有 Dropout，等效概率为0。AdamW 保存的 defaults.weight_decay=0.01 不是实际分组值；A 配置实际 weights=1e-4，bias/LayerNorm=0，以导出的 `effective_optimizer_parameter_groups` 为准。其他层及 Dropout 必须查看对应模型，不能将 MLP 设置套给所有网络。', '',
        '## 覆盖、资源与可复核性', '',
        f"{manifest['verified_tasks']} 组、{manifest['model_members']} 个训练成员已核验；逐日指标重算与原汇总一致，比较样本日期、键、有效计数及零预测统计逐项配对一致。日期/计数见 [覆盖记录](results/coverage.json)。", '',
        f"内存模式核验 {memory['prediction_days']:,} 个模型日：没有保存逐点预测数组；未落盘原始输出合计 {memory['raw_output_bytes_not_persisted']/2**30:.3f} GiB，统计文件 {memory['statistics_logical_bytes']/2**20:.2f} MiB，最大单日原始输出 {memory['maximum_one_day_raw_output_bytes']/2**20:.3f} MiB。这不是训练 RAM/显存峰值上界。此前实际24并发观测工作进程 RSS 峰值约70.05 GiB；/data1 最低可用10 GiB约束继续执行。", '',
        '已完成开发权重按授权保留协议释放的成员，仅保证评价证据完整，不能声称权重仍可加载。每成员记录导出时的留存状态；后台仍可继续合法释放，后续状态以服务器清理账本为准。配置、曲线、预处理、指纹及日级结果保留，用户选定后固定配置复现并核对成绩再保存权重。', '',
        '[固定快照](results/snapshot.json)、[来源与环境](results/provenance.json)、[内存审计](results/memory_audit.json)、[导出审计](results/export_complete.json)。原始行情及96个旧模型已重新进行字节哈希核验。旧模型的历史比较不在本次阶段成绩中，不能将缺失项当成已通过。', '']
    (out/'report6_stage.md').write_text('\n'.join(lines))
    param_lines = ['# 实际参数阅读版', '', '每个配置展示第一折 inner_fit 的第一个成员；其余期限/折/重拟合的完整记录都在 [model_parameters.jsonl](results/model_parameters.jsonl)，这里不把代表成员冒称所有成员相同。所有曲线完整保存在 JSONL。', '']
    seen = set()
    for line in (source/'model_parameters.jsonl').open():
        row = json.loads(line); t = row['task']; key = tuple(t[k] for k in ('symbol','family','mode','window'))
        if key in seen or t['fold'] != 1 or row['stage'] != 'inner_fit': continue
        seen.add(key)
        history = row['parameters_and_full_training_curves']
        def no_history(v):
            if isinstance(v, dict): return {k:no_history(x) for k,x in v.items() if k != 'history'}
            if isinstance(v, list): return [no_history(x) for x in v]
            return v
        detail = {'task': t, 'member': row['member'], 'model_contract':row['model_contract'],
                  'selection':row['selection'], 'actual_parameters':no_history(history),
                  'preprocessing_and_input_columns':row['preprocessing_and_input_columns']}
        if 'resolved_neural_design' in row:
            detail['resolved_neural_design'] = {k:v for k,v in row['resolved_neural_design'].items()
                if k != 'functional_operations_and_inheritance_sources'}
        param_lines += ['## '+' / '.join(key), '', '```json', json.dumps(detail, ensure_ascii=False, indent=2), '```', '']
    (out/'parameters.md').write_text('\n'.join(param_lines))
    receipt = {'passed':True, 'export_sha256':sha(source/'export_complete.json'),
        'renderer_sha256':sha(Path(__file__)), 'complete_three_fold_configurations':len(complete),
        'common_two_fold_configurations':len(common), 'horizon_rows':len(horizons),
        'quantile_groups':len(quantiles), 'all_experiments_complete':False,
        'files':{str(p.relative_to(out)):{'sha256':sha(p),'bytes':p.stat().st_size}
                 for p in [out/'report6_stage.md',out/'parameters.md',*figures.iterdir()]}}
    (out/'render_complete.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
