"""Report4-style interpretation of the verified 161-task development snapshot."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT/'development/report'
SOURCE = FOLDER/'stage6_delivery_01/results'
OUT = FOLDER/'stage6_readable_01'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    manifest = read(SOURCE/'export_complete.json')
    for name, spec in manifest['files'].items():
        assert sha(SOURCE/name) == spec['sha256'], name
    assert manifest['verified_tasks'] == 161
    scores = read(SOURCE/'complete_three_fold.json')
    folds = read(SOURCE/'fold_scores.json')
    horizons = read(SOURCE/'horizon_errors.json')
    def one(symbol, family, mode='T1', window='W0'):
        rows = [r for r in scores if (r['symbol'],r['family'],r['mode'],r['window']) == (symbol,family,mode,window)]
        assert len(rows) == 1
        return rows[0]
    winners = [('IM','transformer','T1'), ('ETF','lightgbm','T3')]
    for symbol, family, mode in winners:
        assert min((r for r in scores if r['symbol']==symbol), key=lambda r:r['S']) == one(symbol,family,mode)
    OUT.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    derived = []
    for symbol, family, mode in winners:
        rows = [r for r in horizons if (r['symbol'],r['family'],r['mode'],r['window']) == (symbol,family,mode,'W0')]
        for h in sorted({r['horizon_seconds'] for r in rows}):
            selected = [r for r in rows if r['horizon_seconds']==h]
            assert sorted(r['fold'] for r in selected) == [1,2,3]
            row = {'symbol':symbol,'family':family,'mode':mode,'horizon_seconds':h}
            for metric in ('mse','rmse','mae'):
                for baseline in ('model','ridge','zero'):
                    key = baseline+'_'+metric
                    row[key] = float(np.mean([r[key] for r in selected]))
            for baseline in ('ridge','zero'):
                row['mse_improvement_vs_'+baseline+'_pct'] = 100*(1-row['model_mse']/row[baseline+'_mse'])
            derived.append(row)
    write_csv(OUT/'candidate_horizons.csv', derived)
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for ax, (symbol,family,mode) in zip(axes,winners):
        rows = [r for r in derived if r['symbol']==symbol]; x=np.arange(6)
        for offset, baseline, color in [(-.19,'ridge','#3974b5'),(.19,'zero','#df8533')]:
            vals = [r['mse_improvement_vs_'+baseline+'_pct'] for r in rows]
            ax.bar(x+offset,vals,.36,color=color,label='vs P2 Ridge' if baseline=='ridge' else 'vs zero')
            for xx,v in zip(x+offset,vals):
                ax.annotate(f'{v:.2f}',(xx,v),xytext=(0,4 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
        ax.axhline(0,color='#555',linewidth=.8)
        ax.set_xticks(x,[r['horizon_seconds'] for r in rows]); ax.set_xlabel('Forecast horizon (seconds)')
        ax.set_title(f'{symbol}: {family.title()} / {mode}'); ax.set_ylim(-2,22); ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('MSE reduction (%)'); axes[1].legend(loc='upper right')
    fig.tight_layout();fig.savefig(OUT/'horizon_improvement.png',dpi=170);plt.close(fig)
    fold_rows=[]; fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
    configurations = [('IM',[('transformer','T1'),('gru','T1')]),('ETF',[('lightgbm','T3'),('lightgbm','T1')])]
    for ax,(symbol,configs) in zip(axes,configurations):
        for (family,mode),color,marker in zip(configs,['#3974b5','#df8533'],['o','s']):
            rows=sorted([r for r in folds if (r['symbol'],r['family'],r['mode'],r['window'])==(symbol,family,mode,'W0')],key=lambda r:r['fold'])
            assert [r['fold'] for r in rows]==[1,2,3]
            fold_rows.extend(rows)
            ax.plot([1,2,3],[r['S_improvement_vs_ridge_pct'] for r in rows],marker=marker,color=color,label=f'{family.title()} / {mode}')
        ax.axhline(0,color='#555',linewidth=.8);ax.set_xticks([1,2,3],['2023 H2','2024 H1','2024 H2'])
        ax.set_title(symbol);ax.set_ylim(0,2.2);ax.legend();ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('S reduction vs P2 Ridge (%)')
    fig.tight_layout();fig.savefig(OUT/'fold_improvement.png',dpi=170);plt.close(fig)
    write_csv(OUT/'candidate_folds.csv',fold_rows)
    im,etf=one('IM','transformer'),one('ETF','lightgbm','T3')
    text=f'''# OrderExec：换模型与训练方式，预测究竟改善了多少？

**IM 的 Transformer／GRU 略优，ETF 的 LightGBM 更值得优先保留；提升主要集中在短期限。** 相对同输入的新 Ridge，当前最佳配置的综合预测误差分别降低 **{im['S_improvement_vs_ridge_pct']:.2f}%** 和 **{etf['S_improvement_vs_ridge_pct']:.2f}%**，三个时间折均有改善。但还没有完成多种子与后续历史复核，不能把它们认定为已验证稳定的最终模型。

| 品种 | 当前开发期最优配置 | 综合误差 S ↓ | 比新 Ridge 降低 | 比零预测降低 | 优于 Ridge 的时间折 |
|---|---|---:|---:|---:|---:|
| IM | Transformer，逐期限回归，全历史等权 | {im['S']:.6f} | {im['S_improvement_vs_ridge_pct']:.2f}% | {im['S_improvement_vs_zero_pct']:.2f}% | 3/3 |
| ETF | LightGBM，方向概率＋条件幅度，全历史等权 | {etf['S']:.6f} | {etf['S_improvement_vs_ridge_pct']:.2f}% | {etf['S_improvement_vs_zero_pct']:.2f}% | 3/3 |

## 1. 这次验证什么

本轮只开发预测模块：比较 **5 类树模型、6 类神经网络及序列模型**，并对部分家族比较不同训练目标、历史窗口与时间权重。这里衡量未来价格变化预测的误差，尚未检验它能否降低执行成本。

全部配置使用 P2：盘口价差、挂量、失衡与 OFI，加上价格路径、成交和时间状态；IM 为 **84 维**，ETF 为 **124 维**。四类序列网络额外接收过去60秒的路径：IM 为61×12，ETF为21×28。没有新增数据源；本次未完成特征消融，不能断言某一组新增特征单独带来了多少收益。

三个按时间分开的开发评价窗口为 **2023年下半年、2024年上半年、2024年下半年**，均为 seed=0。新 P2 Ridge 与各模型使用相同评价样本；零预测表示始终预测价格不变。主要比较六期限的标准化 MSE 均值 **S，越低越好**；RMSE／MAE辅助判断，不能把误差改善率叫作“预测准确率”。跨折 S 等权平均，表中改善率用平均 S 计算。

本报告采用已核验的 **161/162 组**固定结果。按你的要求，交付不等待 ETF 随机森林第三折；它只有两折结果，不参加完整三折排名。补种子24组、最终训练14组及2025/2026历史复核均不在本次结论内。

## 2. IM：序列模型领先，但优势不大，主要在短期限

**Transformer 排名第一，GRU 几乎持平。** 相对新 Ridge，二者的 S 分别降低 **1.42%** 和 **1.40%**；Transformer 相对 GRU 的额外改善仅 **0.0205%**，目前没有证据认定这一微小差距稳定存在。共享六期限的 MLP 多任务模型也接近，较 Ridge 改善 **1.38%**。

Transformer 在三个折相对 Ridge 分别改善 **1.06%、1.33%、1.64%**，方向一致。不过，优势随预测期限变长而缩小：按三折等权平均 MSE，**1秒降低5.67%，2秒降低2.46%；16秒仅降低0.11%，32秒反而增加0.11%**。32秒在三个折均略差于 Ridge。因此，“综合分数最好”并不意味着每个期限都最好。

下面同时展示 IM 与 ETF，方便看清改善集中在哪里。

![最佳开发配置在各期限的误差改善](stage6_readable_01/horizon_improvement.png)

柱高为 `1 − 模型三折平均MSE / 基线三折平均MSE`，正值表示误差更小；蓝色对比新 Ridge，橙色对比零预测。它是每个期限的原始 MSE 改善，**不是上表的跨期限 S，也没有置信区间**。完整 MSE／RMSE／MAE 数值见[候选逐期限表](stage6_readable_01/candidate_horizons.csv)。

**IM 的研究结论是：短期限信号有所增强，长期限预测仍弱。** 当前值得保留 Transformer 与 GRU 继续验证，暂时不能仅凭排名就淘汰 GRU，也不能声称序列结构本身贡献了全部提升——它们比纯表格模型额外读取历史序列，本次未完成展平输入对照。

## 3. ETF：LightGBM 更合适，但“误差更低”要区分指标

**ETF 的最佳配置是 LightGBM 的“方向概率＋条件幅度”训练。** 它先估计上涨／不变／下跌概率，再估计上涨与下跌幅度，合成为价格变化均值；相比 Ridge 的 S 改善 **1.65%**，相比零预测改善 **11.56%**。普通逐期限 LightGBM 已能分别改善 **1.50%**、**11.43%**，XGBoost 对 Ridge 的改善为 **1.44%**。

因此，复杂训练目标的额外价值目前有限：**方向＋幅度相对普通 LightGBM，S 只再降低0.143%**。现在的证据支持优先继续研究 LightGBM，尚不足以认定更复杂的目标必然更好。

这个配置在六个期限的三折平均 MSE 都优于 Ridge，3秒改善 **3.38%**，96秒仍有 **0.45%**；但它并非在所有误差指标上都胜过零预测。**3／6／12／24／48秒的三折平均 MAE 均高于零预测**；例如3秒，模型 MAE 为 **0.24154 ticks**，零预测为 **0.19460 ticks**。均方误差与绝对误差衡量不同目标，不能用较好的 MSE 掩盖这一负结果。

**ETF 的神经网络结果目前不支持替换 Ridge。** 即使没有极端误差的 Transformer、LSTM、残差 MLP，S 也比 Ridge 高约 **3.19%—3.25%**。普通 MLP 的若干训练方式、TCN、GRU 还出现极端误差，例如普通 MLP 主配置的平均 S 达 **7.81×10¹⁵**。这些结果已完整保留，没有裁剪或换种子重选。

已有审计发现预处理尺度风险：规则只保护精确为零的 IQR，极小正 IQR 仍可能大幅放大输入。本轮没有擅自改成 epsilon 或截断。**这些异常说明当前实现与协议下的 ETF 神经网络不宜直接采用，不能据此断言神经网络家族没有预测能力。** 数值稳定性修正的效果尚需另行验证。

## 4. 训练方式与稳定性：哪些尝试有帮助，哪些没有

**三个时间折的改善方向一致，是积极结果；但不是多种子稳定性证明。** 下图展示 IM 的两种接近最优的序列模型，以及 ETF 的两种 LightGBM 训练方式。每个点是该折自身相对 Ridge 的 S 改善，不是种子均值。

![候选配置在三个时间折的改善](stage6_readable_01/fold_improvement.png)

其他尝试的结论也需要保留：

- **缩短历史窗口没有带来提升。** LightGBM 改用最近126交易日后，IM／ETF 的 S 相对全历史等权分别增加 **0.123%／0.228%**；按63交易日半衰期加权后分别增加 **0.071%／0.016%**。这些配置没有超过原来的全历史等权训练。
- **多任务训练不是通用优势。** IM 的 MLP 缺失标签多任务结果较好，但 ETF 的同类配置仍比 Ridge 差 **2.98%**；不能把一个品种上的结论直接套到另一个品种。
- **分位数预测单独评价。** LightGBM 的80%预测区间，跨三折、六期限等权平均覆盖率为 IM **78.16%**、ETF **80.60%**。这说明平均覆盖接近名义值，不代表每折／每期限都校准良好，也不能用它替代均值 MSE。ETF 的 MLP 分位数预测同样出现极端损失，未作为合格结果处理。
- **森林没有显示领先优势。** IM 的随机森林只比 Ridge 改善 **0.80%**；ETF ExtraTrees 的三折平均 S 反而高 **0.28%**。ETF 随机森林在已完成的共同两折中改善 **0.44%**，不能拿这两折与别人的三折直接排名。

## 5. 现在该保留什么，尚不能得出什么结论

**当前可交付的结论是：IM 优先保留 Transformer／GRU，ETF 优先保留 LightGBM；不建议直接采用本轮异常的 ETF 神经网络。** 这是依据现有开发结果确定的研究优先级，不是宣布模型已达到最终验收标准。

下一步应先核验候选的不同随机种子及冻结后的历史表现，再决定是否替换预测基线。原后续队列保留，本次没有因重写报告新增训练或改动模型。ETF 数值尺度修正应另行登记，不能悄悄修正后把新旧结果混为一轮。

目前还不能回答“已经避免过拟合了吗”或“能否提升执行收益”：开发期反复比较模型仍有选择偏差；后续2025/2026也是已知历史的事后复核；本轮没有接入执行器。**本次证明的是部分模型能在这三个开发时间折降低预测 MSE，尚未证明优势能稳定延续或转化为交易收益。**

完整结果保留：[全部三折配置](stage6_delivery_01/results/complete_three_fold.csv) · [共同两折比较](stage6_delivery_01/results/common_fold_1_2.csv) · [全部逐期限误差](stage6_delivery_01/results/horizon_errors.csv) · [分位数结果](stage6_delivery_01/results/quantile_results.json) · [原详细报告](stage6_delivery_01/report6_stage.md)。

参数没有省略：[各层、Dropout、有效权重衰减与输入特征](stage6_delivery_01/parameters.md) · [1,692个训练成员的完整参数／曲线／预处理](stage6_delivery_01/results/model_parameters.jsonl) · [实验方案](../../plan/plan6.md)。普通 MLP-A 的 Dropout 为0；AdamW 的实际权重组衰减为1e-4，bias／LayerNorm为0，不将保存的优化器默认值当作有效分组值。

本报告仅重组已核验结果与图表，不更改原实验产物。统计快照为 **2026年12月12日23:22（UTC+8）**；服务器复查仍为161/162组，未完成的随机森林和后续计算不作为本次交付前置条件。[原交付核验](stage6_delivery_01/delivery_complete.json) · [独立数值复核](stage6_delivery_01/independent_numeric_audit.json)。
'''
    report=FOLDER/'report6_stage.md'
    with report.open('x') as stream: stream.write(text)
    result={'passed':True,'source_export_sha256':sha(SOURCE/'export_complete.json'),
            'source_delivery_sha256':sha(FOLDER/'stage6_delivery_01/delivery_complete.json'),
            'renderer_sha256':sha(Path(__file__)),'report_sha256':sha(report),
            'snapshot_tasks':161,'new_training':False,'all_experiments_complete':False,
            'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()}}
    (OUT/'complete.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__': main()
