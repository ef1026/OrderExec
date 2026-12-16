# OrderExec：调执行参数，能否让预测更有用？

**ETF 有改善，IM 尚无稳定优势。** 本轮说明：真实模型需要适合自己的执行参数，但调参仍没有消除模型与 Oracle 的收益差距。

## 1. 这次验证什么

上一轮直接把 Oracle 的参数用于 Ridge／MLP。本轮**保持预测模型不变，只扫描执行器的 γ 和 b**，检验此前表现是否受到执行参数限制。γ 控制偏离 TWAP 的代价；b 缩放完整未来成本，因此也会改变价差带来的成交倾向，不能只理解为“信号强度”。

两轴均扫描 0.25、0.5、1、2、4、8、16，模型和 Oracle 分别选参。先用 2025 下半年选定参数，再冻结到 2026 年 1—11 月复核。选择要求是：**平均成本更低，尾部成本、完成率和未成交量均不变差**；优先选周围参数也合格的点，MLP 三个种子须分别通过。

- **A／B**：IM 每 4／2 秒调整，总长 32 秒；ETF 每 12／6 秒调整，总长 96 秒。B 调整更频繁，读取的预测期限也更短。
- **E3／E5**：E3 使用价差、买一量、卖一量和一档 OFI；E5 再加一档 Imbalance。均保留当前及历史窗口。

## 2. ETF：参数适配有价值

**ETF B 的四类模型候选都通过了历史复核的四项点估计要求。** 以 E3 Ridge 为例，(γ, b)＝(4, 2) 时，相比 TWAP 平均节省 **0.0625 bp**；其中 **0.0106 bp** 来自相对旧参数的额外改善，日级 95% 区间为 **[0.0031, 0.0176] bp**。

这项改善没有以更差的尾部或完成质量为代价。它支持“旧执行参数限制了部分模型表现”，但收益量级仍小，也不代表所有模型都适用同一参数：**ETF A 的 MLP 仍有种子因完成率下降而未通过。**

![相同预测模型，调整执行参数带来的增益](figures/report4_gain_joint_signal_sweep_20261206_01.png)

图中为 `旧参数成本 − 新参数成本`，正值表示调参有效；左 IM、右 ETF，蓝 A、橙 B。误差条为交易日配对 95% 区间，未作多重比较校正。N/A 表示开发期未选出合格参数。

## 3. IM：减少损失，不等于创造优势

**IM Ridge 调参后更接近 TWAP，但仍略差于 TWAP。** 所选 γ 较大，执行更贴近基准；改善主要体现为减少原来的不利偏离。

IM B 的 E3 MLP 虽通过四项点估计要求，平均节省仅 **0.0041 bp**，95% 区间 **[−0.0057, 0.0147] bp** 跨零，暂不能确认稳定的均值优势。IM A 的两个 MLP 输入组、IM B 的 E5 MLP 均未选出合格候选。

![新旧参数相对 TWAP 的成本节省](figures/report4_mean_joint_signal_sweep_20261206_01.png)

柱高为 `TWAP 成本 − 模型成本`，越高越好；斜线为旧参数，实色为新参数。这里 MLP 的误差条是种子标准差，与上一图的置信区间不同。

## 4. 好参数还不够稳定，Oracle 差距也仍在

**ETF 比 IM 更有继续研究的依据，但还不能认定参数已经稳定。** ETF B E3 Ridge 的中心及四个相邻参数，在开发期全部合格，历史复核只剩 **3/5** 合格；IM B E3 MLP 则两期都只有中心合格。局部有改善，比孤立赢家更有说服力，但“附近都能用”尚未得到充分支持。

以下四图均为**评价期平均成本节省（bp）**，每图覆盖 IM／ETF × A／B。MLP 显示三个种子的指标均值，不是预测集成。绿色框是开发期选择，金色虚框是旧参数；× 表示未通过全部要求，MLP 须三个种子分别通过。读图时同时看收益和 ×。

**E3 Ridge**

![E3 Ridge 评价期平均成本节省](figures/report4_grid_E3_ridge_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)

**E3 MLP（三种子均值）**

![E3 MLP 评价期平均成本节省：三种子均值](figures/report4_grid_E3_mlp_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)

**E5 Ridge**

![E5 Ridge 评价期平均成本节省](figures/report4_grid_E5_ridge_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)

**E5 MLP（三种子均值）**

![E5 MLP 评价期平均成本节省：三种子均值](figures/report4_grid_E5_mlp_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)

**Oracle 的大部分收益仍未迁移到模型。** Oracle 重新扫参也并非全面改善：B 候选在复核期通过要求，A 候选仍有完成质量问题。

![分别选参后的模型与 Oracle](figures/report4_oracle_joint_signal_sweep_20261206_01.png)

这张图包含信号、参数和有效覆盖差异，不能将差距全部归因于预测不准；Oracle 也不是数学上的最优执行上界。本轮能够确认的是：**参数适配解决了部分问题，尚未解释或解决全部差距。**

## 5. 下一步做什么

1. **ETF：先验证已冻结候选能否延续。** 保留 A／B 和现有输入、模型，在未用于本轮选择的新时期检验均值、尾部与完成质量；重点跟踪 B，避免再根据本次复核结果挑赢家。
2. **IM：先解释信号如何影响动作。** 在不修改预测模块的前提下，检查模型与 Oracle 在相同参数下何时做出不同决策，以及整数下单、进度约束是否使预测难以转化为有效动作，再决定是否扩大扫描。

以上为后续建议，本次没有启动新实验。两期数据此前均已查看，结果属于历史复核；纯 IOC 回放也尚未验证真实市场冲击。

完整结果保留：[候选及四项指标](../execution/runs/joint_signal_sweep_20261206_01/analysis/selected_summary.csv) · [参数选择与邻域](../execution/runs/joint_signal_sweep_20261206_01/selection_grid.csv) · [配对区间](../execution/runs/joint_signal_sweep_20261206_01/analysis/comparisons.csv) · [全格点对照](../execution/runs/joint_signal_sweep_20261206_01/analysis/all_point_contrasts.csv) · [全量指标](../execution/runs/joint_signal_sweep_20261206_01/analysis/summary.csv)。

补充图表：[尾部](figures/report4_tail_joint_signal_sweep_20261206_01.png) · [完成率](figures/report4_completion_joint_signal_sweep_20261206_01.png) · [未成交量](figures/report4_unfilled_joint_signal_sweep_20261206_01.png) · [A/B 实际成本](figures/report4_ab_joint_signal_sweep_20261206_01.png) · [月度](figures/report4_monthly_joint_signal_sweep_20261206_01.png) · [执行动作](figures/report4_behavior_joint_signal_sweep_20261206_01.png) · [全部图表](figures/)。

本轮复用 16 个模型，未重新训练；全部扫描与[独立审计](../execution/runs/joint_signal_sweep_20261206_01/independent_audit.json)已完成，旧结果保留。方案见 [plan4.md](../../plan4.md)，前轮见 [report3.md](report3.md)。
