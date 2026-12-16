# OrderExec：加密参数后，平台是否更可靠？

**找到了可延续的局部合格区域，但没有得到全面优于旧参数的模型候选。** 8 个模型候选及其两层邻域在历史复核中全部通过；8 个候选的平均节省却都低于第四轮候选。加密扫描支持“周围参数也能用”，不支持“新参数收益更高”。

本轮冻结已有预测，只对 ETF A／B 的执行参数做 15×15 加密；E3 使用一档 OFI 等原输入，E5 增加一档 Imbalance。MLP 为三个独立种子的指标均值，不是预测集成。A／B 总长均为 96 秒，每 12／6 秒调整，最后 12 秒收尾。

## 1. 是否值得替换原参数

选参优先中心及细邻域、较宽锚点邻域全部合格，再比较邻域最差收益。新排序更看重周围表现，不能把新旧差异全部归因于加密。斜线柱为第四轮候选，实色为本轮候选，N/A 表示没有稳健候选；正值表示比匹配 TWAP 更省。

![新旧候选与 Oracle](figures/report5_compare_saving_bps_local_signal_sweep_20261211_01.png)

- **A：完成质量与收益之间有取舍。** 两个 MLP 新候选均通过要求，修复了旧候选的种子资格问题，但平均节省略降；新旧均值差区间跨零。两个 Ridge 新候选的平均收益也下降。
- **B：保留旧候选作为收益基准更合理。** 四类模型新候选仍优于 TWAP，但对旧候选的平均收益下降都有日级区间支持；不能因新点处于合格区域，就把它称为升级。

这是一项明确的取舍：八个模型新候选的 CVaR95 均低于旧候选，平均指标下的完成率不降低、未成交量更少，但平均成本更高。新排序优先邻域最差收益；沿用旧排序的局部候选也没有在复核中超过原候选，因此不能把收益回落全部归因于排序变保守。

## 2. Ridge／MLP、E3／E5 的合格区域

以下为历史复核平均节省，越高越好。绿色框是开发期选中点，金色虚框是旧候选，灰点为旧结果引用，× 表示至少一项要求失败；MLP 必须三个种子分别通过。网格按采样值排列、间距不等，颜色连续不代表未测参数也合格。

**八个模型候选的预设两层邻域全部延续合格，每个覆盖 7—8 个实测点。** 这比只看中心可靠；但右下角的小 γ、大 b 区域出现失败，不能把整片参数范围都当成安全区。

**Ridge 与 MLP 没有统一赢家。** 冻结候选中，A 的 MLP 节省较高，B 的 E3 Ridge 略高；E5 没有带来一致增益，MLP 的 E3／E5 很接近，Ridge 的 E5 反而较弱。候选参数不同，这些是整套方案对比，不能单独归因于输入或网络。

四类模型的 B 候选实际平均成本都低于对应 A 候选，配对区间同向；这项判断来自实际成本差，而不是两种 TWAP 下节省值的直接相减。

**E3 RIDGE**

![E3 ridge 平均成本节省](figures/report5_grid_E3_ridge_evaluation_saving_bps_local_signal_sweep_20261211_01.png)

**E5 RIDGE**

![E5 ridge 平均成本节省](figures/report5_grid_E5_ridge_evaluation_saving_bps_local_signal_sweep_20261211_01.png)

**E3 MLP（三种子均值）**

![E3 mlp 平均成本节省](figures/report5_grid_E3_mlp_evaluation_saving_bps_local_signal_sweep_20261211_01.png)

**E5 MLP（三种子均值）**

![E5 mlp 平均成本节省](figures/report5_grid_E5_mlp_evaluation_saving_bps_local_signal_sweep_20261211_01.png)

## 3. Oracle 给出的能力参照

![Oracle 局部参数面](figures/report5_grid_oracle_oracle_evaluation_saving_bps_local_signal_sweep_20261211_01.png)

- **Oracle A**：冻结候选平均节省 1.0799 bp，复核仍有质量项失败。 联合搜索未找到历史合格点。
- **Oracle B**：冻结候选平均节省 0.5580 bp，复核四项通过。 粗细联合搜索的历史合格最佳点节省 0.5951 bp，仅用于描述潜力。

**Oracle 也存在收益与完成质量的冲突。** A 的粗细联合搜索中，均值最佳点约省 1.1282 bp，却没有任何格点同时通过四项要求；冻结候选的邻域也全部失败。B 的冻结中心通过，但邻域仅 4/7 通过，尚不能称为稳定平台。

Oracle B 新候选相对旧候选约多省 0.0032 bp，但累计未成交量增加 5300 份，仍不满足本轮“全面升级”的定义。模型 B 保留约 8%—9% 的冻结 Oracle B 节省；同参数替换为 Oracle 时也仍有明显差距，说明仅调执行参数尚未消除差距。这个比率不是预测准确率。

Oracle 是指定短期期限内已知未来变化的信号参照，不是全路径最优执行上界。同参数模型—Oracle 差异仍含有效覆盖差异；分别选参的差异还包含参数匹配。完整宽网格保留，避免局部范围较窄而低估理想信号潜力。

## 4. 如何理解本轮证据

本轮区分“局部平台”“超过 TWAP”和“值得替换旧候选”。网格更密不会增加独立市场样本；行为相同的格点也不是重复的预测证据。若新候选更平稳但收益降低，应当作稳健性取舍，不称为全面升级。

2025 下半年用于本轮规则选参，2026 年 1—11 月作历史复核；选区已参考过这段历史，不能称新样本外验证。配对区间按交易日重采样，未作多重比较校正。MLP 种子标准差与日期置信区间分别保留。

下一步保留旧候选作收益基准，把本轮模型候选保留为完成质量／邻域稳定性对照，用未参与设计的数据验证。Oracle A 应优先分析未完成量的来源；本次不自动追加网格或调整预测模块。

## 5. 完整证据

[候选与旧参数](../execution/runs/local_signal_sweep_20261211_01/analysis/selected_summary.csv) · [双层邻域](../execution/runs/local_signal_sweep_20261211_01/analysis/selected_neighbors.csv) · [配对区间](../execution/runs/local_signal_sweep_20261211_01/analysis/comparisons.csv) · [同参数模型／Oracle、A/B 对照](../execution/runs/local_signal_sweep_20261211_01/analysis/all_point_contrasts.csv) · [Oracle 历史潜力](../execution/runs/local_signal_sweep_20261211_01/analysis/oracle_peaks.csv) · [收益保留率及有效条件](../execution/runs/local_signal_sweep_20261211_01/analysis/oracle_retention.csv) · [全部指标及种子](../execution/runs/local_signal_sweep_20261211_01/analysis/summary.csv) · [月份与方向](../execution/runs/local_signal_sweep_20261211_01/analysis/selected_slices.csv) · [行为等价](../execution/runs/local_signal_sweep_20261211_01/analysis/behavior_equivalence.csv)。

[尾部](figures/report5_compare_cvar_saving_bps_local_signal_sweep_20261211_01.png) · [完成率](figures/report5_compare_completion_delta_pp_local_signal_sweep_20261211_01.png) · [未成交量](figures/report5_compare_unfilled_reduction_local_signal_sweep_20261211_01.png) · [Oracle 粗细联合实测图](figures/report5_oracle_union_local_signal_sweep_20261211_01.png)。

完整参数面与可放大的逐格数字见下方图册；单种子只保留明细，不在正文展示。

[完整参数图册](figures/report5_index_local_signal_sweep_20261211_01.md)

运行 `local_signal_sweep_20261211_01`：4052 策略、16208 组合；实际新增回放 250,238,160 父单行，引用 6,982,800 行，样本复现另计。8 个冻结模型、零训练；旧结果及 report1—4 保留。
[方案](../../plan5.md) · [独立审计](../execution/runs/local_signal_sweep_20261211_01/independent_audit.json) · [回放验收](../execution/runs/local_signal_sweep_20261211_01/replay_complete.json)。
