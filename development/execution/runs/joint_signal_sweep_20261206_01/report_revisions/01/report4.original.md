# OrderExec：模型与 Oracle 的 7×7 执行参数扫描

**开发期为 17/20 个选择单位选出了合格参数，其中 11 个具有完整合格邻域。冻结后进入历史复核，模型的 13/16 个单位有候选，7 个单位仍全部通过四项要求。** 未选出的配置保留为空，不用复核期赢家替补。

本轮复用 **4 个 Ridge＋12 个 MLP**，没有重新训练。模型 1568 组、Oracle 196 组、TWAP 4 组；两期、两种独立撮合共 **7072 个组合、112,176,064 次父单模拟**。运行编号 `joint_signal_sweep_20261206_01`；完整方案见 [plan4.md](../../plan4.md)，此前报告保留在 [report3.md](report3.md)。

- **ETF B 的 E3 Ridge** 采用 (4, 2) 后，平均节省 **+0.0625 bp**、尾部节省 **+1.4430 bp**，未成交量减少 **+94.55 万份**。这说明旧 Oracle 参数确实可能限制真实模型的执行表现；是否稳定仍结合区间和邻域。
- **IM B 的 E3 MLP** 平均节省 **+0.0041 bp**，日级 95% 区间 **[-0.0057, +0.0147] bp**，四项通过 **3/3**。区间跨零，不能把点估计改善表述为已证实的均值优势。开发期没有完整合格邻域，参数稳健性仍弱于具有连续合格区域的候选。
- **ETF A 的 MLP 存在取舍**：E3／E5 的新参数在复核期分别只有 **1/3、2/3** 个种子通过四项要求。平均成本变好不能代替完成质量验收；开发期合格也不保证迁移后仍合格。
- **Oracle 重新扫参也不是必然更优。** 开发期邻域优先选出的 A 候选，在复核期可能出现均值收益回落或完成失败；完整结果在下方列出。不能看完复核期后再换成另一个 Oracle 最优格点。

## 1. 参数怎么选

两轴均为 **0.25、0.5、1、2、4、8、16**。γ 控制偏离 TWAP 的代价，b＝xi_scale 乘完整未来成本；b 不只放大预测，还改变价差引起的成交倾向。输入仍为 E3／E5 一档特征，λ 登记 0.6，复用 λ＝0 的等价产物。

IM A／B 为 32 秒总长、4／2 秒控制，最后 4 秒收尾；ETF 为 96 秒总长、12／6 秒控制，最后 12 秒收尾。A/B 同时改变控制周期和预测期限。

2025 下半年 126 日用于选参，2026 年 1—11 月 219 日用于历史复核。先锁定候选和规则，再回放复核期全网格。两期均为已查看历史，不能当成全新样本外验证。

资格要求：**均值更低、CVaR95 不增加、完成率不下降、累计未成交量不增加**。优先选择中心及上下左右五格全部合格的内部候选，再按中心均值排序；没有完整邻域才退回合格单点。MLP 三个种子分别过关、共享参数，不挑 seed。候选是点估计通过，不等于已证明稳定获益。

以下括号均为 **(γ, b)**：

- **IM／A**：E3 RIDGE：(16, 1)；E5 RIDGE：(16, 1)；E3 MLP：未选出；E5 MLP：未选出；Oracle：(8, 2)。
- **IM／B**：E3 RIDGE：(16, 1)；E5 RIDGE：(16, 1)；E3 MLP：(8, 1)；E5 MLP：未选出；Oracle：(8, 2)。
- **ETF／A**：E3 RIDGE：(4, 2)；E5 RIDGE：(8, 2)；E3 MLP：(8, 2)；E5 MLP：(8, 2)；Oracle：(8, 2)。
- **ETF／B**：E3 RIDGE：(4, 2)；E5 RIDGE：(4, 2)；E3 MLP：(4, 2)；E5 MLP：(4, 2)；Oracle：(8, 4)。

## 2. 调参究竟增加了多少收益

**预测模型完全相同，比较旧参数与开发期选中参数。** 左 IM、右 ETF，蓝 A、橙 B；淡色斜线是旧参数，实色是选中参数。N/A 表示开发期未选出，不能当作零收益。MLP 误差条是三个独立种子的标准差。

![旧参数与选中参数的成本改善](figures/report4_mean_joint_signal_sweep_20261206_01.png)

下面直接画 `旧参数 IS − 新参数 IS`，正值表示调参有增益；误差条是交易日配对 95% 区间。区间与上图的种子标准差不同，未作多重比较校正。

![调参本身的增益](figures/report4_gain_joint_signal_sweep_20261206_01.png)

## 3. 是否牺牲尾部和完成质量

尾部节省是 `TWAP CVaR95 − 策略 CVaR95`；完成率变化是 `策略 − TWAP`；未成交减少量是 `TWAP − 策略`。三图均为正值更好。CVaR95 沿用成本不低于经验 P95 的尾部，包含并列值。

![尾部成本](figures/report4_tail_joint_signal_sweep_20261206_01.png)

![完成率](figures/report4_completion_joint_signal_sweep_20261206_01.png)

![未成交数量](figures/report4_unfilled_joint_signal_sweep_20261206_01.png)

同一个完成率仍可能对应不同的剩余数量；期末估值不是真实成交。下列结果为冻结候选在复核期的表现，MLP 数字取三个种子指标均值，但通过数逐种子计算：

- **IM／A／E3 RIDGE**：平均节省 **-0.0002 bp**；比旧参数再改善 **+0.0189 bp**；尾部节省 **-0.0009 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+0.0 手**。四项通过：**0/1**。
- **IM／A／E5 RIDGE**：平均节省 **-0.0002 bp**；比旧参数再改善 **+0.0179 bp**；尾部节省 **-0.0009 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+0.0 手**。四项通过：**0/1**。
- **IM／A／Oracle**：平均节省 **+1.2490 bp**；比旧参数再改善 **-0.1056 bp**；尾部节省 **+3.6910 bp**；完成率变化 **-0.0050 个百分点**；未成交量减少 **-1.0 手**。四项通过：**0/1**。
- **IM／B／E3 RIDGE**：平均节省 **-0.0001 bp**；比旧参数再改善 **+0.0028 bp**；尾部节省 **+0.0017 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+0.0 手**。四项通过：**0/1**。
- **IM／B／E5 RIDGE**：平均节省 **-0.0001 bp**；比旧参数再改善 **+0.0014 bp**；尾部节省 **+0.0017 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+0.0 手**。四项通过：**0/1**。
- **IM／B／E3 MLP**：平均节省 **+0.0041 bp**；比旧参数再改善 **+0.0056 bp**；尾部节省 **+0.4251 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+0.0 手**。四项通过：**3/3**。
- **IM／B／Oracle**：平均节省 **+0.8148 bp**；比旧参数再改善 **-0.1073 bp**；尾部节省 **+3.8442 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+0.0 手**。四项通过：**1/1**。
- **ETF／A／E3 RIDGE**：平均节省 **+0.0329 bp**；比旧参数再改善 **+0.0000 bp**；尾部节省 **+1.2900 bp**；完成率变化 **+0.0248 个百分点**；未成交量减少 **+1060900.0 份**。四项通过：**1/1**。
- **ETF／A／E5 RIDGE**：平均节省 **+0.0316 bp**；比旧参数再改善 **+0.0060 bp**；尾部节省 **+0.6477 bp**；完成率变化 **+0.0000 个百分点**；未成交量减少 **+569000.0 份**。四项通过：**1/1**。
- **ETF／A／E3 MLP**：平均节省 **+0.0330 bp**；比旧参数再改善 **+0.0075 bp**；尾部节省 **+0.6683 bp**；完成率变化 **-0.0033 个百分点**；未成交量减少 **+456733.3 份**。四项通过：**1/3**。
- **ETF／A／E5 MLP**：平均节省 **+0.0333 bp**；比旧参数再改善 **+0.0075 bp**；尾部节省 **+0.6758 bp**；完成率变化 **-0.0017 个百分点**；未成交量减少 **+408566.7 份**。四项通过：**2/3**。
- **ETF／A／Oracle**：平均节省 **+0.8810 bp**；比旧参数再改善 **-0.1928 bp**；尾部节省 **+2.3761 bp**；完成率变化 **-0.0149 个百分点**；未成交量减少 **-368100.0 份**。四项通过：**0/1**。
- **ETF／B／E3 RIDGE**：平均节省 **+0.0625 bp**；比旧参数再改善 **+0.0106 bp**；尾部节省 **+1.4430 bp**；完成率变化 **+0.0347 个百分点**；未成交量减少 **+945500.0 份**。四项通过：**1/1**。
- **ETF／B／E5 RIDGE**：平均节省 **+0.0545 bp**；比旧参数再改善 **+0.0073 bp**；尾部节省 **+1.4299 bp**；完成率变化 **+0.0397 个百分点**；未成交量减少 **+925100.0 份**。四项通过：**1/1**。
- **ETF／B／E3 MLP**：平均节省 **+0.0567 bp**；比旧参数再改善 **+0.0066 bp**；尾部节省 **+1.5056 bp**；完成率变化 **+0.0414 个百分点**；未成交量减少 **+742900.0 份**。四项通过：**3/3**。
- **ETF／B／E5 MLP**：平均节省 **+0.0574 bp**；比旧参数再改善 **+0.0070 bp**；尾部节省 **+1.5219 bp**；完成率变化 **+0.0347 个百分点**；未成交量减少 **+747800.0 份**。四项通过：**3/3**。
- **ETF／B／Oracle**：平均节省 **+0.5548 bp**；比旧参数再改善 **+0.1411 bp**；尾部节省 **+2.7058 bp**；完成率变化 **+0.0099 个百分点**；未成交量减少 **+51000.0 份**。四项通过：**1/1**。

## 4. 改善是否存在于相邻参数区域

热力图横轴 b、纵轴 γ；数字为相对匹配 TWAP 的节省，正值更好。**绿色框是开发期选择，金色虚框是旧参数，× 表示至少一项资格未通过。** 同一信号／品种／指标的 A/B 与两时期使用相同色标；MLP 家族格点资格要求三个种子都通过。

![E3 ridge 均值参数面](figures/report4_grid_E3_ridge_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)
![E5 ridge 均值参数面](figures/report4_grid_E5_ridge_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)
![E3 mlp 均值参数面](figures/report4_grid_E3_mlp_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)
![E5 mlp 均值参数面](figures/report4_grid_E5_mlp_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)
![Oracle oracle 均值参数面](figures/report4_grid_oracle_oracle_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)

- IM／A／E3 RIDGE：开发期邻域 **1/4** 通过，复核期 **0/4** 通过；复核期邻域节省范围 **-0.0451～+0.0125 bp**。
- IM／A／E5 RIDGE：开发期邻域 **1/4** 通过，复核期 **0/4** 通过；复核期邻域节省范围 **-0.0462～+0.0123 bp**。
- IM／A／Oracle：开发期邻域 **5/5** 通过，复核期 **2/5** 通过；复核期邻域节省范围 **+1.1353～+1.4056 bp**。
- IM／B／E3 RIDGE：开发期邻域 **1/4** 通过，复核期 **0/4** 通过；复核期邻域节省范围 **-0.0466～+0.0195 bp**。
- IM／B／E5 RIDGE：开发期邻域 **1/4** 通过，复核期 **0/4** 通过；复核期邻域节省范围 **-0.0467～+0.0192 bp**。
- IM／B／E3 MLP：开发期邻域 **1/5** 通过，复核期 **1/5** 通过；复核期邻域节省范围 **-0.0651～+0.0451 bp**。
- IM／B／Oracle：开发期邻域 **5/5** 通过，复核期 **5/5** 通过；复核期邻域节省范围 **+0.6808～+0.9659 bp**。
- ETF／A／E3 RIDGE：开发期邻域 **5/5** 通过，复核期 **2/5** 通过；复核期邻域节省范围 **-0.0655～+0.0348 bp**。
- ETF／A／E5 RIDGE：开发期邻域 **5/5** 通过，复核期 **4/5** 通过；复核期邻域节省范围 **+0.0089～+0.0316 bp**。
- ETF／A／E3 MLP：开发期邻域 **5/5** 通过，复核期 **2/5** 通过；复核期邻域节省范围 **+0.0097～+0.0330 bp**。
- ETF／A／E5 MLP：开发期邻域 **5/5** 通过，复核期 **2/5** 通过；复核期邻域节省范围 **+0.0104～+0.0333 bp**。
- ETF／A／Oracle：开发期邻域 **5/5** 通过，复核期 **0/5** 通过；复核期邻域节省范围 **+0.6084～+1.0739 bp**。
- ETF／B／E3 RIDGE：开发期邻域 **5/5** 通过，复核期 **3/5** 通过；复核期邻域节省范围 **-0.0420～+0.0625 bp**。
- ETF／B／E5 RIDGE：开发期邻域 **5/5** 通过，复核期 **3/5** 通过；复核期邻域节省范围 **-0.0520～+0.0545 bp**。
- ETF／B／E3 MLP：开发期邻域 **5/5** 通过，复核期 **3/5** 通过；复核期邻域节省范围 **-0.0522～+0.0567 bp**。
- ETF／B／E5 MLP：开发期邻域 **5/5** 通过，复核期 **3/5** 通过；复核期邻域节省范围 **-0.0498～+0.0574 bp**。
- ETF／B／Oracle：开发期邻域 **3/5** 通过，复核期 **3/5** 通过；复核期邻域节省范围 **+0.4447～+0.5583 bp**。

邻域连续通过比孤立低成本点更有说服力，但这些结果高度相关，不是独立证据。邻域通过不代表数值足够平坦；范围、极差、行为等价与边界饱和仍应一起检查。两期共识别 **12 组**同一信号／种子内具有完全相同动作与成交序列的多格点集合，见 [行为等价明细](../execution/runs/joint_signal_sweep_20261206_01/analysis/behavior_equivalence.csv)；这些格点都真正独立回放。没有通过的中心／邻居也完整保留。

## 5. 模型与 Oracle 的距离

下图使用**各自开发期选出的参数**。它比较最终策略表现，含信号与参数选择差异；不是纯预测误差。相同参数下逐格点的模型—Oracle 差异另见明细。

![分别选参后的模型和 Oracle](figures/report4_oracle_joint_signal_sweep_20261206_01.png)

Oracle 利用实际未来变化；模型只能依据历史估计。Oracle 有额外未来标签／截止有效性检查，覆盖率不能强行对齐；Oracle 不是数学最优执行上界。即使调参使模型收益增加，也不能据此认为预测误差已经消失。

下面直接比较各自选参后的 A/B 实际成本，负值偏向 B；不是把两套不同 TWAP 的节省相减。若一方开发期无候选，则不强行比较。

![选参后的 A 与 B](figures/report4_ab_joint_signal_sweep_20261206_01.png)

## 6. 月度、方向与动作

![冻结候选月度表现](figures/report4_monthly_joint_signal_sweep_20261206_01.png)

实线 Ridge、虚线 MLP，阴影为种子标准差。月度均值正负不等于逐月统计显著，不能根据这些分组改成只做某个月或某个方向。

![冻结候选的目标变化与收尾](figures/report4_behavior_joint_signal_sweep_20261206_01.png)

完整统计保存目标相对可行 TWAP 的改变次数、领先／落后、连续目标触及边界次数和真实收尾占比。前两行按既有执行器的全部有效优化更新统计，包含父单已成交完后仍记录的窗口更新，不是有剩余量时的报单比例；第三行是真实成交量比例。大 b、小 γ 下连续目标触顶需要结合实际订单解释；相同动作的格点不能当作多份预测择时证据。参见 [候选指标](../execution/runs/joint_signal_sweep_20261206_01/analysis/selected_summary.csv)、[方向结果](../execution/runs/joint_signal_sweep_20261206_01/analysis/selected_directions.csv)、[月度结果](../execution/runs/joint_signal_sweep_20261206_01/analysis/selected_monthly.csv) 和全网格 summary。

## 7. 完整图表、数值与验收

- E3 ridge／validation：[Mean IS saving (bp)](figures/report4_grid_E3_ridge_validation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E3_ridge_validation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E3_ridge_validation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E3_ridge_validation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E3 ridge／evaluation：[Mean IS saving (bp)](figures/report4_grid_E3_ridge_evaluation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E3_ridge_evaluation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E3_ridge_evaluation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E3_ridge_evaluation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E5 ridge／validation：[Mean IS saving (bp)](figures/report4_grid_E5_ridge_validation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E5_ridge_validation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E5_ridge_validation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E5_ridge_validation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E5 ridge／evaluation：[Mean IS saving (bp)](figures/report4_grid_E5_ridge_evaluation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E5_ridge_evaluation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E5_ridge_evaluation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E5_ridge_evaluation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E3 mlp／validation：[Mean IS saving (bp)](figures/report4_grid_E3_mlp_validation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E3_mlp_validation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E3_mlp_validation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E3_mlp_validation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E3 mlp／evaluation：[Mean IS saving (bp)](figures/report4_grid_E3_mlp_evaluation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E3_mlp_evaluation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E3_mlp_evaluation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E3_mlp_evaluation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E5 mlp／validation：[Mean IS saving (bp)](figures/report4_grid_E5_mlp_validation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E5_mlp_validation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E5_mlp_validation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E5_mlp_validation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- E5 mlp／evaluation：[Mean IS saving (bp)](figures/report4_grid_E5_mlp_evaluation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_E5_mlp_evaluation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_E5_mlp_evaluation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_E5_mlp_evaluation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- Oracle oracle／validation：[Mean IS saving (bp)](figures/report4_grid_oracle_oracle_validation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_oracle_oracle_validation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_oracle_oracle_validation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_oracle_oracle_validation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。
- Oracle oracle／evaluation：[Mean IS saving (bp)](figures/report4_grid_oracle_oracle_evaluation_saving_bps_joint_signal_sweep_20261206_01.png) · [CVaR95 saving (bp)](figures/report4_grid_oracle_oracle_evaluation_cvar_saving_bps_joint_signal_sweep_20261206_01.png) · [Completion change (pp)](figures/report4_grid_oracle_oracle_evaluation_completion_delta_pp_joint_signal_sweep_20261206_01.png) · [Unfilled reduction](figures/report4_grid_oracle_oracle_evaluation_unfilled_reduction_joint_signal_sweep_20261206_01.png)。

MLP 各种子均值参数面（全部种子的四项数值在 summary 中）：

- E3／seed 0／validation：[均值参数面](figures/report4_grid_E3_mlp_seed0_validation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E3／seed 0／evaluation：[均值参数面](figures/report4_grid_E3_mlp_seed0_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E3／seed 1／validation：[均值参数面](figures/report4_grid_E3_mlp_seed1_validation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E3／seed 1／evaluation：[均值参数面](figures/report4_grid_E3_mlp_seed1_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E3／seed 2／validation：[均值参数面](figures/report4_grid_E3_mlp_seed2_validation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E3／seed 2／evaluation：[均值参数面](figures/report4_grid_E3_mlp_seed2_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E5／seed 0／validation：[均值参数面](figures/report4_grid_E5_mlp_seed0_validation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E5／seed 0／evaluation：[均值参数面](figures/report4_grid_E5_mlp_seed0_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E5／seed 1／validation：[均值参数面](figures/report4_grid_E5_mlp_seed1_validation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E5／seed 1／evaluation：[均值参数面](figures/report4_grid_E5_mlp_seed1_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E5／seed 2／validation：[均值参数面](figures/report4_grid_E5_mlp_seed2_validation_saving_bps_joint_signal_sweep_20261206_01.png)。
- E5／seed 2／evaluation：[均值参数面](figures/report4_grid_E5_mlp_seed2_evaluation_saving_bps_joint_signal_sweep_20261206_01.png)。

数据：[全策略指标](../execution/runs/joint_signal_sweep_20261206_01/analysis/summary.csv) · [家族参数面](../execution/runs/joint_signal_sweep_20261206_01/analysis/grid.csv) · [全格点对照差](../execution/runs/joint_signal_sweep_20261206_01/analysis/all_point_contrasts.csv) · [预定配对区间](../execution/runs/joint_signal_sweep_20261206_01/analysis/comparisons.csv) · [选参及邻域](../execution/runs/joint_signal_sweep_20261206_01/selection_grid.csv) · [选择锁](../execution/runs/joint_signal_sweep_20261206_01/selection.lock.json) · [图表数值](../execution/runs/joint_signal_sweep_20261206_01/analysis/plot_values.csv)。配对差文件统一为策略减参照，A/B 项为 B 减 A；正文改善图按需要取相反数。

审计覆盖 **690 个品种日分片、2,439,840 条代表轨迹、22,720,320 次模型信号核对、24,933,552 次整数最优性检查**。queue／cross 真正独立回放后逐父单一致，区间在这一精确一致性下共用同一配对分布。原模型、行情、历史结果与 report1—3 未改写。

完整原始父单、轨迹、缓存引用与失败／恢复证据保留在原运行环境中。普通异常按原规则回退并记录，未完成父单保留。纯 IOC、既有费率和撮合假设不等于已验证真实市场冲击。报告区分技术验收和经济通过，不把不合格策略隐藏或替换。

[回放验收](../execution/runs/joint_signal_sweep_20261206_01/replay_complete.json) · [独立审计](../execution/runs/joint_signal_sweep_20261206_01/independent_audit.json) · [统计定义](../execution/runs/joint_signal_sweep_20261206_01/statistics_definition.json)。
