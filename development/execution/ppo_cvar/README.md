# PPO-11 · CVaR PPO

已按 [Plan9 §4.2–4.3](../../../plan/plan9.md) 实现 IM、ETF 的训练与回放。方法逻辑见 [executor.py](executor.py)，训练和重载见 [common/ppo9.py](../common/ppo9.py)。合成样本用于验证程序，正式成绩以独立运行回执为准。

## 决策与输入

数量推理沿用 E8。均值和风险各占 0.5。阈值 v 取当前训练批策略父单 IS 的 95% 分位数，训练回报为 0.5×(E0 IS−策略 IS)−0.5×(v+max(策略 IS−v,0)/0.05)。阈值不回传梯度。评价单独以所有 IS≥本策略 P95 的父单算 CVaR95。

输入为当前 9 个执行状态量、6 个方向化期限预测与可用位。Blind 去除预测和可用位，Zero 保留原变换和掩码。只在指定 OOF 训练窗口的 E0 有效状态上估计标准化参数。末两个槽执行固定收尾。

## 训练与验证

`ppo9.fit(11, cases, provider, folder, seed)` 在 queue 环境按共同决策边界分解 E0 与策略的 IS 差，逐父单核账，折扣为 1，GAE λ 为 0.95。使用 `ppo9.load(folder)` 和 `ppo9.build(provider, artifact)` 回放。拟合分区保留预处理参数、策略及优化器、恢复点、逐遍统计和重载校验。

检查正部损失、阈值与尾部样本计数。输出每遍阈值均值、真实 CVaR95、原始相对收益和风险项。

在仓库根目录执行 `python -m unittest development.execution.tests.test_ppo9`。
