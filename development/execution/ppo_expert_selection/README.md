# PPO-05 · Expert Selection PPO

已按 [Plan9 §4.2–4.3](../../../plan/plan9.md) 实现 IM、ETF 的训练与回放。方法逻辑见 [executor.py](executor.py)，训练和重载见 [common/ppo9.py](../common/ppo9.py)。合成样本用于验证程序，正式成绩以独立运行回执为准。

## 决策与输入

每次使用当前盘口、已成交量和预测重算 E0、E1、E2、E6 的建议，ETF 同时计算 E5 Full 与 Short。E1 使用 IM (8,1)、ETF (4,2)。策略在专家身份中选一，同目标保留不同身份。Blind 的所有专家使用按名义期限构造的零曲线。

输入为当前 9 个执行状态量、6 个方向化期限预测与可用位。Blind 去除预测和可用位，Zero 保留原变换和掩码。只在指定 OOF 训练窗口的 E0 有效状态上估计标准化参数。末两个槽执行固定收尾。

## 训练与验证

`ppo9.fit(5, cases, provider, folder, seed)` 在 queue 环境按共同决策边界分解 E0 与策略的 IS 差，逐父单核账，折扣为 1，GAE λ 为 0.95。使用 `ppo9.load(folder)` 和 `ppo9.build(provider, artifact)` 回放。拟合分区保留预处理参数、策略及优化器、恢复点、逐遍统计和重载校验。

固定选择 E5 Full，逐笔核对与独立 E5 相同的行为。专家只计算当前解，不读取其他回测产生的轨迹。

在仓库根目录执行 `python -m unittest development.execution.tests.test_ppo9`。
