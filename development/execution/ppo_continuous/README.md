# PPO-07 · Continuous PPO

已按 [Plan9 §4.2–4.3](../../../plan/plan9.md) 实现 ETF 的训练与回放。方法逻辑见 [executor.py](executor.py)，训练和重载见 [common/ppo9.py](../common/ppo9.py)。合成样本用于验证程序，正式成绩以独立运行回执为准。

## 决策与输入

先决定是否交易。交易且正区间非单点时，从参数为 1+softplus 的 Beta 分布采样 u，映射到 [100,min(R,max_child)] 后按 100 份最近取整，中点取小。训练似然使用门控和取整前 u 的联合对数概率。等待或仅一种正量时不计 Beta 项。评价以交易概率严格超过 0.5 为门槛，取条件均值。

输入为当前 9 个执行状态量、6 个方向化期限预测与可用位。Blind 去除预测和可用位，Zero 保留原变换和掩码。只在指定 OOF 训练窗口的 E0 有效状态上估计标准化参数。末两个槽执行固定收尾。

## 训练与验证

`ppo9.fit(7, cases, provider, folder, seed)` 在 queue 环境按共同决策边界分解 E0 与策略的 IS 差，逐父单核账，折扣为 1，GAE λ 为 0.95。使用 `ppo9.load(folder)` 和 `ppo9.build(provider, artifact)` 回放。拟合分区保留预处理参数、策略及优化器、恢复点、逐遍统计和重载校验。

检查等待和单点区间的似然、合法实量和上下界。日志含 Beta 参数、u、原始量、对数概率。每遍保留首个有效训练样例和样本数，所有有效样本及对数概率计入轨迹哈希。

在仓库根目录执行 `python -m unittest development.execution.tests.test_ppo9`。
