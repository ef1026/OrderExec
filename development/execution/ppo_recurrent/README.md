# PPO-09 · Recurrent PPO

已按 [Plan9 §4.2–4.3](../../../plan/plan9.md) 实现 IM、ETF 的训练与回放。方法逻辑见 [executor.py](executor.py)，训练和重载见 [common/ppo9.py](../common/ppo9.py)。合成样本用于验证程序，正式成绩以独立运行回执为准。

## 决策与输入

状态经 32 维 Tanh 投影进入单层 64 单元 GRU，再接线性 actor、critic。数量和掩码沿用 E8。仅按有效动作时间推进记忆，父单切换时清零。每次更新按父单打乱，保留完整序列，最多 256 条序列一批，补齐位置从两项损失和熵中同时排除。

输入为当前 9 个执行状态量、6 个方向化期限预测与可用位。Blind 去除预测和可用位，Zero 保留原变换和掩码。只在指定 OOF 训练窗口的 E0 有效状态上估计标准化参数。末两个槽执行固定收尾。

## 训练与验证

`ppo9.fit(9, cases, provider, folder, seed)` 在 queue 环境按共同决策边界分解 E0 与策略的 IS 差，逐父单核账，折扣为 1，GAE λ 为 0.95。使用 `ppo9.load(folder)` 和 `ppo9.build(provider, artifact)` 回放。拟合分区保留预处理参数、策略及优化器、恢复点、逐遍统计和重载校验。

对比逐步推理和 PyTorch 整段序列。检查跨父单重置、变长掩码与恢复后权重一致。

在仓库根目录执行 `python -m unittest development.execution.tests.test_ppo9`。
