# PPO-12 · Hierarchical PPO

已按 [Plan9 §4.2–4.3](../../../plan/plan9.md) 实现 IM、ETF 的训练与回放。方法逻辑见 [executor.py](executor.py)，训练和重载见 [common/ppo9.py](../common/ppo9.py)。合成样本用于验证程序，正式成绩以独立运行回执为准。

## 决策与输入

高层在名义槽 0、4、8、12 开始的块内首次可用时，以块末 E0 目标为中心，选 −1、0、1 手或标准片的偏移。最后一块截至槽 13。低层在标准化状态后附加目标缺口比例与块内剩余时间比例，在裁剪至缺口的 E8 数量中选 WAIT 或正量搭配 TAKE、MAKE。订单沿用 E7 的单活动、到达、存续和撤单语义。

输入为当前 9 个执行状态量、6 个方向化期限预测与可用位。Blind 去除预测和可用位，Zero 保留原变换和掩码。只在指定 OOF 训练窗口的 E0 有效状态上估计标准化参数。末两个槽执行固定收尾。

## 训练与验证

`ppo9.fit(12, cases, provider, folder, seed)` 在 queue 环境按共同决策边界分解 E0 与策略的 IS 差，逐父单核账，折扣为 1，GAE λ 为 0.95。使用 `ppo9.load(folder)` 和 `ppo9.build(provider, artifact)` 回放。拟合分区保留预处理参数、策略及优化器、恢复点、逐遍统计和重载校验。

先固定高层零偏移训练低层 10 遍，再冻结低层并按确定性动作训练高层 10 遍。分别验收阶段日志、四个块的边界、目标裁剪和剩余量。仅实际成交更新进度。

在仓库根目录执行 `python -m unittest development.execution.tests.test_ppo9`。
