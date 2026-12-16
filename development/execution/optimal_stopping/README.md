# E3 · Optimal Stopping

[第八轮 §6](../../../plan/plan8.md#6-e3im-多重最优停止) 的 IM 一手停止策略已实现。训练和回放由轮次入口分区调度。

- `fit.fit(shared, provider, folder)` 读取 [E4 共享转移](../discrete_dp/README.md)，仅用有效信号且动作是等待或追加一手的记录。按来源独立训练，不复用 E4 的最小价值标签。训练期按列总体标准化，常量尺度取 1。blind 只保留九维状态与普通就绪门槛。
- [共享递推](../common/im_values.py) 从槽 13 回推至 0，每个库存和动作分别拟合 Ridge，α=1。低于 20 个不同父单时追加更晚槽和 k/14，再不足则屏蔽动作。只在拟合条件期望后比较两项成本。无信号的后继使用回退动作估值，无该估值时改用探索后缀成本。
- `fit.load(folder)` 读取 `preprocessing.json` 与 `values.json`。相同权重置零沿用原有掩码和缩放。支持数、目标均值、误差和续值降级见 `training.json`，重载核对见 `reload.json`。
- `executor.Executor(32, 2, 4, provider, artifact, trace=True)` 输出累计目标。两项都有支持时仅在等待成本严格较高时追加一手。缺信号或两项均无支持时追加不超过一手的 TWAP 欠量。记录 `wait_advantage`、各动作支持和回退原因。只有实际成交减少库存，收尾不受一手上限约束。

从项目根运行 `python -m unittest discover -s development/execution/optimal_stopping/tests -v`。覆盖两槽条件期望、平局、缺信号、尝试未成交、旧单跨槽与收尾。
