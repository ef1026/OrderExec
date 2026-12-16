# E4 · Discrete DP

[第八轮 §6–7](../../../plan/plan8.md#7-e4im-离散拟合动态规划) 的 IM 离散动态规划已实现。只用于 IM B 的五手父单。训练和回放由轮次入口分区调度。

- `fit.collect(cases, folder)` 只接收 execution_fit。每个父单在原 queue 模拟器独立探索四次，随机流由种子 0、父单键、轨迹号派生。每槽等概率选可行 TWAP 欠量或 0…R 均匀抽样。该步骤不读取预测。
- `transitions.parquet` 是 E3、E4 共用的只读表。按原行序用 `next_index` 指向下一真实观察，−1 表示终止。每段包含右端时点成交，成本 `g` 和探索后缀成本 `suffix` 单位均为每单位父单 ticks。末段含真实收尾和未成交估值。`trajectories.parquet` 和 `exploration.json` 保留与原 IS 的核账结果。没有普通更新的父单只进入核账。
- `fit.fit(shared, provider, folder)` 按来源独立逆推 14 个槽，动作从 0 至 R。每格用带截距的 Ridge，α=1。少于 20 个不同父单时纳入同库存同动作的更晚槽并追加 k/14，仍不足则屏蔽。无信号节点不参与回归，续值取回退动作估计，缺支持用实际探索后缀。训练记录的回退比例按有实际后继的合格训练行计算。
- `preprocessing.json` 记录训练列、缩放和信号身份，`values.json` 保存系数和支持表，`training.json` 逐格报告覆盖与误差，`reload.json` 验证重载。`fit.load(folder)` 返回执行器权重，不加载监督表。
- `executor.Executor(32, 2, 4, provider, artifact, trace=True)` 使用[共用状态](../common/state.py)和[动作价值](../common/im_values.py)，只更新累计目标 F+q。并列取小，缺信号或全无支持时取可行 TWAP 欠量。日志含动作、成本、支持数、前两名成本差和回退原因。发单、成交与收尾按原模拟器处理。

从项目根运行 `python -m unittest discover -s development/execution/discrete_dp/tests -v`。验证两槽三手穷举与一手限制、跨槽部分成交、稀疏支持、双撮合、重放和成本核账。
