# E7 · Maker/Taker

已实现 [第八轮方案 §10](../../../plan/plan8.md#10-e7makertaker固定目标后选择订单类型) 的 IM 和 ETF 路由、反事实样本、双目标 Ridge 拟合及重载。方法测试使用合成行情。正式成绩以独立运行回执及第八轮报告为准。

## 在线行为

`executor.Executor` 继承 E0 的累计进度、主动追补和收尾。普通窗口内首次空闲、双边有效且有欠量时，才按当时的盘口和信号选择路由。延迟到下一窗口时仍按实际已成交量重算欠量。

| 路由 | 发单 | 同一窗口后续行为 |
|---|---|---|
| TAKE | 对手一档 IOC | 按 E0 继续追补 |
| MAKE | 本方一档 GTC | 仅发一次，IM 到达后 0.5 秒、ETF 到达后 3 秒触发撤单 |
| WAIT | 无 | 等待下一窗口 |

无可用期限时使用 TAKE。两条回归分别估计 MAKE、WAIT 相对 TAKE 的整单 IS 差，单位 bp。取成本最小者，同值按表中顺序选择。强制路由对照传入 `artifact="make"` 或 `"take"`。路由与实际成交标记分别记录，GTC 在到达时也可能产生 taker 成交。撮合、队列、撤单生效和截止均由根目录的 `evaluate.simulate` 处理。

## 拟合与产物

1. `fit.collect(cases, folder)` 在 queue 下逐父单回放 E0。每一个合格点再从起点分别回放一次 MAKE、WAIT，下一窗口恢复 E0。核验此前报单、截至该时点的成交及窗口目标哈希。共享目录的 `counterfactuals.parquet` 记录状态、哈希、TAKE 成本和两个相对成本，`replays.parquet` 保留所有父单及各自重放次数。
2. `fit.fit(shared, provider, folder)` 仅用本来源有效决策。输入依次是剩余比例、欠量比例、剩余时间比例、即期成本、本方和对手一档 log1p 手数、六期限方向化 ticks 和六个可用位。blind 只保留前六列。总体标准差为零时用 1。两列目标共用同一设计矩阵，分别求带截距的 Ridge，α 为 1。
3. `fit.load(folder)` 读取 `routes.npz` 和 `preprocessing.json`。拟合目录另含 `samples.parquet`、`training.json` 和 `reload.json`。按 [§13](../../../plan/plan8.md) 使用独立拟合分区。queue、cross 和同权置零共用原来源系数。

窗口日志含槽起点、实际路由时间、路由时已成交量、信号、掩码、各路由预估成本及逐列训练范围越界标记。计数器分别累计路由次数、可评分次数、状态越界次数。

## 验证

在仓库根目录运行 `python -m unittest development.execution.maker_taker.tests.test_maker_taker`。覆盖强制 TAKE 与 E0 一致、等待、到达即成交、部分成交、撤单期间成交、过期撤单、跨窗口及收尾阻塞、训练重载、平局、无信号和来源隔离。
