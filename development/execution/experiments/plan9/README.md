# Plan9 运行与恢复

实验口径见 [Plan9](../../../../plan/plan9.md) 和 [全量并行方案](../../../../plan/plan9_run.md)。从项目根目录运行。执行训练只用 queue，验证、复核分别模拟 queue 和 cross。E0 普通 TWAP 为唯一执行基线。

## 分区与程序

| 环节 | 入口 | 验收依据 |
|---|---|---|
| Phase 0 | registry.py、artifacts.py | 两品种 2,112 个行情文件哈希、七季度、来源、策略标识、依赖 |
| Phase 1 | forecast.py、signals.audit_smoke、probe.py、parallel_probe.py | 预测串并行验证、真实双方向父单、ETF 和 IM、三种策略批次、训练恢复与回放 |
| Phase 2 | training.py、development.predict.run_plan9 | 256 条基础拟合回执和 16 份选择表。执行输入由 workers.populate 依次按七折和评价快照分批生成 |
| Phase 3–4 | run.train、workers、execution | D1 和 D6 共 3,318 个执行拟合，D2 至 D5 共 6,636 个 |
| Phase 5 | run.split_run、storage、analysis | 19,669 个策略，逐父单双撮合，冻结 review.lock.json |
| Phase 6 | run.split_run、analysis | 按锁执行 219 日历史复核，对照 60 日验证稳定性 |
| Phase 7 | run.deliver、analysis_report | 逐项核验回执、配对结果与图表，发布 development/report/report9.md |

## 服务器操作

运行编号按启动当天日期及独立序号登记。试跑与正式结果分开，所有命令在项目根目录执行。

```bash
PY=python
MOD=development.execution.experiments.plan9
"$PY" -B -m unittest development.predict.tests.test_plan9_predict \
  development.execution.tests.test_plan9_registry development.execution.tests.test_plan9_pipeline \
  development.execution.tests.test_ppo9 development.execution.tests.test_analysis9 \
  development.execution.tests.test_analysis9_report
```

当前预测试跑为 `predict_plan9_20261213_02_smoke`，正式训练为 `predict_plan9_20261213_01`。只读检查调度器、已发布任务数和剩余容量。

```bash
PR=predict_plan9_20261213_01
PROBE=predict_plan9_20261213_02_smoke
P=development/predict/runs/$PR
df -h /data1 /dev/shm
tail -n 8 "$P/launch.log"
find "$P/models" -name complete.json | wc -l
lslocks -o PID,COMMAND,PATH | grep scheduler.lock
```

首次预测试跑使用 `forecast <新预测试跑编号>`，再通过 signals.audit_smoke 对该运行路径验收。正式预测使用 `training <新预测编号> --smoke <已验收预测试跑编号>`。已有运行重启前检查进程、分区写者和锁。仍在运行、等待容量或受保护挂起的任务不得重启。确认原调度器及子任务均已退出且上游与源码哈希相同时，可在相同 training 命令追加 `--resume`。已发布的模型经哈希校验后复用。当前正式预测进程组有独立的磁盘保护进程，低于 14 GiB 暂缓，回到 18 GiB 自动继续。完整资源准入检查仍然生效。

在执行代码同步且空间达到准入阈值后，设定新的 `EX_PROBE` 和 `EX_RUN`。前者格式为 `execution_plan9_YYYYMMDD_NN_smoke`，后者去掉结尾的 `_smoke`。已有的快速试跑及未完成的批次试跑均不能充当正式验收回执。

```bash
"$PY" -B -u -m "$MOD.parallel_probe" "$EX_PROBE" "$PROBE" &&
"$PY" -B -u -m "$MOD.run" "$EX_RUN" --predict "$PR" --smoke "$EX_PROBE" \
  --wait-for-predict --batch 128 --workers 64 --writers 1
```

正式入口仅在预测锁和同版本试跑回执通过后派发任务。2026-12-13 起按用户确认的精简方案，以两期中较大的临时空间加上累计的持久化开销做准入，另加 25% 余量和 10 GiB 安全空间。进程池按吞吐与内存升降，参数表示上限。存储不足时停止新写入，保留既有运行。临时输入放在私有 tmpfs 目录中，按日生成，六窗口共用，普通信号与 Oracle 分队列处理。旧权重或未验收试跑不能替代正式结果。

## 复核与恢复

- 执行器参数、源码、日期、预测来源和环境写入独立清单。完整拟合需逐个校验权重和训练回执。精简运行的 PPO-07 在内存中使用原始分数与对数概率更新，逐遍保存样本量、示例、轨迹哈希和可恢复的训练状态。
- 正式运行采用 summary 模式。逐笔结果和轨迹在私有内存目录验证。compact.py 按父单对齐双撮合结果，临时保存 float64 IS、int32 未成交量及累计诊断，按批次重建配对样本供尾部和 2,000 次日配对重抽。每期统计和回执核验后仅释放本期已登记的临时数组，保留配对表、失败原因及指纹。逐笔明细仅在试跑模式下保留。
- 执行运行恢复使用原命令加 `--resume`。有效回执可重用。失败尝试与中断现场归档，PPO 恢复前校验原身份、检查点、训练样本和随机流。禁止改变冻结配置或通过历史成绩重选。
- 统计与图表只来自正式两期结果。未发布的阶段、未完成的任务和试跑均不得报告为正式收益。

## 资源调度修订

2026-12-13 根据用户追加指示，提高硬件并行上限。此前已冻结的日期、数据、来源、训练入口、超参数与评估均不变。原启动器停止派发后，`parallel_training` 独占同一个 scheduler.lock，核验旧回执及来源，仅运行未完成的模型。用 `"$PY" -B -u -m "$MOD.parallel_training" "$PR"` 续跑此修订，已有进程时禁止重复提交。原调度记录保持只读，新预算和代码指纹记录在预测运行的 scheduling/parallel.json。

预测可并行准备两至三个互相隔离的折，CPU 任务分档升至 32。神经网络使用空闲 GPU，按 UUID 绑定，优先填充同一卡。显存不足、卡已接近饱和或已到单卡上限时才尝试扩卡。全项目最多同时使用三张卡，已有其他用户计算进程的卡不派新任务。设备进程、显存和利用率随派发记录。树模型以及执行训练仍使用 CPU。

执行阶段由实测吞吐、内存、主机负载与写入压力共同决定并行度。主机内存预算先按 256 GiB，余量充足时可用 384 GiB。拟合最多 64 个单线程进程，双撮合回放最多 48 个，OOF 最多 32 个，写入仍限一个。调度记录按阶段保留每分钟完成数和实际运行数。

## 按依赖并行推进

`run --rolling` 允许在所有预测任务冻结之前启动执行侧。沿用同一条 run 命令及编号，移除 `--wait-for-predict`，改为 `--rolling`，断点恢复另加 `--resume`。执行身份预先绑定预测清单、全量数据及模型定义。每个品种和折单独校验冻结表、权重、指纹、样本外日期和截止时间。F1/F2 的已验收 OOF 以及 F3–F7 的纯行情、E0 和探索预计算在导入时再次核验，工作区只复用同用户私有目录内通过校验的文件。

每个品种独立判断窗口是否齐备。D1 只等 F7，D2 等 F6–F7，D3 等 F5–F7，D4 等 F4–F7，D5 等 F3–F7，D6 需要 F1–F7。执行训练与后续 OOF 推理可同时进行。全量训练后逐一核对所有 256 个预测任务、16 张冻结表、9,954 个执行拟合回执以及前期采用的选模指纹。验证依赖完整评价快照，历史期另需复核锁，两个门槛均不提前。

执行运行 `execution_plan9_20261213_02` 以 `--rolling --preparation execution_plan9_20261213_01` 只读引用先前两份已完整验收的准备分区。读取逐日回执时以 inputs 中的预测指纹绑定模型，并从 result 核对实际折号、日期、品种和分区。执行准备和正式回执分别验证。原运行在 ETF F3 导入时因错误地从 inputs 读取折号而中断，原始证据保留。
