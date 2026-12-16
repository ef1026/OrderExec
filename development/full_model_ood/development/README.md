# OrderExec 开发

- [第二轮执行计划](../plan2.md)覆盖全部 λ 的真实模型执行对照；[第一轮计划](../plan1.md)保留独立预测与 Oracle 实验设计。
- [report1：预测与原执行器](report/report1.md)保留预测精度、Ridge／MLP 接入及原 Oracle 实验。
- [report2：自适应 TWAP](report/report2.md)单独展示 100 个 Oracle＋4 个 TWAP 的参数扫描、成本和完成率。
- [第三轮执行计划](../plan3.md)固定四套参数，复用已有模型；[report3：真实预测接入自适应 TWAP](report/report3.md)单独展示模型收益、Oracle 对照及 A／B 配对比较。
- [预测模块](predict/README.md)记录六维价格变化接口、输入特征和实验矩阵。
- 预测方法放在 `predict/method/<方法名>/`。执行方法直接放在 `execution/<方法名>/`，每个方法独立维护实现、配置、测试和说明。见 [第八轮目录分工](../plan8.md#2-并行开发合同与文件归属)。
- 执行基准见 [TWAP](execution/twap/README.md) 和 [Adaptive TWAP](execution/signal_twap/README.md)。[旧 Oracle 说明](execution/README.md) 仅对应历史实验。执行产物按 `execution/runs/<RUN_ID>/` 隔离，报告放在 `report/`，原始行情从项目根目录的 `data/` 只读加载。
