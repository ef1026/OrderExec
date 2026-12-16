# OrderExec 研究索引

[研究计划](../plan/README.md) · [研究文档](../docs/README.md) · [报告与附件](report/README.md) · [预测入口](predict/experiments/README.md) · [执行入口](execution/experiments/README.md) · [维护工具](maintenance/README.md) · [开发规范](../AGENTS.md)

## 按研究问题查找

| 方案 | 研究内容 | 实现 | 阅读入口 | 本地记录 |
|---|---|---|---|---|
| [第 1 轮](../plan/plan1.md) | 独立评价 Ridge、MLP 和 Oracle | [预测](predict/run.py) | [报告 1](report/report1.md) | [预测与对照](predict/runs/shared/decoupled_20261205_03/) |
| [第 2 轮](../plan/plan2.md) | 冻结预测接入执行器 | [执行接入](predict/run_execution.py) | [报告 1](report/report1.md) | [模型执行](predict/runs/model_executor/model_execution_20261205_01/) |
| [短窗口约定](execution/README.md) | Oracle 自适应 TWAP | [参数扫描](execution/experiments/oracle_twap/run.py) | [报告 2](report/report2.md) | [Oracle](execution/runs/oracle_twap_20261205_02/) |
| [第 3 轮](../plan/plan3.md) | 固定参数下的真实信号 | [接入](execution/experiments/plan3/model_run.py) | [报告 3](report/report3.md) | [固定参数](execution/runs/model_signal_twap_20261206_01/) |
| [第 4 轮](../plan/plan4.md) | 模型与 Oracle 参数扫描 | [网格](execution/experiments/plan4/sweep_run.py) | [报告 4](report/report4.md) | [联合扫描](execution/runs/joint_signal_sweep_20261206_01/) |
| [第 5 轮](../plan/plan5.md) | ETF 局部参数稳定性 | [加密扫描](execution/experiments/plan5/local_run.py) | [报告 5](report/report5.md) | [局部扫描](execution/runs/local_signal_sweep_20261211_01/) |
| [第 6 轮](../plan/plan6.md) | 预测模型和训练方式 | [预测](predict/run_plan6.py) | [阶段阅读版](report/report6_stage.md) · [固定交付](report/stage6_delivery_01/report6_stage.md) | [阶段记录](predict/runs/predict_plan6_20261212_02/) |
| [第 7 轮](../plan/plan7.md) | 冻结预测后的执行器设计 | 第八轮承接 | 设计稿 | 无独立报告 |
| [第 8 轮](../plan/plan8.md) | 多种执行方法与信号对照 | [实验](execution/experiments/plan8/run.py) | [报告 8](report/report8.md) | [执行](execution/runs/execution_plan8_20261212_02/) |
| [第 9 轮](../plan/plan9.md) | 七折样本外预测、执行窗口与 PPO | [运行说明](../plan/plan9_run.md) · [实验](execution/experiments/plan9/README.md) | [速览](report/report9_summary.md) · [正文](report/report9.md) · [PPO](report/report9_append_ppo.md) | [预测](predict/runs/predict_plan9_20261213_01/) · [执行](execution/runs/execution_plan9_20261213_02/) |
| [第 10 轮](../plan/plan10.md) | IM、ETF 组合选优稳定性 | [检验](execution/experiments/plan10/run.py) | [报告 10](report/report10.md) | [统计](execution/runs/execution_plan10_20261214_01/) |
| [第 11 轮](../plan/plan11.md) | AU、AG 独立复现 | [独立入口](full_model_ood/development/execution/experiments/plan11/) | [执行](report/report11.md) · [选优](report/report11_pbo.md) | [导出回执](full_model_ood/development/report/plan11_20261214_02/receipts.json) |

## 维护与复现

- [原始基线](../README.md)介绍撮合器和基线结果。[早期预测说明](predict/README.md)和[旧 Oracle 说明](execution/README.md)对应各自的历史版本。
- 预测方法在 [predict/method](predict/method/)，执行方法各占 [execution](execution/) 下的直属目录。[TWAP](execution/twap/README.md) 与 [自适应 TWAP](execution/signal_twap/README.md) 共享基准实现。跨方法代码归 [common](execution/common/)，实验入口按轮次归 [experiments](execution/experiments/)。
- 复核旧结果先按运行编号查清单、源码快照和回执。本地只保存部分运行产物。旧路径保留相对链接，复制时保留链接，源码清单按真实文件去重。
- 第十一轮的 [source_manifest.json](full_model_ood/source_manifest.json) 记录复制来源。子项目的 evaluate.py、market.py、plan9_data.py 包含贵金属适配。阅读报告以本页链接为准，独立项目内保留生成程序及原始交付。
- 本地同步时排除 `.venv/`、`__pycache__/`、`*.pyc` 和 `.DS_Store`。历史快照、冻结清单及运行记录单独按原清单核对，保留原文件。
