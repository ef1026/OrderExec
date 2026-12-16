# 第六轮预测实验

[研究方案](../../../../plan/plan6.md) · [运行入口](../../run_plan6.py) · [阶段阅读版及固定交付](../../../report/plan06/README.md)

| 环节 | 文件 |
|---|---|
| 任务登记 | [模型与折](../../common/plan6_registry.py) · [运行清单](../../runs/predict_plan6_20261212_02/registry.json) |
| 样本与训练 | [抽样](../../common/plan6_sampling.py) · [预处理](../../common/plan6_preprocessing.py) · [训练](../../common/plan6_train.py) · [预测](../../common/plan6_predict.py) |
| 核心比较 | [统计](../../common/plan6_core_comparison.py) · [选择规则](../../common/plan6_core_selection.py) · [阶段记录](../../runs/predict_plan6_20261212_02/scopes/core162_01/) |
| 验签与恢复 | [源码清单](../../runs/predict_plan6_20261212_02/code_manifest.json) · [分区存储](../../common/plan6_storage.py) · [报告审计测试](../../tests/test_plan6_report_audit.py) · [维护程序](../../../maintenance/plan6/) |
