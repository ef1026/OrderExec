# 第九轮季度样本外预测

[研究方案](../../../../plan/plan9.md) · [预测接口](../../run_plan9.py) · [调度与恢复](../../../execution/experiments/plan9/README.md) · [研究报告](../../../report/plan09/README.md)

| 环节 | 文件 |
|---|---|
| 七个训练折与评价快照 | [日期及样本](../../common/plan9_data.py) · [调度](../../../execution/experiments/plan9/forecast.py) |
| 折内拟合与预测 | [拟合](../../common/plan9_fit.py) · [冻结与推理](../../common/plan9_predict.py) · [接口测试](../../tests/test_plan9_predict.py) |
| 运行记录 | [来源清单](../../runs/predict_plan9_20261213_01/manifest.json) · [各折选择](../../runs/predict_plan9_20261213_01/selections/) · [冻结记录](../../runs/predict_plan9_20261213_01/freeze.json) |
