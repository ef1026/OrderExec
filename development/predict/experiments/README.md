# 预测实验入口

| 研究 | 入口 | 配置、实现和记录 |
|---|---|---|
| 第一轮独立预测 | [run.py](../run.py) | [训练配置](../configs/first_round_training.json) · [输入扫描](../configs/feature_scan.json) · [Oracle 执行对照](plan1/oracle_executor/experiment.py) |
| 第二轮冻结预测接入 | [run_execution.py](../run_execution.py) | [执行配置](../configs/model_execution.json) · [模型执行器](plan2/model_executor/core.py) |
| 第三至五轮信号接口 | [provider.py](plan3/signal_twap/provider.py) | [首次接入](../../execution/experiments/plan3/model_run.py) · [网格扫描](../../execution/experiments/plan4/sweep_run.py) · [局部扫描](../../execution/experiments/plan5/local_run.py) |
| [第六轮跨模型比较](plan6/README.md) | [run_plan6.py](../run_plan6.py) | [实验登记](../common/plan6_registry.py) · [阶段交付](../../report/plan06/README.md) |
| [第九轮季度样本外预测](plan9/README.md) | [run_plan9.py](../run_plan9.py) | [调度入口](../../execution/experiments/plan9/forecast.py) · [折与日期](../common/plan9_data.py) |

第一、二轮通过脚本目录导入模块。第六、九轮通过 `development.predict` 下的相对导入加载。源文件和入口保留原位，以兼容已有命令、源码递归登记和预测器验签。上表中的三个早期执行接口目录均为导航链接。

新预测方法放在 [method](../method/)，公共实现放在 [common](../common/)，运行记录放在 [runs](../runs/)。第十一轮使用[独立的贵金属实现](../../full_model_ood/development/execution/experiments/plan11/predict.py)。
