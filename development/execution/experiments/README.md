# 执行实验入口

| 实验 | 运行入口 | 配套文件 |
|---|---|---|
| Oracle 自适应 TWAP | [run.py](oracle_twap/run.py) | [信号](oracle_twap/signals.py) · [报告](oracle_twap/reporting.py) |
| 第三轮固定参数 | [model_run.py](plan3/model_run.py) | [信号提供器](../../predict/method/signal_twap/provider.py) |
| 第四轮参数扫描 | [sweep_run.py](plan4/sweep_run.py) | [统计](plan4/sweep_analysis.py) · [测试](plan4/tests/test_sweep.py) |
| 第五轮局部扫描 | [local_run.py](plan5/local_run.py) | [统计](plan5/local_analysis.py) · [测试](plan5/tests/test_local.py) |
| 第八轮多方法对照 | [run.py](plan8/run.py) | [配置](plan8/config.json) · [统计](plan8/analysis.py) |
| 第九轮联合实验 | [run.py](plan9/run.py) | [运行与恢复](plan9/README.md) · [统计](plan9/analysis.py) |
| 第十轮组合选优 | [run.py](plan10/run.py) | [来源校验](plan10/contract.py) · [报告](plan10/report.py) |
| 第十一轮独立复现 | [独立项目](../../full_model_ood/development/execution/experiments/plan11/) | [方案](../../full_model_ood/plan11.md) |

执行方法仍在 [execution](../) 下各自维护。旧路径保留兼容链接，勿从两套包名重复导入。第八、九轮清单直接登记了 [experiment.py](../experiment.py)，它与第四、五轮测试的原件仍位于旧路径。历史复现按相应运行的源码快照和清单核对。

从项目根检查历史指标与策略合同可运行以下命令。第二条是第一条中 TWAP 用例的兼容性复核。

```bash
python -B -m unittest development.execution.tests.test_sweep development.execution.tests.test_local development.execution.tests.test_signal_twap development.execution.tests.test_model_signal_twap
python -B -m unittest discover -s development/execution/signal_twap/tests
```
