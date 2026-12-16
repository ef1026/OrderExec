# E6 · Rollout

[决策实现](executor.py) 适用于 IM、ETF，无执行侧拟合。输入为当前盘口、实际成交、当前合法期限的方向预测和 [E0](../signal_twap/executor.py) 提供的名义累计目标。

IM 枚举全部可行手数，ETF 对零、TWAP 欠量、标准片倍数与剩余量取整去重。逐候选假设首步成交，后续按 E0 名义进度追赶并吸收尾量。用与 E5 相同的[成本函数](../common/planning.py)选出首步，仅输出当前累计目标。下槽重新读取实成交量。开启 `trace` 后，`candidates` 给出各候选新增量和分项成本，`improvement` 为相对基准的代理成本节省（tick）。

在项目根目录运行 `python -m unittest discover -s development/execution/rollout/tests`，核对候选、与 E0/E5 的代理成本关系、部分成交和未来扰动。

[第八轮方案 §9](../../../plan/plan8.md) · [执行方法目录](../../../plan/plan8.md#2-并行开发合同与文件归属)
