# E2 · Alpha-AC

[决策实现](executor.py) 已接入 [ScheduledIOC](../signal_twap/executor.py)，执行侧无需训练。IM 枚举剩余手数逆推，ETF 使用[共享求解器](../common/planning.py)。固定规模系数 1，库存风险系数 0.01，均以 tick 计。

输入为当前盘口、实际成交与当前合法期限的方向预测。只下发累计首步目标。缺信号回到可行 TWAP，真实成交与收尾由统一回放决定。开启 `trace` 后，`p/w/x/r` 分别记录累计预测、窗口长度倍数、各节点计划量与节点后余量，后两项为父单比例。`cost` 分列价差、漂移、规模与风险。

在项目根目录运行 `python -m unittest discover -s development/execution/alpha_ac/tests`，核对零风险解析解、库存风险敏感性、漂移恒等式、买卖镜像与 IM 穷举。

[第八轮方案 §5](../../../plan/plan8.md) · [执行方法目录](../../../plan/plan8.md#2-并行开发合同与文件归属)
