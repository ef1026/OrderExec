# E5 · Forecast MPC

[决策实现](executor.py) 适用于 ETF，无执行侧拟合。Full 读取当前合法的全部预测，Short 只查 6 秒，两者均在最后一个有效期限后保持预测值不变。使用实成交量和名义 TWAP 进度重规划，跟踪和尾段系数分别为 4、1 tick。

[共享求解器](../common/planning.py) 对非负、等量约束作投影梯度更新。通过全局 KKT 检验的活跃集可提前退出。首槽时长至多为标准间隔的百万分之一或达到 2,000 步时逐一枚举支撑集，找到满足原问题最优性条件的解即停。失败抛出含问题输入的异常。

只将连续首步就近取整为合法新增量，半手向下，返回累计目标。开启 `trace` 后，`continuous_target` 为连续累计目标（份），`tail_qty` 为计划尾量（份），`residual`、`iterations`、`enumerated` 为投影残差、迭代及穷举次数。

在项目根目录运行 `python -m unittest discover -s development/execution/forecast_mpc/tests`，核对小维度活跃集穷举、Full/Short、迟到、临界取整和期限屏蔽。

[第八轮方案 §8](../../../plan/plan8.md) · [执行方法目录](../../../plan/plan8.md#2-并行开发合同与文件归属)
