# E1 · Adaptive TWAP

适用品种为 IM、ETF。用单期限价格信号修正累计目标，普通阶段发送对手一档 IOC。

实现见 [executor.py](executor.py) 中的 `SignalTWAP`，父类 `ScheduledIOC` 同时提供 [E0 基准](../twap/README.md)。[config.json](config.json) 仅用于早期 Oracle 扫描。方法测试位于 [tests/](tests/)，从项目根执行 `python -m unittest discover -s development/execution/signal_twap/tests`。

**验收**　验证整数目标、零信号回退、买卖方向、窗口内追补和固定收尾。

[第八轮方案 §4](../../../plan/plan8.md) · [执行方法目录](../../../plan/plan8.md#2-并行开发合同与文件归属)
