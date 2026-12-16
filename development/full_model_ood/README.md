# OrderExec：tick 级订单执行算法评价

用 IM 主力合约和中证 1000 ETF（512100.XSHG）的 tick 数据，离线比较执行算法。基线是目前在用的 TWAP 和 BestLimit，以及按线上并行对照的 ridge_15s 重训的 Ridge。

## 1. 什么是订单执行

![什么是订单执行](docs/what.svg)

策略给出一个**父单**（方向、数量、时限），执行算法把它拆成**子单**发出去，直到做完。

## 2. 和策略怎么协作

![协作](docs/collaboration.svg)

接口只有父单和成交回报。策略不关心盘口，执行不改方向和数量，所以执行算法可以单独研究、单独替换。

## 3. 目的是什么

![目的](docs/purpose.svg)

执行慢了少付价差，但价格可能跑掉；执行快了价格确定，但要付价差和冲击。算法的工作是在时限内找到合适的平衡。

## 4. 评价标准

![评价](docs/evaluation.svg)

| 指标 | 含义 |
|---|---|
| `is_bps` / `is_ticks` | IS：含未成交部分的补齐成本，不含手续费；正数为吃亏 |
| `is_net_bps` | 加上手续费（IM 0.23 bp；ETF 0.5 bp 为假设）。未区分平今费率 |
| `vs_twap_bps` / `vs_vwap_bps` | 相对窗口内市场时间加权中间价 / 市场成交均价 |
| `is_std_bps`、`is_p95_bps`、`is_cvar95_bps` | 单笔波动；最差 5% 的门槛；最差 5% 的平均 |
| `fill_rate`、`completed`、`sweep_share` | 成交比例；全部做完的父单比例；靠收尾吃单完成的比例 |
| `maker_share`、`spread_bps` | 挂单成交比例；成交当刻相对中间价付出的价差（负 = 赚价差） |
| `markout5_bps` | 成交 5 秒后中间价的有利变动；负 = 被逆向选择 |
| `diff_bps`、`win_rate` | 同一父单上与基准（第一个算法）的 IS 差、更省的比例（不计打平） |
| `is_t_day`、`diff_t_day` | 按交易日聚类的 t 值。同一天的窗口相互相关，不能当独立样本 |

注意：每个窗口买卖各做一次，市场漂移在平均值里抵消，所以 `is_bps`、`vs_twap_bps`、`vs_vwap_bps` 的**均值**几乎相同。区别在单笔波动（`is_std_bps` 与 `vs_twap_std_bps`）。

## 5. 怎么用

![流程](docs/pipeline.svg)

```bash
source .venv/bin/activate          # 依赖见 requirements.txt
python evaluate.py --minutes 1 2 5 10 30      # 全样本，64 进程约 40 秒
python viz.py --compare cross                 # 测试集报告 results/queue/report.html；--split all 看全样本
python algos.py --seed 0                      # 重训 Ridge，约 2 分钟
```

| 文件 | 作用 |
|---|---|
| `evaluate.py` | 读数据、预处理、切父单、逐 tick 撮合、指标与汇总 |
| `algos.py` | 执行算法：TWAP、BestLimit、Ridge，以及写新算法用的基类 |
| `viz.py` | 画图、`report.html`、单笔回放 |
| `data/export.py` | 一次性数据导出（依赖本机 IMLab 和行情服务），平时不用 |

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--minutes` | 2 | 执行窗口，可多个，可为小数 |
| `--algos` | `twap bestlimit ridge` | 第一个为基准；可带参数，如 `bestlimit:interval=5,ttl=5` |
| `--symbols` / `--start` / `--end` | 全部 | 品种、起止日 |
| `--quantity` | `IM=5 ETF=1000000` | 父单数量 |
| `--stride` / `--skip-open` | max(窗口, 5) / 5 | 窗口间隔、每个时段开头跳过的分钟数 |
| `--fill` | `queue` | 挂单怎样算成交，见第 6 节 |
| `--tag` | 同 `--fill` | 结果目录名 |
| `--latency-ms` / `--cancel-ms` | 500 / 500 | 报单、撤单延迟 |

写新算法：在 `algos.py` 里加一个类，`decide()` 返回一张子单或 `None`。

```python
@register
class Imbalance(Algo):
    """示例：盘口偏向不利方向时吃单，否则挂单。"""
    name = "imbalance"

    def __init__(self, interval=15.0, ttl=15.0, urgent=0.2, threshold=0.5):
        super().__init__(interval, ttl, urgent)
        self.threshold = threshold

    def decide(self, state):
        if not state.opposite or not state.same:
            return None
        if self.is_urgent(state):
            return self.sweep(state)
        if (state.tick.imbalance or 0) * state.order.sign > self.threshold:
            return Child(self.slice_due(state), state.opposite[0][0], "IOC", "cross")
        return Child(self.slice_due(state), state.same[0][0], "GTC", "rest")
```

```bash
python evaluate.py --algos twap bestlimit imbalance:threshold=0.6 --tag try1 && python viz.py --tag try1
```

`decide()` 只能用 `state` 里的当前信息；需要滚动特征时在 `observe()` 里累积、在 `reset()` 里清空，需要批量预测时用 `prepare()`（参考 `Ridge`）。

## 6. 撮合假设

每个父单独立逐 tick 回放，报撤单延迟 500 ms，吃单按盘口价成交，挂单一律按自己的挂单价成交。
挂单怎样算成交有 `queue`（默认）和 `cross` 两种口径，用 `--fill` 选，定义见第 7 节。

## 7. 基线结果

2026-01-01 至 2026-11-30（测试集，219 个交易日），2 分钟窗口的平均 IS（bp，越小越好），完整结果见 `results/queue/report.html`。

表头的两列是“挂单怎样算成交”的两种口径，真实水平应在两者之间：

- **`queue` 排队**（偏乐观）：市场在我的价位成交的量，先扣掉排在我前面的量，再轮到我；对手价打到我的价也算。
- **`cross` 穿价**（偏悲观）：只有对手价打到我的价才算。

**IM**（5 手）

| 算法 | `queue` 排队 | `cross` 穿价 |
|---|---:|---:|
| TWAP | 0.77 | 0.77 |
| BestLimit | 0.71 | 0.98 |
| Ridge | 0.69 | 0.93 |

**ETF**（100 万份）

| 算法 | `queue` 排队 | `cross` 穿价 |
|---|---:|---:|
| TWAP | 2.47 | 2.47 |
| BestLimit | 2.71 | 3.15 |
| Ridge | 2.44 | 2.85 |

IM：Ridge 比 BestLimit 省 0.02–0.05 bp，比 TWAP 便宜还是贵取决于口径。ETF：Ridge 比 BestLimit 省 0.26–0.31 bp，排队口径下与 TWAP 打平，穿价口径下仍比 TWAP 贵。

Ridge 的 IM、ETF 各一个模型，存于 `data/ridge_im_etf.joblib`，种子 0：2022-07-22 至 2024-12-31 训练，2025 年从 54 组里选参（两种口径平均 IS 最低），2026 年测试。
TWAP 和 BestLimit 的 2026 年结果此前已看过，测试集对它们不是全新数据。

## 8. 数据

`data/IM`（主力合约，一档）和 `data/ETF`（512100，五档）每个交易日一个 parquet，各 1,056 天（2022-07-22 至 2026-11-30），清单见 `data/manifest.csv`，静态导出，用 `data/export.py` 更新。
到达时没有双边盘口的窗口（如涨跌停）会跳过；ETF 2022-09-02 源数据残缺。
