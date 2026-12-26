# OrderExec · Tick 级订单执行研究

**同一笔订单，换一种下单方式，能省多少成本？** OrderExec 逐 tick 回放历史盘口，比较不同算法如何拆单、报价和成交。项目重点研究近端策略优化（PPO）能否利用短期价格预测，在按时完成订单、控制尾部风险的前提下，比按时间均匀拆单的 TWAP 更省钱。

[项目背景](#1-什么是订单执行) · [实验效果](#5-实验效果) · [在线模拟盘](#在线模拟盘) · [快速使用](#6-快速使用) · [代码位置](#7-代码位置)

## 1. 什么是订单执行

![什么是订单执行](docs/assets/what.svg)

策略给出一个**父单**（方向、数量、时限），执行算法把它拆成**子单**发出去，直到做完。

## 2. 和策略怎么协作

![协作](docs/assets/collaboration.svg)

接口只有父单和成交回报。策略不关心盘口，执行不改方向和数量，所以执行算法可以单独研究、单独替换。

## 3. 目的是什么

![目的](docs/assets/purpose.svg)

执行慢了少付价差，但价格可能跑掉；执行快了价格确定，但要付价差和冲击。算法的工作是在时限内找到合适的平衡。

## 4. 评价标准

![评价](docs/assets/evaluation.svg)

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

## 5. 实验效果

### 离线回测

#### 两分钟基线对比

[基线回测](evaluate.py)在每个有效窗口分别模拟买入和卖出。TWAP 按时间拆单，主动成交。BestLimit 先挂在同侧最优价，临近截止时主动收尾。Ridge 在此基础上加入短期价格预测，预期价格向不利方向移动时可以提前成交。

**挂单能否成交，会改变算法排名。** 穿价撮合（`cross`）要求对手报价触及或越过挂单价。排队撮合（`queue`）还允许同价成交量先消耗排在前面的数量，再成交自己的挂单。

下表是 2026 年 1 月至 11 月共 219 个交易日的测试结果。每笔父单（也称母单）限时 2 分钟，报单和撤单延迟各 500 毫秒。表中数值为平均执行成本（IS），单位是基点（1 bp = 0.01%），**越低越好**。

| 品种与母单数量 | 撮合方式 | TWAP | BestLimit | Ridge |
| --- | --- | ---: | ---: | ---: |
| IM · 5 手 | [排队](results/queue/summary.csv) | 0.77 | 0.71 | **0.69** |
| IM · 5 手 | [穿价](results/cross/summary.csv) | **0.77** | 0.98 | 0.93 |
| ETF · 100 万份 | 排队 | 2.47 | 2.71 | **2.44** |
| ETF · 100 万份 | 穿价 | **2.47** | 3.15 | 2.85 |

以中证 1000 股指期货（IM）为例，Ridge 在排队撮合下比 TWAP 低 0.08 bp，在穿价撮合下却高 0.16 bp。后续研究因此同时检验两种撮合假设。

[IM 单笔回放](results/queue/example_IM.png) · [ETF 单笔回放](results/queue/example_ETF.png) · [撮合假设对比图](results/queue/sensitivity.png) · [完整基线报告](results/queue/report.html)（下载后用浏览器打开）

#### PPO 能否降低成本

PPO 根据盘口、剩余时间、未成交量和短期价格预测调整执行节奏。例如，买单进度落后，且预测价格将上涨时，算法可以提前买入。每次决策后，模拟器用实际成交量更新剩余数量。训练时，策略根据同一笔父单相对普通 TWAP 的成本差学习。

[第 9 号报告](development/report/report9_summary.md)先用 60 个交易日选出 37 项配置，锁定名单后，再用 219 个交易日做历史复核。每项配置都要在验证和复核两期、所有训练种子和两种撮合下同时满足四个条件，**平均成本下降、最差 5% 订单的平均成本不升、完成率不降、未成交量不增**。

**3 项配置通过复核，均为中证 1000 ETF（512100）。** 每笔交易 100 万份，限时 96 秒。表中节省按普通 TWAP 的 IS 减去 PPO 的 IS 计算，**正值代表节省**，与第 4 节的 `diff_bps` 符号相反。

| 预测方法 | PPO 如何执行 | 训练日数 | 平均节省（bp） | 节省的 95% 区间（bp） |
| --- | --- | ---: | ---: | ---: |
| 分期限选模 | 动态选择自适应 TWAP 参数 | 425 | **0.2208** | 0.1964–0.2462 |
| 分期限选模 | 调整 TWAP 补单量 | 183 | 0.2094 | 0.1932–0.2260 |
| 岭回归 | 调整 TWAP 补单量 | 244 | 0.1991 | 0.1818–0.2170 |

IM 每笔交易 5 手，限时 32 秒，普通 TWAP 完成了全部 20,116 笔订单。在排队撮合下，1,182 条使用价格预测的策略降低了平均成本，其中 1,170 条的尾部成本、完成率或未成交量至少有一项变差。最终没有 IM 组合通过全部要求。

### 阅读顺序

| 研究问题 | 报告与结论 |
| --- | --- |
| 价格预测怎样影响下单？ | [Report 9 · ETF 与股指期货](development/report/report9.md) 对比固定规则和学习策略。[PPO 附录](development/report/report9_append_ppo.md)用一笔父单解释状态、动作和奖励。 |
| 换一批交易日，优势还能保留多少？ | [Report 10 · 组合选优检验](development/report/report10.md) 将历史复核期的交易日分成两组，做 252 次切分。在一组中选出成本最低的组合，换到另一组后，ETF 保留了 97.3% 的平均成本优势，IM 保留了 81.6%。 |
| 同样的方法能用于黄金和白银吗？ | [Report 11 · 贵金属期货](development/report/report11.md) 分品种重训，每笔 5 手、限时 32 秒。在验证期选定训练长度的配置中，黄金 6 项均未通过复核，白银 46 项中有 7 项通过，均由 PPO 动态选择 TWAP 参数。[选优检验](development/report/report11_pbo.md)另对每个品种的 133 个组合检验排名稳定性。 |

### 在线模拟盘

**黄金期货（AU）同信号纸面撮合。** 在 500 万元模拟盘中，PPO 和 TWAP 接收同一组线上策略信号。PPO 根据盘口、价格预测和执行进度，决定等待、挂单还是主动成交。配对成功的 **16 对母单**中，两组各成交 **19 手**。PPO 较 TWAP 共节省 **400 元**，折合单边 **0.27 bps**，平均每手节省 **1.05 tick**。

![黄金期货纸面撮合。PPO 较 TWAP 单边节省 0.27 bps。16 对母单中 10 对成本更低、2 对持平、4 对更高。成本不高于 TWAP 的占 75.0%，含近似被动成交的被动成交率为 36.8%。](docs/assets/au-paper-trading.svg)

PPO 限时 60 秒，TWAP 限时 30 秒。结果包含执行时长差异的影响，部分记录由行情回放补齐。该样本与上面的黄金历史复核分开统计，模拟结果不代表实盘收益。

[查看逐日运行日志、母单配对规则和年化换算](docs/notes/au-paper-trading.md)

## 6. 快速使用

### 没有行情也能试跑

使用 Python 3.13 和 Git LFS。下面的测试用模拟盘口验证自适应 TWAP 的决策逻辑，无需准备行情或训练模型。

```bash
git lfs install
git clone https://github.com/ef1026/OrderExec.git
cd OrderExec
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy polars pyarrow pandas
python -m unittest development.execution.signal_twap.tests.test_signal_twap
```

### 用自己的行情回测

![行情按日存放，evaluate.py 调用 algos.py 逐 tick 回放，将逐单明细与汇总表写入 results，viz.py 生成报告](docs/assets/pipeline.svg)

以下示例只用 TWAP 和 BestLimit，无需训练模型。先按 [`load_day` 的字段要求](evaluate.py#L95)准备 `data/IM/YYYY-MM-DD.parquet`，每个交易日一个文件。仓库提供图表和汇总结果，未附原始行情和基线 Ridge 模型。

```bash
python -m pip install matplotlib
python evaluate.py --symbols IM --algos twap bestlimit --minutes 2 --fill queue --tag im_queue_demo
python evaluate.py --symbols IM --algos twap bestlimit --minutes 2 --fill cross --tag im_cross_demo
python viz.py --tag im_queue_demo --compare im_cross_demo --split all
```

打开 `results/im_queue_demo/report.html` 查看两种撮合下的成本和单笔回放。每组结果还包含逐单明细 `parents.parquet` 和汇总表 `summary.csv`。重复运行请换用新的 `--tag`，避免覆盖原有结果。

## 7. 代码位置

| 任务 | 入口 |
| --- | --- |
| 修改基线拆单规则 | [algos.py](algos.py) 中继承 `Algo`，用 `@register` 注册，在 `decide()` 中返回子单或等待 |
| 检查撮合、延迟与指标 | [evaluate.py](evaluate.py) 中的 `simulate()`、`measure()` 和 `summarize()` |
| 绘制单笔回放和报告 | [viz.py](viz.py) |
| 查看 PPO 如何决策 | [动态选择 TWAP 参数](development/execution/ppo_adaptive_twap/README.md) · [调整补单量](development/execution/ppo_residual/README.md) · [选择挂单、吃单或等待](development/execution/ppo_maker_taker/README.md) |
| 追踪研究实验 | [研究索引](development/README.md) · [预测实验](development/predict/experiments/README.md) · [执行实验](development/execution/experiments/README.md) · [黄金与白银独立复现](development/full_model_ood/README.md) |
