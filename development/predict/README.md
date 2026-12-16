# 盘口预测模块

第一轮独立预测与 Oracle 实验见 [plan1.md](../../plan/plan1.md)；第二轮全部 λ 的 Ridge／MLP 接入执行器见 [plan2.md](../../plan/plan2.md)。两轮使用独立入口；第二轮只加载冻结模型，不训练。

[实验方案](../../plan/plan1.md)规定两类可训练模型和一类 Oracle 执行对照。Ridge 和 MLP 共用[特征扫描配置](configs/feature_scan.json)，各方法的说明如下。

- [Ridge](method/ridge/README.md)为每个输入配置拟合六维价格变化。
- [MLP](method/mlp/README.md)在相同输入上学习非线性和特征交互。
- [Oracle + 执行器](method/oracle_executor/README.md)用对齐后的真实未来价格替换预测向量，作为回测对照。

## 输入与输出

- 行情读取项目的 `data/IM/` 和 `data/ETF/`。IM 使用一档盘口，ETF 使用五档盘口。每个品种分别建模。
- 输入按当前、5、15、30、60 秒五块拼接。每块先放以跳计的价差及买一、卖一对数挂量 `log1p(挂量 / 最小下单单位)`，随后按配置顺序放 Imbalance 和 OFI。五档逐档列按一到五档排列。
- 当前 Imbalance 取快照值，历史窗口取按盘口持续时间加权的均值。E1 先对两侧各档挂量加权，再求失衡比例，最后对窗口做时间加权。历史盘口基础量也采用时间加权均值。
- 当前 OFI 取连续行情内相邻有效快照的单次 OFI，历史 OFI 累计 `(t-h, t]` 内的更新。首次更新缺少前序快照时标记无效。缺档、过期盘口和覆盖不足的窗口也应记录有效性。
- 单样本输出 `(6,)`，批量输出 `(N, 6)`。每项为 `(未来中间价 - 当前中间价) / 最小变动价位`。IM 期限为 1、2、4、8、16、32 秒，ETF 为 3、6、12、24、48、96 秒。模型产物同时记录品种、期限及预测值的单位。
- 标签优先取目标时点的有效快照，其次取目标之后第一条有效快照，记录匹配时间及延迟。超容差、跨午休、收盘或异常区间的标签标记无效。用实际匹配时间校验数据切分边界。

## 实验矩阵

ETF 支持 E1 至 E6，IM 支持 E3 和 E5。每组登记 `0.0、0.2、0.4、0.6、0.8` 五个档位衰减参数。第 `k` 档权重为 `exp(-λ * (k - 1))`，`k` 从 1 开始。E1 至 E6 的输入维数依次为 20、40、20、40、25、65。

- ETF 有 30 个 Ridge、30 个 MLP 和 1 个 Oracle 任务，共 61 项。
- IM 有 10 个 Ridge、10 个 MLP 和 1 个 Oracle 任务，共 21 项。
- 设计层面共 60 个模型配置与 1 类 Oracle 对照，按品种展开共 82 项。E3 和 E5 中 `w₁ = 1`，五个衰减值产生相同输入。E2、E4、E6 在分位数变换后对逐档特征加权，公共输入列直接使用分位数变换的输出。

## 首轮训练与评价

[首轮训练配置](configs/first_round_training.json)记录日期切分、采样、预处理及拟合参数，各阶段按交易日期先后排列。

1. 用训练期时间戳误差分布确定各品种、各期限的标签对齐容差。以同品种各组的共同有效样本为基础，要求 60 秒有效历史和六个有效标签。训练集每个交易时段按时间分层抽取至多 1,000 条，每天至多 2,000 条，采样种子为 0。记录筛选和抽样后的索引与样本量。
2. 仅在训练集拟合逐列分位数变换和按品种、期限的标签标准化。常量标签的标准差分母取 1，记录该情况。模型输出还原为价格跳数。
3. 用 2025 年上半年的共同有效样本，以六个标准化目标的平均 MSE 选取模型参数并冻结。独立 Oracle 路线使用 2025 年下半年核对预先固定规则，不等待预测模型，也不选择新的执行参数；两条路线分别冻结后在 2026 年做历史留出评价。
4. 预测按实际期限报告 MSE、MAE、Pearson IC 与相对零变化预测的 MSE 改善。执行在相同父单上报告 `queue` 与 `cross` 口径的 IS、完成率和尾部成本，统计不确定性按交易日成组处理。

容差由 [plan1.md](../../plan/plan1.md) 的训练期检查规则确定，P0 成功后写入配置。六维信号到执行动作的首轮固定规则见 plan1；P0 本身不运行该执行器。

## P0 检查入口

在项目根目录激活独立的 Python 环境，确认 `python` 指向该环境的解释器。

P0 使用以下命令。已经通过的 run_id 不重复执行或覆盖：

```bash
# 在项目根目录执行
python development/predict/run.py preflight --run-id RUN_ID
python development/predict/run.py freeze-alignment --run-id RUN_ID
```

`preflight` 检查依赖、GPU 小矩阵运算、全部 Parquet 的清单／行数／大小／哈希和配置；不读取最终期价格来选择参数。`freeze-alignment` 只扫描训练期盘口，检查时间间隔、标签对齐、完整历史与六标签覆盖，通过接口测试后写入冻结容差和指纹。每个 run_id 独立保存报告，不覆盖已有冻结运行；训练和执行工作需后续单独启动。

## 完整实验入口

在 P0 通过的 RUN_ID 上先运行 `verify` 和 `smoke`。smoke 使用独立的 RUN_ID_smoke，只取每品种训练期最早两个有效日，MLP 最多两轮；其验证样本复用训练日期，仅用于形状、持久化、重载和回放验收，不用于正式模型选择。

```bash
python development/predict/run.py verify --run-id RUN_ID
python development/predict/run.py smoke --run-id RUN_ID
python development/predict/run.py build-prediction-data --run-id RUN_ID
python development/predict/run.py train-predictors --run-id RUN_ID --methods ridge mlp
python development/predict/run.py evaluate-prediction --run-id RUN_ID --split model_validation
python development/predict/run.py freeze-models --run-id RUN_ID
python development/predict/run.py evaluate-prediction --run-id RUN_ID --split final_evaluation
python development/predict/run.py run-oracle --run-id RUN_ID --split execution_validation --fills queue cross
python development/predict/run.py freeze-execution --run-id RUN_ID
python development/predict/run.py run-oracle --run-id RUN_ID --split final_evaluation --fills queue cross
python development/predict/run.py report --run-id RUN_ID
```

上面用 `python` 简写独立环境解释器。预测与 Oracle 命令可在 smoke 通过后并行运行，共享 RUN_ID 下的文件锁与工作任务预算，最大 32 个；每个工作进程 BLAS 单线程。CPU、可用主机内存和参与 GPU 的空闲显存持续记录到 `scheduling/resource_history.jsonl`。最终评价检查冻结文件，不允许用新代码混跑既有模型。

模型登记与别名见 `experiment_registry.json`。变换器共享训练样本拟合结果，模型目录保留其副本与哈希、目标统计、候选结果或 epoch 日志、六维权重和逐日预测。`report` 会核对完整预测、三策略配对、原代码及原始行情哈希，再生成预测报告、执行报告和 `execution_checklist.json`。

## 第二轮：冻结模型接入执行器

入口为 `run_execution.py`，实现位于 `method/model_executor/`。复用源运行 `decoupled_20261205_03` 的 96 个模型，独立回放 160 个登记模型策略；加上 TWAP、off、同特征门槛 Oracle，两个时期及两种撮合口径共 664 个组合。

```bash
python development/predict/run_execution.py preflight --run-id RUN_ID
python development/predict/run_execution.py verify --run-id RUN_ID
python development/predict/run_execution.py smoke --run-id RUN_ID
python development/predict/run_execution.py run --run-id RUN_ID --split execution_validation --fills queue cross
python development/predict/run_execution.py freeze --run-id RUN_ID
python development/predict/run_execution.py run --run-id RUN_ID --split final_evaluation --fills queue cross
python development/predict/run_execution.py summarize --run-id RUN_ID
python development/predict/run_execution.py verify-delivery --run-id RUN_ID
```

使用服务器专用解释器。`run` 包含尚未完成的因果推理准备；不使用第一轮经过未来标签筛选的预测时点。恢复前检查代码、模型与分区哈希，已提交的有效分区可以复用。并行任务共用跨运行文件锁，逐级探测至最多 32 个，CPU 推理不占用 GPU。

本轮产物位于 `runs/model_executor/RUN_ID/`；唯一阅读报告为 [report1.md](../report/report1.md)。等价 λ 各自模拟，核对动作、成交、成本后才共享重复日志引用。首轮产物保持只读。

## 运行产物

首次运行时创建 `runs/<方法>/<配置>/<品种>/<运行编号>/`。配置名沿用方案，例如 `ridge_E1_lambda_0.2`。MLP 的运行编号应能区分种子，例如 `seed_0_run_001`。运行目录保存实际配置、数据与代码版本、样本索引或校验值、对齐规则、输入变换和标签统计量，以及生成的模型、评价指标和报告。Oracle 以 `oracle_executor` 为配置名，记录执行对照结果。
