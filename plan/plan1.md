# 解耦实验执行计划：独立预测评价、Oracle 执行与 TWAP 对照

## 0. 任务与授权边界

本计划将首轮工作分为两个并行工作流，交付三个结果：

1. **A：独立预测评价**。训练并评价 Ridge／MLP，只用预测指标选择模型，回答预测是否准确。
2. **B：Oracle + 执行器**。不依赖 A 的模型，使用真实未来价格信号检验固定执行器的表现。
3. **C：Oracle 与 TWAP 的配对比较**。由 B 的同一次回测生成，不另造行情、母单或撮合环境。

本轮不把 Ridge／MLP 接入执行器，不使用执行成本选择预测模型，不新增其他模型、输入组或消融扫描。Oracle 结果不反馈到本轮预测目标、输入组或训练超参数中。

本次写入计划不表示训练或回测已经开始。后续用户指派“执行本计划”时，可按本文阶段实施；若只指派某个任务，则仅实施该任务及其明确的前置工作。所有 agents 先读根目录 `AGENTS.md` 和本文。本文件 `plan1.md` 为第一轮历史执行计划；第二轮真实预测接入执行器以 `plan2.md` 为准。

输入、模型和训练设置见[预测模块说明](../development/predict/README.md)及[首轮训练配置](../development/predict/configs/first_round_training.json)。本计划进一步明确并冻结首轮标签容差确定方法、六维 Oracle 动作规则和对照方法，属于为执行补齐的首轮设计选择，不宣称这些选择已经过实验验证。后续实现不得自行扩展搜索范围。若实际数据、配置或代码与本文冲突，按 AGENTS.md 暂停受影响工作，提交事实及待决事项，不静默替换方案。

## 1. 已核对的代码与现状

- `algos.py`：`Algo`、`Child`、`Twap`、`BestLimit`、旧 `Ridge` 和旧训练入口。
- `evaluate.py`：行情读取、`Order`、`State`、`Sim`、`build`、`simulate`、`measure`、汇总及旧命令行入口。
- `development/predict/configs/feature_scan.json`：六组输入、五档衰减、分品种期限及 MLP 结构。
- `development/predict/configs/first_round_training.json`：时间切分、采样和训练参数；当前标签容差为 null。
- `development/predict/method/{ridge,mlp,oracle_executor}/`：已有说明文档，目前尚无本计划所需的新训练与执行实现。
- 根目录 `.venv/bin/python` 当前链接到另一台机器的 Linux 路径，不可直接假设可用。先验证本机解释器与依赖，禁止直接运行旧训练入口覆盖已有模型。
- 当前依赖文件未声明 PyTorch，本计划允许在 development 的专用环境增加 PyTorch，用于 MLP；不得借此升级或改动原环境。

旧 `Ridge` 采用旧特征和旧标签，不能作为本轮六输出训练入口。原 `Ridge._cache` 的键不足以区分新实验，不能复用。原行情加载会过滤并重新排序档位，不能直接从压缩后的盘口重建五档原始特征。

原 `simulate` 同时只允许一张在途或活动子单，存在活动订单时不调用 `decide`。挂单撤单只由 TTL、紧急阶段或截止触发。首轮沿用这一行为，不新增信号驱动撤单。

## 2. 文件范围与任务分工

后续代码、配置、测试和产物全部放在 `development/`，原始行情只读。以下为明确允许新增或修改的文件范围；可在这些目录内按职责拆分必要文件，但不能增加本计划外的方法：

- 共享基础：`development/predict/common/`，负责原始行情特征读取、时间索引、标签、样本清单、输入变换、产物接口和预测指标。
- 配置：现有 `development/predict/configs/feature_scan.json`、`first_round_training.json`；新增 `alignment_policy.json`、`oracle_execution.json`。
- 模型：`development/predict/method/ridge/`、`mlp/`，负责各自拟合、推理、评价。
- 执行：`development/predict/method/oracle_executor/`，负责 Oracle 信号适配、固定执行器、回测包装和 TWAP 配对报告。
- 统一入口：`development/predict/run.py`。
- 验证：`development/predict/tests/`。
- 新环境：`development/requirements.txt`、可选专用 `development/.venv/` 和冻结的依赖清单。
- 文档：上述 development 模块现有 README，更新实际命令及产物位置。
- 运行产物：`development/predict/runs/`，每次新建 run_id，禁止覆盖旧模型或结果。

不修改根目录 `algos.py`、`evaluate.py`、`requirements.txt`、既有 `data/`、`results/`、模型文件或撮合规则。通过导入原模块、增加独立算法类及 development 包装运行器复用撮合。若必须改动保护范围才能继续，先说明原因并等待用户决定。

如采用并行 agents：共享基础负责人独占 common、共享配置和 run.py；预测负责人负责 ridge、mlp、预测评价；执行负责人负责 oracle_executor 与配对报告。共同文件由负责人整合，其他 agent 通过接口约定交付，不互相覆盖。集成负责人运行验收并汇总两个报告。

## 3. 并行关系与阶段门槛

### P0：环境与共享时间规则

1. 只读检查 Python、依赖、设备、可用内存、行情路径、日期覆盖和配置一致性。
2. 建立 development 独立环境，安装并冻结实际依赖版本。沿用 `scikit-learn==1.9.1`；PyTorch 选择与本机 Python／设备兼容的稳定版本并记录精确版本。安装失败、版本不可得或读取数据异常时暂停，不自动降低版本。
3. 核对完整数据清单；记录 ETF 2022-09-02 数据残缺及训练期异常日。通过统一有效性规则处理，不根据收益挑选日期。
4. 仅用训练期数据生成时间间隔、标签对齐与缺失报告，冻结 alignment_policy.json。
5. 验证共享标签接口及因果数据接口，生成不可变配置指纹。

P0 通过后，A 和 B 并行。B 不等待特征矩阵、Ridge、MLP 或预测排行榜；只依赖共享时点标签和固定的当前／历史有效性规则。C 是 B 的必交付报告。

A 的顺序为特征与公共索引 → 变换器 → 模型拟合 → 模型验证选择 → 冻结 → 最终预测评价。

B 的顺序为固定 Oracle 规则实现 → 基线与因果边界验证 → 执行验证期回放 → 冻结运行清单 → 最终回放 → TWAP 配对报告。执行验证期只核对预先规定规则，不在首轮搜索新执行参数。

最终数据结果开启前保存配置、数据清单和代码指纹。已有 2026 基线结果曾被查看，应将本轮 2026 结果表述为历史留出评价，不声称完全未见数据。

## 4. 共享时间、数据与标签合同

### 4.1 时间和预测目标

所有期限单位为秒；存储与匹配时间使用 int64 纳秒。保留原代码将北京时间无时区时间戳编码为整数的口径，不混入另一种 UTC 转换。

- IM：tick=0.2、lot=1，期限 `[1,2,4,8,16,32]`。
- ETF：tick=0.001、lot=100，期限 `[3,6,12,24,48,96]`。
- 两类模型单样本输出 `(6,)`，批量 `(N,6)`；输出单位为价格跳数。
- 历史输入窗口固定 `[0,5,15,30,60]`，不增加 96 秒或 120 秒历史输入。

样本键采用 `(symbol, contract, day, session_id, timestamp_ns)`。同一时间戳按原始 `seq` 排序保留最后一条；不允许重复样本键。

### 4.2 行情有效性与历史窗口

预测特征从原始 `b1..b5/a1..a5` 及挂量按原档位读取。有效档位要求价格有限且大于零、数量大于零；五档完整性要求原始五档齐全、买价严格递减、卖价严格递增且买一不高于卖一。不能将二档移为一档或用零补缺档。

IM 检查一档；ETF 预测组共同样本检查五档。Oracle 基础信号仅需有效一档，不人为依赖五档特征。共同需要的一档中间价必须与原模拟器在相同快照上的中间价一致；不一致则标记无效并记录原因。

沿用旧特征的过期尺度作为首轮历史状态有效期：IM 2 秒、ETF 4 秒。相邻原始快照间隔超过该值视为连续区间中断；遇无效盘口或跨交易时段也中断。不能跳过中间的无效快照再计算跨缺口 OFI。

历史均值使用分段常值、按持续时间积分；仅积分当时已到达的盘口状态，任何状态最多保持上述有效期。当前块按 t 的盘口取值；历史 `(t-h,t]` 内要求完整有效覆盖，不能将不完整覆盖除以实际覆盖时长冒充完整窗口均值。OFI 当前值来自同一区间相邻快照，历史量累计 `(t-h,t]` 的更新。

无完整 60 秒历史时，A 不产生有效训练样本；B 的信号开关使用相同的 60 秒一档历史就绪规则，未就绪则回退原 BestLimit。该就绪规则只依赖过去，不需要预先构建 A 的全部特征。

### 4.3 标签对齐及容差的确定算法

对每个品种、每个期限，以当前有效一档快照 t 为起点，目标为 t+h，使用同一连续区间内第一条时间戳大于等于目标的有效一档快照，实际时间为 tau。精确匹配的延迟为零；不跨午休、收盘、异常区间或日期边界寻找标签。

为了让 agent 无需猜测 null 参数，本轮规定如下训练期确定规则：

1. 使用 2022-07-22 至 2024-12-31 的全部合格锚点，计算同区间匹配延迟 `d=tau-(t+h)`。
2. 按 `(symbol,horizon)` 计算延迟 P50、P90、P95、P99、最大值、精确匹配率和无匹配率；百分位用 nearest-rank，即排序后的 `ceil(p*n)-1` 元素。
3. 冻结容差 `epsilon=min(P99(d), 0.1*h)`，先以整数纳秒实现。若 P99 为零，则只接受精确匹配。10% 上限为本轮预设的期限偏差限制，不是市场事实或最优阈值。
4. 标签有效要求 `0 <= d <= epsilon`，实际 tau 位于所属数据切分内；保存容差前后样本保留率和重复目标快照率。
5. 某期限无候选、筛选后无有效样本或数据检查出现异常时暂停。保留率低不能自行放宽阈值，应在报告中明确列出并按项目规则提交处理。

将 12 个容差及估计区间、方法、统计量写入 alignment_policy.json，填入 first_round_training.json 的容差映射。验证期和最终评价只读取冻结值，不重新估计。该配置同时供 A 和 B 使用。

标签 `y_h=(mid(tau)-mid(t))/tick`。不要把按近邻观测得到的标签称为精确时刻的真实价格。不得对未来价格插值或取区间均价。价格更新不等间隔时，相邻输出可以引用同一快照，保留并报告，不人为制造不同标签。

### 4.4 接口与隔离

标签记录至少包含样本键、`horizons_seconds[6]`、`target_time_ns[6]`、`matched_time_ns[6]`、`alignment_delay_ns[6]`、`target_ticks[6]`、`valid_mask[6]`、无效原因。缺失值保存 NaN／明确掩码，不填零。

普通模型推理接口仅输入截至 t 的特征和已冻结变换器，返回期限和预测跳数；禁止接收未来标签、tau 或其有效性。

Oracle provider 是唯一明确允许读取未来中间价的模块。它向执行器提供六维信号和 Oracle 可用掩码，不提供未来盘口量、成交量、成交结果或最优动作。未来字段不得进入普通 State、特征生成、TWAP 或信号关闭模式。

## 5. A：独立预测评价的完整执行步骤

### A1. 数据切分与样本

- train：2022-07-22～2024-12-31。
- model_validation：2025-01-01～2025-06-30。
- execution_validation：2025-07-01～2025-12-31，A 不使用该区间选择模型，也不将其并回训练。
- final_evaluation：2026-01-01～2026-11-30。

ETF 支持 E1～E6，维度依次 20、40、20、40、25、65；IM 仅 E3、E5。五个 lambda 为 0、0.2、0.4、0.6、0.8；每个品种各组和 lambda 使用共同有效样本键，要求完整历史和六个标签全部有效。

每个交易时段按墙钟时间均分为 1,000 个区间，每个非空区间随机取一条共同有效样本；少于 1,000 条则全部保留。空区间不从其他区间补抽，不重复补足；每天最多 2,000 条。种子 0，并由品种、日期、时段组成稳定 seed 序列，禁止使用 Python 随机 hash。模型种子不能改变样本。

验证和最终预测评价使用全部共同有效样本，分日批处理，不抽成训练规模。保存每一天过滤前、有效后、共同索引后及采样后的数量。训练样本索引只生成一次供所有配置复用。

### A2. 特征计算与缩放

严格使用[预测特征实现](../development/predict/common/features.py)中的基础量、Imbalance、逐档 OFI 公式及列顺序。E1 的 lambda 在原始挂量汇总时应用，再时间加权；E2／E4／E6 的 lambda 在逐列分位数变换后乘到对应档位列；公共三列不乘权重。E3／E5 的 lambda 等价配置保留登记，可引用同一次计算。

输入：`QuantileTransformer(n_quantiles=256, output_distribution='normal', random_state=0, subsample=10000)`，仅训练期拟合，对应 Ridge／MLP 共用已保存实例。若训练样本不足以满足设定拟合条件，应报告，不静默变更配置。

目标：按品种、期限从公共训练样本计算 mean 与总体 std（ddof=0）；常量目标分母取 1 并记录。全部输入组共享该统计量。训练标准化目标，输出恢复价格跳数。无效数据过滤后不做 99% 标签截尾。

### A3. Ridge

拟合带截距的六输出 Ridge，截距不正则化。扫描 `rho=[1e-6,1e-5,1e-4,1e-3,1e-2]`，按 `alpha=N_train*rho` 转换，追加 alpha=20 并去重。六个输出共用该配置的 alpha，各自具有系数。

用 model_validation 的六目标平均标准化 MSE 选每个配置的 alpha，完全并列选更大 alpha。保存所有候选得分、最佳模型与预测。禁止按最终集或执行结果选择 alpha；不使用旧 joblib 冒充新六维模型。

### A4. MLP

结构 `d → Linear(64) → ReLU → Linear(32) → ReLU → Linear(6)`，float32，输出无激活。

- AdamW：lr=1e-3、betas=(0.9,0.999)、eps=1e-8。
- 仅权重矩阵 weight_decay=1e-4，偏置为零衰减。
- Batch=2048，保留最后不满批，训练集每轮打乱。
- 最多 50 epochs，验证损失为对全部样本及六个标准化目标平均的 MSE。
- 验证损失严格改善则保存；连续 5 轮无改善停止，恢复最佳权重。相同得分保留较早 checkpoint。
- seeds=0、1、2；固定 Python、NumPy、PyTorch 相关种子并记录设备和确定性设置；不在不同配置中随意切换精度或设备。
- 不添加 Dropout、BatchNorm、学习率调度、集成或额外搜索。本轮不启动可选的更大调参阶段。

不挑最好种子作为唯一结果。报告各自结果与三种子均值／标准差。不因模型在最终集不理想而重训或追加种子。

### A5. “准不准”的评价

每个品种、配置、期限、数据区间保存以下指标，模型排序主指标保持六目标平均标准化 MSE：

1. 价格跳数上的 MSE、MAE，及零变化基准的 MSE。
2. `skill=1-MSE_model/MSE_zero`；基准误差为零时置为不可计算并注明，负值不得隐藏。
3. 全样本 Pearson IC，逐日 IC 及有效天数；任一变量无方差的当天置为不可计算，不填零。
4. 三分类方向混淆统计：真实与预测按负／零／正分类；单独报告真实零变化比例及真实非零样本上的方向命中率。不能将大量零变化带来的命中率当作优势。
5. 幅度校准：每个期限在 model_validation 的预测值上定义十分位边界，重复边界合并，首尾扩展至无穷；冻结后应用最终集，输出每箱数量、平均预测与平均真实变化。常量预测只生成一箱。展示偏差 `mean(pred-y)`，不据此在最终集重新校准模型。
6. MLP 按种子分别输出，再给均值和样本标准差。模型间比较使用相同样本的误差差，统计按交易日成组。

置信区间采用交易日为单位的 paired bootstrap：2,000 次、seed=0，每次有放回抽取相同数量日期并带入整日样本，用总误差和总样本数重新计算指标；报告 2.5%～97.5% 分位区间。IC 的日均报告按日等权，明确不与全样本 IC 混用。少于两个有效交易日时不输出可靠性结论。

报告逐期限是否优于零变化基准、MLP 相对匹配 Ridge 的误差差及跨日稳定性，不设“必须正收益”作为实现验收条件。所有配置均披露，不能只展示优胜组。

## 6. B：独立 Oracle + 执行器实验

### B1. 固定首轮动作规则

新增 development 内的 `SignalExecutorV1`，复用原 BestLimit 行为，不能改原类。以下参数在看执行收益前固定，不进行本轮调参：

- interval=15 秒、ttl=15 秒、urgent=0.2。
- 信号 IOC 冷却时间 3 秒；IM 最大允许价差 5 ticks，ETF 3 ticks；take=1。
- 以父单 `sign=+1(BUY)/-1(SELL)` 将预测转成不利价格变化。
- 同一规则提供 `signal_mode=oracle` 和 `signal_mode=off`；off 不调用 Oracle provider。

每次 simulator 在无在途／活动子单时调用 decide，按以下顺序执行：

1. 无对手盘口返回 None；已进入 urgent 阶段调用原 sweep。最后 20% 的处理完全沿用原 BestLimit，不使用 Oracle 改写紧急规则。
2. 未进入 urgent 且无本方盘口时返回 None；计算原 `slice_due(state)`。数量为零时返回 None。
3. 建立默认子单：due 数量、本方一档价格、GTC。off 模式直接返回默认子单。
4. oracle 模式要求当前一档有效、60 秒一档历史就绪。否则返回默认子单，不删除该母单。
5. 形成可用集合 `J={j: h_j <= remaining_seconds, label_valid_j, matched_time_j <= deadline}`。集合为空则返回默认子单。这里未来有效性只能用于 Oracle，不能成为未来普通模型的在线条件。
6. 计算 `score = mean(sign * oracle_ticks[j] for j in J)`，六个可用目标按分量等权，不除以期限，不挑未来最优点。所有列在其可用时都参与，部分到期后重新对剩余分量取均值。
7. 计算当前 `spread_ticks=(ask1-bid1)/tick`。当 `score > 0` 且 `score >= spread_ticks/2`，同时价差不超过品种上限、距离上次发出信号 IOC 至少 3 秒时，触发主动成交；否则返回默认 GTC。
8. 主动子单价格为当前对手一档；数量 `floor(min(due, opposite_best_size/take)/lot)*lot`。数量不足一手则返回默认 GTC；数量大于零时记录冷却时间并返回 IOC，reason=`forecast_ioc`。原 simulator 继续约束 remaining 和 max_child。

该均值和半价差门槛是预先固定的简单信号映射，用于验证当前执行器是否能利用准确价格信息。它不是期望执行收益的理论公式，也不保证最优；不同期限信号可能互相抵消。结果只支持对这一明确规则的结论，不能据负结果断言所有 Oracle 执行方法无效。

reset 在每个父单开始清空冷却和局部日志；不得继承上一个父单的成交或时间状态。缓存只保存带配置指纹的价格标签，父单截止时间掩码在 decide 时计算。

### B2. 三个策略与归因

在同一回放中运行三个策略：

- `twap`：直接实例化原 `Twap(interval=5, ttl=5, urgent=0.2)`，作为用户要求的实际执行基准，不修改其实现或参数。
- `signal_off_v1`：上述执行器关闭信号，行为应与原 `BestLimit(interval=15, ttl=15, urgent=0.2)` 完全一致。
- `oracle_v1`：同一执行器仅启用 Oracle 信号。

off 是同一执行器的无信号配对参照，用于解释性能来源，不新增输入消融或执行参数扫描。三个策略都是本次 Oracle 对照的必要组成，不扩展六组特征矩阵。

必须同时给出 `Oracle - TWAP`、`Oracle - off`、`off - TWAP` 的配对 IS 差，单位 bps，负数表示前者成本更低。Oracle 对 TWAP 的差异包含执行基础规则及信号两部分；Oracle 对 off 的差异才是固定执行器中启用该信号的增量。对同一批母单，三个均值差满足加法恒等式，但分位数、完成率收益和全局最优性不能照此推断。

### B3. 母单、模拟与日期

- 回放 2025-07-01～2025-12-31 的执行验证期及冻结后的 2026-01-01～2026-11-30 最终历史评价期，分别汇总。
- 使用原 load_day、grid／build、simulate、measure 语义；minutes=2.0、stride=5.0、skip_open=5.0，BUY／SELL 均运行。
- IM 父单 5 手、max_child=5；ETF 父单 1,000,000 份、lot=100、max_child=1,000,000。
- latency_ms=500、cancel_ms=500；queue 与 cross 分开完整运行。
- 原手续费口径保持：IM 0.23 bps、ETF 假设 0.5 bps；IS 主指标不含费用，净指标单列。
- 原 build 可能把实际 order.start 定为名义起点后的首条快照，deadline 仍是名义起点+120 秒，因此有效持续时间可能略短于 120 秒。记录两种起点，不擅自改为 start+120。
- 只用原 build 的行情可用规则决定是否建立共同母单，不能按未来收益、预测准确度、Oracle 信号覆盖或是否完成交易过滤母单。
- 三策略对同一父单分别模拟，成交占用不互相污染；不能将三种策略放入一个共享流动性消耗过程。

Oracle 可预先计算整个连续时段的标签，但每次决策仍限制实际标签时间不超过母单 deadline。先到期的长期限不可用时，只使用剩余短期限；缺失全部信号按默认 GTC 或紧急规则处理，不跳过困难母单。

保留原撮合的无内生市场冲击假设、有限展示流动性和排队近似，queue／cross 是两种模拟假设，不承诺真实成交必在二者之间。

## 7. C：Oracle 与 TWAP 的配对报告

父单唯一键包含 `symbol, contract, day, nominal_start_ns, actual_start_ns, deadline_ns, side, quantity, fill_mode`。算法字段不属于配对键。每个键必须恰有三个策略结果；重复或缺失为验收失败，禁止 inner join 后静默丢失。

主指标为平均 `is_bps` 及配对 `delta_is_bps=oracle_is_bps-twap_is_bps`。同时报告：

- 三组各自的成交比例 fill_rate、完整完成比例 completed。
- 平均 IS、IS 中位数、P95 和 CVaR95；CVaR95 明确按 IS 不低于经验 P95 的样本均值计算。
- is_net_bps、maker_share、sweep_share、forecast_share、子单及撤单数量。
- Oracle 对 TWAP 的胜／平／负比例，差异绝对值不超过 `1e-9` bps 视为平。
- 交易日等权的日均成本差，以及父单等权的总体成本差，分别标明口径。
- 按品种、fill_mode、BUY／SELL、月份分组披露，不能将 IM 与 ETF 的不同规模直接合成一个成本平均值。

三组差值均用交易日成组的 paired bootstrap（2,000 次，seed=0）给出 95% 区间；同一天所有买卖父单一同抽取。重采样后用总差值／总母单数计算父单等权均值。跨策略及 queue／cross 不能作为额外独立交易日。

**TWAP 执行策略与行情价格基准必须区分**：原 `market_twap` 是窗口时间加权中间价，`vs_twap_bps` 是相对该价格的成本；两者都不是与 `Twap` 策略的配对收益。最终标题“相比 TWAP 节省多少”只能使用实际策略的配对 IS 差。

原 measure 将未成交量按期末对手价计入 IS，这是估值补齐，不是已模拟成交，也不保证深度足够。保留其原语义，必须同时披露未成交量、完成率、期末报价年龄；不能因 IS 较低而隐藏完成率恶化，不能把估值数量计入 fill_rate。

Oracle 信号报告包括：符合历史就绪的决策数、每个期限可用比例、因截止／缺失被屏蔽的次数、信号 IOC 次数和成交数量、无信号回退次数。记录决定动作时的 t、剩余时间、J、score、spread、默认／最终动作和原因，便于复核。

## 8. 需要实现的命令与产物合同

以下命令是未来实现后应支持的 CLI，不是当前已有功能。不得在入口完成并通过测试前将其当作已可运行命令。统一从项目根目录运行：

```bash
python development/predict/run.py preflight --run-id RUN_ID
python development/predict/run.py freeze-alignment --run-id RUN_ID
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

freeze-alignment 后，预测侧 build／train／evaluate 与执行侧 run-oracle 可以并行调度；run-oracle 不得隐式触发预测训练。冻结命令校验前置文件完整、配置未变更，并写入 manifest，不只是输出一行“已冻结”。若中断可恢复已完成任务，但必须校验指纹，不覆盖旧结果或静默混用其他 run_id。

共享产物目录 `development/predict/runs/shared/RUN_ID/`：

- environment.json、data_manifest.json、config_snapshot.json、code_manifest.json。
- alignment_policy.json、alignment_report.csv、sample_counts.csv、sample_index.parquet。
- prediction_metrics.csv、prediction_daily_metrics.parquet、prediction_calibration.csv。
- prediction_report.md、execution_report.md、execution_checklist.json。

模型产物沿用已有目录约定 `runs/<method>/<config>/<symbol>/<run编号>/`，run 编号包含 RUN_ID 和 MLP seed。保存变换器、目标缩放、候选结果、最佳权重、逐 epoch 日志及分日预测 Parquet。预测记录包含样本键、期限、真实标签、预测、匹配时间；不把未来字段用于推理接口。

Oracle 产物 `runs/oracle_executor/oracle_executor/<symbol>/RUN_ID/<split>/<fill_mode>/`：parents.parquet（三策略）、paired_differences.parquet、summary.csv、daily_summary.csv、signal_coverage.csv、decisions 分日 Parquet、config.json。回放日志包含子单与成交，至少保存每个品种／方向／fill_mode 首个有效母单的完整可复核轨迹，主指标可从 parents 重新计算。

报告必须写明数据与参数、所有排除原因、实际运行数量、等价配置映射、失败任务与未完成项。结果文件未生成不得用推测数据填表。不要将运行成功或模型优于基线混为一件事。

## 9. 必要验证与验收

只新增针对本轮功能边界的测试，使用标准库 unittest，避免为测试额外引入框架。至少覆盖：

1. 特征前缀不变性：截断／修改 t 之后的数据不改变 t 的输入；窗口边界、时间加权和 OFI 在人工可计算序列上正确。
2. 原档位保留：缺二档不能把三档挪为二档；不同 lambda 的 E1 汇总按公式变化，E3／E5 等价配置输入相同。
3. 标签精确、forward、容差等号、超容差、重复目标、跨午休／日／切分边界均按规则处理，纳秒和跳数不混用。
4. 原始标签缩放及逆变换可还原，预处理仅在训练集 fit；六个期限和列顺序写入产物后能校验。
5. Oracle 只在 provider 接触未来；TWAP 和 off 的动作对未来价格改动不变。改变母单截止后的价格不得改变 Oracle 动作。
6. BUY／SELL 符号对称、半价差阈值边界、剩余期限掩码、冷却、数量取整、紧急阶段与无信号回退。
7. off 与原 BestLimit 在同样 ticks、参数及父单上产生相同子单、成交和指标；TWAP 包装结果与直接调用原 Twap 一致。
8. 原 simulator 的一张活动订单限制、延迟和盘口消耗保持不变；不得实现“知道未来后提前成交”的 Oracle 撮合捷径。
9. 三策略父单键完全配对，重复／缺失键报错；配对成本差加法关系和日级 bootstrap 用人工小例子验证。
10. 每个品种用训练期最早两个有效交易日执行小规模 smoke run；使用专用 smoke run_id、最多两个 epoch，仅验证形状、文件和重载预测，不参与正式模型选择。queue／cross、BUY／SELL 都覆盖。

先完成相关模块测试，再运行 smoke，成功后开展完整训练／回测。遇异常按 AGENTS.md 暂停受影响任务，仅做必要只读定位并告知用户；不得自动改数据、改参数或用跳过异常掩盖失败。

完整交付验收为：A 全部登记配置有结果或显式等价映射，B 的两个品种和两种成交假设均完成，C 的三个配对对比齐全，原文件未改、原模型和结果未覆盖、结论可追溯至样本及母单。准确率低或 Oracle 未改善成本不是工程失败，应如实报告。

## 10. 运行规模、资源与完成条件

仍为 40 个 Ridge 与 40 个 MLP 品种内登记配置。Ridge 最多 240 次候选拟合，MLP 三种子共 120 次登记训练；等价配置可复用并注明。Oracle 对照为两个品种，各含三策略、两种 fill_mode、两个评价区间；这些是对照运行维度，不改写原六组输入实验矩阵。

公共数据按日处理，避免一次加载全部原始 tick。并发数从 1 开始，按 **1 → 2 → 4 → 8 → 16 → 32** 逐级尝试，选择资源条件允许的最高稳定档位。**本项目全局同时运行的工作任务最多 32 个**，预测、数据处理和执行回测共享这一预算，不能由各阶段或各 GPU 分别占用 32 个名额。嵌套工作进程也计入预算，单进程 BLAS 线程保持为 1。

- **CPU 条件**：以整机全部逻辑 CPU 归一化后的总利用率为口径，包含服务器其他任务的占用，运行时不超过 90%。每次升档前后均监测，不以某个进程的 CPU 百分比或一次空闲读数判断是否可扩容。
- **GPU 条件**：每张参与本项目 GPU 任务并发的显卡，其剩余可用显存须严格超过 15 GB。调度时统一按 15 GiB（15,360 MiB）作为保守门槛；不满足条件的 GPU 不接收新任务。纯 CPU 任务不要求占用 GPU，也不因未参与调度的 GPU 不满足门槛而停用 CPU 并发。
- **逐级试运行**：先结合 preflight 可用内存和 smoke 的 CPU、主机内存、显存峰值评估下一档，再小批量启动并观察稳定状态；只有 CPU 条件满足、参与 GPU 在任务加载后的剩余显存仍超过门槛且主机内存足够时，才继续升档。可在同一 GPU 上并发多个任务，不再限制为每张 GPU 一个 MLP 任务；模型、精度和 batch size 保持既定配置。
- **资源回退**：运行中持续监测。CPU 超过 90% 或参与 GPU 剩余显存降至门槛及以下时，立即停止新增任务并降低后续调度档位，待资源恢复后再尝试；不为扩容强杀已有任务或清理其他用户的进程。实际 OOM、训练异常或回测异常仍按项目暂停规则处理。该门槛是调度约束，不保证其他用户负载变化时整机利用率绝无瞬时超限。
- **记录与复现**：记录每档并发数、参与 GPU、CPU 利用率、剩余主机内存、各 GPU 剩余显存及峰值占用、升降档原因和最终采用档位。不静默降低样本数或模型规模；跨实验共享只读数据和标签，不共享可变策略实例。

最终同时交付两个独立结论：

- **预测报告**：每个期限预测是否优于零变化基准，哪种输入有效，MLP 相对 Ridge 的改善及不确定性；不使用执行收益作证明。
- **执行报告**：Oracle 相比 TWAP 的成本、完成率和尾部变化；Oracle 相比同执行器 off 的增量，以及 off 相比 TWAP 的基础规则差异；不称为全局最优执行上界。

这两份报告完成前不开展真实模型与执行器的联合实验。下一阶段是否接入 Ridge／MLP、是否调整执行规则或新增消融，由用户基于结果另行决定。
