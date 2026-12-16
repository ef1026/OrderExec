"""Render only committed validation and locked historical statistics."""
from pathlib import Path

import numpy as np
import pandas as pd

from development.execution.common.plan8_registry import read, sha
from .analysis import FILLS, GROUP, ORDINARY, REVIEW, VALIDATION, normal
from .registry import FOLDS, WINDOWS

PHASES = {VALIDATION:"开发验证",REVIEW:"历史复核"}


def method(m,v):
    if v=="main":
        return m
    if v.startswith("g"):
        g,b = v[1:].split("_b")
        return f"{m} ({g}, {b})"
    return m+" "+v


def wide(frame, field):
    rows = frame.copy()
    rows["label"] = [method(m,v) for m,v in zip(rows.method_id,rows.variant)]
    return rows.pivot(index="label",columns="source_kind",values=field).reindex(columns=ORDINARY)


def heatmap(plt, data, symbol, split):
    sub = normal(data[(data.symbol==symbol) & (data.window=="D6") & (data["fill"]=="queue")])
    tables = [wide(sub[sub.comparison==k],"saving_bps") for k in ("d1","e0")]
    bound = max(np.abs(t.to_numpy()).max() for t in tables)
    bound = max(1e-9,bound)
    fig, axes = plt.subplots(1,2,figsize=(13,8),layout="constrained")
    for ax,values,ref in zip(axes,tables,("D1","E0")):
        a = values.to_numpy()
        im = ax.imshow(a, cmap="RdBu",vmin=-bound,vmax=bound,aspect="auto")
        ax.set(title=f"{ref} minus D6",xticks=range(7),xticklabels=ORDINARY,
               yticks=range(len(values)),yticklabels=values.index)
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,f"{a[i,j]:+.3f}",va="center",ha="center",fontsize=8,
                    color="white" if abs(a[i,j])>.55*bound else "#1b2836")
    fig.colorbar(im,ax=axes,label="Mean savings (bp)",shrink=.8)
    fig.suptitle(f"{symbol}  |  {split}  |  queue  |  seed means",weight="bold")
    return fig


def windows_plot(plt, selected, stable, symbol):
    from matplotlib.colors import ListedColormap
    chosen = selected[selected.symbol==symbol].drop_duplicates(GROUP).copy()
    chosen["confirmed"] = [tuple(row) in stable for row in chosen[GROUP+["selected_window"]].values]
    chosen["color"] = np.where(chosen.confirmed,2,np.where(chosen.selected_window=="none",0,1))
    values = wide(chosen,"selected_window")
    colors = wide(chosen,"color")
    fig, ax = plt.subplots(figsize=(9,7),layout="constrained")
    ax.imshow(colors.to_numpy(),vmin=0,vmax=2,aspect="auto",
              cmap=ListedColormap(["#f2f5f7","#f6d9c4","#bce5d4"]))
    ax.set(xticks=range(7),xticklabels=ORDINARY,yticks=range(len(values)),yticklabels=values.index)
    for i,j in np.ndindex(values.shape):
        label = values.iloc[i,j]
        ax.text(j,i,"-" if label=="none" else label,va="center",ha="center",color="#173c50")
    ax.set_title(f"{symbol}  |  Validation window selection\nGreen = stable vs TWAP    Orange = failed review    Gray = no qualifier")
    return fig


def training_plot(plt, curves, symbol):
    data = curves[(curves.symbol==symbol) & (curves.window.isin(("D1","D6")))
                  & curves.source_kind.isin(ORDINARY)].copy()
    # Preserve the chronological order of the low and high training phases.
    data["step"] = data.groupby("fit_id").cumcount()+1
    data["method"] = [method(m,v) for m,v in zip(data.method_id,data.variant)]
    grouped = data.groupby(["method","window","step","source_kind"]).reward_bps.mean()
    lines = grouped.groupby(level=["method","window","step"]).mean().reset_index()
    fig, axes = plt.subplots(4,4,figsize=(14,9),layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for ax,(m,group) in zip(axes.flat,lines.groupby("method")):
        ax.set_visible(True)
        for window,color in (("D1","#186985"),("D6","#cb6734")):
            d = group[group.window==window]
            ax.plot(d.step,d.reward_bps,color=color,label=window,lw=1.7)
        ax.set_title(m,fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.2)
        if m=="PPO-12":
            boundary = data[(data.method==m)&(data.stage=="low")].step.max()
            if pd.notna(boundary):
                ax.axvline(boundary+.5,color="#758697",ls="--")
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f"{symbol}  |  Training IS savings vs E0 (bp) by epoch  |  route means",weight="bold")
    return fig


def forecast_audit(text, prediction, dates):
    text += ["## 预测来源与时间边界", "",
             "IM 的 P0 至 P4 依次为 Ridge、Transformer、GRU、MLP、LightGBM。"
             "ETF 依次为 Ridge、LightGBM T3、LightGBM T1、63 日半衰期 LightGBM T1、XGBoost。"
             "P5 在上季度按各期限的种子平均 MSE 选择成员。P6 在相同预测种子内等权平均，"
             "IM 使用 P1、P2、P3，ETF 使用 P1、P2、P4。", "",
             "每折只使用输出季度前已知的信息。数据驱动的选型、预处理和校准也受此边界约束。"
             "模型家族、候选池与组合成员借鉴此前研究，因此所有路线均按探索结果解读。", "",
             "|品种|折|预测拟合截止|预测验证截止|输出交易日|P5 成员，按期限从短到长|",
             "|---|---|---|---|---:|---|"]
    models = 0
    for sym,folds in prediction["folds"].items():
        output = []
        for name in FOLDS:
            fold = folds[name]
            days = fold["output"]
            if fold["information_cutoff_ns"]>=int(np.datetime64(days[0],"ns").astype("int64")):
                raise ValueError(f"forecast after output start: {sym} {name}")
            if name=="EVAL":
                if days!=dates[VALIDATION][sym]+dates[REVIEW][sym]:
                    raise ValueError(f"evaluation snapshot coverage: {sym}")
            else:
                output.extend(days)
            models += len(fold["models"])
            members = fold["selection"]["p5"]
            if len(members)!=6:
                raise ValueError("missing P5 horizon")
            text.append(f"|{sym}|{name}|{fold['train_end']}|{fold['validation_end']}|{len(days)}|"
                        +" / ".join(members)+"|")
        if output!=dates["execution_fit"][sym] or len(set(output))!=425:
            raise ValueError(f"incomplete or overlapping OOF days: {sym}")
    if models!=256:
        raise ValueError("prediction model count")
    text += ["", f"预测运行 `{prediction['run_id']}`，共 {models} 份基础模型。"
             "F7 提供 2025 年第三季度的执行训练信号。EVAL 在该季度选择并冻结，贯穿两次评价。"
             "每折实际参数、时点边界、按种子和期限的得分及模型指纹见 `references/predict.json`。", ""]


def report(root: Path, folder: Path):
    """Generate the reading copy and source manifest, without modifying frozen inputs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest, registry = read(root/"manifest.json"), read(root/"registry.json")
    if manifest["smoke"] or len(registry["strategies"])!=19669 or len(registry["fits"])!=9954:
        raise ValueError("only the full formal plan may publish")
    analysis = root/"analysis"
    validation,review = analysis/VALIDATION,analysis/REVIEW
    selected = pd.read_csv(validation/"selection.csv")
    locked = read(root/"review.lock.json")["review_ids"]
    primary, seeds = {}, {}
    for split in PHASES:
        primary[split] = pd.read_parquet(analysis/split/"qualification.parquet")
        seeds[split] = pd.read_parquet(analysis/split/"seed_summary.parquet")
        ids = locked if split==REVIEW else [s["strategy_id"] for s in registry["strategies"]]
        if (len(primary[split])!=2*len(ids) or set(zip(primary[split].strategy_id,primary[split]["fill"])) !=
                {(s,f) for s in ids for f in FILLS}):
            raise ValueError("incomplete report identities")
    fits = pd.read_parquet(validation/"fits.parquet")
    training = pd.read_parquet(validation/"training.parquet")
    if set(fits.fit_id)!=set(registry["fits"]) or set(training.fit_id)!=set(fits[fits.method_id.str.startswith("PPO")].fit_id):
        raise ValueError("missing training inputs")
    curves = training.merge(fits[["fit_id","method_id","variant","window","symbol","source_kind"]],
                            on="fit_id",validate="many_to_one")
    latest = primary[REVIEW]
    stable = set(map(tuple,latest[latest.stable][GROUP+["window"]].values))
    nselected = int(selected.selected.sum())
    selected_stable = len(stable.intersection(map(tuple,selected[selected.selected][GROUP+["window"]].values)))
    figs = []
    (folder/"figures").mkdir(parents=True,exist_ok=True)
    code = sha(Path(__file__))
    text = [f"# 第九轮执行研究 · {root.name}", "",
            "## 训练期从 66 日延长到 425 日", "",
            "本轮只以普通 TWAP（E0）判定资格。表中“D6 优于 D1”指同一方法、参数和预测路线下，"
            "两种撮合的种子平均节省均为正。“区间支持”另要求两种撮合的 95% 区间下界均为正。"
            "“D6 稳定”独立检验 D6 相对 E0 的均值、尾部和完成质量。", "",
            "|时期|品种|方法与预测路线组合|D6 优于 D1|区间支持|D6 相对 E0 全部合格|",
            "|---|---|---:|---:|---:|---:|"]
    for split,name in PHASES.items():
        d = normal(seeds[split])
        d = d[d.window=="D6"]
        for sym,g in d.groupby("symbol"):
            diff = g[g.comparison=="d1"].groupby(GROUP).saving_bps.min()
            lower = g[g.comparison=="d1"].groupby(GROUP).saving_bps_low.min()
            passed = g[g.comparison=="e0"].groupby(GROUP).all_pass.all()
            text.append(f"|{name}|{sym}|{len(diff)}|{(diff>0).sum()}|{(lower>0).sum()}|{passed.sum()}|")
    text += ["", f"跨两期共有 **{sum(r[-1]=='D6' for r in stable)}** 个 D6 组合相对 E0 稳定。"
             f"开发验证选出 {nselected} 个窗口，其中 {selected_stable} 个通过历史复核。"
             "没有通过的路线仍保留预指定的 D1 和 D6。", "",
             "2025 年第四季度和 2026 年 1 至 11 月均已在此前研究中使用。"
             "这些结果只能作为历史证据。固定十遍训练下，长窗口同时增加了数据和优化器更新次数。", ""]

    def publish(fig, metric, title, sources, filters):
        rel = f"figures/report9_{metric}_{root.name}.png"
        fig.savefig(folder/rel,dpi=145,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        figs.append(dict(path=rel,sha256=sha(folder/rel),filters=filters,code_sha256=code,
                         sources=[dict(path=str(p.relative_to(root)),sha256=sha(p)) for p in sources]))
        text.extend([f"![{title}]({rel})",""])

    text += ["### 同预测下的直接增量", "",
             "左图为 IS(D1) 减 IS(D6)，右图为 IS(E0) 减 IS(D6)，单位 bp，蓝色为节省。"
             "每格使用 queue，PPO 先平均同一预测种子内的策略种子，再等权平均预测种子。"
             "纯 IOC 已逐父单核对双撮合经济结果。路由策略的两种撮合在后文分列。", ""]
    for sym in ("IM","ETF"):
        for split,name in PHASES.items():
            publish(heatmap(plt,seeds[split],sym,split),f"{sym}_{split}",f"{name} {sym} D6 增量",
                    [analysis/split/"seed_summary.parquet"],dict(symbol=sym,fill="queue",window="D6",
                      signal_mode="normal",routes=ORDINARY,comparisons=["d1","e0"]))
    text += ["## 训练窗口与复核名单", "",
             "每个普通预测路线按种子和撮合逐一检验平均 IS 下降、CVaR95 不升、完成率不降和累计未成交量不增。"
             "成本容差 1e−10 bp，完成数量按整数核对。符合条件的窗口按两种撮合中较小的平均节省排序，"
             "精确并列取较短者。固定规则和 D1、D6 与入选窗口取并集。", "",
             "图中绿色表示入选窗口在两期、全部种子和两种撮合下都通过。橙色表示入选后未通过复核，"
             "灰色表示验证期没有合格窗口。D1 至 D6 的日数依次为 "+ "、".join(map(str,WINDOWS.values()))+"。", ""]
    for sym in ("IM","ETF"):
        publish(windows_plot(plt,selected,stable,sym),f"{sym}_selection",sym+" 入选与稳定性",
                [validation/"selection.csv",review/"qualification.parquet"],dict(symbol=sym,routes=ORDINARY))
    text += ["### 历史复核中的质量变化", "",
             "每行统计七条普通预测路线。表中“质量退化”指至少一个种子或撮合出现均值下降但尾部、完成率、"
             "未成交量中至少一项恶化。“稳定”要求同组全部种子及两种撮合同时在两期通过。固定规则仅回放一次。", "",
             "|品种|方法|窗口|全组通过复核|出现质量退化|两期稳定|", "|---|---|---|---:|---:|---:|"]
    main = normal(latest[latest.window.isna() | (latest.window=="D6")])
    for (sym,m,v),g in main.groupby(["symbol","method_id","variant"]):
        routes = g.groupby("source_kind")
        text.append(f"|{sym}|{method(m,v)}|{'固定' if g.window.isna().all() else 'D6'}|"
                    f"{routes.passed.all().sum()}|{routes.quality_regression.any().sum()}|{routes.stable.all().sum()}|")
    text += ["", "## 成本与信号对照", "",
             "下表列出 E0 的 queue 成绩。IS 和净成本单位为 bp。CVaR95 取不低于各策略经验 P95 的所有父单均值，"
             "尾部并列全部计入。未成交量按最后有效对手价估值，仍记作未完成。完成耗时只统计完整成交的父单。", "",
             "|时期|品种|父单数|平均 IS|净成本|P50|P95|CVaR95|完成率|未成交量|完成秒数|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split,name in PHASES.items():
        d = primary[split]
        for r in d[(d.method_id=="E0") & (d["fill"]=="queue")].itertuples():
            text.append(f"|{name}|{r.symbol}|{r.parents:,}|{r.mean_is_bps:.5f}|{r.is_net_bps:.5f}|{r.p50_bps:.5f}|"
                        f"{r.p95_bps:.5f}|{r.cvar95_bps:.5f}|{r.completion_rate:.3%}|{r.unfilled:,}|{r.finish_seconds:.2f}|")
    text += ["", "下表按方法列出历史复核 D6 的 queue 平均节省，单位 bp。每个单元先在预测路线内汇总种子，"
             "再对七条普通路线等权平均，仅作描述。Zero 保留同一策略、变换器与掩码，Blind 独立去除预测及可用位后重训。"
             "PPO-00 matched 为同奖励对照。方法对照和消融不参与资格筛选。", "",
             "|品种|方法|相对 E0|相对 D1|相对 Zero|相对 Blind|", "|---|---|---:|---:|---:|---:|"]
    historical = seeds[REVIEW]
    direct = normal(historical[(historical.window=="D6") & (historical["fill"]=="queue")])
    for (sym,m,v),g in direct.groupby(["symbol","method_id","variant"]):
        means = g.groupby("comparison").saving_bps.mean()
        text.append(f"|{sym}|{method(m,v)}|"+"|".join(f"{means[c]:+.5f}" for c in ("e0","d1","zero","blind"))+"|")
    text += ["", "### 路由与撮合", "",
             "历史复核 D6，先在路线内平均种子，再等权平均路线。两种撮合结果分别解释。"
             "maker 占比取有成交父单的均值，5 秒 markout 为可观测 maker 成交的方向化价格变化。两种撮合均通过也无法证明真实排队可复现。", "",
             "|品种|方法|撮合|相对 E0 节省 bp|maker 占比|撤单量|阻塞次数|markout bp|收尾前余量|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    routed = main[main.method_id.isin(("E7","PPO-08","PPO-12"))]
    for (sym,m,f),g in routed.groupby(["symbol","method_id","fill"]):
        values = g.groupby("source_kind")[["saving_bps","maker_share","cancel_qty","blocked",
                                            "maker_markout5_bps","pre_tail_remaining"]].mean().mean()
        numbers = [format(x,fmt) if np.isfinite(x) else "—" for x,fmt in zip(values,("+.5f",".2%",",.0f",",.0f","+.5f",",.2f"))]
        text.append(f"|{sym}|{m}|{f}|"+"|".join(numbers)+"|")
    text += ["", "### 动作与成交", "",
             "下表按相同顺序汇总历史复核 D6 的 queue 决策。交易概率为策略头的输出，正量均值按实际选择的正目标计算。"
             "连续等待取每笔父单的最长等待槽数，切换率按同一父单内相邻有效参数选择计算。", "",
             "|品种|方法|指标|均值|", "|---|---|---|---:|"]
    metrics = (("PPO-02","attempt_fill_rate","尝试一手后有成交的比例",".2%"),
               ("PPO-03","trade_probability","平均交易概率",".2%"),
               ("PPO-03","conditional_qty","选择交易时的新增量",",.2f"),
               ("PPO-03","mean_max_wait_streak","最长连续等待槽数",".2f"),
               ("PPO-04","switch_rate","参数切换率",".2%"),
               ("PPO-04","duplicate_targets","重复目标次数",",.0f"),
               ("PPO-12","goal_completion_rate","块末达到子目标的比例",".2%"))
    for (sym,m),g in main[main["fill"]=="queue"].groupby(["symbol","method_id"]):
        for mid,k,name,fmt in metrics:
            if mid==m:
                value = g.groupby("source_kind")[k].mean().mean()
                text.append(f"|{sym}|{m}|{name}|{format(value,fmt) if pd.notna(value) else '—'}|")
    text += ["", "### Oracle 诊断", "",
             "P7 使用未来价格与实际标签掩码。它和同权置零分支均不参与窗口选择及稳定判定。"
             "下表显示 D1 与 D6 诊断策略相对 E0 的 queue 节省，跨方法取中位数和范围，单位 bp。", "",
             "|时期|品种|窗口|方法配置数|最小|中位数|最大|", "|---|---|---|---:|---:|---:|---:|"]
    for split,name in PHASES.items():
        d = seeds[split]
        oracle = d[(d.source_kind=="oracle") & (d.signal_mode=="normal") & (d["fill"]=="queue")
                   & (d.comparison=="e0") & d.window.isin(("D1","D6"))]
        for (sym,w),g in oracle.groupby(["symbol","window"]):
            x = g.saving_bps
            text.append(f"|{name}|{sym}|{w}|{len(g)}|{x.min():+.5f}|{x.median():+.5f}|{x.max():+.5f}|")
    text.append("")
    forecast_audit(text,read(root/"references"/"predict.json"),manifest["dates"])
    text += ["## 执行训练", "",
             "两品种各有 19 条带种子的普通预测流，另含 Oracle 和 Blind。每个窗口只取截至 2025 年 9 月末的连续后缀。"
             "E3、E4 和 E7 独立拟合价值回归。PPO 在 queue 上训练，PPO-00 原版沿用终局回报，"
             "同奖励版和新增方法用分段 IS 差与 GAE。PPO-12 虚线分隔低层与高层训练。"
             "图中每条曲线先按路线内种子平均，再对普通路线等权平均；训练回报未用于挑选轮次。", ""]
    for sym in ("IM","ETF"):
        publish(training_plot(plt,curves,sym),f"{sym}_learning",sym+" PPO 学习曲线",
                [validation/"fits.parquet",validation/"training.parquet"],
                dict(symbol=sym,windows=["D1","D6"],routes=ORDINARY,field="reward_bps"))
    text += ["### 更新预算和支持度", "",
             "PPO 更新数按优化器实际步数累计。E3、E4 的合并和无支持按拟合格计数，"
             "回放中的屏蔽与回退按每个策略另列。", "",
             "|训练窗口|交易日|拟合数|PPO 更新数|合并格|无支持格|", "|---|---:|---:|---:|---:|---:|"]
    for w,g in fits.groupby("window"):
        cells = g[g.method_id.isin(("E3","E4"))]
        text.append(f"|{w}|{WINDOWS[w]}|{len(g):,}|{g.updates.sum():,.0f}|"
                    f"{cells.pooled.sum():,.0f}|{cells.unsupported.sum():,.0f}|")
    text += ["", "## 复现与资源消耗", "",
             f"执行运行 `{root.name}`。执行拟合 {len(fits):,} 个，双撮合验证 {len(primary[VALIDATION]):,} 个策略撮合组合，"
             f"按锁复核 {len(locked):,} 个策略。两期合计 {sum(int(d.parents.sum()) for d in primary.values()):,} 条策略父单记录。"
             "耗时为各任务用时之和，重叠运行的任务分别计入。峰值内存为单任务 RSS 最大值。", "",
             "|阶段|任务数|累计任务小时|单任务峰值 GiB|写入 GiB|", "|---|---:|---:|---:|---:|"]
    usage = pd.read_json(root/"scheduling"/"usage.jsonl",lines=True)
    for phase,g in usage.groupby("phase"):
        text.append(f"|{phase}|{len(g):,}|{g.elapsed_s.sum()/3600:.2f}|"
                    f"{g.peak_rss_kib.max()/2**20:.3f}|{g.output_bytes.sum()/2**30:.3f}|")
    text += ["", "### 结果定位", "",
             "从服务器 `development/execution/runs/` 下的运行编号进入，核对 `manifest.json`、`registry.json` 与 `review.lock.json`。"
             "两期表位于 `analysis/execution_validation/` 和 `analysis/historical_test/`。", "",
             "- `qualification.parquet` 逐策略、预测种子、策略种子和撮合保存 IS、净成本、分位数、尾部样本数、完成质量、"
             "WAIT、收尾余量、更新次数、相对 E0 节省、资格与失败原因。quality_regression 标出均值改善但质量退化的情况。",
             "- `comparisons.parquet` 保存配对的策略和对照 ID。以 d1 取同来源 D1，zero 和 blind 为消融，"
             "其余为预测或方法间对照。复核未锁定的对照标为不可用。",
             "- `seed_summary.parquet` 汇总实际策略指标和节省。交易日配对重抽 2,000 次，种子 0。"
             "每次保留同日全部父单，逐策略重算尾部再汇总种子。上下界为 2.5% 和 97.5% 分位数，"
             "均值节省下界大于零标为区间支持。策略种子标准差取各预测种子内的样本标准差均值，预测种子标准差取策略均值的样本标准差。",
             "- `selection.csv` 保存全部候选窗口与淘汰原因。按品种保存的 bootstrap 压缩矩阵包含原日期和每次各日重抽次数。"
             "历史复核独立校验排序后的均值、尾部及完成数量，不根据复核结果回选。",
             "- `fits.parquet` 与 `training.parquet` 通过 fit_id 关联各遍训练统计，包括 PPO-10 两个乘子与 PPO-11 训练阈值。"
             "逐笔结果在内存核验，统计通过后释放临时成本和未成交数组。保留配对结果、原始记录摘要、输入指纹和失败原因。", "",
             "本轮没有独立前向测试结论。尚未查看的新数据需另行冻结规则、登记起点和揭盲条件。", ""]
    (folder/"report9.md").write_text("\n".join(text),encoding="utf8")
    return dict(report="report9.md",sha256=sha(folder/"report9.md"),figures=figs,
                selection=nselected,confirmed=selected_stable)
