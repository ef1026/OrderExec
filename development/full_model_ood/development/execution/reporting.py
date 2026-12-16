"""Static, exportable research figures from actual frozen-run results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from development.execution.experiment import dump, sha


def make_report(out):
    out = Path(out)
    manifest = json.loads((out/"manifest.json").read_text())
    selected = json.loads((out/"selected.json").read_text())["candidates"]
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    frames = {s: pd.read_csv(out/"metrics"/s/"summary.csv") for s in ("validation", "evaluation")}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for split, frame in frames.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        data = frame[(frame["fill"] == "queue") & (frame.kind == "oracle")]
        limit = max(.001, abs(data.saving_bps).max())
        for ax, (symbol, scheme) in zip(axes.flat, [("IM", "A"), ("IM", "B"), ("ETF", "A"), ("ETF", "B")]):
            block = data[(data.symbol == symbol) & (data.scheme == scheme)]
            matrix = block.pivot(index="gamma", columns="xi_scale", values="saving_bps").sort_index().sort_index(axis=1)
            im = ax.imshow(matrix.values, cmap="RdBu", vmin=-limit, vmax=limit, origin="lower")
            ax.set_xticks(range(5), [f"{v:g}" for v in matrix.columns])
            ax.set_yticks(range(5), [f"{v:g}" for v in matrix.index])
            ax.set(xlabel="Future-cost multiplier", ylabel="Gamma", title=f"{symbol} / {scheme}")
            for i in range(5):
                for j in range(5):
                    val = matrix.iloc[i, j]
                    ax.text(j, i, f"{val:+.3f}", ha="center", va="center",
                            color="white" if abs(val) > .6*limit else "black", fontsize=8)
            candidate = next(s for s in selected if s["symbol"] == symbol and s["scheme"] == scheme)
            j = matrix.columns.tolist().index(candidate["xi_scale"])
            i = matrix.index.tolist().index(candidate["gamma"])
            ax.add_patch(plt.Rectangle((j-.49, i-.49), .98, .98, fill=False, lw=2.5, edgecolor="gold"))
        fig.colorbar(im, ax=axes, label="TWAP IS minus Oracle IS (bp); positive = improvement", shrink=.8)
        fig.suptitle(f"{split.title()} | 25 independently replayed settings per panel\nGold: frozen validation candidate (may be diagnostic only)")
        fig.savefig(figures/f"{split}_grid.png", dpi=180)
        plt.close(fig)
    evaluation = frames["evaluation"]
    records, descriptions = [], []
    for candidate in selected:
        r = evaluation[(evaluation.strategy == candidate["strategy"]) & (evaluation["fill"] == "queue")].iloc[0]
        b = evaluation[(evaluation.symbol == candidate["symbol"]) & (evaluation.scheme == candidate["scheme"])
                       & (evaluation.kind == "twap") & (evaluation["fill"] == "queue")].iloc[0]
        passes = bool(r.saving_bps > 0 and r.completion >= b.completion-1e-12 and r.cvar95_is_bps <= b.cvar95_is_bps+1e-12)
        records.append({**candidate, "evaluation_saving_bps": float(r.saving_bps),
                        "evaluation_cvar_delta_bps": float(r.cvar95_is_bps-b.cvar95_is_bps),
                        "evaluation_completion_delta": float(r.completion-b.completion),
                        "evaluation_three_metrics_pass": passes})
        status = "验证期合格候选" if candidate["eligible"] else "验证期无合格候选，仅展示诊断最优"
        descriptions.append(f"- **{r.symbol}／{r.scheme}**：γ＝{r.gamma:g}，ξ 系数＝{r.xi_scale:g}（{status}）。"
            f"评价期平均 IS **{r.mean_is_bps:.4f} bp**，TWAP **{b.mean_is_bps:.4f} bp**，节省 **{r.saving_bps:+.4f} bp**"
            f"，日级 95% 区间 [{r.saving_ci_low:+.4f}, {r.saving_ci_high:+.4f}]。"
            f"CVaR95 **{r.cvar95_is_bps:.4f}／{b.cvar95_is_bps:.4f} bp**（Oracle／TWAP）；"
            f"完成率 **{r.completion:.3%}／{b.completion:.3%}**；收尾成交占比 **{r.sweep_share:.2%}／{b.sweep_share:.2%}**。")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    names = [f"{r['symbol']}/{r['scheme']}" for r in records]
    for ax, field, title in zip(axes, ["evaluation_saving_bps", "evaluation_cvar_delta_bps", "evaluation_completion_delta"],
                                ["Mean cost saving (bp), higher is better", "CVaR95: Oracle - TWAP (bp), lower is better", "Completion: Oracle - TWAP (pp)"]):
        vals = [r[field]*(100 if "completion" in field else 1) for r in records]
        ax.bar(names, vals, color=["#4472c4", "#6c94d7", "#dd8452", "#e6a780"])
        ax.axhline(0, color="black", lw=.8)
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:+.3f}", (i, v), xytext=(0, 5 if v >= 0 else -12), textcoords="offset points", ha="center", fontsize=8)
    fig.savefig(figures/"selected_quality.png", dpi=180)
    plt.close(fig)
    daily = pd.read_csv(out/"metrics/evaluation/daily.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, symbol in zip(axes, ("IM", "ETF")):
        for candidate in selected:
            if candidate["symbol"] != symbol:
                continue
            d = daily[(daily.strategy == candidate["strategy"]) & (daily["fill"] == "queue")].copy()
            d["month"] = d.day.str[:7]
            d["total_saving"] = d.saving_bps*d.parents
            m = d.groupby("month")[["total_saving", "parents"]].sum()
            ax.plot(m.index.str[5:], m.total_saving/m.parents, marker="o", label=candidate["scheme"])
        ax.axhline(0, color="black", lw=.8)
        ax.set(title=symbol, xlabel="2026 month", ylabel="Mean saving vs matching TWAP (bp)")
        ax.legend()
    fig.savefig(figures/"monthly.png", dpi=180)
    plt.close(fig)
    successful = [f"{r['symbol']}/{r['scheme']}" for r in records if r["eligible"] and r["evaluation_three_metrics_pass"]]
    conclusion = ("验证期冻结的候选中，"+"、".join(successful)+" 在评价期同时满足平均成本改善、尾部不变差、完成率不下降。"
                  if successful else "本轮没有候选同时通过验证期筛选，并在评价期保持平均成本改善、尾部不变差及完成率不下降。")
    text = f"""# Oracle 执行器：先验证执行规则

**{conclusion}** 这只是理想短期信号下的历史研究结果，不能据此保证真实预测模型有效。

运行 `{manifest['run_id']}`。100 个 Oracle＋4 个匹配 TWAP，γ 与 ξ 系数各取 0.25、0.5、1、2、4。IM 32 秒（A/B 周期 4/2 秒），ETF 96 秒（12/6 秒）；收尾为最后 4/12 秒。不加载或训练 Ridge／MLP。

## 冻结候选的表现

候选只由 2025 下半年验证数据选择，评价使用 2026 年 1—11 月。两个时期均为已查看的历史数据。以下未用评价期重新选择参数。

{chr(10).join(descriptions)}

![平均、尾部与完成率](figures/selected_quality.png)

## 25 组参数分别如何

数字为相对同设置 TWAP 的平均成本节省，正数更好。金框为验证期冻结的候选；若验证期无合格候选，金框只表示诊断最优。

![验证期扫描](figures/validation_grid.png)

![评价期全网格](figures/evaluation_grid.png)

![冻结候选的月度节省](figures/monthly.png)

## 实现与结果边界

- 本轮 ξ 系数乘在完整动态未来成本上：`future_cost = xi_scale * (current_cross_cost + signed_oracle_change)`。单位是 ticks，数量按父单总量归一化。不是将未来成本固定成扫描常数，也不是只放大预测增量。
- 侧聊明确了 ξ 位于未来成本项，但乘数映射仍是本轮记录的实施假设。未采用未经确认的 20% 进度走廊；仅有剩余量、整数单位、原单笔上限和固定收尾。
- ξ 系数为 1 时，零价格信号回到匹配 TWAP；其他 ξ 会改变未来价差成本估值。因此本轮变化不全来自方向预测，也包括等待成本权重变化。
- 原模拟器与 500ms 延迟不变。全部为 IOC，queue/cross 独立回放后逐父单指标与动作哈希一致，不是复制两份结果。图展示 queue，cross 相同。
- 历史不足或无效 Oracle 标签跳过信号优化，退回当期 TWAP 目标；无行情跳过发单，父单和未完成量保留。Oracle 检查实际匹配时间不得越过截止。
- 未成交量按原期末对手价估值，不能视为真实完成；无内生市场冲击。Oracle 不是严格最优执行上界，TWAP 也不是数学性能下界。
- 均值区间按交易日成组重采样 2,000 次，未校正多重比较；不是 CVaR 或完成率的置信区间。

明细：[验证期](metrics/validation/summary.csv)、[评价期](metrics/evaluation/summary.csv)、[冻结选择](selected.json)、[配置与源数据指纹](manifest.json)、[测试](tests.log)。逐父单结果与代表轨迹保存在 `daily/`。本轮不自动接入真实预测模型。
"""
    (out/"report.md").write_text(text)
    dump(out/"outcome.json", {"candidates": records, "successful_candidates": successful,
                              "figures": {p.name: sha(p) for p in figures.glob("*.png")}})
