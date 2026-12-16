"""把 evaluate.py 的结果画成图，并合成一页 results/<tag>/report.html。

    python viz.py --tag queue [--compare cross ...] [--split test|valid|train|all] [--minutes 2] [--example IM 2026-11-26 10:00 BUY]
"""
from __future__ import annotations

import argparse
import base64
import html
import json
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import evaluate as E

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
for path in matplotlib.font_manager.findSystemFonts():
    if any(k in path for k in ("NotoSansCJK", "SourceHanSans", "wqy", "PingFang", "msyh")):
        matplotlib.font_manager.fontManager.addfont(path)
HAVE = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
CJK = [f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC", "WenQuanYi Micro Hei", "PingFang SC",
                   "Microsoft YaHei") if f in HAVE]
plt.rcParams.update({
    "font.family": [*CJK[:1], "DejaVu Sans"], "axes.unicode_minus": False,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "figure.dpi": 130, "savefig.bbox": "tight", "lines.linewidth": 2})


def ci(frame: pl.DataFrame, column: str) -> float:
    """按交易日聚类的 95% 置信半宽。"""
    x = frame.group_by("day").agg(pl.col(column).mean())[column].drop_nulls().to_numpy()
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


class Report:
    def __init__(self, out, algos):
        self.out, self.color, self.parts = out, {a: COLORS[i % len(COLORS)] for i, a in enumerate(algos)}, []

    def add(self, fig, name, title, note):
        path = self.out / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        data = base64.b64encode(path.read_bytes()).decode()
        self.parts.append(f"<h2>{html.escape(title)}</h2><p>{html.escape(note)}</p>"
                          f"<img alt='{html.escape(title)}' src='data:image/png;base64,{data}'>")


def panels(symbols, height=3.6):
    fig, axes = plt.subplots(1, len(symbols), figsize=(6.2 * len(symbols), height), squeeze=False)
    return fig, dict(zip(symbols, axes[0]))


def legend(ax):
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=4, borderaxespad=0.2)


def grouped(ax, r, labels, series, errors, ylabel):
    """分组竖条；series: algo → 数值列表。"""
    width = 0.8 / len(series)
    for k, (algo, values) in enumerate(series.items()):
        x = np.arange(len(labels)) + (k - (len(series) - 1) / 2) * width
        ax.bar(x, values, width * 0.9, color=r.color[algo], label=algo,
               yerr=errors[algo] if errors else None, error_kw=dict(ecolor=INK, lw=1))
        if len(labels) * len(series) <= 12:
            for xi, v, e in zip(x, values, errors[algo] if errors else [0] * len(x)):
                ax.annotate(f"{v:.2f}", (xi, v + e if v >= 0 else v - e), ha="center", va="bottom" if v >= 0 else "top",
                            fontsize=8, xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    ax.set_xticks(range(len(labels)), labels)
    ax.axhline(0, color=MUTED, lw=1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)


def by_key(parents, algos, key, values, column="is_bps"):
    cells = {a: [parents.filter((pl.col("algo") == a) & (pl.col(key) == v)) for v in values] for a in algos}
    return ({a: [x[column].mean() if x.height else np.nan for x in xs] for a, xs in cells.items()},
            {a: [ci(x, column) if x.height else 0 for x in xs] for a, xs in cells.items()})


def example(r, symbol, day, start, side, algos, minutes, cfg):
    fig, axes = plt.subplots(len(algos), 1, figsize=(12.4, 3.3 * len(algos)), sharex=True, squeeze=False)
    for ax, algo in zip(axes[:, 0], algos):
        order, window, fills, children, m = E.replay(symbol, day, start, side, algo, minutes, E.Sim(**cfg["sim"]), cfg["instrument"])
        sec = lambda ts: (ts - order.start) / E.SEC
        ok = [t for t in window if t.mid is not None]
        x = [sec(t.ts) for t in ok]
        ax.fill_between(x, [t.bids[0][0] for t in ok], [t.asks[0][0] for t in ok], step="post", color="#d9d9d9", label="买一–卖一")
        ax.axhline(m["arrival_mid"], color=MUTED, lw=1, ls="--", label="到达中间价")
        ax.axvspan(sec(order.deadline) * (1 - E.A.make(algo).urgent), sec(order.deadline), color="#f5f0e6", zorder=0, label="强制收尾段")
        for c in children:
            if c.tif == "GTC" and c.active:
                ax.hlines(c.limit, sec(c.active), sec(c.end or order.deadline), color=r.color[algo], lw=2, alpha=.45)
        for kind, marker in (("taker", "^" if side == "BUY" else "v"), ("maker", "o")):
            pts = [(sec(f[0]), f[2]) for f in fills if f[3] == kind]
            if pts:
                ax.scatter(*zip(*pts), s=60, marker=marker, color=r.color[algo], edgecolor="white", linewidth=1.2, zorder=5,
                           label={"taker": "主动吃单成交", "maker": "挂单成交"}[kind])
        ax.set_title(f"{algo}   IS {m['is_bps']:+.2f} bp（{m['is_ticks']:+.2f} 跳）  成交 {m['fill_rate']:.0%}  挂单占比 {m['maker_share'] or 0:.0%}")
        ax.set_ylabel("价格")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    axes[-1, 0].set_xlabel("距父单开始（秒）")
    fig.suptitle(f"{symbol} {day} {start} {'买入' if side == 'BUY' else '卖出'} {order.quantity:,}，窗口 {minutes:g} 分钟", x=0.125, ha="left")
    fig.tight_layout()
    r.add(fig, f"example_{symbol}", f"单笔父单回放：{symbol}", "灰带是盘口；横线是在场挂单；圆点为挂单成交，三角为吃单成交。")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="queue")
    p.add_argument("--compare", nargs="*", default=[], help="另外几组结果的 tag，画撮合假设敏感性")
    p.add_argument("--minutes", type=float, help="分组图用的窗口，默认结果中第一个 ≥2 的")
    p.add_argument("--split", default="test", choices=[*E.SPLITS, "all"], help="只用哪一段；默认测试集（2026 年）")
    p.add_argument("--example", nargs=4, action="append", metavar=("SYMBOL", "DAY", "HH:MM", "SIDE"))
    args = p.parse_args()
    out = E.RESULTS / args.tag
    cfg = json.loads((out / "config.json").read_text())

    def load(tag):
        f = pl.read_parquet(E.RESULTS / tag / "parents.parquet")
        return f if args.split == "all" else f.filter(pl.col("day").is_between(*E.SPLITS[args.split]))

    parents = load(args.tag)
    table = E.summarize(parents, cfg["algos"][0])
    algos, symbols = cfg["algos"], [s for s in cfg["symbols"] if s in parents["symbol"].unique()]
    all_minutes = sorted(parents["minutes"].unique())
    minutes = args.minutes or next((m for m in all_minutes if m >= 2), all_minutes[0])
    one = parents.filter(pl.col("minutes") == minutes)
    r = Report(out, algos)
    base = algos[0]

    # 1 各窗口的平均成本
    fig, ax = panels(symbols)
    for s in symbols:
        v, e = by_key(parents.filter(pl.col("symbol") == s), algos, "minutes", all_minutes)
        grouped(ax[s], r, [f"{m:g} 分钟" for m in all_minutes], v, e, "平均 IS（bp）")
        ax[s].set_title(s)
        legend(ax[s])
    r.add(fig, "cost_by_window", "不同执行窗口的平均执行成本", "Implementation Shortfall，正数为吃亏；误差线是按交易日聚类的 95% 区间。买卖各一半，方向性漂移相互抵消。")

    # 2 成本—风险
    fig, ax = panels(symbols)
    for s in symbols:
        for a in algos:
            t = table.filter((pl.col("group") == "all") & (pl.col("symbol") == s) & (pl.col("algo") == a)).sort("minutes")
            ax[s].plot(t["is_std_bps"], t["is_bps"], "-o", color=r.color[a], label=a, ms=8, mec="white")
            for m, x, y in t.select("minutes", "is_std_bps", "is_bps").iter_rows():
                ax[s].annotate(f"{m:g}m", (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8, color=MUTED)
        ax[s].set(title=s, xlabel="IS 标准差（bp）", ylabel="平均 IS（bp）")
        legend(ax[s])
    r.add(fig, "cost_risk", "成本与风险", "越靠左下越好：平均便宜且波动小。窗口越长，价格漂移带来的波动越大。")

    # 3 分布
    fig, ax = panels(symbols)
    for s in symbols:
        x = one.filter(pl.col("symbol") == s)
        lo, hi = x["is_bps"].quantile(0.01), x["is_bps"].quantile(0.99)
        for a in algos:
            v = np.sort(x.filter(pl.col("algo") == a)["is_bps"].to_numpy())
            ax[s].plot(v, np.arange(1, len(v) + 1) / len(v), color=r.color[a], label=a)
        ax[s].set(title=s, xlim=(lo, hi), xlabel="单笔 IS（bp）", ylabel="累计比例")
        legend(ax[s])
    r.add(fig, "distribution", f"单笔成本分布（{minutes:g} 分钟窗口）", "累计分布曲线：越靠左越好；只画 1%–99% 区间，尾部看汇总表的 p95 和 CVaR。")

    # 4 分年、分时段、分波动
    f = one.with_columns(pl.col("day").dt.year().cast(pl.String).alias("year"), pl.col("start").str.slice(0, 2).alias("hour"),
                         pl.when(pl.col("window_vol_bps") > pl.col("window_vol_bps").median().over("symbol"))
                         .then(pl.lit("高波动")).otherwise(pl.lit("低波动")).alias("vol"))
    for key, title in (("year", "分年"), ("hour", "分时段（窗口起点的小时）"), ("vol", "按窗口内波动分两半（事后分组）")):
        if key == "year" and f["year"].n_unique() == 1:
            continue
        fig, ax = panels(symbols, 3.2)
        for s in symbols:
            x = f.filter(pl.col("symbol") == s)
            labels = sorted(x[key].unique())
            v, e = by_key(x, algos, key, labels)
            grouped(ax[s], r, labels, v, e, "平均 IS（bp）")
            ax[s].set_title(s)
            legend(ax[s])
        r.add(fig, f"by_{key}", f"{title}的平均成本（{minutes:g} 分钟窗口）", "误差线为按交易日聚类的 95% 区间。")

    # 5 相对基准的累计节省
    if len(algos) > 1:
        fig, ax = panels(symbols)
        for s in symbols:
            x = one.filter(pl.col("symbol") == s)
            daily = x.group_by("day", "algo").agg(pl.col("is_bps").mean()).pivot("algo", index="day", values="is_bps").sort("day")
            for a in algos[1:]:
                ax[s].plot(daily["day"], (daily[base] - daily[a]).fill_null(0).cum_sum(), color=r.color[a], label=f"{a} 相对 {base}")
            ax[s].axhline(0, color=MUTED, lw=1)
            ax[s].xaxis.set_major_locator(matplotlib.dates.AutoDateLocator())
            ax[s].xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(ax[s].xaxis.get_major_locator()))
            ax[s].set(title=s, ylabel="累计日均节省（bp）")
            legend(ax[s])
        r.add(fig, "cumulative_saving", f"相对 {base} 的累计节省（{minutes:g} 分钟窗口）", "每日对当天所有父单的 IS 取平均，再逐日累加；向上表示比基准省。")

    # 6 成交构成
    fig, ax = panels(symbols, 3.2)
    for s in symbols:
        t = table.filter((pl.col("group") == "all") & (pl.col("symbol") == s) & (pl.col("minutes") == minutes))
        t = {row["algo"]: row for row in t.iter_rows(named=True)}
        cols = ("maker_share", "sweep_share", "completed")
        grouped(ax[s], r, ["挂单成交占比", "收尾吃单占比", "完成率"], {a: [t[a][c] for c in cols] for a in algos}, None, "比例")
        ax[s].set_title(s)
        legend(ax[s])
    r.add(fig, "composition", f"成交是怎么来的（{minutes:g} 分钟窗口）", "挂单占比高、收尾吃单少，说明被动策略真正拿到了价差；收尾吃单多说明挂单大多落空。")

    # 7 撮合假设敏感性
    if args.compare:
        rows = []
        for tag in [args.tag, *args.compare]:
            c = json.loads((E.RESULTS / tag / "config.json").read_text())["sim"]
            label = f"{'排队成交' if c['fill'] == 'queue' else '穿价才成交'}\n延迟 {c['latency_ms']:g}ms"
            x = E.summarize(load(tag), cfg["algos"][0])
            rows.append((label, x.filter((pl.col("group") == "all") & (pl.col("minutes") == minutes))))
        fig, ax = panels(symbols)
        for s in symbols:
            v = {a: [x.filter((pl.col("symbol") == s) & (pl.col("algo") == a))["is_bps"][0] for _, x in rows] for a in algos}
            grouped(ax[s], r, [lab for lab, _ in rows], v, None, "平均 IS（bp）")
            ax[s].set_title(s)
            legend(ax[s])
        r.add(fig, "sensitivity", f"撮合假设敏感性（{minutes:g} 分钟窗口）", "挂单类算法的结果取决于排队假设，真实水平应在两种假设之间。结论在两种假设下都成立才算稳。")

    # 8 单笔回放
    for symbol, day, start, side in args.example or [(s, str(one.filter(pl.col("symbol") == s)["day"].max()), "10:00", "BUY") for s in symbols]:
        example(r, symbol, date.fromisoformat(day), start, side, algos, minutes, cfg)

    cols = ["symbol", "minutes", "algo", "parents", "completed", "is_bps", "is_ticks", "is_net_bps", "is_std_bps", "is_p95_bps",
            "is_cvar95_bps", "vs_twap_bps", "vs_twap_std_bps", "maker_share", "sweep_share", "forecast_share", "markout5_bps", "children", "cancels",
            "diff_bps", "diff_t_day", "win_rate"]
    t = table.filter(pl.col("group") == "all").select([c for c in cols if c in table.columns])
    cell = lambda v: "" if v is None else f"{v:,.3f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else html.escape(str(v))
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in t.iter_rows())
    head = "".join(f"<th>{c}</th>" for c in t.columns)
    (out / "report.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>执行算法评价 {args.tag}</title>
<style>body{{font:15px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;max-width:1180px;margin:32px auto;padding:0 16px;color:{INK};background:#fff}}
img{{max-width:100%}}p{{color:{MUTED};margin:.2em 0 .6em}}table{{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto}}
td,th{{padding:4px 8px;border-bottom:1px solid {GRID};text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}</style>
<h1>执行算法评价：{args.tag}</h1>
<p>数据 {parents['day'].min()} 至 {parents['day'].max()}；父单 {parents.height // len(algos):,} 个 × {len(algos)} 个算法；
撮合 {html.escape(json.dumps(cfg['sim']))}；全样本中因到达时没有可用双边行情而跳过的窗口 {cfg['skipped_windows']} 个。指标定义见 README。</p>
<h2>汇总</h2><table><tr>{head}</tr>{body}</table>{''.join(r.parts)}""")
    print(out / "report.html")


if __name__ == "__main__":
    main()
