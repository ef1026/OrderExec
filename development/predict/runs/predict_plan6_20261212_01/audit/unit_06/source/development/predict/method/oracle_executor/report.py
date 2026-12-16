"""Exact mother-order pairing against actual TWAP execution and signal-off control."""
from collections import Counter, defaultdict
import csv
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common.artifacts import shared, write_json, read_json, sha
from common.statistics import cluster_interval
from .experiment import KEYS, CONFIG, output_dir


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no report rows for {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_rows(rows):
    paired = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        if row["algo"] in paired[key]:
            raise ValueError("duplicate mother-order/strategy key")
        paired[key][row["algo"]] = row
    output = []
    for key, group in sorted(paired.items()):
        if set(group) != {"twap", "signal_off_v1", "oracle_v1"}:
            raise ValueError("missing mother-order strategy; cannot silently inner-join")
        t, o, b = (group[a]["is_bps"] for a in ("twap", "oracle_v1", "signal_off_v1"))
        assert np.isclose(o-t, (o-b)+(b-t), atol=1e-10)
        output.append({**dict(zip(KEYS, key)), "oracle_minus_twap": o-t,
                       "oracle_minus_off": o-b, "off_minus_twap": b-t})
    return output


def algorithm_summary(rows):
    costs = np.asarray([r["is_bps"] for r in rows])
    p95 = float(np.quantile(costs, .95))
    out = {"parents": len(rows), "days": len({r["day"] for r in rows}),
           "is_median_bps": float(np.median(costs)), "is_p95_bps": p95,
           "is_cvar95_bps": float(costs[costs >= p95].mean())}
    for name in ("is_bps", "is_ticks", "is_net_bps", "fill_rate", "completed", "unfilled",
                 "maker_share", "sweep_share", "forecast_share", "children", "cancels", "terminal_quote_age"):
        vals = [r[name] for r in rows if r.get(name) is not None]
        out[name] = float(np.mean(vals)) if vals else None
    return out


def comparison_summary(rows, column):
    values = np.asarray([r[column] for r in rows])
    day_values = defaultdict(list)
    for r in rows:
        day_values[r["day"]].append(r[column])
    sums = [sum(v) for _, v in sorted(day_values.items())]
    counts = [len(v) for _, v in sorted(day_values.items())]
    lo, hi = cluster_interval(sums, counts)
    return {"comparison": column, "parents": len(rows), "days": len(day_values),
            "delta_is_bps": float(values.mean()), "ci95_low": lo, "ci95_high": hi,
            "day_equal_delta_bps": float(np.mean(np.asarray(sums)/counts)),
            "win_rate": float((values < -1e-9).mean()), "tie_rate": float((abs(values) <= 1e-9).mean()),
            "loss_rate": float((values > 1e-9).mean())}


def summarize_experiment(root, run_id, split, fills):
    all_summaries, manifest = [], []
    for symbol in ("IM", "ETF"):
        for fill in fills:
            folder = output_dir(root, run_id, symbol, split, fill)
            files = sorted((folder/"daily").glob("*.parquet"))
            table = pa.concat_tables([pq.read_table(p) for p in files], promote_options="permissive")
            rows = table.to_pylist()
            pairs = paired_rows(rows)
            pq.write_table(table, folder/"parents.parquet")
            pq.write_table(pa.Table.from_pylist(pairs), folder/"paired_differences.parquet")
            groups = [("all", "all", rows, pairs)]
            for side in ("BUY", "SELL"):
                groups.append(("side", side, [r for r in rows if r["side"]==side], [r for r in pairs if r["side"]==side]))
            for month in sorted({r["day"][:7] for r in rows}):
                groups.append(("month", month, [r for r in rows if r["day"].startswith(month)],
                               [r for r in pairs if r["day"].startswith(month)]))
            summaries = []
            for group, value, selected, matched in groups:
                key = {"symbol": symbol, "split": split, "fill_mode": fill, "group": group, "value": value}
                for algo in ("twap", "signal_off_v1", "oracle_v1"):
                    summaries.append({**key, "algo": algo, **algorithm_summary([r for r in selected if r["algo"]==algo])})
                for comparison in ("oracle_minus_twap", "oracle_minus_off", "off_minus_twap"):
                    summaries.append({**key, **comparison_summary(matched, comparison)})
            write_csv(folder/"summary.csv", summaries)
            all_summaries.extend(summaries)
            daily = []
            for day in sorted({r["day"] for r in rows}):
                for algo in ("twap", "signal_off_v1", "oracle_v1"):
                    daily.append({"day": day, "algo": algo, **algorithm_summary([r for r in rows if r["day"]==day and r["algo"]==algo])})
                for comparison in ("oracle_minus_twap", "oracle_minus_off", "off_minus_twap"):
                    vals = [r[comparison] for r in pairs if r["day"]==day]
                    daily.append({"day": day, "comparison": comparison, "delta_is_bps": float(np.mean(vals)), "parents": len(vals)})
            write_csv(folder/"daily_summary.csv", daily)
            coverage = Counter()
            for p in sorted((folder/"decisions").glob("*.parquet")):
                for r in pq.read_table(p).to_pylist():
                    coverage["decisions"] += 1
                    coverage["eligible"] += int(r["eligible"])
                    coverage["history_ready"] += int(r["history_ready"])
                    coverage["missing_components"] += r["unavailable_missing"]
                    coverage["deadline_components"] += r["unavailable_deadline"]
                    coverage["signal_ioc"] += r["reason"] == "forecast_ioc"
                    coverage["no_signal_fallback"] += r["reason"] in ("history_not_ready", "no_available_horizon")
                    for h in r["available_horizons"]:
                        coverage[f"available_{h}s"] += 1
            coverage["signal_filled_quantity"] = sum(r["forecast_share"]*r["quantity"] for r in rows if r["algo"]=="oracle_v1")
            write_csv(folder/"signal_coverage.csv", [{"metric": k, "count": v,
                       "fraction_of_eligible_decisions": v/coverage["eligible"] if k.startswith("available_") and coverage["eligible"] else None}
                      for k, v in sorted(coverage.items())])
            cfg = {"config": CONFIG, "symbol": symbol, "split": split, "fill": fill,
                   "parent_count": len(pairs), "days": len(files), "paired_keys_verified": True,
                   "skipped_windows": sum(read_json(p)["skipped"] for p in (folder/"daily").glob("*.json"))}
            write_json(folder/"config.json", cfg)
            manifest.append({**cfg, "parents_sha256": sha(folder/"parents.parquet"),
                             "paired_sha256": sha(folder/"paired_differences.parquet")})
    out = shared(root, run_id)
    write_json(out/f"{split}_execution_complete.json", manifest)
    if split == "execution_validation":
        write_json(out/"execution_validation_complete.json", manifest)
    write_csv(out/f"execution_{split}_metrics.csv", all_summaries)
    write_report(out, split, all_summaries)
    return manifest


def write_report(out, split, rows):
    text = [f"# Oracle 与 TWAP 执行报告：{split}", "",
            "所有结果来自相同母单的三策略配对；负的成本差表示前者成本更低。模型预测未参与本实验。", ""]
    for symbol in ("IM", "ETF"):
        for fill in ("queue", "cross"):
            subset = [r for r in rows if r["symbol"]==symbol and r["fill_mode"]==fill and r["group"]=="all"]
            text += [f"## {symbol} / {fill}", ""]
            for r in subset:
                if "algo" in r:
                    text.append(f"- {r['algo']}：平均 IS {r['is_bps']:.6f} bps；完成率 {r['completed']:.2%}；成交比例 {r['fill_rate']:.2%}；P95 {r['is_p95_bps']:.6f}；CVaR95 {r['is_cvar95_bps']:.6f}。")
                else:
                    ci = "不可计算" if r['ci95_low'] is None else f"[{r['ci95_low']:.6f}, {r['ci95_high']:.6f}]"
                    text.append(f"- {r['comparison']}：{r['delta_is_bps']:.6f} bps；日级配对 bootstrap 95% 区间 {ci}；母单数 {r['parents']}，交易日 {r['days']}。")
            text.append("")
    text += ["## 解释边界", "", "Oracle−off 表示固定执行规则中启用准确价格信号的增量；off−TWAP 表示基础执行规则差异。Oracle−TWAP 不是纯预测贡献。", "",
             "IS 包括未成交数量的期末对手价估值，并非实际补成交；完成率和未成交量须同时阅读。market_twap 是行情基准，不能代替实际 TWAP 策略。", "",
             "queue 与 cross 是两种撮合假设，历史回放没有内生市场冲击；Oracle 不保证全局最优或真实可上线收益。2026 年属于已查看过基线的历史留出评价。", ""]
    (out/f"execution_report_{split}.md").write_text("\n".join(text))
