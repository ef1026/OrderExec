"""Final deliverable audit and independent prediction/execution reports."""
import csv
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .artifacts import shared, read_json, write_json, sha, config_fingerprint
from .training import registrations, unique_models, model_dir, Predictor
from .market import HORIZONS
from .prediction_evaluation import write_csv
from .validation import formal_guard


def csv_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def number(value):
    return "NA" if value is None or value=="" else f"{float(value):.6g}"


def prediction_report(root, run_id):
    out = shared(root, run_id)
    rows, calibration, daily = [], [], []
    for split in ("model_validation", "final_evaluation"):
        rows.extend(csv_rows(out/f"prediction_{split}_metrics.csv"))
        calibration.extend(csv_rows(out/f"prediction_{split}_calibration.csv"))
        daily.append(pq.read_table(out/f"prediction_{split}_daily_metrics.parquet"))
    write_csv(out/"prediction_metrics.csv", rows)
    write_csv(out/"prediction_calibration.csv", calibration)
    pq.write_table(pa.concat_tables(daily), out/"prediction_daily_metrics.parquet")
    text = ["# 独立预测评价报告", "", f"运行编号：{run_id}。预测评价没有使用执行收益，也没有把模型接入执行器。", "",
            "训练：2022-07-22 至 2024-12-31；模型验证：2025 上半年；最终历史留出评价：2026-01-01 至 2026-11-30。2025 下半年不用于选择预测模型。2026 基线曾被查看，不能声称完全未见。", "",
            "每品种使用共同样本键、完整 60 秒历史和全部六个有效标签。训练每日最多 2,000 条；验证与最终评价使用全部共同有效样本。标签是容差内第一个未来观测，不是插值后的精确时点价格。", "",
            "分位数变换仅拟合训练集；六目标训练期均值、总体标准差用于目标缩放。Ridge 扫描预设六个 alpha 候选；MLP 为 d→64→32→6、AdamW、最多 50 epoch、patience=5，三个种子全部报告。", "",
            "## 运行规模与等价关系", "", "登记 40 个 Ridge 配置、40 个 MLP 配置（各 3 种子），合计 160 个登记运行。E3/E5 的五个 lambda 在一档权重为 1 时完全等价，共实际拟合 24 个 Ridge 和 72 个 MLP。别名只引用同一模型，不视为重复独立证据。见 experiment_registry.json。", "",
            "lambda 是档位衰减：E1 在原始挂量汇总前应用，E2/E4/E6 在分位数变换后应用，不代表 Ridge alpha 或 AdamW weight_decay。", "",
            "## 全部配置结果", "", "以下按配置报告：验证六目标标准化 MSE；最终同指标；按期限顺序的最终 skill（1−模型 MSE/零变化 MSE）。MLP 给出三种子均值，±为样本标准差；不选择最好种子。负 skill 表示弱于零变化预测。", ""]
    for symbol in HORIZONS:
        text += [f"### {symbol}：期限 {list(HORIZONS[symbol])} 秒", ""]
        for method in ("ridge", "mlp"):
            configs = sorted({r["config"] for r in rows if r["symbol"]==symbol and r["method"]==method})
            for config in configs:
                val = [r for r in rows if r["symbol"]==symbol and r["method"]==method and r["config"]==config and r["split"]=="model_validation"]
                final = [r for r in rows if r["symbol"]==symbol and r["method"]==method and r["config"]==config and r["split"]=="final_evaluation"]
                scores = lambda rr: [float(r["mean_six_standardized_mse"]) for r in rr if int(r["horizon"])==HORIZONS[symbol][0]]
                v, f = scores(val), scores(final)
                skills = [np.mean([float(r["skill"]) for r in final if int(r["horizon"])==h and r["skill"]!=""]) for h in HORIZONS[symbol]]
                alias = f"；引用 {val[0]['canonical_config']}" if val[0]["is_alias"]=="True" else ""
                spread = f" ± {np.std(f, ddof=1):.6g}" if len(f)>1 else ""
                text.append(f"- {method} / {config}：验证 {np.mean(v):.6g}；最终 {np.mean(f):.6g}{spread}；skill [{', '.join(number(s) for s in skills)}]{alias}。")
        text += ["", "逐期限 MSE/MAE、零变化基准、skill、总体 IC、逐日 IC、方向混淆、真实零比例、非零方向准确率及日级置信区间见 prediction_metrics.csv；逐日原始统计见 prediction_daily_metrics.parquet。", ""]
    text += ["## 非线性模型的增量与不确定性", "",
             "prediction_final_evaluation_paired_comparisons.csv 给出每个 MLP 种子相对同配置 Ridge 的 MSE 差。负数为 MLP 更好；区间按交易日有放回抽取 2,000 次、seed=0，日内样本共同抽取并按总样本数重算。日均 IC 是日等权，总体 IC 是所有样本的相关系数，两者不混用。", "",
             "prediction_final_evaluation_seed_summary.csv 给出三个种子的均值和样本标准差。不能把不同种子或重叠时间样本当成额外独立交易日。少于两个有效交易日时不报告可靠性区间。", "",
             "prediction_calibration.csv 使用模型验证预测的十分位边界，重复边界合并，外侧无穷，常量预测只有一箱；最终期没有重新估计边界或做事后校准。", "",
             "## 数据保留与排除", "", "P0 的 sample_counts.csv、alignment_report.csv 记录训练期原始盘口、间隔、容差前后保留率和重复目标。prediction_sample_counts.parquet 记录本轮各日期与时段的完整历史、六标签、公共样本及采样数量。ETF 2022-09-02 的已知残缺保持原样，不补值、不按收益删日。", "",
             "各模型分日预测文件含样本键、目标期限、真实标签、预测和实际匹配时刻；在线 Predictor.predict 接口只接受原始历史特征，不接收任何未来字段。", "",
             "全部配置披露用于比较已有方案，不对 2026 结果做事后重训、挑种子或增加超参数。是否将真实预测接入执行器属于下一阶段决定。", ""]
    (out/"prediction_report.md").write_text("\n".join(text))


def report(root, run_id):
    out = shared(root, run_id)
    formal_guard(root, run_id)
    checks = []
    def checked(name, detail):
        checks.append({"requirement": name, "passed": True, "evidence": detail})
    assert len(registrations())==160 and len(unique_models())==96
    registry = read_json(out/"experiment_registry.json")
    assert registry==registrations()
    checked("A 全部配置与等价映射", {"registered_runs": 160, "unique_fitted_models": 96})
    for split in ("model_validation", "final_evaluation"):
        summary = read_json(out/f"prediction_{split}_complete.json")
        assert summary["config_fingerprint"] == config_fingerprint(root, run_id)
        assert len(summary["models"])==160
        assert summary["metrics_sha256"] == sha(out/f"prediction_{split}_metrics.csv")
        for r in unique_models():
            folder = model_dir(root, run_id, r["symbol"], r["method"], r["group"], r["decay"], r["seed"])
            Predictor(folder)
            prediction_dir = folder/"predictions"/split
            manifest = read_json(prediction_dir/"complete.json")
            data = read_json(out/"datasets"/r["symbol"]/split/"manifest.json")
            assert manifest["rows"] == data["rows"]
            assert sum(d["rows"] for d in manifest["predictions"]) == data["rows"]
            for day in manifest["predictions"]:
                assert sha(prediction_dir/f"{day['day']}.parquet") == day["sha256"]
        checked(f"A {split} 全量预测文件", {"unique_models": 96, "summary_sha256": sha(out/f"prediction_{split}_complete.json")})
    from method.oracle_executor.experiment import output_dir
    from method.oracle_executor.report import paired_rows
    for split in ("execution_validation", "final_evaluation"):
        complete = read_json(out/f"{split}_execution_complete.json")
        assert {(r["symbol"], r["fill"]) for r in complete}=={(s, f) for s in HORIZONS for f in ("queue", "cross")}
        for r in complete:
            folder = output_dir(root, run_id, r["symbol"], split, r["fill"])
            assert sha(folder/"parents.parquet")==r["parents_sha256"]
            assert sha(folder/"paired_differences.parquet")==r["paired_sha256"]
            rows = pq.read_table(folder/"parents.parquet").to_pylist()
            pairs = paired_rows(rows)
            assert len(pairs)==r["parent_count"] and {p["side"] for p in pairs}=={"BUY", "SELL"}
            assert len(pairs)*3 == len(rows)
            for required in ("summary.csv", "daily_summary.csv", "signal_coverage.csv", "config.json"):
                assert (folder/required).exists()
        checked(f"B/C {split} 两品种双撮合三策略严格配对", complete)
    protected = read_json(out/"code_manifest.json")
    for name in ("algos.py", "evaluate.py", "requirements.txt", "plan/plan1.md"):
        assert sha(Path(root)/name)==protected[name]
    data_files = read_json(out/"data_manifest.json")["files"]
    for entry in data_files:
        assert sha(Path(root)/entry["path"])==entry["sha256"]
    checked("原代码与全部原始行情未改", {"parquet_files": len(data_files), "protected_code": ["algos.py", "evaluate.py", "requirements.txt", "plan/plan1.md"]})
    for gate in ("p0_pass.json", "tests_pass.json", "smoke_pass.json", "models_frozen.json", "execution_frozen.json", "formal_stage_frozen.json"):
        assert (out/gate).exists()
        checked(gate, {"sha256": sha(out/gate)})
    resource_rows = [json.loads(line) for line in (out/"scheduling/resource_history.jsonl").read_text().splitlines()]
    assert max(r["active"] for r in resource_rows)<=32
    resource_summary = {"max_concurrent_tasks": max(r["active"] for r in resource_rows),
                        "tiers_observed": sorted({r["tier"] for r in resource_rows}),
                        "max_cpu_percent": max(r["cpu_percent"] for r in resource_rows),
                        "min_available_host_bytes": min(r["memory_available"] for r in resource_rows),
                        "resource_backoffs": sum(r["reason"]=="resource_backoff" for r in resource_rows)}
    write_json(out/"resource_summary.json", resource_summary)
    checked("全局共享并发预算与资源记录", resource_summary)
    prediction_report(root, run_id)
    execution = ["# Oracle 执行与实际 TWAP 对照", "", f"运行编号：{run_id}。规则预先固定，执行验证期没有用于搜索新的参数。", ""]
    for split in ("execution_validation", "final_evaluation"):
        execution.append((out/f"execution_report_{split}.md").read_text())
    execution += ["## 资源与追溯", "", f"全局最大并发任务 {resource_summary['max_concurrent_tasks']}；观察档位 {resource_summary['tiers_observed']}。完整资源采样与升降档原因在 scheduling/resource_history.jsonl。", "",
                  "所有结果已完成三策略母单键配对；指标从 parents.parquet 可重算。daily/*.json 保存每个交易日各方向首个有效母单的原始窗口、参数、子单和成交轨迹。过滤数量在 config.json，逐决策信号记录在 decisions/。", ""]
    (out/"execution_report.md").write_text("\n".join(execution))
    write_json(out/"execution_checklist.json", {"passed": True, "run_id": run_id, "checks": checks,
               "failed_tasks": [], "unfinished_items": [], "prediction_report_sha256": sha(out/"prediction_report.md"),
               "execution_report_sha256": sha(out/"execution_report.md")})
