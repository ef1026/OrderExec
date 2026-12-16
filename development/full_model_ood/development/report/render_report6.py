"""Render the full plan6 reading report after all experimental results are verified."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from development.report.export_plan6_figures import (read, verified_inputs,
    verified_diagnostics, verified_latency)


def number(value):
    return '未定义' if value is None else f'{value:.6g}'


def interval(value):
    return f"{number(value['observed'])} [{number(value['lower'])}, {number(value['upper'])}]"


def table(headers, rows):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', '<br>')
    return '\n'.join(['| '+' | '.join(map(cell, headers))+' |',
                      '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(map(cell, row))+' |' for row in rows]])


def report_text(run_name, contexts, tests, selection, development, final, links, figures, acceptance):
    """Formatting only; statistics and decisions must already be frozen."""
    passed = sum(t['reject_005'] for t in tests)
    positive = sum(t['improvement_S'] is not None and t['improvement_S'] > 0 for t in tests)
    text = ['# 第六轮预测研究报告', '',
        f'运行：`{run_name}`。相对 P2 Ridge，44 项家族／品种／时期比较中，{positive} 项综合误差 S 的点估计下降，'
        f'{passed} 项通过预先登记的 Holm 5% 多重检验。全部家族均保留在下表；统计改善不等于执行收益。', '',
        '2025、2026 两段属于已暴露的历史研究评价，不能称为全新前向测试。'
        'MSE、RMSE、MAE 越小越好，误差改善百分比越大越好；负改善值表示劣于相应基线。'
        '本轮不评价执行收益，也不能保证未来不发生过拟合。', '',
        f"完整的逐种子、逐期限表见 [MSE／RMSE／MAE及配对区间]({links['horizons']})；"
        f"六期限综合结果见 [S、ΔS及改善率]({links['scores']})。"
        '表中 95% 区间来自按日配对重采样，是逐项区间；种子标准差不是置信区间。', '']
    test_map = {(t['symbol'], t['split'], t['family']): t for t in tests}
    for (symbol, split), results in contexts.items():
        text.extend([f'## {symbol} · {split}', ''])
        rows = []
        for r in results:
            t = test_map[(symbol, split, r['family'])]
            for baseline in ('P2_ridge', 'zero'):
                b = r['baselines'][baseline]
                ci = b['family_daily']['intervals']
                mean, std = r['seed_metrics']['S']['mean'], r['seed_metrics']['S']['sample_std']
                rows.append([r['family'], baseline, f'{number(mean)} ± {number(std)}',
                    number(b['metrics']['S']), interval(ci['delta_S']), interval(ci['S_improvement_percent']),
                    number(t['p_holm']) if baseline == 'P2_ridge' else '不属于44项主检验'])
        text.extend([table(['家族', '基线', 'S均值 ± 种子SD', '基线S', 'ΔS [95%区间]',
                           'S改善率% [95%区间]', 'Holm p'], rows), '',
            '三种子的预测未做平均或集成。RMSE、MAE和相对改善率先逐种子计算，再汇总；'
            '综合 S 使用该品种冻结的六期限评价尺度，不直接跨品种排名。', ''])
        for metric in ('mse', 'mse_improvement_percent'):
            for item in figures:
                if item.get('symbol') == symbol and item.get('split') == split and item['metric'] == metric:
                    text.extend([f"![{symbol} {split} {metric} {item.get('baseline', '')}]({item['image']})", ''])
    text.extend(['## 历史改善候选与关键期限保护', '',
        '历史改善候选要求两时期S均下降、对应Holm检验均支持，且冻结训练路线至少2/3开发折改善。'
        '关键期限保护另列，采用家族种子平均MSE；逐种子保护结果同时保存在明细中。'
        '所选路线的开发对照不自动证明由多轴选择拼出的最终组合在开发期已有同样证据。', '',
        table(['品种／家族', '历史改善候选', '路线改善折数', '关键期限两期≤1%恶化',
               '两期均优于零变化S', '全部种子两期均改善S', '最终组合完整开发覆盖'],
              [[f"{r['symbol']}/{r['family']}", '是' if r['historical_improvement_candidate'] else '否',
                f"{r['development_improving_folds']}/3",
                *['是' if r[k] else '否' for k in ('key_horizon_guard_both_periods','beats_zero_S_both_periods',
                    'all_seeds_improve_S_both_periods','final_combination_directly_registered_in_all_development_folds')]]
               for r in acceptance]), '',
        f"[完整晋级条件、逐种子结果与开发来源]({links['acceptance']})同时保留五日块重采样区间。"
        '“两期均优于零变化S”为否时，不能将相对Ridge改善说成优于全部基线。'
        '技术完成与预测接口验收另行核查，这张表本身不宣告升级成功。', '',
        '## 选择规则、输入和训练设置', '',
        '下列组合全部由截至2024年底的开发数据按预登记的一标准误差规则确定。'
        '模型容量、输入组、训练目标及历史窗口分别比较；未登记的高阶交互不能从这些轴向比较中识别。'
        '各轴选择与最终组合的差异，不能单独归因为某一种结构或特征的因果贡献。', ''])
    rows = []
    for key, axes in selection['selection'].items():
        rows.append([key, *[axes[a]['chosen'] for a in ('config', 'pack', 'mode', 'window')]])
    text.extend([table(['品种／家族', '容量配置', '输入组', '训练目标', '历史策略'], rows), '',
        f"完整输入列、模型结构和参数定义见 [冻结方案]({links['plan']})、[选择锁]({links['selection']})。"
        f"[最终模型参数索引]({links['final_models']})逐成员列出实际层结构、Dropout、权重衰减分组、优化器、"
        '实际训练轮数、参数量或树节点数、输入schema、预处理和完整训练曲线文件。'
        '索引只省略训练曲线数组本体，原数组文件及其路径、大小、SHA-256仍全部保留。', '',
        '## 覆盖率、月度稳定性、概率与区间', '',
        f"[覆盖率明细]({links['coverage']})分开报告因果可推理样本与未来标签有效样本；"
        '未来标签是否有效不决定是否生成预测。各期限标签覆盖和六标签共同覆盖使用不同统计项。', '',
        f"[月度统计]({links['monthly']})保留各家族、各种子和各期限，月份不用于重新选模。"
        f"[逐日配对明细]({links['paired_daily']})同时记录零变化基线日级S，"
        '仅作为事后标签变化强度描述，不形成输入、波动阈值或新增显著性检验。', '',
        f"概率logloss、Brier、混淆矩阵及可靠性分箱，分位数pinball、交叉率、80%区间覆盖和宽度见"
        f"[全部最终指标]({links['ancillary']})。分位数中位数不冒称条件均值；概率分类命中率不替代MSE。", ''])
    for item in figures:
        if item['metric'] in ('causal_and_label_coverage', 'coverage_80_and_mean_width'):
            text.extend([f"![{item['symbol']} {item['split']} {item['metric']}]({item['image']})", ''])
    text.extend(['## 稳健性、历史参照与时延', '',
        f"[44项主检验及Holm校正]({links['tests']})与[完整图表索引]({links['figures']})保留所有家族。"
        '逐家族原始比较文件还包含五日块重采样区间；未因结果不显著而缩小主检验家族。', '',
        f"[旧Ridge／MLP共同样本比较]({links['legacy']})单独列出。"
        '旧模型训练／选择协议和样本就绪门槛不同，部分历史标签曾用于旧模型选择，'
        '这些描述性结果不混入本轮44项主检验，也不作为公平前向改进证明。', '',
        f"[时延审计]({links['latency']})包含3次预热、20次重复、batch=1和128，"
        '计入全部六期限输出；分别记录特征生成、缓存特征下模型计算以及特征加模型。'
        '这是当前实现的固定查询暖启动测量，特征路径重算截至查询时点的历史前缀；'
        '不含原始文件I/O、模型加载、网络及执行器，也不是生产在线时延承诺。', ''])
    for item in figures:
        if item['metric'] == 'latency_ms':
            text.extend([f"![{item['symbol']} {item['purpose']} latency]({item['image']})", ''])
    text.extend(['## 完整性与复核入口', '',
        f"开发登记4299组，逻辑队列引用{development['logical_queue_references']}次；"
        f"已成功提交的fit次数按阶段为 `{json.dumps(development['actual_completed_fits_by_stage'], ensure_ascii=False)}`。"
        f"最终134组，实际成功提交fit次数按用途为 `{json.dumps(final['actual_completed_fits_by_purpose'], ensure_ascii=False)}`。"
        '这些计数与逻辑组数不同；未提交的中断尝试单列，不冒充已成功提交fit。', '',
        f"[全部候选及失败索引]({links['development']})、[开发fit清单]({links['development_fits']})、"
        f"[最终fit与模型清单]({links['final_models']})、[资源历史]({links['resources']})均可追溯至冻结运行。"
        '已完成结果只在哈希验证后复用；中断及旧attempt保留。', '',
        '预测数组按日只在内存／显存计算，不累计全时期输出；保留逐日充分统计、样本键和输出哈希。'
        '模型权重全部保留，需要逐样本结果时用冻结模型重算并校验哈希。', '',
        '本文的数值表和图均来源于冻结统计，不通过重新训练或重新选择生成。'
        '未超过基线也可作为完整实验结果，但不能据此宣称模型升级成功。', ''])
    return '\n'.join(text)


def checked_export(folder):
    from development.predict.common.plan6_storage import digest
    receipt = read(folder/'complete.json')
    for name, spec in receipt['files'].items():
        if (folder/name).stat().st_size != spec['bytes'] or digest(folder/name) != spec['sha256']:
            raise ValueError(f'Report input artifact changed: {folder/name}')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'diagnostics', 'figures', 'development-inventory', 'final-inventory', 'acceptance'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    contexts, ancillary, comparison_hash = verified_inputs(run)
    from development.predict.common.plan6_storage import digest, json_new, verify_partition
    _, _, diagnostics_hash = verified_diagnostics(run, args.diagnostics, ancillary)
    _, latency_hash = verified_latency(run, ancillary)
    development = checked_export(args.development_inventory)
    final = checked_export(args.final_inventory)
    acceptance_receipt = checked_export(args.acceptance)
    acceptance = read(args.acceptance/'acceptance.json')
    expected_families = {(symbol, r['family']) for (symbol,_), rows in contexts.items() for r in rows}
    if (acceptance_receipt['comparison_manifest_sha256'] != comparison_hash or
            acceptance_receipt['selection_lock_sha256'] != digest(run/'selection.lock.json') or
            acceptance_receipt['records'] != 22 or len(acceptance) != 22 or
            {(r['symbol'],r['family']) for r in acceptance} != expected_families):
        raise ValueError('Acceptance coverage or provenance differs')
    locked_metrics = read(run/'selection.lock.json')['metric_manifests']
    for record in acceptance:
        for fold in record['development_route']:
            sources = {**fold['model_metric_sha256'], fold['ridge_task_id']: fold['ridge_metric_sha256']}
            if any(locked_metrics[key] != value for key,value in sources.items()):
                raise ValueError('Acceptance development evidence differs from selection lock')
    registry = read(run/'registry.json')
    expected_development = {t['task_id']: digest(run/'completed'/f"{t['task_id']}.json") for t in registry}
    expected_final = {r['task']['task_id']: digest(run/'completed'/f"{r['task']['task_id']}.json") for r in ancillary}
    if (development['development_coverage_complete'] is not True or
            development['completed_receipts_verified'] != expected_development or
            final['final_tasks'] != 134 or final['completed_receipts'] != expected_final or
            final['selection_lock_sha256'] != digest(run/'selection.lock.json')):
        raise ValueError('Model inventories do not cover this completed run')
    figure_receipt = read(args.figures/'complete.json')
    if (figure_receipt['comparison_manifest_sha256'] != comparison_hash or
            figure_receipt['diagnostic_manifest_sha256'] != diagnostics_hash or
            figure_receipt['latency_receipt_sha256'] != latency_hash):
        raise ValueError('Figure provenance differs from report inputs')
    report = ROOT/'development/report/report6.md'
    if report.exists():
        raise FileExistsError('Existing report6.md is preserved')
    relative = lambda p: os.path.relpath(Path(p).resolve(), report.parent)
    figures = []
    for item in figure_receipt['figures']:
        for name, spec in item['files'].items():
            if (args.figures/name).stat().st_size != spec['bytes'] or digest(args.figures/name) != spec['sha256']:
                raise ValueError('Figure artifact changed')
        png = next(name for name in item['files'] if name.endswith('.png'))
        figures.append({**item, 'image': relative(args.figures/png)})
    identity_fields = ('metric', 'symbol', 'split', 'family', 'baseline', 'purpose', 'task_id', 'horizon_index')
    figure_key = lambda value: tuple(value.get(k) for k in identity_fields)
    expected_figures = []
    for (symbol, split), results in contexts.items():
        common = {'symbol': symbol, 'split': split}
        expected_figures.extend({**common, 'metric': metric} for metric in
            ('mse', 'rmse', 'mae', 'pearson_ic', 'causal_and_label_coverage', 'coverage_80_and_mean_width'))
        expected_figures.extend({**common, 'metric': 'mse_improvement_percent', 'baseline': baseline}
                                for baseline in ('P2_ridge', 'zero'))
        expected_figures.extend({**common, 'metric': 'monthly_S_and_improvement', 'family': r['family']} for r in results)
    expected_figures.extend({'metric': 'latency_ms', 'symbol': symbol, 'purpose': purpose}
                           for symbol in ('IM', 'ETF') for purpose in ('mean', 'quantile', 'reference'))
    expected_figures.extend({'metric': 'class_probability_reliability', 'split': row['split'],
                            'task_id': row['task']['task_id'], 'horizon_index': h}
                           for row in ancillary if 'probability' in row['summary'] for h in range(6))
    if (len(figures) != len(expected_figures) or
            {figure_key(f) for f in figures} != {figure_key(f) for f in expected_figures}):
        raise ValueError('Figure coverage is incomplete, duplicated or outside the registered report')
    comparison = run/'metrics/final_comparison'
    comp_meta = verify_partition(comparison)
    comp = comparison/comp_meta['attempt']
    legacy = run/'metrics/legacy_comparison'
    legacy_meta = verify_partition(legacy)
    if legacy_meta['identity']['code_hash'] != read(run/'context.json')['code_hash']:
        raise ValueError('Legacy comparison source code differs')
    tests = read(comp/'primary_tests_44.json')['tests']
    if len(tests) != 44 or len({(t['symbol'],t['split'],t['family']) for t in tests}) != 44:
        raise ValueError('Incomplete or duplicated primary test family')
    attachment = report.parent/f'report6_{run.name}_tables'
    if shutil.disk_usage(report.parent).free < 10*1024**3 + 64*1024**2:
        raise OSError('Report output lacks space above the 10 GiB floor')
    attachment.mkdir(exist_ok=False)
    for stem, expected in (('horizon_comparisons', 1584), ('score_comparisons', 264)):
        rows = read(comp/f'{stem}.json')
        if len(rows) != expected:
            raise ValueError('Incomplete comparison table')
        with (attachment/f'{stem}.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    paths = {'horizons': attachment/'horizon_comparisons.csv', 'scores': attachment/'score_comparisons.csv',
        'plan': run/'plan6_snapshot.md', 'selection': run/'selection.lock.json',
        'final_models': args.final_inventory/'final_model_inventory.jsonl',
        'coverage': args.diagnostics/'coverage.json', 'monthly': args.diagnostics/'monthly.json',
        'paired_daily': args.diagnostics/'paired_daily.jsonl', 'ancillary': comp/'all_final_summaries.json',
        'tests': comp/'primary_tests_44.json', 'figures': args.figures/'complete.json',
        'acceptance': args.acceptance/'acceptance.json',
        'legacy': legacy/legacy_meta['attempt']/'comparisons.json', 'latency': run/'audit/latency_complete.json',
        'development': args.development_inventory/'candidate_ledger.jsonl',
        'development_fits': args.development_inventory/'fit_inventory.jsonl', 'resources': run/'scheduling'}
    text = report_text(run.name, contexts, tests, read(run/'selection.lock.json'), development, final,
                       {k: relative(p) for k,p in paths.items()}, figures, acceptance)
    with report.open('x') as stream:
        stream.write(text)
    json_new(attachment/'complete.json', {'report_sha256': digest(report), 'renderer_sha256': digest(__file__),
        'comparison_sha256': comparison_hash, 'diagnostics_sha256': diagnostics_hash, 'latency_sha256': latency_hash,
        'figures_sha256': digest(args.figures/'complete.json'),
        'development_inventory_sha256': digest(args.development_inventory/'complete.json'),
        'final_inventory_sha256': digest(args.final_inventory/'complete.json'),
        'acceptance_sha256': digest(args.acceptance/'complete.json'),
        'legacy_comparison_sha256': digest(legacy/'complete.json'),
        'files': {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in attachment.iterdir() if p.is_file()},
        'all_experiments_complete': False, 'delivery_audit_and_local_sync_required': True})


if __name__ == '__main__':
    main()
