"""Render plan6 comparison figures from fully verified final statistics only.

No fitting, model selection, prediction averaging or new interval estimation.
The figure receipt is not a report or full experimental completion receipt.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def comparison_figure(results, field, baseline=None):
    """Use the frozen mean of seed metrics and the frozen family intervals."""
    import matplotlib.pyplot as plt
    symbol = results[0]['symbol']
    horizons = [1, 2, 4, 8, 16, 32] if symbol == 'IM' else [3, 6, 12, 24, 48, 96]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    families = [r['family'] for r in results]
    x = np.arange(len(families))
    for h, ax in enumerate(axes.flat):
        if baseline is None:
            values = np.asarray([r['seed_metrics'][field]['mean'][h] for r in results], float)
            std = np.asarray([r['seed_metrics'][field]['sample_std'][h] for r in results], float)
            ax.bar(x, values, color='#3974b5', label='Mean across 3 seed metrics')
            ax.errorbar(x, values, yerr=std, fmt='none', color='#152e47', capsize=2,
                        label='Seed sample SD (not confidence interval)')
            if field in ('mse', 'rmse', 'mae'):
                for name, color in (('P2_ridge', '#bc5a30'), ('zero', '#626262')):
                    ax.axhline(results[0]['baselines'][name]['metrics'][field][h],
                               color=color, linestyle='--', label=name)
            ylabel = {'mse': 'MSE (ticks squared)', 'rmse': 'RMSE (ticks)',
                      'mae': 'MAE (ticks)', 'pearson_ic': 'Pearson IC'}[field]
            if field == 'pearson_ic':
                ax.axhline(0, color='#888888', linewidth=.7)
        else:
            intervals = [r['baselines'][baseline]['family_daily']['intervals'][field] for r in results]
            values = np.asarray([v['observed'][h] for v in intervals], float)
            ax.scatter(x, values, color='#3974b5', label='Family point estimate', zorder=3)
            for index, interval in enumerate(intervals):
                low, high = interval['lower'][h], interval['upper'][h]
                if low is not None and high is not None:
                    ax.plot([index, index], [low, high], color='#3974b5', linewidth=2)
            ax.plot([], [], color='#3974b5', label='Pointwise 95% daily paired interval')
            ax.axhline(0, color='#888888', linewidth=.7)
            ylabel = f'MSE improvement vs {baseline} (%)'
        ax.set_title(f'{horizons[h]} seconds')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, families, rotation=65, ha='right')
        ax.grid(axis='y', alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9)
    fig.suptitle(f"{symbol} / {results[0]['split']} — {ylabel}\nAll registered families; undefined values left blank; historical evaluation")
    fig.tight_layout(rect=(0, .08, 1, .93))
    return fig


def quantile_figure(rows, symbol, split):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    horizons = [1, 2, 4, 8, 16, 32] if symbol == 'IM' else [3, 6, 12, 24, 48, 96]
    for row in rows:
        task, q = row['task'], row['summary']['quantile']
        label = f"{task['family']} / seed {task['seed']}"
        axes[0].plot(horizons, np.asarray(q['coverage_80'], float)*100, marker='.', label=label)
        axes[1].plot(horizons, q['mean_width_ticks'], marker='.', label=label)
    axes[0].axhline(80, color='black', linestyle='--', label='Nominal 80%')
    for ax, ylabel in zip(axes, ('Interval coverage (%)', 'Mean interval width (ticks)')):
        ax.set(xlabel='Horizon (seconds)', ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=7, ncol=2, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.suptitle(f'{symbol} / {split} — Ordered 10–90% intervals; all quantile tasks')
    fig.tight_layout(rect=(0, 0, 1, .94))
    return fig


def probability_figure(row, horizon):
    import matplotlib.pyplot as plt
    task = row['task']
    stats = row['summary']['probability'][horizon]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for category, ax in enumerate(axes):
        bins = stats['reliability_bins'][category]
        ax.plot(bins['predicted_frequency'], bins['actual_frequency'], marker='o')
        ax.plot([0, 1], [0, 1], color='grey', linestyle='--')
        ax.set(title=('Down', 'Zero', 'Up')[category], xlabel='Mean predicted probability',
               ylabel='Observed frequency', xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2)
    seconds = ([1, 2, 4, 8, 16, 32] if task['symbol'] == 'IM' else [3, 6, 12, 24, 48, 96])[horizon]
    fig.suptitle(f"{task['symbol']} / {row['split']} / {task['family']} / seed {task['seed']} / {seconds}s\nFixed probability bins; empty bins remain undefined")
    fig.tight_layout(rect=(0, 0, 1, .85))
    return fig


def monthly_figure(rows, reference):
    import matplotlib.pyplot as plt
    months = [r['month'] for r in reference]
    ridge = np.asarray([r['mean']['S'] for r in reference], float)
    zero = [r['zero']['S'] for r in reference]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for seed in (0, 1, 2):
        selected = sorted((r for r in rows if r['seed'] == seed), key=lambda r: r['month'])
        if [r['month'] for r in selected] != months:
            raise ValueError('Monthly family coverage differs from reference')
        values = np.asarray([r['mean']['S'] for r in selected], float)
        improvement = np.full_like(values, np.nan)
        np.divide(values, ridge, out=improvement, where=ridge != 0)
        axes[0].plot(months, values, marker='.', label=f'Seed {seed}')
        axes[1].plot(months, (1-improvement)*100, marker='.', label=f'Seed {seed}')
    axes[0].plot(months, ridge, '--', color='#bc5a30', label='P2 Ridge')
    axes[0].plot(months, zero, '--', color='#626262', label='Zero change')
    axes[0].set_ylabel('Six-horizon normalized error S')
    axes[1].set_ylabel('S improvement vs P2 Ridge (%)')
    axes[1].axhline(0, color='grey', linewidth=.7)
    for ax in axes:
        ax.tick_params(axis='x', rotation=65)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    first = rows[0]
    fig.suptitle(f"{first['symbol']} / {first['split']} / {first['family']} — Monthly seed metrics\nDescriptive only; no monthly model selection; undefined values left blank")
    fig.tight_layout(rect=(0, 0, 1, .88))
    return fig


def coverage_figure(row):
    import matplotlib.pyplot as plt
    horizons = [1, 2, 4, 8, 16, 32] if row['symbol'] == 'IM' else [3, 6, 12, 24, 48, 96]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(['Causally ready'], [100*row['causal_ready_fraction']], color='#3974b5')
    fractions = np.asarray(row['valid_label_count'], float)/row['causal_ready_count']
    axes[1].bar([str(h) for h in horizons], 100*fractions, color='#3974b5')
    axes[1].axhline(100*row['complete_label_count']/row['causal_ready_count'], color='#bc5a30',
                   linestyle='--', label='All six labels valid')
    axes[0].set(ylabel='Ready / eligible session snapshots (%)')
    axes[1].set(ylabel='Valid label / causal-ready snapshots (%)', xlabel='Horizon (seconds)')
    axes[1].legend()
    for ax in axes:
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f"{row['symbol']} / {row['split']} — Coverage with separate denominators\nFuture label availability never determines prediction readiness")
    fig.tight_layout(rect=(0, 0, 1, .88))
    return fig


def latency_figure(rows, symbol, purpose):
    import matplotlib.pyplot as plt
    rows = sorted(rows, key=lambda r: (r['task']['family'], r['task']['seed']))
    y = np.arange(len(rows))
    labels = [f"{r['task']['family']} / seed {r['task']['seed']} / {r['device']}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, .3*len(rows)+2)), sharey=True)
    for ax, batch in zip(axes, (1, 128)):
        for key, offset, color, label in (
                ('feature_generation', -.18, '#626262', 'Feature generation'),
                ('cached_feature_model_path', 0, '#3974b5', 'Cached features + model path'),
                ('feature_plus_model', .18, '#bc5a30', 'Features + model')):
            stats = [next(m for m in r['measurements'] if m['batch_size'] == batch)['timings'][key] for r in rows]
            ax.scatter([s['p50_ms'] for s in stats], y+offset, s=12, color=color, label=label)
            ax.hlines(y+offset, [s['p50_ms'] for s in stats], [s['p95_ms'] for s in stats], color=color)
        ax.set_xscale('log')
        ax.set(title=f'Batch {batch}: whole batch, all six horizons', xlabel='Measured milliseconds (log scale)')
        ax.set_yticks(y, labels)
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc='lower right', fontsize=8)
    fig.suptitle(f'{symbol} / {purpose} — Warm fixed-query timing\nDots: p50; segments: p50 to p95 of 20 repeats, not confidence intervals. Batch 128 is not single-event latency.')
    fig.tight_layout(rect=(0, 0, 1, .92))
    return fig


def verified_diagnostics(run, folder, ancillary):
    from development.predict.common.plan6_storage import digest
    receipt = read(folder/'complete.json')
    sources = {f"{r['task']['task_id']}/{r['split']}": r['metric_sha256'] for r in ancillary}
    if (receipt['source_metric_manifests'] != sources or receipt['final_tasks'] != 134 or
            receipt['selection_lock_sha256'] != digest(run/'selection.lock.json') or
            receipt['frozen_code_hash'] != read(run/'context.json')['code_hash']):
        raise ValueError('Diagnostic source evidence differs from final comparison')
    for name, expected in receipt['files'].items():
        if (folder/name).stat().st_size != expected['bytes'] or digest(folder/name) != expected['sha256']:
            raise ValueError('Diagnostic artifact changed')
    monthly, coverage = read(folder/'monthly.json'), read(folder/'coverage.json')
    if len(monthly) != receipt['monthly_rows'] or len(coverage) != receipt['coverage_rows']:
        raise ValueError('Diagnostic row counts changed')
    expected_keys = {(r['task']['task_id'], r['split']) for r in ancillary}
    if {(r['task_id'], r['split']) for r in coverage} != expected_keys or len(coverage) != len(expected_keys):
        raise ValueError('Diagnostic coverage is incomplete or duplicated')
    if {(r['task_id'], r['split']) for r in monthly} != expected_keys:
        raise ValueError('Monthly task-period coverage is incomplete')
    if len({(r['task_id'], r['split'], r['month']) for r in monthly}) != len(monthly):
        raise ValueError('Duplicate monthly diagnostics')
    return monthly, coverage, digest(folder/'complete.json')


def verified_latency(run, ancillary):
    from development.predict.common.plan6_storage import digest, verify_partition
    receipt = read(run/'audit/latency_complete.json')
    tasks = {r['task']['task_id']: r['task'] for r in ancillary}
    if (receipt['passed'] is not True or set(receipt['models']) != set(tasks) or
            receipt['selection_lock_sha256'] != digest(run/'selection.lock.json')):
        raise ValueError('Latency coverage or selection differs')
    rows = []
    for key, task in tasks.items():
        folder = run/'audit/latency'/key
        if digest(folder/'complete.json') != receipt['models'][key]:
            raise ValueError('Latency manifest changed')
        meta = verify_partition(folder)
        if (meta['identity']['task_id'] != key or
                meta['identity']['model_manifest_sha256'] != digest(run/'models'/key/'final_fit/complete.json')):
            raise ValueError('Latency model identity differs')
        value = read(folder/meta['attempt']/'timings.json')
        if value['task'] != task or value['all_repeat_predictions_exact'] is not True:
            raise ValueError('Latency task or repeat verification differs')
        if [m['batch_size'] for m in value['measurements']] != [1, 128]:
            raise ValueError('Latency batch coverage differs')
        rows.append({**value, 'device': meta['identity']['device']})
    return rows, digest(run/'audit/latency_complete.json')


def verified_inputs(run):
    """Reject partial runs before opening any final comparison results."""
    sys.path.insert(0, str(run/'source'))
    from development.predict.run_plan6 import verify_static, verify_code, validate_completed
    from development.predict.common.plan6_registry import verify_registry, FAMILIES
    from development.predict.common.plan6_final import final_entries, PERIODS
    from development.predict.common.plan6_storage import digest, verify_partition
    verify_static(run)
    context, tasks = read(run/'context.json'), read(run/'registry.json')
    verify_registry(tasks)
    if verify_code(run) != context['code_hash']:
        raise ValueError('Frozen scientific code changed')
    if not all((run/'completed'/f"{t['task_id']}.json").exists() for t in tasks):
        raise ValueError('Final figures require all 4299 development receipts')
    if not all(validate_completed(run, context, t) for t in tasks):
        raise ValueError('Development evidence failed verification')
    final = [e['task'] for e in final_entries(run)]
    if not all(validate_completed(run, context, t) for t in final):
        raise ValueError('Final figures require all 134 verified final tasks')
    folder = run/'metrics/final_comparison'
    meta = verify_partition(folder)
    expected = {t['task_id']: digest(run/'completed'/f"{t['task_id']}.json") for t in final}
    if (meta['identity']['completed_receipts'] != expected or
            meta['identity']['selection_lock_sha256'] != digest(run/'selection.lock.json') or
            meta['identity']['code_hash'] != context['code_hash']):
        raise ValueError('Comparison provenance differs from current verified final tasks')
    path = folder/meta['attempt']
    contexts = {}
    for symbol in ('IM', 'ETF'):
        for split in PERIODS:
            results = [read(path/f'{symbol}_{split}_{family}.json') for family in FAMILIES]
            if any((r['symbol'], r['split'], r['family']) != (symbol, split, family)
                   for r, family in zip(results, FAMILIES, strict=True)):
                raise ValueError('Comparison identity mismatch')
            if len({r['sample_set_id'] for r in results}) != 1:
                raise ValueError('Family sample sets differ')
            for name in ('P2_ridge', 'zero'):
                if any(r['baselines'][name]['metrics'] != results[0]['baselines'][name]['metrics'] for r in results):
                    raise ValueError('Baseline metrics differ between families')
            contexts[(symbol, split)] = results
    ancillary = read(path/'all_final_summaries.json')
    if {(r['task']['task_id'], r['split']) for r in ancillary} != {(t['task_id'], s) for t in final for s in PERIODS} or len(ancillary) != 268:
        raise ValueError('Ancillary task-period coverage differs')
    return contexts, ancillary, digest(folder/'complete.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    contexts, ancillary, source = verified_inputs(run)
    monthly, coverage, diagnostic_hash = verified_diagnostics(run, args.diagnostics.resolve(), ancillary)
    latency, latency_hash = verified_latency(run, ancillary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from development.predict.common.plan6_storage import digest, json_new
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    output.mkdir(parents=True, exist_ok=False)
    index = []
    def save(fig, name, identity):
        if shutil.disk_usage(output).free < 10*1024**3 + 64*1024**2:
            raise OSError('Figure output lacks space above the 10 GiB floor')
        files = {}
        for ext in ('png', 'svg'):
            path = output/f'{run.name}_{name}.{ext}'
            with path.open('xb') as stream:
                fig.savefig(stream, format=ext, dpi=150)
            files[path.name] = {'sha256': digest(path), 'bytes': path.stat().st_size}
        plt.close(fig)
        index.append({**identity, 'files': files})
    for (symbol, split), results in contexts.items():
        identity = {'symbol': symbol, 'split': split, 'sample_set_id': results[0]['sample_set_id']}
        for field in ('mse', 'rmse', 'mae', 'pearson_ic'):
            save(comparison_figure(results, field), f'{symbol}_{split}_{field}', {**identity, 'metric': field})
        for baseline in ('P2_ridge', 'zero'):
            save(comparison_figure(results, 'mse_improvement_percent', baseline),
                 f'{symbol}_{split}_improvement_{baseline}', {**identity, 'metric': 'mse_improvement_percent', 'baseline': baseline})
        quantiles = [r for r in ancillary if r['task']['symbol'] == symbol and r['split'] == split and 'quantile' in r['summary']]
        if quantiles:
            save(quantile_figure(quantiles, symbol, split), f'{symbol}_{split}_quantile',
                 {**identity, 'metric': 'coverage_80_and_mean_width', 'tasks': [r['task']['task_id'] for r in quantiles]})
        months = [r for r in monthly if r['symbol'] == symbol and r['split'] == split]
        reference = sorted((r for r in months if r['purpose'] == 'reference'), key=lambda r: r['month'])
        for result in results:
            rows = [r for r in months if r['purpose'] == 'mean' and r['family'] == result['family']]
            save(monthly_figure(rows, reference), f"{symbol}_{split}_{result['family']}_monthly",
                 {**identity, 'family': result['family'], 'metric': 'monthly_S_and_improvement'})
        coverage_rows = [r for r in coverage if r['symbol'] == symbol and r['split'] == split]
        fields = ('session_snapshot_denominator', 'causal_ready_count', 'causal_ready_fraction',
                  'valid_label_count', 'complete_label_count')
        if any(any(r[k] != coverage_rows[0][k] for k in fields) for r in coverage_rows):
            raise ValueError('Common final inference or label coverage differs between tasks')
        save(coverage_figure(coverage_rows[0]), f'{symbol}_{split}_coverage',
             {**identity, 'metric': 'causal_and_label_coverage', 'all_tasks_agree': True})
    for row in ancillary:
        if 'probability' in row['summary']:
            for h in range(6):
                save(probability_figure(row, h), f"{row['task']['task_id']}_{row['split']}_probability_h{h}",
                     {'task_id': row['task']['task_id'], 'split': row['split'], 'horizon_index': h,
                      'metric': 'class_probability_reliability', 'sample_set_id': row['sample_set_id']})
    for symbol in ('IM', 'ETF'):
        for purpose in ('mean', 'quantile', 'reference'):
            rows = [r for r in latency if r['task']['symbol'] == symbol and r['task']['purpose'] == purpose]
            save(latency_figure(rows, symbol, purpose), f'{symbol}_{purpose}_latency',
                 {'symbol': symbol, 'purpose': purpose, 'metric': 'latency_ms', 'tasks': [r['task']['task_id'] for r in rows]})
    json_new(output/'complete.json', {'comparison_manifest_sha256': source, 'exporter_sha256': digest(__file__),
        'diagnostic_manifest_sha256': diagnostic_hash, 'latency_receipt_sha256': latency_hash,
        'figures': index, 'fitted_models': 0, 'predictions_ensembled': False,
        'intervals': 'Frozen daily paired pointwise 95%; seed sample SD shown separately.',
        'all_experiments_complete': False, 'report_and_delivery_audit_required': True})


if __name__ == '__main__':
    main()
