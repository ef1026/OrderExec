"""Render report2 from frozen CSVs; do not modify experiment artifacts."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent / 'execution/runs/oracle_twap_20261205_02'
FIGURES = ROOT / 'figures'
COLORS = ['#3974b5', '#df8533']
GRID = [.25, .5, 1, 2, 4]
PREFIX = 'report2_oracle_twap_20261205_02'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False})


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def select(rows, **keys):
    matches = [r for r in rows if all(str(r[k]) == str(v) for k, v in keys.items())]
    assert len(matches) == 1, (keys, len(matches))
    return matches[0]


def annotate(ax, x, value, error=0, digits=3):
    ax.annotate(f'{value:+.{digits}f}',
                (x, value + error if value >= 0 else value - error),
                xytext=(0, 4 if value >= 0 else -12), textcoords='offset points',
                ha='center', fontsize=8)


def finish(fig, name, title):
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(FIGURES / f'{PREFIX}_{name}.png', dpi=155)
    plt.close(fig)


selected = json.loads((RUN / 'selected.json').read_text())['candidates']
frames = {s: read_csv(RUN / 'metrics' / s / 'summary.csv')
          for s in ('validation', 'evaluation')}
for split, rows in frames.items():
    fig, axes = plt.subplots(5, 2, figsize=(12, 14))
    for j, symbol in enumerate(('IM', 'ETF')):
        heights = [float(r['saving_bps']) for r in rows
                   if r['symbol'] == symbol and r['kind'] == 'oracle' and r['fill'] == 'queue']
        lo, hi = min(0, min(heights)), max(0, max(heights))
        pad = max(hi - lo, .01) * .22
        for i, gamma in enumerate(GRID):
            ax = axes[i, j]
            for scheme, color, offset in zip(('A', 'B'), COLORS, (-.18, .18)):
                candidate = select(selected, symbol=symbol, scheme=scheme)
                values = [select(rows, symbol=symbol, scheme=scheme, kind='oracle', fill='queue',
                                 gamma=float(gamma), xi_scale=float(xi)) for xi in GRID]
                bars = ax.bar(np.arange(5) + offset, [float(r['saving_bps']) for r in values],
                              width=.36, color=color, label=f'Scheme {scheme}')
                for k, (bar, row) in enumerate(zip(bars, values)):
                    annotate(ax, k + offset, float(row['saving_bps']))
                    if row['strategy'] == candidate['strategy']:
                        bar.set_edgecolor('#222'); bar.set_linewidth(1.6); bar.set_hatch('//')
            ax.set(title=f'{symbol} | gamma = {gamma:g}', xlabel='Future-cost multiplier (xi scale)',
                   ylabel='Mean IS saving (bp)', ylim=(lo - pad, hi + pad))
            ax.set_xticks(range(5), [f'{v:g}' for v in GRID])
            ax.axhline(0, color='#777', lw=.7); ax.grid(axis='y', alpha=.18)
            if i == 0: ax.legend(fontsize=8, ncol=2)
    period = '2025 H2 validation' if split == 'validation' else '2026 historical evaluation'
    finish(fig, f'{split}_sweep', f'All gamma / xi settings | Oracle vs matching TWAP | {period}\n'
           'Higher is better; hatched bar = frozen validation candidate; queue = cross')

fig, axes = plt.subplots(3, 2, figsize=(12, 10))
for j, symbol in enumerate(('IM', 'ETF')):
    for k, (scheme, color) in enumerate(zip(('A', 'B'), COLORS)):
        candidate = select(selected, symbol=symbol, scheme=scheme)
        r = select(frames['evaluation'], strategy=candidate['strategy'], fill='queue')
        b = select(frames['evaluation'], symbol=symbol, scheme=scheme, kind='twap', fill='queue')
        values = [float(r['saving_bps']), float(b['cvar95_is_bps']) - float(r['cvar95_is_bps']),
                  100 * (float(r['completion']) - float(b['completion']))]
        for i, value in enumerate(values):
            ax = axes[i, j]
            ax.bar(k, value, width=.5, color=color)
            top = bottom = 0
            if i == 0:
                bottom = value - float(r['saving_ci_low']); top = float(r['saving_ci_high']) - value
                ax.errorbar(k, value, yerr=np.array([[bottom], [top]]), fmt='none', ecolor='#333', capsize=3)
            annotate(ax, k, value, top if value >= 0 else bottom, 4 if i == 2 else 3)
    for i, label in enumerate(('Mean IS saving (bp)', 'CVaR95 saving (bp)', 'Completion change (pp)')):
        ax = axes[i, j]
        ax.set(title=symbol, ylabel=label)
        ax.set_xticks([0, 1], ['Scheme A', 'Scheme B'])
        ax.axhline(0, color='#777', lw=.7); ax.grid(axis='y', alpha=.18); ax.margins(y=.3)
finish(fig, 'quality', 'Frozen validation candidates | 2026 historical evaluation\n'
       'Higher is better in every panel; mean-cost error bars = daily bootstrap 95% CI')

daily = read_csv(RUN / 'metrics/evaluation/daily.csv')
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, symbol in zip(axes, ('IM', 'ETF')):
    for scheme, color in zip(('A', 'B'), COLORS):
        candidate = select(selected, symbol=symbol, scheme=scheme)
        monthly = defaultdict(lambda: [0., 0])
        for r in daily:
            if r['strategy'] == candidate['strategy'] and r['fill'] == 'queue':
                bucket = monthly[r['day'][:7]]
                bucket[0] += float(r['saving_bps']) * int(r['parents'])
                bucket[1] += int(r['parents'])
        months = sorted(monthly)
        ax.plot(range(len(months)), [monthly[m][0] / monthly[m][1] for m in months],
                'o-', ms=3, color=color, label=f'Scheme {scheme}')
    ax.set_xticks(range(len(months)), [m[2:] for m in months], rotation=60, fontsize=7)
    ax.set(title=symbol, ylabel='Mean saving vs TWAP (bp)')
    ax.axhline(0, color='#777', lw=.7); ax.grid(alpha=.15); ax.legend(fontsize=8)
finish(fig, 'monthly', 'Monthly stability of frozen validation candidates\n'
       '2026 historical evaluation; higher is better; parent-count-weighted monthly means')
