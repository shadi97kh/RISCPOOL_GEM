"""Draw the method-comparison figure and the refinement figure from saved summaries.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/redraw_results.py

Nothing is recomputed. The data are in results_plot_data.json next to this
script: each block holds the rows of one summary table, as strings, and the
path of the table it was taken from. The figures are written to
bounds/benchmark/figures/:

    comparison.{pdf,svg,png}   conservative, sharp and local-profile bounds on
                               the matched six-condition panel (coverage, width,
                               time, decisions withheld, width reduction) and the
                               width reduction in each of the 36 scenarios
    dependence.{pdf,svg,png}   refinement by sub-boxes: width reduction against
                               the number of sub-boxes, share of the gain on the
                               measured target, and the remaining endpoint gaps
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((Path(__file__).resolve().parent / 'results_plot_data.json').read_text())
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
COLORS = {'conservative': '#7e8791', 'sharp': '#227d91', 'profile': '#b66739'}
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'legend.fontsize': 7.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=260, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def comparison():
    rows = DATA['B_by_cell']['rows']
    paired = DATA['B_paired_by_cell']['rows']
    conditions = [str(i) for i in range(6)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.45))
    fig.subplots_adjust(left=.055, right=.99, bottom=.23, top=.93, wspace=.40, hspace=.64)
    panels = [(axes[0, 0], 'coverage', 'a  Both-target coverage'),
              (axes[0, 1], 'width', 'b  Response interval width'),
              (axes[0, 2], 'mean_ms', 'c  Computation time (ms)'),
              (axes[1, 1], 'abstention', 'e  Decisions withheld')]
    for method in ['conservative', 'sharp', 'profile']:
        rs = sorted([r for r in rows if r['method'] == method], key=lambda r: int(r['cell']))
        assert len(rs) == 6
        for ax, metric, title in panels:
            ax.errorbar(range(6), [float(r[metric]) for r in rs],
                        yerr=[float(r[metric + '_fixture_sd']) for r in rs],
                        marker='o', ms=3, lw=1, color=COLORS[method],
                        label={'conservative': 'Conservative', 'sharp': 'Sharp',
                               'profile': 'Local profile'}[method], capsize=2)
            ax.set(title=title, xticks=range(6), xticklabels=conditions)
    axes[0, 0].axhline(.95, ls=':', color='black', lw=.8)
    axes[0, 0].set_ylim(.9, 1.015)
    axes[0, 2].set_yscale('log')
    axes[0, 1].legend(frameon=False, fontsize=7)
    ps = [r for r in paired if r['method'] == 'sharp']
    assert len(ps) == 6
    axes[1, 0].bar([int(r['cell']) for r in ps],
                   [100 * float(r['relative_gain']) for r in ps], color=COLORS['sharp'])
    axes[1, 0].axhline(.4066, ls=':', color='black')
    axes[1, 0].set(title='d  Width reduction (%)',
                   xticks=range(6), xticklabels=conditions)
    axes[1, 0].text(.03, .94, 'Dotted: 36-scenario mean 0.41%',
                    transform=axes[1, 0].transAxes, fontsize=7, va='top')
    scenarios = DATA['core_gains']['rows']
    assert len(scenarios) == 36
    axes[1, 2].bar(range(36), [100 * float(r['relative_gain']) for r in scenarios], color='#7e8791')
    axes[1, 2].set(title='f  36-scenario study (%)', xlabel='Scenario (separate study)')
    for ax in [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]:
        ax.tick_params(axis='x', labelsize=7, pad=1)
        ax.set_xlabel('Cell', fontsize=7, labelpad=1)
    for ax in axes.flat:
        ax.tick_params(axis='y', labelsize=7)
    # Cell numbers are those of bounds/panel/configs/panel.json.
    fig.text(.055, .125, 'Condition key: cell = target count; intervention; logit-noise SD', fontsize=7.5, weight='bold')
    for x, lines in zip([.055, .375, .695], [
        ['0 = 3; increase; 0.05', '3 = 12; mixed; 0.05'],
        ['1 = 3; increase; 0.20', '4 = 12; mixed; 0.20'],
        ['2 = 3; sparse decrease; 0.20', '5 = 30; sparse increase; 0.20']]):
        fig.text(x, .034, '\n'.join(lines), fontsize=7.5, linespacing=1.5)
    save(fig, 'comparison')


def dependence():
    raw = DATA['conditions']['rows']
    rows = [{k: (v if k in ['backend', 'balanced'] else float(v) if v else None)
             for k, v in row.items()} for row in raw]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    colors = plt.cm.viridis(np.linspace(.05, .9, 6))
    for i, ((sigma, factor), color) in enumerate(zip([(s, f) for s in [.05, .2] for f in [1, 1.25, 3]], colors)):
        rr = sorted([r for r in rows if r['backend'] == 'GPU' and r['sigma'] == sigma and r['factor'] == factor], key=lambda r: r['budget'])
        cpu = next(r for r in rows if r['backend'] == 'CPU' and r['budget'] == 32 and r['sigma'] == sigma and r['factor'] == factor)
        assert len(rr) == 4 and rr[-1]['budget'] == 128
        axes[0].plot([r['budget'] for r in rr], [r['gain_percent'] for r in rr],
                     color=color, marker='o', ms=3, label=f'SD {sigma:g}; ×{factor:g}')
        axes[1].bar(i, cpu['calibration_target_share_percent'], color=color)
        last = rr[-1]
        axes[2].bar(i, last['loss_lower'], color=color)
        axes[2].errorbar(i, last['loss_lower'], yerr=[[0], [last['remaining_gap']]],
                         fmt='none', color='#263745', capsize=3)
    axes[0].set(title='a  Refinement tightens bounds', xlabel='Maximum sub-boxes',
                ylabel='Width reduction (%)', xscale='log')
    axes[0].set_xticks([1, 8, 32, 128], ['1', '8', '32', '128'])
    for ax in axes[1:]:
        ax.set_xticks(range(6), ['1\n.05', '1.25\n.05', '3\n.05', '1\n.20', '1.25\n.20', '3\n.20'])
        ax.set_xlabel('Multiplier / source-noise SD')
        ax.axvline(2.5, lw=.6, color='#bbbbbb')
    axes[1].set(title='b  Gain on measured target', ylabel='Share of tightening (%)', ylim=(0, 105))
    axes[2].set(title='c  Unresolved endpoint gaps', ylabel='Width reduction (fraction)')
    axes[1].text(.5, 1.00, '32 sub-boxes', transform=axes[1].transAxes, ha='center', va='top', fontsize=7)
    axes[2].text(.5, 1.00, '128 sub-boxes', transform=axes[2].transAxes, ha='center', va='top', fontsize=7)
    axes[1].set_ylim(0, 118)
    axes[2].set_ylim(0, .052)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='lower center',
               bbox_to_anchor=(.5, -.035), frameon=False, fontsize=7.5,
               title='Source-noise SD and calibration abundance multiplier', title_fontsize=8)
    fig.subplots_adjust(left=.075, right=.99, bottom=.37, top=.86, wspace=.58)
    for ax in axes:
        ax.tick_params(labelsize=7)
    save(fig, 'dependence')


if __name__ == '__main__':
    comparison()
    dependence()
    print('Wrote comparison and dependence figures to', OUT)
