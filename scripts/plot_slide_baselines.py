"""Slide redraw of the baseline comparison: larger labels, one panel, sized 1:1 for beamer.

    python scripts/plot_slide_baselines.py OUT_DIR   # writes OUT_DIR/baseline_learning_slide.pdf
"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import matplotlib.pyplot as plt
import figstyle as fs
from analyze_results import subset, values
from experiments.common import SEEDS, read_csv
from plot_results import _band

SERIES = [('Q-learning', 0., 'Q-learning'), ('Dyna-Q', 0., 'Dyna-Q nhiễu 0%'), ('Dyna-Q', .15, 'Dyna-Q nhiễu 15%'),
          ('Dyna-Q', .35, 'Dyna-Q nhiễu 35%'), ('Q-replay', 0., 'Q-learning + replay')]


def main(out):
    fs.use()
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    base = read_csv('exp3_baseline_results.csv')
    fig, ax = plt.subplots(figsize=(344.19533 / 72.27 * .6, 2.15), layout='constrained')
    steps = values(subset(base, algorithm='Q-learning', seed=SEEDS[0]), 'real_steps')
    for i, (name, noise, label) in enumerate(SERIES):
        rows = subset(base, algorithm=name, noise_level=noise)
        _band(ax, steps, [values(subset(rows, seed=s), 'greedy_return') for s in SEEDS],
              dict(fs.series(i), marker=''), label, alpha=.11)
    ax.axhline(float(base[0]['optimal_return']), color='#333333', linestyle=(0, (6, 2)), linewidth=.9, label='Tối ưu')
    ax.set(xlabel='Số tương tác thật', ylabel='Tổng phần thưởng', ylim=(-2.8, 6.8))
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncol=3, frameon=False, fontsize=6,
               columnspacing=.8, handlelength=1.8, labelspacing=.25)
    fig.savefig(Path(out) / 'baseline_learning_slide.pdf')


if __name__ == '__main__':
    main(sys.argv[1])
