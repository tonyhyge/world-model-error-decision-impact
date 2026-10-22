"""The result figures, drawn from the committed CSVs in the shared style.

Every panel carries its caption beneath the axis, every series is separable in
greyscale, and closely spaced curves get a magnified inset rather than being
left for the reader to squint at.
"""
import numpy as np
from matplotlib.colors import LogNorm
from scipy.stats import rankdata

import figstyle as fs
from experiments.common import MAGNITUDES, SEEDS, auc, mean_ci
from experiments.exp4_fork_signed_direction import PAIR_MAGNITUDES

NARROW = fs.series(1)   # margin below the median
WIDE = fs.series(0)     # margin at or above the median
DOWN = fs.series(1)     # reflection projected negatively on V*
UP = fs.series(0)       # reflection projected positively on V*


def _band(ax, x, per_seed, style, label, alpha=.15):
    """Plot the across-seed mean with a pointwise 95% Student-t band."""
    arr = np.asarray(per_seed, float)
    mean = arr.mean(axis=0)
    half = np.array([mean_ci(arr[:, i])['high'] - mean[i] for i in range(arr.shape[1])])
    ax.plot(x, mean, label=label, **style)
    ax.fill_between(x, mean - half, mean + half, color=style['color'],
                    alpha=alpha, linewidth=0)
    return mean


def _roc(labels, score):
    """Return the ROC curve of `score` against binary `labels`."""
    order = np.argsort(-np.asarray(score, float))
    y = np.asarray(labels, float)[order]
    positives, negatives = y.sum(), (1 - y).sum()
    if not positives or not negatives:
        return None
    tpr = np.concatenate([[0.], np.cumsum(y) / positives])
    fpr = np.concatenate([[0.], np.cumsum(1 - y) / negatives])
    return fpr, tpr


def grid_error_margin(ctx, report):
    """Flip rate and policy loss against realized error, split by margin."""
    fig, axes = fs.figure(3.15, nrows=1, ncols=2)

    def curves(ax, key, scale):
        drawn = {}
        for group, style, label in [('narrow', NARROW, 'Nhóm margin thấp'),
                                    ('wide', WIDE, 'Nhóm margin cao')]:
            per_seed = [[ctx.col(ctx.sub(ctx.grid, seed=s, group=group,
                                         requested_l1=m), key).mean() * scale
                         for m in MAGNITUDES] for s in SEEDS]
            drawn[group] = _band(ax, MAGNITUDES, per_seed, style, label)
        return drawn

    curves(axes[0], 'decision_flip', 100)
    axes[0].set_ylabel('Đổi hành động (%)')
    fs.panel_label(axes[0], r'Sai số thực tế $\|\widehat P-P\|_1$',
                   '(a) Quyết định tại hàng bị nhiễu')
    # The wide-margin group hugs zero at this scale; magnify it instead of
    # leaving a flat line the reader cannot resolve.
    fs.zoom_inset(axes[0], (.52, .12, .44, .34), (0.03, 0.72), (-0.15, 0.9),
                  lambda a: curves(a, 'decision_flip', 100), loc1=2, loc2=4)

    curves(axes[1], 'policy_loss', 1)
    axes[1].set_ylabel(r'$J(\pi^*)-J(\widehat\pi)$')
    fs.panel_label(axes[1], r'Sai số thực tế $\|\widehat P-P\|_1$',
                   '(b) Tổn thất từ trạng thái xuất phát')
    # Shared legend above both panels avoids repeating identical keys (paper-figures).
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2,
               frameon=False, fontsize=fs.SMALL_PT, columnspacing=1.6)
    fs.save(fig, 'grid_error_margin', report)


def grid_matched_pairs(ctx, report):
    """The two reflection branches, and their paired per-seed difference.

    The requested magnitude is capped by the successor probabilities, so only
    two distinct errors are actually feasible here. Levels that collapse onto
    the same realized error are pooled rather than drawn as separate points.
    """
    fig, axes = fs.figure(3.35, nrows=1, ncols=2)
    achieved = [ctx.col(ctx.sub(ctx.pairs, requested_l1=m), 'l1_down').mean()
                for m in MAGNITUDES]
    levels = sorted({round(a, 6) for a in achieved})

    def by_level(seed, level, column):
        rows = [r for r in ctx.sub(ctx.pairs, seed=seed)
                if round(float(r['l1_down']), 6) == level]
        return ctx.col(rows, column).mean()

    positions = np.arange(len(levels))
    width = .3
    hatches = ['', '///']
    for offset, hatch, (side, style, label) in zip(
            (-width / 2, width / 2), hatches, [
                ('down', DOWN, r'$\delta\!\cdot\!V^*<0$'),
                ('up', UP, r'$\delta\!\cdot\!V^*>0$')]):
        per_seed = np.array([[by_level(s, lv, f'flip_{side}') * 100
                              for lv in levels] for s in SEEDS])
        mean = per_seed.mean(axis=0)
        half = [mean_ci(per_seed[:, i])['high'] - mean[i]
                for i in range(len(levels))]
        axes[0].bar(positions + offset, mean, width, label=label,
                    color=style['color'], edgecolor=fs.INK, linewidth=.6,
                    hatch=hatch, yerr=half, capsize=2.5,
                    error_kw=dict(elinewidth=.7, capthick=.7), zorder=3)
        # The positive branch is flat zero, which draws no visible bar. The
        # number has to be written or the reader sees a missing series.
        for x, value, error in zip(positions + offset, mean, half):
            axes[0].text(x, value + error + .25, f'{value:.2f}'.replace('.', ','), ha='center',
                         va='bottom', fontsize=fs.SMALL_PT - 2, color=fs.INK,
                         zorder=5)
    axes[0].set(xticks=positions, xticklabels=[f'{lv:.2f}'.replace('.', ',') for lv in levels],
                ylabel='Đổi hành động (%)', ylim=(0, 17.5))
    axes[0].tick_params(axis='x', which='minor', bottom=False, top=False)
    fs.panel_label(axes[0], r'Sai số thực tế đạt được $\|\widehat P-P\|_1$',
                   '(a) Quyết định tại trạng thái can thiệp')
    fs.legend(axes[0], loc='upper left')
    # The ceiling itself is a result: past 0.15 the requested magnitude buys
    # no extra perturbation, because the successor mass runs out.
    inset = axes[0].inset_axes((.65, .69, .32, .25))
    inset.plot(MAGNITUDES, MAGNITUDES, color='#555555', linestyle=':',
               linewidth=.8)
    inset.plot(MAGNITUDES, achieved, color=DOWN['color'], marker='o',
               markersize=2.4, linewidth=1.0)
    inset.set_xlabel('Yêu cầu', fontsize=fs.SMALL_PT - 2.5, labelpad=1)
    inset.set_ylabel('Đạt được', fontsize=fs.SMALL_PT - 2.5, labelpad=1)
    inset.tick_params(labelsize=fs.SMALL_PT - 3, direction='in',
                      top=True, right=True, pad=1.5)
    inset.grid(True, color=fs.GRID, linewidth=.35)

    # The inferential quantity is the within-seed difference, so plot it
    # directly instead of leaving the reader to subtract two overlapping bands.
    difference = np.array([ctx.col(ctx.sub(ctx.pairs, seed=s), 'loss_down').mean()
                           - ctx.col(ctx.sub(ctx.pairs, seed=s), 'loss_up').mean()
                           for s in SEEDS])
    jitter = np.linspace(-.22, .22, len(difference))
    axes[1].axvline(0, color='#555555', linestyle=':', linewidth=.9)
    axes[1].scatter(difference, jitter, s=12, facecolors='none',
                    edgecolors=UP['color'], linewidths=.7, zorder=3,
                    label=f'Từng seed (n = {len(SEEDS)})')
    interval = mean_ci(difference)
    axes[1].errorbar([interval['mean']], [0],
                     xerr=[[interval['mean'] - interval['low']],
                           [interval['high'] - interval['mean']]],
                     color=DOWN['color'], marker='D', markersize=5.5,
                     linewidth=1.6, capsize=3.5, zorder=4,
                     label='Trung bình, CI 95%')
    axes[1].set(ylim=(-.5, .5), yticks=[])
    axes[1].tick_params(axis='y', which='both', left=False, right=False)
    fs.panel_label(axes[1], r'$\Delta$ tổn thất: chiếu âm $-$ chiếu dương',
                   '(b) Hiệu ứng ghép cặp trong từng seed')
    fs.legend(axes[1], loc='upper left')
    fs.save(fig, 'grid_matched_pairs', report)


def grid_layout(ctx, report):
    """Optimal value with the greedy policy, and the action-value margin."""
    fig, axes = fs.figure(3.1, nrows=1, ncols=2)
    size = ctx.env.height
    panels = [(ctx.v, '(a) Giá trị tối ưu và chính sách', r'$V^*(s)$'),
              (ctx.margin, '(b) Action-value margin', r'$m(s)$')]
    for ax, (z, panel, bar) in zip(axes, panels):
        image = ax.imshow(z.reshape(size, size), cmap='cividis')
        ax.grid(False)
        ax.set(xticks=range(size), yticks=range(size), ylabel='Hàng')
        ax.tick_params(direction='out', top=False, right=False)
        ax.minorticks_off()
        fs.panel_label(ax, 'Cột', panel)
        colorbar = fig.colorbar(image, ax=ax, shrink=.82, pad=.03)
        colorbar.set_label(bar, fontsize=fs.SMALL_PT)
        colorbar.ax.tick_params(labelsize=fs.SMALL_PT - 1)
        colorbar.outline.set_linewidth(.6)
        midpoint = (z.min() + z.max()) / 2
        for s in range(size * size):
            row, col = divmod(s, size)
            if ax is axes[0]:
                text = 'G' if s == ctx.env.goal_state else '↑↓←→'[ctx.pi[s]]
                if (row, col) in ctx.env.hazards:
                    text = 'H\n' + text
                if s == 0:
                    text = 'S\n' + text
            else:
                text = (f'{z[s]:.3f}' if z[s] < 0.05 else f'{z[s]:.2f}').replace('.', ',')
            ax.text(col, row, text, ha='center', va='center',
                    fontsize=fs.SMALL_PT - 1.5,
                    color='white' if z[s] < midpoint else 'black')
    fs.save(fig, 'grid_layout', report)


def cart_margin(ctx, report):
    """Prediction error against margin, and how well each ranks the flips."""
    fig, axes = fs.figure(3.35, nrows=1, ncols=2)
    # Sixty thousand test points overplot into a solid blob as a scatter, so
    # the kept decisions are drawn as a density and only the rare flips, which
    # are the object of interest, keep individual markers.
    kept = ctx.sub(ctx.cart, decision_flip=0)
    flipped = ctx.sub(ctx.cart, decision_flip=1)
    # An explicit 2D histogram drawn with pcolormesh, not hexbin: a log-scaled
    # hexbin collection is dropped entirely by the PDF backend, which would
    # ship a figure whose main data layer is missing from the report.
    margin, error = ctx.col(kept, 'margin'), ctx.col(kept, 'pred_mse')
    x_edges = np.linspace(0., margin.max(), 41)
    y_edges = np.logspace(np.log10(error.min()), np.log10(error.max()), 37)
    counts, _, _ = np.histogram2d(margin, error, bins=[x_edges, y_edges])
    density = axes[0].pcolormesh(x_edges, y_edges,
                                 np.ma.masked_equal(counts, 0).T,
                                 norm=LogNorm(vmin=1, vmax=counts.max()),
                                 cmap='Blues', shading='flat', zorder=2)
    axes[0].scatter(ctx.col(flipped, 'margin'), ctx.col(flipped, 'pred_mse'),
                    s=16, marker='x', linewidths=.7, c=NARROW['color'],
                    label=f'Đổi hành động (n = {len(flipped)})', zorder=4)
    axes[0].set(yscale='log', ylabel='MSE dự báo trạng thái')
    bar = fig.colorbar(density, ax=axes[0], shrink=.85, pad=.03)
    bar.set_label('Số điểm', fontsize=fs.SMALL_PT - 1)
    bar.ax.tick_params(labelsize=fs.SMALL_PT - 2)
    bar.outline.set_linewidth(.6)
    fs.panel_label(axes[0], 'Margin tham chiếu', '(a) Tập kiểm tra độc lập')
    fs.legend(axes[0], loc='lower left')

    # The AUROC headline number deserves the curve behind it.
    span = np.linspace(0, 1, 201)
    for key, sign, style, label in [('margin', -1, NARROW, r'$-$Margin'),
                                    ('pred_mse', 1, WIDE, 'MSE dự báo')]:
        interpolated = []
        for seed in SEEDS:
            rows = ctx.sub(ctx.cart, seed=seed)
            curve = _roc(ctx.col(rows, 'decision_flip'), sign * ctx.col(rows, key))
            if curve:
                interpolated.append(np.interp(span, curve[0], curve[1]))
        if interpolated:
            _band(axes[1], span, interpolated, dict(style, marker=''), label)
    axes[1].plot([0, 1], [0, 1], color='#555555', linestyle=':', linewidth=.8,
                 label='Ngẫu nhiên')
    axes[1].set(xlim=(0, 1), ylim=(0, 1.02), ylabel='Tỷ lệ dương thật')
    fs.panel_label(axes[1], 'Tỷ lệ dương giả', '(b) ROC trung bình theo seed')
    fs.legend(axes[1], loc='lower right')
    fs.save(fig, 'cart_margin', report)


def cart_evaluation(ctx, report):
    """Per-seed discrimination, and the paired return of the two policies."""
    fig, axes = fs.figure(3.35, nrows=1, ncols=2)
    offsets = np.linspace(-.16, .16, len(SEEDS))
    for i, (key, label) in enumerate([('auc_margin', r'$-$Margin'),
                                      ('auc_mse', 'MSE dự báo')]):
        data = np.asarray(ctx.summary_series[key], float)
        style = fs.series(1 - i)
        finite = np.isfinite(data)
        axes[0].scatter(np.full(len(data), i)[finite] + offsets[finite],
                        data[finite], s=11, facecolors='none',
                        edgecolors=style['color'], linewidths=.7, zorder=3)
        axes[0].plot([i - .27, i + .27], [np.nanmean(data)] * 2,
                     color=style['color'], linewidth=1.6, zorder=4)
    axes[0].axhline(.5, color='#555555', linestyle=':', linewidth=.8)
    axes[0].set(xticks=[0, 1], xticklabels=[r'$-$Margin', 'MSE dự báo'],
                ylabel='AUROC', ylim=(.35, 1.04), xlim=(-.5, 1.5))
    axes[0].tick_params(axis='x', which='minor', bottom=False, top=False)
    fs.panel_label(axes[0], '', '(a) Phân biệt hành động thay đổi')

    pairs = np.array([[ctx.col(ctx.sub(ctx.roll, seed=s, policy=p),
                               'return_value').mean()
                       for p in ['reference', 'learned_model']] for s in SEEDS])
    for low, high in pairs:
        axes[1].plot([0, 1], [low, high], color='#9a9a9a', linewidth=.6,
                     alpha=.85, zorder=2)
    means = pairs.mean(axis=0)
    interval = [mean_ci(pairs[:, i]) for i in range(2)]
    axes[1].errorbar([0, 1], means,
                     yerr=[[means[i] - interval[i]['low'] for i in range(2)],
                           [interval[i]['high'] - means[i] for i in range(2)]],
                     color=DOWN['color'], marker='D', markersize=5,
                     linewidth=1.6, capsize=3, zorder=4,
                     label=f'Trung bình {len(SEEDS)} seed, CI 95%')
    axes[1].set(xticks=[0, 1], xlim=(-.35, 1.35),
                xticklabels=['Chính sách tham chiếu', 'Mô hình đã huấn luyện'],
                ylabel=f'Số bước giữ thăng bằng TB ({ctx.episodes} quỹ đạo)')
    axes[1].tick_params(axis='x', which='minor', bottom=False, top=False)
    fs.panel_label(axes[1], '', '(b) Đánh giá trên CartPole-v1')
    fs.legend(axes[1], loc='lower left')
    fs.save(fig, 'cart_evaluation', report)


def baseline_learning(ctx, report):
    """Greedy-policy return against the real-interaction budget.

    Panel (a) is the full learning curve and panel (b) magnifies the first 1.000
    steps, where the planning and replay updates pay off.
    """
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter

    fig, axes = fs.figure(2.65, nrows=1, ncols=2,
                          gridspec_kw={'width_ratios': [1.85, 1.0]})
    steps = ctx.col(ctx.sub(ctx.base, algorithm='Q-learning', noise_level=0.,
                            seed=SEEDS[0]), 'real_steps')

    def curves(target):
        for i, (name, noise, label) in enumerate(ctx.baseline_labels):
            rows = ctx.sub(ctx.base, algorithm=name, noise_level=noise)
            per_seed = [ctx.col(ctx.sub(rows, seed=s), 'greedy_return')
                        for s in SEEDS]
            # No smoothing: every checkpoint is plotted as evaluated.
            _band(target, steps, per_seed, dict(fs.series(i), marker=''), label,
                  alpha=.11)
        target.axhline(ctx.optimal_return, color='#333333', linestyle=(0, (6, 2)),
                       linewidth=.9, label='Tối ưu (quy hoạch động)')

    curves(axes[0])
    curves(axes[1])

    # Tight y-bounds around the actual data on panel (a) — no empty void below.
    axes[0].set(xlim=(-100, 5100), ylim=(-2.8, 6.65),
                ylabel='Tổng phần thưởng chiết khấu')
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(round(x)):,}'.replace(',', '.')))
    fs.panel_label(axes[0], 'Số tương tác thật', '(a) Toàn bộ quá trình học')

    axes[0].add_patch(Rectangle((0, -2.6), 1000, 9.1, fill=False, edgecolor=fs.INK,
                                linestyle=':', linewidth=0.8, zorder=5))
    axes[1].set(xlim=(0, 1000), ylim=(-2.8, 6.65), xticks=[0, 250, 500, 750, 1000])
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{int(round(x)):,}'.replace(',', '.')))
    fs.panel_label(axes[1], 'Số tương tác thật', '(b) 1.000 tương tác đầu')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3,
               frameon=False, fontsize=fs.SMALL_PT - 1,
               columnspacing=1.0, handlelength=2.0, labelspacing=0.25)
    fs.save(fig, 'baseline_learning', report)


def fork_signed_direction(ctx, report):
    """Margin-closing minus margin-opening repair value across 25 Fork MDPs."""
    fig, axes = fs.figure(3.35, nrows=1, ncols=2)
    order = np.argsort(ctx.fork_per_mdp)
    values = np.asarray(ctx.fork_per_mdp)[order]
    positions = np.arange(len(values))
    colours = [DOWN['color'] if v > 0 else UP['color'] for v in values]
    axes[0].axvline(0, color='#555555', linestyle=':', linewidth=.9)
    axes[0].scatter(values, positions, s=13, facecolors='none',
                    edgecolors=colours, linewidths=.8, zorder=3)
    interval = ctx.summary['fork_difference']
    axes[0].errorbar([interval['mean']], [len(values) + 2.2],
                     xerr=[[interval['mean'] - interval['low']],
                           [interval['high'] - interval['mean']]],
                     color=DOWN['color'], marker='D', markersize=5,
                     linewidth=1.6, capsize=3.5, zorder=4,
                     label='Gộp, CI bootstrap cụm 95%')
    axes[0].set(ylim=(-2, len(values) + 5), yticks=[])
    axes[0].tick_params(axis='y', which='both', left=False, right=False)
    fs.panel_label(axes[0], r'Chênh lệch tổn thất: thu hẹp $-$ nới rộng margin',
                   f'(a) Từng MDP (n = {len(values)})')
    fs.legend(axes[0], loc='lower right')

    # The contrast only exists where a decision actually moves, so it grows
    # with severity and then stops when the feasibility cap binds.
    for flag, style, label in [(1, DOWN, 'Hàng hành động tối ưu'),
                               (0, UP, 'Hàng hành động cạnh tranh')]:
        per_seed = [[ctx.col(ctx.sub(ctx.fork, mdp_id=i, is_greedy_action=flag,
                                     requested_magnitude=m),
                             'repair_difference').mean()
                     for m in PAIR_MAGNITUDES] for i in ctx.fork_ids]
        _band(axes[1], PAIR_MAGNITUDES, per_seed, style, label)
    axes[1].axhline(0, color='#555555', linestyle=':', linewidth=.9)
    axes[1].set_ylabel(r'Chênh lệch tổn thất')
    fs.panel_label(axes[1], r'Khối lượng chuyển $\tau$',
                   '(b) Theo mức sai số')
    fs.legend(axes[1], loc='upper left')
    fs.save(fig, 'fork_signed_direction', report)


# Five candidate signals, then the two controls.
MUJOCO_SIGNALS = [('sigma_dyn', r'$\sigma_{\mathrm{dyn}}$'), ('sigma_Q', r'$\sigma_Q$'),
                  ('sigma_grad_aQ', r'$\sigma_{\nabla_a Q}$'),
                  ('S_cont', r'$S_{\mathrm{cont}}$'), ('disag_A', r'$\mathrm{disag}_A$'),
                  ('inv_curv', r'$1/(\hat h+\varepsilon_H)$, đối chứng'),
                  ('random', 'Ngẫu nhiên, đối chứng')]
CONTROL_FILL = {'inv_curv': ('#8c8c8c', '///'), 'random': ('#e0e0e0', '...')}


def mujoco_signal_audit(ctx, report):
    """The two contrasts and the signal ranking across twelve MuJoCo configurations."""
    fig, axes = fs.figure(3.75, nrows=1, ncols=2)
    hosts = ['Hopper-v4', 'Walker2d-v4', 'HalfCheetah-v4']
    ordered = [r for host in hosts for r in ctx.mj if r['env_id'] == host]
    positions = np.arange(len(ordered))[::-1].astype(float)
    # Delta2 is the main contrast; Delta1 sits just below it with an open
    # marker, so each configuration reads as one pair of intervals.
    for key, offset, style, filled, label in [
            ('delta2', .18, fs.series(0), True,
             r'$\Delta_2=\rho(S_{\mathrm{cont}})-\rho(\sigma_{\mathrm{dyn}})$'),
            ('delta1', -.18, fs.series(1), False,
             r'$\Delta_1=\rho(S_{\mathrm{cont}})-\rho(\sigma_Q)$')]:
        mean = np.array([float(r[f'{key}_mean']) for r in ordered])
        low = np.array([float(r[f'{key}_low']) for r in ordered])
        high = np.array([float(r[f'{key}_high']) for r in ordered])
        axes[0].errorbar(mean, positions + offset, xerr=[mean - low, high - mean],
                         fmt=style['marker'], color=style['color'],
                         markerfacecolor=style['color'] if filled else 'white',
                         markersize=3.4, linewidth=.9, capsize=1.8, label=label,
                         zorder=3)
    for edge in (3.5, 7.5):
        axes[0].axhline(edge, color=fs.GRID, linewidth=.9, zorder=1)
    for k, host in enumerate(hosts):
        axes[0].text(.97, positions[4 * k:4 * k + 4].mean(), host,
                     transform=axes[0].get_yaxis_transform(), ha='right',
                     va='center', fontsize=fs.SMALL_PT - 1.5, color=fs.INK)
    axes[0].axvline(0, color='#555555', linestyle=':', linewidth=.9)
    axes[0].set(yticks=positions, xlim=(-.33, .21),
                yticklabels=[f"seed {r['seed']}, {int(r['step']) // 1000}k" for r in ordered],
                ylim=(-.7, len(ordered) - .3))
    axes[0].tick_params(axis='y', labelsize=fs.SMALL_PT - 2, which='both',
                        right=False)
    axes[0].tick_params(axis='y', which='minor', left=False)
    fs.panel_label(axes[0], r'Hiệu Spearman với $y_A$',
                   '(a) Tiêu chí trên 12 cấu hình')
    axes[0].legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=1,
                   frameon=False, fontsize=fs.SMALL_PT - 1.5,
                   labelspacing=0.22, borderpad=0.1)

    # The negative contrast is only half the story: each error type still has a
    # signal that ranks it, and the controls show what chance looks like.
    labels = [('y_A', 'Sai lệch\nhành động'), ('y_B', 'Sai số\nđộng học'),
              ('y_C', 'Sai số\ngiá trị')]
    spots = np.arange(len(labels))
    width = .115
    for i, (signal, pretty) in enumerate(MUJOCO_SIGNALS):
        colour, hatch = CONTROL_FILL.get(signal, (fs.series(i)['color'], None))
        means = [np.mean([float(r[f'rho_{signal}_{lab}']) for r in ctx.mj])
                 for lab, _ in labels]
        axes[1].bar(spots + (i - 3) * width, means, width, label=pretty,
                    color=colour, hatch=hatch, edgecolor=fs.INK, linewidth=.45,
                    zorder=3)
    axes[1].axhline(0, color=fs.INK, linewidth=.6, zorder=2)
    axes[1].set(xticks=spots, xticklabels=[name for _, name in labels],
                ylabel='Tương quan Spearman trung bình (12 cấu hình)', ylim=(-.2, .9))
    axes[1].tick_params(axis='x', which='minor', bottom=False, top=False,
                        labelsize=fs.SMALL_PT - 1)
    fs.panel_label(axes[1], '', '(b) Năm chỉ báo và hai đối chứng')
    axes[1].legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2,
                   frameon=False, fontsize=fs.SMALL_PT - 2,
                   handlelength=1.3, columnspacing=.7, labelspacing=0.20,
                   borderpad=0.1)
    fs.save(fig, 'mujoco_signal_audit', report)


def cartpole_holdout(ctx, report):
    """The same diagnosis scored on trajectories instead of a uniform box."""
    fig, axes = fs.figure(3.5, nrows=1, ncols=2)
    scores = [('true_margin', -1, r'Margin tham chiếu $-m$'),
              ('unprivileged_score', 1,
               r'Chỉ báo tự ước lượng $S_{\mathrm{m}}=\sigma_{\mathrm{dyn}}/(\widehat m+\varepsilon)$'),
              ('sigma_dyn', 1, r'$\sigma_{\mathrm{dyn}}$')]
    span = np.linspace(0, 1, 201)
    for i, (name, sign, label) in enumerate(scores):
        interpolated = []
        for seed in SEEDS:
            rows = ctx.sub(ctx.hold, seed=seed)
            curve = _roc(ctx.col(rows, 'decision_flip'), sign * ctx.col(rows, name))
            if curve:
                interpolated.append(np.interp(span, curve[0], curve[1]))
        _band(axes[0], span, interpolated, dict(fs.series(i), marker=''), label)
    axes[0].plot([0, 1], [0, 1], color='#555555', linestyle=':', linewidth=.8)
    axes[0].set(xlim=(0, 1), ylim=(0, 1.02), ylabel='Tỷ lệ dương thật')
    fs.panel_label(axes[0], 'Tỷ lệ dương giả', '(a) ROC trên quỹ đạo độc lập')
    fs.legend(axes[0], loc='lower right', fontsize=fs.SMALL_PT - 1.5)

    # The uniform box and the visited distribution are two different questions;
    # putting the same estimator on both is the point of this figure.
    box = [auc(ctx.col(ctx.sub(ctx.cart, seed=s), 'decision_flip'),
               -ctx.col(ctx.sub(ctx.cart, seed=s), 'margin')) for s in SEEDS]
    groups = [('Lấy mẫu đều\n$-m$', box),
              ('Quỹ đạo\n$-m$',
               [auc(ctx.col(ctx.sub(ctx.hold, seed=s), 'decision_flip'),
                    -ctx.col(ctx.sub(ctx.hold, seed=s), 'true_margin')) for s in SEEDS]),
              ('Quỹ đạo\n$S_{\mathrm{m}}$',
               [auc(ctx.col(ctx.sub(ctx.hold, seed=s), 'decision_flip'),
                    ctx.col(ctx.sub(ctx.hold, seed=s), 'unprivileged_score')) for s in SEEDS])]
    offsets = np.linspace(-.17, .17, len(SEEDS))
    for i, (label, data) in enumerate(groups):
        style = fs.series(0 if i == 2 else i)
        data = np.asarray(data, float)
        axes[1].scatter(np.full(len(data), i) + offsets, data, s=10,
                        facecolors='none', edgecolors=style['color'],
                        linewidths=.7, zorder=3)
        axes[1].plot([i - .28, i + .28], [data.mean()] * 2, color=style['color'],
                     linewidth=1.8, zorder=4)
    axes[1].axhline(.5, color='#555555', linestyle=':', linewidth=.8)
    axes[1].set(xticks=range(len(groups)),
                xticklabels=[label for label, _ in groups],
                ylabel='AUROC', ylim=(.45, 1.02), xlim=(-.55, len(groups) - .45))
    axes[1].tick_params(axis='x', which='minor', bottom=False, top=False,
                        labelsize=fs.SMALL_PT - 1.5)
    fs.panel_label(axes[1], '', '(b) Tập lấy mẫu đều so với quỹ đạo vận hành')
    fs.save(fig, 'cartpole_holdout', report)


def grid_matched_by_level(ctx, report):
    """The paired loss difference level by level: seeds against exact value.

    The sign flips between the two realized errors, so pooling the levels
    averages two opposite effects. This figure keeps them apart.
    """
    fig, axes = fs.figure(3.1, nrows=1, ncols=2)
    scale = 1e4
    seed, level = ctx.col(ctx.pairs, 'seed'), ctx.col(ctx.pairs, 'requested_l1')
    down, up = ctx.col(ctx.pairs, 'loss_down'), ctx.col(ctx.pairs, 'loss_up')

    def per_seed(x):
        return np.array([[x[(seed == s) & (level == m)].mean() for m in MAGNITUDES]
                         for s in SEEDS]) * scale

    positions = np.arange(len(MAGNITUDES))
    ticks = [f'{m:.2f}'.replace('.', ',') for m in MAGNITUDES]
    difference = per_seed(down - up)
    mean = difference.mean(axis=0)
    interval = [mean_ci(difference[:, i]) for i in range(len(MAGNITUDES))]
    axes[0].axhline(0, color='#555555', linestyle=':', linewidth=.9)
    axes[0].errorbar(positions - .09, mean,
                     yerr=[[mean[i] - interval[i]['low'] for i in positions],
                           [interval[i]['high'] - mean[i] for i in positions]],
                     fmt='o', color=DOWN['color'], markersize=4, linewidth=1.2,
                     capsize=3, zorder=3, label=f'Theo seed, CI 95% (n = {len(SEEDS)})')
    exact = ctx.summary['pair_extra']['exact']['by_level']
    axes[0].scatter(positions + .09, [exact[str(m)] * scale for m in MAGNITUDES],
                    marker='D', s=22, facecolors='none', edgecolors=UP['color'],
                    linewidths=.9, zorder=4, label='Liệt kê chính xác')
    axes[0].set(xticks=positions, xticklabels=ticks, xlim=(-.5, len(MAGNITUDES) - .5),
                ylabel=r'Âm $-$ dương ($\times10^{-4}$)')
    axes[0].tick_params(axis='x', which='minor', bottom=False, top=False)
    fs.panel_label(axes[0], r'Mức yêu cầu $\|\widehat P-P\|_1$',
                   '(a) Hiệu tổn thất ghép cặp')
    fs.legend(axes[0], loc='upper right', fontsize=fs.SMALL_PT - 1)

    tallest = 0.
    for offset, hatch, (x, style, label) in zip(
            (-.18, .18), ['', '///'], [(down, DOWN, r'$\delta\!\cdot\!V^*<0$'),
                                       (up, UP, r'$\delta\!\cdot\!V^*>0$')]):
        arr = per_seed(x)
        bar = arr.mean(axis=0)
        half = [mean_ci(arr[:, i])['high'] - bar[i] for i in positions]
        axes[1].bar(positions + offset, bar, .34, yerr=half, color=style['color'],
                    edgecolor=fs.INK, linewidth=.6, hatch=hatch, capsize=2.5,
                    error_kw=dict(elinewidth=.7, capthick=.7), label=label, zorder=3)
        tallest = max(tallest, max(bar + half))
    # Headroom above the bars keeps the legend off the data.
    axes[1].set(xticks=positions, xticklabels=ticks, ylim=(0, tallest * 1.3),
                ylabel=r'Tổn thất ($\times10^{-4}$)')
    axes[1].tick_params(axis='x', which='minor', bottom=False, top=False)
    fs.panel_label(axes[1], r'Mức yêu cầu $\|\widehat P-P\|_1$',
                   '(b) Hai nhánh theo mức')
    fs.legend(axes[1], loc='upper center', ncol=2)
    fs.save(fig, 'grid_matched_by_level', report)


# Fine bins at the bottom, where every flip lives, then two coarse ones.
PERCENTILE_EDGES = [0, 1, 2, 3, 4, 5, 10, 30, 100]


def cart_flip_by_percentile(ctx, report):
    """Flip rate across within-seed margin percentiles, and ROC on the eligible set."""
    fig, axes = fs.figure(3.35, nrows=1, ncols=2)
    seed, margin = ctx.col(ctx.cart, 'seed'), ctx.col(ctx.cart, 'margin')
    flip, q_error = ctx.col(ctx.cart, 'decision_flip'), ctx.col(ctx.cart, 'q_error')
    bins = list(zip(PERCENTILE_EDGES[:-1], PERCENTILE_EDGES[1:]))
    rates = []
    for s in SEEDS:
        k = seed == s
        rank = rankdata(margin[k], method='max') / k.sum() * 100
        rates.append([flip[k][(rank > lo) & (rank <= hi)].mean() * 100 for lo, hi in bins])
    rates = np.array(rates)
    mean = rates.mean(axis=0)
    half = [mean_ci(rates[:, i])['high'] - mean[i] for i in range(len(bins))]
    positions = np.arange(len(bins))
    axes[0].bar(positions, mean, .7, yerr=half, color=NARROW['color'],
                edgecolor=fs.INK, linewidth=.6, capsize=2.5,
                error_kw=dict(elinewidth=.7, capthick=.7), zorder=3)
    axes[0].set(xticks=positions, xticklabels=[f'{lo}–{hi}' for lo, hi in bins],
                ylabel='Đổi hành động (%)', ylim=(0, None))
    axes[0].tick_params(axis='x', which='minor', bottom=False, top=False,
                        labelsize=fs.SMALL_PT - 2)
    for label in axes[0].get_xticklabels():
        label.set(rotation=35, ha='right', rotation_mode='anchor')
    ceiling = ctx.summary['cart_extra']['flip_max_percentile']
    axes[0].text(.97, .95, f'Mọi lần đổi nằm dưới\nphân vị {ceiling:.2f}%'.replace('.', ','),
                 transform=axes[0].transAxes, ha='right', va='top',
                 fontsize=fs.SMALL_PT - 1)
    fs.panel_label(axes[0], 'Phân vị margin trong seed (%)',
                   '(a) Tỷ lệ đổi theo phân vị margin')

    span = np.linspace(0, 1, 201)
    full = ctx.summary['cart_auc_margin']['mean']
    eligible = ctx.summary['cart_extra']['eligible_auc']['mean']
    for i, (restrict, label) in enumerate([
            (False, f'Toàn tập lấy mẫu đều, AUROC {full:.3f}'.replace('.', ',')),
            (True, rf'Tập $m\leq 2e_Q$, AUROC {eligible:.3f}'.replace('.', ','))]):
        interpolated = []
        for s in SEEDS:
            k = (seed == s) & ((margin <= 2 * q_error) if restrict else True)
            curve = _roc(flip[k], -margin[k])
            if curve:
                interpolated.append(np.interp(span, curve[0], curve[1]))
        _band(axes[1], span, interpolated, dict(fs.series(i), marker=''), label)
    axes[1].plot([0, 1], [0, 1], color='#555555', linestyle=':', linewidth=.8,
                 label='Ngẫu nhiên')
    axes[1].set(xlim=(0, 1), ylim=(0, 1.02), ylabel='Tỷ lệ dương thật')
    fs.panel_label(axes[1], 'Tỷ lệ dương giả', r'(b) ROC của $-m$ theo seed')
    fs.legend(axes[1], loc='lower right', fontsize=fs.SMALL_PT - 1)
    fs.save(fig, 'cart_flip_by_percentile', report)


def cartpole_lqr(ctx, report):
    """Return and where decisions differ when the model error is scaled by k."""
    from experiments.exp8_cartpole_lqr import SCALES, MAX_STEPS
    fig, axes = fs.figure(3.3, nrows=1, ncols=2)
    x = np.arange(len(SCALES))
    labels = [f'{k:,}'.replace(',', '.') for k in SCALES]
    for i, (controller, label) in enumerate([('lqr', 'Chuẩn LQR'), ('handset', 'Chuẩn thủ công')]):
        style = fs.series(i)
        rows = ctx.sub(ctx.lqr, controller=controller)
        per_seed = [[ctx.col(ctx.sub(rows, error_scale=k, seed=s), 'return_value').mean()
                     for k in SCALES] for s in SEEDS]
        _band(axes[0], x, per_seed, style, label)
        ranks = []
        for k in SCALES[1:]:
            per = []
            for s in SEEDS:
                r = ctx.sub(rows, error_scale=k, seed=s)
                n, rk = ctx.col(r, 'flips'), ctx.col(r, 'flip_margin_rank')
                per.append(np.sum(n[n > 0] * rk[n > 0]) / n.sum() if n.sum() else np.nan)
            ranks.append(mean_ci(per))
        mean = np.array([d['mean'] for d in ranks])
        axes[1].plot(x[1:], mean, label=label, **style)
        axes[1].fill_between(x[1:], [d['low'] for d in ranks], [d['high'] for d in ranks],
                             color=style['color'], alpha=.15, linewidth=0)
    axes[0].axhline(MAX_STEPS, color='#555555', linestyle=':', linewidth=.8)
    axes[0].set(xticks=x, xticklabels=labels, ylim=(0, MAX_STEPS * 1.06),
                ylabel='Tổng phần thưởng (số bước giữ thăng bằng)')
    fs.panel_label(axes[0], r'Hệ số phóng đại sai số $\beta$', '(a) Tổng phần thưởng theo mức sai số')
    fs.legend(axes[0], loc='lower left', fontsize=fs.SMALL_PT - 1)
    axes[1].axhline(50, color='#555555', linestyle=':', linewidth=.8)
    axes[1].set(xticks=x, xticklabels=labels, xlim=(-.4, len(SCALES) - .6), ylim=(0, 60),
                ylabel='Thứ hạng margin (%)')
    fs.panel_label(axes[1], r'Hệ số phóng đại sai số $\beta$', '(b) Vị trí margin của các lần đổi hành động')
    for ax in axes:
        ax.tick_params(axis='x', which='minor', bottom=False, top=False)
    fs.save(fig, 'cartpole_lqr', report)


def cartpole_start(ctx, report):
    """Return and condition failures by error scale, one curve per tilt of the start."""
    from experiments.exp8_cartpole_lqr import SCALES, MAX_STEPS
    from experiments.exp9_cartpole_start import TILT_DEGREES
    fig, axes = fs.figure(3.3, nrows=1, ncols=2)
    x = np.arange(len(SCALES))
    labels = [f'{k:,}'.replace(',', '.') for k in SCALES]
    for i, degrees in enumerate(TILT_DEGREES):
        style = fs.series(i)
        label = f'cột nghiêng {degrees}°' if degrees else 'xuất phát chuẩn (0°)'
        rows = ctx.sub(ctx.start, tilt_deg=degrees)
        per_seed = [[ctx.col(ctx.sub(rows, error_scale=k, seed=s), 'return_value').mean()
                     for k in SCALES] for s in SEEDS]
        _band(axes[0], x, per_seed, style, label)
        fails = [[100 * ctx.col(ctx.sub(rows, error_scale=k, seed=s), 'condition_fails').sum()
                  / ctx.col(ctx.sub(rows, error_scale=k, seed=s), 'steps').sum()
                  for k in SCALES] for s in SEEDS]
        _band(axes[1], x, fails, style, label)
    axes[0].axhline(MAX_STEPS, color='#555555', linestyle=':', linewidth=.8)
    axes[0].set(xticks=x, xticklabels=labels, ylim=(0, MAX_STEPS * 1.06),
                ylabel='Tổng phần thưởng (số bước giữ thăng bằng)')
    fs.panel_label(axes[0], r'Hệ số phóng đại sai số $\beta$', '(a) Tổng phần thưởng theo mức sai số')
    axes[1].set(xticks=x, xticklabels=labels, ylim=(0, None),
                ylabel=r'Bước có $m\leq 2e_Q$ (%)')
    fs.panel_label(axes[1], r'Hệ số phóng đại sai số $\beta$', r'(b) Tỷ lệ bước có $m\leq 2e_Q$')
    for ax in axes:
        ax.tick_params(axis='x', which='minor', bottom=False, top=False)
    # Shared borderless top legend avoids covering the 9° curve at beta=30.
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc='outside upper center', ncol=4,
               frameon=False, fontsize=fs.SMALL_PT - 1,
               columnspacing=0.9, handlelength=1.8)
    fs.save(fig, 'cartpole_start', report)


def make_all(ctx, report=None):
    fs.use()
    for figure in [grid_error_margin, grid_matched_pairs, grid_layout,
                   cart_margin, cart_evaluation, baseline_learning,
                   fork_signed_direction, mujoco_signal_audit, cartpole_holdout,
                   grid_matched_by_level, cart_flip_by_percentile, cartpole_lqr,
                   cartpole_start]:
        figure(ctx, report)
