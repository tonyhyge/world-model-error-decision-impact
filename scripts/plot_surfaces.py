"""Domain and surface figures for the thesis.

3D is used only where the quantity is a smooth field over two continuous
indices and the shape is the point; colour there encodes height, so the z axis
already carries the scale and no colour bar is added that would repeat it.
Where the grid is small and sparse, a flat annotated map is used instead: a
bar field would occlude cells and give no way to read a value.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs
from experiments.common import read_csv
from src.envs.cartpole_continuous import CartPoleCompetentAgent, CartPoleDynamics
from src.envs.gridworld_mdp import make_choice_gridworld
from src.metrics.diagnostics import compute_action_margin
from src.planning.dp import value_iteration

ELEVATION, AZIMUTH = 28, -57
BOX_ASPECT = (1.18, 1, 0.66)


def _style_3d(ax, **kwargs):
    """Apply the shared typography to a 3D projection."""
    ax.set(**kwargs)
    ax.view_init(elev=ELEVATION, azim=AZIMUTH)
    ax.set_box_aspect(BOX_ASPECT)
    ax.zaxis.labelpad = 2
    ax.tick_params(labelsize=fs.SMALL_PT - 1.5, pad=-1.5)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('white')
        axis.pane.set_edgecolor(fs.GRID)
        axis.pane.set_alpha(1.0)
        axis._axinfo['grid'].update(color=fs.GRID, linewidth=0.4)


def _captions(fig, texts, y=0.015):
    """Panel captions under each column, matching the flat figures."""
    for x, text in zip(np.linspace(.5 / len(texts), 1 - .5 / len(texts),
                                   len(texts)), texts):
        fig.text(x, y, text, ha='center', va='bottom', fontsize=fs.SMALL_PT,
                 color=fs.INK)


def gridworld_surfaces(report=None):
    env = make_choice_gridworld()
    value, q, _ = value_iteration(env)
    margin = compute_action_margin(q)
    size = env.height
    x, y = np.meshgrid(np.arange(size), np.arange(size))

    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 3.05))
    panels = [(121, value.reshape(size, size), r'$V^*(s)$', 'viridis'),
              (122, margin.reshape(size, size), r'$m(s)$', 'plasma')]
    for position, z, zlabel, cmap in panels:
        ax = fig.add_subplot(position, projection='3d')
        ax.plot_surface(x, y, z, cmap=cmap, edgecolor='#303030',
                        linewidth=.35, antialiased=True)
        ax.contour(x, y, z, zdir='z', offset=float(z.min()), cmap=cmap,
                   levels=7, linewidths=.6)
        _style_3d(ax, xlabel='Cột', ylabel='Hàng', zlabel=zlabel,
                  xticks=range(size), yticks=range(size))
    fig.subplots_adjust(left=.0, right=.90, bottom=.10, top=1., wspace=.30)
    _captions(fig, ['(a) Miền giá trị tối ưu', '(b) Miền action-value margin'])
    fs.save(fig, 'surface_gridworld_value_margin', report)


def cartpole_surface(report=None):
    agent = CartPoleCompetentAgent(CartPoleDynamics())
    # Stay strictly inside the ±12° (0.2094 rad) termination angle so both
    # one-step actions remain non-terminal and no artificial tie-break corner appears.
    theta = np.linspace(-.185, .185, 121)
    theta_dot = np.linspace(-1.20, 1.20, 121)
    th, thd = np.meshgrid(theta, theta_dot)
    margin = np.empty_like(th)
    action = np.empty_like(th)
    for i in range(th.shape[0]):
        for j in range(th.shape[1]):
            state = np.array([0., 0., th[i, j], thd[i, j]])
            q = agent.get_action_values(state)
            margin[i, j] = abs(q[1] - q[0])
            action[i, j] = int(q[1] >= q[0])

    comma_1d = matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{v:.1f}'.replace('.', ',').replace('-', '\u2212')
    )
    comma_2d = matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{v:.2f}'.replace('.', ',').replace('-', '\u2212')
    )

    fig, axes = fs.figure(3.05, nrows=1, ncols=2)

    # Panel (a): 2D heatmap of margin m(s) (replaces occluded 3D cliff wall).
    im = axes[0].pcolormesh(th, thd, margin, shading='auto', cmap='cividis')
    axes[0].contour(th, thd, action, levels=[.5], colors='white',
                    linestyles='--', linewidths=1.2)
    axes[0].set(ylabel=r'Vận tốc góc $\dot\theta$ (rad/s)',
                xticks=[-0.16, -0.08, 0.0, 0.08, 0.16])
    axes[0].xaxis.set_major_formatter(comma_2d)
    axes[0].yaxis.set_major_formatter(comma_1d)
    axes[0].grid(False)
    bar = fig.colorbar(im, ax=axes[0], shrink=.92, pad=.03)
    bar.set_label(r'Margin $m(s)$', fontsize=fs.SMALL_PT - 1)
    bar.ax.tick_params(labelsize=fs.SMALL_PT - 1.5)
    bar.outline.set_linewidth(.6)
    fs.panel_label(axes[0], r'Góc $\theta$ (rad)',
                   r'(a) Bản đồ margin tại $x=\dot{x}=0$')

    # Panel (b): decision regions with visible, labeled margin contours.
    palette = matplotlib.colors.ListedColormap(['#56B4E9', '#E69F00'])
    axes[1].pcolormesh(th, thd, action, shading='auto', cmap=palette)
    cs = axes[1].contour(th, thd, margin, levels=[2, 6, 10, 14],
                         colors='#222222', linewidths=.75)
    axes[1].clabel(cs, fmt=lambda v: f'{int(v)}', inline=True,
                   fontsize=fs.SMALL_PT - 2, colors='#111111')
    axes[1].contour(th, thd, action, levels=[.5], colors='white', linewidths=1.8)
    axes[1].set(ylabel=r'Vận tốc góc $\dot\theta$ (rad/s)',
                xticks=[-0.16, -0.08, 0.0, 0.08, 0.16])
    axes[1].xaxis.set_major_formatter(comma_2d)
    axes[1].yaxis.set_major_formatter(comma_1d)
    axes[1].grid(False)
    axes[1].text(-.168, 0.98, '$a = 1$', color='#6B3300',
                 fontsize=fs.SMALL_PT, fontweight='bold')
    axes[1].text(.102, -1.08, '$a = 0$', color='#003B55',
                 fontsize=fs.SMALL_PT, fontweight='bold')
    fs.panel_label(axes[1], r'Góc $\theta$ (rad)',
                   '(b) Miền quyết định & đồng mức')
    fs.save(fig, 'surface_cartpole_margin_region', report)


def empirical_error_map(report=None):
    """Measured flip rate and policy loss over the (margin, error) grid.

    Drawn flat rather than as a 3D bar field. The grid is small and sparse, so
    a bar field occludes cells and leaves no way to read a value; an annotated
    map prints every number and keeps the empty combinations visibly empty.
    """
    rows = read_csv('exp1_gridworld_results.csv')
    margins = np.array([float(r['margin']) for r in rows])
    errors = np.array([float(r['actual_l1']) for r in rows])
    flips = np.array([int(r['decision_flip']) for r in rows])
    losses = np.array([float(r['policy_loss']) for r in rows])
    # Fixed bins declared from observed ranges; aggregate all repetitions/seeds.
    edges = np.unique(np.quantile(margins, np.linspace(0, 1, 7)))
    levels = np.array(sorted(set(errors.round(12))))
    centers = (edges[:-1] + edges[1:]) / 2
    flip_grid = np.full((len(levels), len(centers)), np.nan)
    loss_grid = np.full_like(flip_grid, np.nan)
    for i, level in enumerate(levels):
        for j in range(len(centers)):
            upper = (margins <= edges[j + 1] if j == len(centers) - 1
                     else margins < edges[j + 1])
            mask = (np.isclose(errors, level, atol=1e-10)
                    & (margins >= edges[j]) & upper)
            if mask.any():
                flip_grid[i, j] = flips[mask].mean() * 100
                loss_grid[i, j] = losses[mask].mean()

    fig, axes = fs.figure(3.25, nrows=1, ncols=2)
    panels = [(flip_grid, 'Đổi hành động (%)', 'magma_r', '{:.0f}', 2),
              (loss_grid, r'$J(\pi^*)-J(\widehat\pi)$', 'viridis_r', '{:.3f}', 3)]
    for ax, (grid, label, cmap, fmt, _) in zip(axes, panels):
        masked = np.ma.masked_invalid(grid)
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad('#f2f2f2')
        image = ax.pcolormesh(np.arange(len(centers) + 1),
                              np.arange(len(levels) + 1), masked,
                              cmap=palette, shading='flat',
                              edgecolors=fs.GRID, linewidth=.4)
        ax.set(xticks=np.arange(len(centers)) + .5,
               xticklabels=[f'{c:.2f}'.replace('.', ',') for c in centers],
               yticks=np.arange(len(levels)) + .5,
               yticklabels=[f'{v:.2f}'.replace('.', ',') for v in levels],
               ylabel=r'Sai số thực tế $\|\widehat P-P\|_1$')
        ax.tick_params(direction='out', top=False, right=False,
                       labelsize=fs.SMALL_PT - 1.5)
        ax.minorticks_off()
        ax.grid(False)
        # Pick the label colour from the luminance of the cell it sits on, not
        # from a value threshold: a reversed colour map inverts that mapping.
        norm = image.norm
        palette_lookup = image.cmap
        for i in range(len(levels)):
            for j in range(len(centers)):
                if not np.isfinite(grid[i, j]):
                    continue
                red, green, blue, _ = palette_lookup(norm(grid[i, j]))
                luminance = .299 * red + .587 * green + .114 * blue
                ax.text(j + .5, i + .5, fmt.format(grid[i, j]).replace('.', ','),
                        ha='center', va='center', fontsize=fs.SMALL_PT - 2.5,
                        color='white' if luminance < .55 else fs.INK)
        bar = fig.colorbar(image, ax=ax, shrink=.9, pad=.03)
        bar.set_label(label, fontsize=fs.SMALL_PT - 1)
        bar.ax.tick_params(labelsize=fs.SMALL_PT - 2)
        bar.outline.set_linewidth(.6)
    fs.panel_label(axes[0], 'Margin (trung điểm nhóm)', '(a) Tỷ lệ đổi hành động')
    fs.panel_label(axes[1], 'Margin (trung điểm nhóm)', '(b) Tổn thất chính sách')
    fs.save(fig, 'grid_error_impact_map', report)


def first_order_law(report=None):
    """First-order margin sensitivity against the exact solve, and its threshold.

    Panel (a) uses a clean 2D parity plot (exact vs approximate Δm) comparing
    the naive approximation (ignoring rival revisit) against the full
    first-order sensitivity with κ_a, making the r = 0.493 -> 0.999 jump
    immediately visible without 3D scatter occlusion.
    """
    rows = read_csv('exp7_first_order_law.csv')
    measured = np.array([float(r['measured_margin_shift']) for r in rows])
    predicted = np.array([float(r['predicted_margin_shift']) for r in rows])
    naive = np.array([float(r['predicted_shift']) for r in rows])

    comma_2d = matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{v:.2f}'.replace('.', ',').replace('-', '\u2212')
    )

    fig, axes = fs.figure(3.05, nrows=1, ncols=2)

    # Panel (a): 2D parity scatter (exact vs approximate Δm)
    ax0 = axes[0]
    xlo = min(measured.min(), predicted.min()) * 1.08
    xhi = 0.008
    ylo = min(measured.min(), predicted.min(), naive.min()) * 1.06
    yhi = 0.035
    ax0.plot([xlo, xhi], [xlo, xhi], color='#555555', linestyle='--', linewidth=.95,
             label='Khớp lý tưởng ($y = x$)', zorder=2)
    ax0.scatter(measured, naive, marker='^', s=12, facecolors='none',
                edgecolors=fs.series(1)['color'], linewidths=.55, alpha=.65,
                label=r'Bỏ cạnh tranh ($\kappa\equiv 1$)', zorder=3)
    ax0.scatter(measured, predicted, marker='o', s=10,
                color=fs.series(0)['color'], edgecolors='none', alpha=.78,
                label=r'Bậc nhất đầy đủ ($\kappa_a$)', zorder=4)
    ax0.set(xlim=(xlo, xhi), ylim=(ylo, yhi),
            xticks=[-0.15, -0.10, -0.05, 0.00],
            ylabel=r'$\Delta m$ xấp xỉ bậc nhất')
    ax0.xaxis.set_major_formatter(comma_2d)
    ax0.yaxis.set_major_formatter(comma_2d)
    ax0.tick_params(labelsize=fs.SMALL_PT - 1)
    fs.panel_label(ax0, r'$\Delta m$ giải chính xác',
                   '(a) Độ nhạy margin bậc nhất')
    fs.legend(ax0, loc='lower left', fontsize=fs.SMALL_PT - 2.0,
              handlelength=1.4, borderpad=0.25, labelspacing=0.22)

    # Panel (b): Decision flip rate vs normalized transfer ratio τ / τ_crit
    ax1 = axes[1]
    flips = np.array([int(r['decision_flip']) for r in rows])
    edges = np.linspace(0, 2.2, 23)
    for column, style, label in [
            ('fraction_of_naive_critical', fs.series(1), 'Bỏ cạnh tranh'),
            ('fraction_of_critical', fs.series(0), 'Bậc nhất đầy đủ')]:
        ratio = np.array([float(r[column]) for r in rows])
        centers, rates = [], []
        for l_edge, r_edge in zip(edges[:-1], edges[1:]):
            mask = (ratio >= l_edge) & (ratio < r_edge)
            if mask.sum():
                centers.append((l_edge + r_edge) / 2)
                rates.append(100 * flips[mask].mean())
        ax1.plot(centers, rates, label=label, markersize=3.2,
                 **dict(style, linestyle=style['linestyle']))
    ax1.axvline(1., color='#CC0000', linestyle='--', linewidth=1.1,
                label='Ngưỡng xấp xỉ')
    ax1.set(ylabel='Đổi hành động (%)', xlim=(0, 2.25), ylim=(-4, 104))
    fs.panel_label(ax1, r'$\tau/\tau_{\mathrm{crit}}$',
                   '(b) Ngưỡng đổi quyết định')
    fs.legend(ax1, loc='lower right', fontsize=fs.SMALL_PT - 2.0,
              handlelength=1.6, borderpad=0.25, labelspacing=0.22)
    fs.save(fig, 'first_order_law', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    fs.use()
    gridworld_surfaces(args.report)
    cartpole_surface(args.report)
    empirical_error_map(args.report)
    first_order_law(args.report)
