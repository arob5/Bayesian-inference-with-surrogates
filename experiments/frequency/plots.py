"""
Figures for the frequency-estimation experiment, from saved outputs alone.

Per-replicate figures follow the conventions of the review-paper 1-D example
(experiments/toy1d): columns are the surrogate arms (forward GP, log-density GP,
clipped log-density GP) and rows show the emulated target, the induced random
log density, the random unnormalized density, and the random normalized
posterior (mean and 95% band of trajectories), followed by the comparison of
exact / plug-in mean / EUP / EP. Axis labels use theta and the paper notation.

Usage (from experiments/frequency/):
    python plots.py --experiment-name frequency --n-design 6 --reps 0 1 2
    python plots.py --experiment-name frequency --coverage
"""
from jax import config
config.update('jax_enable_x64', True)

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from uncprop.utils.grid import Grid, normalize_density_over_grid
from uncprop.utils.plot import (
    set_plot_theme_1d,
    plot_gp_1d,
    plot_marginal_pred_1d,
    plot_lognorm_1d,
    plot_coverage_curve_reps,
    clipped_gaussian_band_stats,
    clipped_lognormal_band_stats,
    format_log10_axis,
)

ARM_ORDER = ('fwd', 'loglik', 'clip')
ARM_TITLES = {'fwd': 'forward GP', 'loglik': 'log-density GP', 'clip': 'clipped GP'}
APPROX_NAMES = ('exact', 'mean', 'eup', 'ep')

LABEL_THETA = r'$\theta$'
LABEL_LOGDENS = r'$\log \widetilde{\pi}(\theta)$'
LABEL_DENS = r'$\widetilde{\pi}(\theta)$'
LABEL_POST = r'$\pi(\theta)$'
LABEL_FWD = r'$\mathcal{G}(\theta)$'


def subdir_name(tag, n):
    return f'{tag}_N{n}'


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------

def load_rep(rep_dir):
    """Load everything needed to plot one replicate."""
    rep_dir = Path(rep_dir)
    gi = np.load(rep_dir / 'grid_info.npz')
    grid = Grid(low=gi['low'], high=gi['high'],
                n_points_per_dim=gi['n_points_per_dim'], dim_names=list(gi['dim_names']))
    dens = {k: np.asarray(v) for k, v in np.load(rep_dir / 'grid_densities.npz').items()}
    setup = {k: np.asarray(v) for k, v in np.load(rep_dir / 'setup_info.npz').items()}
    summary = {k: np.asarray(v) for k, v in np.load(rep_dir / 'rep_summary.npz').items()}

    x = np.asarray(grid.flat_grid).ravel()
    h = grid.cell_area
    log_norm = {nm: np.asarray(normalize_density_over_grid(dens[nm], cell_area=h)[0]).ravel()
                for nm in APPROX_NAMES}
    post_dens = {nm: np.exp(log_norm[nm]) / h for nm in APPROX_NAMES}   # normalized densities

    return {
        'tag': str(setup['surrogate_tag']),
        'grid': grid, 'x': x, 'h': h,
        'dens': dens, 'post_dens': post_dens,
        'mu': dens['mu'], 's2': dens['s2'],
        'design_x': np.asarray(setup['design_x']).ravel(),
        'design_y_fwd': np.asarray(setup['design_y_fwd']),
        'design_y_log_dens': np.asarray(setup['design_y_log_dens']).ravel(),
        'theta0': float(np.asarray(setup['theta0']).ravel()[0]),
        'setup': setup, 'summary': summary,
    }


# -----------------------------------------------------------------------------
# Design-point marks
# -----------------------------------------------------------------------------

def add_design_marks(ax, x_design, y_design=None, color='#888888'):
    """
    Mark the design locations. With `y_design` the design points are drawn as
    dots at their observed values (on the curve the GP interpolates); without
    it a rug of short ticks is drawn along the bottom axis.
    """
    x_design = np.asarray(x_design).ravel()
    if y_design is not None:
        ax.plot(x_design, np.asarray(y_design).ravel(), linestyle='none', marker='o',
                markersize=6, color=color, markeredgecolor='white', markeredgewidth=0.8, zorder=5)
    else:
        ax.plot(x_design, np.zeros_like(x_design), linestyle='none', marker='|',
                markersize=10, markeredgewidth=1.5, color=color,
                transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)


# -----------------------------------------------------------------------------
# Panels (each draws on a given axis)
# -----------------------------------------------------------------------------

def panel_target(rep, ax, gp_colors, interval_prob=0.95):
    """
    Row 1: the emulated target with GP mean, band, design points and truth.
    For the forward model `ax` may be a list of one axis per output (see
    `panel_target_fwd`); a single axis then shows only the first output.
    """
    x, mu, sd = rep['x'], rep['mu'], np.sqrt(rep['s2'])
    true = rep['summary']['target_true']
    if rep['tag'] == 'fwd':
        axes = list(ax) if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
        return panel_target_fwd(rep, axes, gp_colors, interval_prob=interval_prob)
    elif rep['tag'] == 'loglik':
        plot_gp_1d(x=x, mean=mu[0], sd=sd[0], colors=gp_colors,
                   true_y=true[:, 0], interval_prob=interval_prob, ax=ax)
        ax.set_ylabel(LABEL_LOGDENS)
    else:
        b = rep['summary']['log_dens_upper_bound']
        stats = clipped_gaussian_band_stats(mu[0], sd[0], b, interval_prob=interval_prob)
        plot_marginal_pred_1d(x=x, mean=np.asarray(stats['mean']), lower=np.asarray(stats['lower']),
                              upper=np.asarray(stats['upper']), colors=gp_colors,
                              true_y=true[:, 0], ax=ax)
        ax.set_ylabel(LABEL_LOGDENS)
    add_design_marks(ax, rep['design_x'], rep['design_y_log_dens'], color=gp_colors['points'])
    return ax


def panel_target_fwd(rep, axes, gp_colors, interval_prob=0.95):
    """
    Forward-model target: one panel per output G_p(theta) = cos(theta t_p),
    each with GP mean, band, design points and truth, labelled by t_p.
    """
    x, mu, sd = rep['x'], rep['mu'], np.sqrt(rep['s2'])
    true = rep['summary']['target_true']
    t_obs = np.asarray(rep['setup']['t_obs']).ravel()
    n_show = min(len(axes), mu.shape[0])
    for p in range(n_show):
        ax = axes[p]
        plot_gp_1d(x=x, mean=mu[p], sd=sd[p], colors=gp_colors,
                   true_y=true[:, p], interval_prob=interval_prob, ax=ax)
        add_design_marks(ax, rep['design_x'], rep['design_y_fwd'][:, p], color=gp_colors['points'])
        ax.set_ylabel(rf'$\mathcal{{G}}_{p + 1}(\theta)$')
        ax.text(0.98, 0.8, rf'$t_{p + 1} = {t_obs[p]:g}$', transform=ax.transAxes,
                ha='right', va='center', fontsize='small')
        ax.tick_params(labelbottom=False)
    return axes


def panel_logdens(rep, ax, gp_colors, **kwargs):
    """Row 2: random unnormalized log density (trajectory mean and band) vs exact."""
    s = rep['summary']
    exact = rep['dens']['exact'] + float(s['exact_log_dens_shift'])
    plot_marginal_pred_1d(x=rep['x'], mean=s['traj_logdens_mean'], lower=s['traj_logdens_lower'],
                          upper=s['traj_logdens_upper'], colors=gp_colors, true_y=exact, ax=ax)
    add_design_marks(ax, rep['design_x'], rep['design_y_log_dens'] + float(s['exact_log_dens_shift']),
                     color=gp_colors['points'])
    ax.set_ylabel(LABEL_LOGDENS)
    return ax


def panel_dens(rep, ax, gp_colors, interval_prob=0.95):
    """Row 3: random unnormalized density; EUP is its mean. Log axis for log-density arms."""
    x, mu, sd = rep['x'], rep['mu'][0], np.sqrt(rep['s2'][0])
    s = rep['summary']
    exact = rep['dens']['exact'] + float(s['exact_log_dens_shift'])
    y_design = rep['design_y_log_dens'] + float(s['exact_log_dens_shift'])
    if rep['tag'] == 'loglik':
        plot_lognorm_1d(x=x, mean=mu, sd=sd, colors=gp_colors,
                        true_y=exact, interval_prob=interval_prob, ax=ax)
        add_design_marks(ax, rep['design_x'], y_design, color=gp_colors['points'])
    elif rep['tag'] == 'clip':
        stats = clipped_lognormal_band_stats(mu, sd, s['log_dens_upper_bound'], interval_prob=interval_prob)
        plot_marginal_pred_1d(x=x, mean=np.asarray(stats['mean']), lower=np.asarray(stats['lower']),
                              upper=np.asarray(stats['upper']), colors=gp_colors, true_y=exact, ax=ax)
        add_design_marks(ax, rep['design_x'], y_design, color=gp_colors['points'])
        format_log10_axis(ax, axis='y')
    else:
        plot_marginal_pred_1d(x=x, mean=np.exp(rep['dens']['eup']),
                              lower=np.exp(s['traj_logdens_lower']), upper=np.exp(s['traj_logdens_upper']),
                              colors=gp_colors, true_y=np.exp(exact), ax=ax)
        add_design_marks(ax, rep['design_x'], np.exp(y_design), color=gp_colors['points'])
    ax.set_ylabel(LABEL_DENS)
    return ax


def panel_post(rep, ax, gp_colors, **kwargs):
    """Row 4: random normalized posterior (trajectory mean = EP, band) vs exact."""
    s = rep['summary']
    # the stored quantiles are on the log scale (see trajectory_band_stats)
    plot_marginal_pred_1d(x=rep['x'], mean=np.exp(s['traj_post_logmean']), lower=np.exp(s['traj_post_lower']),
                          upper=np.exp(s['traj_post_upper']), colors=gp_colors,
                          true_y=rep['post_dens']['exact'], ax=ax)
    add_design_marks(ax, rep['design_x'], color=gp_colors['points'])
    ax.set_ylabel(LABEL_POST)
    return ax


def panel_post_approx(rep, ax, post_colors, **kwargs):
    """Exact / plug-in mean / EUP / EP normalized densities with design points."""
    z = [rep['post_dens'][nm] for nm in APPROX_NAMES]
    rep['grid'].plot(z=z, titles=list(APPROX_NAMES), colors=post_colors, ax=ax)
    add_design_marks(ax, rep['design_x'], color=post_colors.get('aux', '#888888'))
    ax.axvline(rep['theta0'], color=post_colors.get('aux', '#888888'), linestyle=':', linewidth=1.5)
    ax.set_ylabel(LABEL_POST)
    return ax


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

def _rep_dirs_for(base_dir, n_design, rep_idx, tags=ARM_ORDER):
    dirs = {}
    for tag in tags:
        d = Path(base_dir) / subdir_name(tag, n_design) / f'rep{rep_idx}'
        if (d / 'rep_summary.npz').exists():
            dirs[tag] = d
    return dirs


def plot_pushforward_figure(rep_dirs: dict, interval_prob=0.95, figsize_per=(4.0, 4.0)):
    """
    4 x n_arms figure: target (fwd only), random log density, random unnormalized
    density, random normalized posterior. `rep_dirs` maps tag -> replicate dir.
    """
    approx_colors, gp_colors = set_plot_theme_1d()
    tags = [t for t in ARM_ORDER if t in rep_dirs]
    reps = {t: load_rep(rep_dirs[t]) for t in tags}

    fig = plt.figure(figsize=(figsize_per[0] * len(tags), figsize_per[1] * 4), constrained_layout=True)
    gs = fig.add_gridspec(nrows=4, ncols=len(tags))
    axes = np.empty((4, len(tags)), dtype=object)
    rows = [panel_target, panel_logdens, panel_dens, panel_post]
    for j, tag in enumerate(tags):
        # rows 2-4 share the x axis within a column
        for i in (1, 2, 3):
            axes[i, j] = fig.add_subplot(gs[i, j], sharex=axes[1, j] if i > 1 else None)
        if tag == 'fwd':
            # the target row of the forward-model column holds one sub-panel per output
            n_out = reps[tag]['mu'].shape[0]
            sub = gs[0, j].subgridspec(n_out, 1, hspace=0.05)
            sub_axes = [fig.add_subplot(sub[p, 0], sharex=axes[1, j]) for p in range(n_out)]
            panel_target_fwd(reps[tag], sub_axes, gp_colors, interval_prob=interval_prob)
            axes[0, j] = sub_axes[0]
        else:
            axes[0, j] = fig.add_subplot(gs[0, j])
            axes[0, j].axis('off')
        for i in (1, 2, 3):
            rows[i](reps[tag], axes[i, j], gp_colors, interval_prob=interval_prob)
            if j > 0:
                axes[i, j].set_ylabel('')
            if i < 3:
                axes[i, j].tick_params(labelbottom=False)
        axes[0, j].set_title(ARM_TITLES[tag])
        axes[-1, j].set_xlabel(LABEL_THETA)
    return fig, axes


def plot_posterior_approx_figure(rep_dirs: dict, interval_prob=0.95, figsize_per=(4.5, 4.0)):
    """
    2 x n_arms figure: the emulated log density (row 1) and the posterior
    approximations exact / mean / EUP / EP (row 2), shared y limits per row.
    """
    approx_colors, gp_colors = set_plot_theme_1d()
    tags = [t for t in ARM_ORDER if t in rep_dirs]
    reps = {t: load_rep(rep_dirs[t]) for t in tags}

    fig, axes = plt.subplots(nrows=2, ncols=len(tags),
                             figsize=(figsize_per[0] * len(tags), figsize_per[1] * 2),
                             sharex='col', sharey='row', squeeze=False, constrained_layout=True)
    for j, tag in enumerate(tags):
        if tag == 'fwd':
            panel_logdens(reps[tag], axes[0, j], gp_colors)
        else:
            panel_target(reps[tag], axes[0, j], gp_colors, interval_prob=interval_prob)
        panel_post_approx(reps[tag], axes[1, j], approx_colors)
        axes[0, j].set_title(ARM_TITLES[tag])
        axes[1, j].set_xlabel(LABEL_THETA)
        if j > 0:
            axes[0, j].set_ylabel('')
            axes[1, j].set_ylabel('')
        legend = axes[1, j].get_legend()
        if j < len(tags) - 1:
            legend.remove()
        else:
            handles, labels = axes[1, j].get_legend_handles_labels()
            legend.remove()
            axes[1, j].legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False)
    return fig, axes


def load_coverage_data(base_dir, tag, n, num_reps):
    """Stack coverage curves of completed replicates: (n_reps, n_dists, n_probs)."""
    setup_dir = Path(base_dir) / subdir_name(tag, n)
    curves, first = [], None
    for i in range(num_reps):
        p = setup_dir / f'rep{i}' / 'coverage.npz'
        if p.exists():
            cov = np.load(p)
            curves.append(np.asarray(cov['log_coverage']))
            first = first or {'probs': np.asarray(cov['probs']), 'dist_names': list(cov['dist_names'])}
    if not curves:
        return None
    return {'log_coverage': np.stack(curves), **first}


def plot_coverage_grid(base_dir, tag, design_sizes, num_reps=200, figsize_scale=3.0):
    """
    Coverage figure for one arm: rows = design sizes, columns = mean / EUP / EP;
    each panel shows the median and 10-90% band of the coverage curve across
    replicates (same layout as the VSEM experiment figure).
    """
    approx_colors, _ = set_plot_theme_1d(font_scale=1.5, linewidth=2.0)
    approx = ['mean', 'eup', 'ep']
    fig, axs = plt.subplots(len(design_sizes), len(approx),
                            figsize=(figsize_scale * len(approx), figsize_scale * len(design_sizes)),
                            squeeze=False)
    has_data = False
    for r, n in enumerate(design_sizes):
        data = load_coverage_data(base_dir, tag, n, num_reps)
        if data is None:
            continue
        has_data = True
        for c, nm in enumerate(approx):
            ax = axs[r, c]
            idx = data['dist_names'].index(nm)
            plot_coverage_curve_reps(log_coverage=data['log_coverage'][:, [idx], :],
                                     probs=data['probs'], names=[nm], colors=approx_colors,
                                     qmin=0.1, qmax=0.9, single_plot=True, ax=ax, alpha=0.2)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(nm if r == 0 else '')
            ax.set_xlabel('nominal' if r == len(design_sizes) - 1 else '')
            ax.set_ylabel(f'actual (N = {n})' if c == 0 else '')
            if ax.get_legend() is not None:
                ax.get_legend().remove()
    if not has_data:
        plt.close(fig)
        return None, None
    fig.tight_layout()
    return fig, axs


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Frequency experiment figures')
    parser.add_argument('--experiment-name', type=str, default='frequency')
    parser.add_argument('--base-dir', type=str, default=None)
    parser.add_argument('--figures-dir', type=str, default=None,
                        help='default: <base-dir>/figures')
    parser.add_argument('--n-design', type=int, nargs='*', default=[6],
                        help='design sizes for per-replicate figures')
    parser.add_argument('--reps', type=int, nargs='*', default=[0, 1, 2],
                        help='replicate indices for per-replicate figures')
    parser.add_argument('--coverage', action='store_true', help='also produce coverage figures')
    parser.add_argument('--coverage-sizes', type=int, nargs='*', default=[4, 6, 8, 12, 16, 24])
    parser.add_argument('--num-reps', type=int, default=200)
    parser.add_argument('--fmt', type=str, default='pdf')
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    base_dir = Path(args.base_dir) if args.base_dir else repo_root / 'out' / args.experiment_name
    fig_dir = Path(args.figures_dir) if args.figures_dir else base_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    for n in args.n_design:
        for i in args.reps:
            rep_dirs = _rep_dirs_for(base_dir, n, i)
            if not rep_dirs:
                print(f'No completed replicates for N={n}, rep{i}')
                continue
            fig, _ = plot_pushforward_figure(rep_dirs)
            out = fig_dir / f'pushforward_N{n}_rep{i}.{args.fmt}'
            fig.savefig(out, bbox_inches='tight'); plt.close(fig); print(f'Saved: {out}')

            fig, _ = plot_posterior_approx_figure(rep_dirs)
            out = fig_dir / f'post_approx_N{n}_rep{i}.{args.fmt}'
            fig.savefig(out, bbox_inches='tight'); plt.close(fig); print(f'Saved: {out}')

    if args.coverage:
        for tag in ARM_ORDER:
            fig, _ = plot_coverage_grid(base_dir, tag, args.coverage_sizes, num_reps=args.num_reps)
            if fig is not None:
                out = fig_dir / f'coverage_{tag}.{args.fmt}'
                fig.savefig(out, bbox_inches='tight'); plt.close(fig); print(f'Saved: {out}')


if __name__ == '__main__':
    main()
