"""Plotting helpers shared by the experiments."""
from collections.abc import Mapping
import math

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import seaborn as sns
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm

from uncprop.utils.types import Array, ArrayLike


def set_plot_theme():
    sns.set_theme(style='ticks', palette='colorblind')
    sns.set_context('paper', font_scale=1.5)

    # Specific Paul Tol color scheme when comparing different posteriors
    colors = {
        'exact': "#4477AA",
        'mean': "#EE6677",
        'eup': "#228833",
        'ep': "#CCBB44",
        'aux': "#888888"
    }

    return colors


def smart_subplots(
    nrows=None, ncols=None, figsize=None,
    tight=True, nplots=None, max_cols=None,
    flatten=True, squeeze=True, sharex=False, sharey=False,
    **kwargs
):
    """
    Wrapper for plt.subplots with enhanced features.
    - tight: Use tight_layout if True
    - nrows, ncols, figsize: as in plt.subplots
    - nplots, max_cols: alternative way to choose grid shape (row-major order)
    - flatten: If True (default), always return flat list of axes
    """
 
    # grid specification logic
    if nplots is not None:
        if (nrows is not None) or (ncols is not None):
            raise ValueError("Specify either nplots (with optional max_cols), OR nrows/ncols, not both.")
        if nplots <= 0:
            raise ValueError("nplots must be positive")
        if max_cols is not None and max_cols <= 0:
            raise ValueError("max_cols must be positive if specified")
        
        # row major logic: Fill rows first
        _max_cols = max_cols if max_cols is not None else 1
        ncols = min(nplots, _max_cols)
        nrows = math.ceil(nplots / ncols)
    elif nrows is not None or ncols is not None:
        if nrows is None or ncols is None:
            raise ValueError("If specifying nrows or ncols, both must be provided.")
        if nrows <= 0 or ncols <= 0:
            raise ValueError("nrows and ncols must both be positive")
        nplots = nrows * ncols
    else:
        # Defaults to one plot
        nrows, ncols, nplots = 1, 1, 1

    # Reasonable auto-sizing if not specified
    if figsize is None:
        base_width = 4.0  # inches per subplot
        base_height = 3.0
        width = ncols * base_width
        height = nrows * base_height
        figsize = (width, height)

    fig, axs = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        squeeze=squeeze,
        sharex=sharex,
        sharey=sharey,
        **kwargs
    )

    if tight:
        fig.tight_layout()

    if flatten:
        # Always return as flat list of axes (even if originally an array or single Axes)
        if isinstance(axs, np.ndarray):
            out_axs = axs.flatten().tolist()
        else:
            out_axs = [axs]
        return fig, out_axs
    else:
        return fig, axs
    

def plot_coverage_curve(log_coverage: Array, 
                        probs: Array, 
                        names: list[str] | None = None):
    """
    Args:
        log_coverage: (n, n_prob) array, where the (i,j) element is the log coverage of the ith
                      distribution at probability level probs[j].
        probs: coverage levels in [0, 1], array of shape (n_prob,)
    """
    log_coverage = jnp.atleast_2d(log_coverage)
    n_curves = log_coverage.shape[0]

    if names is None:
        names = [f'dist{i}' for i in range(n_curves)]

    # coverage curves
    fig, ax = plt.subplots()
    for i in range(n_curves):
        ax.plot(probs, jnp.exp(log_coverage[i]), label=names[i])

    # Add line y = x
    xmin, xmax = ax.get_xlim()
    x = np.linspace(xmin, xmax, 100)
    y = x
    ax.plot(x, y, linestyle='--')

    ax.set_xlabel('nominal coverage')
    ax.set_ylabel('actual coverage')
    ax.legend()

    return fig, ax


def plot_coverage_curve_reps(log_coverage: Array, 
                             probs: Array, 
                             names: list[str] | None = None,
                             colors: Mapping[str, str] | None = None,
                             qmin: float = 0.05,
                             qmax: float = 0.95,
                             single_plot: bool = False,
                             alpha: float = 0.3,
                             xlabel: str = 'nominal coverage',
                             ylabel: str = 'actual coverage',
                             set_title: bool = True,
                             ax: Axes | None = None,
                             **kwargs) -> tuple[Figure, Axes]:
    """
    Summarizes an ensemble of coverage curves, typically from multiple replicates
    of an experiment. Arguments are the same as `plot_coverage_curve`
    except that `log_coverage` has a leading batch access; i.e., it is shape
    (n_reps, n_dists, n_probs). `qmin` and `qmax` specify the quantiles defining
    the width of the confidence band.

    Optionally plots lines on single plot, or splits into multiple plots.
    """
    if ax is not None and not single_plot:
        raise ValueError('currently only allows passing `ax` for `single_plot = True`')

    log_coverage = jnp.atleast_3d(log_coverage)
    n_curves = log_coverage.shape[1]
    
    if names is None:
        names = [f'dist{i}' for i in range(n_curves)]

    # compute quantiles for each distribution
    q = jnp.array([qmin, 0.5, qmax])
    quantiles = jnp.quantile(jnp.exp(log_coverage), q=q, axis=0) # (3, n_dists, n_probs)

    if ax is not None:
        fig = ax.figure
        axs = [ax] * n_curves
    elif single_plot:
        fig, ax = plt.subplots()
        axs = [ax] * n_curves
    else:
        fig, axs = smart_subplots(nplots=n_curves, **kwargs)

    for i, ax in enumerate(axs):
        label = names[i]
        color = colors[label] if (colors is not None and label in colors) else None
        ax.fill_between(probs, quantiles[0,i,:], quantiles[2,i,:], 
                        label=label, color=color, alpha=alpha)
        ax.plot(probs, quantiles[1,i,:], color=color)

        if not single_plot and set_title:
            ax.set_title(names[i])

        # Add line y = x
        if i == 0 or not single_plot:
            xmin, xmax = ax.get_xlim()
            x = np.linspace(xmin, xmax, 100)
            y = x
            aux_color = colors['aux'] if (colors is not None and 'aux' in colors) else None
            ax.plot(x, y, linestyle='--', color=aux_color)

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
  
    if single_plot:
        axs[0].legend()

    return fig, axs


def plot_marginal_pred_1d(x: Array,
                          mean: Array,
                          lower: Array,
                          upper: Array,
                          colors: Mapping[str, str] | None = None,
                          points: Array | None = None,
                          true_y: Array | None = None,
                          interval_alpha: float = 0.3,
                          ax: Axes | None = None,
                          **kwargs):
    
    if colors is not None:
        mean_color = colors['mean'] if 'mean' in colors else None
        interval_color = colors['interval'] if 'interval' in colors else None
        points_color = colors['points'] if 'points' in colors else None
        true_color = colors['true'] if 'true' in colors else None
    else:
        mean_color = interval_color = points_color = true_color = None

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax.plot(x, mean, linestyle='-', color=mean_color)
    ax.fill_between(x, lower, upper, alpha=interval_alpha, color=interval_color)

    if true_y is not None:
        ax.plot(x, true_y, linestyle='-', color=true_color)
    if points is not None:
        y0,y1 = ax.get_ylim()
        ax.vlines(points, 0, 1, transform=ax.get_xaxis_transform(), linestyles='--', colors=points_color)
    
    return fig, ax


def plot_gp_1d(x: Array,
               mean: Array,
               sd: Array,
               colors: Mapping[str, str] | None = None,
               points: Array | None = None,
               true_y: Array | None = None,
               interval_prob: float = 0.95,
               interval_alpha: float = 0.3,
               ax: Axes | None = None,
               **kwargs):
    """
    If provided, `colors` should have keys 'mean', 'interval',
    'points', 'true'.
    """
    q = (1 - interval_prob) / 2
    shift = jnp.abs(norm.ppf(q))

    return plot_marginal_pred_1d(x=x,
                                 mean=mean,
                                 lower=mean-shift*sd,
                                 upper=mean+shift*sd,
                                 colors=colors,
                                 points=points,
                                 true_y=true_y,
                                 interval_alpha=interval_alpha,
                                 ax=ax)

# -----------------------------------------------------------------------------
# 1-D visualization helpers (conventions of the review-paper toy example,
# experiments/toy1d, promoted here so that experiment code can share them)
# -----------------------------------------------------------------------------

import matplotlib as mpl
import matplotlib.ticker as ticker
from jax.scipy.special import logsumexp
from scipy.stats import gaussian_kde

# Colors for plotting a 1-D GP emulator: mean, credible band, design points,
# true target function.
GP_COLORS_1D = {
    'mean': '#AA3377',
    'interval': '#EEBBDD',
    'points': '#888888',
    'true': '#000000',
}


def set_plot_theme_1d(font_scale: float = 3.0, linewidth: float = 3.0):
    """
    Plot theme for the 1-D illustrative figures: `set_plot_theme()` colors for
    the posterior approximations, a large-font paper context, and no top/right
    spines. Returns (approx_colors, gp_colors).
    """
    approx_colors = set_plot_theme()
    sns.set_context('paper', font_scale=font_scale,
                    rc={'lines.linewidth': linewidth, 'axes.linewidth': 1.5})
    mpl.rcParams['axes.spines.right'] = False
    mpl.rcParams['axes.spines.top'] = False
    return approx_colors, dict(GP_COLORS_1D)


def trajectory_band_stats(samples: Array,
                          transform: str | None = None,
                          interval_prob: float = 0.95) -> dict[str, Array]:
    """
    Pointwise mean and lower/upper quantiles of a set of trajectories.

    `samples` is (n_traj, n_points), typically unnormalized log-density
    trajectories on a grid. With `transform=None` the mean is the arithmetic mean
    of the samples; with `transform='exp'` the mean is the log of the mean of the
    exponentiated samples (i.e., the log of E[exp(f)]). The quantiles are
    invariant to the monotone transform, so all statistics are returned on the
    scale of `samples` (log scale for log-density trajectories).
    """
    samples = jnp.asarray(samples)
    q_lower = 0.5 * (1 - interval_prob)

    if transform is None:
        mean = jnp.mean(samples, axis=0)
    elif transform == 'exp':
        mean = logsumexp(samples, axis=0) - jnp.log(samples.shape[0])
    else:
        raise ValueError(f'Invalid transform: {transform}')

    lower = jnp.quantile(samples, q=q_lower, axis=0)
    upper = jnp.quantile(samples, q=1 - q_lower, axis=0)

    return {'mean': mean, 'lower': lower, 'upper': upper}


def format_log10_axis(ax: Axes, axis: str = 'y', max_ticks: int = 5):
    """
    Format an axis whose data are natural-log values so that ticks land on
    powers of ten and are labelled as 10^k.
    """
    ln10 = float(jnp.log(10.0))
    lo, hi = ax.get_ylim() if axis == 'y' else ax.get_xlim()
    n_decades = max((hi - lo) / ln10, 1.0)
    decades_per_tick = max(1, int(math.ceil(n_decades / max_ticks)))

    def log_formatter(x, pos):
        return f'$10^{{{int(round(x / ln10))}}}$'

    ax_obj = ax.yaxis if axis == 'y' else ax.xaxis
    ax_obj.set_major_locator(ticker.MultipleLocator(ln10 * decades_per_tick))
    ax_obj.set_major_formatter(ticker.FuncFormatter(log_formatter))


def plot_lognorm_1d(x: Array,
                    mean: Array,
                    sd: Array,
                    colors: Mapping[str, str] | None = None,
                    points: Array | None = None,
                    true_y: Array | None = None,
                    interval_prob: float = 0.95,
                    interval_alpha: float = 0.3,
                    ax: Axes | None = None,
                    **kwargs):
    """
    Plot the pointwise marginals of a log-normal process exp(f), f ~ GP with
    marginal mean `mean` and standard deviation `sd`, on a log-scale y-axis:
    the log-normal mean exp(mean + sd^2/2) and a central interval. `true_y`
    should be on the log scale.
    """
    log_mean_ln = mean + 0.5 * sd**2
    z = norm.ppf(1 - (1 - interval_prob) / 2)

    fig, ax = plot_marginal_pred_1d(x=x, mean=log_mean_ln,
                                    lower=mean - z * sd, upper=mean + z * sd,
                                    colors=colors, points=points, true_y=true_y,
                                    interval_alpha=interval_alpha, ax=ax)
    format_log10_axis(ax, axis='y')
    return fig, ax


# -----------------------------------------------------------------------------
# 2-D plots on a grid
# -----------------------------------------------------------------------------

def plot_2d_heatmap(X, Y, Z, dim_names, title=None, points=None, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    # pcolormesh expects X, Y, Z of shape (ny, nx)
    pcm = ax.pcolormesh(X, Y, Z, shading='auto')

    # optionally add points
    if points is not None:
        points = np.atleast_2d(points)
        ax.plot(points[:,0], points[:,1], 'o')

    fig.colorbar(pcm, ax=ax)
    ax.set_xlabel(dim_names[0])
    ax.set_ylabel(dim_names[1])
    ax.set_title(title)

    return fig, ax


def plot_2d_mask(mask: Array, 
                 grid_shape: tuple[int, int],
                 prob_idx: ArrayLike | None = None):
    """
    Plots coverage mask, as returned by get_grid_coverage_mask()
    """

    if mask.ndim != 3:
        raise ValueError('mask should be 3d, as returned by `get_grid_coverage_mask()`.')
    if prob_idx is not None:
        prob_idx = jnp.atleast_1d(prob_idx)
        mask = mask[:, prob_idx, :]

    n, m, d = mask.shape
    d1, d2 = grid_shape
    if d != d1 * d2:
        raise ValueError(f'Grid shape {grid_shape} and flat mask length {d} disagree.')
    
    fig, axs = plt.subplots(nrows=n, ncols=m)
    axs = np.atleast_2d(axs)

    for i in range(n):
        for j in range(m):
            ax = axs[i,j]
            mask_grid = mask[i,j,:].reshape(d1, d2).astype(int)
            ax.imshow(mask_grid, origin='lower', interpolation='nearest')
    
    return fig, axs


def plot_2d_kde(samp, flat_grid, low, high, contours=True, gridsize=200):
    """
    Plot a 2D kernel density estimate as a heatmap, with optional contours.

    Parameters
    ----------
    samp : array_like, shape (n, 2)
        Samples from a 2D distribution.
    low : array_like, shape (2,)
        Lower bounds of the support (x_min, y_min).
    high : array_like, shape (2,)
        Upper bounds of the support (x_max, y_max).
    contours : bool, default=True
        Whether to overlay contour lines on the heatmap.
    gridsize : int, default=200
        Number of grid points per dimension used for the KDE evaluation.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The created axes.
    """
    samp = np.asarray(samp)
    low = np.asarray(low)
    high = np.asarray(high)

    if samp.ndim != 2 or samp.shape[1] != 2:
        raise ValueError("samp must have shape (n, 2)")
    if low.shape != (2,) or high.shape != (2,):
        raise ValueError("low and high must have shape (2,)")

    # Create evaluation grid
    x = np.linspace(low[0], high[0], gridsize)
    y = np.linspace(low[1], high[1], gridsize)
    xx, yy = np.meshgrid(x, y)
    grid = np.vstack([xx.ravel(), yy.ravel()])

    # Fit KDE and evaluate on grid
    kde = gaussian_kde(samp.T)
    zz = kde(grid).reshape(gridsize, gridsize)

    # Plot
    fig, ax = plt.subplots()

    im = ax.imshow(
        zz,
        origin="lower",
        extent=(low[0], high[0], low[1], high[1]),
        aspect="auto",
    )

    if contours:
        ax.contour(
            xx,
            yy,
            zz,
            levels=10,
            linewidths=1.0,
        )

    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    fig.colorbar(im, ax=ax, label="Density")

    return fig, ax
