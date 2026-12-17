"""The expected posterior by quadrature on a grid."""
from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.special import logsumexp

from uncprop.utils.types import Array
from uncprop.methods.probability.grid import normalize_density_over_grid


def estimate_ep_grid(logpi_samples: Array, cell_area: float | None) -> Array:
    """
    Estimate the expected posterior (EP) on a grid from Monte Carlo samples
    of unnormalized log-density trajectories.

    Estimates log E_f[ pi(u_j; f) / Z(f) ] at grid nodes u_j: each row of
    `logpi_samples` is normalized over the grid (converting densities to cell
    masses via `cell_area`), and the normalized masses are averaged over rows.

    Args:
        logpi_samples: array of shape (S, M). Row s contains [log pi(u_j; f^{(s)})]_{j=1..M},
                       the unnormalized log-density of trajectory f^{(s)} at the M grid nodes.
        cell_area: area of one grid cell (constant across cells), or None if the rows
                   already represent point masses.

    Returns:
        Array of shape (M,): the log of the normalized EP cell masses,
        log{ (1/S) sum_s pi(u_j; f^{(s)}) / Z(f^{(s)}) }.
    """
    logp, _ = normalize_density_over_grid(logpi_samples, cell_area=cell_area, return_log=True)
    n_densities, _ = logp.shape

    # log of normalized ep density
    log_ep = logsumexp(logp, axis=0) - jnp.log(n_densities) # (M,)

    return log_ep
