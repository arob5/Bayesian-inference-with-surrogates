"""
Generate the reference fixtures used by tests/methods/emulator/gaussian_process/test_gp.py.

The fixtures record the outputs of the GPEmulator implementation that
preceded the Cholesky-based rewrite (commit dde2b04). This script uses that
old API, so it only runs on a checkout of that commit:

    git archive dde2b04 | tar -x -C <dir>
    cd <dir> && PYTHONPATH=. python <this script> <out_dir> dde2b04

It writes two files:

gp_reference.npz
    Frequency problem (key 2026), 8 design points, jitter 1e-6. For each of
    the 'loglik', 'clip' and 'fwd' surrogates: the fitted hyperparameters,
    the design, and at 7 test inputs the old predictive mean and covariance
    (nugget included), the plug-in mean log density and the EUP log density.

vsem_n16_ill_conditioned.npz
    VSEM replicate 0 of the paper setup with N = 16 and jitter 1e-2, log-density
    GP. The old EUP is NaN at every point of the 50 x 50 grid. Stores the
    fitted hyperparameters, the design, the grid and the old EUP.
"""
from jax import config
config.update('jax_enable_x64', True)

import sys
from pathlib import Path

import numpy as np
import jax.numpy as jnp
import jax.random as jr

from uncprop.problems.angular_frequency.inverse_problem import generate_frequency_inv_prob_rep
from uncprop.problems.angular_frequency.emulator import (
    construct_frequency_design,
    fit_frequency_emulator,
)
from uncprop.problems.ecosystem_model.inverse_problem import generate_vsem_inv_prob_rep
from uncprop.problems.ecosystem_model.emulator import fit_vsem_emulator
from uncprop.methods.probability.grid import Grid

out_dir = Path(sys.argv[1])
commit = sys.argv[2]

# --- frequency problem: agreement with the old class ---
key_prob, key_design = jr.split(jr.key(2026), 2)
posterior, _, _ = generate_frequency_inv_prob_rep(key_prob)
design_fwd = construct_frequency_design(key_design, posterior, n_design=8)
x = jnp.linspace(0.5, 6.0, 7).reshape(-1, 1)
jitter = 1e-6

res = dict(commit=commit, x=np.asarray(x), jitter=jitter)
for tag in ('loglik', 'clip', 'fwd'):
    surr, info = fit_frequency_emulator(posterior, design_fwd, tag, jitter=jitter)
    gp = surr.emulator
    pred = gp.predict(x)
    p = f'{tag}_'
    res[p + 'X'] = np.asarray(gp.design.X)
    res[p + 'Y'] = np.asarray(gp.design.y)
    for k in ('lengthscale', 'variance', 'obs_sd', 'mean_const'):
        res[p + k] = np.asarray(info[k])
    res[p + 'pred_mean'] = np.asarray(pred.mean)
    res[p + 'pred_cov'] = np.asarray(pred.cov)
    res[p + 'plugin'] = np.asarray(surr.plug_in_mean_posterior().log_density(x))
    res[p + 'eup'] = np.asarray(surr.expected_unnormalized_posterior().log_density(x))
np.savez(out_dir / 'gp_reference.npz', **res)

# --- VSEM N = 16: the ill-conditioned case ---
inverse_problem_settings = dict(par_names=('av', 'veg_init'), n_windows=12,
                                noise_cov_tril=jnp.identity(12), n_days_per_window=30,
                                observed_variable='lai')
rep_idx, n_design, jitter = 0, 16, 1e-2
rep_key = jr.split(jr.key(9768565), 100)[rep_idx]   # experiments/vsem/runner.py
key_inv, key_surr = jr.split(rep_key, 2)
posterior = generate_vsem_inv_prob_rep(key=key_inv, **inverse_problem_settings)
surr, _ = fit_vsem_emulator(key=key_surr, posterior=posterior, n_design=n_design,
                            surrogate_tag='gp', design_method='lhc', jitter=jitter,
                            verbose=False)
grid = Grid(low=posterior.support[0], high=posterior.support[1], n_points_per_dim=[50, 50],
            dim_names=posterior.prior.par_names)
eup = np.asarray(surr.expected_unnormalized_posterior().log_density(grid.flat_grid)).ravel()
assert np.isnan(eup).any()

gp = surr.emulator
kernel = gp.gp.prior.kernel
np.savez(out_dir / 'vsem_n16_ill_conditioned.npz',
         commit=commit, rep_idx=rep_idx, jitter=jitter, x=np.asarray(grid.flat_grid),
         X=np.asarray(gp.design.X), Y=np.asarray(gp.design.y),
         lengthscale=np.asarray(kernel.lengthscale.get_value()),
         variance=np.asarray(kernel.variance.get_value()),
         mean_const=np.asarray(gp.gp.prior.mean_function.constant.get_value()),
         obs_sd=np.asarray(gp.gp.likelihood.obs_stddev.get_value()),
         old_eup=eup)
