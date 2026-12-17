"""
Smoke tests for the VSEM and elliptic PDE problems.

For each problem, at reduced scale: generate one inverse problem, fit the
emulator, build the surrogate distribution, and check that the plug-in mean and
EUP log densities are finite at prior draws.
"""
from jax import config
config.update('jax_enable_x64', True)

import jax.numpy as jnp
import jax.random as jr

from uncprop.core.surrogate import FwdModelGaussianSurrogate
from uncprop.models.elliptic_pde.inverse_problem import PDESettings, generate_pde_inv_prob_rep
from uncprop.models.elliptic_pde.surrogate import fit_pde_surrogate
from uncprop.models.vsem.inverse_problem import generate_vsem_inv_prob_rep
from uncprop.models.vsem.surrogate import fit_vsem_surrogate


def assert_finite_approximations(surrogate_distribution, points):
    for approximation in (surrogate_distribution.expected_surrogate_approx(include_nugget=True),
                          surrogate_distribution.expected_density_approx(include_nugget=True)):
        assert bool(jnp.all(jnp.isfinite(approximation.log_density(points))))


def test_vsem_problem():
    key_problem, key_emulator, key_points = jr.split(jr.key(0), 3)
    posterior = generate_vsem_inv_prob_rep(key=key_problem, par_names=['av', 'veg_init'],
                                           n_windows=12, n_days_per_window=30,
                                           observed_variable='lai',
                                           noise_cov_tril=jnp.identity(12))
    for tag in ('gp', 'clip_gp'):
        surrogate_distribution, _ = fit_vsem_surrogate(key=key_emulator, surrogate_tag=tag,
                                                       posterior=posterior, n_design=8,
                                                       design_method='lhc', verbose=False)
        assert surrogate_distribution.surrogate.design.X.shape == (8, 2)
        assert_finite_approximations(surrogate_distribution, posterior.prior.sample(key_points, 5))


def test_elliptic_pde_problem():
    key_problem, key_emulator, key_points = jr.split(jr.key(1), 3)
    obs_locations = jnp.array([10, 30, 60, 75])
    posterior, *_ = generate_pde_inv_prob_rep(key=key_problem,
                                              noise_cov=1e-4 * jnp.identity(len(obs_locations)),
                                              n_kl_modes=6, obs_locations=obs_locations,
                                              settings=PDESettings())
    design, emulator, _, _ = fit_pde_surrogate(key=key_emulator, posterior=posterior, n_design=8,
                                               design_method='lhc', num_iters=50)
    assert design.X.shape == (8, 6) and emulator.output_dim == len(obs_locations)
    surrogate_distribution = FwdModelGaussianSurrogate(
        gp=emulator, log_prior=posterior.prior.log_density, y=posterior.likelihood.observation,
        noise_cov_tril=posterior.likelihood.noise_cov_tril,
        support=posterior.prior.truncated_support)
    assert_finite_approximations(surrogate_distribution, posterior.prior.sample(key_points, 5))
