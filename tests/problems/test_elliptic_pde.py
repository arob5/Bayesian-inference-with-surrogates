"""
Smoke test for the elliptic PDE problem.

At reduced scale: generate one inverse problem, fit the emulator, build the
surrogate distribution, and check that the plug-in mean and EUP log densities
are finite at prior draws.
"""
from jax import config
config.update('jax_enable_x64', True)

import jax.numpy as jnp
import jax.random as jr

from uncprop.methods.surrogate.distribution import FwdModelGaussianSurrogate
from uncprop.problems.elliptic_pde.inverse_problem import PDESettings, generate_pde_inv_prob_rep
from uncprop.problems.elliptic_pde.emulator import fit_pde_emulator


def assert_finite_approximations(surrogate_distribution, points):
    for approximation in (surrogate_distribution.plug_in_mean_posterior(include_nugget=True),
                          surrogate_distribution.expected_unnormalized_posterior(include_nugget=True)):
        assert bool(jnp.all(jnp.isfinite(approximation.log_density(points))))


def test_elliptic_pde_problem():
    key_problem, key_emulator, key_points = jr.split(jr.key(1), 3)
    obs_locations = jnp.array([10, 30, 60, 75])
    posterior, *_ = generate_pde_inv_prob_rep(key=key_problem,
                                              noise_cov=1e-4 * jnp.identity(len(obs_locations)),
                                              n_kl_modes=6, obs_locations=obs_locations,
                                              settings=PDESettings())
    design, emulator, _, _ = fit_pde_emulator(key=key_emulator, posterior=posterior, n_design=8,
                                              design_method='lhc', num_iters=50)
    assert design.X.shape == (8, 6) and emulator.output_dim == len(obs_locations)
    surrogate_distribution = FwdModelGaussianSurrogate(
        gp=emulator, log_prior=posterior.prior.log_density, y=posterior.likelihood.observation,
        noise_cov_tril=posterior.likelihood.noise_cov_tril,
        support=posterior.prior.truncated_support)
    assert_finite_approximations(surrogate_distribution, posterior.prior.sample(key_points, 5))
