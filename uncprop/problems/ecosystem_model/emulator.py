from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
from gpjax.gps import Prior as GPPrior

from uncprop.utils.types import Array, ArrayLike, PRNGKey
from uncprop.methods.probability.inverse_problem import Posterior
from uncprop.methods.emulator.gaussian_process.fitting import construct_gp, train_gp_hyperpars
from uncprop.methods.emulator.gaussian_process.covariance_functions import BatchedRBF
from uncprop.methods.emulator.gaussian_process.gp import GPEmulator
from uncprop.methods.surrogate.distribution import LogDensGPSurrogate, LogDensClippedGPSurrogate
from uncprop.methods.emulator.design import construct_design


def fit_vsem_emulator(key: PRNGKey,
                      surrogate_tag: str,
                      posterior: Posterior,
                      n_design: int,
                      design_method: str,
                      gp_train_args: dict | None = None,
                      verbose: bool = True,
                      jitter: float = 0.0) -> tuple[LogDensGPSurrogate | LogDensClippedGPSurrogate, dict]:
    """ Fit a GP emulator of the VSEM log posterior and return the surrogate distribution it induces

    Note that `posterior` represents the posterior of the exact inverse problem that 
    we are trying to approximate.
    """
    key, key_design = jr.split(key, 2)

    # sample design points
    if design_method == 'lhc':
        prior_sampler = posterior.prior.sample_lhc
    elif design_method == 'uniform':
        prior_sampler = posterior.prior.sample
    else:
        raise ValueError(f'Invalid design method {design_method}')

    design = construct_design(key=key_design,
                              n_design=n_design, 
                              prior_sampler=prior_sampler,
                              f=lambda x: posterior.log_density(x))

    # fit log-posterior emulator
    if design.in_dim != posterior.dim:
        raise ValueError(f'Design and posterior dim mismatch: {design.in_dim} vs {posterior.dim}')
    if gp_train_args is None:
        gp_train_args = {}
    
    gp_untuned, bijection = construct_gp(design, set_bounds=True)
    gp, opt_info = train_gp_hyperpars(gp_untuned, bijection, design, **gp_train_args)
    if verbose:
        _print_gp_fit_info(gp, opt_info)

    # wrap gpjax object as a GPEmulator
    ker = gp.prior.kernel
    batched_kernel = BatchedRBF(batch_dim=1, input_dim=ker.n_dims,
                                lengthscale=ker.lengthscale,
                                variance=ker.variance)
    batched_gp_prior = GPPrior(mean_function=gp.prior.mean_function,
                               kernel=batched_kernel)
    batched_gp_post = batched_gp_prior * gp.likelihood
    log_density_emulator = GPEmulator(gp=batched_gp_post, design=design, jitter=jitter)

    # surrogate-induced posterior approximation
    if surrogate_tag == 'gp':
        surrogate_distribution = LogDensGPSurrogate(log_dens=log_density_emulator,
                                                    support=posterior.support)
    elif surrogate_tag == 'clip_gp':
        def log_dens_upper_bound(x: ArrayLike) -> Array:
            return posterior.likelihood.log_density_upper_bound(x) + posterior.prior.log_density(x)

        surrogate_distribution = LogDensClippedGPSurrogate(log_dens=log_density_emulator,
                                                           log_dens_upper_bound=log_dens_upper_bound,
                                                           support=posterior.support)
    else:
        raise ValueError(f'Invalid surrogate tag: {surrogate_tag}')
    
    return surrogate_distribution, opt_info


def _print_gp_fit_info(gp, opt_info):
    start_loss = opt_info['starting_loss']
    end_loss = opt_info['final_loss']
    gp_scale = jnp.sqrt(gp.prior.kernel.variance.get_value())
    gp_ls = gp.prior.kernel.lengthscale.get_value()
    gp_noise_sd = gp.likelihood.obs_stddev.get_value()

    print(f'Initial loss {start_loss}')
    print(f'Final loss {end_loss}')
    print(f'gp scale: {gp_scale}')
    print(f'gp lengthscales: {gp_ls}')
    print(f'gp noise std dev: {gp_noise_sd}')
