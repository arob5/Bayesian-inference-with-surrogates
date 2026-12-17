"""Running MCMC chains, and adaptive MCMC sampling of a `Distribution`."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.random as jr
import jax.numpy as jnp
from blackjax.base import UpdateFn, State

from uncprop.utils.types import Array, PRNGKey
from uncprop.methods.probability.distribution import Distribution
from uncprop.methods.inference.mcmc.transition_kernels import (
    AdaptationSettings,
    AdaptationState,
    AdaptiveRWState,
    _proposal_tril_from_adaptation,
    init_adaptive_rwmh_kernel,
)


def mcmc_loop(key: PRNGKey,
              kernel: UpdateFn,
              initial_state: State,
              num_samples: int = 4000):
    """Main MCMC loop for all samplers. Returns (states, infos)."""

    @jax.jit
    def one_step(state, key):
        state, info = kernel(key, state)
        return state, (state, info)

    keys = jax.random.split(key, num_samples)
    _, (states, infos) = jax.lax.scan(one_step, initial_state, keys)

    return states, infos


def mcmc_loop_multiple_chains(key: PRNGKey,
                              kernel: UpdateFn,
                              initial_state: State,
                              num_samples: int = 4000,
                              num_chains: int = 4):
    """Vectorized MCMC loop over multiple chains. Returns (states, infos)."""

    @jax.jit
    def one_step(states, key):
        keys = jr.split(key, num_chains)
        states, infos = jax.vmap(kernel)(keys, states)
        return states, (states, infos)

    keys = jr.split(key, num_samples)
    _, (states, infos) = jax.lax.scan(one_step, initial_state, keys)

    return states, infos


def sample_distribution(key: PRNGKey,
                        dist: Distribution, 
                        n_samples: int,
                        initial_position: Array,
                        n_chains: int = 1, 
                        n_burnin: int = 0,
                        thin_window: int = 1,
                        prop_cov: Array | None = None,
                        adapt: bool = True,
                        adapt_kwargs: Mapping[str, Any] | None = None):
    """ MCMC sampling for Distribution objects

    Adaptive Metropolis-Hastings with various reasonable defaults for
    sampling from distributions with densities. Specifying `n_warmup > 0`
    will run an initial warmup run with covariance adaptation for `n_warmup`
    iterations. The tuned proposal covariance will then be fixed during the
    main run. `n_burnin` specifies how many samples to drop at the beginning
    of the main chain. The defaults are set for the workflow where a longer 
    warmup run is conducted and no burnin is dropped from the main chain.
    `n_samples` is the number of samples that will be returned by
    this function. The actual number of samples in the main chain will be 
    `n_burnin + n_samples * thin_window`.

    Returns:
        tuple, containing:
            - positions: (n_samples, dim) array of samples
            - states: full set of states from the main chain
            - warmup_samp: full set of states from warmup chain / None if no warmup
            - prop_cov: full proposal covariance used in main chain
    """
    
    key_warmup_kernel, key_warmup_samp, key_kernel, key_samp = jr.split(key, 4)
    
    if initial_position.shape[0] != n_chains:
        raise ValueError(f'initial_position should have leadning batch index of length n_chains = {n_chains}')

    # target density
    logdensity = lambda x: dist.log_density(x).squeeze()

    # Initialize proposal covariance (will be adapted)
    if prop_cov is None:
        prop_cov = _init_dist_proposal_cov(dist)
    
    # run mcmc
    adapt_kwargs = adapt_kwargs or {}
    adapt_settings = AdaptationSettings(**adapt_kwargs)

    initial_state, kernel = init_adaptive_rwmh_kernel(key=key_warmup_kernel,
                                                      logdensity_fn=logdensity,
                                                      initial_position=initial_position,
                                                      adapt_settings=adapt_settings,
                                                      initial_cov=prop_cov, 
                                                      initial_log_scale=0.0,
                                                      n_chains=n_chains)
    
    n_samples_total = n_burnin + thin_window * n_samples
    states, infos = mcmc_loop_multiple_chains(key=key_warmup_samp,
                                              kernel=kernel,
                                              initial_state=initial_state,
                                              num_samples=n_samples_total,
                                              num_chains=n_chains)
    jax.block_until_ready(states)

    # drop burnin and thin
    positions = states.position[n_burnin:]
    positions = positions[::thin_window]

    # mean acceptance rate (over all chains and iterations)
    accept_rate = float(jnp.mean(infos.acceptance_rate))

    return {'positions': positions,
            'states': states,
            'infos': infos,
            'accept_rate': accept_rate,
            'prop_cov': prop_cov,
            'kernel': kernel,
            'initial_state': initial_state}


def _init_dist_proposal_cov(dist: Distribution):
    """A reasonable initial covariance"""

    low, high = dist.support
    infinite_support = jnp.any(jnp.isinf(low) | jnp.isinf(high))
    if infinite_support:
        prop_cov = jnp.identity(dist.dim)
    else:
        prop_sd = 0.1 * (jnp.broadcast_to(high, dist.dim) - jnp.broadcast_to(low, dist.dim))
        prop_cov = jnp.diag(prop_sd ** 2)

    return prop_cov


def _extract_tuned_warmup_quantities(warmup_samp: AdaptiveRWState):
    """Valid for single and multi-chain. For latter assumes leading batch index."""

    # Final position from warmup
    initial_position = warmup_samp.position[-1]

    # Final proposal covariance from warmup
    final_log_scale = warmup_samp.adapt_state.log_scale[-1]
    final_cov = warmup_samp.adapt_state.cov_prop[-1]
    final_adapt_state = AdaptationState(cov_prop=final_cov, 
                                        log_scale=final_log_scale, 
                                        times_adapted=0)
    L = _proposal_tril_from_adaptation(final_adapt_state)

    perm = jnp.arange(L.ndim, dtype=jnp.int64)
    perm = perm.at[-2:].set(jnp.array([perm[-1], perm[-2]]))
    cov_prop = L @ jnp.transpose(L, perm)

    return initial_position, cov_prop
