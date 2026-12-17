from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.random as jr
import jax.numpy as jnp
import blackjax
from blackjax.base import Position, State

from uncprop.utils.types import Array, PRNGKey, ArrayLike
from uncprop.methods.probability.gaussian import _sample_gaussian_tril


# -----------------------------------------------------------------------------
# Metropolis-Hastings (light wrapper around blackjax implementation)
# -----------------------------------------------------------------------------

def init_rwmh_kernel(key: PRNGKey,
                     logdensity: Callable,
                     initial_position: Position,
                     prop_cov: Array):
    """
    Initializes blackjax random walk Metropolis-Hastings kernel with additive
    Gaussian proposals. No adaptation is done.

    Notes:
        Had some odd issues with blackjax Gaussian proposal, likely due to pytree/array
        shaping issues. Defining a simpler Gaussian proposal here that uses the fact 
        all positions are arrays in our case (not arbitrary pytrees)
    """

    # Symmetric Gaussian proposal
    L = jnp.linalg.cholesky(prop_cov, upper=False)
    
    def proposal(key: PRNGKey, position: Position):
        return _sample_gaussian_tril(key, m=position, L=L).squeeze()

    rmh = blackjax.rmh(logdensity, proposal)
    initial_state = rmh.init(initial_position, key)
    kernel = rmh.step

    return initial_state, kernel


class CustomRWState(NamedTuple):
    position: ArrayLike
    logdensity: ArrayLike
    proposal_tril: ArrayLike

class CustomRWInfo(NamedTuple):
    acceptance_rate: float
    is_accepted: bool


def init_custom_rwmh_kernel(key: PRNGKey, logdensity_fn: Callable):
    """
    Alternative to blackjax random walk Metropolis-Hastings, that also stores
    the proposal Cholesky factor in the state. This is useful for vectorizing
    over multiple chains, each of which should have its own proposal.
    """

    # build kernel function
    def kernel(key: PRNGKey, state: CustomRWState):

        key_proposal, key_accept = jr.split(key, 2)
        u = state.position
        L = state.proposal_tril

        proposal = _sample_gaussian_tril(key_proposal, 
                                         m=state.position, 
                                         L=state.proposal_tril).squeeze()

        pos_next, lp_next, accept_prob, accept = _mh_accept_reject(key_accept,
                                                                   lp_curr=state.logdensity, 
                                                                   lp_prop=logdensity_fn(proposal),
                                                                   u_curr=state.position, u_prop=proposal)

        next_state = CustomRWState(position=pos_next,
                                   logdensity=lp_next,
                                   proposal_tril=state.proposal_tril)
        info = CustomRWInfo(acceptance_rate=accept_prob, 
                            is_accepted=accept)

        return next_state, info


    # build init function
    def init_fn(position, proposal_tril):
        return CustomRWState(position=position,
                             logdensity=logdensity_fn(position),
                             proposal_tril=proposal_tril)

    return init_fn, kernel


# -----------------------------------------------------------------------------
# Adaptive Metropolis-Hastings 
# -----------------------------------------------------------------------------

def init_adaptive_rwmh_kernel(key: PRNGKey,
                              logdensity_fn: Callable,
                              initial_position: Position,
                              adapt_settings: AdaptationSettings,
                              initial_cov: Array,
                              initial_log_scale: float | None = None,
                              n_chains: int = 1):

    # build kernel function
    def kernel(key: PRNGKey, 
               state: AdaptiveRWState) -> tuple[AdaptiveRWState, AdaptiveRWInfo]:

        key_proposal, key_accept = jr.split(key, 2)
        u = state.position
        L = state.proposal_tril

        # Proposal / accept-reject step
        u_prop = _sample_gaussian_tril(key_proposal, m=u, L=L).squeeze()
        u_next, lp_next, accept_prob, accept = _mh_accept_reject(key_accept,
                                                                 lp_curr=state.logdensity, 
                                                                 lp_prop=logdensity_fn(u_prop),
                                                                 u_curr=u, u_prop=u_prop)

        # Update batch histories
        new_sample_history = jax.lax.dynamic_update_slice(state.sample_history, 
                                                          u_next.reshape(1, -1), 
                                                          (state.step_in_batch, 0))
        new_acc_history = jax.lax.dynamic_update_slice(state.accept_prob_history, 
                                                       accept_prob.reshape(-1), 
                                                       (state.step_in_batch,))
                                                                    
        # Adaptation trigger
        next_step_count = state.step_in_batch + 1
        is_update_step = (next_step_count == adapt_settings.adapt_interval)
        
        def _do_update(s):
            avg_acc = jnp.mean(s.accept_prob_history)
            new_adapt = update_adaptation(
                s.adapt_state, 
                s.sample_history, 
                avg_acc, 
                adapt_settings
            )

            new_L = _proposal_tril_from_adaptation(new_adapt)
            return new_adapt, new_L

        def _no_update(s):
            return s.adapt_state, L

        new_adapt_state, L = jax.lax.cond(
            is_update_step,
            _do_update,
            _no_update,
            state
        )

        # Reset counter if adaptation occurred
        next_step_count = jnp.where(is_update_step, 0, next_step_count)

        # Updated state and auxiliary info
        next_state = AdaptiveRWState(position=u_next,
                                     logdensity=lp_next,
                                     proposal_tril=L,
                                     adapt_state=new_adapt_state,
                                     sample_history=new_sample_history,
                                     accept_prob_history=new_acc_history,
                                     step_in_batch=next_step_count)
        info = AdaptiveRWInfo(acceptance_rate=accept_prob, 
                              is_accepted=accept)

        return next_state, info

    # Initialize state    
    dim = initial_cov.shape[-1]
    adapt_interval = adapt_settings.adapt_interval
    adapt_state = init_adaptation_state(dim=dim,
                                        initial_cov=initial_cov,
                                        initial_log_scale=initial_log_scale,
                                        n_chains=n_chains)
    logdensity_init = jnp.atleast_1d(logdensity_fn(initial_position))

    initial_state = AdaptiveRWState(position=initial_position,
                                    logdensity=logdensity_init,
                                    proposal_tril=_proposal_tril_from_adaptation(adapt_state),
                                    adapt_state=adapt_state,
                                    sample_history=jnp.zeros((n_chains, adapt_interval, dim)),
                                    accept_prob_history=jnp.zeros((n_chains, adapt_interval)),
                                    step_in_batch=jnp.zeros(n_chains, dtype=jnp.int64))

    return initial_state, kernel


class AdaptationState(NamedTuple):
    """
    Holds the state of the adaptation mechanism. The proposal covariance
    is parameterized as:
        exp(2 * log_scale) * cov_prop = s^2 * C
    
    cov_prop
        The current proposal covariance matrix (shape matrix).
    log_scale
        The log of the global scaling factor.
    times_adapted
        Counter for how many adaptation steps have occurred.
    """
    cov_prop: Array
    log_scale: float
    times_adapted: int


class AdaptiveRWState(NamedTuple):
    """State for adaptive random walk Metropolis-Hastings.

    position
        Current position of the chain.
    logdensity
        log density evaluated at the current position.
    proposal_tril
        Lower Cholesky factor of the full proposal covariance s^2 C
    adapt_state
        The current AdaptationState, storing log(s) and C
    sample_history
        Buffer for batch of samples used in adaptation
    accept_prob_history
        Buffer for batch of acceptance probabilites used in adaptation
    step_in_batch
        Counts from 0 to adapt_interval
    """
    position: Array
    logdensity: float
    proposal_tril: Array
    adapt_state: AdaptationState
    sample_history: Array
    accept_prob_history: Array
    step_in_batch: int


class AdaptiveRWInfo(NamedTuple):
    acceptance_rate: float
    is_accepted: bool


class AdaptationSettings(NamedTuple):
    """Hyperparameters for the adaptation logic.
    
    The scale is updated as:
        s_new := s * exp{scale_numerator / (N + 3) ** gamma_exponent * (accept_ratio - target_accept)}
        C_new := C + (C_hat - C) / (N + 3) ** gamma_exponent

    where N = times_adapted is the number of times adaptation has occurred up to this point.
    `accept_ratio` and `C_hat` are empirical estimates computed using the recent history of the chain.
    """
    adapt_interval: int = 50
    target_accept: float = 0.234
    adapt_cov: bool = True
    adapt_scale: bool = True
    gamma_exponent: float = 0.8
    scale_numerator: float = 10.0
    jitter: float = 1e-6
    min_log_scale: float = -10.0


def init_adaptation_state(
    dim: int, 
    initial_cov: Array | None = None, 
    initial_log_scale: float | None = None,
    n_chains: int = 1
) -> AdaptationState:
    """Initializes the adaptation state."""
    
    if initial_cov is None:
        initial_cov = jnp.eye(dim)
    
    
    if initial_log_scale is None:
        # Gelman-Roberts-Gilks heuristic: 2.38^2 / d
        initial_log_scale = jnp.log(2.38) - 0.5 * jnp.log(dim)
    
    times_adapted = jnp.array(0, dtype=jnp.int64)

    return AdaptationState(
        cov_prop=jnp.broadcast_to(initial_cov, (n_chains, dim, dim)),
        log_scale=jnp.broadcast_to(initial_log_scale, (n_chains,)),
        times_adapted=jnp.broadcast_to(times_adapted, (n_chains,))
    )


def update_adaptation(
    adapt_state: AdaptationState, 
    batch_history: Array, 
    batch_accept_rate: float,
    settings: AdaptationSettings = AdaptationSettings()
) -> AdaptationState:
    """
    Performs one step of adaptation based on a batch of MCMC history.
    
    Args:
        adapt_state: Current AdaptationState.
        batch_history: Array of shape (batch_size, dim) containing recent samples.
        batch_accept_rate: Scalar, average acceptance probability of the batch.
        settings: Hyperparameters.
    
    Returns:
        Updated AdaptationState.
    """
    
    # Calculate decay factor: gamma = (N + 3)^(-gamma_exponent)
    gamma = 1.0 / ((adapt_state.times_adapted + 3.0) ** settings.gamma_exponent)
    
    # Update Scale (Robbins-Monro)
    # l_new = l_old + eta * gamma * (acc - target)
    diff = batch_accept_rate - settings.target_accept
    scale_adjustment = settings.scale_numerator * gamma * diff
    new_log_scale = adapt_state.log_scale + scale_adjustment
    new_log_scale = jnp.maximum(new_log_scale, settings.min_log_scale)

    # Update Covariance (Stochastic Approximation / exponential moving average)
    # C_new = (1-gamma)*C_old + gamma*C_batch
    batch_cov = jnp.cov(batch_history, rowvar=False)
    batch_cov = jnp.atleast_2d(batch_cov)
    new_cov = adapt_state.cov_prop + gamma * (batch_cov - adapt_state.cov_prop)
    
    # Enforce symmetry and regularize to ensure positive definiteness
    new_cov = 0.5 * (new_cov + new_cov.T)
    new_cov = new_cov + settings.jitter * jnp.eye(new_cov.shape[0])

    return AdaptationState(
        cov_prop=new_cov,
        log_scale=new_log_scale,
        times_adapted=adapt_state.times_adapted + 1
    )


def _proposal_tril_from_adaptation(adapt_state: AdaptationState) -> Array:
    """
    Reconstructs the Cholesky decomposition of the full proposal matrix.
    Sigma = exp(2 * log_scale) * cov_prop
    L = exp(log_scale) * cholesky(cov_prop)

    Works for both single and multiple chains.
    """
    scale = jnp.exp(adapt_state.log_scale)
    L_cov = jnp.linalg.cholesky(adapt_state.cov_prop, upper=False)
    return jnp.asarray(scale)[..., None, None] * L_cov


# -----------------------------------------------------------------------------
# NUTS 
# -----------------------------------------------------------------------------

def init_nuts_kernel(key: PRNGKey, 
                     logdensity: Callable,
                     initial_position: Position,
                     num_warmup_steps: int = 1000):
    warmup = blackjax.window_adaptation(blackjax.nuts, logdensity)
    warmup_key, _ = jax.random.split(key, 2)
    (initial_state, nuts_params), _ = warmup.run(warmup_key, initial_position, num_steps=num_warmup_steps)
    kernel = blackjax.nuts(logdensity, **nuts_params).step

    return initial_state, kernel


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _mh_accept_reject(key: PRNGKey,
                      lp_curr: float,
                      lp_prop: float,
                      u_curr: ArrayLike,
                      u_prop: ArrayLike,
                      log_correction: ArrayLike = 0.0) -> tuple[Array, Array, Array, Array]:
    """ Assumes symmetric proposal """
    log_unif = jnp.log(jr.uniform(key))

    log_alpha = jnp.squeeze(lp_prop - lp_curr + log_correction)
    log_alpha = jnp.where(jnp.isnan(log_alpha), -jnp.inf, log_alpha)
    accept = log_unif < log_alpha

    u_next, lp_next = jax.lax.cond(
        accept,
        lambda _: (u_prop, lp_prop),
        lambda _: (u_curr, lp_curr),
        operand=None,
    )   

    # acceptance probability
    accept_prob = jnp.clip(jnp.exp(log_alpha), min=0.0, max=1.0)

    return u_next, lp_next, accept_prob, accept
