# uncprop/models/frequency/inverse_problem.py
"""
Defines the Bayesian inverse problem for the frequency-estimation experiment.

A unit-amplitude cosine of unknown angular frequency theta is observed at
P times t_1, ..., t_P with additive Gaussian noise:

    y_p = cos(theta t_p) + eps_p,   eps_p ~ N(0, sigma^2),   theta ~ Unif(theta_min, theta_max).

Notation follows the paper: theta is the parameter, y the data, G the forward
model, L the likelihood, pi_0 the prior, and the joint (unnormalized posterior)
density is pi_tilde(theta) = pi_0(theta) L(theta; y).

The log-likelihood is taken WITHOUT its additive normalizing constant,

    log L(theta; y) = -0.5 * ||y - G(theta)||^2 / sigma^2 <= 0,

so that its upper bound is exactly zero. With a uniform prior the log joint
density differs from the log-likelihood by the constant -log(theta_max - theta_min).
"""
from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr

from uncprop.custom_types import Array, ArrayLike, PRNGKey
from uncprop.core.inverse_problem import Prior, Posterior


FREQUENCY_DEFAULT_SETTINGS = {
    'sigma': 0.4,
    'theta_range': (0.5, 6.0),
    't_obs': (1.0, 2.0, 3.0),
}


def generate_frequency_inv_prob_rep(key: PRNGKey,
                                    sigma: float = 0.4,
                                    theta_range: tuple[float, float] = (0.5, 6.0),
                                    t_obs: ArrayLike = (1.0, 2.0, 3.0)):
    """ Top-level function for generating an instance of the frequency inverse problem

    Draws the ground truth theta0 ~ pi_0 and the data y = G(theta0) + eps
    ("World D" of the experiment spec: deterministic truth, the forward model
    is exact).

    Returns:
        tuple: (posterior, theta0, y) where `posterior` is the exact Posterior,
        `theta0` has shape (1,) and `y` has shape (P,).
    """
    key_theta, key_noise = jr.split(key, 2)

    prior = UniformPrior1D(low=theta_range[0], high=theta_range[1], name='theta')
    forward_model = FrequencyForwardModel(t_obs)

    theta0 = prior.sample(key_theta).ravel()                      # (1,)
    observable = forward_model(theta0).ravel()                     # (P,)
    y = observable + sigma * jr.normal(key_noise, observable.shape)

    likelihood = FrequencyLikelihood(observation=y, noise_sd=sigma,
                                     forward_model=forward_model)
    posterior = Posterior(prior, likelihood)

    return posterior, theta0, y


class UniformPrior1D(Prior):
    """Uniform prior on the interval [low, high] for a scalar parameter."""

    def __init__(self, low: float, high: float, name: str = 'theta'):
        if not (high > low):
            raise ValueError('UniformPrior1D requires high > low')
        self._low = float(low)
        self._high = float(high)
        self._name = name
        self._log_norm = -jnp.log(self._high - self._low)

    @property
    def dim(self) -> int:
        return 1

    @property
    def support(self) -> tuple[Array, Array]:
        return jnp.array([self._low]), jnp.array([self._high])

    @property
    def par_names(self) -> list:
        return [self._name]

    def log_density(self, x: ArrayLike) -> Array:
        x = jnp.atleast_2d(x)
        inside = jnp.all((x >= self._low) & (x <= self._high), axis=1)
        return jnp.where(inside, self._log_norm, -jnp.inf)

    def sample(self, key: PRNGKey, n: int = 1) -> Array:
        return jr.uniform(key, shape=(n, 1), minval=self._low, maxval=self._high)


class FrequencyForwardModel:
    """Parameter-to-observable map G(theta) = (cos(theta t_p))_{p=1}^P."""

    def __init__(self, t_obs: ArrayLike):
        self.t_obs = jnp.asarray(t_obs, dtype=float).ravel()
        self.dim_par = 1
        self.dim_obs = self.t_obs.shape[0]

    def __call__(self, theta: ArrayLike) -> Array:
        """
        theta is (n, 1), (n,) or a scalar. Returns the (n, P) array of
        observables.
        """
        theta = jnp.asarray(theta, dtype=float).reshape(-1, 1)
        return jnp.cos(theta * self.t_obs[None, :])


class FrequencyLikelihood:
    """ Gaussian log-likelihood without its additive constant

    Implements the LogDensity protocol: __call__ maps (n, 1) parameter batches
    to (n,) log-likelihood values -0.5 ||y - G(theta)||^2 / sigma^2, which are
    bounded above by zero.
    """

    def __init__(self,
                 observation: Array,
                 noise_sd: float,
                 forward_model: FrequencyForwardModel):
        self.observation = jnp.asarray(observation).ravel()
        self.noise_sd = float(noise_sd)
        self.forward_model = forward_model
        if self.observation.shape[0] != forward_model.dim_obs:
            raise ValueError('observation and forward model dimension mismatch')

    @property
    def noise_cov_tril(self) -> Array:
        return self.noise_sd * jnp.eye(self.forward_model.dim_obs)

    def __call__(self, x: ArrayLike) -> Array:
        return self.observable_to_logdensity(self.forward(x))

    def forward(self, x: ArrayLike) -> Array:
        return self.forward_model(x)

    def observable_to_logdensity(self, observable: ArrayLike) -> Array:
        """
        observable is (n, P) or (P,). Returns the (n,) constant-free
        log-likelihood at each observable.
        """
        observable = jnp.atleast_2d(observable)
        resid = self.observation[None, :] - observable
        return -0.5 * jnp.sum(resid**2, axis=1) / self.noise_sd**2

    def log_density_upper_bound(self, x: ArrayLike) -> Array:
        """The constant-free Gaussian log-likelihood is at most zero."""
        x = jnp.atleast_2d(x)
        return jnp.zeros(x.shape[0])
