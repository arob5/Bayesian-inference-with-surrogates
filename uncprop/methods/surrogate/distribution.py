"""Surrogate distributions: random probability distributions induced by an emulator."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import jax
import jax.numpy as jnp

from uncprop.utils.types import Array, PRNGKey, ArrayLike
from uncprop.methods.probability.distribution import (
    Distribution,
    DistributionFromDensity,
    GaussianFromNumpyro,
)
from uncprop.methods.probability.gaussian import (
    clipped_gaussian_mean,
    log_clipped_lognormal_mean,
    _gaussian_log_density_tril,
)
from uncprop.methods.emulator.emulator import Emulator, PredDist
from uncprop.methods.emulator.gaussian_process.gp import GPEmulator


class SurrogateDistribution(ABC):
    r"""
    A random probability distribution induced by an emulator.

    Let f be the emulator, a random function with the emulator's predictive
    distribution. Each realization of f defines an unnormalized density
    p(u; f) on the parameter space, and so the random distribution

        pi(u; f) = p(u; f) / Z(f),        Z(f) = int p(u; f) du.

    p(u; f), Z(f) and pi(u; f) are the random unnormalized density, normalizing
    constant and normalized density. A subclass fixes how p depends on f; for
    example, f may emulate the log density, p(u; f) = exp{f(u)}, or a forward
    model G inside a Gaussian likelihood, p(u; f) = pi_0(u) N(y | f(u), C).

    Two deterministic approximations of pi have explicit unnormalized densities:

        plug-in mean posterior:            p(u; E[f])
        expected unnormalized posterior:   E[p(u; f)]
    """

    @property
    @abstractmethod
    def emulator(self) -> Emulator:
        """The emulator f."""
        pass

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimension of the parameter space."""
        pass

    @property
    @abstractmethod
    def support(self) -> tuple[ArrayLike, ArrayLike]:
        """Lower and upper bounds of the parameter space."""
        pass

    def log_density_from_prediction(self, pred: PredDist) -> PredDist:
        """
        Push an emulator predictive distribution through the log-density map.

        `pred` is the predictive distribution of f at a set of inputs u. Returns
        the distribution of log p(u; f) at those inputs.
        """
        raise NotImplementedError

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """Push samples of the emulator through the log-density map.

        The sample-based analog of `log_density_from_prediction`: for each
        sample f^(s) of the emulator outputs at the inputs u_1, ..., u_K,
        returns log p(u_i; f^(s)).

        Subclasses must override.

        Parameters
        ----------
        pred_samples : Array
            Samples from ``sample_emulator_prediction(key, input, n)``.
            The shape depends on the emulator (single- vs. multi-output).
        input : ArrayLike, shape (K, d)
            The input points that ``pred_samples`` correspond to.

        Returns
        -------
        log_density_samples : Array, shape (n, K)
            Entry [s, i] is log p(u_i; f^(s)).
        """
        raise NotImplementedError

    def log_density(self, input: ArrayLike, *, include_nugget: bool) -> PredDist:
        """
        The distribution of log p(u; f) at a set of inputs u.

        Computes the emulator predictive distribution at `input` and passes it
        to `log_density_from_prediction`. `include_nugget` is passed to the
        emulator's `predict`.
        """
        pred = self.emulator.predict(input, include_nugget=include_nugget)
        return self.log_density_from_prediction(pred)

    def sample_emulator_prediction(self, key: PRNGKey, input: ArrayLike, n: int = 1, *,
                                   include_nugget: bool) -> Array:
        """
        Sample the emulator predictive distribution jointly at a set of inputs.
        `include_nugget` is passed to the emulator's `predict`.

        Returns an array of shape (n, q, K) for K inputs and q emulator outputs.
        """
        return self.emulator.predict(input, include_nugget=include_nugget).sample(key, n=n)

    def sample_trajectory(self, key: PRNGKey, **kwargs) -> Distribution:
        """Sample a realization of the random distribution.

        A realization of pi(u; f) is a deterministic Distribution. Subclasses
        typically sample a log-density trajectory and return a
        DistributionFromDensity.
        """
        raise NotImplementedError('sample_trajectory() not implemented by SurrogateDistribution object.')

    def plug_in_mean_posterior(self, *, include_nugget: bool) -> Distribution:
        """The plug-in mean posterior, with unnormalized density p(u; E[f])."""
        raise NotImplementedError

    def expected_unnormalized_posterior(self, *, include_nugget: bool) -> Distribution:
        """The expected unnormalized posterior (EUP), with unnormalized density E[p(u; f)]."""
        raise NotImplementedError


# -----------------------------------------------------------------------------
# Log-Density Surrogates
# -----------------------------------------------------------------------------

class LogDensGPSurrogate(SurrogateDistribution):
    """
    A SurrogateDistribution induced by a Gaussian process emulator f of the
    log density:

        pi(u; f) = exp{f(u)} / Z(f),        Z(f) = int exp{f(u)} du.
    """

    def __init__(self, 
                 log_dens: GPEmulator, 
                 support: tuple[ArrayLike, ArrayLike] | None = None):
        if not isinstance(log_dens, GPEmulator):
            raise ValueError(f'LogDensGPSurrogate requires `log_dens` to be a GPEmulator, got {type(log_dens)}')
        if log_dens.output_dim != 1:
            raise ValueError(f'The log-density GP must have one output, got {log_dens.output_dim}')

        if support is None:
            support = (-jnp.inf, jnp.inf)

        self._emulator = log_dens
        self._support = support

    @property
    def emulator(self):
        return self._emulator
    
    @property
    def dim(self):
        return self.emulator.input_dim
    
    @property
    def support(self):
        return self._support
    
    def log_density_from_prediction(self, pred: PredDist):
        """Emulator predictions are log-density predictions."""
        return pred

    def sample_emulator_prediction(self, key: PRNGKey, input: ArrayLike, n: int = 1, *,
                                   include_nugget: bool) -> Array:
        """
        Sample the log-density emulator jointly at K inputs. The GP has a
        single output, so the output axis is removed: returns shape (n, K).
        """
        samples = super().sample_emulator_prediction(key, input, n, include_nugget=include_nugget)
        return samples[:, 0, :]

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """For a log-density emulator, the samples are log-density values."""
        return pred_samples

    def plug_in_mean_posterior(self, *, include_nugget: bool) -> DistributionFromDensity:
        """
        The plug-in mean posterior: log density mu(x), the GP mean.

        The GP mean does not depend on the nugget, so `include_nugget` does not
        change the result. It is required so that all SurrogateDistribution
        classes share this signature.
        """

        gp = self.emulator
        plug_in_log_density = lambda x: gp.mean(x)[0]

        return DistributionFromDensity(log_dens=plug_in_log_density,
                                       dim=gp.input_dim)

    def expected_unnormalized_posterior(self, *, include_nugget: bool) -> Distribution:
        """
        The expected unnormalized posterior. exp{f(x)} is log-normal, so its
        expectation is the log-normal mean: log density mu(x) + v(x) / 2, where v
        is the GP variance (with the nugget if `include_nugget`).
        """
        gp = self.emulator

        def log_expected_dens(x):
            mean = gp.mean(x)[0]
            variance = gp.variance(x, include_nugget=include_nugget)[0]
            return mean + 0.5 * variance

        return DistributionFromDensity(log_dens=log_expected_dens,
                                       dim=gp.input_dim)
    

class LogDensClippedGPSurrogate(SurrogateDistribution):
    """
    The same form as LogDensGPSurrogate, but the GP f(u) is "clipped"; i.e., it
    is replaced by g(u) := min{f(u), b(u)} where b(u) is a given pointwise upper
    bound. This is useful when the posterior density being approximated has a 
    known upper bound.

    The emulator is the GP f (`self.emulator`); the clipping is applied to
    its predictions.
    """

    def __init__(self, 
                 log_dens: GPEmulator,
                 log_dens_upper_bound: Callable[[ArrayLike], Array],
                 support: tuple[ArrayLike, ArrayLike] | None = None):
        if not isinstance(log_dens, GPEmulator):
            raise ValueError(f'LogDensGPSurrogate requires `log_dens` to be a GPEmulator, got {type(log_dens)}')
        if log_dens.output_dim != 1:
            raise ValueError(f'The log-density GP must have one output, got {log_dens.output_dim}')

        if support is None:
            support = (-jnp.inf, jnp.inf)

        self._emulator = log_dens
        self._log_dens_upper_bound = log_dens_upper_bound
        self._support = support

    @property
    def emulator(self):
        return self._emulator
    
    @property
    def dim(self):
        return self.emulator.input_dim
    
    @property
    def support(self):
        return self._support
    
    def sample_emulator_prediction(self, key: PRNGKey, input: ArrayLike, n: int = 1, *,
                                   include_nugget: bool) -> Array:
        """
        Sample the GP jointly at K inputs and clip the samples at the upper
        bound. The GP has a single output, so the output axis is removed:
        returns shape (n, K).
        """
        gaussian_samp = super().sample_emulator_prediction(key, input, n, include_nugget=include_nugget)[:, 0, :]
        upper_bound = self._log_dens_upper_bound(input).ravel()
        return jnp.clip(gaussian_samp, max=upper_bound)
    
    def log_density_from_prediction(self, pred: PredDist):
        return pred

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """Apply the clip to convert GP samples into clipped log-density samples.

        This is idempotent if ``pred_samples`` came from
        ``self.sample_emulator_prediction`` (which already applies the clip).
        But it also correctly handles samples of shape (n, K) drawn from the
        raw GP.
        """
        upper_bound = self._log_dens_upper_bound(input).ravel()
        return jnp.clip(pred_samples, max=upper_bound)

    def plug_in_mean_posterior(self, *, include_nugget: bool) -> DistributionFromDensity:
        """
        The plug-in mean posterior of the clipped emulator g = min{f, b}: log
        density E[min{f(x), b(x)}] for f(x) ~ N(mu(x), v(x)), where v is the GP
        variance (with the nugget if `include_nugget`).
        """
        log_dens_upper_bound = self._log_dens_upper_bound
        gp = self.emulator

        def plug_in_log_density(x):
            gaussian_mean = gp.mean(x)[0]
            gaussian_var = gp.variance(x, include_nugget=include_nugget)[0]
            upper_bound = log_dens_upper_bound(x)
            return clipped_gaussian_mean(gaussian_mean, gaussian_var, upper_bound)

        return DistributionFromDensity(log_dens=plug_in_log_density,
                                       dim=gp.input_dim)

    def expected_unnormalized_posterior(self, *, include_nugget: bool) -> Distribution:
        """
        The expected unnormalized posterior: log density
        log E[exp(min{f(x), b(x)})] for f(x) ~ N(mu(x), v(x)), where v is the GP
        variance (with the nugget if `include_nugget`).
        """
        log_dens_upper_bound = self._log_dens_upper_bound
        gp = self.emulator

        def log_expected_dens(x):
            gaussian_mean = gp.mean(x)[0]
            gaussian_var = gp.variance(x, include_nugget=include_nugget)[0]
            upper_bound = log_dens_upper_bound(x)
            return log_clipped_lognormal_mean(gaussian_mean, gaussian_var, upper_bound)
        
        return DistributionFromDensity(log_dens=log_expected_dens,
                                       dim=gp.input_dim)


# -----------------------------------------------------------------------------
# Forward Model Surrogates
# -----------------------------------------------------------------------------

class FwdModelGaussianSurrogate(SurrogateDistribution):
    """
    A random distribution induced by a (potentially multi-output) GP pushed 
    through a Gaussian likelihood.

    Assumes the model:
        pi(u; f) = pi_0(u) * N(y | f(u), C), f ~ GP(m, k)

    If y is an (p,) array, then evaluating f(U) on a batch of m inputs should
    produce a GaussianFromNumpyro with event shape (m,) and batch shape (p,).
    This implies the mean/variance will be (p,m) and covariance/cholesky
    will be (p,m,m).

    Notes:
        If the multi-output GP models correlation across outputs, at present
        this correlation is not used in this class - for now treats all 
        GPs as batch independent multioutput models.
    """

    def __init__(self,
                 gp: GPEmulator,
                 log_prior: Callable,
                 y: Array,
                 noise_cov_tril: Array,
                 support: tuple[ArrayLike, ArrayLike] | None = None):
        
        if support is None:
            support = (-jnp.inf, jnp.inf)

        self._support = support
        self._emulator = gp
        self.log_prior = log_prior
        self.y = y
        self.noise_cov_tril = noise_cov_tril

    @property
    def emulator(self) -> Emulator:
        return self._emulator

    @property
    def dim(self) -> int:
        return self.emulator.input_dim

    @property
    def support(self) -> tuple[ArrayLike, ArrayLike]:
        return self._support
    
    @property
    def noise_cov(self):
        return self.noise_cov_tril @ self.noise_cov_tril.T

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """Push samples of the forward-model emulator through the
        unnormalized log-density map.

        The log density at input u is
            log pi(u; f) = log pi_0(u) + log N(y | f(u), C),
        so ``pred_samples`` (which are samples of f at the input points)
        can be fed directly into the Gaussian log-likelihood.

        Parameters
        ----------
        pred_samples : Array
            Samples of the emulator predictive at ``input`` with shape
            ``(n, K)`` for single-output GPs or ``(n, p, K)`` for
            multi-output GPs (p = output dim, K = number of inputs).
        input : ArrayLike, shape (K, d)

        Returns
        -------
        log_density_samples : Array, shape (n, K)
        """
        pred_samples = jnp.asarray(pred_samples)

        # Normalize shape to (n, p, K)
        if pred_samples.ndim == 2:
            pred_samples = pred_samples[:, None, :]
        elif pred_samples.ndim != 3:
            raise ValueError(
                f'Expected pred_samples with ndim in (2, 3), '
                f'got ndim={pred_samples.ndim}'
            )

        n, p, K = pred_samples.shape

        # Stack per-sample, per-input means into (n*K, p)
        means_flat = jnp.transpose(pred_samples, (0, 2, 1)).reshape(n * K, p)

        # log-likelihood at each (sample, input) pair
        log_lik_flat = _gaussian_log_density_tril(
            self.y, m=means_flat, L=self.noise_cov_tril
        )  # (n*K,)
        log_lik = log_lik_flat.reshape(n, K)

        # log-prior is constant over samples
        log_prior_vals = jnp.asarray(self.log_prior(input)).ravel()  # (K,)

        return log_lik + log_prior_vals[None, :]

    def plug_in_mean_posterior(self, *, include_nugget: bool) -> Distribution:
        """
        The plug-in mean posterior: log density log pi_0(x) + log N(y | mu(x), C).

        The GP mean does not depend on the nugget, so `include_nugget` does not
        change the result. It is required so that all SurrogateDistribution
        classes share this signature.
        """
        gp = self.emulator
        log_prior = self.log_prior
        y = self.y
        noise_cov_tril = self.noise_cov_tril

        def logdensity(x):
            m_x = gp.mean(x).T                                # (m, q)
            log_prior_x = log_prior(x)
            return log_prior_x + _gaussian_log_density_tril(y, m=m_x, L=noise_cov_tril)

        return DistributionFromDensity(log_dens=logdensity,
                                       dim=gp.input_dim,
                                       support=self.support)
    
    
    def expected_unnormalized_posterior(self, *, include_nugget: bool) -> Distribution:
        """
        The expected unnormalized posterior. The expected likelihood is

            E[N(y | f(u), C)] = N(y | m(u), C + diag(v(u))),

        where m and v are the GP mean and pointwise variance (with the nugget
        if `include_nugget`); outputs are independent.

        Notes:
            The Cholesky factor for C + k(u) can be updated more efficiently using
            rank one Cholesky updates, but for simplicity the full Cholesky is 
            recomputed for now.
        """
        gp = self.emulator
        log_prior = self.log_prior
        y = self.y
        noise_cov = self.noise_cov

        def logdensity(x):
            mean_x = gp.mean(x).T                                          # (n, p)
            var_x = gp.variance(x, include_nugget=include_nugget).T        # (n, p)
            log_prior_x = log_prior(x)
            C_x = noise_cov[None] + jax.vmap(jnp.diag)(var_x) # (n, p, p)
            L_x = jnp.linalg.cholesky(C_x, upper=False)
            return log_prior_x + _gaussian_log_density_tril(y, m=mean_x, L=L_x)

        return DistributionFromDensity(log_dens=logdensity,
                                       dim=gp.input_dim,
                                       support=self.support)

