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
from uncprop.methods.emulator.emulator import PredDist, Surrogate
from uncprop.methods.emulator.gaussian_process.gp import GPJaxSurrogate


class SurrogateDistribution(ABC):
    """
    This class represents a random probability distribution, where the
    randomness stems from a Surrogate. A typical example is a
    surrogate-based approximation to an underlying forward model or 
    the log-density, which induces a random distribution.

    More formally, this class represents the random distribution:
        pi(u; f) = p(u; f) / Z(f), Z(f) = int_u p(u; f) du
    where f is a (random) surrogate. Therefore, the p(u; f), Z(f),
    and pi(u; f) represent the random unnormalized density, random
    normalizing constant, and random normalized density, respectively.
    """

    @property
    @abstractmethod
    def surrogate(self) -> Surrogate:
        pass

    @property
    @abstractmethod
    def dim(self) -> int:
        pass

    @property
    @abstractmethod
    def support(self) -> tuple[ArrayLike, ArrayLike]:
        pass

    def log_density_from_pred(self, pred: PredDist) -> PredDist:
        """
        The log density parameterized as a function of the surrogate
        predictive distribution. `pred` represents surrogate predictions
        at a set of points. This function returns a Distribution representing
        the pushforward of the surrogate predictions through the log density
        map.
        """
        raise NotImplementedError

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """Push concrete surrogate output samples through the log-density map.

        Array-based analog of ``log_density_from_pred``: where
        ``log_density_from_pred`` operates on a predictive distribution,
        this method operates on concrete samples of that distribution.
        Converts surrogate-output samples at a set of input points into
        concrete log-density values.

        Subclasses must override.

        Parameters
        ----------
        pred_samples : Array
            Samples from ``sample_surrogate_pred(key, input, n)``.
            Shape depends on the surrogate type (single- vs. multi-output).
        input : ArrayLike, shape (K, d)
            The input points that ``pred_samples`` correspond to.

        Returns
        -------
        log_density_samples : Array, shape (n, K)
            Entry [s, i] is the log unnormalized posterior density at
            ``input[i]`` for the s-th sample.
        """
        raise NotImplementedError
    
    def log_density(self, input: ArrayLike, *, include_nugget: bool) -> PredDist:
        """
        Same return type as `log_density_from_pred` but first computes
        the surrogate predictions at a set of inputs. Then pushes the
        distribution through the log density map. `include_nugget` is
        passed to the surrogate's `predict`.
        """
        pred = self.surrogate.predict(input, include_nugget=include_nugget)
        return self.log_density_from_pred(pred)

    def sample_surrogate_pred(self, key: PRNGKey, input: ArrayLike, n: int = 1, *,
                              include_nugget: bool) -> Array:
        """
        Sample the surrogate predictive distribution jointly at a set of inputs.
        `include_nugget` is passed to the surrogate's `predict`.

        Returns an array of shape (n, q, K) for K inputs.
        """
        return self.surrogate.predict(input, include_nugget=include_nugget).sample(key, n=n)

    def sample_trajectory(self, key: PRNGKey, **kwargs) -> Distribution:
        """ Returns a Distribution representing a trajectory of the random distribution 
        
        Since a SurrogateDistribution is a random distribution, a trajectory of a 
        SurrogateDistribution is a deterministic Distribution. Subclasses will often 
        implement this by sampling a log density trajectory and then returning a 
        DistributionFromDensity. However, there may be other cases.
        """
        raise NotImplementedError('sample_trajectory() not implemented by SurrogateDistribution object.')

    def expected_surrogate_approx(self, *, include_nugget: bool) -> Distribution:
        """ aka 'plug-in mean' """
        raise NotImplementedError

    def expected_log_density_approx(self, *, include_nugget: bool) -> Distribution:
        raise NotImplementedError

    def expected_density_approx(self, *, include_nugget: bool) -> Distribution:
        """ aka 'expected unnormalized posterior' """
        raise NotImplementedError


# -----------------------------------------------------------------------------
# Log-Density Surrogates
# -----------------------------------------------------------------------------

class LogDensGPSurrogate(SurrogateDistribution):
    """
    A SurrogateDistribution defined by a Gaussian log-density surrogate.
    Concretely, the random distribution is:
        pi(u; f) = exp{f(u)} / Z(f), Z(f) = int_u exp{f(u)} du, where f(u) ~ N(m(u), C(u))

    That is, f is a Gaussian process.
    """

    def __init__(self, 
                 log_dens: GPJaxSurrogate, 
                 support: tuple[ArrayLike, ArrayLike] | None = None):
        if not isinstance(log_dens, GPJaxSurrogate):
            raise ValueError(f'LogDensGPSurrogate requires `log_dens` to be a GPJaxSurrogate, got {type(log_dens)}')
        if log_dens.output_dim != 1:
            raise ValueError(f'The log-density GP must have one output, got {log_dens.output_dim}')

        if support is None:
            support = (-jnp.inf, jnp.inf)

        self._surrogate = log_dens
        self._support = support

    @property
    def surrogate(self):
        return self._surrogate
    
    @property
    def dim(self):
        return self.surrogate.input_dim
    
    @property
    def support(self):
        return self._support
    
    def log_density_from_pred(self, pred: PredDist):
        """ Surrogate predictions are log-density predictions """
        return pred

    def sample_surrogate_pred(self, key: PRNGKey, input: ArrayLike, n: int = 1, *,
                              include_nugget: bool) -> Array:
        """
        Sample the log-density surrogate jointly at K inputs. The GP has a
        single output, so the output axis is removed: returns shape (n, K).
        """
        samples = super().sample_surrogate_pred(key, input, n, include_nugget=include_nugget)
        return samples[:, 0, :]

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """For a log-density GP surrogate, samples ARE log-density values."""
        return pred_samples

    def expected_surrogate_approx(self, *, include_nugget: bool) -> DistributionFromDensity:
        """
        Plug-in surrogate mean as log-density approximation: log density mu(x).

        The GP mean does not depend on the nugget, so `include_nugget` does not
        change the result. It is required so that all SurrogateDistribution
        classes share this signature.
        """

        gp = self.surrogate
        surrogate_mean = lambda x: gp.mean(x)[0]

        return DistributionFromDensity(log_dens=surrogate_mean,
                                       dim=gp.input_dim)

    def expected_log_density_approx(self, *, include_nugget: bool) -> DistributionFromDensity:
        """ Surrogate is the log-density, so equivalent to expected_surrogate_approx. """
        return self.expected_surrogate_approx(include_nugget=include_nugget)

    def expected_density_approx(self, *, include_nugget: bool) -> Distribution:
        """
        Density surrogate exp{f(u)} is log-normal, so its expectation is the
        log-normal mean: log density mu(x) + v(x) / 2, where v is the GP variance
        (with the nugget if `include_nugget`).
        """
        gp = self.surrogate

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

    The GP f(u) is still considered the "surrogate" here (`self.surrogate`); the clipping
    transformation is simply applied post-hoc to any predictive quantities.
    """

    def __init__(self, 
                 log_dens: GPJaxSurrogate,
                 log_dens_upper_bound: Callable[[ArrayLike], Array],
                 support: tuple[ArrayLike, ArrayLike] | None = None):
        if not isinstance(log_dens, GPJaxSurrogate):
            raise ValueError(f'LogDensGPSurrogate requires `log_dens` to be a GPJaxSurrogate, got {type(log_dens)}')
        if log_dens.output_dim != 1:
            raise ValueError(f'The log-density GP must have one output, got {log_dens.output_dim}')

        if support is None:
            support = (-jnp.inf, jnp.inf)

        self._surrogate = log_dens
        self._log_dens_upper_bound = log_dens_upper_bound
        self._support = support

    @property
    def surrogate(self):
        return self._surrogate
    
    @property
    def dim(self):
        return self.surrogate.input_dim
    
    @property
    def support(self):
        return self._support
    
    def sample_surrogate_pred(self, key: PRNGKey, input: ArrayLike, n: int = 1, *,
                              include_nugget: bool) -> Array:
        """
        Sample the GP jointly at K inputs and clip the samples at the upper
        bound. The GP has a single output, so the output axis is removed:
        returns shape (n, K).
        """
        gaussian_samp = super().sample_surrogate_pred(key, input, n, include_nugget=include_nugget)[:, 0, :]
        upper_bound = self._log_dens_upper_bound(input).ravel()
        return jnp.clip(gaussian_samp, max=upper_bound)
    
    def log_density_from_pred(self, pred: PredDist):
        return pred

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """Apply the clip to convert GP samples into clipped log-density samples.

        This is idempotent if ``pred_samples`` came from
        ``self.sample_surrogate_pred`` (which already applies the clip).
        But it also correctly handles samples of shape (n, K) drawn from the
        raw GP.
        """
        upper_bound = self._log_dens_upper_bound(input).ravel()
        return jnp.clip(pred_samples, max=upper_bound)

    def expected_surrogate_approx(self, *, include_nugget: bool) -> DistributionFromDensity:
        """
        Plug-in mean of the clipped surrogate as log-density approximation:
        log density E[min{f(x), b(x)}] for f(x) ~ N(mu(x), v(x)), where v is the
        GP variance (with the nugget if `include_nugget`).
        """
        log_dens_upper_bound = self._log_dens_upper_bound
        gp = self.surrogate

        def surrogate_mean(x):
            gaussian_mean = gp.mean(x)[0]
            gaussian_var = gp.variance(x, include_nugget=include_nugget)[0]
            upper_bound = log_dens_upper_bound(x)
            return clipped_gaussian_mean(gaussian_mean, gaussian_var, upper_bound)

        return DistributionFromDensity(log_dens=surrogate_mean,
                                       dim=gp.input_dim)

    def expected_log_density_approx(self, *, include_nugget: bool) -> DistributionFromDensity:
        """ Surrogate is the log-density, so equivalent to expected_surrogate_approx. """
        return self.expected_surrogate_approx(include_nugget=include_nugget)

    def expected_density_approx(self, *, include_nugget: bool) -> Distribution:
        """
        Expected clipped density: log density log E[exp(min{f(x), b(x)})] for
        f(x) ~ N(mu(x), v(x)), where v is the GP variance (with the nugget if
        `include_nugget`).
        """
        log_dens_upper_bound = self._log_dens_upper_bound
        gp = self.surrogate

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
                 gp: GPJaxSurrogate,
                 log_prior: Callable,
                 y: Array,
                 noise_cov_tril: Array,
                 support: tuple[ArrayLike, ArrayLike] | None = None):
        
        if support is None:
            support = (-jnp.inf, jnp.inf)

        self._support = support
        self._surrogate = gp
        self.log_prior = log_prior
        self.y = y
        self.noise_cov_tril = noise_cov_tril

    @property
    def surrogate(self) -> Surrogate:
        return self._surrogate

    @property
    def dim(self) -> int:
        return self.surrogate.input_dim

    @property
    def support(self) -> tuple[ArrayLike, ArrayLike]:
        return self._support
    
    @property
    def noise_cov(self):
        return self.noise_cov_tril @ self.noise_cov_tril.T

    def log_density_from_samples(self, pred_samples: Array,
                                 input: ArrayLike) -> Array:
        """Push concrete surrogate (forward-model) samples through the
        unnormalized log-density map.

        For this surrogate, the log-density at input u is
            log pi(u; f) = log pi_0(u) + log N(y | f(u), C),
        so ``pred_samples`` (which are samples of f at the input points)
        can be fed directly into the Gaussian log-likelihood.

        Parameters
        ----------
        pred_samples : Array
            Samples of the surrogate predictive at ``input`` with shape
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

    def expected_surrogate_approx(self, *, include_nugget: bool) -> Distribution:
        """
        Plug-in mean approximation: log density log pi_0(x) + log N(y | mu(x), C).

        The GP mean does not depend on the nugget, so `include_nugget` does not
        change the result. It is required so that all SurrogateDistribution
        classes share this signature.
        """
        gp = self.surrogate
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
    
    
    def expected_density_approx(self, *, include_nugget: bool) -> Distribution:
        """
        The expected likelihood is:

            E[N(y | f(u), C)] = N(y | m(u), C + diag(v(u))),

        where m and v are the GP mean and pointwise variance (with the nugget
        if `include_nugget`); outputs are independent.

        Notes:
            The Cholesky factor for C + k(u) can be updated more efficiently using
            rank one Cholesky updates, but for simplicity the full Cholesky is 
            recomputed for now.
        """
        gp = self.surrogate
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


# -----------------------------------------------------------------------------
# gpjax wrapper used for all GP surrogates
# -----------------------------------------------------------------------------
