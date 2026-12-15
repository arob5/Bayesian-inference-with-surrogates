from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeAlias
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve_triangular

from gpjax import Dataset
from gpjax.gps import ConjugatePosterior
from gpjax.likelihoods import Gaussian as GPJaxGaussianLikelihood
from numpyro.distributions import (
    MultivariateNormal,
)

from uncprop.custom_types import Array, PRNGKey, ArrayLike
from uncprop.utils.gpjax_multioutput import BatchedStationaryKernel
from uncprop.core.distribution import (
    Distribution, 
    DistributionFromDensity, 
    GaussianFromNumpyro,
)

from uncprop.utils.distribution import (
    clipped_gaussian_mean,
    log_clipped_lognormal_mean,
    _gaussian_log_density_tril
)

# predictive distribution of a surrogate at set of inputs
PredDist: TypeAlias = Distribution


def construct_design(key: PRNGKey,
                     n_design: int, 
                     prior_sampler: Callable[[PRNGKey, int], ArrayLike], 
                     f: Callable) -> Dataset:
    """ Construct design (training) data for training a surrogate

    Sample design input, then evaluate target function f to
    construct design outputs. Return design as gpjax Dataset object.
    The target function should return with a (n,) or (n, q) array 
    when evaluated at a batch of n points.
    """
    x_design = prior_sampler(key, n_design)

    x_design = jnp.asarray(x_design)
    y_design = jnp.asarray(f(x_design))

    if y_design.ndim < 2:
        y_design = y_design.reshape(-1, 1)

    return Dataset(X=x_design, y=y_design)


class Surrogate(ABC):
    """
    A surrogate model for a function f: R^d -> R^q, represented by its
    predictive distribution. For a set of m inputs x, `predict(x)` returns a
    Distribution over the values of f at those inputs.
    """

    @abstractmethod
    def predict(self, x: ArrayLike, **kwargs) -> PredDist:
        """Return the predictive distribution of f at the inputs x."""
        pass

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Dimension d of the input space."""
        pass

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Number q of outputs."""
        pass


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
    
    def expected_normalized_density_approx(self, *args, **method_kwargs) -> Distribution:
        """ aka 'expected posterior' """
        raise NotImplementedError
    
    def _expected_normalized_imputation(self, 
                                        n_trajectory: int = 100, 
                                        n_samp_per_trajectory: int = 1):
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


class GPJaxSurrogate(Surrogate):
    r"""
    A Gaussian process surrogate for a function f: R^d -> R^q, wrapping a fitted
    gpjax conjugate posterior. The q outputs are independent GPs, each with its
    own hyperparameters.

    Notation (per output; the output index is dropped). The design has n inputs
    X with outputs Y. The GP prior has mean function m and kernel k. The
    *nugget* is

        tau = sigma_obs^2 + jitter,

    the fitted observation-noise variance plus a jitter (the constructor's
    `jitter` plus the jitter of the gpjax posterior). The constructor computes
    the lower Cholesky factor L and the whitened residuals alpha:

        L L^T = k(X, X) + tau I,        alpha = L^{-1} (Y - m(X)).

    For inputs x (m points) let A(x) = L^{-1} k(X, x), an (n, m) matrix. The
    posterior of the latent function f has mean and covariance

        mu(x)    = m(x) + A(x)^T alpha,
        c(x, x') = k(x, x') - A(x)^T A(x').

    The predictive distribution of a noisy observation of f at x has covariance
    c(x, x) + tau I. Members whose result depends on this choice take the
    keyword-only argument `include_nugget`, which has no default.

    Shapes: inputs x have shape (m, d); an input of shape (d,) is treated as a
    single point. Every returned array has a leading output axis of length q,
    also when q = 1.

    The kernel must be a `BatchedStationaryKernel`, so that kernel
    hyperparameters batch correctly over the q outputs.
    """

    def __init__(self,
                 gp: ConjugatePosterior,
                 design: Dataset,
                 jitter: float = 0.0):
        """
        Args:
            gp: fitted gpjax conjugate posterior with a `BatchedStationaryKernel`
                and a Gaussian likelihood.
            design: the conditioning data, X of shape (n, d) and y of shape (n, q).
            jitter: added to the nugget, on top of the jitter of `gp`.
        """
        if not isinstance(gp, ConjugatePosterior):
            raise TypeError(f'gp must be a gpjax ConjugatePosterior, got {type(gp)}')
        if not isinstance(design, Dataset):
            raise TypeError(f'design must be a gpjax Dataset, got {type(design)}')
        if not isinstance(gp.likelihood, GPJaxGaussianLikelihood):
            raise TypeError('gp must have a Gaussian likelihood')
        if not isinstance(gp.prior.kernel, BatchedStationaryKernel):
            raise TypeError('gp must have a BatchedStationaryKernel kernel')

        q = design.y.shape[1]
        obs_variance = jnp.square(gp.likelihood.obs_stddev.get_value()).reshape(q)
        nugget = obs_variance + jitter + gp.jitter

        self._gp = gp
        self._design = design
        self._nugget = nugget
        self._lower_cholesky, self._alpha = self._factor_design()

    @classmethod
    def _from_lower_cholesky_factor(cls,
                                    gp: ConjugatePosterior,
                                    design: Dataset,
                                    lower_cholesky: Array,
                                    alpha: Array,
                                    nugget: Array) -> GPJaxSurrogate:
        """Build an instance from an existing factorization, without refactoring.

        `lower_cholesky` (q, n, n) and `alpha` (q, n) must be L and alpha for
        `design` and `nugget`, as defined in the class docstring.
        """
        surrogate = cls.__new__(cls)
        surrogate._gp = gp
        surrogate._design = design
        surrogate._nugget = nugget
        surrogate._lower_cholesky = lower_cholesky
        surrogate._alpha = alpha
        return surrogate

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def gp(self) -> ConjugatePosterior:
        """The wrapped gpjax posterior (prior mean, kernel and hyperparameters)."""
        return self._gp

    @property
    def design(self) -> Dataset:
        """The conditioning data: X of shape (n, d), y of shape (n, q)."""
        return self._design

    @property
    def input_dim(self) -> int:
        return self._design.in_dim

    @property
    def output_dim(self) -> int:
        return self._design.y.shape[1]

    @property
    def nugget(self) -> Array:
        """The nugget tau = sigma_obs^2 + jitter of each output, shape (q,).

        The jitter is the constructor's `jitter` plus the jitter of `gp`.
        """
        return self._nugget

    # -------------------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------------------

    def mean(self, x: ArrayLike) -> Array:
        r"""Posterior mean mu(x) = m(x) + A(x)^T alpha.

        The nugget does not affect the mean.

        Args:
            x: inputs, shape (m, d).

        Returns:
            Array of shape (q, m).
        """
        x = self._reshape_inputs(x)
        whitened = self.whitened_design_cross_covariance(x)
        return self._prior_mean(x) + jnp.einsum('qnm,qn->qm', whitened, self._alpha)

    def variance(self, x: ArrayLike, *, include_nugget: bool) -> Array:
        r"""Pointwise posterior variance c(x_i, x_i) = k(x_i, x_i) - |A(x_i)|^2.

        Computed for each input separately, without forming an (m, m) matrix.
        Round-off can make the computed latent variance slightly negative; it
        is clipped at zero.

        Args:
            x: inputs, shape (m, d).
            include_nugget: if True, add the nugget tau to the variance.

        Returns:
            Array of shape (q, m).
        """
        x = self._reshape_inputs(x)
        whitened = self.whitened_design_cross_covariance(x)
        latent_variance = self._prior_variance(x) - jnp.sum(jnp.square(whitened), axis=1)
        latent_variance = jnp.maximum(latent_variance, 0.0)
        if include_nugget:
            return latent_variance + self._nugget[:, None]
        return latent_variance

    def covariance(self, x: ArrayLike, *, include_nugget: bool) -> Array:
        r"""Joint posterior covariance c(x, x) = k(x, x) - A(x)^T A(x).

        The matrix is returned as computed. It is positive semidefinite up to
        round-off; callers that factor it should add their own jitter.

        Args:
            x: inputs, shape (m, d).
            include_nugget: if True, add tau I.

        Returns:
            Array of shape (q, m, m).
        """
        x = self._reshape_inputs(x)
        cov = self.cross_covariance(x, x)
        if include_nugget:
            cov = cov + self._nugget[:, None, None] * jnp.eye(x.shape[0])
        return cov

    def cross_covariance(self, x1: ArrayLike, x2: ArrayLike) -> Array:
        r"""Latent posterior cross-covariance c(x1, x2) = k(x1, x2) - A(x1)^T A(x2).

        The nugget is independent noise at each evaluation, so it does not
        enter the covariance between values at two sets of inputs. In
        particular `cross_covariance(x, x)` equals
        `covariance(x, include_nugget=False)`.

        Args:
            x1: inputs, shape (m1, d).
            x2: inputs, shape (m2, d).

        Returns:
            Array of shape (q, m1, m2).
        """
        whitened_1 = self.whitened_design_cross_covariance(x1)
        whitened_2 = self.whitened_design_cross_covariance(x2)
        return (self.prior_cross_covariance(x1, x2)
                - jnp.einsum('qnm,qnk->qmk', whitened_1, whitened_2))

    def prior_cross_covariance(self, x1: ArrayLike, x2: ArrayLike) -> Array:
        r"""Prior kernel k(x1, x2) of each output.

        Args:
            x1: inputs, shape (m1, d).
            x2: inputs, shape (m2, d).

        Returns:
            Array of shape (q, m1, m2).
        """
        x1 = self._reshape_inputs(x1)
        x2 = self._reshape_inputs(x2)
        return self._gp.prior.kernel.cross_covariance(x1, x2)

    def whitened_design_cross_covariance(self, x: ArrayLike) -> Array:
        r"""A(x) = L^{-1} k(X, x), the prior cross-covariance between the design
        inputs X and x, whitened by the design factor L.

        The posterior quantities are built from it:

            mu(x)    = m(x) + A(x)^T alpha,
            c(x, x') = k(x, x') - A(x)^T A(x').

        A caller that needs c(u, x) for fixed inputs u and many x can compute
        A(u) once and form c(u, x) from A(u), A(x) and `prior_cross_covariance`.

        Args:
            x: inputs, shape (m, d).

        Returns:
            Array of shape (q, n, m).
        """
        x = self._reshape_inputs(x)
        design_cross_cov = self.prior_cross_covariance(self._design.X, x)
        return solve_triangular(self._lower_cholesky, design_cross_cov, lower=True)

    def predict(self, x: ArrayLike, *, include_nugget: bool) -> GaussianFromNumpyro:
        r"""Joint predictive distribution N(mu(x), c(x, x) [+ tau I]).

        Building the distribution factors the (m, m) covariance. For the latent
        GP at many or closely spaced inputs this factorization can fail; in
        that case use `covariance` and a jittered factorization instead.

        Args:
            x: inputs, shape (m, d).
            include_nugget: if True, add tau I to the covariance.

        Returns:
            GaussianFromNumpyro with batch shape (q,) and event shape (m,).
        """
        return GaussianFromNumpyro(
            MultivariateNormal(self.mean(x), self.covariance(x, include_nugget=include_nugget))
        )

    # -------------------------------------------------------------------------
    # Conditioning
    # -------------------------------------------------------------------------

    def condition(self, x: ArrayLike, y: ArrayLike) -> GPJaxSurrogate:
        r"""Condition on k further observations (x, y), with noise variance tau.

        The new observations are treated like the design: noisy observations of
        f with variance tau. The Cholesky factor is extended by one block,

            L_new = [[L, 0], [A(x)^T, L_S]],    L_S L_S^T = c(x, x) + tau I,

            alpha_new = [alpha; L_S^{-1} (y - mu(x))],

        which equals the factorization of the augmented design. `self` is not
        modified.

        Args:
            x: new inputs, shape (k, d).
            y: new outputs, shape (k, q).

        Returns:
            A new GPJaxSurrogate whose design is the old design followed by (x, y).
        """
        x = self._reshape_inputs(x)
        y = jnp.asarray(y).reshape(-1, self.output_dim)
        n, k = self._design.n, x.shape[0]

        whitened = self.whitened_design_cross_covariance(x)               # (q, n, k)
        schur = self.covariance(x, include_nugget=True)                   # (q, k, k)
        schur_lower_cholesky = jnp.linalg.cholesky(schur)
        residual = y.T - self.mean(x)                                     # (q, k)
        alpha_new = solve_triangular(schur_lower_cholesky, residual[..., None], lower=True)[..., 0]

        q = self.output_dim
        lower_cholesky = jnp.zeros((q, n + k, n + k))
        lower_cholesky = lower_cholesky.at[:, :n, :n].set(self._lower_cholesky)
        lower_cholesky = lower_cholesky.at[:, n:, :n].set(jnp.swapaxes(whitened, 1, 2))
        lower_cholesky = lower_cholesky.at[:, n:, n:].set(schur_lower_cholesky)
        alpha = jnp.concatenate([self._alpha, alpha_new], axis=1)

        design = self._design + Dataset(X=x, y=y)
        return self._from_lower_cholesky_factor(self._gp, design, lower_cholesky, alpha, self._nugget)

    def representer_weights(self, residuals: ArrayLike) -> Array:
        r"""Solve (k(X, X) + tau I) w = r for residuals r at the design inputs.

        This is the solve used in pathwise (Matheron) conditioning, where a
        prior draw g is updated by k(x, X) w with r = Y - g(X) - epsilon.
        It uses the same Cholesky factor as the other members:
        w = L^{-T} L^{-1} r.

        Args:
            residuals: shape (..., q, n); leading axes are batch axes.

        Returns:
            Array of the same shape as `residuals`.
        """
        residuals = jnp.asarray(residuals)
        batch_shape = residuals.shape[:-2]
        q, n = residuals.shape[-2:]
        columns = jnp.moveaxis(residuals.reshape(-1, q, n), 0, -1)      # (q, n, b)
        weights = cho_solve((self._lower_cholesky, True), columns)
        return jnp.moveaxis(weights, -1, 0).reshape(*batch_shape, q, n)

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _reshape_inputs(self, x: ArrayLike) -> Array:
        """Return x with shape (m, d); an input of shape (d,) becomes (1, d)."""
        return jnp.asarray(x).reshape(-1, self.input_dim)

    def _prior_mean(self, x: Array) -> Array:
        """Prior mean m(x), shape (q, m). (gpjax mean functions return (m, q).)"""
        return jnp.moveaxis(self._gp.prior.mean_function(x), -1, 0)

    def _prior_variance(self, x: Array) -> Array:
        """Prior variance k(x_i, x_i) at each input, shape (q, m)."""
        kernel = self._gp.prior.kernel
        return jax.vmap(lambda x_i: kernel(x_i, x_i), out_axes=1)(x)

    def _factor_design(self) -> tuple[Array, Array]:
        r"""Factor the design covariance.

        Returns L (q, n, n) and alpha (q, n) with

            L L^T = k(X, X) + tau I,    alpha = L^{-1} (Y - m(X)).
        """
        X = self._design.X
        design_cov = self.prior_cross_covariance(X, X) + self._nugget[:, None, None] * jnp.eye(X.shape[0])
        lower_cholesky = jnp.linalg.cholesky(design_cov)
        residual = self._design.y.T - self._prior_mean(X)                    # (q, n)
        alpha = solve_triangular(lower_cholesky, residual[..., None], lower=True)[..., 0]
        return lower_cholesky, alpha
