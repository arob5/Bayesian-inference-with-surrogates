"""Gaussian process emulator with independent outputs, and noise-free conditioning sets."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve_triangular
from gpjax import Dataset
from gpjax.gps import ConjugatePosterior
from gpjax.likelihoods import Gaussian as GPJaxGaussianLikelihood
from numpyro.distributions import (
    MultivariateNormal,
)

from uncprop.utils.types import Array, ArrayLike
from uncprop.methods.emulator.gaussian_process.covariance_functions import BatchedStationaryKernel
from uncprop.methods.probability.distribution import GaussianFromNumpyro
from uncprop.methods.emulator.emulator import Surrogate


class GPConditioningSet(NamedTuple):
    r"""Noise-free values of the latent f at a set of points, for conditioning a `GPJaxSurrogate`.

    Built by `GPJaxSurrogate.empty_conditioning_set` and extended by
    `GPJaxSurrogate.condition_on`. A set is never modified in place.

    Notation follows `GPJaxSurrogate`: mu and c are the latent posterior mean
    and covariance given the design, and A(x) = L^{-1} k(X, x). Per output, with
    u the points the output is conditioned on,

        L_c L_c^T = c(u, u),        beta = L_c^{-1} (f(u) - mu(u)).

    Buffers have room for M points, and the first `count` rows are used. A row
    is used when at least one output is conditioned on it; `conditioned`
    records which. For an output not conditioned on row i, row i of its factor
    is the identity row and its entry of beta is 0, so the row has no effect.

    Attributes:
        inputs: the points u_1, ..., u_M, shape (M, d).
        lower_cholesky: L_c, padded with identity rows, shape (q, M, M).
        whitened_values: beta, padded with zeros, shape (q, M).
        whitened_design_cross_covariance: A(u_i) for each point, padded with
            zeros, shape (q, n, M).
        conditioned: whether output j is conditioned on row i, shape (q, M).
        count: the number of rows used.
    """
    inputs: Array
    lower_cholesky: Array
    whitened_values: Array
    whitened_design_cross_covariance: Array
    conditioned: Array
    count: Array

    @property
    def max_points(self) -> int:
        """M, the most points the set can hold."""
        return self.inputs.shape[-2]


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

    The GP can also be conditioned on noise-free values of the latent f, held
    in a `GPConditioningSet` (see `condition_on`). `mean` and `variance` take
    such a set as the keyword argument `given`.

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

    def mean(self, x: ArrayLike, *, given: GPConditioningSet | None = None) -> Array:
        r"""Posterior mean mu(x) = m(x) + A(x)^T alpha.

        With a conditioning set `given` (values f(u)), the mean of f(x) given
        the design and f(u):

            mu(x) + V(x)^T beta,        V(x) = L_c^{-1} c(u, x),

        with L_c and beta as in `GPConditioningSet`. The nugget does not affect
        the mean.

        Args:
            x: inputs, shape (m, d).
            given: optional conditioning set.

        Returns:
            Array of shape (q, m).
        """
        x = self._reshape_inputs(x)
        Linv_kXx = self._whitened_design_cross_covariance(x)
        mean = self._prior_mean(x) + jnp.einsum('qnm,qn->qm', Linv_kXx, self._alpha)
        if given is None:
            return mean
        Lcinv_cux = self.whitened_conditioning_cross_covariance(x, given=given)   # (q, M, m)
        return mean + jnp.einsum('qkm,qk->qm', Lcinv_cux, given.whitened_values)

    def variance(self, x: ArrayLike, *, include_nugget: bool,
                 given: GPConditioningSet | None = None) -> Array:
        r"""Pointwise posterior variance c(x_i, x_i) = k(x_i, x_i) - |A(x_i)|^2.

        With a conditioning set `given` (values f(u)), the variance of f(x_i)
        given the design and f(u):

            c(x_i, x_i) - |V(x_i)|^2,        V(x) = L_c^{-1} c(u, x),

        with L_c as in `GPConditioningSet`. Computed for each input separately,
        without forming an (m, m) matrix. Round-off can make the computed
        latent variance slightly negative; it is clipped at zero.

        Args:
            x: inputs, shape (m, d).
            include_nugget: if True, add the nugget tau to the variance.
            given: optional conditioning set.

        Returns:
            Array of shape (q, m).
        """
        x = self._reshape_inputs(x)
        Linv_kXx = self._whitened_design_cross_covariance(x)
        latent_variance = self.prior_variance(x) - jnp.sum(jnp.square(Linv_kXx), axis=1)
        if given is not None:
            Lcinv_cux = self.whitened_conditioning_cross_covariance(x, given=given)
            latent_variance = latent_variance - jnp.sum(jnp.square(Lcinv_cux), axis=1)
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
        x1 = self._reshape_inputs(x1)
        x2 = self._reshape_inputs(x2)
        Linv_kXx1 = self._whitened_design_cross_covariance(x1)
        Linv_kXx2 = self._whitened_design_cross_covariance(x2)
        return (self._prior_cross_covariance(x1, x2)
                - jnp.einsum('qnm,qnk->qmk', Linv_kXx1, Linv_kXx2))

    def prior_variance(self, x: ArrayLike) -> Array:
        """Prior variance k(x_i, x_i) at each input.

        Args:
            x: inputs, shape (m, d).

        Returns:
            Array of shape (q, m).
        """
        x = self._reshape_inputs(x)
        kernel = self._gp.prior.kernel
        return jax.vmap(lambda x_i: kernel(x_i, x_i), out_axes=1)(x)

    def whitened_conditioning_cross_covariance(self, x: ArrayLike, *,
                                               given: GPConditioningSet) -> Array:
        r"""V(x) = L_c^{-1} c(u, x): the latent cross-covariance between the points
        u of a conditioning set and x, whitened by the set's factor L_c.

        The conditional moments given the values in `given` are built from it:

            E[f(x) | f(u)]   = mu(x) + V(x)^T beta,
            Var[f(x) | f(u)] = c(x, x) - |V(x)|^2.

        c(u, x) = k(u, x) - A(u)^T A(x), with A(u) stored in `given`. Rows an
        output is not conditioned on are 0, so they have no effect. V(x)^T is
        also the feature map of the predictive process with nodes u.

        Args:
            x: inputs, shape (m, d).
            given: the conditioning set, with room for M points.

        Returns:
            Array of shape (q, M, m).
        """
        x = self._reshape_inputs(x)
        Linv_kXx = self._whitened_design_cross_covariance(x)                 # (q, n, m)
        cross_cov = (self._prior_cross_covariance(given.inputs, x)
                     - jnp.einsum('qnk,qnm->qkm', given.whitened_design_cross_covariance, Linv_kXx))
        cross_cov = jnp.where(given.conditioned[..., None], cross_cov, 0.0)
        return solve_triangular(given.lower_cholesky, cross_cov, lower=True)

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

    def empty_conditioning_set(self, max_points: int) -> GPConditioningSet:
        """A conditioning set with no points and room for `max_points`.

        Args:
            max_points: M, the most points the set can hold.

        Returns:
            A `GPConditioningSet` with count 0.
        """
        if max_points < 1:
            raise ValueError(f'max_points must be at least 1, got {max_points}')
        q, n, d = self.output_dim, self._design.n, self.input_dim
        dtype = self._lower_cholesky.dtype
        return GPConditioningSet(
            inputs=jnp.zeros((max_points, d), dtype=dtype),
            lower_cholesky=jnp.broadcast_to(jnp.eye(max_points, dtype=dtype),
                                            (q, max_points, max_points)),
            whitened_values=jnp.zeros((q, max_points), dtype=dtype),
            whitened_design_cross_covariance=jnp.zeros((q, n, max_points), dtype=dtype),
            conditioned=jnp.zeros((q, max_points), dtype=bool),
            count=jnp.zeros((), dtype=jnp.int32),
        )

    def condition_on(self,
                     given: GPConditioningSet,
                     x: ArrayLike,
                     fx: ArrayLike,
                     *,
                     outputs_to_condition: ArrayLike | None = None) -> GPConditioningSet:
        r"""Add the noise-free value f(x) = fx to a conditioning set.

        Returns a new set; `given` is not modified. Per output conditioned on x,
        with v = L_c^{-1} c(u, x) and s^2 = c(x, x) - |v|^2 the conditional
        variance of f(x) given `given`, the factor and the whitened values grow
        by

            L_c  <-  [[L_c, 0], [v^T, s]],
            beta <-  [beta; (fx - mu(x) - v^T beta) / s].

        Each output in `outputs_to_condition` must have s^2 > 0 at x; a value
        that `given` already determines cannot be added. The other outputs
        ignore x. If no output is conditioned, or the set is full, `given` is
        returned unchanged.

        Example:

            given = gp.empty_conditioning_set(max_points=50)   # no points yet
            gp.mean(x, given=given)                            # equals gp.mean(x)
            given = gp.condition_on(given, u1, fu1)            # a new set containing u1
            gp.mean(x, given=given)                            # now conditioned on f(u1)

        Args:
            given: the set to extend.
            x: the input, shape (d,).
            fx: the latent value f(x), shape (q,).
            outputs_to_condition: boolean, shape (q,): which outputs are
                conditioned on f(x). Default: all outputs.

        Returns:
            The extended `GPConditioningSet`.
        """
        q, max_points = self.output_dim, given.max_points
        x = jnp.asarray(x).reshape(1, self.input_dim)                        # one point
        fx = jnp.asarray(fx).reshape(q)
        if outputs_to_condition is None:
            outputs_to_condition = jnp.ones(q, dtype=bool)
        outputs_to_condition = jnp.asarray(outputs_to_condition, dtype=bool).reshape(q)

        Linv_kXx = self._whitened_design_cross_covariance(x)[..., 0]        # (q, n)
        Lcinv_cux = self.whitened_conditioning_cross_covariance(x, given=given)[..., 0]  # (q, M)
        conditional_mean = self.mean(x, given=given)[:, 0]
        conditional_variance = self.variance(x, include_nugget=False, given=given)[:, 0]
        conditional_sd = jnp.sqrt(conditional_variance)
        safe_sd = jnp.where(outputs_to_condition, conditional_sd, 1.0)
        new_whitened_value = jnp.where(outputs_to_condition,
                                       (fx - conditional_mean) / safe_sd, 0.0)

        # Row `count` is unused, so Lcinv_cux is zero there and beyond.
        row = jnp.minimum(given.count, max_points - 1)
        unit_row = jnp.arange(max_points) == row                                 # (M,)
        factor_row = jnp.where(outputs_to_condition[:, None],
                               Lcinv_cux + conditional_sd[:, None] * unit_row, unit_row)
        add = jnp.any(outputs_to_condition) & (given.count < max_points)

        def write(buffer, value, axis):
            """buffer with its slice `row` along `axis` set to value, if the point is added."""
            index = (slice(None),) * axis + (row,)
            return buffer.at[index].set(jnp.where(add, value, buffer[index]))

        return GPConditioningSet(
            inputs=write(given.inputs, x[0], axis=0),
            lower_cholesky=write(given.lower_cholesky, factor_row, axis=1),
            whitened_values=write(given.whitened_values, new_whitened_value, axis=1),
            whitened_design_cross_covariance=write(given.whitened_design_cross_covariance,
                                                   Linv_kXx, axis=2),
            conditioned=write(given.conditioned, outputs_to_condition, axis=1),
            count=given.count + add.astype(given.count.dtype),
        )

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

    def _prior_cross_covariance(self, x1: Array, x2: Array) -> Array:
        """Prior kernel k(x1, x2), shape (q, m1, m2)."""
        return self._gp.prior.kernel.cross_covariance(x1, x2)

    def _whitened_design_cross_covariance(self, x: Array) -> Array:
        r"""A(x) = L^{-1} k(X, x), shape (q, n, m), shared by the predictive members."""
        return solve_triangular(self._lower_cholesky,
                                self._prior_cross_covariance(self._design.X, x), lower=True)

    def _factor_design(self) -> tuple[Array, Array]:
        r"""Factor the design covariance.

        Returns L (q, n, n) and alpha (q, n) with

            L L^T = k(X, X) + tau I,    alpha = L^{-1} (Y - m(X)).
        """
        X = self._design.X
        design_cov = self._prior_cross_covariance(X, X) + self._nugget[:, None, None] * jnp.eye(X.shape[0])
        lower_cholesky = jnp.linalg.cholesky(design_cov)
        residual = self._design.y.T - self._prior_mean(X)                    # (q, n)
        alpha = solve_triangular(lower_cholesky, residual[..., None], lower=True)[..., 0]
        return lower_cholesky, alpha
