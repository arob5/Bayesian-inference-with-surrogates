r"""
Trajectory models: representations of an emulator trajectory (sample path).

A trajectory model represents a sample path f of an emulator, exactly or
approximately. The path is queried at points x: each query returns f(x) and
the trajectory state after the query. The models differ in how the path is
represented:

- `FiniteRankTrajectory`: f = m + Phi z with a fixed feature map Phi and
  coefficients z ~ N(0, I). The state is z, and a query does not change it.
- `JITTrajectory`: an exact draw f ~ nu from the latent GP posterior,
  realized one query at a time. The state holds the values realized so far,
  and a query at a new point adds that point.
- `IndependentMarginals`: a fresh draw from the pointwise marginal at every
  query. This is not a sample path of any process; it is what the MCwM and
  pseudo-marginal heuristics do. There is no state.

Conventions shared by all models:

- One chain, one point. `evaluate` takes x of shape (d,) and returns f(x) of
  shape (q,). Batches of chains come from `jax.vmap` over states and keys.
- Models are plain Python objects holding the emulator and fixed settings.
  States are pytrees (`NamedTuple`s, or None for a stateless model), so the
  methods can be used under `jax.jit`, `jax.vmap` and `lax.scan` with the model
  closed over.
- Every query returns the state after the query with the value, `(state, f)`.
- Keys come first, and every method takes one, even when it does not use it.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol, TypeAlias

import jax.numpy as jnp
import jax.random as jr
from jax.scipy.linalg import solve_triangular

from uncprop.core.surrogate import GPJaxSurrogate
from uncprop.custom_types import Array, ArrayLike, PRNGKey

# The state of one trajectory: a pytree (a NamedTuple), or None for a stateless model.
TrajectoryState: TypeAlias = Any


class TrajectoryModel(Protocol):
    """A sample path f: R^d -> R^q of an emulator, represented by a state.

    `init` returns the state of a fresh path. `evaluate` queries the path at
    one input x and returns f(x) with the state after the query.
    """

    @property
    def output_dim(self) -> int:
        """The number of outputs q."""
        ...

    def init(self, key: PRNGKey) -> TrajectoryState:
        """The state of a fresh trajectory, with nothing realized yet."""
        ...

    def evaluate(self, key: PRNGKey, state: TrajectoryState,
                 x: ArrayLike) -> tuple[TrajectoryState, Array]:
        """f(x) for the trajectory in `state`, and the state after the query.

        Args:
            key: PRNG key.
            state: the trajectory's state.
            x: input, shape (d,).

        Returns:
            (state, f) with f of shape (q,).
        """
        ...


# -----------------------------------------------------------------------------
# Finite rank
# -----------------------------------------------------------------------------

class FiniteRankState(NamedTuple):
    """State of a `FiniteRankTrajectory`.

    Attributes:
        z: the coefficients of the trajectory, shape (q, B).
    """
    z: Array


class FiniteRankTrajectory:
    r"""
    Trajectories of a finite-rank Gaussian process, independent across outputs.

    For each output,

        f(x) = m(x) + Phi(x)^T z,        z ~ N(0, I_B),

    with a mean function m and a feature map Phi(x) in R^B. The state is z;
    evaluating f does not change it. In the paper m is the latent posterior
    mean and Phi comes from the predictive process.
    """

    def __init__(self,
                 mean_function: Callable[[Array], Array],
                 feature_map: Callable[[Array], Array],
                 output_dim: int,
                 rank: int):
        """
        Args:
            mean_function: maps x of shape (d,) to m(x) of shape (q,).
            feature_map: maps x of shape (d,) to Phi(x) of shape (q, B).
            output_dim: the number of outputs q.
            rank: the number of features B.
        """
        self._mean_function = mean_function
        self._feature_map = feature_map
        self._output_dim = output_dim
        self._rank = rank

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def rank(self) -> int:
        """The number of features B."""
        return self._rank

    def init(self, key: PRNGKey) -> FiniteRankState:
        """A fresh trajectory: z ~ N(0, I), shape (q, B)."""
        return FiniteRankState(z=jr.normal(key, (self._output_dim, self._rank)))

    def evaluate(self, key: PRNGKey, state: FiniteRankState,
                 x: ArrayLike) -> tuple[FiniteRankState, Array]:
        """f(x) = m(x) + Phi(x) z for each output. `key` is unused and the state is unchanged.

        Args:
            key: unused.
            state: the trajectory's state.
            x: input, shape (d,).

        Returns:
            (state, f) with f of shape (q,).
        """
        features = self._feature_map(x)                                   # (q, B)
        f = self._mean_function(x) + jnp.sum(features * state.z, axis=-1)
        return state, f

    def pcn_step(self, key: PRNGKey, state: FiniteRankState,
                 rho: float | Array) -> FiniteRankState:
        r"""Move to a new trajectory by a preconditioned Crank-Nicolson (pCN) step.

            z' = rho z + sqrt(1 - rho^2) xi,        xi ~ N(0, I).

        If z ~ N(0, I) then z' ~ N(0, I), and the pair (z, z') has the same law
        as (z', z). So the step leaves the law of the trajectory f = m + Phi z
        invariant and is reversible with respect to it. rho = 1 keeps the
        trajectory; rho = 0 draws a fresh one. There is no accept-reject step.

        Args:
            key: PRNG key for xi.
            state: the current trajectory.
            rho: correlation parameter in [0, 1]. A Python float outside this
                range raises ValueError; a traced value is not checked.

        Returns:
            The state of the new trajectory.
        """
        if isinstance(rho, (int, float)) and not 0.0 <= rho <= 1.0:
            raise ValueError(f'rho must be in [0, 1], got {rho}')
        noise = jr.normal(key, state.z.shape)
        return FiniteRankState(z=rho * state.z + jnp.sqrt(1.0 - rho**2) * noise)


# -----------------------------------------------------------------------------
# Just-in-time exact GP
# -----------------------------------------------------------------------------

class JITState(NamedTuple):
    r"""State of a `JITTrajectory`: the points at which the trajectory has been realized.

    Buffers have room for M points; the first `count` rows are used. A row is
    used when at least one output stored the point; `stored` records which.
    For an output that did not store row i, row i of its factor is the
    identity row and its entries in `whitened_values` are 0.

    Attributes:
        conditioning_inputs: the stored points u_1, ..., u_M, shape (M, d).
        lower_cholesky: L with L L^T = c(u, u) on the stored points, padded
            with identity rows, shape (q, M, M).
        whitened_values: beta = L^{-1} (f(u) - mu(u)), padded with zeros,
            shape (q, M).
        whitened_design_cross_covariance: A(u_i) = L_design^{-1} k(X, u_i) of
            the stored points, padded with zeros, shape (q, n, M).
        stored: whether output j stored row i, shape (q, M).
        count: the number of rows used.
        overflowed: whether a point that should have been stored was not,
            because all M rows were used.
    """
    conditioning_inputs: Array
    lower_cholesky: Array
    whitened_values: Array
    whitened_design_cross_covariance: Array
    stored: Array
    count: Array
    overflowed: Array


class JITTrajectory:
    r"""
    Exact trajectories f ~ nu of the latent GP posterior, realized one query at a time.

    Notation follows `GPJaxSurrogate`: mu and c are the latent posterior mean
    and covariance, k the prior kernel, and A(x) = L_design^{-1} k(X, x). Per
    output, after the trajectory has been realized at u_1, ..., u_m,

        L L^T = c(u, u),        beta = L^{-1} (f(u) - mu(u)).

    A query at a new input x computes

        c(u, x) = k(u, x) - A(u)^T A(x),
        v       = L^{-1} c(u, x),        s^2 = c(x, x) - |v|^2,

    and returns

        f(x) = mu(x) + v^T beta + s xi,        xi ~ N(0, 1),

    a draw from the latent conditional law of f(x) given f(u). The point is
    then stored: L gains the row [v^T, s] and beta the entry xi. Any sequence
    of queries therefore gives values with the joint law of f ~ nu at the
    queried points. A(u_i) is stored with each point, so a query whitens
    only x against the design.

    Skip rule: if s^2 <= eps k(x, x), the point is not stored for that output
    and the conditional mean mu(x) + v^T beta is returned. The value is then
    determined to within sqrt(eps) prior standard deviations. This is the only
    approximation. It keeps every diagonal entry of L above sqrt(eps k), so L
    stays well-conditioned when queried points cluster. With eps = 0 the
    computation is exact up to round-off.

    At most M points are stored. A query that should store a point when all M
    rows are used returns a correct conditional draw, stores nothing, and sets
    `overflowed`; later values are then no longer consistent with that draw.
    The caller chooses M and checks the flag after a run.

    The model is latent only: with a nugget, the stored values would not
    define a function.
    """

    def __init__(self,
                 gp: GPJaxSurrogate,
                 max_conditioning_points: int,
                 conditioning_threshold: float = 1e-8):
        """
        Args:
            gp: the emulator, defining nu = GP(mu, c).
            max_conditioning_points: M, the most points one trajectory can store.
            conditioning_threshold: eps in the skip rule. A point is stored for
                an output only if its conditional variance exceeds eps times its
                prior variance.
        """
        if max_conditioning_points < 1:
            raise ValueError('max_conditioning_points must be at least 1, '
                             f'got {max_conditioning_points}')
        if conditioning_threshold < 0:
            raise ValueError('conditioning_threshold must be nonnegative, '
                             f'got {conditioning_threshold}')
        self._gp = gp
        self._max_conditioning_points = max_conditioning_points
        self._conditioning_threshold = conditioning_threshold

    @property
    def output_dim(self) -> int:
        return self._gp.output_dim

    @property
    def max_conditioning_points(self) -> int:
        return self._max_conditioning_points

    @property
    def conditioning_threshold(self) -> float:
        return self._conditioning_threshold

    def init(self, key: PRNGKey) -> JITState:
        """An empty state: nothing realized yet. `key` is unused."""
        q, M = self._gp.output_dim, self._max_conditioning_points
        d, n = self._gp.input_dim, self._gp.design.n
        return JITState(
            conditioning_inputs=jnp.zeros((M, d)),
            lower_cholesky=jnp.broadcast_to(jnp.eye(M), (q, M, M)),
            whitened_values=jnp.zeros((q, M)),
            whitened_design_cross_covariance=jnp.zeros((q, n, M)),
            stored=jnp.zeros((q, M), dtype=bool),
            count=jnp.zeros((), dtype=jnp.int32),
            overflowed=jnp.zeros((), dtype=bool),
        )

    def evaluate(self, key: PRNGKey, state: JITState,
                 x: ArrayLike) -> tuple[JITState, Array]:
        """f(x) for the trajectory in `state`, and the state after the query.

        x is stored for each output that draws a new value, unless all M rows
        are used. See the class docstring for the computation, the skip rule
        and what happens when all M rows are used.

        Args:
            key: PRNG key for xi.
            state: the trajectory's state.
            x: input, shape (d,).

        Returns:
            (state, f) with f of shape (q,).
        """
        gp = self._gp
        x = jnp.asarray(x)
        design_Linv_kXx = gp.whitened_design_cross_covariance(x)[..., 0]          # (q, n)
        mean_x = gp.mean(x)[:, 0]                                                  # (q,)
        prior_variance_x = gp.prior_cross_covariance(x, x)[:, 0, 0]               # (q,)
        latent_variance_x = prior_variance_x - jnp.sum(jnp.square(design_Linv_kXx), axis=-1)

        # c(u, x), with rows an output did not store set to zero.
        prior_cross_cov = gp.prior_cross_covariance(state.conditioning_inputs, x)[..., 0]
        explained_cross_cov = jnp.einsum('qnm,qn->qm',
                                         state.whitened_design_cross_covariance, design_Linv_kXx)
        cross_cov = jnp.where(state.stored, prior_cross_cov - explained_cross_cov, 0.0)

        v = solve_triangular(state.lower_cholesky, cross_cov[..., None], lower=True)[..., 0]
        conditional_variance = latent_variance_x - jnp.sum(jnp.square(v), axis=-1)
        conditional_mean = mean_x + jnp.sum(v * state.whitened_values, axis=-1)

        draw = conditional_variance > self._conditioning_threshold * prior_variance_x
        conditional_sd = jnp.sqrt(jnp.maximum(conditional_variance, 0.0))
        xi = jr.normal(key, conditional_mean.shape)
        f = conditional_mean + jnp.where(draw, conditional_sd * xi, 0.0)

        has_room = state.count < self._max_conditioning_points
        store = draw & has_room                                                    # (q,)
        new_state = self._store(state, x, design_Linv_kXx, v, conditional_sd, xi, store)
        new_state = new_state._replace(overflowed=state.overflowed | jnp.any(draw & ~has_room))
        return new_state, f

    def _store(self, state: JITState, x: Array, design_Linv_kXx: Array, v: Array,
               conditional_sd: Array, xi: Array, store: Array) -> JITState:
        r"""Write x into row i = count for the outputs in `store`.

        For an output that stores x, row i of L becomes [v^T, s] (v is zero
        beyond the used rows) and beta_i = xi, since

            beta_i = (f(x) - mu(x) - v^T beta) / s = xi.

        Row i stays the identity row with beta_i = 0 for the other outputs. If no
        output stores x, the state is returned unchanged.
        """
        any_stored = jnp.any(store)
        row = jnp.minimum(state.count, self._max_conditioning_points - 1)
        unit_row = jnp.arange(self._max_conditioning_points) == row                # (M,)
        factor_row = jnp.where(store[:, None], v + conditional_sd[:, None] * unit_row, unit_row)

        def write(buffer, value, axis):
            """Set buffer[..., row, ...] (at `axis`) to value if any output stores x."""
            index = (slice(None),) * axis + (row,)
            return buffer.at[index].set(jnp.where(any_stored, value, buffer[index]))

        return state._replace(
            conditioning_inputs=write(state.conditioning_inputs, x, axis=0),
            lower_cholesky=write(state.lower_cholesky, factor_row, axis=1),
            whitened_values=write(state.whitened_values, jnp.where(store, xi, 0.0), axis=1),
            whitened_design_cross_covariance=write(state.whitened_design_cross_covariance,
                                                   design_Linv_kXx, axis=2),
            stored=write(state.stored, store, axis=1),
            count=state.count + any_stored.astype(state.count.dtype),
        )


# -----------------------------------------------------------------------------
# Independent marginals
# -----------------------------------------------------------------------------

class IndependentMarginals:
    r"""
    A fresh draw from the pointwise marginal at every query:

        f(x) = mu(x) + sqrt(v(x)) xi,        xi ~ N(0, 1),

    independent of every earlier query, where v is the latent variance or
    the variance with the nugget. This is not a trajectory of any process; it
    is what the MCwM and pseudo-marginal heuristics do. The model is stateless.
    """

    def __init__(self, gp: GPJaxSurrogate, *, include_nugget: bool):
        """
        Args:
            gp: the emulator.
            include_nugget: if True, v includes the nugget tau.
        """
        self._gp = gp
        self._include_nugget = include_nugget

    @property
    def output_dim(self) -> int:
        return self._gp.output_dim

    @property
    def include_nugget(self) -> bool:
        return self._include_nugget

    def init(self, key: PRNGKey) -> None:
        """No state. `key` is unused."""
        return None

    def evaluate(self, key: PRNGKey, state: None, x: ArrayLike) -> tuple[None, Array]:
        """A fresh draw mu(x) + sqrt(v(x)) xi for each output.

        Args:
            key: PRNG key for xi.
            state: None.
            x: input, shape (d,).

        Returns:
            (None, f) with f of shape (q,).
        """
        mean = self._gp.mean(x)[:, 0]
        variance = self._gp.variance(x, include_nugget=self._include_nugget)[:, 0]
        return None, mean + jnp.sqrt(variance) * jr.normal(key, mean.shape)
