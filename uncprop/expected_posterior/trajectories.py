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

from uncprop.core.surrogate import GPConditioningSet, GPJaxSurrogate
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
    evaluating f does not change it.
    """

    def __init__(self,
                 mean_function: Callable[[Array], Array],
                 feature_map: Callable[[Array], Array],
                 output_dim: int,
                 num_features: int):
        """
        Args:
            mean_function: maps x of shape (d,) to m(x) of shape (q,).
            feature_map: maps x of shape (d,) to Phi(x) of shape (q, B).
            output_dim: the number of outputs q.
            num_features: the number of features B.
        """
        self._mean_function = mean_function
        self._feature_map = feature_map
        self._output_dim = output_dim
        self._num_features = num_features

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def num_features(self) -> int:
        """The number of features B."""
        return self._num_features

    def init(self, key: PRNGKey) -> FiniteRankState:
        """A fresh trajectory: z ~ N(0, I), shape (q, B)."""
        return FiniteRankState(z=jr.normal(key, (self._output_dim, self._num_features)))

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
    """State of a `JITTrajectory`.

    Attributes:
        given: the points at which the trajectory has been realized, with their
            values, as a conditioning set of the GP.
        overflowed: whether a point that should have been stored was not,
            because the set was full.
    """
    given: GPConditioningSet
    overflowed: Array


class JITTrajectory:
    r"""
    Exact trajectories f ~ nu of the latent GP posterior, realized one query at a time.

    Notation follows `GPJaxSurrogate`. The state holds the values f(u) realized
    so far, as a `GPConditioningSet`. A query at x draws

        f(x) = mean(x | f(u)) + sd(x | f(u)) xi,        xi ~ N(0, 1),

    from the latent conditional law of f(x) given f(u), and adds (x, f(x)) to
    the set. Any sequence of queries therefore gives values with the joint law
    of f ~ nu at the queried points. The conditioning itself is done by the
    GP (`mean`, `variance` and `condition_on` with `given`); this class draws
    the values, applies the skip rule and tracks overflow.

    Skip rule: if the conditional variance at x is at most eps k(x, x), where
    k(x, x) is the prior variance, the point is not stored for that output and
    the conditional mean is returned. The value is then determined to within
    sqrt(eps) prior standard deviations. This is the only approximation. It
    keeps every diagonal entry of the conditioning factor above sqrt(eps k), so
    the factor stays well-conditioned when queried points cluster. With
    eps = 0 the computation is exact up to round-off.

    At most M points are stored. A query that should store a point when the set
    is full returns a correct conditional draw, stores nothing, and sets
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
        return JITState(given=self._gp.empty_conditioning_set(self._max_conditioning_points),
                        overflowed=jnp.zeros((), dtype=bool))

    def evaluate(self, key: PRNGKey, state: JITState,
                 x: ArrayLike) -> tuple[JITState, Array]:
        """f(x) for the trajectory in `state`, and the state after the query.

        x is stored for each output that draws a new value, unless the set is
        full. See the class docstring for the skip rule and what happens when
        the set is full.

        Args:
            key: PRNG key for xi.
            state: the trajectory's state.
            x: input, shape (d,).

        Returns:
            (state, f) with f of shape (q,).
        """
        gp, given = self._gp, state.given
        conditional_mean = gp.mean(x, given=given)[:, 0]
        conditional_variance = gp.variance(x, include_nugget=False, given=given)[:, 0]
        outputs_to_condition = (conditional_variance
                                > self._conditioning_threshold * gp.prior_variance(x)[:, 0])

        xi = jr.normal(key, conditional_mean.shape)
        noise = jnp.where(outputs_to_condition, jnp.sqrt(conditional_variance) * xi, 0.0)
        f = conditional_mean + noise

        new_given = gp.condition_on(given, x, f, outputs_to_condition=outputs_to_condition)
        full = given.count >= given.max_points
        overflowed = state.overflowed | (jnp.any(outputs_to_condition) & full)
        return JITState(given=new_given, overflowed=overflowed), f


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
