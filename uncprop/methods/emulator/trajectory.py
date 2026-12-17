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

The two models that need a Gaussian process emulator, `JITTrajectory` and
`IndependentMarginals`, are in `uncprop.methods.emulator.gaussian_process.trajectory`.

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

from uncprop.utils.types import Array, ArrayLike, PRNGKey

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
