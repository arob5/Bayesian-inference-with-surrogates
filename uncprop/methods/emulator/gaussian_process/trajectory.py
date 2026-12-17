"""Trajectory models of a Gaussian process emulator.

The interface and conventions are those of `uncprop.methods.emulator.trajectory`.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
import jax.random as jr

from uncprop.methods.emulator.gaussian_process.gp import GPConditioningSet, GPJaxSurrogate
from uncprop.utils.types import Array, ArrayLike, PRNGKey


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
