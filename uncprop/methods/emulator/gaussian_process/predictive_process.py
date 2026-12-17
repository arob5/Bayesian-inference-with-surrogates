r"""
The predictive process: a finite-rank trajectory model built from a GP at a set of nodes.

Notation follows `GPJaxSurrogate`: mu and c are the latent posterior mean and
covariance given the design, and k is the prior kernel. For nodes
u = (u_1, ..., u_B), per output,

    f_hat(x) = E[f(x) | f(u)] = mu(x) + Phi(x) z,        z ~ N(0, I_B),
    Phi(x)   = c(x, u) L_u^{-T},        L_u L_u^T = c(u, u).

This is the Nystrom approximation of the latent GP. It is exact at the nodes,
its mean is mu, and its variance |Phi(x)|^2 = c(x, x) - Var[f(x) | f(u)] never
exceeds c(x, x).

The module separates three decisions:

- What the predictive process is, given its nodes: `PredictiveProcess`.
- How the nodes are chosen from candidate points: a `NodeSelector`, such as
  `greedy_imse_nodes`.
- How many nodes to use: `build_predictive_process`, which tries increasing
  numbers of nodes with a given selector until enough of the latent variance
  is captured.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import jax
import jax.numpy as jnp

from uncprop.methods.emulator.gaussian_process.gp import GPConditioningSet, GPJaxSurrogate
from uncprop.utils.types import Array, ArrayLike, PRNGKey
from uncprop.methods.emulator.trajectory import FiniteRankTrajectory


class NodeSelector(Protocol):
    """A rule for choosing the nodes of a predictive process from candidate points.

    Any callable with this signature is a selector. Settings of a rule are
    keyword-only arguments, fixed with `functools.partial` when needed.
    """

    def __call__(self, key: PRNGKey, gp: GPJaxSurrogate, candidates: Array,
                 num_nodes: int) -> Array:
        """Choose `num_nodes` nodes.

        Args:
            key: PRNG key; deterministic rules ignore it.
            gp: the emulator.
            candidates: candidate points, shape (M, d).
            num_nodes: the number of nodes B.

        Returns:
            The nodes, shape (B, d). They need not be candidates.
        """
        ...


class PredictiveProcess(FiniteRankTrajectory):
    r"""
    The predictive process of a GP at B nodes, as a finite-rank trajectory model.

    Trajectories are f_hat = mu + Phi z (see the module docstring), with state
    z; `init`, `evaluate` and `pcn_step` are those of `FiniteRankTrajectory`.

    The factor L_u is that of a `GPConditioningSet` with inputs u, built with
    `GPJaxSurrogate.condition_on`, and Phi(x)^T = L_u^{-1} c(u, x) is
    `GPJaxSurrogate.whitened_conditioning_cross_covariance`. The values in the
    set are not used.

    Redundant nodes: node u_i is skipped for an output if its conditional
    variance given the earlier nodes is at most eps k(u_i, u_i), the same rule
    as in `JITTrajectory`. Its feature is then 0 for that output. Every node
    kept enters the factor exactly.
    """

    def __init__(self,
                 gp: GPJaxSurrogate,
                 nodes: ArrayLike,
                 conditioning_threshold: float = 1e-8):
        """
        Args:
            gp: the emulator.
            nodes: the nodes u, shape (B, d).
            conditioning_threshold: eps in the rule for skipping redundant nodes.
        """
        if conditioning_threshold < 0:
            raise ValueError('conditioning_threshold must be nonnegative, '
                             f'got {conditioning_threshold}')
        nodes = jnp.asarray(nodes).reshape(-1, gp.input_dim)
        self._gp = gp
        self._nodes = nodes
        self._node_conditioning_set = _construct_node_conditioning_set(
            gp, nodes, conditioning_threshold)
        super().__init__(mean_function=lambda x: gp.mean(x)[:, 0],
                         feature_map=self.feature_map,
                         output_dim=gp.output_dim,
                         num_features=nodes.shape[0])

    @property
    def nodes(self) -> Array:
        """The nodes u, shape (B, d)."""
        return self._nodes

    def feature_map(self, x: ArrayLike) -> Array:
        """Phi(x) = c(x, u) L_u^{-T} for each output.

        Args:
            x: input, shape (d,).

        Returns:
            Array of shape (q, B).
        """
        Lcinv_cux = self._gp.whitened_conditioning_cross_covariance(
            x, given=self._node_conditioning_set)
        return Lcinv_cux[..., 0]

    def captured_variance(self, x: ArrayLike) -> Array:
        r"""The fraction of the latent variance the predictive process represents,

            |Phi(x)|^2 / c(x, x),

        clipped to [0, 1] against round-off, and 1 where c(x, x) = 0.

        Args:
            x: inputs, shape (m, d).

        Returns:
            Array of shape (q, m).
        """
        latent_variance = self._gp.variance(x, include_nugget=False)
        Lcinv_cux = self._gp.whitened_conditioning_cross_covariance(
            x, given=self._node_conditioning_set)
        represented_variance = jnp.sum(jnp.square(Lcinv_cux), axis=1)
        positive = latent_variance > 0
        ratio = represented_variance / jnp.where(positive, latent_variance, 1.0)
        return jnp.where(positive, jnp.clip(ratio, 0.0, 1.0), 1.0)


def greedy_imse_nodes(key: PRNGKey,
                      gp: GPJaxSurrogate,
                      candidates: ArrayLike,
                      num_nodes: int,
                      *,
                      conditioning_threshold: float = 1e-8) -> Array:
    r"""Choose nodes from candidates x_1, ..., x_M by greedy integrated-variance reduction.

    This is a `NodeSelector`. Let R_j be the latent covariance of output j on
    the candidates, given the nodes chosen so far, and s_j the mean latent
    variance of output j over the candidates. Each step chooses

        i* = argmax_i  sum_j (1 / s_j) sum_k R_j(x_k, x_i)^2 / R_j(x_i, x_i),

    the candidate whose exact value most reduces the summed variance over all
    candidates, then conditions on it:

        R_j  <-  R_j - R_j(., x_i*) R_j(x_i*, .) / R_j(x_i*, x_i*).

    A candidate contributes nothing to output j if R_j(x_i, x_i) <=
    eps k(x_i, x_i), the rule `PredictiveProcess` uses to skip redundant nodes.
    No candidate is chosen twice. The selection is nested: the first B nodes
    chosen for num_nodes > B are the nodes chosen for num_nodes = B.

    Cost O(q num_nodes M^2) and memory O(q M^2).

    Args:
        key: unused; the rule is deterministic.
        gp: the emulator.
        candidates: shape (M, d).
        num_nodes: the number of nodes B, at most M.
        conditioning_threshold: eps.

    Returns:
        The chosen candidates, shape (num_nodes, d), in the order chosen.
    """
    candidates = jnp.asarray(candidates).reshape(-1, gp.input_dim)
    num_candidates = candidates.shape[0]
    if not 1 <= num_nodes <= num_candidates:
        raise ValueError(f'num_nodes must be between 1 and {num_candidates}, got {num_nodes}')

    residual_cov = gp.covariance(candidates, include_nugget=False)             # (q, M, M)
    threshold = conditioning_threshold * gp.prior_variance(candidates)         # (q, M)
    output_scale = jnp.mean(jnp.diagonal(residual_cov, axis1=1, axis2=2), axis=1)
    output_scale = jnp.where(output_scale > 0, output_scale, 1.0)              # (q,)

    def choose_node(carry, _):
        residual_cov, chosen = carry
        residual_variance = jnp.diagonal(residual_cov, axis1=1, axis2=2)      # (q, M)
        usable = residual_variance > threshold
        safe_variance = jnp.where(usable, residual_variance, 1.0)
        reduction = jnp.where(usable,
                              jnp.sum(jnp.square(residual_cov), axis=1) / safe_variance, 0.0)
        score = jnp.sum(reduction / output_scale[:, None], axis=0)             # (M,)
        index = jnp.argmax(jnp.where(chosen, -jnp.inf, score))

        column = jnp.where(usable[:, index, None],
                           residual_cov[:, :, index] / jnp.sqrt(safe_variance[:, index, None]),
                           0.0)                                                # (q, M)
        residual_cov = residual_cov - column[:, :, None] * column[:, None, :]
        return (residual_cov, chosen.at[index].set(True)), index

    initial = (residual_cov, jnp.zeros(num_candidates, dtype=bool))
    _, indices = jax.lax.scan(choose_node, initial, None, length=num_nodes)
    return candidates[indices]


def build_predictive_process(key: PRNGKey,
                             gp: GPJaxSurrogate,
                             candidates: ArrayLike,
                             node_selector: NodeSelector,
                             *,
                             num_nodes_to_try: Sequence[int] = (50, 100),
                             min_captured_variance: float = 0.99,
                             conditioning_threshold: float = 1e-8) -> PredictiveProcess:
    """The predictive process with the fewest nodes tried that captures enough variance.

    For each B in `num_nodes_to_try`, in order: choose B nodes with
    `node_selector`, build the `PredictiveProcess`, and compute its captured
    variance averaged over the candidates and the outputs. Return the first
    one whose average is at least `min_captured_variance`; if none is, return
    the last. Captured variance is defined in
    `PredictiveProcess.captured_variance`.

    The selector is called once per B with the same key, so the rule works
    whether or not the selector is nested. The choice is made in Python, so
    this function is not traced by `jax.jit`.

    Args:
        key: PRNG key passed to `node_selector`.
        gp: the emulator.
        candidates: candidate points, shape (M, d).
        node_selector: the rule for choosing the nodes.
        num_nodes_to_try: strictly increasing values of B.
        min_captured_variance: the target average captured variance.
        conditioning_threshold: eps in the predictive process's rule for
            skipping redundant nodes. The selector's own settings are fixed
            separately, for example with `functools.partial`.

    Returns:
        The chosen `PredictiveProcess`.

    Raises:
        ValueError: if `num_nodes_to_try` is not strictly increasing, or the
            selector returns nodes of the wrong shape.
    """
    num_nodes_to_try = tuple(num_nodes_to_try)
    if not num_nodes_to_try or list(num_nodes_to_try) != sorted(set(num_nodes_to_try)):
        raise ValueError(f'num_nodes_to_try must be strictly increasing, got {num_nodes_to_try}')
    candidates = jnp.asarray(candidates).reshape(-1, gp.input_dim)
    for num_nodes in num_nodes_to_try:
        nodes = node_selector(key, gp, candidates, num_nodes)
        if jnp.shape(nodes) != (num_nodes, gp.input_dim):
            raise ValueError(f'node_selector returned nodes of shape {jnp.shape(nodes)}, '
                             f'expected {(num_nodes, gp.input_dim)}')
        predictive_process = PredictiveProcess(gp, nodes,
                                               conditioning_threshold=conditioning_threshold)
        if jnp.mean(predictive_process.captured_variance(candidates)) >= min_captured_variance:
            break
    return predictive_process


# -----------------------------------------------------------------------------
# Private helpers
# -----------------------------------------------------------------------------

def _construct_node_conditioning_set(gp: GPJaxSurrogate, nodes: Array,
                                     conditioning_threshold: float) -> GPConditioningSet:
    r"""Build the conditioning set whose factor L_u defines the predictive process.

    The nodes u_1, ..., u_B are added to an empty set in order with
    `GPJaxSurrogate.condition_on`. For each output, node u_i is conditioned on
    only if its conditional variance given the earlier nodes kept for that
    output exceeds eps k(u_i, u_i); otherwise it is redundant for that output
    and is skipped. Per output, the result therefore satisfies

        L_u L_u^T = c(u_kept, u_kept),

    with identity rows for the skipped nodes, and the set's `conditioned`
    mask records which nodes each output kept. The predictive process uses
    only this factor, through Phi(x)^T = L_u^{-1} c(u, x). The values are not
    used: each f(u_i) is set to its conditional mean, so the set's whitened
    values are all 0.

    Args:
        gp: the emulator.
        nodes: the nodes u, shape (B, d).
        conditioning_threshold: eps.

    Returns:
        A `GPConditioningSet` with room for B points, containing every node.
    """
    def add_node(given, node):
        conditional_variance = gp.variance(node, include_nugget=False, given=given)[:, 0]
        outputs_to_condition = (conditional_variance
                                > conditioning_threshold * gp.prior_variance(node)[:, 0])
        conditional_mean = gp.mean(node, given=given)[:, 0]
        new_given = gp.condition_on(given, node, conditional_mean,
                                    outputs_to_condition=outputs_to_condition)
        return new_given, None

    given, _ = jax.lax.scan(add_node, gp.empty_conditioning_set(nodes.shape[0]), nodes)
    return given
