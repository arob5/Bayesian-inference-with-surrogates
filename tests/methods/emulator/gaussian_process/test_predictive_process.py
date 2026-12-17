"""
Tests for uncprop/expected_posterior/predictive_process.py.

1. The feature map equals the Nystrom formula.
2. The predictive process is exact at the nodes, and its mean is the posterior mean.
3. The captured variance lies in [0, 1].
4. A redundant node is skipped.
5. Greedy IMSE matches a brute-force search, and is nested.
6. build_predictive_process chooses the smallest adequate number of nodes, with
   the selector it is given.
7. jax.jit and jax.vmap give the eager values, and a compiled query solves
   against each factor once.
"""
from jax import config
config.update('jax_enable_x64', True)

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from uncprop.methods.emulator.gaussian_process.predictive_process import (
    PredictiveProcess,
    build_predictive_process,
    greedy_imse_nodes,
)
from uncprop.methods.emulator.trajectory import FiniteRankState

from gp_helpers import small_gp_2d


@pytest.fixture(scope='module')
def gp():
    return small_gp_2d()


@pytest.fixture(scope='module')
def nodes():
    """Six well-separated nodes on [0, 1]^2."""
    return jnp.array([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9], [0.5, 0.5], [0.3, 0.7]])


@pytest.fixture(scope='module')
def points():
    return jnp.asarray(jr.uniform(jr.key(1), (5, 2)))


@pytest.fixture(scope='module')
def candidates():
    return jnp.asarray(jr.uniform(jr.key(2), (40, 2)))


def dense_feature_map(gp, nodes, x):
    """Phi(x) = c(x, u) L_u^{-T} with a dense NumPy Cholesky of c(u, u); shape (q, m, B)."""
    node_cov = np.asarray(gp.covariance(nodes, include_nugget=False))
    cross_cov = np.asarray(gp.cross_covariance(x, nodes))                        # (q, m, B)
    return np.stack([np.linalg.solve(np.linalg.cholesky(node_cov[j]), cross_cov[j].T).T
                     for j in range(node_cov.shape[0])])


# ---------------------------------------------------------------------------
# 1-4. The predictive process
# ---------------------------------------------------------------------------

def test_feature_map_matches_nystrom(gp, nodes, points):
    pp = PredictiveProcess(gp, nodes)
    assert pp.num_features == nodes.shape[0] and pp.output_dim == gp.output_dim
    expected = dense_feature_map(gp, nodes, points)                            # (q, m, B)
    for i, x in enumerate(points):
        np.testing.assert_allclose(pp.feature_map(x), expected[:, i], rtol=1e-8, atol=1e-12)

    node_cov = np.asarray(gp.covariance(nodes, include_nugget=False))
    cross_cov = np.asarray(gp.cross_covariance(points, nodes))
    features = jnp.stack([pp.feature_map(x) for x in points], axis=1)          # (q, m, B)
    for j in range(gp.output_dim):
        nystrom = cross_cov[j] @ np.linalg.solve(node_cov[j], cross_cov[j].T)
        np.testing.assert_allclose(features[j] @ features[j].T, nystrom, rtol=1e-8, atol=1e-12)


def test_exact_at_nodes_and_mean(gp, nodes, points):
    pp = PredictiveProcess(gp, nodes)
    np.testing.assert_allclose(pp.captured_variance(nodes), 1.0, atol=1e-8)
    zero = FiniteRankState(z=jnp.zeros((gp.output_dim, pp.num_features)))
    for x in points:
        _, f = pp.evaluate(jr.key(3), zero, x)
        np.testing.assert_allclose(f, gp.mean(x)[:, 0], rtol=1e-12)


def test_captured_variance_in_unit_interval(gp, nodes):
    pp = PredictiveProcess(gp, nodes)
    captured = pp.captured_variance(jr.uniform(jr.key(4), (200, 2)))
    assert bool(jnp.all((captured >= 0) & (captured <= 1)))


def test_redundant_node_is_skipped(gp, nodes, points):
    with_duplicate = PredictiveProcess(gp, jnp.vstack([nodes, nodes[:1]]))
    without = PredictiveProcess(gp, nodes)
    for x in points:
        features = with_duplicate.feature_map(x)
        assert bool(jnp.all(jnp.isfinite(features)))
        np.testing.assert_array_equal(features[:, -1], 0.0)
    np.testing.assert_allclose(with_duplicate.captured_variance(points),
                               without.captured_variance(points), rtol=1e-10)


def test_constructor_check(gp, nodes):
    with pytest.raises(ValueError):
        PredictiveProcess(gp, nodes, conditioning_threshold=-1.0)


# ---------------------------------------------------------------------------
# 5. Greedy IMSE
# ---------------------------------------------------------------------------

def integrated_variance(cov, chosen):
    """Per output: the sum over candidates of the variance given exact values at `chosen`."""
    totals = []
    for j in range(cov.shape[0]):
        residual = cov[j]
        if chosen:
            block = cov[j][np.ix_(chosen, chosen)]
            cross = cov[j][:, chosen]
            residual = cov[j] - cross @ np.linalg.solve(block, cross.T)
        totals.append(np.trace(residual))
    return np.array(totals)


def candidate_indices(candidates, nodes):
    """The index in `candidates` of each node."""
    matches = np.all(np.asarray(nodes)[:, None, :] == np.asarray(candidates)[None, :, :], axis=-1)
    assert np.all(matches.sum(axis=1) == 1), 'every node must be exactly one candidate'
    return [int(i) for i in np.argmax(matches, axis=1)]


def test_greedy_imse_matches_brute_force(gp, candidates):
    nodes = greedy_imse_nodes(jr.key(0), gp, candidates, 3)
    assert nodes.shape == (3, candidates.shape[1])
    indices = candidate_indices(candidates, nodes)
    cov = np.asarray(gp.covariance(candidates, include_nugget=False))
    scale = np.mean(np.diagonal(cov, axis1=1, axis2=2), axis=1)
    for step, chosen_index in enumerate(indices):
        chosen = indices[:step]
        before = integrated_variance(cov, chosen)
        scores = [np.sum((before - integrated_variance(cov, chosen + [i])) / scale)
                  if i not in chosen else -np.inf for i in range(len(candidates))]
        assert chosen_index == int(np.argmax(scores))


def test_greedy_imse_is_nested_without_repeats(gp, candidates):
    ten = greedy_imse_nodes(jr.key(0), gp, candidates, 10)
    five = greedy_imse_nodes(jr.key(0), gp, candidates, 5)
    np.testing.assert_array_equal(ten[:5], five)
    assert len(set(candidate_indices(candidates, ten))) == 10
    with pytest.raises(ValueError):
        greedy_imse_nodes(jr.key(0), gp, candidates, len(candidates) + 1)


# ---------------------------------------------------------------------------
# 6. Choosing the number of nodes
# ---------------------------------------------------------------------------

class RecordingSelector:
    """Greedy IMSE that records the number of nodes it is asked for, and its key."""

    def __init__(self):
        self.calls = []

    def __call__(self, key, gp, candidates, num_nodes):
        self.calls.append((key, num_nodes))
        return greedy_imse_nodes(key, gp, candidates, num_nodes)


def test_build_predictive_process(gp, candidates):
    key = jr.key(6)
    num_nodes_to_try = (2, 5, 20)
    captured = [float(jnp.mean(PredictiveProcess(gp, greedy_imse_nodes(key, gp, candidates, b))
                               .captured_variance(candidates))) for b in num_nodes_to_try]
    target = (captured[0] + captured[1]) / 2                  # met first by num_nodes_to_try[1]

    selector = RecordingSelector()
    chosen = build_predictive_process(key, gp, candidates, selector,
                                      num_nodes_to_try=num_nodes_to_try,
                                      min_captured_variance=target)
    assert chosen.num_features == 5
    assert [num_nodes for _, num_nodes in selector.calls] == [2, 5]
    assert all(bool(jnp.all(k == key)) for k, _ in selector.calls)
    np.testing.assert_array_equal(chosen.nodes, greedy_imse_nodes(key, gp, candidates, 5))

    selector = RecordingSelector()
    unreachable = build_predictive_process(key, gp, candidates, selector,
                                           num_nodes_to_try=num_nodes_to_try,
                                           min_captured_variance=1.1)
    assert unreachable.num_features == 20
    assert [num_nodes for _, num_nodes in selector.calls] == [2, 5, 20]

    with pytest.raises(ValueError):
        build_predictive_process(key, gp, candidates,
                                 lambda key, gp, candidates, num_nodes: candidates[:1],
                                 num_nodes_to_try=(2,))
    for bad in [(5, 2), (2, 2), ()]:
        with pytest.raises(ValueError):
            build_predictive_process(key, gp, candidates, greedy_imse_nodes,
                                     num_nodes_to_try=bad)


# ---------------------------------------------------------------------------
# 7. JAX transformations
# ---------------------------------------------------------------------------

def test_transformations_match_eager(gp, nodes, points):
    pp = PredictiveProcess(gp, nodes)

    def query_all(key):
        state = pp.init(key)
        return jax.vmap(lambda x: pp.evaluate(key, state, x)[1])(points)

    keys = jr.split(jr.key(5), 3)
    eager = jnp.stack([jnp.stack([pp.evaluate(k, pp.init(k), x)[1] for x in points]) for k in keys])
    np.testing.assert_allclose(jax.jit(jax.vmap(query_all))(keys), eager, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(jax.default_backend() != 'cpu', reason='counts CPU LAPACK solve calls')
def test_query_merges_repeated_solves(gp, nodes, points):
    """The mean and the feature map both whiten x against the design; under jit XLA
    keeps one solve against the design factor and one against the node factor."""
    pp = PredictiveProcess(gp, nodes)
    lowered = jax.jit(pp.evaluate).lower(jr.key(0), pp.init(jr.key(0)), points[0])
    compiled = lowered.compile().as_text()
    assert compiled.count('custom_call_target="lapack_dtrsm_ffi"') == 2
