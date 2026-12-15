"""
Tests for the trajectory models in uncprop/expected_posterior/trajectories.py.

1. Finite rank: evaluation, and the law of init and pcn_step.
2. JIT: values equal a sequential Cholesky draw, and over many chains have the
   latent joint law.
3. JIT: a query at a stored point returns the stored value, and a compiled
   query solves against each factor once.
4. JIT: numerical safety on a tight cluster of queries.
5. JIT: the maximum number of conditioning points.
6. Independent marginals: pointwise law, and independence between queries.
7. jax.jit, jax.vmap and lax.scan give the eager values.

Monte Carlo checks use a tolerance of 5 standard errors.
"""
from jax import config
config.update('jax_enable_x64', True)

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from uncprop.expected_posterior.trajectories import (
    FiniteRankTrajectory,
    IndependentMarginals,
    JITTrajectory,
)

from gp_helpers import build_gp

N_MC = 20_000
MC_TOLERANCE = 5.0


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def gp():
    """A GP on [0, 1]^2 with q = 2 outputs, n = 10, fixed hyperparameters."""
    X = np.asarray(jr.uniform(jr.key(0), (10, 2)))
    Y = np.stack([np.sin(3 * X[:, 0]) + X[:, 1], np.cos(2 * X[:, 1]) * X[:, 0]], axis=1)
    return build_gp(X, Y, lengthscale=[[0.3, 0.4], [0.5, 0.3]], variance=[1.0, 2.0],
                    mean_const=[0.1, -0.2], obs_sd=[0.1, 0.05])


@pytest.fixture(scope='module')
def points():
    """Five query points, shape (5, 2)."""
    return jnp.asarray(jr.uniform(jr.key(1), (5, 2)))


def evaluate_sequence(model, key, state, xs):
    """Evaluate `model` at each row of xs in turn; returns (state, f (m, q))."""
    def step(state, key_and_x):
        key, x = key_and_x
        return model.evaluate(key, state, x)
    keys = jr.split(key, xs.shape[0])
    return jax.lax.scan(step, state, (keys, xs))


def assert_mc_close(estimate, expected, standard_error):
    """|estimate - expected| <= MC_TOLERANCE * standard_error, elementwise."""
    estimate, expected = np.asarray(estimate), np.asarray(expected)
    err = np.abs(estimate - expected)
    bound = MC_TOLERANCE * np.asarray(standard_error)
    assert np.all(err <= bound), f'max error / standard error: {np.max(err / standard_error):.2f}'


def assert_moments(samples, mean, cov):
    """Sample mean and covariance of samples (N, p) match mean (p,) and cov (p, p)."""
    samples = np.asarray(samples)
    variance = np.diag(cov)
    assert_mc_close(samples.mean(axis=0), mean, np.sqrt(variance / len(samples)))
    cov_se = np.sqrt((np.outer(variance, variance) + cov**2) / len(samples))
    assert_mc_close(np.cov(samples, rowvar=False), cov, cov_se)


# ---------------------------------------------------------------------------
# 1. Finite rank
# ---------------------------------------------------------------------------

def mean_function(x):
    return jnp.array([x[0] + x[1], x[0] * x[1]])


def feature_map(x):
    """Phi(x), shape (q, B) = (2, 3)."""
    b = jnp.arange(1, 4)
    return jnp.stack([jnp.sin(b * x[0]), jnp.cos(b * x[1])])


@pytest.fixture
def finite_rank():
    return FiniteRankTrajectory(mean_function, feature_map, output_dim=2, num_features=3)


def test_finite_rank_evaluate(finite_rank, points):
    state = finite_rank.init(jr.key(2))
    assert state.z.shape == (2, 3)
    for x in points:
        new_state, f = finite_rank.evaluate(jr.key(3), state, x)
        expected = mean_function(x) + jnp.einsum('qb,qb->q', feature_map(x), state.z)
        np.testing.assert_allclose(f, expected, rtol=1e-12)
        assert new_state is state


def test_finite_rank_pcn_step(finite_rank):
    state = finite_rank.init(jr.key(4))
    np.testing.assert_array_equal(finite_rank.pcn_step(jr.key(5), state, 1.0).z, state.z)
    with pytest.raises(ValueError):
        finite_rank.pcn_step(jr.key(5), state, 1.2)

    rho = 0.6
    keys = jr.split(jr.key(6), N_MC)
    moved = jax.vmap(lambda k: finite_rank.pcn_step(k, state, rho).z)(keys).reshape(N_MC, -1)
    p = moved.shape[1]
    assert_moments(moved, rho * np.ravel(state.z), (1 - rho**2) * np.eye(p))

    fresh = jax.vmap(lambda k: finite_rank.init(k).z)(keys).reshape(N_MC, -1)
    assert_moments(fresh, np.zeros(p), np.eye(p))


# ---------------------------------------------------------------------------
# 2. JIT: exactness and joint law
# ---------------------------------------------------------------------------

def test_jit_equals_sequential_cholesky_draw(gp, points):
    """Without skips, the values are mu + chol(c(x, x)) xi, with xi_i the draw of query i."""
    model = JITTrajectory(gp, max_conditioning_points=5)
    key = jr.key(7)
    state, f = evaluate_sequence(model, key, model.init(key), points)       # f (5, q)
    assert int(state.given.count) == 5 and bool(jnp.all(state.given.conditioned))

    xi = jax.vmap(lambda k: jr.normal(k, (gp.output_dim,)))(jr.split(key, 5))   # (5, q)
    lower = jnp.linalg.cholesky(gp.covariance(points, include_nugget=False))  # (q, 5, 5)
    expected = gp.mean(points) + jnp.einsum('qij,jq->qi', lower, xi)
    np.testing.assert_allclose(f.T, expected, rtol=1e-8, atol=1e-10)


def test_jit_joint_law(gp, points):
    model = JITTrajectory(gp, max_conditioning_points=5)
    keys = jr.split(jr.key(8), N_MC)
    _, f = jax.vmap(lambda k: evaluate_sequence(model, k, model.init(k), points))(keys)  # (N, 5, q)
    mean = gp.mean(points)
    cov = gp.covariance(points, include_nugget=False)
    for j in range(gp.output_dim):
        assert_moments(f[:, :, j], mean[j], cov[j])


# ---------------------------------------------------------------------------
# 3. JIT: consistency
# ---------------------------------------------------------------------------

def test_jit_repeat_query_returns_stored_value(gp, points):
    model = JITTrajectory(gp, max_conditioning_points=5)
    state, f = evaluate_sequence(model, jr.key(9), model.init(jr.key(0)), points[:3])
    for i in range(3):
        repeat_state, f_repeat = model.evaluate(jr.key(10 + i), state, points[i])
        prior_sd = jnp.sqrt(gp.prior_variance(points[i])[:, 0])
        bound = np.sqrt(model.conditioning_threshold) * prior_sd
        assert np.all(np.abs(f_repeat - f[i]) <= bound)
        assert int(repeat_state.given.count) == 3


@pytest.mark.skipif(jax.default_backend() != 'cpu', reason='counts CPU LAPACK solve calls')
def test_jit_query_merges_repeated_solves(gp, points):
    """mean, variance and condition_on each whiten x; under jit XLA keeps one solve
    against the design factor and one against the conditioning factor."""
    model = JITTrajectory(gp, max_conditioning_points=5)
    lowered = jax.jit(model.evaluate).lower(jr.key(0), model.init(jr.key(0)), points[0])
    compiled = lowered.compile().as_text()
    assert compiled.count('custom_call_target="lapack_dtrsm_ffi"') == 2


# ---------------------------------------------------------------------------
# 4. JIT: numerical safety
# ---------------------------------------------------------------------------

def tight_cluster(n_points):
    centre = jnp.array([0.5, 0.5])
    return centre + 1e-6 * jr.normal(jr.key(11), (n_points, 2))


def test_jit_tight_cluster_without_threshold_is_finite(gp):
    cluster = tight_cluster(200)
    model = JITTrajectory(gp, max_conditioning_points=200, conditioning_threshold=0.0)
    state, f = evaluate_sequence(model, jr.key(12), model.init(jr.key(0)), cluster)
    assert int(state.given.count) > 1               # points were stored, not all skipped
    assert bool(jnp.all(jnp.isfinite(f)))


def test_jit_threshold_bounds_factor_diagonal(gp):
    cluster = tight_cluster(200)
    model = JITTrajectory(gp, max_conditioning_points=200)
    state, f = evaluate_sequence(model, jr.key(13), model.init(jr.key(0)), cluster)
    assert int(state.given.count) == 1              # the cluster is resolved by its first point
    assert bool(jnp.all(jnp.isfinite(f)))
    prior_variance = gp.prior_variance(cluster[0])[:, 0]
    diagonal = jnp.diagonal(state.given.lower_cholesky, axis1=1, axis2=2)     # (q, M)
    for j in range(gp.output_dim):
        stored_diagonal = diagonal[j][state.given.conditioned[j]]
        assert stored_diagonal.size >= 1
        assert float(stored_diagonal.min()) >= np.sqrt(model.conditioning_threshold * prior_variance[j])


# ---------------------------------------------------------------------------
# 5. JIT: maximum number of conditioning points
# ---------------------------------------------------------------------------

def test_jit_overflow(gp, points):
    model = JITTrajectory(gp, max_conditioning_points=3)
    state, _ = evaluate_sequence(model, jr.key(14), model.init(jr.key(0)), points[:3])
    assert int(state.given.count) == 3 and not bool(state.overflowed)

    repeat_state, _ = model.evaluate(jr.key(15), state, points[0])            # a skip: no overflow
    assert not bool(repeat_state.overflowed)

    full_state, f = model.evaluate(jr.key(16), state, points[3])
    assert bool(full_state.overflowed) and int(full_state.given.count) == 3
    assert bool(jnp.all(jnp.isfinite(f)))
    for stored, original in zip(full_state.given, state.given):
        np.testing.assert_array_equal(stored, original)


def test_jit_constructor_checks(gp):
    with pytest.raises(ValueError):
        JITTrajectory(gp, max_conditioning_points=0)
    with pytest.raises(ValueError):
        JITTrajectory(gp, max_conditioning_points=3, conditioning_threshold=-1.0)


# ---------------------------------------------------------------------------
# 6. Independent marginals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('include_nugget', [False, True])
def test_independent_marginals_law(gp, points, include_nugget):
    model = IndependentMarginals(gp, include_nugget=include_nugget)
    x = points[0]
    keys = jr.split(jr.key(17), N_MC)
    _, f = jax.vmap(lambda k: model.evaluate(k, None, x))(keys)                # (N, q)
    variance = gp.variance(x, include_nugget=include_nugget)[:, 0]
    assert_moments(f, gp.mean(x)[:, 0], np.diag(variance))


def test_independent_marginals_queries_are_independent(gp, points):
    model = IndependentMarginals(gp, include_nugget=False)
    x = points[0]
    repeated = jnp.stack([x, x])
    keys = jr.split(jr.key(18), N_MC)
    _, f = jax.vmap(lambda k: evaluate_sequence(model, k, None, repeated))(keys)   # (N, 2, q)
    for j in range(gp.output_dim):
        correlation = np.corrcoef(f[:, 0, j], f[:, 1, j])[0, 1]
        assert abs(correlation) <= MC_TOLERANCE / np.sqrt(N_MC)


# ---------------------------------------------------------------------------
# 7. JAX transformations
# ---------------------------------------------------------------------------

@pytest.fixture(params=['finite_rank', 'jit', 'marginals'])
def model(request, gp):
    if request.param == 'finite_rank':
        return FiniteRankTrajectory(mean_function, feature_map, output_dim=2, num_features=3)
    if request.param == 'jit':
        return JITTrajectory(gp, max_conditioning_points=5)
    return IndependentMarginals(gp, include_nugget=True)


def test_transformations_match_eager(model, points):
    def eager(key):
        state = model.init(key)
        values = []
        for k, x in zip(jr.split(key, points.shape[0]), points):
            state, f = model.evaluate(k, state, x)
            values.append(f)
        return jnp.stack(values)

    def scanned(key):
        return evaluate_sequence(model, key, model.init(key), points)[1]

    keys = jr.split(jr.key(19), 3)
    expected = jnp.stack([eager(k) for k in keys])
    np.testing.assert_allclose(jax.jit(jax.vmap(scanned))(keys), expected, rtol=1e-10, atol=1e-12)
