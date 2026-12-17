"""
Tests for GPJaxSurrogate.

1. Mean, covariances and prior variance match a dense NumPy computation.
2. Predictions and EUP log densities match the previous implementation
   (fixture from commit dde2b04, see tests/fixtures/make_gp_surrogate_fixtures.py).
3. Internal consistency of variance, covariance and cross_covariance.
4. At the design inputs the latent variance is at most the nugget.
5. Conditioning agrees with refitting on the augmented design.
6. representer_weights solves the design system.
7. An ill-conditioned VSEM case whose old EUP was NaN gives finite values.
8. jax.jit gives the eager values.
9. Members whose result depends on the nugget require `include_nugget`.
10. Conditioning sets: mean and variance given noise-free latent values match
    dense Gaussian conditioning.
"""
from jax import config
config.update('jax_enable_x64', True)

from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from uncprop.core.surrogate import (
    GPJaxSurrogate,
    LogDensGPSurrogate,
    LogDensClippedGPSurrogate,
    FwdModelGaussianSurrogate,
)
from uncprop.models.frequency.inverse_problem import generate_frequency_inv_prob_rep

from gp_helpers import build_gp

FIXTURES = Path(__file__).parent / 'fixtures'
RTOL = 1e-9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_close(actual, expected, rtol=RTOL):
    """max |actual - expected| <= rtol * max |expected|."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    err = np.max(np.abs(actual - expected))
    scale = np.max(np.abs(expected))
    assert err <= rtol * scale, f'max abs error {err:.3e} exceeds {rtol:.1e} * {scale:.3e}'


def rbf(x1, x2, lengthscale, variance):
    """Dense RBF kernel matrix for one output, NumPy."""
    diff = (x1[:, None, :] - x2[None, :, :]) / lengthscale
    return variance * np.exp(-0.5 * np.sum(diff ** 2, axis=-1))


def dense_posterior(params, x1, x2):
    """Posterior mean at x1 and latent covariance c(x1, x2), solving with k(X, X) + tau I directly."""
    X, Y = params['X'], params['Y']
    means, covs = [], []
    for j in range(Y.shape[1]):
        ell, var, c = params['lengthscale'][j], params['variance'][j], params['mean_const'][j]
        system = rbf(X, X, ell, var) + params['nugget'][j] * np.eye(X.shape[0])
        k1 = rbf(x1, X, ell, var)
        means.append(c + k1 @ np.linalg.solve(system, Y[:, j] - c))
        covs.append(rbf(x1, x2, ell, var) - k1 @ np.linalg.solve(system, rbf(X, x2, ell, var)))
    return np.stack(means), np.stack(covs)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

GP_JITTER = 1e-6   # default jitter of a gpjax posterior, part of the nugget


@pytest.fixture(params=[3, 1], ids=['q3', 'q1'])
def synthetic(request):
    """A well-conditioned GP on [0, 1]^2 with n = 12, q outputs, fixed hyperparameters."""
    q = request.param
    key_X, key_x1, key_x2 = jr.split(jr.key(0), 3)
    X = np.asarray(jr.uniform(key_X, (12, 2)))
    Y = np.stack([np.sin(3 * X[:, 0]) + X[:, 1],
                  np.cos(2 * X[:, 1]) * X[:, 0],
                  X[:, 0] ** 2 - X[:, 1]], axis=1)[:, :q]
    params = dict(X=X, Y=Y,
                  lengthscale=np.array([[0.4, 0.6], [0.3, 0.3], [0.8, 0.5]])[:q],
                  variance=np.array([1.0, 2.0, 0.5])[:q],
                  mean_const=np.array([0.1, -0.2, 0.0])[:q],
                  obs_sd=np.array([1e-2, 3e-2, 1e-2])[:q])
    jitter = 1e-8
    params['nugget'] = params['obs_sd'] ** 2 + jitter + GP_JITTER
    gp = build_gp(X, Y, params['lengthscale'], params['variance'], params['mean_const'],
                  params['obs_sd'], jitter=jitter)
    x1 = np.asarray(jr.uniform(key_x1, (5, 2)))
    x2 = np.asarray(jr.uniform(key_x2, (4, 2)))
    return gp, params, x1, x2


@pytest.fixture(scope='module')
def frequency_reference():
    return np.load(FIXTURES / 'gp_surrogate_reference.npz')


@pytest.fixture(scope='module')
def frequency_posterior():
    key_prob, _ = jr.split(jr.key(2026), 2)
    posterior, _, _ = generate_frequency_inv_prob_rep(key_prob)
    return posterior


def reference_gp(ref, tag) -> GPJaxSurrogate:
    q = ref[f'{tag}_Y'].shape[1]
    return build_gp(ref[f'{tag}_X'], ref[f'{tag}_Y'],
                    lengthscale=ref[f'{tag}_lengthscale'].reshape(q, 1),
                    variance=ref[f'{tag}_variance'], mean_const=ref[f'{tag}_mean_const'],
                    obs_sd=ref[f'{tag}_obs_sd'], jitter=float(ref['jitter']))


def reference_posterior_surrogate(gp, posterior, tag):
    """The surrogate-induced posterior, built as in fit_frequency_surrogate."""
    if tag == 'loglik':
        return LogDensGPSurrogate(log_dens=gp, support=posterior.support)
    if tag == 'clip':
        def upper_bound(x):
            return posterior.likelihood.log_density_upper_bound(x) + posterior.prior.log_density(x)
        return LogDensClippedGPSurrogate(log_dens=gp, log_dens_upper_bound=upper_bound,
                                         support=posterior.support)
    return FwdModelGaussianSurrogate(gp=gp, log_prior=posterior.prior.log_density,
                                     y=posterior.likelihood.observation,
                                     noise_cov_tril=posterior.likelihood.noise_cov_tril,
                                     support=posterior.support)


# ---------------------------------------------------------------------------
# 1. Dense computation
# ---------------------------------------------------------------------------

def test_nugget(synthetic):
    gp, params, _, _ = synthetic
    assert_close(gp.nugget, params['nugget'], rtol=1e-14)


def test_matches_dense_computation(synthetic):
    gp, params, x1, x2 = synthetic
    mean, cov = dense_posterior(params, x1, x1)
    _, cross_cov = dense_posterior(params, x1, x2)
    nugget_identity = params['nugget'][:, None, None] * np.eye(x1.shape[0])

    assert_close(gp.mean(x1), mean)
    assert_close(gp.covariance(x1, include_nugget=False), cov)
    assert_close(gp.covariance(x1, include_nugget=True), cov + nugget_identity)
    assert_close(gp.cross_covariance(x1, x2), cross_cov)


def test_prior_variance(synthetic):
    gp, params, x1, _ = synthetic
    expected = [np.diag(rbf(x1, x1, params['lengthscale'][j], params['variance'][j]))
                for j in range(params['Y'].shape[1])]
    assert_close(gp.prior_variance(x1), np.stack(expected))


def test_output_shapes(synthetic):
    gp, params, x1, x2 = synthetic
    q, m = params['Y'].shape[1], x1.shape[0]
    assert gp.mean(x1).shape == (q, m)
    assert gp.variance(x1, include_nugget=True).shape == (q, m)
    assert gp.covariance(x1, include_nugget=True).shape == (q, m, m)
    assert gp.cross_covariance(x1, x2).shape == (q, m, x2.shape[0])
    assert gp.prior_variance(x1).shape == (q, m)
    assert gp.mean(x1[0]).shape == (q, 1)          # a single input of shape (d,)

    pred = gp.predict(x1, include_nugget=True)
    assert pred.mean.shape == (q, m)
    assert pred.sample(jr.key(1), n=7).shape == (7, q, m)


# ---------------------------------------------------------------------------
# 2. Agreement with the previous implementation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('tag', ['loglik', 'clip', 'fwd'])
def test_matches_previous_implementation(frequency_reference, frequency_posterior, tag):
    ref = frequency_reference
    gp = reference_gp(ref, tag)
    x = ref['x']
    q, m = gp.output_dim, x.shape[0]

    pred = gp.predict(x, include_nugget=True)
    assert_close(pred.mean, ref[f'{tag}_pred_mean'].reshape(q, m))
    assert_close(pred.cov, ref[f'{tag}_pred_cov'].reshape(q, m, m))

    surrogate_post = reference_posterior_surrogate(gp, frequency_posterior, tag)
    plugin = surrogate_post.expected_surrogate_approx(include_nugget=True).log_density(x)
    eup = surrogate_post.expected_density_approx(include_nugget=True).log_density(x)
    assert_close(plugin, ref[f'{tag}_plugin'])
    assert_close(eup, ref[f'{tag}_eup'])


# ---------------------------------------------------------------------------
# 3. Internal consistency
# ---------------------------------------------------------------------------

def test_internal_consistency(synthetic):
    gp, params, x1, x2 = synthetic
    nugget = params['nugget'][:, None]
    for include_nugget in (False, True):
        cov = gp.covariance(x1, include_nugget=include_nugget)
        assert_close(gp.variance(x1, include_nugget=include_nugget),
                     jnp.diagonal(cov, axis1=1, axis2=2))
    assert_close(gp.variance(x1, include_nugget=True) - gp.variance(x1, include_nugget=False),
                 np.broadcast_to(nugget, (len(nugget), x1.shape[0])))
    assert_close(gp.cross_covariance(x1, x1), gp.covariance(x1, include_nugget=False))
    assert_close(gp.cross_covariance(x1, x2), jnp.swapaxes(gp.cross_covariance(x2, x1), 1, 2))


# ---------------------------------------------------------------------------
# 4. Latent variance at the design inputs
# ---------------------------------------------------------------------------

def test_latent_variance_at_design_at_most_nugget(synthetic):
    gp, params, _, _ = synthetic
    variance = gp.variance(params['X'], include_nugget=False)
    assert np.all(variance <= params['nugget'][:, None] * (1 + 1e-9))


# ---------------------------------------------------------------------------
# 5. Conditioning
# ---------------------------------------------------------------------------

def _augmented_gp(params, x_new, y_new):
    return build_gp(np.vstack([params['X'], x_new]), np.vstack([params['Y'], y_new]),
                    params['lengthscale'], params['variance'], params['mean_const'],
                    params['obs_sd'], jitter=1e-8)


def test_condition_matches_refit(synthetic):
    gp, params, x1, x2 = synthetic
    y_new = gp.predict(x2, include_nugget=True).sample(jr.key(2))[0].T     # (k, q)
    conditioned = gp.condition(x2, y_new)
    refit = _augmented_gp(params, x2, y_new)

    assert conditioned.design.n == params['X'].shape[0] + x2.shape[0]
    assert_close(conditioned.mean(x1), refit.mean(x1))
    assert_close(conditioned.covariance(x1, include_nugget=True),
                 refit.covariance(x1, include_nugget=True))


def test_condition_in_two_steps_matches_once(synthetic):
    gp, params, x1, x2 = synthetic
    y_new = gp.predict(x2, include_nugget=True).sample(jr.key(3))[0].T
    once = gp.condition(x2, y_new)
    twice = gp.condition(x2[:2], y_new[:2]).condition(x2[2:], y_new[2:])

    assert_close(twice.mean(x1), once.mean(x1))
    assert_close(twice.covariance(x1, include_nugget=False),
                 once.covariance(x1, include_nugget=False))


def test_condition_does_not_modify_original(synthetic):
    gp, params, x1, x2 = synthetic
    mean_before = gp.mean(x1)
    y_new = gp.predict(x2, include_nugget=True).sample(jr.key(4))[0].T
    gp.condition(x2, y_new)
    assert gp.design.n == params['X'].shape[0]
    assert_close(gp.mean(x1), mean_before, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. representer_weights
# ---------------------------------------------------------------------------

def test_representer_weights(synthetic):
    gp, params, _, _ = synthetic
    X, Y = params['X'], params['Y']
    q, n = Y.shape[1], X.shape[0]

    # w = L^{-T} alpha for the design residuals
    residual = Y.T - gp.gp.prior.mean_function(X).T
    expected = jax.scipy.linalg.solve_triangular(gp._lower_cholesky, gp._alpha[..., None],
                                                 lower=True, trans='T')[..., 0]
    assert_close(gp.representer_weights(residual), expected)

    # inverts the dense design system, with batch axes
    residuals = np.asarray(jr.normal(jr.key(5), (2, 3, q, n)))
    weights = gp.representer_weights(residuals)
    assert weights.shape == residuals.shape
    for j in range(q):
        system = (rbf(X, X, params['lengthscale'][j], params['variance'][j])
                  + params['nugget'][j] * np.eye(n))
        assert_close(np.einsum('nk,abk->abn', system, weights[:, :, j]), residuals[:, :, j])


# ---------------------------------------------------------------------------
# 7. The ill-conditioned case
# ---------------------------------------------------------------------------

def test_ill_conditioned_vsem():
    ref = np.load(FIXTURES / 'vsem_n16_ill_conditioned.npz')
    assert np.isnan(ref['old_eup']).all()

    gp = build_gp(ref['X'], ref['Y'], ref['lengthscale'], ref['variance'],
                  ref['mean_const'], ref['obs_sd'], jitter=float(ref['jitter']))
    x = ref['x']
    variance = np.asarray(gp.variance(x, include_nugget=False))
    assert np.all(np.isfinite(variance)) and np.all(variance >= 0)

    eigenvalues = np.linalg.eigvalsh(np.asarray(gp.covariance(x, include_nugget=False)[0]))
    assert eigenvalues.min() >= -1e-9 * variance.max()

    surrogate_post = LogDensGPSurrogate(log_dens=gp)
    eup = surrogate_post.expected_density_approx(include_nugget=True).log_density(x)
    assert np.all(np.isfinite(eup))


# ---------------------------------------------------------------------------
# 8. JAX transformations
# ---------------------------------------------------------------------------

def test_jit_matches_eager(synthetic):
    gp, _, x1, x2 = synthetic
    assert_close(jax.jit(gp.mean)(x1), gp.mean(x1), rtol=1e-12)
    assert_close(jax.jit(lambda x: gp.variance(x, include_nugget=False))(x1),
                 gp.variance(x1, include_nugget=False), rtol=1e-12)
    assert_close(jax.jit(gp.cross_covariance)(x1, x2), gp.cross_covariance(x1, x2), rtol=1e-12)


# ---------------------------------------------------------------------------
# 9. Explicit nugget choice
# ---------------------------------------------------------------------------

def test_include_nugget_is_required(synthetic):
    gp, _, x1, _ = synthetic
    for method in (gp.variance, gp.covariance, gp.predict):
        with pytest.raises(TypeError):
            method(x1)

    if gp.output_dim == 1:
        surrogate_post = LogDensGPSurrogate(log_dens=gp)
        for method in (surrogate_post.expected_surrogate_approx,
                       surrogate_post.expected_density_approx):
            with pytest.raises(TypeError):
                method()


def test_log_density_surrogate_requires_one_output(synthetic):
    gp, _, _, _ = synthetic
    if gp.output_dim > 1:
        with pytest.raises(ValueError):
            LogDensGPSurrogate(log_dens=gp)


# ---------------------------------------------------------------------------
# 10. Conditioning sets
# ---------------------------------------------------------------------------

def conditioned_set(gp, u, fu, max_points, outputs_to_condition=None):
    """The set built by conditioning on (u_i, fu_i) in turn. u (k, d), fu (k, q)."""
    given = gp.empty_conditioning_set(max_points)
    for u_i, fu_i in zip(u, fu):
        given = gp.condition_on(given, u_i, fu_i, outputs_to_condition=outputs_to_condition)
    return given


def dense_conditional(params, x, u, fu):
    """Mean and variance of f(x) given the design and the noise-free values fu at u.

    Gaussian conditioning of the latent posterior: with C = c(u, u),
    mean = mu(x) + c(x, u) C^{-1} (fu - mu(u)) and var = c(x, x) - c(x, u) C^{-1} c(u, x).
    """
    joint = np.vstack([x, u])
    mean, cov = dense_posterior(params, joint, joint)
    m = x.shape[0]
    means, variances = [], []
    for j in range(cov.shape[0]):
        c_xu, c_uu = cov[j, :m, m:], cov[j, m:, m:]
        weights = np.linalg.solve(c_uu, c_xu.T).T
        means.append(mean[j, :m] + weights @ (fu[:, j] - mean[j, m:]))
        variances.append(np.diag(cov[j, :m, :m] - weights @ c_xu.T))
    return np.stack(means), np.stack(variances)


@pytest.fixture
def conditioning_points(synthetic):
    """Three points u and latent values fu = mu(u) + an offset, shape (3, q)."""
    gp, params, _, _ = synthetic
    u = np.asarray(jr.uniform(jr.key(5), (3, 2)))
    fu = np.asarray(gp.mean(u)).T + np.array([0.3, -0.2, 0.5])[:, None]
    return u, fu


def test_empty_set_matches_unconditioned(synthetic):
    gp, _, x1, _ = synthetic
    given = gp.empty_conditioning_set(4)
    assert given.max_points == 4 and int(given.count) == 0
    assert_close(gp.mean(x1, given=given), gp.mean(x1), rtol=1e-14)
    assert_close(gp.variance(x1, include_nugget=True, given=given),
                 gp.variance(x1, include_nugget=True), rtol=1e-14)


def test_conditioning_matches_dense(synthetic, conditioning_points):
    gp, params, x1, _ = synthetic
    u, fu = conditioning_points
    given = conditioned_set(gp, u, fu, max_points=5)
    mean, variance = dense_conditional(params, x1, u, fu)
    assert int(given.count) == 3
    assert_close(gp.mean(x1, given=given), mean, rtol=1e-8)
    assert_close(gp.variance(x1, include_nugget=False, given=given), variance, rtol=1e-8)
    assert_close(gp.variance(x1, include_nugget=True, given=given),
                 variance + params['nugget'][:, None], rtol=1e-8)


def test_conditioning_interpolates(synthetic, conditioning_points):
    gp, params, _, _ = synthetic
    u, fu = conditioning_points
    given = conditioned_set(gp, u, fu, max_points=3)
    assert_close(gp.mean(u, given=given), fu.T, rtol=1e-8)
    latent_variance = gp.variance(u, include_nugget=False, given=given)
    assert float(jnp.max(latent_variance)) <= 1e-8 * float(np.max(params['variance']))


def test_outputs_not_conditioned_are_unchanged(synthetic, conditioning_points):
    gp, params, x1, _ = synthetic
    u, fu = conditioning_points
    q = params['Y'].shape[1]
    outputs_to_condition = np.arange(q) % 2 == 0
    given = conditioned_set(gp, u, fu, max_points=3, outputs_to_condition=outputs_to_condition)
    mean, variance = dense_conditional(params, x1, u, fu)
    for j in range(q):
        expected_mean = mean[j] if outputs_to_condition[j] else gp.mean(x1)[j]
        expected_variance = (variance[j] if outputs_to_condition[j]
                             else gp.variance(x1, include_nugget=False)[j])
        assert_close(gp.mean(x1, given=given)[j], expected_mean, rtol=1e-8)
        assert_close(gp.variance(x1, include_nugget=False, given=given)[j], expected_variance,
                     rtol=1e-8)


def test_condition_on_leaves_set_unchanged_when_full_or_nothing_conditioned(
        synthetic, conditioning_points):
    gp, params, _, _ = synthetic
    u, fu = conditioning_points
    q = params['Y'].shape[1]
    full = conditioned_set(gp, u[:2], fu[:2], max_points=2)
    unchanged = [gp.condition_on(full, u[2], fu[2]),
                 gp.condition_on(full, u[2], fu[2], outputs_to_condition=np.zeros(q, dtype=bool))]
    for result in unchanged:
        for new_field, old_field in zip(result, full):
            np.testing.assert_array_equal(new_field, old_field)


def test_whitened_conditioning_cross_covariance_matches_dense(synthetic, conditioning_points):
    """V(x1)^T V(x2) = c(x1, u) c(u, u)^{-1} c(u, x2)."""
    gp, _, x1, x2 = synthetic
    u, fu = conditioning_points
    given = conditioned_set(gp, u, fu, max_points=4)
    Lcinv_cux1 = gp.whitened_conditioning_cross_covariance(x1, given=given)
    Lcinv_cux2 = gp.whitened_conditioning_cross_covariance(x2, given=given)
    assert Lcinv_cux1.shape == (gp.output_dim, 4, x1.shape[0])
    node_cov = np.asarray(gp.covariance(u, include_nugget=False))
    cross_1, cross_2 = np.asarray(gp.cross_covariance(x1, u)), np.asarray(gp.cross_covariance(x2, u))
    expected = np.stack([cross_1[j] @ np.linalg.solve(node_cov[j], cross_2[j].T)
                         for j in range(gp.output_dim)])
    assert_close(jnp.einsum('qkm,qkl->qml', Lcinv_cux1, Lcinv_cux2), expected, rtol=1e-8)


def test_condition_on_jit_matches_eager(synthetic, conditioning_points):
    gp, _, x1, _ = synthetic
    u, fu = conditioning_points
    given = gp.empty_conditioning_set(3)
    eager = gp.condition_on(given, u[0], fu[0])
    compiled = jax.jit(gp.condition_on)(given, u[0], fu[0])
    for compiled_field, eager_field in zip(compiled, eager):
        np.testing.assert_allclose(compiled_field, eager_field, rtol=1e-12, atol=1e-14)
    assert_close(jax.jit(lambda x, g: gp.mean(x, given=g))(x1, eager),
                 gp.mean(x1, given=eager), rtol=1e-12)
