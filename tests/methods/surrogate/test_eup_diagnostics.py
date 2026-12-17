"""
Unit tests of the EP-EUP diagnostics in uncprop.utils.eup_diagnostics.

The checks are the identities of the Goal 1 theory logs, evaluated on a small
1-D grid with a stylized Gaussian log-density emulator (mean + squared
exponential covariance), where the exact EP is computed by brute-force Monte
Carlo over many trajectories:
  - Proposition 3.1 (follow-up): symmetrized KL(EUP, mean) = E_eup[g] - E_mean[g]
  - Proposition 2.1 (follow-up): KL(EP || EUP) <= J <= B_0 = KL(mean || EUP) + E_mean[s^2]/2 <= max s^2 / 2
  - Proposition 3.2 (follow-up): Var_ep[h] = within + between (fraction of missing information)
  - Theorem 1.1 (follow-up): Tier 1 index D_1 and J_2 approximate KL(EP || EUP) and J
    when the emulator variance on the bulk is small
  - Algorithm 2.3 (follow-up): the Tier 2 sample-based estimates recover J, KL and
    the pointwise log ratios from plug-in samples and joint draws
  - variance dial: t = 0 reproduces the plug-in mean, t = 1 the nominal emulator
"""
import numpy as np
import pytest
from scipy.special import logsumexp

from uncprop.methods.surrogate import eup_diagnostics as diag


def _stylized_problem(scale=0.6, n_grid=81, n_traj=200_000, seed=0):
    """
    Stylized log-density emulator on a grid: a bimodal true log density with
    emulator variance profile larger near the secondary mode, squared exponential
    correlation. Returns grid quantities and brute-force EP from n_traj draws.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-4, 4, n_grid)
    h = x[1] - x[0]
    mu = np.logaddexp(-0.5 * ((x + 1.5) / 0.7) ** 2, np.log(0.4) - 0.5 * ((x - 1.8) / 0.9) ** 2)
    sd = scale * (0.3 + np.exp(-0.5 * ((x - 2.0) / 1.0) ** 2))
    corr = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.8) ** 2)
    C = sd[:, None] * corr * sd[None, :]
    L = np.linalg.cholesky(C + 1e-10 * np.eye(n_grid))
    F = mu[None, :] + rng.standard_normal((n_traj, n_grid)) @ L.T

    log_p_mean = mu + np.log(h); log_p_mean -= logsumexp(log_p_mean)
    log_p_eup = mu + 0.5 * sd**2 + np.log(h); log_p_eup -= logsumexp(log_p_eup)
    P = diag.normalize_trajectories(F)
    p_ep = P.mean(axis=0)
    return dict(x=x, h=h, mu=mu, s2=sd**2, C=C, F=F, P=P, p_mean=np.exp(log_p_mean),
                p_eup=np.exp(log_p_eup), p_ep=p_ep, log_p_mean=log_p_mean, log_p_eup=log_p_eup, rng=rng)


@pytest.fixture(scope='module')
def prob():
    return _stylized_problem()


def test_variance_seeking_identity(prob):
    """Proposition 3.1: symmetrized KL equals the change in E[s^2]/2, to 1e-10."""
    out = diag.variance_seeking_index(prob['p_eup'], prob['p_mean'], 0.5 * prob['s2'])
    assert abs(out['identity_err']) < 1e-10
    assert out['index'] > 0


def test_tier0_bound_chain(prob):
    """KL(EP||EUP) <= J <= B_0 = KL(mean||EUP) + E_mean[s^2]/2 <= max s^2 / 2."""
    logZ = diag.log_evidence_from_trajectories(prob['F'], prob['h'])
    log_mean_evidence = logsumexp(prob['mu'] + 0.5 * prob['s2']) + np.log(prob['h'])
    ev = diag.evidence_summaries(logZ, log_mean_evidence=log_mean_evidence)
    J = ev['jensen_gap']
    kl = diag.kl_grid(prob['p_ep'], prob['p_eup'])
    B0 = diag.tier0_bound_logdens(prob['p_mean'], prob['s2'])
    B0_decomp = diag.kl_grid(prob['p_mean'], prob['p_eup']) + 0.5 * np.dot(prob['p_mean'], prob['s2'])
    assert abs(B0 - B0_decomp) < 1e-10
    assert kl <= J + 3 * ev['jensen_gap_se']
    assert J <= B0 + 3 * ev['jensen_gap_se']
    assert B0 <= 0.5 * prob['s2'].max() + 1e-12
    # the all-Monte-Carlo estimate agrees here (well-behaved tilt)
    assert abs(ev['jensen_gap_mc'] - J) < 5 * ev['jensen_gap_mc_se'] + 1e-3


def test_fraction_missing_information_decomposition(prob):
    """Proposition 3.2: total variance of h under the mixture equals within + between."""
    P, x = prob['P'], prob['x']
    out = diag.fraction_missing_information(P, x)
    p_ep = P.mean(axis=0)
    var_ep = np.dot(p_ep, x**2) - np.dot(p_ep, x) ** 2
    assert abs(out['total'] - var_ep) < 1e-10
    assert 0.0 <= out['gamma'] <= 1.0
    # a constant functional carries no information
    out_c = diag.fraction_missing_information(P, np.ones_like(x))
    assert out_c['gamma'] < 1e-8


def test_tier1_small_variance_regime():
    """Theorem 1.1: D_1 ~ KL(EP||EUP) and J_2 ~ J when the emulator variance is small."""
    p = _stylized_problem(scale=0.25, seed=1)
    logZ = diag.log_evidence_from_trajectories(p['F'], p['h'])
    log_mean_evidence = logsumexp(p['mu'] + 0.5 * p['s2']) + np.log(p['h'])
    J = diag.evidence_summaries(logZ, log_mean_evidence=log_mean_evidence)['jensen_gap']
    kl = diag.kl_grid(p['p_ep'], p['p_eup'])
    t1 = diag.tier1_index_logdens(p['p_mean'], p['C'])
    J2 = diag.kl_grid(p['p_mean'], p['p_eup']) + 0.5 * t1['V']
    assert 0.5 < t1['D1'] / kl < 2.0, (t1['D1'], kl)
    assert 0.7 < J2 / J < 1.3, (J2, J)
    # the discrepancy map predicts the sign and size of log(eup/ep) on the bulk
    exact = p['log_p_eup'] - np.log(p['p_ep'])
    w = p['p_mean']
    err = np.sqrt(np.dot(w, (t1['discrepancy_map'] - exact) ** 2))
    size = np.sqrt(np.dot(w, exact**2))
    assert err < 0.5 * size


def test_tier2_recovers_exact_quantities(prob):
    """Algorithm 2.3 with M plug-in cells and K joint draws recovers J, KL and log ratios."""
    rng = prob['rng']
    M, K = 400, 3000
    idx = rng.choice(prob['x'].shape[0], size=M, replace=True, p=prob['p_mean'])
    C_cells = prob['C'][np.ix_(idx, idx)] + 1e-8 * np.eye(M)
    L = np.linalg.cholesky(C_cells)
    F_cells = prob['mu'][idx][None, :] + rng.standard_normal((K, M)) @ L.T
    Delta = F_cells - prob['mu'][idx][None, :]
    exact_log_ratio = prob['log_p_eup'] - np.log(prob['p_ep'])
    t2 = diag.tier2_from_deltas(Delta, exact_log_ratio=exact_log_ratio[idx])

    logZ = diag.log_evidence_from_trajectories(prob['F'], prob['h'])
    log_mean_evidence = logsumexp(prob['mu'] + 0.5 * prob['s2']) + np.log(prob['h'])
    J = diag.evidence_summaries(logZ, log_mean_evidence=log_mean_evidence)['jensen_gap']
    kl = diag.kl_grid(prob['p_ep'], prob['p_eup'])

    assert t2['ess_frac_median'] > 0.3
    assert abs(t2['jensen_gap_hat'] - J) < 0.25 * J + 0.01
    assert abs(t2['kl_ep_eup_hat'] - kl) < 0.35 * kl + 0.005
    assert t2['log_rho_rmse'] < 0.5 * t2['exact_log_rho_rms'] + 0.02
    # pointwise: EP/mean estimate agrees with the brute-force ratio on average
    log_w_exact = np.log(prob['p_ep'][idx]) - prob['log_p_mean'][idx]
    assert np.sqrt(np.mean((t2['log_w_hat'] - log_w_exact) ** 2)) < 0.15


def test_variance_dial_endpoints(prob):
    """t = 0 gives the plug-in mean (zero KL, zero gamma); t = 1 the nominal values."""
    F = prob['F'][:20_000]
    P1 = diag.normalize_trajectories(F)
    mask = prob['x'] > 1.0
    out = diag.variance_dial(F, prob['mu'], prob['p_mean'], prob['x'], mask,
                             t_grid=np.array([0.0, 1.0]), cell_area=prob['h'])
    assert out['kl_mean_ep'][0] < 1e-10 and out['gamma_theta'][0] < 1e-10
    assert abs(out['ep_mass_region'][0] - prob['p_mean'][mask].sum()) < 1e-10
    assert abs(out['kl_mean_ep'][1] - diag.kl_grid(prob['p_mean'], P1.mean(axis=0))) < 1e-10
    assert abs(out['gamma_theta'][1] - diag.fraction_missing_information(P1, prob['x'])['gamma']) < 1e-10


def test_island_threshold():
    """Proposition 5.1: threshold sqrt(2 log((1-p)/p)); the table values of the deep dive."""
    assert abs(diag.island_threshold_sd(1e-3) - 3.72) < 0.01
    assert abs(diag.island_threshold_sd(1e-2) - 3.03) < 0.01
    assert abs(diag.island_threshold_sd(1e-1) - 2.10) < 0.01
    assert diag.island_threshold_sd(0.5) == 0.0
    assert diag.island_threshold_sd(0.9) == 0.0
