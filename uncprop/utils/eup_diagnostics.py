# uncprop/utils/eup_diagnostics.py
"""
Diagnostics quantifying the discrepancy between the expected posterior (EP)
pi^ep = E_nu[pi_star] and the expected unnormalized posterior (EUP)
pi^eup = E_nu[pi_tilde_star] / E_nu[Z_star], and the leverage of the emulator
uncertainty, for grid-based (low-dimensional) experiments.

All functions are pure numpy and operate on:
  - normalized cell masses on a common grid: arrays p of shape (M,) summing to one
    (the `normalize_density_over_grid` convention), or
  - a trajectory matrix F of shape (S, M) of unnormalized log-densities
    log pi_tilde(theta_j; f^{(s)}) of S emulator trajectories at the M grid nodes.

Notation follows the paper: Z_star is the random normalizing constant
(evidence) of a trajectory, nu the emulator law, nu^eup the evidence-tilted
emulator law, and the Jensen gap of the log-evidence is
J = log E_nu[Z_star] - E_nu[log Z_star].
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

LOG_FLOOR = np.log(1e-300)


# -----------------------------------------------------------------------------
# Distances between grid densities
# -----------------------------------------------------------------------------

def kl_grid(p: np.ndarray, q: np.ndarray, floor: float = 1e-300) -> float:
    """
    KL(p || q) = sum_j p_j log(p_j / q_j) for normalized cell masses p, q on a
    common grid. q is floored at `floor` (in log space) so that cells where q
    underflows to zero contribute a large finite penalty rather than infinity;
    cells with p_j = 0 contribute zero.
    """
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    log_q = np.log(np.maximum(q, floor))
    mask = p > 0
    return float(np.sum(p[mask] * (np.log(p[mask]) - log_q[mask])))


def kl_grid_log(logp: np.ndarray, logq: np.ndarray, log_floor: float = LOG_FLOOR) -> float:
    """KL(p || q) from normalized log cell masses; logq floored at `log_floor`."""
    logp = np.asarray(logp, dtype=float).ravel()
    logq = np.maximum(np.asarray(logq, dtype=float).ravel(), log_floor)
    mask = np.isfinite(logp)
    p = np.exp(logp[mask])
    return float(np.sum(p * (logp[mask] - logq[mask])))


def tv_grid(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance 0.5 * sum_j |p_j - q_j| between cell masses."""
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    return float(0.5 * np.sum(np.abs(p - q)))


# -----------------------------------------------------------------------------
# Evidence quantities from trajectories
# -----------------------------------------------------------------------------

def log_evidence_from_trajectories(F: np.ndarray, cell_area: float) -> np.ndarray:
    """
    Per-trajectory log normalizing constant log Z_s = logsumexp_j F_sj + log(cell_area),
    the grid (Riemann-sum) approximation of log int pi_tilde(theta; f^{(s)}) dtheta.
    Returns shape (S,).
    """
    F = np.asarray(F, dtype=float)
    return logsumexp(F, axis=1) + np.log(cell_area)


def evidence_summaries(logZ: np.ndarray,
                       log_mean_evidence: float | None = None) -> dict[str, float]:
    """
    Dispersion summaries of the evidence Z_star from S trajectory values of log Z.

    The all-Monte-Carlo estimate of log E_nu[Z_star] is badly biased downward
    when the evidence is heavy-tailed (small tilt effective sample fraction),
    because E[Z] is dominated by rare trajectories. In the grid experiments
    E_nu[Z_star] is available exactly as the normalizing constant of the
    unnormalized EUP, E_nu[Z_star] = int E_nu[pi_tilde_star(theta)] dtheta; pass its log as
    `log_mean_evidence` and only E_nu[log Z_star] is estimated by Monte Carlo
    (a well-behaved average). Both versions are returned.

    Returns a dict with:
      jensen_gap:        J = log E[Z] - mean_s log Z_s  (>= 0; bounds KL(EP || EUP)),
                         using `log_mean_evidence` if given, else the Monte Carlo log mean_s Z_s
      jensen_gap_se:     standard error of the Monte Carlo part of jensen_gap
                         (sd(log Z)/sqrt(S) if log_mean_evidence is given, else delta method)
      jensen_gap_mc:     the all-Monte-Carlo estimate log mean_s Z_s - mean_s log Z_s
      jensen_gap_mc_se:  its delta-method standard error
      jensen_gap_eup:    J^eup = E_{nu^eup}[log Z] - log E_nu[Z]
                         = sum_s w_s log Z_s - log mean_s Z_s, w_s = Z_s / sum_s Z_s
                         (>= 0; bounds KL(EUP || EP)); Monte Carlo only, and
                         unreliable when tilt_ess_frac is small
      var_log_evidence:  Var_s[log Z_s]
      tilt_ess_frac:     effective sample fraction of the evidence tilt,
                         1 / (1 + cv^2) = (sum_s Z_s)^2 / (S sum_s Z_s^2)
    All quantities are invariant to a common additive shift of log Z.
    """
    logZ = np.asarray(logZ, dtype=float).ravel()
    S = logZ.shape[0]
    shift = np.max(logZ)
    z = np.exp(logZ - shift)                      # Z_s / max Z, in (0, 1]
    mean_z = np.mean(z)
    log_mean_z = np.log(mean_z)

    mean_logZ = np.mean(logZ - shift)
    jensen_gap_mc = log_mean_z - mean_logZ

    # delta method: J = g(mean z, mean log z) with gradient (1/mean z, -1)
    infl = z / mean_z - (logZ - shift)
    jensen_gap_mc_se = np.std(infl, ddof=1) / np.sqrt(S) if S > 1 else np.nan

    if log_mean_evidence is None:
        jensen_gap, jensen_gap_se = jensen_gap_mc, jensen_gap_mc_se
    else:
        jensen_gap = float(log_mean_evidence) - shift - mean_logZ
        jensen_gap_se = np.std(logZ, ddof=1) / np.sqrt(S) if S > 1 else np.nan

    w = z / np.sum(z)
    jensen_gap_eup = np.sum(w * (logZ - shift)) - log_mean_z

    var_log_evidence = np.var(logZ, ddof=1) if S > 1 else 0.0
    tilt_ess_frac = np.sum(z) ** 2 / (S * np.sum(z**2))

    return {
        'jensen_gap': float(jensen_gap),
        'jensen_gap_se': float(jensen_gap_se),
        'jensen_gap_mc': float(jensen_gap_mc),
        'jensen_gap_mc_se': float(jensen_gap_mc_se),
        'jensen_gap_eup': float(jensen_gap_eup),
        'var_log_evidence': float(var_log_evidence),
        'tilt_ess_frac': float(tilt_ess_frac),
    }


def normalize_trajectories(F: np.ndarray) -> np.ndarray:
    """Row-wise normalized cell masses pi(theta_j; f^{(s)}) of shape (S, M)."""
    F = np.asarray(F, dtype=float)
    return np.exp(F - logsumexp(F, axis=1, keepdims=True))


def shape_dispersion(P: np.ndarray, p_ep: np.ndarray) -> float:
    """
    Shape dispersion Delta_shape = ( mean_s TV(pi_s, pi^ep)^2 )^{1/2} in [0, 1],
    from the (S, M) matrix P of normalized trajectory masses and the EP masses.
    """
    P = np.asarray(P, dtype=float)
    p_ep = np.asarray(p_ep, dtype=float).ravel()
    tv = 0.5 * np.sum(np.abs(P - p_ep[None, :]), axis=1)
    return float(np.sqrt(np.mean(tv**2)))


# -----------------------------------------------------------------------------
# Island / collapse indicators and mode counting
# -----------------------------------------------------------------------------

def island_indicator(p_eup: np.ndarray, p_mean: np.ndarray,
                     frac: float = 0.5) -> tuple[float, np.ndarray]:
    """
    Island indicator I_isl: the plug-in mass pi^mean(A) of the smallest set of
    grid cells A holding at least a fraction `frac` of the EUP mass (the cells of
    highest EUP mass). A small value means the EUP concentrates where the
    plug-in mean has negligible mass (the "island" collapse mechanism).

    Returns (I_isl, mask) with `mask` the boolean indicator of A.
    """
    p_eup = np.asarray(p_eup, dtype=float).ravel()
    p_mean = np.asarray(p_mean, dtype=float).ravel()
    order = np.argsort(-p_eup)
    cum = np.cumsum(p_eup[order])
    k = int(np.searchsorted(cum, frac * cum[-1], side='left')) + 1
    mask = np.zeros(p_eup.shape[0], dtype=bool)
    mask[order[:k]] = True
    return float(np.sum(p_mean[mask])), mask


def count_modes(p: np.ndarray, rel_height: float = 0.05) -> int:
    """
    Number of local maxima of the grid density `p` whose height exceeds
    `rel_height` times the global maximum. Grid endpoints count as local maxima
    if they exceed their single neighbor.
    """
    p = np.asarray(p, dtype=float).ravel()
    if p.shape[0] < 2:
        return int(p.shape[0])
    padded = np.concatenate([[-np.inf], p, [-np.inf]])
    left, mid, right = padded[:-2], padded[1:-1], padded[2:]
    is_max = (mid > left) & (mid >= right)
    return int(np.sum(is_max & (mid > rel_height * np.max(p))))


# -----------------------------------------------------------------------------
# Tier 0 / Tier 1 diagnostics for GP log-density emulators
#   (plug-in posterior and emulator covariance only; no trajectories)
# -----------------------------------------------------------------------------

def tier0_bound_logdens(p_mean: np.ndarray, s2: np.ndarray) -> float:
    """
    Tier 0 plug-in bound B_0 = log E_{pi^mean}[exp(s_star^2 / 2)] on the Jensen gap
    J (and hence on KL(EP || EUP)) for a GP log-density emulator, evaluated in
    log space from the plug-in cell masses `p_mean` and emulator variance `s2`.
    """
    p_mean = np.asarray(p_mean, dtype=float).ravel()
    s2 = np.asarray(s2, dtype=float).ravel()
    mask = p_mean > 0
    return float(logsumexp(np.log(p_mean[mask]) + 0.5 * s2[mask]))


def tier1_index_logdens(p_mean: np.ndarray, C: np.ndarray) -> dict:
    """
    Tier 1 first-order quantities for a GP log-density emulator with covariance
    matrix `C` (M x M) on the grid and plug-in masses `p_mean`:
      cbar_j = sum_k C_jk p_mean_k           (posterior-averaged covariance)
      V      = sum_j p_mean_j cbar_j          (variance of the plug-in-averaged emulator)
      D1     = 0.5 * sum_j p_mean_j (cbar_j - V)^2   (first-order KL(EP || EUP))
      discrepancy_map_j = cbar_j - V          (first-order log(pi^eup / pi^ep))
    Returns a dict with these entries ('cbar', 'V', 'D1', 'discrepancy_map').
    """
    p_mean = np.asarray(p_mean, dtype=float).ravel()
    C = np.asarray(C, dtype=float)
    cbar = C @ p_mean
    V = float(np.dot(p_mean, cbar))
    D1 = 0.5 * float(np.dot(p_mean, (cbar - V) ** 2))
    return {'cbar': cbar, 'V': V, 'D1': D1, 'discrepancy_map': cbar - V}


def leverage_maps_logdens(s2: np.ndarray, cbar: np.ndarray) -> dict:
    """
    First-order leverage maps of Theorem 1.1 (follow-up log) for a GP
    log-density emulator, up to additive constants:
      EUP: log(pi^eup / pi^mean) ~ s2 / 2
      EP : log(pi^ep  / pi^mean) ~ (s2 - 2 cbar) / 2
    """
    s2 = np.asarray(s2, dtype=float).ravel()
    cbar = np.asarray(cbar, dtype=float).ravel()
    return {'leverage_map_eup': 0.5 * s2, 'leverage_map_ep': 0.5 * (s2 - 2.0 * cbar)}


# -----------------------------------------------------------------------------
# Tier 2: sample-based trajectory diagnostic (Algorithm 2.3 of the follow-up log)
# -----------------------------------------------------------------------------

def tier2_from_deltas(Delta: np.ndarray,
                      exact_log_ratio: np.ndarray | None = None) -> dict:
    """
    Sample-based trajectory diagnostic from the matrix
        Delta[k, i] = log pi_tilde(theta_i | f^(k)) - log pi_tilde(theta_i | mu_star),
    where theta_1..M are plug-in posterior samples and f^(1..K) joint emulator
    draws at those points. All averages are importance-sampling estimates
    relative to the plug-in posterior (Proposition 2.2). Computed in log space.

    Returns a dict with:
      jensen_gap_hat, var_log_evidence_hat, tilt_ess_frac_hat   (from z_hat_k)
      kl_ep_eup_hat            -(1/M) sum_i w_hat_i log rho_hat_i
      ess_frac_median          median_k ESS_k / M  (reliability indicator)
      log_w_hat, log_u_hat, log_rho_hat   (M,) estimated log ratios
                               pi^ep/pi^mean, pi^eup/pi^mean, pi^eup/pi^ep at the samples
      log_z_hat                (K,) log evidence ratios Z(f^(k)) / Z(mu_star)
      log_rho_rmse             RMS error of log_rho_hat against `exact_log_ratio`
                               (if given, the exact log(pi^eup / pi^ep) at the samples)
    """
    Delta = np.asarray(Delta, dtype=float)
    K, M = Delta.shape

    # log z_hat_k = log mean_i exp(Delta_ki); ESS_k = (sum_i e^D)^2 / sum_i e^{2D}
    log_z = logsumexp(Delta, axis=1) - np.log(M)                      # (K,)
    log_ess = 2.0 * logsumexp(Delta, axis=1) - logsumexp(2.0 * Delta, axis=1)
    ess_frac = np.exp(log_ess) / M

    ev = evidence_summaries(log_z)

    # pointwise ratios at the samples
    log_w = logsumexp(Delta - log_z[:, None], axis=0) - np.log(K)     # EP / mean
    log_mean_z = logsumexp(log_z) - np.log(K)
    log_u = logsumexp(Delta, axis=0) - np.log(K) - log_mean_z         # EUP / mean
    log_rho = log_u - log_w                                           # EUP / EP
    kl_hat = -float(np.mean(np.exp(log_w) * log_rho))

    out = {
        'jensen_gap_hat': ev['jensen_gap'],
        'var_log_evidence_hat': ev['var_log_evidence'],
        'tilt_ess_frac_hat': ev['tilt_ess_frac'],
        'kl_ep_eup_hat': kl_hat,
        'ess_frac_median': float(np.median(ess_frac)),
        'log_w_hat': log_w,
        'log_u_hat': log_u,
        'log_rho_hat': log_rho,
        'log_z_hat': log_z,
    }
    if exact_log_ratio is not None:
        err = log_rho - np.asarray(exact_log_ratio, dtype=float).ravel()
        out['log_rho_rmse'] = float(np.sqrt(np.mean(err**2)))
        out['exact_log_rho_rms'] = float(np.sqrt(np.mean(np.asarray(exact_log_ratio, dtype=float) ** 2)))
    return out


# -----------------------------------------------------------------------------
# Leverage: fraction of missing information, variance-seeking index
# -----------------------------------------------------------------------------

def fraction_missing_information(P: np.ndarray, h: np.ndarray) -> dict:
    """
    Rubin-type variance decomposition of Proposition 3.2 for the functional h
    over the population of normalized trajectory masses P (S x M):
        Var_ep[h] = mean_s Var_{pi_s}[h] + Var_s[E_{pi_s} h]
    with gamma_h = between / total. Returns a dict with 'gamma', 'between',
    'within', 'total' and 'sd_between' (= sd_s[E_{pi_s} h], the second-order
    uncertainty of the reported expectation).
    """
    P = np.asarray(P, dtype=float)
    h = np.asarray(h, dtype=float).ravel()
    m = P @ h                                    # (S,) per-trajectory means
    v = P @ h**2 - m**2                          # (S,) per-trajectory variances
    within = float(np.mean(v))
    between = float(np.var(m))                   # population variance over trajectories
    total = within + between
    gamma = between / total if total > 0 else 0.0
    return {'gamma': float(gamma), 'between': between, 'within': within,
            'total': total, 'sd_between': float(np.sqrt(between))}


def variance_seeking_index(p_eup: np.ndarray, p_mean: np.ndarray, g: np.ndarray) -> dict:
    """
    EUP displacement of Proposition 3.1: with pi^eup ∝ pi^mean e^g,
        KL(eup || mean) + KL(mean || eup) = E_eup[g] - E_mean[g].
    For a GP log-density emulator g = s_star^2 / 2 and the right-hand side is half
    the increase in mean predictive variance ("variance-seeking index"). Returns
    both sides and their difference (an exact identity; the difference checks
    the numerics).
    """
    p_eup = np.asarray(p_eup, dtype=float).ravel()
    p_mean = np.asarray(p_mean, dtype=float).ravel()
    g = np.asarray(g, dtype=float).ravel()
    index = float(np.dot(p_eup, g) - np.dot(p_mean, g))
    sym_kl = kl_grid(p_eup, p_mean) + kl_grid(p_mean, p_eup)
    return {'index': index, 'sym_kl': float(sym_kl), 'identity_err': float(index - sym_kl)}


# -----------------------------------------------------------------------------
# Island threshold (Proposition 5.1 of the deep dive) and variance dial
# -----------------------------------------------------------------------------

def island_threshold_sd(p: float) -> float:
    """
    Predictive standard deviation above which a region of plug-in mass p < 1/2
    becomes the EUP majority: s* = sqrt(2 log((1 - p) / p)). Returns 0 if p >= 1/2.
    """
    p = float(np.clip(p, 1e-300, 1.0))
    return float(np.sqrt(2.0 * np.log((1.0 - p) / p))) if p < 0.5 else 0.0


def variance_dial(F: np.ndarray, mu: np.ndarray, p_mean: np.ndarray, theta: np.ndarray,
                  region_mask: np.ndarray, t_grid: np.ndarray, cell_area: float) -> dict:
    """
    Variance-dial curves (follow-up log, Section 3.4) for a GP log-density
    emulator: rescale the trajectories F (S x M) about the emulator mean `mu` by
    sqrt(t) and recompute, for each t, KL(pi^mean || pi^ep_t), the fraction of
    missing information gamma_theta(t), the EP mass of `region_mask`, and the
    Jensen gap J_t (Monte Carlo, from the rescaled trajectories).
    """
    F = np.asarray(F, dtype=float)
    mu = np.asarray(mu, dtype=float).ravel()
    p_mean = np.asarray(p_mean, dtype=float).ravel()
    theta = np.asarray(theta, dtype=float).ravel()
    region_mask = np.asarray(region_mask, dtype=bool).ravel()
    t_grid = np.asarray(t_grid, dtype=float).ravel()

    kl_mean_ep, gamma, ep_mass, jgap = [], [], [], []
    for t in t_grid:
        Ft = mu[None, :] + np.sqrt(t) * (F - mu[None, :])
        Pt = normalize_trajectories(Ft)
        p_ep_t = Pt.mean(axis=0)
        kl_mean_ep.append(kl_grid(p_mean, p_ep_t))
        gamma.append(fraction_missing_information(Pt, theta)['gamma'])
        ep_mass.append(float(p_ep_t[region_mask].sum()))
        jgap.append(evidence_summaries(log_evidence_from_trajectories(Ft, cell_area))['jensen_gap'])

    return {'t': t_grid, 'kl_mean_ep': np.array(kl_mean_ep), 'gamma_theta': np.array(gamma),
            'ep_mass_region': np.array(ep_mass), 'jensen_gap_mc': np.array(jgap)}
