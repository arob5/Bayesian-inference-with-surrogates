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
