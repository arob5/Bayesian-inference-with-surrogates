# experiments/eup_vs_ep/experiment.py
"""
Replicate of the frequency-estimation experiment (the paper's first experiment).

Each replicate draws theta0 ~ pi_0 and data y, samples a design of N inputs,
fits one of three surrogates ('loglik', 'clip', 'fwd') to that design, and
computes on a 1-D grid the exact posterior pi, the plug-in mean pi^mean, the
expected unnormalized posterior pi^eup, and the expected posterior pi^ep (the
average of normalized trajectory draws). It then records coverage curves against
the exact posterior, the realized EP-EUP gaps, the exact evidence quantities
(Jensen gap J, etc.) from the trajectories, and the island/collapse indicators.

Pairing: the inverse problem key and the design key are derived from the
replicate key before any dependence on the surrogate tag, so replicate i has the
same theta0, y and design inputs in every arm.
"""
from pathlib import Path
from typing import Any
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np
from scipy.special import logsumexp
import jax.numpy as jnp
import jax.random as jr

from uncprop.utils.types import PRNGKey
from uncprop.utils.experiment import Replicate
from uncprop.methods.probability.grid import (
    Grid,
    DensityComparisonGrid,
    get_grid_coverage_mask,
    normalize_density_over_grid,
)
from uncprop.methods.surrogate_inference.grid import estimate_ep_grid
from uncprop.utils.plot import trajectory_band_stats
from uncprop.methods.surrogate import eup_diagnostics as diag
from uncprop.problems.angular_frequency.inverse_problem import (
    FREQUENCY_DEFAULT_SETTINGS,
    generate_frequency_inv_prob_rep,
)
from uncprop.problems.angular_frequency.emulator import (
    SURROGATE_TAGS,
    construct_frequency_design,
    log_density_design,
    fit_frequency_surrogate,
    sample_log_density_trajectories,
)

DIST_NAMES = ('exact', 'mean', 'eup', 'ep')
DEFAULT_HPD_PROBS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


class FrequencyReplicate(Replicate):
    """
    Replicate in the frequency experiment:
        - draws theta0 and y (World D), and a uniform design of n_design inputs
        - fits the surrogate selected by `surrogate_tag` to that design
        - computes exact / plug-in mean / EUP / EP on a 1-D grid and the
          diagnostics of the experiment spec (Sections 5.1-5.3, 5.7)
    """

    _DEFAULT_SURROGATE_SETTINGS = MappingProxyType({
        'jitter': 0.0,
        'verbose': False,
    })

    def __init__(self,
                 key: PRNGKey,
                 out_dir: Path,
                 n_design: int,
                 surrogate_tag: str,
                 n_grid: int = 601,
                 inverse_problem_settings: Mapping[str, Any] | None = None,
                 surrogate_settings: Mapping[str, Any] | None = None,
                 **kwargs):

        if surrogate_tag not in SURROGATE_TAGS:
            raise ValueError(f'Invalid surrogate tag {surrogate_tag}; expected one of {SURROGATE_TAGS}')

        # Keys: `key` is the replicate key; the Experiment framework derives the
        # run key as jr.split(key)[1], so setup keys are derived from jr.split(key)[0].
        # The inverse problem and design keys do not depend on the surrogate tag.
        key_setup, _ = jr.split(key)
        key_inv_prob, key_design = jr.split(key_setup)

        self.inverse_problem_settings = {
            **FREQUENCY_DEFAULT_SETTINGS,
            **(inverse_problem_settings or {}),
        }
        self.surrogate_settings = {
            **self._DEFAULT_SURROGATE_SETTINGS,
            **(surrogate_settings or {}),
        }

        # exact inverse problem (shared across arms)
        posterior, theta0, y = generate_frequency_inv_prob_rep(key=key_inv_prob,
                                                               **self.inverse_problem_settings)
        design_fwd = construct_frequency_design(key=key_design,
                                               posterior=posterior,
                                               n_design=n_design)

        # surrogate for this arm
        posterior_surrogate, fit_info = fit_frequency_surrogate(posterior=posterior,
                                                                design_fwd=design_fwd,
                                                                surrogate_tag=surrogate_tag,
                                                                **self.surrogate_settings)

        # grid for grid-based metrics
        grid = Grid(low=posterior.support[0],
                    high=posterior.support[1],
                    n_points_per_dim=[n_grid],
                    dim_names=posterior.prior.par_names)

        self.key = key
        self.n_design = n_design
        self.surrogate_tag = surrogate_tag
        self.posterior = posterior
        self.theta0 = theta0
        self.y = y
        self.design_fwd = design_fwd
        self.design_log_dens = log_density_design(posterior, design_fwd)
        self.posterior_surrogate = posterior_surrogate
        self.fit_info = fit_info
        self.grid = grid
        self.surrogate_pred = posterior_surrogate.surrogate.predict(grid.flat_grid, include_nugget=True)

    @property
    def design(self):
        """The design actually used to fit this arm's GP (inputs shared across arms)."""
        return self.posterior_surrogate.surrogate.design

    def __call__(self,
                 key: PRNGKey,
                 out_dir: Path,
                 n_traj: int = 4000,
                 hpd_probs: tuple[float, ...] = DEFAULT_HPD_PROBS,
                 hit_prob: float = 0.9,
                 island_frac: float = 0.5,
                 collapse_threshold: float = 1e-2,
                 mode_rel_height: float = 0.05,
                 band_prob: float = 0.95,
                 tier2: Mapping[str, int] | None = None,
                 illustrative: bool = False,
                 n_save_traj: int = 200,
                 dial_t_grid: tuple[float, ...] = tuple(np.round(np.arange(0.0, 1.51, 0.1), 2)),
                 **kwargs):
        """
        Run the replicate. Saves to `out_dir`:
            grid_densities.npz  unnormalized log densities of exact/mean/eup/ep on the
                                grid (ep is the log of normalized cell masses, as in VSEM),
                                plus the emulator mean `mu` and variance `s2` on the grid
            coverage.npz        HPD coverage of exact by mean/eup/ep at `hpd_probs`
            diagnostics.npz     scalar diagnostics (see `_compute_diagnostics`)
            rep_summary.npz     trajectory quantile bands for per-replicate plots
            setup_info.npz      theta0, y, design, fitted hyperparameters
            grid_info.npz       grid specification
            maps.npz            (illustrative replicates only) discrepancy and leverage maps,
                                exact log ratios, Tier 2 pointwise estimates, variance-dial curves
            trajectories.npz    (illustrative replicates only) first n_save_traj trajectories

        `tier2` holds the sample sizes of the Tier 2 diagnostic: M plug-in samples
        (grid cells drawn with replacement from pi^mean) and K joint emulator draws.
        """
        out_dir = Path(out_dir)
        key_ep, key_tier2 = jr.split(key)
        tier2 = {'M': 400, 'K': 3000, **(tier2 or {})}
        x = self.grid.flat_grid
        cell_area = self.grid.cell_area
        surr = self.posterior_surrogate

        # --- grid densities ---
        F = sample_log_density_trajectories(key_ep, surr, x, n_traj, include_nugget=True)   # (S, M)
        log_dens_grid = {
            'exact': self.posterior.log_density(x).ravel(),
            'mean': surr.expected_surrogate_approx(include_nugget=True).log_density(x).ravel(),
            'eup': surr.expected_density_approx(include_nugget=True).log_density(x).ravel(),
            'ep': estimate_ep_grid(F, cell_area=cell_area).ravel(),
        }
        density_comparison = DensityComparisonGrid(grid=self.grid, log_dens_grid=log_dens_grid)
        log_p = density_comparison.log_dens_norm_grid   # normalized log cell masses

        # --- coverage of exact posterior by HPD regions of the approximations ---
        probs = jnp.asarray(hpd_probs)
        log_coverage, probs, _, other = density_comparison.calc_coverage(baseline='exact', probs=probs)

        # --- scalar diagnostics ---
        diagnostics = self._compute_diagnostics(F=F, log_p=log_p, log_dens_grid=log_dens_grid,
                                                cell_area=cell_area,
                                                hit_prob=hit_prob, island_frac=island_frac,
                                                collapse_threshold=collapse_threshold,
                                                mode_rel_height=mode_rel_height)
        diagnostics['n_traj'] = n_traj

        # --- Tier 0/1 (log-density arms), Tier 2 (all arms), leverage, island threshold ---
        maps = {}
        diagnostics.update(self._compute_tier_diagnostics(key_tier2, F, log_p, log_dens_grid,
                                                          cell_area, tier2, maps))

        # --- variance-dial curves (illustrative replicates, log-density GP only) ---
        if illustrative and self.surrogate_tag == 'loglik':
            island_mask = maps['island_mask']
            dial = diag.variance_dial(F=np.asarray(F), mu=np.asarray(self.surrogate_pred.mean).ravel(),
                                      p_mean=np.exp(np.asarray(log_p['mean'])),
                                      theta=np.asarray(x).ravel(), region_mask=island_mask,
                                      t_grid=np.asarray(dial_t_grid), cell_area=cell_area)
            maps.update({f'dial_{k}': v for k, v in dial.items()})

        # --- trajectory summaries for per-replicate plots ---
        rep_summary = self._summarize_trajectories(F, cell_area, band_prob)

        # --- save ---
        pred = self.surrogate_pred
        jnp.savez(out_dir / 'grid_densities.npz',
                  **log_dens_grid,
                  mu=jnp.atleast_2d(pred.mean),
                  s2=jnp.atleast_2d(pred.variance))
        jnp.savez(out_dir / 'coverage.npz',
                  log_coverage=log_coverage, probs=probs, dist_names=other)
        jnp.savez(out_dir / 'diagnostics.npz',
                  **{k: jnp.asarray(v) for k, v in diagnostics.items()})
        jnp.savez(out_dir / 'rep_summary.npz', **rep_summary)
        jnp.savez(out_dir / 'grid_info.npz',
                  low=self.grid.low, high=self.grid.high,
                  n_points_per_dim=self.grid.n_points_per_dim,
                  dim_names=self.grid.dim_names)
        jnp.savez(out_dir / 'setup_info.npz',
                  surrogate_tag=self.surrogate_tag,
                  n_design=self.n_design,
                  theta0=self.theta0, y=self.y,
                  t_obs=jnp.asarray(self.inverse_problem_settings['t_obs']),
                  sigma=self.inverse_problem_settings['sigma'],
                  design_x=self.design_fwd.X,
                  design_y_fwd=self.design_fwd.y,
                  design_y_log_dens=self.design_log_dens.y.ravel(),
                  **{f'gp_{k}': v for k, v in self.fit_info.items()})
        if illustrative:
            jnp.savez(out_dir / 'maps.npz', **{k: np.asarray(v) for k, v in maps.items()})
            jnp.savez(out_dir / 'trajectories.npz', F=F[:n_save_traj])

        return None

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _compute_diagnostics(self, F, log_p, log_dens_grid, cell_area, hit_prob, island_frac,
                             collapse_threshold, mode_rel_height) -> dict[str, float]:
        """Scalar diagnostics of the spec, Sections 5.1-5.3 and 5.7 (Phase 1 subset)."""
        p = {nm: np.asarray(jnp.exp(log_p[nm])) for nm in DIST_NAMES}
        logp = {nm: np.asarray(log_p[nm]) for nm in DIST_NAMES}
        F_np = np.asarray(F)
        d: dict[str, float] = {}

        # 5.1 hit indicators and HPD widths at level hit_prob
        theta0 = float(self.theta0[0])
        idx0 = int(np.argmin(np.abs(np.asarray(self.grid.flat_grid).ravel() - theta0)))
        for nm in DIST_NAMES:
            mask = np.asarray(get_grid_coverage_mask(log_p[nm], probs=jnp.array([hit_prob])))[0, 0]
            d[f'hit_{nm}'] = float(mask[idx0])
            d[f'hpd_width_{nm}'] = float(mask.sum() * cell_area)

        # 5.2 realized gaps
        d['tv_ep_eup'] = diag.tv_grid(p['ep'], p['eup'])
        d['kl_ep_eup'] = diag.kl_grid_log(logp['ep'], logp['eup'])
        d['kl_eup_ep'] = diag.kl_grid_log(logp['eup'], logp['ep'])
        d['kl_mean_ep'] = diag.kl_grid_log(logp['mean'], logp['ep'])
        d['kl_mean_eup'] = diag.kl_grid_log(logp['mean'], logp['eup'])
        for nm in ('mean', 'eup', 'ep'):
            d[f'tv_exact_{nm}'] = diag.tv_grid(p['exact'], p[nm])

        # 5.3 evidence quantities. E_nu[Z_star] is the normalizing constant of the
        # unnormalized EUP (closed form on the grid); E_nu[log Z_star] is Monte Carlo.
        logZ = diag.log_evidence_from_trajectories(F_np, cell_area)
        log_mean_evidence = float(logsumexp(np.asarray(log_dens_grid['eup'])) + np.log(cell_area))
        d.update(diag.evidence_summaries(logZ, log_mean_evidence=log_mean_evidence))
        d['log_mean_evidence'] = log_mean_evidence
        d['shape_dispersion'] = diag.shape_dispersion(diag.normalize_trajectories(F_np), p['ep'])

        # 5.7 island indicator, collapse flag, number of exact modes
        island, _ = diag.island_indicator(p['eup'], p['mean'], frac=island_frac)
        d['island_indicator'] = island
        d['collapse'] = float(island < collapse_threshold)
        d['n_modes_exact'] = float(diag.count_modes(p['exact'], rel_height=mode_rel_height))

        # emulator variance summaries on the grid
        s2 = np.asarray(jnp.atleast_2d(self.surrogate_pred.variance))   # (q, M)
        d['max_s2'] = float(s2.max())
        d['mean_s2_plugin'] = float(np.sum(p['mean'][None, :] * s2, axis=1).max())

        return d

    def _compute_tier_diagnostics(self, key, F, log_p, log_dens_grid, cell_area, tier2, maps) -> dict[str, float]:
        """
        Spec Sections 5.4-5.7: Tier 0 bound and Tier 1 index (log-density arms), the
        Tier 2 sample-based diagnostic, the fraction of missing information, the
        variance-seeking index with its identity check, and the island threshold
        check. Pointwise maps are written into `maps` (saved for illustrative reps).
        """
        x = np.asarray(self.grid.flat_grid).ravel()
        p = {nm: np.exp(np.asarray(log_p[nm])) for nm in DIST_NAMES}
        logp = {nm: np.asarray(log_p[nm]) for nm in DIST_NAMES}
        F_np = np.asarray(F)
        P = diag.normalize_trajectories(F_np)
        d: dict[str, float] = {}
        is_logdens = self.surrogate_tag in ('loglik', 'clip')

        exact_log_ratio = logp['eup'] - np.maximum(logp['ep'], diag.LOG_FLOOR)   # log(pi^eup / pi^ep)
        maps['exact_log_ratio_eup_ep'] = exact_log_ratio
        maps['exact_log_ratio_ep_mean'] = logp['ep'] - logp['mean']
        maps['exact_log_ratio_eup_mean'] = logp['eup'] - logp['mean']

        # 5.4 Tier 0 / Tier 1 from the (unclipped) GP variance and covariance on the grid
        if is_logdens:
            s2 = np.asarray(self.surrogate_pred.variance).ravel()
            C = np.asarray(self.surrogate_pred.cov)[0]                    # (M, M), single output
            d['tier0_B0'] = diag.tier0_bound_logdens(p['mean'], s2)
            t1 = diag.tier1_index_logdens(p['mean'], C)
            d['tier1_V'] = t1['V']
            d['tier1_D1'] = t1['D1']
            d['jensen_gap_hat2'] = diag.kl_grid_log(logp['mean'], logp['eup']) + 0.5 * t1['V']
            d['half_max_s2'] = 0.5 * float(s2.max())
            maps['discrepancy_map'] = t1['discrepancy_map']
            maps.update(diag.leverage_maps_logdens(s2, t1['cbar']))
        else:
            for k in ('tier0_B0', 'tier1_V', 'tier1_D1', 'jensen_gap_hat2', 'half_max_s2'):
                d[k] = np.nan

        # 5.5 Tier 2: M plug-in cells, K joint emulator draws at those cells
        key_cells, key_draws = jr.split(key)
        M, K = int(tier2['M']), int(tier2['K'])
        idx = np.asarray(jr.choice(key_cells, a=self.grid.n_points, shape=(M,), p=jnp.asarray(p['mean']), replace=True))
        x_cells = self.grid.flat_grid[idx]
        F_cells = np.asarray(sample_log_density_trajectories(key_draws, self.posterior_surrogate, x_cells, K,
                                                             include_nugget=True))
        Delta = F_cells - np.asarray(log_dens_grid['mean'])[idx][None, :]
        t2 = diag.tier2_from_deltas(Delta, exact_log_ratio=exact_log_ratio[idx])
        for k in ('jensen_gap_hat', 'var_log_evidence_hat', 'tilt_ess_frac_hat', 'kl_ep_eup_hat',
                  'ess_frac_median', 'log_rho_rmse', 'exact_log_rho_rms'):
            d[f'tier2_{k}'] = t2[k]
        maps['tier2_cells'] = idx
        for k in ('log_w_hat', 'log_u_hat', 'log_rho_hat'):
            maps[f'tier2_{k}'] = t2[k]

        # 5.6 leverage: fraction of missing information for theta and for 1_A (A = exact 90% HPD)
        fmi_theta = diag.fraction_missing_information(P, x)
        d['gamma_theta'] = fmi_theta['gamma']
        d['sd_between_theta'] = fmi_theta['sd_between']
        hpd_exact = np.asarray(get_grid_coverage_mask(log_p['exact'], probs=jnp.array([0.9])))[0, 0]
        fmi_A = diag.fraction_missing_information(P, hpd_exact.astype(float))
        d['gamma_hpd90'] = fmi_A['gamma']
        d['sd_between_hpd90'] = fmi_A['sd_between']
        maps['hpd90_exact_mask'] = hpd_exact

        # variance-seeking index: g = log(unnormalized eup) - log(unnormalized mean), = s2/2 for arm A
        g = np.asarray(log_dens_grid['eup']) - np.asarray(log_dens_grid['mean'])
        vs = diag.variance_seeking_index(p['eup'], p['mean'], g)
        d['var_seeking_index'] = vs['index']
        d['sym_kl_eup_mean'] = vs['sym_kl']
        d['leverage_identity_err'] = vs['identity_err']

        # 5.7 island threshold check and EP mass budget on the collapse region
        island, island_mask = diag.island_indicator(p['eup'], p['mean'], frac=0.5)
        maps['island_mask'] = island_mask
        s2_all = np.atleast_2d(np.asarray(self.surrogate_pred.variance))     # (q, M)
        j_mode = int(np.argmax(p['eup']))
        d['eup_mode_sd'] = float(np.sqrt(s2_all[:, j_mode].max()))
        d['island_threshold_sd'] = diag.island_threshold_sd(island)
        d['above_island_threshold'] = float(d['eup_mode_sd'] > d['island_threshold_sd'])
        d['ep_mass_island'] = float(p['ep'][island_mask].sum())
        d['eup_mass_island'] = float(p['eup'][island_mask].sum())
        d['exact_mass_island'] = float(p['exact'][island_mask].sum())

        return d

    def _summarize_trajectories(self, F, cell_area, band_prob) -> dict:
        """Pointwise quantile bands of the trajectories for the per-replicate plots."""
        stats_log = trajectory_band_stats(F, transform=None, interval_prob=band_prob)
        log_post_traj, _ = normalize_density_over_grid(F, cell_area=cell_area)
        stats_post = trajectory_band_stats(log_post_traj - jnp.log(cell_area),
                                           transform='exp', interval_prob=band_prob)
        x = self.grid.flat_grid
        lik = self.posterior.likelihood
        if self.surrogate_tag == 'fwd':
            target_true = lik.forward(x)                                 # (M, P)
            # The forward-model surrogate's log density carries the Gaussian
            # normalizing constant that the constant-free exact log-likelihood
            # omits; plots of unnormalized quantities add this shift to the exact.
            exact_log_dens_shift = -0.5 * lik.forward_model.dim_obs * jnp.log(2 * jnp.pi * lik.noise_sd**2)
        else:
            target_true = self.posterior.log_density(x).reshape(-1, 1)   # (M, 1)
            exact_log_dens_shift = 0.0
        log_dens_upper_bound = lik.log_density_upper_bound(x) + self.posterior.prior.log_density(x)

        return {
            'band_prob': band_prob,
            'exact_log_dens_shift': exact_log_dens_shift,
            'log_dens_upper_bound': log_dens_upper_bound,
            'traj_logdens_mean': stats_log['mean'],
            'traj_logdens_lower': stats_log['lower'],
            'traj_logdens_upper': stats_log['upper'],
            'traj_post_logmean': stats_post['mean'],
            'traj_post_lower': stats_post['lower'],
            'traj_post_upper': stats_post['upper'],
            'target_true': target_true,
        }
