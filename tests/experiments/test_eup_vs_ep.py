"""
Minimal viable test for the frequency-estimation experiment pipeline.

Runs one replicate of each surrogate arm ('loglik', 'clip', 'fwd') at reduced
scale (N = 4, grid 101, 200 trajectories, Tier 2 with M = 50, K = 200) to verify
the experiment code works end to end and that the arms are paired (same theta0,
data and design). The identities behind the diagnostics are tested separately in
tests/test_eup_diagnostics.py.
This does NOT run the full paper experiment — see experiments/eup_vs_ep/runner.py.
"""
from jax import config
config.update('jax_enable_x64', True)

import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import jax.numpy as jnp
import jax.random as jr

# Import experiment.py by path to avoid module name collisions
REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "frequency_experiment", REPO_ROOT / "experiments" / "eup_vs_ep" / "experiment.py")
_freq_exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_freq_exp)
FrequencyReplicate = _freq_exp.FrequencyReplicate

from uncprop.utils.experiment import Experiment
from uncprop.methods.surrogate import eup_diagnostics as diag

TAGS = ('loglik', 'clip', 'fwd')
N_GRID = 101


def test_paired_arms_share_setup():
    """The three arms built from the same replicate key share theta0, y and the design inputs."""
    key = jr.key(42)
    reps = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        for tag in TAGS:
            reps[tag] = FrequencyReplicate(key=key, out_dir=Path(tmp_dir), n_design=4,
                                           surrogate_tag=tag, n_grid=N_GRID)

    ref = reps['loglik']
    for tag in TAGS:
        r = reps[tag]
        assert jnp.allclose(r.theta0, ref.theta0), f'theta0 differs for arm {tag}'
        assert jnp.allclose(r.y, ref.y), f'data differ for arm {tag}'
        assert jnp.allclose(r.design.X, ref.design.X), f'design inputs differ for arm {tag}'
        assert r.design.X.shape == (4, 1)

    # loglik and clip use the same GP fit
    for k in ('lengthscale', 'variance', 'obs_sd', 'mean_const'):
        assert jnp.allclose(reps['loglik'].fit_info[k], reps['clip'].fit_info[k]), \
            f'loglik and clip hyperparameter {k} differ'

    # forward-model design has one output column per observation time
    assert reps['fwd'].design.y.shape == (4, 3)
    assert reps['loglik'].design.y.shape == (4, 1)
    assert jnp.all(reps['loglik'].design.y <= reps['loglik'].posterior.prior.log_density(reps['loglik'].design.X)[:, None] + 1e-10), \
        'log-density design outputs exceed the upper bound'


def test_frequency_experiment_one_rep_each_arm():
    """Full pipeline through the Experiment framework, one replicate per arm."""
    key = jr.key(42)

    def subdir_name_fn(setup_kw, run_kw):
        return f'{setup_kw["surrogate_tag"]}_N{setup_kw["n_design"]}'

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir) / 'frequency_test'
        diags = {}

        for tag in TAGS:
            experiment = Experiment(name='frequency_test', num_reps=1, base_out_dir=out_dir,
                                    base_key=key, Replicate=FrequencyReplicate,
                                    subdir_name_fn=subdir_name_fn)
            results, failed_reps, skipped_reps = experiment(
                setup_kwargs={'n_grid': N_GRID, 'n_design': 4, 'surrogate_tag': tag},
                run_kwargs={'n_traj': 200, 'tier2': {'M': 50, 'K': 200}, 'illustrative': True},
            )
            assert len(failed_reps) == 0, f'Replicate failed for arm {tag}: {results}'
            assert results[0] is None

            rep_dir = out_dir / f'{tag}_N4' / 'rep0'
            for fname in ('grid_densities.npz', 'coverage.npz', 'diagnostics.npz',
                          'rep_summary.npz', 'setup_info.npz', 'grid_info.npz',
                          'maps.npz', 'trajectories.npz'):
                assert (rep_dir / fname).exists(), f'{fname} not saved for arm {tag}'

            # densities on the grid: all finite except possibly -inf, EP normalized
            dens = dict(jnp.load(rep_dir / 'grid_densities.npz'))
            for nm in ('exact', 'mean', 'eup', 'ep'):
                assert dens[nm].shape == (N_GRID,), f'{nm} grid density has shape {dens[nm].shape}'
                assert not jnp.any(jnp.isnan(dens[nm])), f'{nm} grid density has NaNs'
            assert jnp.isclose(jnp.sum(jnp.exp(dens['ep'])), 1.0), 'EP cell masses do not sum to one'
            q = 3 if tag == 'fwd' else 1
            assert dens['mu'].shape == (q, N_GRID) and dens['s2'].shape == (q, N_GRID)
            assert jnp.all(dens['s2'] > 0)

            cov = dict(jnp.load(rep_dir / 'coverage.npz'))
            assert cov['log_coverage'].shape == (3, len(cov['probs']))
            assert jnp.all(cov['log_coverage'] <= 1e-10), 'coverage exceeds one'

            d = {k: float(v) for k, v in jnp.load(rep_dir / 'diagnostics.npz').items()}
            diags[tag] = d
            logdens_only = {'tier0_B0', 'tier1_V', 'tier1_D1', 'jensen_gap_hat2', 'half_max_s2'}
            for k, v in d.items():
                if tag == 'fwd' and k in logdens_only:
                    assert np.isnan(v), f'{k} should be NaN for the forward-model arm'
                else:
                    assert np.isfinite(v), f'diagnostic {k} is not finite for arm {tag}'
            # Phase 2 quantities present and in range
            for k in ('tier2_jensen_gap_hat', 'tier2_kl_ep_eup_hat', 'tier2_ess_frac_median',
                      'gamma_theta', 'gamma_hpd90', 'var_seeking_index', 'sym_kl_eup_mean',
                      'leverage_identity_err', 'eup_mode_sd', 'island_threshold_sd',
                      'ep_mass_island', 'eup_mass_island'):
                assert k in d, f'missing diagnostic {k}'
            assert 0.0 <= d['gamma_theta'] <= 1.0 and 0.0 <= d['gamma_hpd90'] <= 1.0
            assert 0.0 < d['tier2_ess_frac_median'] <= 1.0
            assert abs(d['leverage_identity_err']) < 1e-8, 'Proposition 3.1 identity violated'
            assert d['eup_mass_island'] >= 0.5 - 1e-9
            if tag != 'fwd':
                assert d['kl_ep_eup'] <= d['jensen_gap'] + 3 * d['jensen_gap_se'] + 0.05
                assert d['jensen_gap'] <= d['tier0_B0'] + 3 * d['jensen_gap_se'] + 1e-6
                assert d['tier0_B0'] <= d['half_max_s2'] + 1e-9

            maps = dict(jnp.load(rep_dir / 'maps.npz'))
            assert maps['tier2_cells'].shape == (50,) and maps['tier2_log_rho_hat'].shape == (50,)
            assert maps['island_mask'].shape == (N_GRID,)
            if tag == 'loglik':
                assert maps['discrepancy_map'].shape == (N_GRID,)
                assert maps['dial_t'].shape[0] == maps['dial_kl_mean_ep'].shape[0]
                assert maps['dial_kl_mean_ep'][0] < 1e-10   # t = 0 is the plug-in mean
            assert jnp.load(rep_dir / 'trajectories.npz')['F'].shape == (200, N_GRID)
            for nm in ('exact', 'mean', 'eup', 'ep'):
                assert d[f'hit_{nm}'] in (0.0, 1.0)
                assert d[f'hpd_width_{nm}'] > 0
            assert d['hit_exact'] == 1.0 or d['hpd_width_exact'] < 5.5  # sanity only
            assert 0.0 <= d['tv_ep_eup'] <= 1.0
            assert d['kl_ep_eup'] >= 0 and d['kl_eup_ep'] >= 0
            assert d['jensen_gap'] >= 0 and d['jensen_gap_eup'] >= 0
            assert 0.0 < d['tilt_ess_frac'] <= 1.0
            assert 0.0 <= d['island_indicator'] <= 1.0 + 1e-10
            assert d['collapse'] in (0.0, 1.0)
            assert d['n_modes_exact'] >= 1

            summary = dict(jnp.load(rep_dir / 'rep_summary.npz'))
            for k in ('traj_logdens_mean', 'traj_logdens_lower', 'traj_logdens_upper',
                      'traj_post_logmean', 'traj_post_lower', 'traj_post_upper'):
                assert summary[k].shape == (N_GRID,), f'rep_summary {k} has shape {summary[k].shape}'
            assert jnp.all(summary['traj_logdens_lower'] <= summary['traj_logdens_upper'])

        # Theorem 4.2: KL(EP || EUP) <= J. With 200 trajectories the grid EP is a
        # noisy Monte Carlo estimate, so allow for its standard error.
        for tag in ('loglik', 'clip'):
            d = diags[tag]
            assert d['kl_ep_eup'] <= d['jensen_gap'] + 3 * d['jensen_gap_se'] + 0.05, \
                f'KL(EP||EUP) = {d["kl_ep_eup"]} exceeds J = {d["jensen_gap"]} for arm {tag}'

        # pairing: identical theta0 across the saved setups
        theta0s = [float(jnp.load(out_dir / f'{tag}_N4' / 'rep0' / 'setup_info.npz')['theta0'][0]) for tag in TAGS]
        assert np.allclose(theta0s, theta0s[0])


def test_eup_diagnostics_basic():
    """Unit checks of the pure-numpy diagnostics."""
    rng = np.random.default_rng(0)

    # Gaussian log-evidence with variance v: J = J^eup = v/2, tilt ESS = exp(-v)
    v = 0.7
    logZ = rng.normal(3.0, np.sqrt(v), size=400_000)
    s = diag.evidence_summaries(logZ)
    assert abs(s['jensen_gap'] - v / 2) < 0.01
    assert abs(s['jensen_gap_eup'] - v / 2) < 0.01
    assert abs(s['var_log_evidence'] - v) < 0.01
    assert abs(s['tilt_ess_frac'] - np.exp(-v)) < 0.01
    assert s['jensen_gap_se'] > 0

    # shift invariance
    s2 = diag.evidence_summaries(logZ + 1000.0)
    assert abs(s2['jensen_gap'] - s['jensen_gap']) < 1e-8

    p = np.array([0.1, 0.6, 0.3])
    q = np.array([0.3, 0.6, 0.1])
    assert diag.kl_grid(p, p) == 0.0
    assert diag.kl_grid(p, q) > 0.0
    assert abs(diag.kl_grid_log(np.log(p), np.log(q)) - diag.kl_grid(p, q)) < 1e-12
    assert abs(diag.tv_grid(p, q) - 0.2) < 1e-12

    # island: EUP concentrated on a cell of tiny plug-in mass
    isl, mask = diag.island_indicator(np.array([0.9, 0.05, 0.05]), np.array([0.001, 0.5, 0.499]))
    assert abs(isl - 0.001) < 1e-12 and mask.tolist() == [True, False, False]

    # a bimodal density has two modes above 5% of the peak; a tiny bump is not counted
    assert diag.count_modes(np.array([1.0, 3.0, 1.0, 0.1, 0.2, 0.1, 2.0])) == 3
    assert diag.count_modes(np.array([1.0, 3.0, 1.0, 0.1, 0.12, 0.1, 2.0])) == 2

    # trajectory normalization and shape dispersion
    F = rng.normal(size=(50, 20))
    P = diag.normalize_trajectories(F)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert diag.shape_dispersion(P, P.mean(axis=0)) >= 0.0
    assert diag.shape_dispersion(P, P[0]) >= 0.0


if __name__ == '__main__':
    test_paired_arms_share_setup()
    test_frequency_experiment_one_rep_each_arm()
    test_eup_diagnostics_basic()
    print("\nAll frequency tests passed!")
