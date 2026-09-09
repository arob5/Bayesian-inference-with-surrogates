"""
Post-hoc analysis for the frequency-estimation experiment.

Aggregates the per-replicate diagnostics and coverage saved by runner.py into
    replicates.csv  one row per replicate (arm, N, rep, every scalar diagnostic,
                    coverage of the exact posterior at every HPD level)
    summary.csv     one row per (arm, N): medians and 10%/90% quantiles of every
                    scalar, collapse fraction, hit rates with binomial standard errors
and prints the Section 10 prototype table of the experiment spec for each arm.
Works from the saved outputs alone.

Usage:
    # From experiments/frequency/ directory:
    python analyze.py --experiment-name frequency
"""
from jax import config
config.update('jax_enable_x64', True)

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

SETUP_DIR_PATTERN = re.compile(r'^(?P<tag>[a-z]+)_N(?P<n>\d+)$')


def subdir_name(tag, n):
    return f'{tag}_N{n}'


# -----------------------------------------------------------------------------
# Discovery and I/O
# -----------------------------------------------------------------------------

def discover_setups(base_dir):
    """Return sorted list of (tag, n_design) for the setup directories in base_dir."""
    base_dir = Path(base_dir)
    setups = []
    if not base_dir.exists():
        return setups
    for p in base_dir.iterdir():
        m = SETUP_DIR_PATTERN.match(p.name)
        if p.is_dir() and m:
            setups.append((m['tag'], int(m['n'])))
    return sorted(setups, key=lambda s: (s[0], s[1]))


def check_completion_status(base_dir, tag, n, num_reps):
    """Return (completed, missing) replicate indices; completion = diagnostics.npz saved."""
    setup_dir = Path(base_dir) / subdir_name(tag, n)
    completed, missing = [], []
    for i in range(num_reps):
        if (setup_dir / f'rep{i}' / 'diagnostics.npz').exists():
            completed.append(i)
        else:
            missing.append(i)
    return completed, missing


def read_rep_row(rep_dir):
    """One flat dict of scalars for a replicate: diagnostics + coverage at each level."""
    rep_dir = Path(rep_dir)
    row = {k: float(v) for k, v in np.load(rep_dir / 'diagnostics.npz').items()}

    cov = np.load(rep_dir / 'coverage.npz')
    probs = np.asarray(cov['probs'])
    log_coverage = np.asarray(cov['log_coverage'])
    for i, nm in enumerate(cov['dist_names']):
        for j, p in enumerate(probs):
            row[f'cov{int(round(100 * p))}_{nm}'] = float(np.exp(log_coverage[i, j]))

    setup = np.load(rep_dir / 'setup_info.npz')
    row['theta0'] = float(np.asarray(setup['theta0']).ravel()[0])
    return row


def load_replicates(base_dir, num_reps=200, setups=None):
    """DataFrame with one row per completed replicate across all setups."""
    base_dir = Path(base_dir)
    if setups is None:
        setups = discover_setups(base_dir)

    rows = []
    for tag, n in setups:
        completed, _ = check_completion_status(base_dir, tag, n, num_reps)
        for i in completed:
            row = read_rep_row(base_dir / subdir_name(tag, n) / f'rep{i}')
            rows.append({'tag': tag, 'n_design': n, 'rep': i, **row})

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Summaries
# -----------------------------------------------------------------------------

def summarize(replicates: pd.DataFrame, q_low=0.1, q_high=0.9) -> pd.DataFrame:
    """One row per (tag, n_design): medians/quantiles of scalars, collapse fraction, hit rates."""
    if replicates.empty:
        return pd.DataFrame()

    id_cols = ['tag', 'n_design', 'rep']
    scalar_cols = [c for c in replicates.columns if c not in id_cols]
    rows = []

    for (tag, n), g in replicates.groupby(['tag', 'n_design'], sort=True):
        n_reps = len(g)
        row = {'tag': tag, 'n_design': n, 'n_reps': n_reps}
        for c in scalar_cols:
            vals = g[c].to_numpy(dtype=float)
            row[f'{c}_med'] = np.nanmedian(vals)
            row[f'{c}_q{int(100 * q_low)}'] = np.nanquantile(vals, q_low)
            row[f'{c}_q{int(100 * q_high)}'] = np.nanquantile(vals, q_high)

        # fractions with binomial standard errors
        for c in [c for c in scalar_cols if c == 'collapse' or c.startswith('hit_')]:
            r = float(np.nanmean(g[c].to_numpy(dtype=float)))
            row[f'{c}_rate'] = r
            row[f'{c}_se'] = np.sqrt(r * (1 - r) / n_reps)
        rows.append(row)

    return pd.DataFrame(rows)


def format_prototype_table(summary: pd.DataFrame, tag: str) -> str:
    """The Section 10 table of the spec: medians with [q10, q90] for the KL column."""
    s = summary[summary['tag'] == tag].sort_values('n_design')
    if s.empty:
        return f'(no completed replicates for arm {tag})'

    def f(v, prec=3):
        return f'{v:.{prec}g}'

    header = (f'{"N":>3} | {"reps":>4} | {"modes":>5} | {"cov90 mean/EUP/EP":>20} | '
              f'{"KL(EP||EUP) med [q10, q90]":>28} | {"J":>8} | {"TV":>6} | {"I_isl":>8} | {"collapse":>8}')
    lines = [f'Arm {tag}', header, '-' * len(header)]
    for _, r in s.iterrows():
        cov = f'{r["cov90_mean_med"]:.2f} / {r["cov90_eup_med"]:.2f} / {r["cov90_ep_med"]:.2f}'
        kl = f'{f(r["kl_ep_eup_med"])} [{f(r["kl_ep_eup_q10"], 2)}, {f(r["kl_ep_eup_q90"], 2)}]'
        lines.append(
            f'{int(r["n_design"]):>3} | {int(r["n_reps"]):>4} | {r["n_modes_exact_med"]:>5.1f} | {cov:>20} | '
            f'{kl:>28} | {f(r["jensen_gap_med"]):>8} | {r["tv_ep_eup_med"]:>6.3f} | '
            f'{f(r["island_indicator_med"]):>8} | {r["collapse_rate"]:>8.2f}'
        )
    return '\n'.join(lines)


def format_diagnostics_table(summary: pd.DataFrame, tag: str) -> str:
    """Medians of the Phase 2 diagnostics (spec Sections 5.4-5.7) next to the exact values."""
    s = summary[summary['tag'] == tag].sort_values('n_design')
    if s.empty or 'tier0_B0_med' not in s.columns:
        return f'(no Phase 2 diagnostics for arm {tag})'

    def f(v, prec=3):
        return 'nan' if pd.isna(v) else f'{v:.{prec}g}'

    header = (f'{"N":>3} | {"KL(EP||EUP)":>11} | {"J":>8} | {"B_0":>8} | {"D_1":>8} | {"J_2":>8} | '
              f'{"J_hat":>8} | {"KL_hat":>8} | {"ESS":>5} | {"gamma_th":>8} | {"var-seek":>8} | {"above thr | collapsed":>22}')
    lines = [f'Arm {tag}: Phase 2 diagnostics (medians)', header, '-' * len(header)]
    for _, r in s.iterrows():
        lines.append(
            f'{int(r["n_design"]):>3} | {f(r["kl_ep_eup_med"]):>11} | {f(r["jensen_gap_med"]):>8} | '
            f'{f(r["tier0_B0_med"]):>8} | {f(r["tier1_D1_med"]):>8} | {f(r["jensen_gap_hat2_med"]):>8} | '
            f'{f(r["tier2_jensen_gap_hat_med"]):>8} | {f(r["tier2_kl_ep_eup_hat_med"]):>8} | '
            f'{r["tier2_ess_frac_median_med"]:>5.2f} | {f(r["gamma_theta_med"]):>8} | '
            f'{f(r["var_seeking_index_med"]):>8} | {f(r.get("above_threshold_given_collapse", float("nan")), 2):>22}'
        )
    return '\n'.join(lines)


def collapse_threshold_rates(replicates: pd.DataFrame) -> pd.DataFrame:
    """
    Per (tag, N): fraction of collapsed replicates whose EUP-mode predictive sd
    exceeds the island threshold (P4 of the spec), and the EP mass budget check
    (EP mass on the collapse region never above 1/2 when the plug-in mass is below 1/2).
    """
    rows = []
    for (tag, n), g in replicates.groupby(['tag', 'n_design'], sort=True):
        c = g[g['collapse'] > 0.5]
        budget = g[g['island_indicator'] < 0.5]
        rows.append({
            'tag': tag, 'n_design': n,
            'n_collapsed': len(c),
            'above_threshold_given_collapse': c['above_island_threshold'].mean() if len(c) else np.nan,
            'ep_mass_budget_violations': int((budget['ep_mass_island'] > 0.5 + 1e-9).sum()),
            'n_budget_checked': len(budget),
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Frequency experiment post-hoc analysis')
    parser.add_argument('--experiment-name', type=str, default='frequency')
    parser.add_argument('--base-dir', type=str, default=None,
                        help='Base output directory (default: ../../out/<experiment-name>)')
    parser.add_argument('--num-reps', type=int, default=200)
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Where to write the CSVs (default: base dir)')
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    base_dir = Path(args.base_dir) if args.base_dir else repo_root / 'out' / args.experiment_name
    output_dir = Path(args.output_dir) if args.output_dir else base_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 60)
    print('Frequency Experiment Post-Hoc Analysis')
    print(f'  base_dir: {base_dir}')
    print('=' * 60)

    setups = discover_setups(base_dir)
    print('\n--- Status ---')
    for tag, n in setups:
        completed, missing = check_completion_status(base_dir, tag, n, args.num_reps)
        print(f'  {subdir_name(tag, n)}: {len(completed)} completed, {len(missing)} missing')

    replicates = load_replicates(base_dir, num_reps=args.num_reps, setups=setups)
    summary = summarize(replicates)

    replicates.to_csv(output_dir / 'replicates.csv', index=False)
    summary.to_csv(output_dir / 'summary.csv', index=False)
    print(f'\nSaved: {output_dir / "replicates.csv"}')
    print(f'Saved: {output_dir / "summary.csv"}')

    print('\n--- Prototype tables (spec Section 10) ---')
    for tag in sorted(set(t for t, _ in setups)):
        print()
        print(format_prototype_table(summary, tag))

    if 'tier0_B0' in replicates.columns:
        thr = collapse_threshold_rates(replicates)
        summary = summary.merge(thr, on=['tag', 'n_design'], how='left')
        summary.to_csv(output_dir / 'summary.csv', index=False)
        print('\n--- Phase 2 diagnostics ---')
        for tag in sorted(set(t for t, _ in setups)):
            print()
            print(format_diagnostics_table(summary, tag))
        print('\nEP mass budget (EP mass on the collapse region > 1/2 while plug-in mass < 1/2):')
        print(thr.to_string(index=False))


if __name__ == '__main__':
    main()
