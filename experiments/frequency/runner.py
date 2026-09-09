"""
Runner for the frequency-estimation experiment (World D arms).

Reproduces the paper results when run over all setups. Fixed global settings
live in this file; what varies across job submissions (arm, design size,
replicate indices) is passed on the command line.

Usage:
    # one setup, a range of replicates (local runs / targeted reruns)
    python runner.py --arm loglik --n-design 6 --reps 0 30

    # illustrative replicates (extra maps.npz / trajectories.npz for figures F1, F6, F7)
    python runner.py --arm loglik --n-design 12 --reps 0 3 --illustrative

    # cluster array job: task id selects (setup, chunk of replicates)
    python runner.py --task-id 17 --rep-chunk-size 50

Outputs go to out/<experiment-name>/<arm>_N<n>/rep<i>/ (see experiment.py).
Replicates whose diagnostics.npz already exists are skipped unless --overwrite.
"""
from jax import config
config.update('jax_enable_x64', True)

import argparse
import math
from pathlib import Path
from typing import Any

import jax.random as jr
from experiment import FrequencyReplicate
from uncprop.utils.experiment import Experiment


base_dir = Path(__file__).resolve().parents[2]  # repo root
base_out_dir = base_dir / 'out'

# -----------------------------------------------------------------------------
# Experiment settings
#   Settings here are considered fixed global state. Settings that may vary
#   across job submissions are explicitly passed via CLI arguments.
# -----------------------------------------------------------------------------

key = jr.key(2609071)

surrogate_tags = ['loglik', 'clip', 'fwd']
design_sizes = [4, 6, 8, 12, 16, 24]
setups = [(tag, n) for tag in surrogate_tags for n in design_sizes]

num_reps = 200

# Replicate setup settings (constant across setups; n_design/tag filled per job)
#   jitter: added to the diagonal of the GP training and predictive covariances.
#   With the fitted noise sd at its lower bound (1e-6) the 601-point predictive
#   covariance of the log-density GP is not numerically positive definite at
#   N = 24 without it (negative eigenvalues down to -3e-3 over 30 replicates);
#   1e-4 was the smallest power of ten that was positive definite in every
#   replicate scanned, and it perturbs J and B_0 by at most 5e-5.
base_setup_kwargs: dict[str, Any] = {
    'n_grid': 601,
    'n_design': None,
    'surrogate_tag': None,
    'surrogate_settings': {'jitter': 1e-4, 'verbose': False},
}

# Replicate run settings
base_run_kwargs: dict[str, Any] = {
    'n_traj': 4000,
    'hit_prob': 0.9,
    'island_frac': 0.5,
    'collapse_threshold': 1e-2,
    'tier2': {'M': 400, 'K': 3000},
    'illustrative': False,   # save maps / variance-dial curves / 200 trajectories
    'n_save_traj': 200,
}


def make_subdir_name(setup_kwargs, run_kwargs):
    return f'{setup_kwargs["surrogate_tag"]}_N{setup_kwargs["n_design"]}'


def rep_skip_fn(rep_subdir, rep_idx):
    """Skip reps that already have saved diagnostics."""
    return (rep_subdir / 'diagnostics.npz').exists()


# -----------------------------------------------------------------------------
# Batching utilities for cluster array job
# -----------------------------------------------------------------------------

def get_batch(setup_idx, chunk_idx, num_reps, rep_chunk_size):
    """Return (tag, n_design, rep_indices) for a given batch."""
    tag, n = setups[setup_idx]

    rep_start = chunk_idx * rep_chunk_size
    rep_stop = min(num_reps, (chunk_idx + 1) * rep_chunk_size)

    if rep_start >= num_reps:
        return None, None, []

    return tag, n, list(range(rep_start, rep_stop))


def task_id_to_indices(task_id, num_reps, rep_chunk_size):
    """Map array job task ID to a (setup_idx, chunk_idx) pair.

    Let C := ceil(num_reps / rep_chunk_size). Then the total number of
    jobs is J = C * len(setups). We define the mapping:
        setup_idx := task_id // C
        chunk_idx := task_id % C
    """
    n_chunks = math.ceil(num_reps / rep_chunk_size)

    setup_idx = task_id // n_chunks
    chunk_idx = task_id % n_chunks

    if setup_idx >= len(setups):
        raise ValueError(f"task_id {task_id} out of range (max {n_chunks * len(setups) - 1})")

    return setup_idx, chunk_idx


# -----------------------------------------------------------------------------
# Execution functions
# -----------------------------------------------------------------------------

def _build_experiment(experiment_name):
    return Experiment(
        name=experiment_name,
        num_reps=num_reps,
        base_out_dir=base_out_dir / experiment_name,
        base_key=key,
        Replicate=FrequencyReplicate,
        subdir_name_fn=make_subdir_name,
    )


def _build_setup_kwargs(surrogate_tag, n_design, jitter=None):
    setup_kwargs = dict(base_setup_kwargs)
    setup_kwargs['n_design'] = n_design
    setup_kwargs['surrogate_tag'] = surrogate_tag
    setup_kwargs['surrogate_settings'] = dict(setup_kwargs['surrogate_settings'])
    if jitter is not None:
        setup_kwargs['surrogate_settings']['jitter'] = jitter
    return setup_kwargs


def _build_run_kwargs(illustrative=None):
    run_kwargs = dict(base_run_kwargs)
    if illustrative is not None:
        run_kwargs['illustrative'] = illustrative
    return run_kwargs


def run_setup(experiment_name, surrogate_tag, n_design, rep_idx,
              jitter=None, illustrative=None, overwrite=False, write_to_log_file=True):
    """Run the replicates `rep_idx` of one (arm, n_design) setup."""
    setup_kwargs = _build_setup_kwargs(surrogate_tag, n_design, jitter)
    run_kwargs = _build_run_kwargs(illustrative)

    print(
        f'[run] experiment={experiment_name}, num_reps={num_reps}, '
        f'tag={surrogate_tag}, n_design={n_design}, reps={rep_idx}'
    )

    experiment = _build_experiment(experiment_name)
    return experiment(
        rep_idx=rep_idx,
        setup_kwargs=setup_kwargs,
        run_kwargs=run_kwargs,
        write_to_log_file=write_to_log_file,
        overwrite=overwrite,
        rep_skip_fn=rep_skip_fn,
    )


def run_task(experiment_name, task_id, rep_chunk_size, **kwargs):
    """Run a batch of replicates for one setup, determined by task_id."""
    setup_idx, chunk_idx = task_id_to_indices(task_id, num_reps, rep_chunk_size)
    tag, n, rep_idx = get_batch(setup_idx, chunk_idx, num_reps, rep_chunk_size)

    if not rep_idx:
        print(f"[task {task_id}] No replicates to run — exiting.")
        return

    print(f'[task {task_id}] setup_idx={setup_idx}, chunk_idx={chunk_idx}')
    return run_setup(experiment_name, tag, n, rep_idx, **kwargs)


def main():
    parser = argparse.ArgumentParser(description='Frequency experiment runner')
    parser.add_argument('--experiment-name', type=str, default='frequency')
    parser.add_argument('--task-id', type=int, default=None,
                        help='array-job mode: task id selecting (setup, replicate chunk)')
    parser.add_argument('--rep-chunk-size', type=int, default=50)
    parser.add_argument('--arm', type=str, choices=surrogate_tags, default=None,
                        help='manual mode: surrogate arm')
    parser.add_argument('--n-design', type=int, choices=design_sizes, default=None,
                        help='manual mode: design size')
    parser.add_argument('--reps', type=int, nargs=2, metavar=('START', 'STOP'), default=None,
                        help='manual mode: replicate index range [START, STOP); default all')
    parser.add_argument('--jitter', type=float, default=None,
                        help='extra jitter on predictive covariances (default from base settings)')
    parser.add_argument('--illustrative', action='store_true',
                        help='also save maps.npz (discrepancy/leverage maps, Tier 2 pointwise '
                             'estimates, variance-dial curves) and 200 trajectories per replicate')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    common = dict(jitter=args.jitter, illustrative=args.illustrative, overwrite=args.overwrite)

    if args.task_id is not None:
        run_task(args.experiment_name, args.task_id, args.rep_chunk_size, **common)
    else:
        if args.arm is None or args.n_design is None:
            parser.error('manual mode requires --arm and --n-design (or use --task-id)')
        start, stop = args.reps if args.reps is not None else (0, num_reps)
        run_setup(args.experiment_name, args.arm, args.n_design, list(range(start, stop)), **common)


if __name__ == "__main__":
    main()
