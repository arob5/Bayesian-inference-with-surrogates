# Modular Uncertainty Propagation for Surrogate-Based Bayesian Inverse Problems

This repo contains the code for reproducing the experiments in the paper
[Propagating Surrogate Uncertainty in Bayesian Inverse Problems](https://www.arxiv.org/abs/2601.03532), as well as the review paper
[Surrogate-Based Bayesian Inference: Uncertainty Quantification and Active Learning](https://arxiv.org/abs/2603.13646). The primary dependencies are packages from the JAX ecosystem (JAX, NumPyro, GPjax, blackjax).

## Dependencies
To replicate the environment used to run the experiments:
```bash
uv python pin 3.13.8
uv sync --frozen
```

This will create a virtual environment; all Python code should be run using
this virtual environment, which can be activated using
```bash
source .venv/bin/activate
```

## Organization

### `uncprop/`
The core code underlying the experiments.
- `core/` — Inverse problem and probability distribution abstractions; MCMC samplers written in the [blackjax](https://blackjax-devs.github.io/blackjax/) style; the `GPJaxSurrogate` wrapper around [gpjax](https://docs.jaxgaussianprocesses.com/); random measures induced by GP surrogates.
- `expected_posterior/` — Trajectory models of an emulator and the predictive process.
- `models/` — The problems: a mechanistic model, a statistical inverse problem and emulator fitting. Contains `frequency/`, `vsem/` and `elliptic_pde/`.
- `utils/` — Experiment replicate framework; gpjax extensions (vectorized multi-output GP fitting); helpers for plotting, Gaussian computations and uniform grids.

### `experiments/`
- `frequency/` — The frequency-estimation experiment (EUP vs EP). `runner.py` is the entry point; `submit_runner.sh` submits it to the cluster.
- `toy1d/` — Figures for the review paper (see below).

### `tests/`
Unit tests, and smoke tests that run the problems and experiments at reduced scale.

## Running Tests
```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

## Reproducing Experiments

The experiments were run on the [Boston University Shared Computing Cluster (SCC)](https://www.bu.edu/tech/support/research/computing-resources/scc/), which uses the Sun Grid Engine (SGE) job scheduler. The submission scripts `experiments/*/submit_runner.sh` are written for SGE. For other schedulers (e.g., Slurm), replace the SGE directives (`#$ ...`); the Python commands are the same. All experiments can also be run locally.

Each experiment consists of many independent replicates, parallelized across cluster array jobs. Completed replicates are skipped on re-submission, and individual replicates can be re-run without repeating the whole experiment. PRNG keys are derived deterministically from a base seed and saved with each replicate.

### Results of arXiv v1

The VSEM, elliptic PDE and linear Gaussian experiments of the first arXiv version were produced by code that has since been removed from this branch. It is preserved at the tag `legacy-v1`:
```bash
git checkout legacy-v1
```
The README at that tag describes how to run those experiments.

### Frequency-estimation experiment

From `experiments/frequency/`:
```bash
python runner.py --arm loglik --n-design 6 --reps 0 30           # one setup, a range of replicates
python runner.py --task-id 17 --rep-chunk-size 50                # one cluster array task
qsub submit_runner.sh                                            # all setups on the cluster
```
See the docstring of `runner.py` for all options. Outputs go to `out/<experiment-name>/<arm>_N<n>/rep<i>/`.

### Review paper

The notebook `experiments/toy1d/toy_1d_example.ipynb` generates the 1d figures of [Surrogate-Based Bayesian Inference: Uncertainty Quantification and Active Learning](https://arxiv.org/abs/2603.13646). Run it from `experiments/toy1d/`.
