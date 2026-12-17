"""
Emulators for the frequency-estimation experiment.

Three emulators are fit to the SAME design inputs {theta_n} in each replicate:

  'loglik'  GP emulator of the log joint density log pi_tilde(theta) = log pi_0(theta) + log L(theta; y)
            (with the uniform prior this is the log-likelihood up to a constant),
            wrapped as a LogDensGPSurrogate.
  'clip'    the same GP, clipped at the known upper bound of the log joint density
            (log-likelihood bound 0 plus the log prior constant), wrapped as a
            LogDensClippedGPSurrogate.
  'fwd'     P independent single-output GPs emulating the forward model
            G(theta) = (cos(theta t_p))_p, wrapped as a FwdModelGaussianSurrogate.

Hyperparameters are fit by marginal likelihood with the paper's bound
constraints (`construct_gp(design, set_bounds=True)` + `train_gp_hyperpars`).
For the forward model each output is fit separately with those constraints and
the fitted kernels are assembled into one batched GP (BatchedRBF) with
per-output hyperparameters.
"""
from __future__ import annotations

import jax.numpy as jnp
import gpjax as gpx
from gpjax import Dataset
from gpjax.gps import Prior as GPPrior

from uncprop.utils.types import Array, ArrayLike, PRNGKey
from uncprop.methods.probability.inverse_problem import Posterior
from uncprop.methods.emulator.gaussian_process.fitting import construct_gp, train_gp_hyperpars
from uncprop.methods.emulator.gaussian_process.covariance_functions import BatchedRBF
from uncprop.methods.emulator.gaussian_process.gp import GPEmulator
from uncprop.methods.surrogate.distribution import (
    SurrogateDistribution,
    LogDensGPSurrogate,
    LogDensClippedGPSurrogate,
    FwdModelGaussianSurrogate,
)
from uncprop.methods.emulator.design import construct_design

SURROGATE_TAGS = ('loglik', 'clip', 'fwd')


def construct_frequency_design(key: PRNGKey,
                               posterior: Posterior,
                               n_design: int) -> Dataset:
    """
    Sample design inputs uniformly from the prior and evaluate the forward
    model at them. The returned Dataset has X of shape (N, 1) and y of shape
    (N, P). The log-density design used by the 'loglik'/'clip' surrogates is
    derived deterministically from the same inputs (see `log_density_design`),
    so that all surrogate arms share the design exactly.
    """
    return construct_design(key=key,
                            n_design=n_design,
                            prior_sampler=posterior.prior.sample,
                            f=posterior.likelihood.forward)


def log_density_design(posterior: Posterior, design_fwd: Dataset) -> Dataset:
    """Log joint density design sharing the inputs of the forward-model design."""
    X = design_fwd.X
    log_dens = posterior.prior.log_density(X) + posterior.likelihood.observable_to_logdensity(design_fwd.y)
    return Dataset(X=X, y=log_dens.reshape(-1, 1))


def fit_frequency_emulator(posterior: Posterior,
                           design_fwd: Dataset,
                           surrogate_tag: str,
                           gp_train_args: dict | None = None,
                           jitter: float = 0.0,
                           verbose: bool = False) -> tuple[SurrogateDistribution, dict]:
    """ Fit an emulator and return the surrogate distribution it induces

    Args:
        posterior: the exact Posterior being approximated.
        design_fwd: forward-model design (X: (N, 1), y: (N, P)) from
                    `construct_frequency_design`; shared across tags.
        surrogate_tag: one of 'loglik', 'clip', 'fwd'.
        gp_train_args: passed to `train_gp_hyperpars` (e.g. max_iters).
        jitter: extra jitter added to predictive covariances (GPEmulator).

    Returns:
        (surrogate_distribution, fit_info) where fit_info holds the fitted
        hyperparameters (per output) and the optimizer start/final losses.
    """
    if surrogate_tag not in SURROGATE_TAGS:
        raise ValueError(f'Invalid surrogate tag {surrogate_tag}; expected one of {SURROGATE_TAGS}')
    if design_fwd.in_dim != posterior.dim:
        raise ValueError(f'Design and posterior dim mismatch: {design_fwd.in_dim} vs {posterior.dim}')
    gp_train_args = gp_train_args or {}

    if surrogate_tag in ('loglik', 'clip'):
        design = log_density_design(posterior, design_fwd)
        gps, fit_info = _fit_single_output_gps(design, gp_train_args, verbose)
        emulator = _assemble_batch_emulator(gps, design, jitter)

        if surrogate_tag == 'loglik':
            surrogate_distribution = LogDensGPSurrogate(log_dens=emulator,
                                                        support=posterior.support)
        else:
            def log_dens_upper_bound(x: ArrayLike) -> Array:
                return (posterior.likelihood.log_density_upper_bound(x)
                        + posterior.prior.log_density(x))

            surrogate_distribution = LogDensClippedGPSurrogate(log_dens=emulator,
                                                               log_dens_upper_bound=log_dens_upper_bound,
                                                               support=posterior.support)
    else:
        gps, fit_info = _fit_single_output_gps(design_fwd, gp_train_args, verbose)
        emulator = _assemble_batch_emulator(gps, design_fwd, jitter)
        surrogate_distribution = FwdModelGaussianSurrogate(gp=emulator,
                                                           log_prior=posterior.prior.log_density,
                                                           y=posterior.likelihood.observation,
                                                           noise_cov_tril=posterior.likelihood.noise_cov_tril,
                                                           support=posterior.support)

    return surrogate_distribution, fit_info


def sample_log_density_trajectories(key: PRNGKey,
                                    surrogate_distribution: SurrogateDistribution,
                                    x: ArrayLike,
                                    n: int,
                                    *,
                                    include_nugget: bool) -> Array:
    """
    Draw n trajectories of the random unnormalized log-density at the points x,
    for any SurrogateDistribution implementing `sample_emulator_prediction` and
    `log_density_from_samples` (all three surrogate types here). The GP
    trajectories include the GP nugget if `include_nugget`.

    Returns the (n, n_x) matrix F with F[s, j] = log pi_tilde(x_j; f^{(s)}).
    """
    pred_samples = surrogate_distribution.sample_emulator_prediction(key, x, n=n, include_nugget=include_nugget)
    return surrogate_distribution.log_density_from_samples(pred_samples, x)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _fit_single_output_gps(design: Dataset,
                           gp_train_args: dict,
                           verbose: bool) -> tuple[list, dict]:
    """
    Fit one bounded single-output GP per output column of `design` with the
    paper's constrained marginal-likelihood fit. Returns the list of fitted
    gpjax posteriors and a dict of stacked hyperparameters / losses.
    """
    n_out = design.y.shape[1]
    gps = []
    info = {k: [] for k in ('lengthscale', 'variance', 'obs_sd', 'mean_const',
                            'starting_loss', 'final_loss')}

    for i in range(n_out):
        design_i = Dataset(X=design.X, y=design.y[:, i:i + 1])
        gp_untuned, bijection = construct_gp(design_i, set_bounds=True)
        gp, opt_info = train_gp_hyperpars(gp_untuned, bijection, design_i, **gp_train_args)
        gps.append(gp)

        info['lengthscale'].append(jnp.ravel(gp.prior.kernel.lengthscale.get_value())[0])
        info['variance'].append(jnp.ravel(gp.prior.kernel.variance.get_value())[0])
        info['obs_sd'].append(jnp.ravel(gp.likelihood.obs_stddev.get_value())[0])
        info['mean_const'].append(jnp.ravel(gp.prior.mean_function.constant.get_value())[0])
        info['starting_loss'].append(jnp.ravel(opt_info['starting_loss'])[0])
        info['final_loss'].append(jnp.ravel(opt_info['final_loss'])[0])

        if verbose:
            print(f'\toutput {i}: loss {info["starting_loss"][-1]:.3f} -> {info["final_loss"][-1]:.3f}, '
                  f'lengthscale {info["lengthscale"][-1]:.3f}, sd {jnp.sqrt(info["variance"][-1]):.3f}, '
                  f'noise sd {info["obs_sd"][-1]:.2e}')

    info = {k: jnp.array(v) for k, v in info.items()}
    return gps, info


def _assemble_batch_emulator(gps: list, design: Dataset, jitter: float) -> GPEmulator:
    """
    Assemble fitted single-output gpjax posteriors (one per output column of
    `design`, RBF kernel, constant mean, Gaussian likelihood) into one batched
    GP with per-output hyperparameters, wrapped as a GPEmulator. For a
    single output this reduces to the wrapping done in the VSEM experiment.
    """
    q = len(gps)
    in_dim = design.in_dim

    lengthscale = jnp.stack([jnp.ravel(gp.prior.kernel.lengthscale.get_value()) for gp in gps])  # (q, d)
    variance = jnp.stack([jnp.ravel(gp.prior.kernel.variance.get_value())[0] for gp in gps])       # (q,)
    mean_const = jnp.stack([jnp.ravel(gp.prior.mean_function.constant.get_value())[0] for gp in gps])
    obs_sd = jnp.stack([jnp.ravel(gp.likelihood.obs_stddev.get_value())[0] for gp in gps])

    kernel = BatchedRBF(batch_dim=q, input_dim=in_dim,
                        lengthscale=lengthscale, variance=variance)
    meanf = gpx.mean_functions.Constant(gpx.parameters.Real(value=mean_const))
    gp_prior = GPPrior(mean_function=meanf, kernel=kernel)
    gp_likelihood = gpx.likelihoods.Gaussian(num_datapoints=design.n, obs_stddev=obs_sd)
    batched_gp_post = gp_prior * gp_likelihood

    return GPEmulator(gp=batched_gp_post, design=design, jitter=jitter)
