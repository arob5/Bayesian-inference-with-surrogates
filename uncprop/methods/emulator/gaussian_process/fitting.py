"""
Convenience functions for constructing the Gaussian process (GP) models used
in experiments. These functions set reasonable bounds on hyperparameters based
on the design data, deviating from gpjax defaults. This guards against 
pathological behavior during hyperparameter optimization; e.g., setting really
small or large lengthscales that are not informed by the data.
"""
from __future__ import annotations

from typing import Protocol
from collections.abc import Sequence

import jax.numpy as jnp
import gpjax as gpx
from flax import nnx
import numpyro.distributions.transforms as npt
from gpjax.parameters import (
    Parameter,
    transform,
    DEFAULT_BIJECTION,
)
from gpjax import Dataset
from gpjax.gps import ConjugatePosterior
import jax
from jax import jit
import optax

from uncprop.methods.emulator.gaussian_process.covariance_functions import BatchedRBF
from uncprop.methods.emulator.gaussian_process.mean_functions import LinearMeanFunction

# A map from gpjax parameter types to the bijections used to make them unconstrained.
Bijection = dict


def construct_gp(design, set_bounds=True, prior_mean='constant'):
    """
    Returns GP conjugate posterior object. Does not perform hyperparameter tuning.
    """

    # prior mean
    if prior_mean == 'constant':
        constant_param = gpx.parameters.Real(value=design.y.mean())
        meanf = gpx.mean_functions.Constant(constant_param)
    elif prior_mean == 'linear':
        meanf = LinearMeanFunction(intercept=design.y.mean(),
                                   slope=jnp.zeros(design.in_dim))
    else:
        raise ValueError(f'Invalid GP prior mean: {prior_mean}')

    # prior kernel
    stats = _get_distance_stats_from_design(design)
    kernel = gpx.kernels.RBF(lengthscale=stats['mean'], variance=design.y.var(), n_dims=design.in_dim)

    # gp prior
    gp_prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)
    gp_likelihood = gpx.likelihoods.Gaussian(num_datapoints=design.n, obs_stddev=gp_prior.jitter)
    gp_posterior = gp_prior * gp_likelihood

    # set bound constraints based on design data
    if set_bounds:
        gp_posterior, bijection = _set_bound_constraints(gp_posterior, design)
    else:
        bijection = DEFAULT_BIJECTION

    return gp_posterior, bijection


def construct_batch_gp(design):
    """
    Constructs a GP representing a batch of independent GPs, with independent
    hyperparameters.
    """
    Y = design.y
    batch_dim = Y.shape[1]
    constants_init = gpx.parameters.Real(value=Y.mean(axis=0))
    meanf = gpx.mean_functions.Constant(constants_init)

    # prior (batch) kernel
    dist_stats = _get_distance_stats_from_design(design)
    lengthscale_init = dist_stats['mean']
    vars_init = Y.var(axis=0)

    kernel = BatchedRBF(batch_dim=batch_dim,
                        input_dim=design.in_dim,
                        lengthscale=lengthscale_init, 
                        variance=vars_init)

    gp_prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

    obs_sd_init = jnp.tile(gp_prior.jitter, (batch_dim,))
    gp_likelihood = gpx.likelihoods.Gaussian(num_datapoints=design.n, 
                                             obs_stddev=obs_sd_init)
    gp_posterior = gp_prior * gp_likelihood

    return gp_posterior


def train_gp_hyperpars(model, bijection, design, max_iters: int = 400):
    """ Returns updated gp object with optimized hyperparameters, and optimization info. """

    starting_loss = -gpx.objectives.conjugate_mll(model, design)

    model, final_loss = gpx.fit_lbfgs(
                            model=model,
                            objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),
                            train_data=design,
                            params_bijection=bijection,
                            trainable=Parameter,
                            max_iters=max_iters,
                            safe=True
                        )
    
    ending_mll = -gpx.objectives.conjugate_mll(model, design)
    opt_info = {'starting_loss': starting_loss,
                'final_loss': final_loss}

    return model, opt_info

    
def _set_bound_constraints(model, design):
    """
    Places interval bounds on kernel lengthscales and variance, and likelihood
    standard deviation. These represent fairly conservative bounds based on 
    the design points to avoid pathological optimized values that are not
    informed by the data.
    """

    X_stats = _get_distance_stats_from_design(design)
    y_sd = design.y.std()
    
    param_key_to_tag = {
        'likelihood/obs_stddev': 'likelihood_std_dev',
        'prior/kernel/lengthscale': 'kernel_lengthscale',
        'prior/kernel/variance': 'kernel_variance'
    }

    # hard-coding this for now, but this should be automated with validation
    model.likelihood.obs_stddev.set_metadata(tag='likelihood_std_dev')
    model.prior.kernel.lengthscale.set_metadata(tag='kernel_lengthscale')
    model.prior.kernel.variance.set_metadata(tag='kernel_variance')

    noise_sd_low = model.prior.jitter
    noise_sd_high = jnp.maximum(0.01 * y_sd, noise_sd_low * 2)
    likelihood_std_dev_bij= _make_interval_bijector(noise_sd_low, noise_sd_high)

    l_low, l_high = X_stats['min'], X_stats['max']
    kernel_lengthscale_bij = _make_interval_bijector(l_low, l_high)

    var_low, var_high = (0.1 * y_sd)**2, (2 * y_sd)**2
    kernel_variance_bij = _make_interval_bijector(var_low, var_high)

    # ensure that initial values satisfy bounds. Only explicitly doing this for 
    # likelihood std dev; the defaults in train_gp_hyperpars
    noise_sd = model.likelihood.obs_stddev.get_value()
    if jnp.any(jnp.less_equal(noise_sd, noise_sd_low)) or jnp.any(jnp.greater_equal(noise_sd, noise_sd_high)):
        noise_sd = 0.5 * (noise_sd_low + noise_sd_high)
        model.likelihood.obs_stddev.set_value(noise_sd)
    
    ls = model.prior.kernel.lengthscale.get_value()
    if jnp.any(jnp.less_equal(ls, l_low)) or jnp.any(jnp.greater_equal(ls, l_high)):
        raise ValueError('initial lengthscale value(s) fall outside of bounds.')

    ker_var = model.prior.kernel.variance.get_value()
    if jnp.any(jnp.less_equal(ker_var, var_low)) or jnp.any(jnp.greater_equal(ker_var, var_high)):
        raise ValueError('initial kernel variance value falls outside of bounds.')

    # create updated bijection
    bijection = dict(DEFAULT_BIJECTION)
    bijection['likelihood_std_dev'] = likelihood_std_dev_bij
    bijection['kernel_lengthscale'] = kernel_lengthscale_bij
    bijection['kernel_variance'] = kernel_variance_bij

    return model, bijection


def _get_distance_stats_from_design(design, q=None):
    """
    Compute distances between pairwise distinct points, dimension-by-dimension.
    Return dictionary of summary statistics (mean, min, max, quantiles) summarizing
    the distribution over these univariate distances (dim-by-dim).
    """

    if q is None:
        q = jnp.linspace(0.1, 0.9, 9)

    X = design.X
    n, d = X.shape

    # shape (n, n, d); dists[i,j,k] = |x_{ik} - x_{jk}|
    dists = jnp.abs(X[:,jnp.newaxis,:] - X[jnp.newaxis,:,:])

    # only keep distinct pairs where i != j
    mask = ~jnp.eye(n, dtype=bool).ravel()

    # flatten to (n*(n-1), d)
    dists = dists.reshape(-1, d)[mask,:]

    return {
        'mean': jnp.mean(dists, axis=0),
        'min': jnp.min(dists, axis=0),
        'max': jnp.max(dists, axis=0),
        'quantiles': jnp.quantile(dists, q, axis=0)
    }


def _make_interval_bijector(low, high):
    """Return a NumPyro ComposeTransform mapping R -> (low, high)."""
    scale = jnp.asarray(high) - jnp.asarray(low)
    return npt.ComposeTransform([npt.SigmoidTransform(), 
                                 npt.AffineTransform(jnp.asarray(low), scale)])


# -----------------------------------------------------------------------------
# Utilities for batched hyperparameter optimization
# -----------------------------------------------------------------------------

class SingleOutputGPFactory(Protocol):
    def __call__(self, dataset: Dataset) -> ConjugatePosterior:
        """ Returns a gpjax posterior for a single-output GP"""
        pass


class BatchIndependentGP:
    """ Stores a set of independent gpjax GP posterior objects
    
    This class provides the functionality to map between two different 
    representations of the batch GP:
        (1) a list of single-output GP posteriors
        (2) a single batch GP posterior

    The batch GP posterior is a tree in which the parameter leaves have an
    added batch dimension (the first dimension). This is the representation
    that allows for vectorized hyperparameter optimization and prediction.
    """
    
    def __init__(self,
                 dataset: Dataset,
                 posterior_list: Sequence[ConjugatePosterior] | None = None,
                 batch_posterior: ConjugatePosterior | None = None):
        """
        Notes:
            dataset is the shared multi-output dataset across all GPs.
        """
        if not ((posterior_list is None) ^ (batch_posterior is None)):
            raise ValueError('BatchIndependentGP requires exactly one of posterior_list or batch_posterior.')
        
        self.dataset = dataset
        self.dim_out = dataset.y.shape[1]

        if(posterior_list is None):
            self.posterior_list, self.tree_info = _posterior_batch_to_list(batch_posterior, self.dim_out)
            self.batch_posterior = batch_posterior
        else:
            self.batch_posterior, self.tree_info = _posterior_list_to_batch(posterior_list)
            self.posterior_list = posterior_list

    @property
    def graphdef(self):
        return self.tree_info[0]

    @property
    def params(self):
        return self.tree_info[1]
    
    @property
    def static_state(self):
        return self.tree_info[2]


def get_batch_gp_from_template(gp_factory: SingleOutputGPFactory,
                               dataset: Dataset) -> BatchIndependentGP:
    """
    Args:
        gp_factory: callable that returns one single-output GP posterior
        dataset: gpjax Dataset, with "y" of shape (N, Q) where Q is the number
                    of GPs in the batch.
    """
    out_dim = dataset.y.shape[1]
    posteriors = []
    
    for i in range(out_dim):
        dataset_i = _get_single_output_dataset(dataset, i)
        posterior_i = gp_factory(dataset_i)
        posteriors.append(posterior_i)
    
    return BatchIndependentGP(dataset=dataset, posterior_list=posteriors)


def _get_single_output_dataset(dataset: Dataset, output_idx: int):
    return Dataset(dataset.X, dataset.y[:, [output_idx]])


def _make_batched_loss_and_grad(batch_gp: BatchIndependentGP,
                                objective,
                                bijection: Bijection,
                                dataset: Dataset):
    X = dataset.X
    Y = dataset.y
    graphdef = batch_gp.graphdef
    static = batch_gp.static_state

    # loss/grad for a single-output GP
    def single_loss(param, y):
        param_constr = transform(param, bijection)
        model = nnx.merge(graphdef, param_constr, *static)
        return objective(model, Dataset(X, y[:, None]))
    
    single_grad = jax.grad(single_loss, argnums=0)

    # batched independent loss/gradient computation
    loss_vect = jax.vmap(single_loss, in_axes=(0, 1))
    grad_vect = jax.vmap(single_grad, in_axes=(0, 1))
                         
    def loss_and_grad(params):
        return loss_vect(params, Y), grad_vect(params, Y)

    return loss_and_grad


def fit_batch_independent_gp(
    batch_gp: BatchIndependentGP,
    objective,
    optim: optax.GradientTransformation,
    *,
    bijection: Bijection = DEFAULT_BIJECTION,
    num_iters: int = 100,
    key: jax.Array = jax.random.PRNGKey(0),
    unroll: int = 1,
):
    """
    Fit a batch of independent GP models using vectorized optimisation.

    Args:
        batch_gp: BatchIndependentGP instance.
        objective: Scalar loss function (e.g. negative log marginal likelihood).
        optim: Optax optimizer.
        num_iters: Number of optimisation steps.
        key: PRNGKey.
        unroll: Scan unroll factor.

    Notes:
        This function is defined specifically for a BatchIndependentGP, which uses 
        a standard gpjax kernel with batched parameters. Vectorized evaluation of 
        gram/cross covariance matrices will not work properly for such a kernel, but
        this function 
        

    Returns:
        Updated BatchIndependentGP with trained posteriors.
        Training loss history of shape (num_iters, Q).
    """
    params_unconstr = transform(batch_gp.params, bijection, inverse=True)

    # initialize batch optimizer state and create batch loss
    opt_state = jax.vmap(optim.init)(params_unconstr)
    loss_and_grad_fn = _make_batched_loss_and_grad(batch_gp, objective, bijection, batch_gp.dataset)

    @jit
    def step(carry, _):
        params, opt_state = carry
        loss, grads = loss_and_grad_fn(params)
        updates, opt_state = jax.vmap(optim.update)(grads, opt_state, params)
        params = jax.vmap(optax.apply_updates)(params, updates)
        carry = (params, opt_state)
        return carry, loss

    # Optimisation loop
    keys = jax.random.split(key, num_iters)
    (params_unconstr, _), history = jax.lax.scan(step, (params_unconstr, opt_state), keys, unroll=unroll)

    # Parameters bijection to constrained space
    params = transform(params_unconstr, bijection)

    # Return batch posterior with updated parameters
    new_tree = nnx.merge(batch_gp.graphdef, params, *batch_gp.static_state)
    new_batch_gp = BatchIndependentGP(dataset=batch_gp.dataset, batch_posterior=new_tree)

    return new_batch_gp, history


def _posterior_batch_to_list(posterior_batch, dim_out) -> tuple[Sequence[ConjugatePosterior], tuple]:
    """
    dim_out is the number of outputs in the multioutput GP (i.e., the length of
    the batch dimension). Assumes parameters have leading batch dimension.
    """

    graphdef, params, *static = nnx.split(posterior_batch, gpx.parameters.Parameter, ...)

    posterior_list = []
    for i in range(dim_out):
        param = jax.tree.map(lambda p: p[i], params)
        post = nnx.merge(graphdef, param, *static)
        posterior_list.append(post)

    info = (graphdef, params, static)
    return posterior_list, info


def _posterior_list_to_batch(
        posterior_list: Sequence[ConjugatePosterior]
) -> tuple[ConjugatePosterior, tuple]:
    """Split and stack independent GP posteriors into a batched PyTree.
    
    Returns:
        tuple:
            - batch posterior: gpjax ConjugatePosterior with batch parameters
            - info: tuple with graphdef, batch_params, static that can be combined to 
                    form the batch posterior using nnx.merge.
    """
    graphdefs = []
    params = []
    static_states = []

    for post in posterior_list:
        graphdef, param, *static = nnx.split(post, gpx.parameters.Parameter, ...)
        graphdefs.append(graphdef)
        params.append(param)
        static_states.append(tuple(static))

    # All graphdefs / static states must be identical
    if not all(g == graphdefs[0] for g in graphdefs):
        raise ValueError("All GP posteriors must share the same structure.")
    if not all(s == static_states[0] for s in static_states):
        raise ValueError("All GP static states must be identical.")
    
    graphdef = graphdefs[0]
    static_state = static_states[0]

    # transpose tree - values of parameter leaves are now batch values
    batch_params = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *params)
    batch_post = nnx.merge(graphdef, batch_params, *static_state)
    info = (graphdef, batch_params, static_state)
    
    return batch_post, info