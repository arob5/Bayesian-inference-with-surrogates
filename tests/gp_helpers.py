"""Shared helpers for tests that need a small GPJaxSurrogate with fixed hyperparameters."""
import gpjax as gpx
import jax.numpy as jnp
from gpjax import Dataset
from gpjax.gps import Prior as GPPrior

from uncprop.core.surrogate import GPJaxSurrogate
from uncprop.utils.gpjax_multioutput import BatchedRBF


def build_gp(X, Y, lengthscale, variance, mean_const, obs_sd, jitter=0.0) -> GPJaxSurrogate:
    """GPJaxSurrogate with an RBF kernel and constant mean per output, fixed hyperparameters.

    Shapes: X (n, d), Y (n, q), lengthscale (q, d), variance, mean_const, obs_sd (q,).
    """
    X, Y = jnp.asarray(X), jnp.asarray(Y)
    q, d = Y.shape[1], X.shape[1]
    kernel = BatchedRBF(batch_dim=q, input_dim=d,
                        lengthscale=jnp.asarray(lengthscale).reshape(q, d),
                        variance=jnp.asarray(variance).reshape(q))
    meanf = gpx.mean_functions.Constant(gpx.parameters.Real(value=jnp.asarray(mean_const).reshape(q)))
    likelihood = gpx.likelihoods.Gaussian(num_datapoints=X.shape[0],
                                          obs_stddev=jnp.asarray(obs_sd).reshape(q))
    posterior = GPPrior(mean_function=meanf, kernel=kernel) * likelihood
    return GPJaxSurrogate(posterior, Dataset(X=X, y=Y), jitter=jitter)
