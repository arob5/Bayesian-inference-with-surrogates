"""Shared helpers for tests that need a small GPJaxSurrogate with fixed hyperparameters."""
import gpjax as gpx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from gpjax import Dataset
from gpjax.gps import Prior as GPPrior

from uncprop.methods.emulator.gaussian_process.gp import GPJaxSurrogate
from uncprop.methods.emulator.gaussian_process.covariance_functions import BatchedRBF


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


def small_gp_2d() -> GPJaxSurrogate:
    """A GP on [0, 1]^2 with q = 2 outputs, n = 10, fixed hyperparameters."""
    X = np.asarray(jr.uniform(jr.key(0), (10, 2)))
    Y = np.stack([np.sin(3 * X[:, 0]) + X[:, 1], np.cos(2 * X[:, 1]) * X[:, 0]], axis=1)
    return build_gp(X, Y, lengthscale=[[0.3, 0.4], [0.5, 0.3]], variance=[1.0, 2.0],
                    mean_const=[0.1, -0.2], obs_sd=[0.1, 0.05])
