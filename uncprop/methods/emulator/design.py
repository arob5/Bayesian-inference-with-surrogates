"""Design (training) data for an emulator."""
from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from gpjax import Dataset

from uncprop.utils.types import PRNGKey, ArrayLike


def construct_design(key: PRNGKey,
                     n_design: int, 
                     prior_sampler: Callable[[PRNGKey, int], ArrayLike], 
                     f: Callable) -> Dataset:
    """ Construct design (training) data for training an emulator

    Sample design input, then evaluate target function f to
    construct design outputs. Return design as gpjax Dataset object.
    The target function should return with a (n,) or (n, q) array 
    when evaluated at a batch of n points.
    """
    x_design = prior_sampler(key, n_design)

    x_design = jnp.asarray(x_design)
    y_design = jnp.asarray(f(x_design))

    if y_design.ndim < 2:
        y_design = y_design.reshape(-1, 1)

    return Dataset(X=x_design, y=y_design)
